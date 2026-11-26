"""Bounded, serial first-stage reviewer follow-up; reuse frozen sources/weights."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = Path(os.environ.get('SC_REVIEW_REPO_ROOT', Path(__file__).resolve().parents[3]))
HNG = ROOT / '08_experiments/Hard_Negative_Contrastive_GRIP'
sys.path[:0] = [str(HNG / 'src'), str(HNG / 'scripts'), str(ROOT / '13_base_method/grip-exp')]
from hard_negative_grip.matched_control import read_json, write_json, sha256, audit_predictions
from hard_negative_grip.task_file import load_graph_record
from hard_negative_grip.rerank_audit import validate_choices, SCORE_RULE, read_rows, summary
import run_fb_random9_control as base

PYTHON = Path('/home/kieran/miniconda3/envs/guardenv/bin/python')
RUN = Path('/home/kieran/grip-cu-runs/sccl_review_followup_20261126')
TRAIN = Path('/mnt/e/GRIP-CU/artifacts/sccl_review_followup_20261126/fb_generation_only')
CACHE = Path('/mnt/e/GRIP-CU/model_cache')
REL = Path('08_experiments/Hard_Negative_Contrastive_GRIP/scripts')
PAPER = ROOT / '11_paper/artifacts/review_followup_20261126'


def now():
    return datetime.now(timezone.utc).isoformat()


def worker_env(snapshot):
    e = os.environ.copy()
    e.update(PYTHONPATH=os.pathsep.join([str(snapshot), str(snapshot / base.REL_BASE),
              str(snapshot / base.REL_HNG / 'src'), str(snapshot / base.REL_HNG / 'scripts')]),
             GRIP_BASELINE_DIR=str(snapshot / base.REL_BASE), HF_HUB_OFFLINE='1',
             TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1',
             GRIP_REUSE_CACHE=str(RUN / 'reuse_cache'), GRIP_CUDA_CACHE_MAINTENANCE='1')
    return e


class ExistingInferenceWorker:
    """Adopt an unchanged inference worker during controller-only repair."""
    def __init__(self,pid,job):
        self.pid=pid;self.job=job
    def poll(self):
        proc=Path('/proc')/str(self.pid)
        try:
            cmd=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode()
            status=(proc/'stat').read_text().split()[2]
            if self.job['test'] in cmd and self.job['adapter'] in cmd and status!='Z':return None
        except FileNotFoundError:pass
        return 0 if (Path(self.job['output'])/'direct/summary.json').is_file() else 1
    def terminate(self):
        if self.poll() is None:os.kill(self.pid,15)
    def wait(self,timeout=60):
        start=time.monotonic()
        while self.poll() is None:
            if time.monotonic()-start>timeout:raise TimeoutError('adopted worker termination timeout')
            time.sleep(.5)
        return self.poll()


def prepare():
    RUN.mkdir(parents=True, exist_ok=True)
    PAPER.mkdir(parents=True, exist_ok=True)
    if (RUN / 'contract.json').exists():
        c=read_json(RUN/'contract.json')
        # Operational schema repair only; argv/budget/data remain unchanged.
        if any(j['mode']=='train' and 'name' not in j for j in c['jobs']):
            shutil.copy2(RUN/'contract.json',RUN/'contract_before_name_repair.json')
            for j in c['jobs']:
                if j['mode']=='train':j.setdefault('name','qwen_fb_generation_only')
            write_json(RUN/'contract.json',c);write_json(PAPER/'campaign_contract.json',c)
        return c
    llama = Path('/home/kieran/grip-cu-runs/llama_four_20261111')
    qrank = Path('/home/kieran/grip-cu-runs/fb_matched_rerank_20261106_seed2026')
    qparent = Path('/home/kieran/grip-cu-runs/fb_random9_control_20261105_seed2026')
    lc = read_json(llama / 'contract.json')
    jobs = []
    specs = {s['dataset']: s for s in lc['datasets']}

    def inference(name, d, model, adapter, snapshot, modes=('test', 'rank')):
        s = specs[d]
        assert (adapter / 'adapter_model.safetensors').is_file() or name == 'qwen_fb_generation_only'
        for mode in modes:
            jobs.append(dict(id=name + '_' + mode, mode=mode, name=name, dataset=d,
                        model_name=model, adapter=str(adapter), snapshot=str(snapshot),
                        test=s['test'], n=s['expected_test'], candidate_count=s['candidate_count'],
                        gen_max_length=s['gen_max_length'], output=str(RUN / name)))
    storage = Path('/mnt/e/GRIP-CU/artifacts/llama_four_20261111')
    inference('llama_nell_b1', 'nell23k', 'llama3-8b', storage / 'nell23k/b1/b1/adapter', llama / 'code_snapshot')

    # Only lambda_candidate changes relative to the Full reference command;
    # checkpoint frequency/retention/output are operational, not optimization.
    parent = read_json(qparent / 'contract.json')
    cmd = list(parent['training_argv'])
    def set_arg(flag, value):
        cmd[cmd.index(flag) + 1] = str(value)
    set_arg('--output_dir', TRAIN)
    set_arg('--stage', 'listed')
    set_arg('--lambda_candidate', 0)
    set_arg('--save_steps', 8)
    set_arg('--save_total_limit', 1)
    set_arg('--listed_negative_source', 'structure_counterfactual')
    set_arg('--negative_sampling_mode', 'structure_counterfactual')
    i = cmd.index('--random_manifest')
    del cmd[i:i+2]
    cmd += ['--counterfactual_manifest', str(qparent / 'reference/counterfactual_bank.jsonl'),
            '--counterfactual_metadata', str(qparent / 'reference/metadata.json')]
    jobs.append(dict(id='qwen_fb_generation_only_train', name='qwen_fb_generation_only', mode='train', dataset='fb15k237_2',
                argv=cmd, snapshot=str(qparent / 'code_snapshot'), output=str(TRAIN)))
    inference('qwen_fb_generation_only', 'fb15k237_2', 'qwen-7b', TRAIN / 'listed/adapter', qrank / 'code_snapshot')
    codex = read_json(ROOT / '11_paper/artifacts/codexm_single_seed_test_20261103.json')
    inference('qwen_codex_full', 'codexm', 'qwen-7b', Path(codex['retained_adapter']), qrank / 'code_snapshot', ('rank',))
    for label, dirname in [('profile', 'fb_profile_only_control_20261106_seed2026'),
                            ('violation', 'fb_violation_only_control_20261106_seed2026')]:
        inference('qwen_fb_' + label, 'fb15k237_2', 'qwen-7b',
                  Path('/home/kieran/grip-cu-runs') / dirname / 'training/listed/adapter', qrank / 'code_snapshot', ('rank',))
    for d in ['fb15k237_2', 'codexm']:
        inference('llama_' + d + '_b1', d, 'llama3-8b', storage / d / 'b1/b1/adapter', llama / 'code_snapshot')
    c = dict(created_at=now(), repository_root=str(ROOT), parent_git=base.capture(['git', 'rev-parse', 'HEAD']),
             jobs=jobs, protocol='original direct EM and original-option mean-tagged clipped ranking; seed2026',
             storage_policy='reuse all original weights; one new checkpoint only; no deletion of old artifacts',
             training_intervention='only candidate-loss coefficient zero; identical Full QA and frozen bank, optimizer, schedule and Stage1',
             limits=dict(min_free_c_bytes=15*1024**3, min_free_e_bytes=3*1024**3,
                         max_new_training_configs=1, no_hpo=True, gpu_concurrency=1),
             estimated_hours=[24,36], source_configs={str(qparent / 'contract.json'):sha256(qparent / 'contract.json'),
                         str(llama / 'contract.json'):sha256(llama / 'contract.json')})
    # Check parser and assets on CPU before any new training can be enqueued.
    program = "import sys,json; import train_listed_contrastive as t; sys.argv=json.loads(sys.argv[1])[1:]; a=t.parse_args(); assets=t.resolve_training_assets(a); print(json.dumps({'qa':len(assets[2]),'listed':sum(bool(x['listed_relations']) for x in assets[3]),'lambda':a.lambda_candidate}))"
    pre = subprocess.run([str(PYTHON), '-c', program, json.dumps(cmd)], cwd=qparent / 'code_snapshot',
                         env=worker_env(qparent / 'code_snapshot'), capture_output=True, text=True)
    (RUN / 'training_preflight.log').write_text(pre.stdout + pre.stderr)
    assert pre.returncode == 0, 'Training CPU preflight failed; inspect training_preflight.log.'
    c['training_preflight'] = dict(returncode=pre.returncode, output=pre.stdout[-1500:])
    write_json(RUN / 'contract.json', c)
    write_json(PAPER / 'campaign_contract.json', c)
    return c


def make_rank(job):
    r = Path(job['output']) / 'ranking'
    if (r / 'contract.json').exists():
        return r
    (r / 'inputs').mkdir(parents=True)
    (r / 'inputs/test.json').symlink_to(job['test'])
    snapshot = Path(job['snapshot'])
    (r / 'code_snapshot').symlink_to(snapshot, target_is_directory=True)
    normal = base.normalization(snapshot)
    from grip.relation_cecr import parse_relation_candidates
    samples = base.eval_samples(load_graph_record(Path(job['test'])))
    assert len(samples) == job['n']
    cohort = []
    for i, s in enumerate(samples):
        question = s['question'][0] if isinstance(s['question'], (tuple, list)) else s['question']
        targets = s['answer'] if isinstance(s['answer'], list) else [s['answer']]
        targets = [str(t) for t in targets]
        candidates = parse_relation_candidates(question)
        gold, collisions = validate_choices(candidates, targets, normal, expected_candidates=job['candidate_count'])
        cohort.append(dict(dataset_index=i, question_id=s['question_id'], question=question,
                      target=targets, candidates=candidates, gold_index=gold,
                      frequency_group='unstratified', train_edge_count=0, direct_correct={}))
    (r / 'inputs/cohort.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in cohort))
    adapter = Path(job['adapter'])
    cache = CACHE / ('meta-llama--Llama-3.1-8B-Instruct' if job['model_name']=='llama3-8b' else 'Qwen--Qwen2.5-7B-Instruct')
    immutable = {str(p.relative_to(r)):dict(sha256=sha256(p)) for p in [r/'inputs/test.json',r/'inputs/cohort.jsonl']}
    write_json(r/'contract.json', dict(model_name=job['model_name'], model_cache=str(CACHE),
         models={job['name']:dict(adapter_dir=str(adapter),adapter_sha256={n:sha256(adapter/n) for n in ['adapter_config.json','adapter_model.safetensors']})},
         candidate_count=job['candidate_count'], cohort_sha256=sha256(r/'inputs/cohort.jsonl'),
         code_digest=sha256(snapshot/REL/'evaluate_matched_candidate_rerank.py'),score_batch_size=2,
         max_length=4096,score_rule=SCORE_RULE,base_model_identity=dict(path=str(cache),config_sha256=sha256(cache/'config.json')),
         immutable_artifacts=immutable))
    return r


def run_job(job, contract):
    done = RUN / 'stages' / (job['id'] + '.json')
    if done.exists():
        assert read_json(done)['status'] == 'completed'
        return
    snapshot = Path(job['snapshot'])
    if job['mode'] == 'train':
        Path(job['output']).mkdir(parents=True, exist_ok=True)
        assert not list(Path(job['output']).glob('trainer_listed/checkpoint-*')), 'Partial training requires explicit resume audit.'
        argv = job['argv']
    elif job['mode'] == 'test':
        argv = [str(PYTHON),str(snapshot/REL/'evaluate_adapter.py'),'--adapter',job['adapter'],
                '--eval_file',job['test'],'--output_dir',str(Path(job['output'])/'direct'),
                '--model_name',job['model_name'],'--model_cache_dir',str(CACHE),
                '--gen_max_length',str(job['gen_max_length']),'--progress_every','50','--resume','--label',job['name']]
    else:
        rank = make_rank(job)
        argv = [str(PYTHON),str(snapshot/REL/'evaluate_matched_candidate_rerank.py'),
                '--run-dir',str(rank),'--model',job['name']]
    adoption=read_json(RUN/'worker_adoption.json') if (RUN/'worker_adoption.json').exists() else None
    adopt=adoption is not None and adoption['job']==job['id']
    if not adopt:
        gpu = base.capture(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'])
        assert gpu.get('returncode')==0 and not gpu['stdout'].strip(), 'Another GPU compute job is active; do not overlap.'
    log = RUN / 'logs' / (job['id'] + '.log')
    log.parent.mkdir(exist_ok=True)
    start = time.monotonic()
    with log.open('a') as stream:
        stream.write(json.dumps(dict(at=now(),argv=argv))+'\n');stream.flush()
        process = ExistingInferenceWorker(adoption['pid'],job) if adopt else subprocess.Popen(argv,cwd=snapshot,env=worker_env(snapshot),stdout=stream,stderr=subprocess.STDOUT)
        while True:
            code = process.poll()
            state = dict(at=now(),status='running' if code is None else 'stage_finished',job=job['id'],
                         pid=process.pid,elapsed_seconds=(time.time()-adoption['started_unix'] if adopt else time.monotonic()-start),log=str(log),
                         free_c_bytes=shutil.disk_usage('/mnt/c').free,free_e_bytes=shutil.disk_usage('/mnt/e').free,
                         jobs_completed=len(list((RUN/'stages').glob('*.json'))),jobs_total=len(contract['jobs']))
            write_json(RUN/'status.json',state)
            if code is not None:
                break
            if state['free_c_bytes'] < contract['limits']['min_free_c_bytes'] or state['free_e_bytes'] < contract['limits']['min_free_e_bytes']:
                process.terminate();process.wait(timeout=60)
                raise RuntimeError('Physical disk reserve reached; own worker stopped, all artifacts retained.')
            time.sleep(15)
    assert code == 0, f"{job['id']} failed ({code}); see {log}"
    result = dict(dataset=job['dataset'],method=job['name'],job=job['id'])
    if job['mode'] == 'test':
        s=read_json(Path(job['output'])/'direct/summary.json')
        assert s['all']['count']==job['n']
        result.update(n=job['n'],direct_em_percent=100*s['all']['em'])
    elif job['mode'] == 'rank':
        rank=Path(job['output'])/'ranking';cohort=base.jsonl(rank/'inputs/cohort.jsonl')
        rows=read_rows(rank/'models'/job['name']/'predictions.jsonl',cohort,expected_candidates=job['candidate_count'])
        s=summary(rows,job['n']);assert s['status']=='completed'
        result.update(n=s['n'],h1_percent=100*s['h1'],mrr_percent=100*s['mrr'],h3_percent=100*s['h3'])
    else:
        assert (Path(job['output'])/'listed/adapter/adapter_model.safetensors').is_file()
        result['optimizer_steps']=read_json(Path(job['output'])/'listed/adapter/run_metadata.json')['trainer_global_step']
        assert result['optimizer_steps']==32
    write_json(done,dict(status='completed',job=job,argv=argv,elapsed_seconds=(time.time()-adoption['started_unix'] if adopt else time.monotonic()-start),at=now(),adopted_existing_inference_worker=adopt))
    write_json(PAPER/'completed_slices'/(job['id']+'.json'),result)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','run']);a=parser.parse_args()
    assert Path(sys.executable).resolve()==PYTHON.resolve(), 'Use guardenv.'
    c=prepare()
    if a.action=='prepare':
        print(json.dumps(dict(status='prepared',jobs=len(c['jobs']),run_dir=str(RUN)),indent=2));return
    (RUN/'stages').mkdir(exist_ok=True)
    with (RUN/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            for job in c['jobs']:run_job(job,c)
            write_json(RUN/'status.json',dict(status='completed',at=now(),jobs_completed=len(c['jobs'])))
        except BaseException as error:
            state=read_json(RUN/'status.json') if (RUN/'status.json').exists() else {}
            write_json(RUN/'status.json',dict(state,status='failed',error=repr(error),at=now()))
            raise


if __name__=='__main__':main()
