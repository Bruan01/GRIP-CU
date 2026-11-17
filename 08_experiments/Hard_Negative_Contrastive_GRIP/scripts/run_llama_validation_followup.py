#!/usr/bin/env python3
"""Bounded, validation-selected Llama follow-up after all four main runs.

The initial test has already been observed. This is adaptive development, never
an untouched confirmatory test. Parent results and models are read-only.
"""
import argparse
import copy
import fcntl
import hashlib
import importlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

PYTHON = Path('/home/kieran/miniconda3/envs/guardenv/bin/python')
REL = Path('08_experiments/Hard_Negative_Contrastive_GRIP')
GIB = 1024**3


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(adapter):
    return {n: sha(adapter / n) for n in ('adapter_config.json', 'adapter_model.safetensors')}


def workspace_bytes(path):
    total = 0
    for directory, _, names in os.walk(path, followlinks=False):
        for name in names:
            item = Path(directory)/name
            try:
                if not item.is_symlink(): total += item.stat().st_size
            except FileNotFoundError:
                pass  # an active Trainer checkpoint can rotate during sampling
    return total


def main_ready(campaign, paper):
    try:
        if read(campaign / 'status.json').get('status') != 'completed':
            return False
        if read(campaign / 'completion_audit.json').get('status') != 'pass':
            return False
        c = read(campaign / 'contract.json')
        expected = {'wn18rr', 'fb15k237_2', 'codexm', 'nell23k'}
        return {s['dataset'] for s in c['datasets']} == expected and all(
            read(paper / s['dataset'] / 'sccl_result.json')['status'] == 'completed'
            for s in c['datasets'])
    except (OSError, KeyError, ValueError):
        return False


def should_search(result):
    metric = next(m for m in result['metrics'] if m['method'] == 'sccl')
    return metric['direct_em_percent'] <= result['published_reference']['direct_em_percent']


def candidate_grid(spec, policy):
    reference = spec['reference']
    lr = reference['learning_rate']
    low_lr = policy['low_learning_rate'] if lr != policy['low_learning_rate'] else 1e-4
    weight = reference['lambda_candidate']
    high_weight = max(policy['minimum_high_lambda'], weight * 2)
    return [dict(learning_rate=rate, lambda_candidate=value,
                 temperature=reference['temperature'], weight_decay=reference['weight_decay'])
            for rate in (lr, low_lr) for value in (weight, high_weight)]


def validation_screen(source, target, n, seed):
    record = read(source)
    count = len(record['questions'])
    if count != len(record['answers']):
        raise ValueError('validation questions/answers differ')
    indices = sorted(random.Random(seed).sample(range(count), min(n, count)))
    screen = dict(record)
    for key in ('questions', 'answers', 'candidate_relations', 'question_metadata', 'question_ids'):
        if key in record:
            if not isinstance(record[key], list) or len(record[key]) != count:
                raise ValueError('misaligned validation field: ' + key)
            screen[key] = [record[key][i] for i in indices]
    manifest = dict(source=str(source), source_sha256=sha(source), selected_indices=indices,
                    seed=seed, n=len(indices), selection='fixed uniform validation sample without replacement')
    if target.exists():
        if read(target) != screen or read(target.with_suffix('.manifest.json')) != manifest:
            raise ValueError('validation screen changed')
    else:
        write(target, screen)
        write(target.with_suffix('.manifest.json'), manifest)
    return len(indices)


def train_command(queue, spec, parent_work, out, params, step):
    trial_spec = copy.deepcopy(spec)
    trial_spec['reference'].update(params, stop_after_step=step)
    return queue.args_for(trial_spec, parent_work, out, 'listed')


def verified_resume(out, step):
    checkpoint = out/'trainer_listed'/('checkpoint-%d' % step)
    for name in ('optimizer.pt','scheduler.pt','rng_state.pth','trainer_state.json'):
        if not (checkpoint/name).is_file() or not (checkpoint/name).stat().st_size:
            raise ValueError('promoted trial lacks exact recovery state: '+str(checkpoint/name))
    if read(checkpoint/'trainer_state.json')['global_step'] != step:
        raise ValueError('promoted checkpoint optimizer step differs')
    if not any((checkpoint/p).is_file() and (checkpoint/p).stat().st_size
               for p in ('adapter_model.safetensors','mylora/adapter_model.safetensors')):
        raise ValueError('promoted checkpoint weights missing')
    return checkpoint


def eval_command(snapshot, cache, spec, adapter, source, out, *, selected=False, selection=None):
    is_test = source.resolve() == Path(spec['test']).resolve()
    if is_test and (not selected or not selection or not selection.get('validation_gate_passed')
                    or Path(selection['adapter']).resolve() != adapter.resolve()):
        raise ValueError('test is unavailable before validation selection is locked')
    return [str(PYTHON), str(snapshot / REL / 'scripts/evaluate_adapter.py'),
            '--adapter', str(adapter), '--eval_file', str(source), '--output_dir', str(out),
            '--model_name', 'llama3-8b', '--model_cache_dir', str(cache), '--dtype', 'bfloat16',
            '--gen_max_length', str(spec['gen_max_length']), '--progress_every', '100', '--resume',
            '--label', 'validation_selected_test' if is_test else 'hpo_validation']


class Followup:
    def __init__(self, args):
        self.a = args
        self.policy = read(args.policy)
        self.spec = None
        self.dataset_start = None
        self.global_start = None
        self.q = None
        args.out.mkdir(parents=True, exist_ok=True)
        args.storage.mkdir(parents=True, exist_ok=True)

    def state(self, phase, **extra):
        write(self.a.out / 'status.json', dict(at=time.time(), pid=os.getpid(), phase=phase,
            adaptive_after_test_exposure=True, selection_metric='validation free-generation exact match',
            **extra))

    def limits(self):
        used = workspace_bytes(self.a.storage)
        if used > self.policy['storage_limit_gib'] * GIB:
            raise RuntimeError('follow-up storage cap exceeded; no parent assets deleted')
        if self.global_start and time.time() - self.global_start > self.policy['total_hours'] * 3600:
            raise RuntimeError('total follow-up wall-clock budget exhausted')
        if self.dataset_start and time.time() - self.dataset_start > self.policy['dataset_hours'] * 3600:
            raise RuntimeError('dataset follow-up wall-clock budget exhausted')
        return used

    def admit(self, job):
        start = time.monotonic()
        while True:
            used = self.limits()
            c_free, e_free = [shutil.disk_usage(p).free for p in ('/mnt/c', '/mnt/e')]
            gpu = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
                                 text=True, capture_output=True, timeout=15)
            if c_free > self.policy['c_launch_gib'] * GIB and e_free > self.policy['e_launch_gib'] * GIB \
                    and gpu.returncode == 0 and not gpu.stdout.strip():
                return
            self.state('waiting_for_resources', job=job, free_c_bytes=c_free, free_e_bytes=e_free,
                       storage_bytes=used, gpu_status=gpu.stdout.strip())
            if time.monotonic() - start > self.policy['resource_wait_seconds']:
                raise RuntimeError('bounded resource wait exhausted; no foreign process touched')
            time.sleep(30)

    def run_job(self, name, command):
        marker = self.a.out / 'stages' / (name + '.json')
        if marker.exists():
            if read(marker)['argv'] != command:
                raise ValueError('completed follow-up command changed: ' + name)
            return
        self.admit(name)
        log = self.a.out / 'logs' / (name + '.log')
        log.parent.mkdir(exist_ok=True)
        if log.exists():
            raise RuntimeError('incomplete job log retained; audit before resuming: ' + str(log))
        started = time.monotonic()
        with log.open('w') as stream:
            stream.write(json.dumps(dict(argv=command, adaptive_after_test_exposure=True)) + '\n')
            stream.flush()
            process = subprocess.Popen(command, cwd=self.a.out / 'code_snapshot', env=self.q.env(),
                                       stdout=stream, stderr=subprocess.STDOUT)
            try:
                while True:
                    code = process.poll()
                    used = self.limits()
                    c_free, e_free = [shutil.disk_usage(p).free for p in ('/mnt/c', '/mnt/e')]
                    self.state('running', job=name, worker_pid=process.pid, log=str(log),
                        elapsed_seconds=time.monotonic()-started, storage_bytes=used,
                        free_c_bytes=c_free, free_e_bytes=e_free)
                    if code is not None:
                        break
                    if c_free < self.policy['c_runtime_gib'] * GIB or e_free < self.policy['e_runtime_gib'] * GIB:
                        raise RuntimeError('follow-up stopped at physical storage reserve')
                    time.sleep(30)
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=45)
                    except subprocess.TimeoutExpired:
                        process.kill(); process.wait()
        if code != 0:
            raise RuntimeError(name + ' exited ' + str(code) + '; log and recovery files retained')
        self.limits()
        write(marker, dict(argv=command, returncode=code, log=str(log), seconds=time.monotonic()-started))

    def evaluate(self, spec, adapter, source, out, name, selection=None):
        command = eval_command(self.a.out / 'code_snapshot', self.q.CACHE, spec, adapter, source, out,
                               selected=selection is not None, selection=selection)
        self.run_job(name, command)
        summary = read(out / 'summary.json')['all']
        if summary['count'] != len(read(source)['questions']) or not math.isfinite(summary['em']) or not 0 <= summary['em'] <= 1:
            raise ValueError('incomplete or nonfinite validation/test metric')
        return summary['em']

    def finish(self, spec, folder, selection):
        if not selection['validation_gate_passed']:
            result = dict(selection, status='no_validation_improvement')
            write(folder / 'no_go.json', result)
            write(self.a.paper_export / 'adaptive_hpo' / spec['dataset'] / 'no_go.json', result)
            return result
        adapter = Path(selection['adapter'])
        if fingerprint(adapter) != selection['adapter_sha256']:
            raise ValueError('locked selected model changed')
        selected = folder / 'selected'
        em = self.evaluate(spec, adapter, Path(spec['test']), selected / 'evaluation/sccl',
                           spec['dataset']+'_selected_test', selection)
        # The main controller's ranking helper is reused, with outputs isolated
        # in the follow-up workspace and execution bounded by this controller.
        self.q.execute = lambda dataset, stage, command: self.run_job(dataset+'_selected_'+stage, command)
        self.q.ranking(spec, selected, 'sccl', adapter,
            selected / 'evaluation/sccl/predictions.jsonl', self.parent_contract)
        rank = read(selected / 'ranking/sccl/models/sccl/summary.json')
        if rank['status'] != 'completed' or rank['n'] != spec['expected_test']:
            raise ValueError('selected ranking incomplete')
        result = dict(dataset=spec['dataset'], status='completed', selected_test_em=em,
            selected_h1=rank['h1'], selected_mrr=rank['mrr'], selected_h3=rank['h3'],
            parent_main_result=str(self.a.paper_export/spec['dataset']/'sccl_result.json'),
            selection=selection, adaptive_after_test_exposure=True,
            test_used_for_hyperparameter_selection=False, no_reopen_after_test=True)
        write(folder / 'final_result.json', result)
        write(self.a.paper_export / 'adaptive_hpo' / spec['dataset'] / 'result.json', result)
        return result

    def search(self, spec):
        d = spec['dataset']; folder = self.a.storage / d; folder.mkdir(exist_ok=True)
        clock_file = folder/'started.json'
        if not clock_file.exists(): write(clock_file, {'at':time.time()})
        self.dataset_start = read(clock_file)['at']
        for name in ('final_result.json', 'no_go.json'):
            if (folder/name).exists():
                return read(folder/name)
        if (folder/'selection.json').exists():
            return self.finish(spec, folder, read(folder/'selection.json'))
        work = self.q.STORAGE / d
        parent = work / 'sccl/listed/adapter'
        assets = {str(p): sha(p) for p in [work/'task.json', Path(spec['valid']), Path(spec['test']),
            work/'bank/counterfactual_bank.jsonl', work/'bank/metadata.json']}
        anchors = {str(p): fingerprint(p) for p in [parent, work/'s1/s1_adapter', work/'b1/b1/adapter']}
        contract = dict(dataset=d, policy=self.policy, candidate_parameters=candidate_grid(spec,self.policy),
            assets=assets, anchors=anchors, parent_contract_sha256=sha(self.a.campaign/'contract.json'),
            adaptive_after_test_exposure=True, fixed_decoder_gen_max_length=spec['gen_max_length'])
        if (folder/'contract.json').exists() and read(folder/'contract.json') != contract:
            raise ValueError('follow-up assets or parameters changed')
        write(folder/'contract.json', contract)
        screen = folder/'valid_screen_1000.json'
        validation_screen(Path(spec['valid']), screen, self.policy['validation_screen_n'], self.policy['seed'])
        active = list(range(len(contract['candidate_parameters'])))
        finalists = []
        for step, keep in zip(self.policy['rung_steps'], self.policy['keep_after_rung']):
            measured = []
            for number in active:
                trial = folder / ('trial_%02d' % number); out = trial/'training'
                metric_file = trial / ('rung_%03d.json' % step)
                if metric_file.exists():
                    metric = read(metric_file)
                else:
                    command = train_command(self.q, spec, work, out,
                                            contract['candidate_parameters'][number], step)
                    previous = [s for s in self.policy['rung_steps'] if s < step]
                    if previous:
                        resume = verified_resume(out,max(previous))
                        command += ['--resume_from_checkpoint',str(resume)]
                    self.run_job('%s_trial%02d_step%d' % (d,number,step), command)
                    ck = out/'trainer_listed'/('checkpoint-%d' % step)
                    state = read(ck/'trainer_state.json')
                    if state['global_step'] != step:
                        raise ValueError('unexpected optimizer step')
                    write(trial/('trainer_state_%03d.json' % step),state)
                    adapter = out/'listed/adapter'
                    em = self.evaluate(spec,adapter,screen,trial/('screen_%03d' % step),
                                       '%s_trial%02d_val%d' % (d,number,step))
                    metric = dict(trial=number,step=step,validation_screen_em=em,
                        adapter=str(adapter),adapter_sha256=fingerprint(adapter),params=contract['candidate_parameters'][number])
                    write(metric_file,metric)
                measured.append(metric)
            ordered = sorted(measured,key=lambda m:(-m['validation_screen_em'],m['trial']))
            chosen = [m['trial'] for m in ordered[:keep]]
            write(folder/('promotion_%03d.json' % step),dict(ranking=ordered,selected=chosen,selected_on='validation_screen_only'))
            for number in set(active)-set(chosen):
                self.q.retain_and_trim(folder/('trial_%02d' % number)/'training','listed',step)
            active = chosen
            if step in self.policy['full_validation_steps']:
                winner = ordered[0]
                adapter = Path(winner['adapter'])
                frozen = folder / ('finalist_%03d' % step)
                if not frozen.exists(): shutil.copytree(adapter,frozen)
                if fingerprint(frozen) != winner['adapter_sha256']:
                    raise ValueError('finalist copy differs')
                finalists.append(dict(step=step,trial=winner['trial'],adapter=str(frozen),adapter_sha256=fingerprint(frozen)))
        parent_em = self.evaluate(spec,parent,Path(spec['valid']),folder/'parent_validation',d+'_parent_validation')
        for candidate in finalists:
            candidate['full_validation_em'] = self.evaluate(spec,Path(candidate['adapter']),Path(spec['valid']),
                folder/('full_validation_%03d' % candidate['step']),d+'_full_validation_'+str(candidate['step']))
        winner = sorted(finalists,key=lambda m:(-m['full_validation_em'],m['step']))[0]
        selection = dict(**winner,dataset=d,parent_full_validation_em=parent_em,
            validation_gate_passed=winner['full_validation_em'] >= parent_em+self.policy['minimum_validation_gain'],
            candidates=finalists,selection_metric='full validation free-generation EM',
            test_available_to_selector=False,adaptive_after_test_exposure=True)
        for path, expected in anchors.items():
            if fingerprint(Path(path)) != expected: raise ValueError('parent model changed')
        write(folder/'selection.json',selection)  # locked before any new test
        for number in active:
            self.q.retain_and_trim(folder/('trial_%02d' % number)/'training','listed',self.policy['rung_steps'][-1])
        return self.finish(spec,folder,selection)

    def run(self):
        while not main_ready(self.a.campaign,self.a.paper_export):
            self.state('waiting_for_main_completion',parent_status=read(self.a.campaign/'status.json'))
            time.sleep(60)
        self.parent_contract = read(self.a.campaign/'contract.json')
        if self.parent_contract['model_id'] != 'meta-llama/Llama-3.1-8B-Instruct':
            raise ValueError('Llama follow-up cannot use another backbone')
        snapshot = self.a.campaign/'code_snapshot'
        for item in self.parent_contract['source_files']:
            if sha(snapshot/item['path']) != item['sha256']: raise ValueError('parent frozen source differs')
        if not (self.a.out/'code_snapshot').exists(): (self.a.out/'code_snapshot').symlink_to(snapshot,target_is_directory=True)
        sys.path.insert(0,str(snapshot/REL/'scripts'))
        self.q = importlib.import_module('run_llama_four_datasets')
        self.q.RUN = self.a.out
        with self.q.base.locked(self.a.campaign):
            start = self.a.out/'started.json'
            if not start.exists(): write(start,{'at':time.time()})
            self.global_start = read(start)['at']
            results = []
            for spec in self.parent_contract['datasets']:
                parent_result = read(self.a.paper_export/spec['dataset']/'sccl_result.json')
                if not should_search(parent_result):
                    results.append(dict(dataset=spec['dataset'],status='not_triggered',reason='initial measured EM already exceeds published reference'))
                    continue
                self.spec = spec
                results.append(self.search(spec))
                self.dataset_start = None
            write(self.a.out/'results.json',results)
            self.state('finished_bounded_followup',results=results,all_main_results_preserved=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',type=Path,required=True)
    parser.add_argument('--paper-export',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--storage',type=Path,required=True)
    parser.add_argument('--policy',type=Path,required=True)
    parser.add_argument('--check-only',action='store_true')
    args = parser.parse_args()
    if Path(sys.executable).resolve() != PYTHON.resolve(): raise RuntimeError('guardenv Python required')
    if (args.out/'launch.json').exists():
        frozen = read(args.out/'launch.json')
        if sha(args.policy) != frozen['policy_sha256'] or sha(Path(__file__)) != frozen['controller_sha256']:
            raise ValueError('frozen follow-up controller or policy changed')
    followup = Followup(args)
    if args.check_only:
        print(json.dumps(dict(main_ready=main_ready(args.campaign,args.paper_export),no_gpu_job_started=True)))
        return
    with (args.out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            followup.run()
        except BaseException as error:
            followup.state('failed_needs_attention',error=repr(error))
            raise


if __name__ == '__main__':
    main()
