#!/usr/bin/env python3
"""Recompute completed main/HPO metrics from retained predictions, CPU only."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import shutil
import sys
import time
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign', type=Path, required=True)
    p.add_argument('--followup', type=Path, required=True)
    p.add_argument('--hpo-storage', type=Path, required=True)
    p.add_argument('--paper', type=Path, required=True)
    args = p.parse_args()
    snapshot = args.campaign/'code_snapshot'
    rel = Path('08_experiments/Hard_Negative_Contrastive_GRIP')
    sys.path[:0] = [str(snapshot/rel/'scripts'), str(snapshot/rel/'src')]
    import run_llama_four_datasets as queue
    from hard_negative_grip.matched_control import audit_predictions
    from hard_negative_grip.rerank_audit import read_rows, summary
    # The observer is reporting infrastructure, separate from frozen training.
    module = importlib.util.spec_from_file_location('final_observer',args.campaign/'monitoring_code/monitor_llama_completion.py')
    observer = importlib.util.module_from_spec(module); module.loader.exec_module(observer)
    c = read(args.campaign/'contract.json'); plan = read(args.campaign/'eta_workload.json')
    normal = queue.base.normalization(snapshot)
    main_audits = [observer.audit_dataset(queue.STORAGE,args.paper,args.campaign,s) for s in plan['datasets']]
    assert all(a['status']=='pass' for a in main_audits),main_audits
    assert read(args.followup/'status.json')['phase']=='finished_bounded_followup'
    folder=args.hpo_storage/'fb15k237_2'; result=read(folder/'final_result.json')
    selection=read(folder/'selection.json'); contract=read(folder/'contract.json')
    assert result['selection']==selection and selection['validation_gate_passed']
    assert result['no_reopen_after_test'] and not result['test_used_for_hyperparameter_selection']
    for path,digest in contract['assets'].items():assert sha(Path(path))==digest,path
    for path,identity in contract['anchors'].items():
        assert {n:sha(Path(path)/n) for n in identity}==identity,path
    adapter=Path(selection['adapter'])
    assert {n:sha(adapter/n) for n in selection['adapter_sha256']}==selection['adapter_sha256']
    spec=next(s for s in c['datasets'] if s['dataset']=='fb15k237_2')

    def exact(prediction, source, expected):
        samples=queue.base.eval_samples(queue.load_graph_record(source))
        rows=audit_predictions(queue.base.jsonl(prediction),samples,normal)
        assert len(rows)==expected
        return sum(r['correct'] for r in rows.values())/expected,rows

    test=Path(spec['test']); selected=folder/'selected'
    em,chosen=exact(selected/'evaluation/sccl/predictions.jsonl',test,spec['expected_test'])
    parent_em,parent=exact(queue.STORAGE/'fb15k237_2/evaluation/sccl/predictions.jsonl',test,spec['expected_test'])
    assert math.isclose(em,result['selected_test_em'],abs_tol=1e-12)
    assert chosen.keys()==parent.keys()
    pair_counts={'both_correct':0,'rescue':0,'regression':0,'both_wrong':0}
    for key,row in chosen.items():
        before=parent[key]['correct'];after=row['correct']
        pair_counts['both_correct' if before and after else 'rescue' if after else 'regression' if before else 'both_wrong']+=1
    screen=folder/'valid_screen_1000.json'
    for metric_path in folder.glob('trial_*/rung_*.json'):
        m=read(metric_path)
        value,_=exact(metric_path.parent/('screen_%03d'%m['step'])/'predictions.jsonl',screen,len(read(screen)['questions']))
        assert math.isclose(value,m['validation_screen_em'],abs_tol=1e-12)
    validation=[]
    for candidate in selection['candidates']:
        out=folder/('full_validation_%03d'%candidate['step'])
        value,_=exact(out/'predictions.jsonl',Path(spec['valid']),len(read(Path(spec['valid']))['questions']))
        assert math.isclose(value,candidate['full_validation_em'],abs_tol=1e-12)
        validation.append(dict(step=candidate['step'],em=value))
    best=sorted(selection['candidates'],key=lambda m:(-m['full_validation_em'],m['step']))[0]
    assert best['step']==selection['step'] and best['adapter_sha256']==selection['adapter_sha256']
    original_val,_=exact(folder/'parent_validation/predictions.jsonl',Path(spec['valid']),len(read(Path(spec['valid']))['questions']))
    assert math.isclose(original_val,selection['parent_full_validation_em'],abs_tol=1e-12)
    assert best['full_validation_em']>=original_val+contract['policy']['minimum_validation_gain']
    ranking=selected/'ranking/sccl'
    cohort=queue.base.jsonl(ranking/'inputs/cohort.jsonl')
    rank=summary(read_rows(ranking/'models/sccl/predictions.jsonl',cohort,expected_candidates=spec['candidate_count']),len(cohort))
    assert rank['status']=='completed' and rank['n']==spec['expected_test']
    for key in ('h1','mrr','h3'):assert math.isclose(rank[key],result['selected_'+key],abs_tol=1e-12)
    steps=0;test_jobs=[]
    for path in (args.followup/'stages').glob('*.json'):
        stage=read(path);assert stage['returncode']==0
        argv=stage['argv']
        if '--stop_after_step' in argv:
            end=int(argv[argv.index('--stop_after_step')+1]);start=0
            if '--resume_from_checkpoint' in argv:start=int(Path(argv[argv.index('--resume_from_checkpoint')+1]).name.split('-')[-1])
            steps+=end-start
        if '--eval_file' in argv and Path(argv[argv.index('--eval_file')+1]).resolve()==test.resolve():
            assert path.name=='fb15k237_2_selected_test.json'
            test_jobs.append(path.name)
    assert steps==contract['policy']['maximum_optimizer_steps_per_dataset']==184
    assert len(test_jobs)==1
    inventory=[]
    for dataset in c['datasets']:
        work=queue.STORAGE/dataset['dataset']
        for relative in ('task.json','scores/score_identity.json','scores/candidate_scores.jsonl',
            'bank/counterfactual_bank.jsonl','evaluation/sccl/predictions.jsonl','ranking/sccl/models/sccl/predictions.jsonl'):
            path=work/relative
            inventory.append(dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path)))
    for path in args.hpo_storage.rglob('*'):
        if path.is_file() and not path.is_symlink():
            inventory.append(dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path)))
    hpo_bytes=sum(v['bytes'] for v in inventory if Path(v['path']).is_relative_to(args.hpo_storage))
    assert hpo_bytes<=contract['policy']['storage_limit_gib']*1024**3
    report=dict(status='pass',audited_at=time.time(),main_datasets=main_audits,
        selected_test_em=em,parent_test_em=parent_em,delta_test_em_pp=100*(em-parent_em),
        selected_rank=rank,selected_full_validation=validation,parent_full_validation_em=original_val,
        selected_step=selection['step'],selected_trial=selection['trial'],selection_based_on_full_validation=True,
        selected_adapter_identity=selection['adapter_sha256'],new_test_jobs=test_jobs,total_search_optimizer_steps=steps,
        local_parent_vs_selected_counts=pair_counts,adaptive_after_test_exposure=True,
        current_hpo_storage_bytes=hpo_bytes,storage_limit_bytes=contract['policy']['storage_limit_gib']*1024**3,
        free_e_bytes=shutil.disk_usage('/mnt/e').free,artifact_inventory=inventory,
        limitation='current retained bytes, not a measured peak; published references are cross-implementation; no paired inference against paper')
    dest=args.paper/'adaptive_hpo/fb15k237_2/completion_audit.json'
    queue.write_json(dest,report)
    print(json.dumps({k:v for k,v in report.items() if k!='artifact_inventory'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
