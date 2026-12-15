"""Recompute CPU results from complete rows. Do not infer significance from aggregate Stage 1 data."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

from common import CODE, DATASETS, PLAN, ROOT, Data, digest, ref, require, save
from prior import evaluate

ARCHIVE = ROOT/'results/archive/ccfb_external_seed2026'
EVIDENCE = ROOT/'results/archive/ccfb_stage1_seed2026/results.json'


def report(folder, data, method):
    job = folder/method/data.name
    meta = json.loads((job/'complete.json').read_bytes())
    pred = job/'predictions_closed_set.jsonl'
    require(meta['method'] == method and meta['config']['device'] == 'cpu'
            and meta['prediction_sha256'] == digest(pred)
            and meta['source_sha256'] == digest(CODE/'kge.py')
            and meta['data_code_sha256'] == digest(CODE/'common.py')
            and meta['checkpoint_sha256'] == digest(job/'best.pt')
            and all(meta[k] == v for k, v in data.info().items()), job)
    validation = json.loads((job/'validation.json').read_bytes())
    best = max(validation, key=lambda x: x['validation_correct'])
    require(best['epoch'] == meta['best_epoch'] and best['validation_correct'] == meta['validation_correct'], job)
    samples = {s['question_id']: s for s in data.splits['test']}
    require(len(pred.read_bytes().splitlines()) == len(samples), pred)
    rows = ref.load_predictions(pred, samples)
    choices = {k: s['candidate_relations'] for k, s in samples.items()}
    correctness, ties = ref.rank_outcomes(rows, choices)
    require(sum(correctness.values()) == meta['all_rows_correct'] and ties == meta['all_rows_top_ties'], job)
    official = {k: rows[k] for k in data.test}
    passed, top_ties = ref.rank_outcomes(official, choices)
    metrics = ref.summarize(passed, data.ids)
    require(metrics['micro_accuracy'] == meta['micro'] and metrics['relation_macro_accuracy'] == meta['macro'], job)
    ranks, coverage = [], defaultdict(list)
    for key, row in official.items():
        scores = row['scores']
        ranks.append(sorted(scores, key=scores.get, reverse=True).index(row['target'][0])+1)
        cold = any(i not in data.seen for i in data.nodes_of(data.test[key]))
        coverage['unseen' if cold else 'seen'].append(passed[key])
    require(len(coverage['unseen']) == meta['cold_test'], job)
    return dict(job=meta, validation=validation, candidate_top1=metrics, top_ties=top_ties,
                exact_label_rank=dict(mrr=sum(1/r for r in ranks)/len(ranks),
                                      hits_at_3=sum(r <= 3 for r in ranks)/len(ranks)),
                endpoint_coverage={k: dict(n=len(v), correct=sum(v)) for k, v in coverage.items()})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cpu', type=Path, required=True)
    for ds in DATASETS:
        p.add_argument('--'+ds, type=Path, required=True)
    args = p.parse_args()
    require(digest(EVIDENCE) == '513cd9b3c3c792f9869f3154500b5d65f7e1683e6b6ff021d77aedf653e902e2', EVIDENCE)
    baseline = json.loads(EVIDENCE.read_bytes())['official']
    records = []

    def add(origin, name, method, stats):
        n, hit = stats['n'], stats['correct']
        by_rel = stats['by_relation'].values()
        require(n == sum(s['n'] for s in by_rel) and hit == sum(s['correct'] for s in by_rel), name)
        macro = sum(s['correct']/s['n'] for s in by_rel) / len(by_rel)
        require(math.isclose(stats['relation_macro_accuracy'], macro) and
                math.isclose(stats['micro_accuracy'], hit/n), name)
        records.append([name, origin, method, n, hit, len(by_rel), hit/n, macro])

    for ds in DATASETS:
        PLAN['datasets'][ds]['evaluation'] = str(getattr(args, ds).resolve())
        data = Data(ds)
        diag = evaluate(data)
        save(ARCHIVE/'diagnostics'/(ds+'.json'), diag)
        for method in ('first_listed', 'most_frequent'):
            add('diagnostic', ds, method, diag[method])
        for method in ('complex', 'rotate'):
            if (args.cpu/method/ds/'complete.json').exists():
                obj = report(args.cpu, data, method)
                save(ARCHIVE/'cpu_replication'/(method+'_'+ds+'.json'), obj)
                add('cpu_replication', ds, method, obj['candidate_top1'])
        for bb in ('Qwen', 'Llama'):
            for arm in ('b1', 'soft_mix_1'):
                add('stage1', ds, bb+'/'+arm, baseline[bb+'/'+ds]['arms'][arm]['candidate_top1'])
    path = ARCHIVE/'closed_set.csv'
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['dataset', 'source', 'method', 'n', 'correct', 'n_relations', 'micro', 'relation_macro'])
        writer.writerows(records)
    tmp.replace(path)
    print('Rechecked', len(records), 'rows. Missing CPU jobs are omitted.')


if __name__ == '__main__':
    main()
