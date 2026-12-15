"""Check the public summaries with Python 3.11+ using only the standard library."""
import csv
import hashlib
import json
import math
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
ARCHIVE = ROOT/'results/archive/ccfb_external_seed2026'
BASE = ROOT/'results/archive/ccfb_stage1_seed2026/results.json'
PLAN = ROOT/'scripts/ccfb_stage1/inputs.json'


def check(v, description):
    if not v:
        raise ValueError(str(description))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run():
    check(sha(BASE) == '513cd9b3c3c792f9869f3154500b5d65f7e1683e6b6ff021d77aedf653e902e2', BASE)
    check(sha(PLAN) == 'f7e894070acfcabcc73064c4a1186f2eb11c9daf3cf8e25c282f8015f97e6d21', PLAN)
    datasets = json.loads(PLAN.read_bytes())['datasets']
    base = json.loads(BASE.read_bytes())['official']
    expected = {}
    for name, spec in datasets.items():
        obj = json.loads((ARCHIVE/'diagnostics'/(name+'.json')).read_bytes())
        check(obj['dataset'] == name and obj['sha256'] == spec['sha256'] and
              obj['source_sha256'] == sha(CODE/'prior.py') and obj['excluded'] == spec['exclude'], name)
        for key in ('first_listed', 'most_frequent'):
            expected[name, 'diagnostic', key] = obj[key]
        for bb in ('Qwen', 'Llama'):
            for arm in ('b1', 'soft_mix_1'):
                expected[name, 'stage1', bb+'/'+arm] = base[bb+'/'+name]['arms'][arm]['candidate_top1']
    for path in (ARCHIVE/'cpu_replication').glob('*.json'):
        obj = json.loads(path.read_bytes())
        meta = obj['job']
        ds, method = meta['dataset'], meta['method']
        best = max(obj['validation'], key=lambda s: s['validation_correct'])
        check(method in ('complex', 'rotate') and path.stem == method+'_'+ds, path)
        check(meta['config']['device'] == 'cpu' and meta['config']['seed'] == 2026 and
              meta['sha256'] == datasets[ds]['sha256'] and meta['source_sha256'] == sha(CODE/'kge.py')
              and meta['data_code_sha256'] == sha(CODE/'common.py'), path)
        check(meta['validation_correct'] == best['validation_correct'] and meta['best_epoch'] == best['epoch'], path)
        metrics = obj['candidate_top1']
        check(meta['micro'] == metrics['micro_accuracy'] and meta['macro'] == metrics['relation_macro_accuracy'], path)
        for key in ('n', 'correct'):
            check(sum(g[key] for g in obj['endpoint_coverage'].values()) == metrics[key], path)
        check(obj['endpoint_coverage']['unseen']['n'] == meta['cold_test'], path)
        expected[ds, 'cpu_replication', method] = metrics
    with (ARCHIVE/'closed_set.csv').open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        ds = row['dataset']
        stats = expected.pop((ds, row['source'], row['method']))
        n, hits = int(row['n']), int(row['correct'])
        spec = datasets[ds]
        check(n == spec['test_rows'] - int(bool(spec['exclude'])) == stats['n'], row)
        reference = base['Qwen/'+ds]['arms']['b1']['candidate_top1']['by_relation']
        groups = stats['by_relation']
        check({k: v['n'] for k, v in groups.items()} == {k: v['n'] for k, v in reference.items()}, row)
        check(len(groups) == stats['n_test_relations'] == int(row['n_relations']), row)
        check(hits == stats['correct'] == sum(v['correct'] for v in groups.values()), row)
        check(n == sum(v['n'] for v in groups.values()), row)
        check(float(row['micro']) == stats['micro_accuracy'] == hits/n, row)
        macro = sum(v['correct']/v['n'] for v in groups.values()) / len(groups)
        check(math.isclose(float(row['relation_macro']), macro, abs_tol=1e-13)
              and math.isclose(stats['relation_macro_accuracy'], macro, abs_tol=1e-13), row)
    check(not expected, expected.keys())
    print('Verified 8 diagnostics, 16 Stage 1 references and', len(rows)-24, 'of 8 CPU runs.')


if __name__ == '__main__':
    run()
