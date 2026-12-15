"""Recheck every row and compare to the archived Stage 1 outcomes, without GPU access."""
from pathlib import Path
import json
import sys

from common import Data, ROOT, S1, RUN, PLAN, CONFIG, ref, digest, require, save

EVIDENCE = S1/'evidence/results.json'
SHA = '513cd9b3c3c792f9869f3154500b5d65f7e1683e6b6ff021d77aedf653e902e2'
sys.path.insert(0, str(CONFIG.parent))
require(Path.cwd() == ROOT, 'Run in Hard_Negative_Contrastive_GRIP')
require(digest(CONFIG.parent/'analyze.py') ==
        '9692547e311111c10f1edd60cdc1adb0802dfe62b20b8273f8d57f900a1f6ff2', 'Stage 1 audit changed')
import analyze as stage1


def strata(outcomes, cold):
    result = {}
    for label, flag in [('seen', False), ('unseen', True)]:
        rows = [v for k, v in outcomes.items() if cold[k] == flag]
        result[label] = dict(n=len(rows), correct=sum(rows),
                             micro=sum(rows)/len(rows) if rows else None)
    return result


def audit(method, dataset):
    out = RUN/method/dataset
    meta = json.loads((out/'complete.json').read_bytes())
    data = Data(dataset)
    require(meta['method'] == method and all(meta[k] == v for k, v in data.info().items()), method)
    require(digest(EVIDENCE) == SHA, EVIDENCE)
    previous = json.loads(EVIDENCE.read_bytes())['official']
    samples, relations, candidates, labels, vocab = stage1.dataset(dataset)
    require(all(relations[k] == data.ids[k] for k in data.test), dataset)
    cold = {k: any(i not in data.seen for i in data.nodes_of(s)) for k, s in data.test.items()}

    def read(path, sha):
        require(digest(path) == sha, path)
        return stage1.checked_rows(path, samples)

    def official(rows):
        return {k: rows[k] for k in data.test}

    result = dict(job=meta, stage1_sha256=SHA, audit_sha256=digest(__file__),
                  direction='Stage 1 minus external', paired={}, endpoint_coverage={})
    outcomes, oov = {}, {}
    llm = 'greedy_sha256' in meta
    if llm:
        gen = read(out/'predictions_correct.jsonl', meta['greedy_sha256'])
        gstats, outcomes['greedy'], _, oov = stage1.greedy_audit(official(gen), labels, vocab, relations)
        result.update(gstats)
    closed = read(out/'predictions_closed_set.jsonl', meta['prediction_sha256'])
    stats, outcomes['candidate_top1'] = stage1.ranking(official(closed), candidates, relations, oov)
    result.update({k: v for k, v in stats.items() if llm or k in ('candidate_top1', 'exact_label_rank', 'ties_at_top')})
    if llm:
        result['greedy_to_closed'] = stage1.effect(outcomes['greedy'], outcomes['candidate_top1'],
                                                   result['greedy'], result['candidate_top1'])
    else:
        require(stats['candidate_top1']['micro_accuracy'] == meta['micro'] and
                stats['candidate_top1']['relation_macro_accuracy'] == meta['macro'], method)
    if data.spec['exclude']:
        raw_stats, _ = stage1.ranking(closed, candidates, relations, {})
        extra = dict(candidate_top1=raw_stats['candidate_top1'], exact_label_rank=raw_stats['exact_label_rank'])
        if llm:
            extra.update(stage1.greedy_audit(gen, labels, vocab, relations)[0])
        result['all_4944'] = extra
    for protocol, left in outcomes.items():
        result['endpoint_coverage'][protocol] = strata(left, cold)
    for m in PLAN['models']:
        bb, arm = m['backbone'], m['arm']
        if m['dataset'] != dataset or arm not in ref.ARMS or (llm and not method.startswith(bb.lower()+'_')):
            continue
        prior = previous[bb+'/'+dataset]['arms'][arm]
        for protocol, left in outcomes.items():
            if protocol == 'greedy':
                rows = read(ROOT/m['greedy'], m['greedy_sha256'])
                right = stage1.greedy_audit(official(rows), labels, vocab, relations)[1]
            else:
                rows = read(ROOT/prior['closed_file'], prior['closed_sha256'])
                right = ref.rank_outcomes(official(rows), candidates)[0]
            require(ref.summarize(right, relations) == prior[protocol], (bb, arm, protocol))
            effect = stage1.effect(left, right, result[protocol], prior[protocol])
            effect['stage1_endpoint_coverage'] = strata(right, cold)
            result['paired']['/'.join((bb, arm, protocol))] = effect
    require(len(result['paired']) == 4, 'Missing Stage 1 comparison')
    save(out/'audit.json', result)
    print('audited', method, dataset, {p: result[p]['micro_accuracy'] for p in outcomes}, flush=True)


if __name__ == '__main__':
    if len(sys.argv) == 1:
        for path in sorted(RUN.glob('*/*/complete.json')):
            audit(*path.parent.relative_to(RUN).parts)
    else:
        audit(*sys.argv[1:])
