"""CPU-only checks for candidate frequency and position shortcuts, with no entity inputs."""
import argparse
from collections import Counter
import json
from pathlib import Path

from common import DATASETS, Data, PLAN, RUN, digest, ref, require, save, scored


def evaluate(data):
    counts = Counter(r for _, r, _ in data.train)
    all_rows = {}
    candidates = {}
    first = {}
    ranks = {}
    for s in data.splits['test']:
        key = s['question_id']
        choices = candidates[key] = s['candidate_relations']
        row = all_rows[key] = scored(s, [counts[data.rel[r]] for r in choices])
        first[key] = ref.normalize_answer(choices[0]) == ref.normalize_answer(s['answer'])
        scores = row['scores']
        ranks[key] = sorted(scores, key=scores.get, reverse=True).index(s['answer']) + 1
    freq, _ = ref.rank_outcomes(all_rows, candidates)
    keys = data.test
    stats = dict(**data.info(), source_sha256=digest(__file__),
                 first_listed=ref.summarize({k: first[k] for k in keys}, data.ids),
                 most_frequent=ref.summarize({k: freq[k] for k in keys}, data.ids),
                 exact_label_rank=dict(mrr=sum(1/ranks[k] for k in keys)/len(keys),
                                       hits_at_3=sum(ranks[k] <= 3 for k in keys)/len(keys)),
                 top_ties=ref.rank_outcomes({k: all_rows[k] for k in keys}, candidates)[1])
    if data.spec['exclude']:
        stats['all_4944'] = dict(n=len(freq), first_correct=sum(first.values()), frequency_correct=sum(freq.values()))
    return stats


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=DATASETS)
    p.add_argument('--input', type=Path, help='An alternate location for the exact pinned file')
    p.add_argument('--out', type=Path, default=RUN/'diagnostics')
    args = p.parse_args()
    if args.input:
        require(args.dataset and digest(args.input) == PLAN['datasets'][args.dataset]['sha256'], 'wrong input')
        PLAN['datasets'][args.dataset]['evaluation'] = str(args.input.resolve())
    for name in ((args.dataset,) if args.dataset else DATASETS):
        result = evaluate(Data(name))
        save(args.out/(name+'.json'), result)
        print(name, {k: [result[k][i] for i in ('correct', 'n', 'micro_accuracy', 'relation_macro_accuracy')]
                     for k in ('first_listed', 'most_frequent')}, result['top_ties'], result.get('all_4944'))
