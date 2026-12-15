"""Fixed GRIP questions shared by all external baselines."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
GRIP = ROOT.parent / 'RecurrentGRIP/v1_1_nell23k_first_2026-08-29/grip-exp'
RUN = ROOT / 'results/runs/ccfb_external_seed2026'
S1 = ROOT / 'results/runs/ccfb_stage1_closed_set_seed2026'
SEED = 2026
DATASETS = ('wn18rr', 'fb15k237', 'nell23k', 'codexm')
CONFIG = ROOT / 'scripts/ccfb_stage1/inputs.json'
if not CONFIG.exists():
    CONFIG = S1 / 'code/inputs.json'
PLAN_SHA = 'f7e894070acfcabcc73064c4a1186f2eb11c9daf3cf8e25c282f8015f97e6d21'


def require(ok, why):
    if not ok:
        raise ValueError(str(why))


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    tmp.replace(path)


def space():
    free = shutil.disk_usage(ROOT).free
    if free < 8 * 1024**3:
        raise RuntimeError('Disk reserve below 8 GiB; resume when space is available.')
    return round(free / 1024**3, 2)


require(digest(CONFIG) == PLAN_SHA, CONFIG)
PLAN = json.loads(CONFIG.read_bytes())
REF = ROOT / PLAN['reference']
if not REF.is_dir():
    REF = CONFIG.parent / 'reference'
require(digest(REF / 'compare_candidate_scores.py') ==
        PLAN['reference_code_sha256'][PLAN['reference']+'/compare_candidate_scores.py'], 'reference changed')
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts'), str(GRIP), str(REF)]
import compare_candidate_scores as ref
from hard_negative_grip.candidates import parse_listed_relations


class Data:
    def __init__(self, name):
        self.name = name
        self.spec = spec = PLAN['datasets'][name]
        source = ROOT / spec['evaluation']
        require(digest(source) == spec['sha256'], source)
        self.record = json.loads(source.read_bytes())
        graph = self.record['graph']
        self.nodes = graph['node_list']
        self.labels = sorted({e[1] for e in graph['edge_list']})
        self.rel = {s: i for i, s in enumerate(self.labels)}
        self.train = []
        for (h, t), (x, r, y) in zip(graph['edge_index'], graph['edge_list'], strict=True):
            require(self.nodes[h] == x and self.nodes[t] == y, 'train ID/text mismatch')
            self.train.append((h, self.rel[r], t))
        self.seen = {v for h, _, t in self.train for v in (h, t)}
        self.node_ids = {n: i for i, n in enumerate(self.nodes)}
        if name == 'nell23k':
            require(len(self.nodes) == len(self.node_ids), 'NELL node labels are ambiguous')
        self.splits = {s: ref.eval_samples(self.record, [s]) for s in ('validation', 'test')}
        ids = set()
        for rows in self.splits.values():
            for s in rows:
                key, names = s['question_id'], s['candidate_relations']
                require(key not in ids and s['answer'] in names, key)
                require(len(names) == len(set(names)) == spec['candidates'] and
                        set(names) <= self.rel.keys() and names == parse_listed_relations(s['question']), key)
                ids.add(key)
                h, t = self.nodes_of(s)
                for i, field in [(h, 'source_node'), (t, 'target_node')]:
                    require(i == -1 or self.nodes[i] == s[field], key)
        require(len(self.splits['test']) == spec['test_rows'], 'test size')
        self.test = {s['question_id']: s for s in self.splits['test'] if s['question_id'] != spec['exclude']}
        require(len(self.test) == spec['test_rows'] - int(bool(spec['exclude'])), 'exclusion')
        self.ids = {k: s['source_relation_id'] if name != 'nell23k' else s['answer']
                    for k, s in self.test.items()}

    def nodes_of(self, sample):
        if self.name == 'nell23k':
            return tuple(self.node_ids.get(sample[k], -1) for k in ('source_node', 'target_node'))
        return tuple(sample['node_indices'])

    def info(self):
        return dict(dataset=self.name, sha256=self.spec['sha256'], train_edges=len(self.train),
                    train_labels=len(self.labels), n_validation=len(self.splits['validation']),
                    n_test=len(self.test), excluded=self.spec['exclude'], choices=self.spec['candidates'],
                    cold_test=sum(any(i not in self.seen for i in self.nodes_of(s)) for s in self.test.values()),
                    test_relations=len(set(self.ids.values())))


def scored(s, scores):
    names = s['candidate_relations']
    values = dict(zip(names, map(float, scores), strict=True))
    pred = max(values, key=values.get)
    gold = s['answer']
    return dict(question_id=s['question_id'], split=s['split'], target=[gold], question=s['question'],
                scores=values, response=pred, correct=ref.normalize_answer(pred) == ref.normalize_answer(gold),
                in_list=True, candidate_valid=True, gold_score=values[gold])


def finish_ranker(data, out, scores, meta):
    rows = [scored(s, v) for s, v in zip(data.splits['test'], scores, strict=True)]
    answers, ties = ref.rank_outcomes({r['question_id']: r for r in rows},
                                      {s['question_id']: s['candidate_relations'] for s in data.splits['test']})
    pred = out / 'predictions_closed_set.jsonl'
    ref.write_jsonl(pred, rows)
    metrics = ref.summarize({k: answers[k] for k in data.test}, data.ids)
    result = dict(**data.info(), **meta, prediction_sha256=digest(pred),
                  micro=metrics['micro_accuracy'], macro=metrics['relation_macro_accuracy'],
                  all_rows_top_ties=ties, all_rows_correct=sum(answers.values()))
    save(out / 'complete.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    for name in DATASETS:
        print(Data(name).info(), flush=True)
