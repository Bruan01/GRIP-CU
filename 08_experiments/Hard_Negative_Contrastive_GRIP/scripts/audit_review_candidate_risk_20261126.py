"""Read-only known-positive overlap audit. Held-out data never affects training."""
from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import re
import sys

ROOT=Path(__file__).resolve().parents[3]
HNG=ROOT/'08_experiments/Hard_Negative_Contrastive_GRIP'
sys.path[:0]=[str(HNG/'src'),str(HNG/'scripts'),str(ROOT/'13_base_method/grip-exp')]
from hard_negative_grip.task_file import known_pair_relations,load_graph_record
from grip.relation_cecr import parse_relation_candidates
from evaluation.utils import normalize_answer
OUT=ROOT/'11_paper/artifacts/review_followup_20261126'
SOURCES={}


def source(p):
    p=Path(p);h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    SOURCES[str(p)]=h.hexdigest();return p


def read(p):return json.loads(source(p).read_text())
def rows(p):
    with source(p).open() as f:return [json.loads(line) for line in f]


def write_csv(filename,records):
    with (OUT/filename).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)


def pair_from_question(question,index,aliases):
    # Audit-only parsing of original option questions; no training parser change.
    text=re.split(r'Selected from the following candidate answers:',question,flags=re.I)[0].strip().rstrip('?').strip()
    match=re.search(r'relation between\s+(.*)',text,re.I|re.S)
    if not match:return None
    body=match.group(1)
    strip=lambda s:re.sub(r'^(?:word\s+node|node)\s+','',s.strip(),flags=re.I).strip()
    matches=set()
    for boundary in re.finditer(r'\s+and\s+',body,re.I):
        candidate=(strip(body[:boundary.start()]).casefold(),strip(body[boundary.end():]).casefold())
        if candidate in index:matches.add(index[candidate])
        else:
            normalized=tuple(s.rstrip(' ,.;') for s in candidate)
            if len(aliases.get(normalized,set()))==1:matches.update(aliases[normalized])
    return next(iter(matches)) if len(matches)==1 else None


def write_paper_tables(summary,option_summary):
    end=chr(92)*2
    names={'full':'Full','random9':'Uniform','frequency_matched':'配额随机','frequency_only':'全局频次比例'}
    dataset_labels={'fb15k237_2':'FB15K237-2','nell23k':'NELL23K','wn18rr':'WN18RR','codexm':'CoDEx-M'}
    tex=[r'\begin{table}[htbp]',r'\caption{训练负候选的已知正例重叠诊断。按既有映射关系文本与实体描述核对；未核验槽位不计作通过。持出信息只用于本次审计，不改变训练候选。}',
         r'\label{tab:train-positive-overlap}',r'\centering\small',r'\begin{tabular}{llrrrr}',r'\toprule',
         '数据集 & 候选来源 & 已核验槽位 & 未核验槽位 & 训练正例命中 & 持出正例命中 '+end,r'\midrule']
    for r in summary:
        tex.append(' & '.join(map(str,[dataset_labels[r['dataset']],names[r['method']],r['verified_pair_slots'],r['unresolved_pair_slots'],r['train_known_hits'],r['heldout_known_hits']]))+' '+end)
    tex += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (ROOT/'11_paper/main/tables/train_positive_overlap.tex').write_text('\n'.join(tex)+'\n')
    tex=[r'\begin{table}[htbp]',r'\caption{测试选项中的其他已知正例审计。CoDEx-M用原始三元组ID元数据，其余图用已有实体文本及唯一后缀规范化匹配。清洁子集仅表示已核验目标且选项未命中其他已知正例；不确认未知关系为假。}',
         r'\label{tab:test-positive-overlap}',r'\centering\small',r'\begin{tabular}{lrrrr}',r'\toprule',
         '数据集 & 全部题目 & 实体对未核验 & 含其他已知正例 & 已知标签清洁子集 '+end,r'\midrule']
    for r in option_summary:
        tex.append(' & '.join(map(str,[dataset_labels[r['dataset']],r['n'],r['unresolved_pair_rows'],r['rows_with_other_known_positive'],r['clean_known_label_rows']]))+' '+end)
    tex += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (ROOT/'11_paper/main/tables/test_positive_overlap.tex').write_text('\n'.join(tex)+'\n')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    base=Path('/home/kieran/grip-cu-runs')
    specs=[('fb15k237_2',base/'fb_random9_control_20261105_seed2026',
              [('full','reference/counterfactual_bank.jsonl'),('random9','bank/random9.jsonl')]),
           ('nell23k',base/'nell23k_source_controls_20261107_seed2026',
              [('full','reference/full_bank.jsonl'),('random9','bank/random9.jsonl'),('frequency_matched','bank/frequency_matched.jsonl')]),
           ('wn18rr',base/'wn18rr_source_controls_20261107_seed2026',
              [('full','reference/full_bank.jsonl'),('random9','bank/random9.jsonl'),('frequency_matched','bank/frequency_matched.jsonl')]),
           ('codexm',HNG/'results/hpo/stage2_three_dataset_20261030/codexm/assets',
              [('full','k9/counterfactual_bank.jsonl')])]
    summary=[];option_summary=[];option_rows=[];details=[];clean_metrics=[]
    for dataset,run,banks in specs:
        raw=ROOT/f'04_benchmark/data/{dataset}/raw'
        relation=raw/'rel2text.json';relation=relation if relation.exists() else None
        entity=(run/'inputs/entity2text_train.txt' if dataset=='fb15k237_2' else raw/'entity2text.txt' if dataset in ['wn18rr','codexm'] else None)
        for name in ['train','valid','test']:source(raw/(name+'.txt'))
        if relation:source(relation)
        if entity:source(entity)
        known={name:known_pair_relations(raw,splits=(name,),relation_text_file=relation,entity_text_file=entity) for name in ['train','valid','test']}
        all_known=defaultdict(set)
        for split in known.values():
            for pair,labels in split.items():all_known[pair].update(labels)
        index={(a.casefold(),b.casefold()):(a,b) for a,b in all_known}
        aliases=defaultdict(set)
        for a,b in all_known:aliases[(a.casefold().rstrip(' ,.;'),b.casefold().rstrip(' ,.;'))].add((a,b))
        train_index={(a.casefold(),b.casefold()):(a,b) for a,b in known['train']}
        bank_records=[(method,rows(run/name)) for method,name in banks]
        if dataset=='fb15k237_2':
            for method,name in [('frequency_matched','fb_frequency_matched_control_seed2026'),('frequency_only','fb_frequency_only_control_seed2026')]:
                p=Path(read(ROOT/f'11_paper/artifacts/{name}/evidence_index.json')['run_dir'])
                bank_records.append((method,rows(p/f'bank/{method}.jsonl')))
        metadata=(run/'reference/metadata.json' if dataset=='fb15k237_2' else run/'k9/metadata.json' if dataset=='codexm' else run/'reference/full_bank_metadata.json')
        scores=source(Path(read(metadata)['score_path']))
        target_ids={r['question_id'] for r in bank_records[0][1]}
        pairs={}
        with scores.open() as f:
            for line in f:
                m=re.match(r'\s*\{\s*"qa_id"\s*:\s*"([^"]+)"',line)
                if m and m.group(1) in pairs:continue
                z=json.loads(line);qid=z['qa_id']
                if qid in target_ids:
                    pair=(z.get('head_entity'),z.get('tail_entity'))
                    pairs[qid]=train_index.get(tuple(str(v).casefold() for v in pair)) if all(pair) else None
                if len(pairs)==len(target_ids):break
        assert set(pairs)==target_ids, 'Training pair metadata incomplete.'
        for method,bank in bank_records:
            assert {r['question_id'] for r in bank}==target_ids
            total=known_slots=unknown_slots=train_hit=heldout_hit=affected=alias_only=0
            for r in bank:
                qid=r['question_id'];neg=r['negative_relations'];assert len(neg)==9 and len(set(neg))==9
                total+=len(neg);pair=pairs[qid]
                if pair is None:
                    unknown_slots+=len(neg);details.append(dict(dataset=dataset,method=method,question_id=qid,status='unverified_entity_pair',slots=len(neg)));continue
                known_slots+=len(neg);train_labels=known['train'].get(pair,set());hold=known['valid'].get(pair,set())|known['test'].get(pair,set())
                tr=[r for r in neg if r in train_labels];hr=[r for r in neg if r in hold]
                ambiguous=[r for r in neg if r not in hold and normalize_answer(r) in {normalize_answer(t) for t in hold}]
                train_hit+=len(tr);heldout_hit+=len(hr);affected+=bool(hr);alias_only+=len(ambiguous)
                if tr or hr or ambiguous:details.append(dict(dataset=dataset,method=method,question_id=qid,status='known_or_alias_overlap',train=tr,heldout=hr,normalized_alias_only=ambiguous))
            summary.append(dict(dataset=dataset,method=method,QA=len(bank),candidate_slots=total,verified_pair_slots=known_slots,
                unresolved_pair_slots=unknown_slots,train_known_hits=train_hit,heldout_known_hits=heldout_hit,
                heldout_hit_percent_verified_slots=100*heldout_hit/known_slots if known_slots else None,
                QA_with_heldout_overlap=affected,normalized_alias_only_slots=alias_only,
                identity_scope='exact mapped surface labels; unresolved entities are not assumed negative'))
        testfile=source(ROOT/f'04_benchmark/data/{dataset}/processed/processed_test.json');payload=load_graph_record(testfile)
        raw_id_truth=defaultdict(set)
        if dataset=='codexm':
            for split in ['train','valid','test']:
                for key,values in known_pair_relations(raw,splits=(split,),relation_text_file=relation).items():raw_id_truth[key].update(values)
        questions=payload['questions'];answers=payload['answers'];clean=set();unresolved=extra_rows=gold_unknown=0
        prefix=payload.get('id','0')
        for i,(q,gold) in enumerate(zip(questions,answers)):
            question=q[0] if isinstance(q,(list,tuple)) else q
            pair=pair_from_question(question,index,aliases);targets=gold if isinstance(gold,list) else [gold]
            target_norm={normalize_answer(str(t)) for t in targets}
            choices=parse_relation_candidates(question)
            truth=all_known.get(pair,set()) if pair else set()
            if dataset=='codexm' and payload.get('question_metadata'):
                triple=payload['question_metadata'][i]['triple_ids']
                pair=(triple[0],triple[2]);truth=raw_id_truth[pair]
            target_known=bool(target_norm & {normalize_answer(t) for t in truth})
            extra=[r for r in choices if normalize_answer(r) not in target_norm and r in truth]
            qid=f'{prefix}:test:{i}'
            unresolved+=pair is None;gold_unknown+=pair is not None and not target_known;extra_rows+=bool(extra)
            valid=pair is not None and target_known and not extra
            if valid:clean.add(qid)
            option_rows.append(dict(dataset=dataset,question_id=qid,pair_resolved=pair is not None,target_known=target_known,
                                    additional_known_positive_options=len(extra),clean_under_known_labels=valid))
        option_summary.append(dict(dataset=dataset,n=len(questions),unresolved_pair_rows=unresolved,
             resolved_but_gold_not_confirmed=gold_unknown,rows_with_other_known_positive=extra_rows,
             clean_known_label_rows=len(clean),note='absence of known overlaps is not proof of negative truth; mapped-label audit'))
        if dataset!='codexm':
            paired_file=ROOT/'11_paper/artifacts'/('fb_matched_rerank_seed2026/paired_ranks_and_direct.csv' if dataset=='fb15k237_2' else dataset+'_source_controls_seed2026/paired_all_methods.csv')
            records=list(csv.DictReader(source(paired_file).open(encoding='utf-8-sig')))
            subset=[r for r in records if r['question_id'] in clean]
            for method in ['full','random9','frequency_matched']:
                n=len(subset)
                clean_metrics.append(dict(dataset=dataset,method=method,n=n,direct_EM_percent=100*sum(int(r[method+'_direct_correct']) for r in subset)/n if n else None,
                    h1_percent=100*sum(int(r[method+'_gold_rank'])==1 for r in subset)/n if n else None,
                    mrr_percent=100*sum(1/int(r[method+'_gold_rank']) for r in subset)/n if n else None,
                    h3_percent=100*sum(int(r[method+'_gold_rank'])<=3 for r in subset)/n if n else None,
                    scope='post-hoc known-label clean subset; excludes unresolved pairs; not an untouched test'))
        print(dataset,'training banks',len(bank_records),'test audit',option_summary[-1],flush=True)
    write_csv('training_candidate_positive_overlap.csv',summary)
    write_csv('test_option_positive_overlap.csv',option_summary)
    write_csv('test_option_audit_rows.csv',option_rows)
    write_csv('known_label_clean_subset_metrics.csv',clean_metrics)
    (OUT/'candidate_risk_details.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in details))
    report=dict(status='completed_with_identity_limits',source_sha256=SOURCES,training=summary,test_options=option_summary,
       training_data_or_banks_modified=False,heldout_data_used_for_training=False,new_training_runs=0,
       caveats=['surface-text identity audit, not full raw-ID disambiguation','unresolved entities remain unverified',
                'absence of an observed positive is not confirmed falsity','known-clean subset is post-hoc diagnostic only'])
    (OUT/'candidate_risk_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    write_paper_tables(summary,option_summary)


if __name__=='__main__':
    if '--tables-only' in sys.argv:
        report=json.loads((OUT/'candidate_risk_audit.json').read_text());write_paper_tables(report['training'],report['test_options'])
    else:main()
