"""Question-paired uncertainty and score sensitivity from existing predictions."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np
from scipy.stats import binomtest

ROOT=Path(__file__).resolve().parents[3]
HNG=ROOT/'08_experiments/Hard_Negative_Contrastive_GRIP'
sys.path.insert(0,str(HNG/'src'))
from hard_negative_grip.rerank_audit import rank_fields
OUT=ROOT/'11_paper/artifacts/review_followup_20261126'
SOURCES={}


def source(path):
    path=Path(path)
    SOURCES[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def write_csv(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def paired(rows,left,right,dataset,group='all'):
    n=len(rows)
    assert len({r['question_id'] for r in rows})==n
    lrank=np.array([int(r[left+'_gold_rank']) for r in rows])
    rrank=np.array([int(r[right+'_gold_rank']) for r in rows])
    lc=np.array([int(r[left+'_direct_correct']) for r in rows])
    rc=np.array([int(r[right+'_direct_correct']) for r in rows])
    values=np.stack([lc-rc,(lrank==1).astype(int)-(rrank==1),1/lrank-1/rrank,
                     (lrank<=3).astype(int)-(rrank<=3)],axis=1)
    rng=np.random.default_rng(2026)
    boot=[]
    for begin in range(0,10000,128):
        indices=rng.integers(0,n,size=(min(128,10000-begin),n))
        boot.append(values[indices].mean(axis=1))
    boot=np.concatenate(boot)*100
    result=[]
    for i,metric in enumerate(['direct_EM','H@1','MRR','H@3']):
        lo,hi=np.quantile(boot[:,i],[.025,.975])
        discordant=int(np.count_nonzero(values[:,i]))
        rescue=int(np.sum(values[:,i]>0));regression=int(np.sum(values[:,i]<0))
        p=float(binomtest(rescue,rescue+regression,p=.5).pvalue) if i in (0,1) and discordant else (1.0 if i in (0,1) else None)
        result.append(dict(dataset=dataset,group=group,left=left,right=right,metric=metric,n=n,
                      delta_pp=float(values[:,i].mean()*100),CI95_low_pp=float(lo),CI95_high_pp=float(hi),
                      rescue=rescue,regression=regression,McNemar_exact_p=p,Holm_adjusted_p=None,
                      bootstrap_replicates=10000,bootstrap_seed=2026,
                      scope='fixed trained models; paired question bootstrap, not training-seed uncertainty or equivalence'))
    return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    results=[]
    for dataset,file in [('FB15K237-2','fb_matched_rerank_seed2026/paired_ranks_and_direct.csv'),
                         ('NELL23K','nell23k_source_controls_seed2026/paired_all_methods.csv'),
                         ('WN18RR','wn18rr_source_controls_seed2026/paired_all_methods.csv')]:
        p=source(ROOT/'11_paper/artifacts'/file)
        rows=list(csv.DictReader(p.open(encoding='utf-8-sig')))
        for left,right in [('full','frequency_matched'),('full','random9'),('frequency_matched','random9')]:
            results.extend(paired(rows,left,right,dataset))
        if dataset=='FB15K237-2':
            for group in ['low','middle','high']:
                results.extend(paired([r for r in rows if r['frequency_group']==group],'full','frequency_matched',dataset,group))
    family=[r for r in results if r['McNemar_exact_p'] is not None]
    family.sort(key=lambda r:r['McNemar_exact_p'])
    previous=0.
    for i,r in enumerate(family):
        previous=max(previous,min(1.,r['McNemar_exact_p']*(len(family)-i)))
        r['Holm_adjusted_p']=previous
    write_csv('paired_uncertainty.csv',results)
    scores=[]
    paths=[('llama_FB_fixed','/mnt/e/GRIP-CU/artifacts/llama_four_20261111/fb15k237_2/ranking/sccl/models/sccl/predictions.jsonl'),
           ('llama_FB_adaptive','/mnt/e/GRIP-CU/artifacts/llama_validation_followup_20261117/fb15k237_2/selected/ranking/sccl/models/sccl/predictions.jsonl')]
    for name,filename in paths:
        p=source(filename);records=[json.loads(line) for line in p.open()]
        assert len(records)==10000
        policies={k:[] for k in ['original_mean_clip20','mean_unclipped','sum_unclipped','mean_reverse_ties']}
        clipping_rows,top_tie_rows=0,0
        for r in records:
            raw=r['raw_candidate_scores'];lengths=r['candidate_token_lengths'];gold=r['gold_index']
            audit=rank_fields(r['candidates'],raw,gold,lengths)
            assert audit['gold_rank']==r['gold_rank'] and audit['correct']==r['correct']
            clipped=np.clip(raw,-20,20)
            clipping_rows+=bool(np.any(clipped!=raw));top_tie_rows+=int(np.sum(clipped==max(clipped))>1)
            for key,values,reverse in [('original_mean_clip20',clipped,False),('mean_unclipped',raw,False),
                                       ('sum_unclipped',np.array(raw)*lengths,False),('mean_reverse_ties',clipped,True)]:
                order=sorted(range(len(values)),key=lambda i:(-values[i],-i if reverse else i))
                policies[key].append(order.index(gold)+1)
        for policy,ranks in policies.items():
            ranks=np.array(ranks)
            scores.append(dict(model=name,policy=policy,n=len(ranks),h1_percent=float(np.mean(ranks==1)*100),
                          mrr_percent=float(np.mean(1/ranks)*100),h3_percent=float(np.mean(ranks<=3)*100),
                          clipping_rows=clipping_rows,top_tie_rows=top_tie_rows,
                          scope='CPU transformations of existing tagged-answer scores; no changed-prompt or untagged-token inference'))
    write_csv('llama_fb_score_sensitivity.csv',scores)
    report=dict(status='completed',paired_rows=len(results),McNemar_family_size=len(family),
                bootstrap_seed=2026,bootstrap_replicates=10000,scores=scores,
                source_sha256=SOURCES,training_runs=0,model_inference_runs=0,
                limitations=['question resampling is conditional on fixed models and assumes resampled questions as units',
                             'does not cover graph/query dependence or training-seed variance',
                             'non-significance does not establish equivalence',
                             'existing test exposure; descriptive follow-up, not untouched confirmation',
                             'Holm correction applies jointly to all EM/H@1 tests in this report; bootstrap intervals are pointwise',
                             'score-only tie reversal is not an option-order/prompt robustness experiment'])
    (OUT/'existing_prediction_analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    lines=['# 已有预测的配对统计与评分规则核对','',
           '本次仅CPU汇总既有预测，不训练、不推理。置信区间为固定模型下逐题配对bootstrap，不替代跨种子方差，不作等效证明。',
           '', '| 数据集 | 指标 | Full减配额(pp) | 95%区间(pp) |', '|---|---|---:|---|']
    for r in results:
        if r['group']=='all' and r['left']=='full' and r['right']=='frequency_matched':
            lines.append(f"|{r['dataset']}|{r['metric']}|{r['delta_pp']:+.4f}|[{r['CI95_low_pp']:+.4f}, {r['CI95_high_pp']:+.4f}]|")
    lines+=['','完整比较、频率分层、精确McNemar及Holm校正见`paired_uncertainty.csv`。',
            'Llama–FB原评分重算与保存rank完全一致；平均/总和、裁剪和反向破平局结果见`llama_fb_score_sensitivity.csv`。改变答案标签或题目选项顺序仍需新推理，本表未声称完成。',
            '原文所有单种子、配置选择、WN历史池与55条未核验等限制继续保留。']
    (OUT/'EXISTING_RESULTS.md').write_text('\n'.join(lines)+'\n')
    end=chr(92)*2
    tex=[r'\begin{table}[htbp]',
         r'\caption{固定模型下Full减逐题频率桶配额匹配随机的配对差值及95\%区间，单位为百分点。按题目进行10,000次配对bootstrap，随机种子2026；不覆盖训练种子方差及图内依赖，不是等效检验。WN保留历史候选池与核验限制。}',
         r'\label{tab:quota-paired-uncertainty}',r'\centering\small',r'\begin{tabular}{llrr}',r'\toprule',
         '数据集 & 指标 & Full减配额 & 95\\%区间 '+end,r'\midrule']
    for r in results:
        if r['group']=='all' and r['left']=='full' and r['right']=='frequency_matched' and r['metric'] in ['direct_EM','H@1']:
            label='直接EM' if r['metric']=='direct_EM' else 'H@1'
            tex.append(f"{r['dataset']} & {label} & {r['delta_pp']:+.2f} & [{r['CI95_low_pp']:+.2f}, {r['CI95_high_pp']:+.2f}] "+end)
    tex += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (ROOT/'11_paper/main/tables/frequency_quota_uncertainty.tex').write_text('\n'.join(tex)+'\n')
    print(json.dumps(dict(status='completed',paired_rows=len(results),score_rows=len(scores)),ensure_ascii=False))


if __name__=='__main__':main()
