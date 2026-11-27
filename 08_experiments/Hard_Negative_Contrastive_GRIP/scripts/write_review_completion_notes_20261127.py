"""Write one completion note per validated reviewer-follow-up slice."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import argparse
import hashlib
import json
import os
import time

ROOT=Path(os.environ.get('SC_REVIEW_REPO_ROOT',Path(__file__).resolve().parents[3]))
RUN=Path('/home/kieran/grip-cu-runs/sccl_review_followup_20261126')
RESULTS=ROOT/'11_paper/artifacts/review_followup_20261126'
NOTES=ROOT/'实验补充11.27'


def read(p):return json.loads(p.read_text())
def atomic(p,text):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');tmp.write_text(text,encoding='utf-8');tmp.replace(p)


def update():
    contract=read(RUN/'contract.json');state=read(RUN/'status.json') if (RUN/'status.json').exists() else {'status':'preparing'}
    completed=[]
    for i,job in enumerate(contract['jobs'],1):
        p=RESULTS/'completed_slices'/(job['id']+'.json')
        if not p.exists():continue
        evidence=read(p)
        assert evidence['job']==job['id']
        stage=read(RUN/'stages'/(job['id']+'.json'))
        assert stage['status']=='completed'
        filename=f"GPU{i:02d}_{job['id']}.md";target=NOTES/filename
        if not target.exists():
            timestamp=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
            lines=['# '+job['id'],'','状态：已完成并通过本阶段验证。','记录时间：'+timestamp,'',
                   '- 数据集：'+job['dataset'],'- 任务：'+job['mode'],
                   '- 实际耗时：'+f"{stage['elapsed_seconds']/3600:.3f}小时",'','## 实际结果','']
            for key in ['n','direct_em_percent','h1_percent','mrr_percent','h3_percent','optimizer_steps']:
                if key in evidence:
                    value=evidence[key]
                    lines.append(f'- {key}：{value:.8f}' if isinstance(value,float) else f'- {key}：{value}')
            lines+=['','## 验证和边界','',
                    '本记录只对应上列已完成阶段；训练完成不等于测试完成，直接EM与重排分开，未测指标不填值。',
                    '所有结果为seed2026固定本地协议；不声称等FLOPs、跨种子稳定性或结构独立因果收益。',
                    '评测阶段已核对完整样本数；重排另核对逐题候选分数、排名和原选项；训练核对实际32优化步。',
                    '','## 产物','',f'- 本阶段结果：`{p}`',f'- 运行记录：`{RUN / "stages" / (job["id"]+".json")}`',
                    f'- 模型/评测工作目录：`{job["output"]}`',f'- 日志：`{RUN / "logs" / (job["id"]+".log")}`',
                    f'- 结果文件SHA256：`{hashlib.sha256(p.read_bytes()).hexdigest()}`',
                    '','模型权重保留原位置，不复制进本文件夹。']
            atomic(target,'\n'.join(lines)+'\n')
        completed.append(filename)
    lines=['# 实验补充11.27进度索引','',
           '此文件为运行进度，不是实验完成声明。只有独立完成记录才表示相应任务已验证完成。','',
           '当前队列状态：'+state.get('status','unknown'),
           '当前阶段：'+state.get('job','—'),f'GPU阶段已完成：{len(completed)}/{len(contract["jobs"])}','',
           '## 已有完成记录','']
    for p in sorted(NOTES.glob('*.md')):
        is_stage_note=p.name.startswith('GPU') or (not p.name.startswith('00_') and len(p.name)>3 and p.name[:2].isdigit() and p.name[2]=='_')
        if is_stage_note:
            lines.append(f'- [{p.stem}]({p.name})')
    prompt=NOTES/'PROMPT_论文写作_回应审稿意见.md'
    if prompt.exists():
        lines+=['','## 写作材料','',f'- [{prompt.stem}]({prompt.name})']
    direction=NOTES/'PLAN_补实验方向调整_20261127.md'
    if direction.exists():
        lines+=['','## 实验方向更新','',f'- [{direction.stem}]({direction.name})']
    batch_summary=NOTES/'SUMMARY_首批12阶段补评测完成.md'
    if batch_summary.exists():
        lines+=['','## 批次总结','',f'- [{batch_summary.stem}]({batch_summary.name})']
    lines+=['','计划与队列：`11_paper/artifacts/review_followup_20261126/campaign_contract.json`。',
            '日志与状态：`/home/kieran/grip-cu-runs/sccl_review_followup_20261126/`。',
            ('首批12阶段已完成；第二阶段频率×难度匹配及CoDEx来源对照尚未启动。' if state.get('status')=='completed' else
             '当前队列按状态文件继续执行；更多条件匹配、HPO和种子未冒充已执行。')]
    atomic(NOTES/'00_进度索引.md','\n'.join(lines)+'\n')
    if state.get('status')=='failed':
        atomic(NOTES/'运行异常_未标记完成.md','# 运行异常\n\n以下是未完成任务的失败状态，不记为完成：\n\n```json\n'+json.dumps(state,ensure_ascii=False,indent=2)+'\n```\n')
    return state.get('status')


def main():
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');a=p.parse_args()
    while True:
        status=update()
        if not a.watch or status in ['completed','failed']:break
        time.sleep(15)


if __name__=='__main__':main()
