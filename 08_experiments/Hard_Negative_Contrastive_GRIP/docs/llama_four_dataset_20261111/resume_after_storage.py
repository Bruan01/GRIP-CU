from pathlib import Path
import json,time,shutil,hashlib,subprocess,shlex,datetime
root=Path('/mnt/c/users/administrator/desktop/实验/grip-cu');r=Path('/home/kieran/grip-cu-runs/llama_four_20261111');doc=root/'08_experiments/Hard_Negative_Contrastive_GRIP/docs/llama_four_dataset_20261111'
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
try:
 while True:
  v=json.loads((doc/'c_to_e_deduplicated_relocation.json').read_text())
  write(r/'storage_recovery_wait.json',dict(status='waiting_for_verified_relocation',completed_files=len(v['files']),planned_files=len(v['planned_files']),at=time.time()))
  if v['status']=='completed':break
  time.sleep(30)
 assert shutil.disk_usage('/mnt/c').free>24*1024**3,'need 24GiB C after verified migration'
 assert shutil.disk_usage('/mnt/e').free>12*1024**3,'E reserve insufficient'
 for x in v['files']:assert Path(x['original']).is_symlink() and Path(x['original']).resolve()==Path(x['destination']).resolve()
 work=Path('/mnt/e/GRIP-CU/artifacts/llama_four_20261111/wn18rr/s1');assert not list(work.glob('trainer_s1/checkpoint-*')) and not (work/'s1_adapter').exists()
 rec=r/'recovery/c_transient_9gib_attempt';rec.mkdir(parents=True,exist_ok=False)
 for n in ['status.json','controller.log','watchdog.json','alerts.jsonl','contract.json']:
  if (r/n).exists():shutil.copy2(r/n,rec/n)
 shutil.move(str(r/'logs/wn18rr_s1.log'),str(rec/'wn18rr_s1.log'))
 c=json.loads((r/'contract.json').read_text());rel='08_experiments/Hard_Negative_Contrastive_GRIP/scripts/run_llama_four_datasets.py'
 shutil.copy2(r/'code_snapshot'/rel,rec/'controller_before.py');shutil.copy2(root/rel,r/'code_snapshot'/rel)
 for f in c['source_files']:
  if f['path']==rel:f['sha256']=sha(root/rel)
 c['source_digest']=hashlib.sha256(json.dumps(c['source_files'],sort_keys=True).encode()).hexdigest()
 c['c_peak_recovery']=dict(at=datetime.datetime.now().astimezone().isoformat(),observed_c_free_before_bytes=10425008128,observed_c_free_min_bytes=692277248,startup_c_reserve_gib=20,save_steps=1,save_total_limit=1,relocation_receipt_sha256=sha(doc/'c_to_e_deduplicated_relocation.json'),recovery_mode='fresh same-budget restart; no new optimizer update after last restart',failure_evidence=str(rec))
 for p in [r/'contract.json',doc/'campaign_contract.json']:write(p,c)
 write(doc/'c_peak_recovery.json',c['c_peak_recovery'])
 for f in c['source_files']:assert sha(r/'code_snapshot'/f['path'])==f['sha256']
 cmd=['/home/kieran/miniconda3/envs/guardenv/bin/python','-u',str(root/rel)]
 subprocess.run(['tmux','new-session','-d','-s','llama_four_20261111','exec '+shlex.join(cmd)+' > '+shlex.quote(str(r/'controller.log'))+' 2>&1'],check=True)
 pid=int(subprocess.check_output(['tmux','display-message','-p','-t','llama_four_20261111','#{pane_pid}'],text=True).strip())
 launch=dict(status='restarted_after_verified_C_relocation',pid=pid,session='llama_four_20261111',controller_argv=cmd,contract_sha256=sha(r/'contract.json'),training_complete=False,performance_results_available=False,run_dir=str(r))
 for p in [r/'launch.json',root/'11_paper/artifacts/llama_four_seed2026/RUNNING.json']:write(p,launch)
 write(r/'status.json',dict(stage='initializing_C_peak_recovery',status='running',pid=pid,at=datetime.datetime.now().astimezone().isoformat()))
 watch=root/'08_experiments/Hard_Negative_Contrastive_GRIP/scripts/watch_llama_campaign.py'
 subprocess.run(['tmux','new-session','-d','-s','llama_watch_20261111',shlex.join([cmd[0],'-u',str(watch)])+' > '+shlex.quote(str(r/'watch.log'))+' 2>&1'],check=True)
 write(r/'storage_recovery_wait.json',dict(status='completed_controller_restarted',pid=pid,at=time.time()))
except BaseException as e:write(r/'storage_recovery_wait.json',dict(status='failed',error=repr(e),at=time.time()));raise
