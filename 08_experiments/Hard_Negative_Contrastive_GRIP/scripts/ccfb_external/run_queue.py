"""One exclusive GPU phase per tmux session. State remains visible after tmux exits."""
import fcntl
import os
from pathlib import Path
import json
import subprocess
import sys
import time
import traceback

from common import CODE, DATASETS, GRIP, ROOT, RUN, PLAN, digest, require, save, space

PHASES = {
    'kge': ('kge.py', ('complex', 'rotate')),
    'llm': ('llm.py', ('qwen_plain', 'llama_plain', 'qwen_context', 'llama_context')),
    'bert': ('kgbert.py', ('kgbert',)),
}


def valid(out, script, method, dataset):
    if not (out/'complete.json').is_file():
        return False
    value = json.loads((out/'complete.json').read_bytes())
    require(value['method'] == method and value['dataset'] == dataset and
            value['sha256'] == PLAN['datasets'][dataset]['sha256'], out)
    require(value['source_sha256'] == digest(script) and
            value['data_code_sha256'] == digest(CODE/'common.py'), 'source changed')
    require(value['prediction_sha256'] == digest(out/'predictions_closed_set.jsonl'), out)
    if script.name == 'llm.py':
        require(value['greedy_sha256'] == digest(out/'predictions_correct.jsonl'), out)
    else:
        require(value['checkpoint_sha256'] == digest(out/'best.pt'), out)
    return True


def run(phase):
    script, methods = PHASES[phase]
    jobs = [(m, d) for d in DATASETS for m in methods]
    RUN.mkdir(parents=True, exist_ok=True)
    phase_lock = (RUN/(phase+'.lock')).open('a')
    fcntl.flock(phase_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = dict(phase=phase, start=time.time(), pid=os.getpid(),
                 pending=['/'.join(j) for j in jobs], done=[], failed=[], audit_failed=[])

    def report(status, job=None):
        state.update(status=status, active=job, updated=time.time())
        save(RUN/(phase+'.json'), state)
        print(time.strftime('%F %T %z'), status, job, len(state['done']), state['failed'], flush=True)

    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (GRIP, ROOT/'src', ROOT/'scripts'))),
               TRANSFORMERS_OFFLINE='1', HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
               PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='3', MKL_NUM_THREADS='3',
               CUDA_VISIBLE_DEVICES='0', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    require((CODE/script).is_file(), script)
    report('waiting_for_gpu')
    with (RUN/'gpu.lock').open('a') as gpu:
        fcntl.flock(gpu, fcntl.LOCK_EX)
        for method, dataset in jobs:
            job = '/'.join((method, dataset))
            out = RUN/job
            out.mkdir(parents=True, exist_ok=True)
            try:
                state['free_GiB'] = space()
            except RuntimeError:
                report('disk_reserve', job)
                raise
            state['pending'].remove(job)
            report('running', job)
            with (out/'run.log').open('a') as log:
                def invoke(filename):
                    subprocess.run([sys.executable, '-B', '-u', str(CODE/filename), method, dataset],
                                   env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   check=True, pass_fds=(gpu.fileno(),))
                try:
                    if not valid(out, CODE/script, method, dataset):
                        invoke(script)
                        require(valid(out, CODE/script, method, dataset), out)
                    state['done'].append(job)
                except Exception:
                    traceback.print_exc()
                    state['failed'].append(job)
                    continue
                if (CODE/'audit.py').is_file():
                    try:
                        invoke('audit.py')
                    except Exception:
                        traceback.print_exc()
                        state['audit_failed'].append(job)
        report('incomplete' if state['failed'] or state['audit_failed'] else 'complete')
    return int(state['status'] != 'complete')


if __name__ == '__main__':
    sys.exit(run(sys.argv[1]))
