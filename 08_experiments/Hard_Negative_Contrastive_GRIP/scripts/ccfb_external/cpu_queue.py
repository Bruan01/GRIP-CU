"""Low-priority CPU replication with disjoint outputs, never merged with CUDA scores."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import fcntl
import json
import os
from pathlib import Path
import time
import traceback

import torch
import kge
from common import CODE, DATASETS, PLAN, digest, require, save, space

ORDER = ('nell23k', 'wn18rr', 'fb15k237', 'codexm')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    for ds in DATASETS:
        p.add_argument('--'+ds, type=Path, required=True)
    args = p.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root/'cpu.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    for ds in DATASETS:
        path = getattr(args, ds)
        require(digest(path) == PLAN['datasets'][ds]['sha256'], ds)
        PLAN['datasets'][ds]['evaluation'] = str(path.resolve())
    state = dict(start=time.time(), pid=os.getpid(), status='running', done=[], failed=[],
                 pending=[method+'/'+ds for ds in ORDER for method in kge.SETTINGS])
    for job in state['pending'].copy():
        method, ds = job.split('/')
        state.update(active=job, updated=time.time(), free_GiB=space())
        state['pending'].remove(job)
        save(root/'cpu.json', state)
        out = root/job
        out.mkdir(parents=True, exist_ok=True)
        print(time.strftime('%F %T %z'), job, flush=True)
        with (out/'run.log').open('a') as f, redirect_stdout(f), redirect_stderr(f):
            try:
                if not (out/'complete.json').exists():
                    kge.run(method, ds, device='cpu', output_root=root)
                info = json.loads((out/'complete.json').read_bytes())
                require(info['method'] == method and info['dataset'] == ds and info['config']['device'] == 'cpu'
                        and info['source_sha256'] == digest(CODE/'kge.py')
                        and info['data_code_sha256'] == digest(CODE/'common.py')
                        and info['sha256'] == PLAN['datasets'][ds]['sha256']
                        and digest(out/'predictions_closed_set.jsonl') == info['prediction_sha256']
                        and digest(out/'best.pt') == info['checkpoint_sha256'], job)
                state['done'].append(job)
            except Exception:
                traceback.print_exc()
                state['failed'].append(job)
    state.update(active=None, status='incomplete' if state['failed'] else 'complete', updated=time.time())
    save(root/'cpu.json', state)
    return int(bool(state['failed']))


if __name__ == '__main__':
    raise SystemExit(main())
