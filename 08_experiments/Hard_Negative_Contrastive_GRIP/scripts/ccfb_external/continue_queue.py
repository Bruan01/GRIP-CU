"""Finish the current KGE phase, backfill audits, then queue zero-shot LMs and KG-BERT."""
import fcntl
import json
import os
import subprocess
import sys
import time

from pathlib import Path

from common import CODE, ROOT, RUN, require, save, space
from run_queue import PHASES


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    token = (RUN/'continue.lock').open('a')
    fcntl.flock(token, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = dict(start=time.time(), pid=os.getpid(), finished=[], issues={})

    def report(status, phase):
        state.update(status=status, phase=phase, updated=time.time())
        save(RUN/'continue.json', state)
        print(time.strftime('%F %T %z'), status, phase, flush=True)

    def call(file, *args):
        return subprocess.run([sys.executable, '-B', '-u', str(CODE/file), *args], cwd=ROOT).returncode

    for phase in PHASES:
        report('waiting', phase)
        # Wait for an earlier invocation, including the original tmux session.
        with (RUN/(phase+'.lock')).open('a') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
        space()
        # The phase entry point validates completed artifacts before skipping.
        # Never terminate an unrelated GPU job or start a competing model.
        free = subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu=memory.free',
                                        '--format=csv,noheader,nounits'], text=True)
        if int(free.strip()) < 21000:
            report('gpu_busy', phase)
            return 2
        report('running', phase)
        status = call('run_queue.py', phase)
        if status:
            state['issues'][phase] = status
        else:
            state['finished'].append(phase)
        path = RUN/(phase+'.json')
        if path.exists() and json.loads(path.read_bytes())['status'] == 'disk_reserve':
            report('disk_reserve', phase)
            return 2
    report('incomplete' if state['issues'] else 'complete', None)
    return int(bool(state['issues']))


if __name__ == '__main__':
    require(ROOT == Path.cwd(), 'Run in Hard_Negative_Contrastive_GRIP')
    raise SystemExit(main())
