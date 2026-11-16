#!/usr/bin/env python3
"""Observe the frozen Llama queue until completion; never change training.

Writes a rolling ETA and verifies completed paper assets. Failures remain visible
until repaired externally. This process cannot wake the conversational assistant.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import statistics
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from llama_campaign_policy import (STAGES, evaluation_arms, literature_scope,
    result_filename, required_stages)

METRICS = ('direct_em_percent', 'h1_percent', 'mrr_percent', 'h3_percent')


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def progress(storage, dataset, stage):
    variant = {'s1': 's1', 'b1': 'b1', 'sccl': 'listed'}.get(stage)
    if variant is None:
        return None
    folder = storage / dataset / stage / ('trainer_' + variant)
    candidates = sorted(folder.glob('checkpoint-*/trainer_state.json'),
                        key=lambda p: int(p.parent.name.split('-')[-1]), reverse=True)
    for p in candidates:
        try:
            v = read(p)
            step = v['global_step']
            history = v.get('log_history', [])
            durations = []
            for a, b in zip(history, history[1:]):
                delta = b.get('train_runtime', 0) - a.get('train_runtime', 0)
                if delta <= 0 and b.get('train_runtime', 0) > 0:
                    # Trainer runtime restarts at resume; old slow steps must
                    # not contaminate the current segment's throughput.
                    durations = [b['train_runtime']]
                    continue
                if b.get('step', 0) == a.get('step', 0) + 1 and delta > 0:
                    durations.append(delta)
            return dict(step=step, max_steps=v['max_steps'], checkpoint=str(p.parent),
                        recent_step_seconds=durations[-5:],
                        median_step_seconds=statistics.median(durations[-5:]) if durations else None,
                        age_seconds=max(0, time.time() - p.stat().st_mtime))
        except (FileNotFoundError, json.JSONDecodeError):
            continue  # a save/rotation can coincide with observation
    return None


def estimate(run, plan, status, current):
    rows = []
    for spec in plan['datasets']:
        total = 0
        pending = []
        for stage, seconds in spec['stage_seconds'].items():
            done = run / 'stages' / (spec['dataset'] + '_' + stage + '.json')
            if done.exists() and read(done).get('returncode') == 0:
                continue
            remaining = seconds
            score_file = Path(spec['score_summary']) if spec.get('score_summary') else None
            if stage == 'score' and score_file and score_file.is_file():
                completed = set()
                with score_file.open() as stream:
                    for line in stream:
                        if not line.strip():
                            continue
                        try:
                            completed.add(json.loads(line)['qa_id'])
                        except json.JSONDecodeError:
                            if line.endswith('\n'):
                                raise
                remaining = max(0, spec['eligible_relation_qa'] - len(completed)) / spec['score_qa_per_second']
            elif status.get('status') == 'running' and status.get('dataset') == spec['dataset'] and status.get('stage') == stage:
                if current and current.get('median_step_seconds'):
                    remaining = max(0, spec['steps'][stage] - current['step']) * current['median_step_seconds']
                else:
                    remaining = max(seconds * .1, seconds - status.get('elapsed_seconds', 0))
            pending.append(stage)
            total += remaining
        rows.append(dict(dataset=spec['dataset'], remaining_hours=total / 3600, pending_stages=pending))
    hours = sum(row['remaining_hours'] for row in rows)
    return dict(at=now(), provenance='planning estimate, not a measured completion guarantee',
                assumptions=plan['assumptions'], datasets=rows, remaining_hours=hours,
                planning_range_hours=[hours * .8, hours * 1.5],
                estimated_finish_utc=(datetime.now(timezone.utc) + timedelta(hours=hours)).isoformat())


def audit_dataset(storage, export, run, spec):
    d = spec['dataset']
    work = storage / d
    errors = []

    def check(condition, message):
        if not condition:
            errors.append(message)

    try:
        result = read(export / d / result_filename(spec))
        check(result.get('status') == 'completed', 'result not completed')
        check(result.get('model') == 'meta-llama/Llama-3.1-8B-Instruct', 'wrong backbone')
        check(result.get('seed') == 2026, 'wrong seed')
        metrics = result['metrics']
        arms = evaluation_arms(spec)
        check(len(metrics) == len(arms) and {m['method'] for m in metrics} == set(arms), 'missing required measured arms')
        if literature_scope(spec):
            check(result.get('comparison_scope') == spec['comparison_scope'], 'comparison scope differs')
            check(result.get('published_reference') == spec['published_reference'], 'paper reference differs')
        for stage in required_stages(spec):
            marker = read(run / 'stages' / (d + '_' + stage + '.json'))
            check(marker.get('returncode') == 0 and bool(marker.get('argv')), 'failed/missing command ' + stage)
        for arm in ('s1', 'b1', 'sccl'):
            out = work / arm
            adapter = out / {'s1': 's1_adapter', 'b1': 'b1/adapter', 'sccl': 'listed/adapter'}[arm]
            identity = read(out / 'retained_adapter_identity.json')
            for name in ('adapter_config.json', 'adapter_model.safetensors'):
                digest = hashlib.sha256()
                with (adapter / name).open('rb') as f:
                    for block in iter(lambda: f.read(1024 * 1024), b''):
                        digest.update(block)
                check(digest.hexdigest() == identity[name], 'adapter identity differs: ' + arm + '/' + name)
        required = ['data_audit.json', 'scores/run_stats.json', 'scores/candidate_scores.jsonl',
                    'bank/counterfactual_bank.jsonl']
        for name in required:
            check((work / name).is_file() and (work / name).stat().st_size > 0, 'missing ' + name)
        check(read(work / 'scores/run_stats.json').get('checks_passed') is True, 'teacher score checks failed')
        for m in metrics:
            arm = m['method']
            direct = read(work / 'evaluation' / arm / 'summary.json')['all']
            ranking = read(work / 'ranking' / arm / 'models' / arm / 'summary.json')
            check(m['n'] == spec['expected_test'] == direct['count'] == ranking['n'], 'evaluation count mismatch ' + arm)
            check(ranking.get('status') == 'completed', 'ranking incomplete ' + arm)
            expected = [direct['em'], ranking['h1'], ranking['mrr'], ranking['h3']]
            for key, value in zip(METRICS, expected):
                check(math.isfinite(m[key]) and 0 <= m[key] <= 100, 'invalid metric ' + key)
                check(math.isclose(m[key], value * 100, abs_tol=1e-8), 'metric/export mismatch ' + arm + '/' + key)
            for p in (work / 'evaluation' / arm / 'predictions.jsonl',
                      work / 'ranking' / arm / 'models' / arm / 'predictions.jsonl'):
                with p.open() as f:
                    n = sum(1 for line in f if line.strip())
                check(n == spec['expected_test'], 'prediction count differs ' + str(p))
    except (OSError, ValueError, KeyError, TypeError) as e:
        errors.append(repr(e))
    return dict(dataset=d, status='pass' if not errors else 'fail', errors=errors, at=now())


def observe(args, plan):
    s = read(args.run_dir / 'status.json')
    launch = read(args.run_dir / 'launch.json')
    current = progress(args.storage, s.get('dataset', ''), s.get('stage', ''))
    alerts = []
    controller_alive = alive(launch.get('pid'))
    if s.get('status') == 'failed' or (not controller_alive and s.get('status') != 'completed'):
        alerts.append('queue stopped; intervention required; no automatic training restart')
    if time.time() - (args.run_dir / 'status.json').stat().st_mtime > 180:
        alerts.append('controller heartbeat older than 180s')
    free = {d: shutil.disk_usage(d).free for d in ('/mnt/c', '/mnt/e')}
    if min(free.values()) < 1024 ** 3:
        alerts.append('physical disk below 1GiB safety reserve')
    if s.get('log_age_seconds', 0) > 1800:
        alerts.append('no stage log update for over 30min; inspect progress')
    if current and current.get('median_step_seconds', 0) and current['median_step_seconds'] > 900:
        alerts.append('recent median optimizer step exceeds 15min')
    value = dict(at=now(), monitor_pid=os.getpid(), status='observing', campaign=s,
                 controller_alive=controller_alive, progress=current, free_bytes=free,
                 alerts=alerts, intervention='read-only; no worker or budget mutation')
    eta = estimate(args.run_dir, plan, s, current)
    write(args.run_dir / 'eta.json', eta)
    if s.get('status') == 'completed':
        audits = [audit_dataset(args.storage, args.export, args.run_dir, spec) for spec in plan['datasets']]
        errors = [f"{a['dataset']}: {a['errors']}" for a in audits if a['status'] != 'pass']
        try:
            assert read(args.export / 'completion.json')['status'] == 'completed'
            with (args.export / 'main_table.csv').open() as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == 8
            methods = ('grip_published', 'sccl') if literature_scope(plan) else ('b1', 'sccl')
            expected = {(p['dataset'], arm) for p in plan['datasets'] for arm in methods}
            assert {(m['dataset'], m['method']) for m in rows} == expected
            for row in rows:
                spec = next(p for p in plan['datasets'] if p['dataset'] == row['dataset'])
                if row['method'] == 'grip_published':
                    ref = spec['published_reference']
                    assert row['provenance'] == 'paper_reported'
                    assert row['source_url'] == ref['source_url'] and row['reference_table'] == str(ref['table'])
                    assert math.isclose(float(row['direct_em_percent']), ref['direct_em_percent'], abs_tol=1e-8)
                    assert row['n'] == '' and all(row[k] == '' for k in METRICS[1:])
                    continue
                source = read(args.export / row['dataset'] / result_filename(spec))
                matching = next(m for m in source['metrics'] if m['method'] == row['method'])
                if literature_scope(plan):
                    assert row['provenance'] == 'local_measured' and int(row['n']) == matching['n']
                for key in METRICS:
                    assert math.isclose(float(row[key]), matching[key], abs_tol=1e-8)
            assert (args.export / 'main_table.tex').stat().st_size > 0
        except (OSError, KeyError, ValueError, AssertionError, StopIteration) as e:
            errors.append('main table/completion validation: ' + repr(e))
        report = dict(at=now(), status='pass' if not errors else 'fail', datasets=audits, errors=errors)
        write(args.run_dir / 'completion_audit.json', report)
        write(args.export / 'completion_audit.json', report)
        value['status'] = 'completed_verified' if not errors else 'completed_needs_attention'
        value['alerts'].extend(errors)
    write(args.run_dir / 'completion_monitor.json', value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--storage', type=Path, required=True)
    parser.add_argument('--export', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--interval', type=float, default=60)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--audit-dataset')
    args = parser.parse_args()
    if args.interval < 10:
        parser.error('interval must be at least 10s')
    plan = read(args.plan)
    if args.audit_dataset:
        spec = next(p for p in plan['datasets'] if p['dataset'] == args.audit_dataset)
        result = audit_dataset(args.storage, args.export, args.run_dir, spec)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        raise SystemExit(0 if result['status'] == 'pass' else 1)
    last_record = 0
    last_key = None
    while True:
        try:
            value = observe(args, plan)
            key = (value['status'], value['campaign'].get('dataset'), value['campaign'].get('stage'), tuple(value['alerts']))
            if key != last_key or time.time() - last_record > 900:
                with (args.run_dir / 'completion_monitor_history.jsonl').open('a') as f:
                    f.write(json.dumps(value, ensure_ascii=False) + '\n')
                print(json.dumps(value, ensure_ascii=False), flush=True)
                last_record = time.time()
                last_key = key
            if value['status'] == 'completed_verified' or args.once:
                return
        except Exception as e:
            write(args.run_dir / 'completion_monitor_error.json', dict(at=now(), error=repr(e)))
            if args.once:
                raise
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
