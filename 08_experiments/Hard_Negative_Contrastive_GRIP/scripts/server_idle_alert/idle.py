"""A private per-user 126.com mail notifier for tmux queue busy-to-idle transitions."""

import argparse
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from email.utils import format_datetime
import fcntl
import getpass
import json
import os
from pathlib import Path
import re
import secrets
import smtplib
import ssl
import subprocess
import sys
import tempfile
import time

HOME = Path.home() / ".local/share/grip-idle-mail"
CONFIG = HOME / "settings.json"
SECRET = HOME / "smtp.auth"
STATE = HOME / "state.json"
INTERVAL = 60
QUIET = 180
CHINA = timezone(timedelta(hours=8))
STAGE = "ccfb-stage1-closed-2026"
SHELLS = {"sh", "dash", "bash", "zsh", "fish", "ksh", "tcsh", "csh"}


def save(path, value):
    content = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    with tempfile.NamedTemporaryFile(mode="w", dir=HOME, delete=False) as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def read(path):
    return json.loads(path.read_text())


def initialize(address):
    root = Path.cwd()
    python = root.parent / "RecurrentGRIP/v1_1_nell23k_first_2026-08-29/grip-exp/.venv/bin/python"
    if not re.fullmatch(r"[A-Za-z0-9_.+-]+@126\.com", address):
        raise ValueError("Expected one 126.com address")
    if not (root / "results/runs").is_dir() or not python.is_file():
        raise ValueError("Run init from the experiment directory")
    config = {"account": address, "runs": str(root / "results/runs"), "python": str(python)}
    if CONFIG.exists() and read(CONFIG) != config:
        raise ValueError("Existing notifier has different settings")
    save(CONFIG, config)
    print("Settings saved. No email sent.")


def smtp(account, code):
    client = smtplib.SMTP_SSL("smtp.126.com", 465, timeout=20,
                              context=ssl.create_default_context())
    try:
        client.login(account, code)
    except BaseException:
        client.close()
        raise
    return client


def authorize(config):
    if not sys.stdin.isatty():
        raise SystemExit("请使用交互式终端。")
    print("只向你的 126 邮箱发送 3090 空闲状态。授权码保存在服务器当前用户的私有目录。")
    print("不要输入网页登录密码。授权成功后，监测程序会自动读取配置。")
    code = getpass.getpass("粘贴 126 客户端授权码并按回车（不回显）: ").strip()
    if not code or not code.isascii() or any(c.isspace() for c in code):
        raise SystemExit("未输入有效授权码，未保存。")
    try:
        client = smtp(config["account"], code)
        client.close()
    except smtplib.SMTPAuthenticationError:
        raise SystemExit("登录失败，未保存。请核对邮箱、SMTP 服务和客户端授权码。")
    except (smtplib.SMTPException, OSError):
        raise SystemExit("连接 126 邮箱失败，未保存，请稍后重试。")
    save(SECRET, code)
    print("SMTP 登录验证成功。只在任务结束并持续空闲后发信。")


def tmux_jobs():
    command = ["tmux", "list-panes", "-a", "-F",
               "#{pane_dead}|#{pane_pid}|#{pane_current_command}|#{session_name}"]
    p = subprocess.run(command, text=True, capture_output=True, timeout=8,
                       env={**os.environ, "LC_ALL": "C"})
    if p.returncode:
        if "no server running" in p.stderr or ("error connecting" in p.stderr
                                                and "No such file" in p.stderr):
            return 0, False
        raise RuntimeError("tmux unavailable")
    parents = set(subprocess.check_output(["ps", "-U", str(os.getuid()), "-o", "ppid="],
                                          text=True, timeout=8).split())
    jobs = 0
    stage = False
    for line in p.stdout.splitlines():
        dead, pid, current, name = line.split("|", 3)
        if dead == "1":
            continue
        if current.lstrip("-") in SHELLS and pid not in parents:
            args = (Path("/proc") / pid / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")
            # Bare interactive shells may remain open after a batch finishes.
            if all(arg in (b"-i", b"-l", b"-il", b"-li", b"--login", b"--norc",
                           b"--noprofile") for arg in args[1:]):
                continue
        jobs += 1
        stage |= name == STAGE
    return jobs, stage


def queue_locked(runs):
    path = runs / "ccfb_gpu.lock"
    if not path.exists():
        return False
    st = path.stat()
    ident = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
    return any(ident in line.split() for line in Path("/proc/locks").read_text().splitlines())


def gpu_idle(python):
    # Only probe after the tracked tmux work and GPU lock have both cleared.
    p = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=8)
    if p.returncode == 0 and p.stdout.strip():
        rows = [tuple(map(int, r.split(","))) for r in p.stdout.splitlines()]
        return all(used < 768 and busy < 5 for used, busy in rows)
    # Driver and NVML can be out of sync on this 3090. Check device holders and
    # read free memory in a short-lived process so the monitor retains no GPU context.
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if proc.stat().st_uid == os.getuid():
                for fd in (proc / "fd").iterdir():
                    try:
                        if os.readlink(fd) == "/dev/nvidia0":
                            return False
                    except FileNotFoundError:
                        continue
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    probe = "import torch; free,total=torch.cuda.mem_get_info(0); print(total-free)"
    used = subprocess.check_output([python, "-I", "-B", "-c", probe], timeout=40,
                                   stderr=subprocess.DEVNULL, text=True)
    return 0 <= int(used) < 768 * 1024**2


def stage_info(runs):
    folder = runs / "ccfb_stage1_closed_set_seed2026"
    try:
        status = read(folder / "status.json")
        if status["state"] == "complete" and status.get("jobs") == 16:
            data = read(folder / "evidence/results.json")
            if (data["mode"] == "evidence" and data["closed_pairs"] == 8
                    and data["closed_arms"] == 18 and data["reference_replication"] == "passed"):
                return "Stage 1 已完成并通过校验。新增推理 16/16，闭集主比较 8/8，含对照共 18/18 个模型。"
        if status["state"] in ("failed", "incomplete"):
            return "Stage 1 已停止，存在失败或未完成的任务，请检查队列日志。"
    except (OSError, KeyError, ValueError, TypeError):
        pass
    return "Stage 1 没有完整的成功记录，请检查是否中断。"


def message(config, state, now):
    account = config["account"]
    dt = datetime.fromtimestamp(now, CHINA)
    msg = EmailMessage()
    msg["From"] = msg["To"] = account
    msg["Subject"] = "3090 已空闲 · tmux 队列已清空"
    msg["Date"] = format_datetime(dt)
    msg["Message-ID"] = "<grip-" + state["event"] + "@126.com>"
    lines = [dt.strftime("北京时间 %Y-%m-%d %H:%M:%S"),
             "当前用户的 tmux 没有运行或等待的任务，实验队列锁已释放。",
             "GPU 已连续空闲至少 3 分钟，可以安排下一批任务。"]
    if state.get("stage"):
        lines.append(stage_info(Path(config["runs"])))
    else:
        lines.append("此通知只确认空闲状态。各程序的退出结果请以任务日志为准。")
    msg.set_content("\n\n".join(lines))
    return msg


def deliver(config, state, now):
    if SECRET.is_symlink() or SECRET.stat().st_mode & 0o077 or SECRET.stat().st_uid != os.getuid():
        raise PermissionError("Unsafe SMTP file permissions")
    msg = message(config, state, now)
    client = smtp(config["account"], SECRET.read_text())
    try:
        refused = client.send_message(msg)
        if refused:
            raise smtplib.SMTPRecipientsRefused(refused)
    finally:
        client.close()


def observe(state, now, jobs, stage, locked, idle):
    if now - state.get("checked", now) > 2 * INTERVAL or now < state.get("checked", now):
        state.pop("quiet_since", None)
    state.update(checked=now, jobs=jobs, locked=locked)
    if jobs or locked:
        if not state.get("armed") or state.get("phase") in ("pending_auth", "retry"):
            state.update(event=secrets.token_hex(12), stage=False, armed=True)
            for k in ("retry_at", "error", "attempts"):
                state.pop(k, None)
        state.update(phase="busy", stage=stage or state.get("stage", False))
        state.pop("quiet_since", None)
        return False
    if not state.get("armed"):
        state["phase"] = "idle"
        return False
    if not idle():
        state.pop("quiet_since", None)
        state["phase"] = "gpu_busy"
        return False
    if now - state.setdefault("quiet_since", now) < QUIET:
        state["phase"] = "confirming"
        return False
    return True


def tick(config, state, now):
    runs = Path(config["runs"])
    jobs, stage = tmux_jobs()
    if not observe(state, now, jobs, stage, queue_locked(runs), lambda: gpu_idle(config["python"])):
        return
    if not SECRET.exists():
        state["phase"] = "pending_auth"
        return
    if now < state.get("retry_at", 0):
        return
    # A new batch may have started during a driver probe.
    jobs, stage = tmux_jobs()
    if jobs or queue_locked(runs):
        state.pop("quiet_since", None)
        state["phase"] = "busy"
        state["stage"] |= stage
        return
    try:
        deliver(config, state, now)
    except (smtplib.SMTPException, OSError, ValueError) as exc:
        attempts = state.get("attempts", 0) + 1
        state.update(phase="retry", error=type(exc).__name__, attempts=attempts,
                     retry_at=now + min(3600, 300 * 2 ** min(attempts - 1, 4)))
        return
    state.clear()
    state.update(armed=False, checked=now, last_sent=now, phase="idle")


def watch():
    with (HOME / "monitor.lock").open("a") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        save(HOME / "monitor.pid", str(os.getpid()))
        state = read(STATE) if STATE.exists() else {}
        while True:
            now = int(time.time())
            try:
                tick(read(CONFIG), state, now)
                state.pop("probe_error", None)
            except Exception as exc:
                state.update(phase="unknown", checked=now, probe_error=type(exc).__name__)
                state.pop("quiet_since", None)
            save(STATE, state)
            time.sleep(INTERVAL)


def running():
    with (HOME / "monitor.lock").open("a") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def main():
    os.umask(0o077)
    HOME.mkdir(parents=True, exist_ok=True, mode=0o700)
    if HOME.is_symlink() or HOME.stat().st_mode & 0o077 or HOME.stat().st_uid != os.getuid():
        raise SystemExit("Unsafe private directory")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("init", "authorize", "start", "watch", "status"))
    parser.add_argument("address", nargs="?")
    args = parser.parse_args()
    if args.action == "init":
        return initialize(args.address or "")
    config = read(CONFIG)
    if args.action == "authorize":
        return authorize(config)
    if args.action == "watch":
        return watch()
    if args.action == "start" and not running():
        subprocess.Popen([sys.executable, "-I", "-B", str(Path(__file__).resolve()), "watch"],
                         cwd=HOME, start_new_session=True, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
        for _ in range(30):
            time.sleep(.1)
            if running() and STATE.exists():
                break
    state = read(STATE) if STATE.exists() else {}
    print(json.dumps(dict(running=running(), authorized=SECRET.is_file(),
                          age=int(time.time()) - state.get("checked", 0), **state)))


if __name__ == "__main__":
    main()
