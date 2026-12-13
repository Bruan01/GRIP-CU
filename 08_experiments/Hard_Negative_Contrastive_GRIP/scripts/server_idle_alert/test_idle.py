"""No network, SMTP connection, GPU, or writes to the real notifier directory."""

from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import idle


class IdleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.patch("SECRET", self.root / "smtp.auth")
        self.patch("HOME", self.root)
        self.cfg = {"runs": str(self.root), "account": "sample@126.com", "python": "/unused"}
        self.state = {}
        self.job = self.patch("tmux_jobs")
        self.job.return_value = (0, False)
        self.gpu = self.patch("gpu_idle")
        self.gpu.return_value = True
        self.locked = self.patch("queue_locked")
        self.locked.return_value = False
        self.sender = self.patch("deliver")
        self.smtp = self.patch("smtp")
        idle.save(idle.SECRET, "offline fixture")

    def patch(self, name, *args):
        p = patch.object(idle, name, *args)
        obj = p.start()
        self.addCleanup(p.stop)
        return obj

    def scan(self, t, jobs=0):
        self.job.return_value = (jobs, jobs > 0)
        idle.tick(self.cfg, self.state, t)

    def quiet(self, start):
        for t in range(start, start + 181, 60):
            self.scan(t)

    def test_once_and_rearm(self):
        self.quiet(0)
        self.sender.assert_not_called()
        self.scan(240, 1)
        self.gpu.assert_not_called()
        self.quiet(300)
        self.quiet(540)
        self.sender.assert_called_once()
        self.scan(780, 1)
        self.quiet(840)
        self.assertEqual(self.sender.call_count, 2)

    def test_interruption_and_lock(self):
        self.scan(0, 1)
        self.scan(60)
        self.scan(120, 1)
        self.locked.return_value = True
        self.quiet(180)
        self.locked.return_value = False
        self.gpu.return_value = False
        self.quiet(420)
        self.gpu.return_value = True
        self.scan(660)
        self.scan(900)
        self.sender.assert_not_called()
        self.quiet(960)
        self.sender.assert_called_once()

    def test_pending_then_retry(self):
        idle.SECRET.unlink()
        self.scan(0, 1)
        self.quiet(60)
        self.sender.assert_not_called()
        self.assertEqual(self.state["phase"], "pending_auth")
        idle.save(idle.SECRET, "offline fixture")
        self.sender.side_effect = [OSError(), None]
        self.scan(300)
        self.assertEqual(self.state["phase"], "retry")
        for t in range(360, 660, 60):
            self.scan(t)
        self.assertEqual(self.sender.call_count, 2)
        self.assertFalse(self.state["armed"])

    def test_verified_completion_and_failure(self):
        case = self.root / "ccfb_stage1_closed_set_seed2026"
        (case / "evidence").mkdir(parents=True)
        self.scan(0, 1)
        self.assertIn("没有完整", idle.stage_info(self.root))
        idle.save(case / "status.json", {"state": "failed"})
        self.assertIn("失败", idle.stage_info(self.root))
        idle.save(case / "status.json", {"state": "complete", "jobs": 16})
        self.assertIn("没有完整", idle.stage_info(self.root))
        idle.save(case / "evidence/results.json", dict(mode="evidence", closed_pairs=8,
                  closed_arms=18, reference_replication="passed"))
        message = idle.message(self.cfg, self.state, 1000)
        self.assertIn("8/8", message.get_content())
        self.assertEqual(message["From"], message["To"])
        self.assertNotIn("offline fixture", message.as_string())
        self.smtp.assert_not_called()

    def test_shells_and_missing_tmux(self):
        parse = REAL_TMUX
        with patch.object(subprocess, "run") as run, \
             patch.object(subprocess, "check_output", return_value=""), \
             patch.object(Path, "read_bytes", return_value=b"-bash\0"):
            run.return_value = subprocess.CompletedProcess([], 0, "0|88|bash|desk\n", "")
            self.assertEqual(parse(), (0, False))
            subprocess.check_output.return_value = "88\n"
            self.assertEqual(parse(), (1, False))
            run.return_value = subprocess.CompletedProcess([], 0, f"0|99|python|{idle.STAGE}\n", "")
            self.assertEqual(parse(), (1, True))
            run.return_value = subprocess.CompletedProcess([], 1, "", "no server running on /tmp/test")
            self.assertEqual(parse(), (0, False))
            run.return_value = subprocess.CompletedProcess([], 1, "", "permission denied")
            with self.assertRaises(RuntimeError):
                parse()


REAL_TMUX = idle.tmux_jobs

if __name__ == "__main__":
    unittest.main()
