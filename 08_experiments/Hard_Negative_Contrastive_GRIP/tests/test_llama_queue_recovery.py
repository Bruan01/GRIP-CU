"""CPU behavioral checks for waiting, restart safety and retention receipts."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HNG = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HNG / 'scripts'), str(HNG / 'src')]
import run_llama_four_datasets as queue
import monitor_llama_completion as observer


class QueueRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.run_patch = patch.object(queue, 'RUN', self.root)
        self.run_patch.start()

    def tearDown(self):
        self.run_patch.stop()
        self.tmp.cleanup()

    def wait_with(self, free, timeout=60):
        clock = [0]

        def sleep(seconds):
            clock[0] += seconds

        with patch.object(queue.shutil, 'disk_usage', side_effect=lambda p: SimpleNamespace(free=free(p, clock[0]) * 1024**3)), \
             patch.object(queue.time, 'monotonic', side_effect=lambda: clock[0]), \
             patch.object(queue.time, 'sleep', side_effect=sleep):
            queue.await_launch_storage('fb15k237_2', 'score', timeout_seconds=timeout)
        return clock[0]

    def test_sufficient_storage_does_not_wait(self):
        self.assertEqual(self.wait_with(lambda p, t: 30), 0)
        self.assertFalse((self.root / 'status.json').exists())

    def test_transient_c_pressure_recovers_without_lowering_threshold(self):
        elapsed = self.wait_with(lambda p, t: (19 if t == 0 else 21) if p == '/mnt/c' else 8)
        self.assertEqual(elapsed, 30)
        heartbeat = queue.read_json(self.root / 'status.json')
        self.assertEqual(heartbeat['status'], 'waiting_for_resources')
        self.assertEqual(heartbeat['free_c_bytes'], 19 * 1024**3)

    def test_persistent_low_c_or_e_stops_after_bounded_wait(self):
        for low in ('/mnt/c', '/mnt/e'):
            with self.subTest(low=low), self.assertRaisesRegex(RuntimeError, 'bounded wait'):
                self.wait_with(lambda p, t: (19 if p == '/mnt/c' else 3) if p == low else 30)
        records = [json.loads(x) for x in (self.root / 'resources.jsonl').read_text().splitlines()]
        self.assertEqual(records[-1]['elapsed_seconds'], 60)

    def test_completed_stage_skips_process_and_changed_command_is_rejected(self):
        (self.root / 'stages').mkdir()
        queue.write_json(self.root / 'stages/fb15k237_2_b1.json', {'argv': ['frozen', 'train']})
        with patch.object(queue, 'await_launch_storage') as wait, patch.object(queue.subprocess, 'Popen') as spawn:
            queue.execute('fb15k237_2', 'b1', ['frozen', 'train'])
            with self.assertRaisesRegex(AssertionError, 'command changed'):
                queue.execute('fb15k237_2', 'b1', ['different'])
        wait.assert_not_called()
        spawn.assert_not_called()

    def make_completed_adapter(self):
        out = self.root / 'completed'
        adapter = out / 'b1/adapter'
        adapter.mkdir(parents=True)
        queue.write_json(adapter / 'adapter_config.json', {'r': 24})
        queue.write_json(adapter / 'run_metadata.json', {'trainer_global_step': 32})
        (adapter / 'adapter_model.safetensors').write_bytes(b'final model')
        ck = out / 'trainer_b1/checkpoint-32'
        (ck / 'mylora').mkdir(parents=True)
        queue.write_json(ck / 'trainer_state.json', {'global_step': 32, 'max_steps': 120})
        (ck / 'mylora/adapter_model.safetensors').write_bytes(b'transient model')
        (ck / 'optimizer.pt').write_bytes(b'transient optimizer')
        queue.write_json(out / 'training_history_and_retention.json', {
            'states': [], 'discarded_new_transient_files': [{'path': 'earlier cleanup', 'bytes': 7}],
            'final_adapter_retained': True})
        return out, adapter, ck

    def test_retention_replay_preserves_receipts_and_only_removes_transients(self):
        out, adapter, ck = self.make_completed_adapter()
        queue.retain_and_trim(out, 'b1', 32)
        first = queue.read_json(out / 'training_history_and_retention.json')
        queue.retain_and_trim(out, 'b1', 32)
        self.assertEqual(first, queue.read_json(out / 'training_history_and_retention.json'))
        self.assertEqual(len(first['states']), 1)
        self.assertEqual(len(first['discarded_new_transient_files']), 3)
        self.assertEqual((adapter / 'adapter_model.safetensors').read_bytes(), b'final model')
        self.assertTrue((ck / 'trainer_state.json').exists())
        self.assertFalse((ck / 'mylora/adapter_model.safetensors').exists())

    def test_changed_final_model_is_rejected_before_cleanup(self):
        out, adapter, ck = self.make_completed_adapter()
        queue.retain_and_trim(out, 'b1', 32)
        (adapter / 'adapter_model.safetensors').write_bytes(b'changed final model')
        (ck / 'optimizer.pt').write_bytes(b'preserve on failure')
        with self.assertRaisesRegex(AssertionError, 'identity changed'):
            queue.retain_and_trim(out, 'b1', 32)
        self.assertTrue((ck / 'optimizer.pt').exists())

    def test_resource_wait_is_not_counted_as_finished_computation(self):
        plan = {'assumptions': [], 'datasets': [dict(dataset='fb15k237_2', steps={}, stage_seconds={'score': 3600})]}
        eta = observer.estimate(self.root, plan, dict(dataset='fb15k237_2', stage='score',
            status='waiting_for_resources', elapsed_seconds=3600), None)
        self.assertEqual(eta['remaining_hours'], 1)


if __name__ == '__main__':
    unittest.main()
