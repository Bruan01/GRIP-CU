"""Ensure method-only execution cannot turn published values into local data."""
import copy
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
from llama_campaign_policy import (LITERATURE_SCOPE, evaluation_arms,
    required_stages, result_filename, literature_table_rows)


def reference():
    return dict(dataset='codexm', direct_em_percent=91.58, table=3,
                source_url='https://arxiv.org/html/2511.07457v2')


def result():
    return dict(status='completed', comparison_scope=LITERATURE_SCOPE,
        published_reference=reference(), metrics=[dict(dataset='codexm', method='sccl',
        n=10, direct_em_percent=90., h1_percent=91., mrr_percent=92., h3_percent=93.)])


class PublishedScopeTests(unittest.TestCase):
    def test_method_scope_keeps_teacher_but_excludes_baseline_evaluation(self):
        policy = {'comparison_scope': LITERATURE_SCOPE}
        self.assertEqual(evaluation_arms(policy), ('sccl',))
        self.assertTrue({'b1', 'preflight_b1', 'score'}.issubset(required_stages(policy)))
        self.assertFalse({'test_b1', 'rank_b1'}.intersection(required_stages(policy)))
        self.assertEqual(result_filename(policy), 'sccl_result.json')
        self.assertEqual(evaluation_arms({}), ('b1', 'sccl'))
        self.assertEqual(result_filename({}), 'result.json')

    def test_table_keeps_provenance_and_missing_paper_metrics(self):
        rows = literature_table_rows([reference()], {'codexm': result()})
        self.assertEqual([r['provenance'] for r in rows], ['paper_reported', 'local_measured'])
        self.assertEqual(rows[0]['direct_em_percent'], 91.58)
        self.assertIsNone(rows[0]['n'])
        for key in ('h1_percent', 'mrr_percent', 'h3_percent'):
            self.assertIsNone(rows[0][key])
        self.assertEqual(rows[1]['direct_em_percent'], 90.)

    def test_pending_method_has_no_invented_local_row(self):
        rows = literature_table_rows([reference()], {})
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['method'], 'grip_published')

    def test_different_paper_reference_is_rejected(self):
        measured = result()
        measured['published_reference']['direct_em_percent'] = 99.
        with self.assertRaisesRegex(ValueError, 'reference identity'):
            literature_table_rows([reference()], {'codexm': measured})

    def test_baseline_cannot_masquerade_as_our_method(self):
        measured = result()
        measured['metrics'][0]['method'] = 'b1'
        with self.assertRaisesRegex(ValueError, 'only measured SC-CL'):
            literature_table_rows([reference()], {'codexm': measured})

    def test_nonfinite_measurement_is_rejected(self):
        measured = result()
        measured['metrics'][0]['direct_em_percent'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'invalid local metrics'):
            literature_table_rows([reference()], {'codexm': measured})

    def test_main_schedules_only_method_evaluation_with_teacher_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, storage, export, work = [root / p for p in ('run', 'storage', 'export', 'work')]
            run.mkdir(); work.mkdir()
            queue.write_json(run / 'download_status.json', {'status': 'completed'})
            queue.write_json(work / 'task.json', {'qa_samples': []})
            raw = root / 'raw'; raw.mkdir(); (raw / 'train.txt').write_text('h\tr\tt\n')
            valid, test = root / 'valid', root / 'test'
            valid.write_text('{}'); test.write_text('{}')
            spec = dict(dataset='codexm', raw=str(raw), valid=str(valid), test=str(test),
                raw_train_sha256=queue.sha256(raw / 'train.txt'), valid_sha256=queue.sha256(valid),
                test_sha256=queue.sha256(test), reference={'stop_after_step': 32},
                relation_text_file=None, entity_text_file=None, gen_max_length=32)
            config = dict(comparison_scope=LITERATURE_SCOPE, datasets=[spec], source_files=[])
            with patch.object(queue, 'RUN', run), patch.object(queue, 'STORAGE', storage), \
                 patch.object(queue, 'EXPORT', export), patch.object(queue, 'config', return_value=config), \
                 patch.object(queue, 'prepare_data', return_value=work), patch.object(queue, 'cli_preflight'), \
                 patch.object(queue, 'args_for', side_effect=lambda s,w,o,stage: ['train',stage]), \
                 patch.object(queue, 'execute') as execute, patch.object(queue, 'retain_and_trim'), \
                 patch.object(queue, 'load_counterfactual_manifest', return_value={}), \
                 patch.object(queue, 'load_train_relation_order', return_value=[]), \
                 patch.object(queue, 'build_qa_assets_from_task_texts'), \
                 patch.object(queue, 'ranking') as ranking, patch.object(queue, 'summarize'):
                queue.main()
            stages = [c.args[1] for c in execute.call_args_list]
            self.assertEqual(stages, ['s1', 'b1', 'score', 'bank', 'sccl', 'test_sccl'])
            self.assertEqual(ranking.call_count, 1)
            self.assertEqual(ranking.call_args.args[2], 'sccl')

    def table_completion_fixture(self, root, tamper=False):
        run, export = root / 'run', root / 'export'
        run.mkdir(); export.mkdir()
        queue.write_json(run / 'status.json', {'stage': 'completed', 'status': 'completed'})
        queue.write_json(run / 'launch.json', {})
        queue.write_json(export / 'completion.json', {'status': 'completed'})
        references, results, specs = [], {}, []
        for d, value in [('wn18rr', 63.26), ('fb15k237_2', 77.79), ('codexm', 91.58), ('nell23k', 77.4)]:
            ref = reference(); ref.update(dataset=d, direct_em_percent=value)
            measured = result(); measured['published_reference'] = ref
            measured['metrics'][0]['dataset'] = d
            (export / d).mkdir()
            queue.write_json(export / d / 'sccl_result.json', measured)
            references.append(ref); results[d] = measured
            specs.append(dict(dataset=d, comparison_scope=LITERATURE_SCOPE,
                published_reference=ref, stage_seconds={}))
        rows = literature_table_rows(references, results)
        if tamper:
            rows[0]['h1_percent'] = 99.  # paper has no corresponding rank metric
        queue.write_csv(export / 'main_table.csv', rows)
        (export / 'main_table.tex').write_text('synthetic table fixture')
        plan = dict(comparison_scope=LITERATURE_SCOPE, assumptions=[], datasets=specs)
        args = SimpleNamespace(run_dir=run, storage=root / 'unused_storage', export=export)
        # Only table provenance is under test; dataset artifact checks have a
        # separate real-WN validation and are explicitly stubbed here.
        with patch.object(observer, 'audit_dataset', return_value={'status': 'pass'}):
            return observer.observe(args, plan)

    def test_completion_gate_accepts_four_method_results_and_four_references(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = self.table_completion_fixture(Path(tmp))
            self.assertEqual(state['status'], 'completed_verified')

    def test_completion_gate_rejects_invented_paper_rank_metric(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = self.table_completion_fixture(Path(tmp), tamper=True)
            self.assertEqual(state['status'], 'completed_needs_attention')
            self.assertTrue(state['alerts'])

    def test_score_resume_eta_uses_completed_qa_instead_of_reset_wall_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            score = root / 'qa_summary.jsonl'
            score.write_text('{"qa_id":"a"}\n{"qa_id":"b"}\n{"qa_id":"a"}\n{"qa_id":')
            spec = dict(dataset='fb15k237_2', stage_seconds={'score': 36000},
                eligible_relation_qa=10, score_summary=str(score), score_qa_per_second=2)
            eta = observer.estimate(root, {'assumptions': [], 'datasets': [spec]},
                dict(status='running', dataset='fb15k237_2', stage='score', elapsed_seconds=0), None)
            self.assertEqual(eta['remaining_hours'], 4/3600)


if __name__ == '__main__':
    unittest.main()
