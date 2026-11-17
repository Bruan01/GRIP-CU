"""CPU tests of conditional admission, validation-only choice and retention bounds."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HNG = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HNG/'scripts'))
import run_llama_validation_followup as hpo


class FollowupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.policy = json.loads((HNG/'docs/llama_four_dataset_20261111/validation_hpo_policy.json').read_text())
        hpo.write(self.root/'policy.json',self.policy)
        self.args = SimpleNamespace(out=self.root/'out',storage=self.root/'storage',
            campaign=self.root/'campaign',paper_export=self.root/'paper',policy=self.root/'policy.json')
        self.run = hpo.Followup(self.args)
        hpo.write(self.args.campaign/'status.json',{'status':'running'})

    def tearDown(self):
        self.tmp.cleanup()

    def test_admission_requires_all_four_and_completion_audit(self):
        hpo.write(self.args.campaign/'status.json',{'status':'completed'})
        specs = [{'dataset':d} for d in ['wn18rr','fb15k237_2','codexm','nell23k']]
        hpo.write(self.args.campaign/'contract.json',{'datasets':specs})
        for spec in specs:hpo.write(self.args.paper_export/spec['dataset']/'sccl_result.json',{'status':'completed'})
        self.assertFalse(hpo.main_ready(self.args.campaign,self.args.paper_export))
        hpo.write(self.args.campaign/'completion_audit.json',{'status':'pass'})
        self.assertTrue(hpo.main_ready(self.args.campaign,self.args.paper_export))
        hpo.write(self.args.campaign/'status.json',{'status':'failed'})
        self.assertFalse(hpo.main_ready(self.args.campaign,self.args.paper_export))

    def test_waiting_does_not_import_training_helpers_or_launch_gpu(self):
        with patch.object(hpo,'main_ready',return_value=False), \
             patch.object(hpo.time,'sleep',side_effect=RuntimeError('end waiting test')), \
             patch.object(hpo.importlib,'import_module') as load, \
             patch.object(hpo.subprocess,'Popen') as spawn:
            with self.assertRaisesRegex(RuntimeError,'end waiting test'):self.run.run()
        load.assert_not_called();spawn.assert_not_called()

    def test_trigger_is_fixed_and_does_not_search_successful_graph(self):
        def result(value):return {'metrics':[{'method':'sccl','direct_em_percent':value}],
                                  'published_reference':{'direct_em_percent':77.79}}
        self.assertTrue(hpo.should_search(result(74.42)))
        self.assertTrue(hpo.should_search(result(77.79)))
        self.assertFalse(hpo.should_search(result(80.)))

    def test_grid_is_four_distinct_configs_and_training_budget_is_bounded(self):
        ref={'learning_rate':.0003,'lambda_candidate':.25,'temperature':.88,'weight_decay':.0001}
        grid=hpo.candidate_grid({'reference':ref},self.policy)
        self.assertEqual(len({tuple(sorted(v.items())) for v in grid}),4)
        self.assertEqual(ref['learning_rate'],.0003)
        before=0;count=4;steps=0
        for rung,keep in zip(self.policy['rung_steps'],self.policy['keep_after_rung']):
            steps+=count*(rung-before);before=rung;count=keep
        self.assertEqual(steps,184)
        self.assertEqual(self.policy['storage_limit_gib'],6)

    def test_validation_screen_keeps_all_question_metadata_aligned(self):
        source=self.root/'valid.json';screen=self.root/'screen.json'
        record=dict(questions=list(range(20)),answers=[str(x) for x in range(20)],
            question_metadata=[{'id':x} for x in range(20)],candidate_relations=[[x] for x in range(20)],id='fixture')
        hpo.write(source,record);hpo.validation_screen(source,screen,5,2026)
        chosen=hpo.read(screen)
        for q,a,m,c in zip(chosen['questions'],chosen['answers'],chosen['question_metadata'],chosen['candidate_relations']):
            self.assertEqual((str(q),q,[q]),(a,m['id'],c))
        record['answers'][0]='changed';hpo.write(source,record)
        with self.assertRaisesRegex(ValueError,'changed'):hpo.validation_screen(source,screen,5,2026)

    def test_evaluator_uses_llama_and_cannot_test_before_locked_selection(self):
        spec={'test':str(self.root/'test.json'),'gen_max_length':32}
        adapter=self.root/'adapter'
        command=hpo.eval_command(self.root,self.root,spec,adapter,self.root/'valid.json',self.root/'metrics')
        self.assertEqual(command[command.index('--model_name')+1],'llama3-8b')
        self.assertNotIn('qwen-7b',command)
        with self.assertRaisesRegex(ValueError,'locked'):
            hpo.eval_command(self.root,self.root,spec,adapter,Path(spec['test']),self.root/'metrics')
        selection={'validation_gate_passed':True,'adapter':str(adapter)}
        hpo.eval_command(self.root,self.root,spec,adapter,Path(spec['test']),self.root/'metrics',selected=True,selection=selection)

    def test_promotions_require_optimizer_scheduler_rng_and_matching_step(self):
        out=self.root/'training';ck=out/'trainer_listed/checkpoint-16';ck.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError,'recovery state'):hpo.verified_resume(out,16)
        for n in ['optimizer.pt','scheduler.pt','rng_state.pth','adapter_model.safetensors']:(ck/n).write_bytes(b'fixture')
        hpo.write(ck/'trainer_state.json',{'global_step':15})
        with self.assertRaisesRegex(ValueError,'step differs'):hpo.verified_resume(out,16)
        hpo.write(ck/'trainer_state.json',{'global_step':16})
        self.assertEqual(hpo.verified_resume(out,16),ck)

    def test_storage_accounting_excludes_parent_links_and_cap_stops(self):
        parent=self.root/'parent';parent.write_bytes(b'preserve parent')
        (self.args.storage/'link').symlink_to(parent)
        own=self.args.storage/'own';own.write_bytes(b'abc')
        self.assertEqual(hpo.workspace_bytes(self.args.storage),3)
        with patch.object(hpo,'workspace_bytes',return_value=7*hpo.GIB):
            with self.assertRaisesRegex(RuntimeError,'storage cap'):self.run.limits()
        self.assertEqual(parent.read_bytes(),b'preserve parent')

    def test_failed_job_cannot_be_marked_complete_or_silently_retried(self):
        self.run.q=SimpleNamespace(env=lambda:{})
        process=SimpleNamespace(pid=12345,poll=lambda:1)
        with patch.object(self.run,'admit'),patch.object(self.run,'limits',return_value=0), \
             patch.object(hpo.subprocess,'Popen',return_value=process):
            with self.assertRaisesRegex(RuntimeError,'exited 1'):self.run.run_job('fixture',['python','fixture.py'])
            self.assertFalse((self.args.out/'stages/fixture.json').exists())
            with self.assertRaisesRegex(RuntimeError,'incomplete job log'):self.run.run_job('fixture',['python','fixture.py'])

    def test_no_validation_gain_prevents_test_and_is_exported(self):
        folder=self.args.storage/'fb15k237_2';folder.mkdir()
        with patch.object(self.run,'evaluate') as evaluate:
            self.run.finish({'dataset':'fb15k237_2'},folder,{'validation_gate_passed':False})
        evaluate.assert_not_called()
        self.assertEqual(hpo.read(folder/'no_go.json')['status'],'no_validation_improvement')
        self.assertTrue((self.args.paper_export/'adaptive_hpo/fb15k237_2/no_go.json').exists())

    def test_finished_dataset_is_not_reopened(self):
        folder=self.args.storage/'fb15k237_2';folder.mkdir()
        hpo.write(folder/'final_result.json',{'status':'completed','selected_test_em':.70})
        with patch.object(self.run,'run_job') as run:
            self.assertEqual(self.run.search({'dataset':'fb15k237_2'})['selected_test_em'],.70)
        run.assert_not_called()

    def test_dataset_time_limit_is_enforced(self):
        self.run.dataset_start=100000-73*3600
        with patch.object(hpo.time,'time',return_value=100000):
            with self.assertRaisesRegex(RuntimeError,'wall-clock budget'):self.run.limits()

    def test_full_cpu_fixture_selects_on_validation_before_one_test(self):
        main_storage=self.root/'main_storage';work=main_storage/'fb15k237_2'
        for rel in ['s1/s1_adapter','b1/b1/adapter','sccl/listed/adapter']:
            adapter=work/rel;adapter.mkdir(parents=True)
            hpo.write(adapter/'adapter_config.json',{'r':24})
            (adapter/'adapter_model.safetensors').write_bytes(('parent '+rel).encode())
        hpo.write(work/'task.json',{'qa_samples':[]});(work/'bank').mkdir()
        (work/'bank/counterfactual_bank.jsonl').write_text('{}\n');hpo.write(work/'bank/metadata.json',{})
        valid=self.root/'valid.json';test=self.root/'test.json'
        hpo.write(valid,{'questions':list(range(20)),'answers':['r']*20})
        hpo.write(test,{'questions':list(range(5)),'answers':['r']*5})
        hpo.write(self.args.campaign/'contract.json',{'source_digest':'synthetic fixture'})
        spec=dict(dataset='fb15k237_2',valid=str(valid),test=str(test),expected_test=5,gen_max_length=32,
            reference=dict(learning_rate=.001,lambda_candidate=.1,temperature=1.,weight_decay=.0001))
        original=json.dumps(spec,sort_keys=True);training_steps=[];test_calls=[]

        def args_for(s,w,out,stage):
            return ['fixture','--output_dir',str(out),'--stop_after_step',str(s['reference']['stop_after_step'])]

        def run_job(name,command):
            out=Path(command[command.index('--output_dir')+1]);step=int(command[command.index('--stop_after_step')+1])
            old=0
            if '--resume_from_checkpoint' in command:
                ck=Path(command[command.index('--resume_from_checkpoint')+1]);old=hpo.read(ck/'trainer_state.json')['global_step']
            training_steps.append(step-old)
            ck=out/'trainer_listed'/('checkpoint-%d'%step);ck.mkdir(parents=True,exist_ok=True)
            for n in ['optimizer.pt','scheduler.pt','rng_state.pth','adapter_model.safetensors']:(ck/n).write_bytes(b'fixture')
            hpo.write(ck/'trainer_state.json',{'global_step':step,'max_steps':120})
            adapter=out/'listed/adapter';adapter.mkdir(parents=True,exist_ok=True)
            hpo.write(adapter/'adapter_config.json',{'r':24})
            (adapter/'adapter_model.safetensors').write_bytes((str(out)+' step '+str(step)).encode())

        def evaluate(s,adapter,source,out,name,selection=None):
            if source==test:
                self.assertTrue((self.args.storage/'fb15k237_2/selection.json').exists())
                self.assertTrue(selection['validation_gate_passed'])
                self.assertEqual(selection['step'],64)
                test_calls.append(str(adapter));return .80
            if adapter==work/'sccl/listed/adapter':return .75
            if adapter.name.startswith('finalist_'):return .82 if adapter.name.endswith('064') else .81
            trial=int(adapter.parents[2].name.split('_')[-1])
            return .60+trial*.01

        def ranking(s,selected,arm,adapter,predictions,c):
            hpo.write(selected/'ranking/sccl/models/sccl/summary.json',dict(status='completed',n=5,h1=.9,mrr=.95,h3=1.))

        self.run.q=SimpleNamespace(STORAGE=main_storage,args_for=args_for,retain_and_trim=lambda *a:None,ranking=ranking)
        self.run.parent_contract={'source_digest':'synthetic fixture'}
        with patch.object(self.run,'run_job',side_effect=run_job),patch.object(self.run,'evaluate',side_effect=evaluate):
            result=self.run.search(spec)
            repeated=self.run.search(spec)
        self.assertEqual(sum(training_steps),184)
        self.assertEqual(len(test_calls),1)
        self.assertEqual(result,repeated)
        self.assertEqual(json.dumps(spec,sort_keys=True),original)
        self.assertTrue((self.args.paper_export/'adaptive_hpo/fb15k237_2/result.json').exists())


if __name__=='__main__':unittest.main()
