"""Collect existing four-dataset/two-backbone evidence; never train or copy weights."""
from pathlib import Path
import csv
import hashlib
import json
import runpy
from collections import OrderedDict
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / '11_paper/artifacts'
OUT = A / 'two_backbone_results_20261126'
LL = Path('/mnt/e/GRIP-CU/artifacts/llama_four_20261111')
HP = Path('/mnt/e/GRIP-CU/artifacts/llama_validation_followup_20261117/fb15k237_2')
QSEARCH = ROOT / '08_experiments/Hard_Negative_Contrastive_GRIP/results/hpo/stage2_three_dataset_20261030'
NAMES = {'wn18rr': 'WN18RR', 'fb15k237_2': 'FB15K237-2', 'codexm': 'CoDEx-M', 'nell23k': 'NELL23K'}
DS = list(NAMES)
QWEN = 'Qwen2.5-7B-Instruct'
LLAMA = 'Llama-3.1-8B-Instruct'
KEYS = ['direct_em_percent', 'h1_percent', 'mrr_percent', 'h3_percent']
SOURCES = {}
TABLES = OrderedDict()


def ref(p):
    p = Path(p)
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def register(p):
    p = Path(p)
    if ref(p) not in SOURCES:
        digest = hashlib.sha256()
        with p.open('rb') as f:
            for block in iter(lambda: f.read(1024 * 1024), b''):
                digest.update(block)
        SOURCES[ref(p)] = {'source_file': ref(p), 'bytes': p.stat().st_size, 'sha256': digest.hexdigest()}
    return p


def read(p):
    return json.loads(register(p).read_text(encoding='utf-8'))


def art(s):
    return read(A / s)


def find_metric(rows, method):
    return next(r for r in rows if r['method'] == method)


def row(backbone, dataset, variant, metric, source, note='', pointer='metrics'):
    return {'backbone': backbone, 'dataset': NAMES[dataset], 'variant': variant,
            'seed': 2026, 'n': metric['n'],
            **{k: metric.get(k) for k in KEYS}, 'note': note,
            'source_file': ref(source), 'source_pointer': pointer}


def md(rows, cols):
    def cell(v):
        if v is None:
            return '—'
        if isinstance(v, float):
            return f'{v:.2f}'
        return str(v).replace('|', '/').replace('\n', ' ')
    return '\n'.join(['| ' + ' | '.join(cols) + ' |', '| ' + ' | '.join(['---'] * len(cols)) + ' |'] +
                     ['| ' + ' | '.join(cell(r.get(k)) for k in cols) + ' |' for r in rows])


def collect():
    main, b1, comparisons, controls, paired, settings = [], [], [], [], [], []
    report_names = {'fb15k237_2': 'fb15k237_2_single_seed_test_20261104.json',
                    'codexm': 'codexm_single_seed_test_20261103.json',
                    'nell23k': 'nell23k_single_seed_test_20261102.json'}
    qreports = {d: art(p) for d, p in report_names.items()}
    qmetrics = {}
    for d, group in [('wn18rr', 'wn18rr_source_controls_seed2026'),
                     ('nell23k', 'nell23k_source_controls_seed2026'),
                     ('fb15k237_2', 'fb_frequency_only_control_seed2026')]:
        p = A / group / 'result.json'
        r = read(p)
        for m in r['metrics']:
            controls.append(row(QWEN, d, m['method'], m, p,
                                'WN为历史11选项条件；频率配额来自Full逐题频率桶；非独立训练频次规则。' if d == 'wn18rr'
                                else 'Full配额随机与独立训练频次比例采样是不同对照。'))
        qmetrics[d] = (find_metric(r['metrics'], 'full'), p)
        if 'comparisons' in r:
            for direction, v in r['comparisons'].items():
                for mode, z in v.items():
                    if isinstance(z, dict) and 'paired_counts' in z:
                        paired.append({'backbone': QWEN, 'dataset': NAMES[d], 'comparison': direction,
                                       'mode': mode, **z['paired_counts'], 'net_correct': z['net_correct'],
                                       'source_file': ref(p)})
    qmetrics['codexm'] = ({'n': qreports['codexm']['test_count'],
                          'direct_em_percent': 100 * qreports['codexm']['selected_test_em']},
                         A / report_names['codexm'])
    for d in DS:
        m, p = qmetrics[d]
        note = ('历史探索性结果：11选项、55/2709实体对未核验；本地B1复现差异未解决。' if d == 'wn18rr'
                else '本地单种子验证选模结果；多项训练超参同时变化。')
        if d == 'codexm':
            note += '未找到对应主模型的完整重排评测，三项排名指标留空。'
        main.append(row(QWEN, d, 'selected_local' if d != 'wn18rr' else 'historical_exploratory', m, p, note))
        if d == 'wn18rr':
            bp = ROOT / '08_experiments/Hard_Negative_Contrastive_GRIP/results/runs/wn18rr_sccl_3090_20261023/eval/b1/summary.json'
            r = read(bp)
            bm = {'n': r['test']['count'], 'direct_em_percent': 100 * r['test']['em']}
        else:
            bp = A / report_names[d]
            r = qreports[d]
            bm = {'n': r['test_count'], 'direct_em_percent': 100 * r['matched_b1_test_em']}
            c = r['paired_counts']
            assert r['selected_correct'] == c['both_correct'] + c['rescue']
            assert r['baseline_correct'] == c['both_correct'] + c['regression']
            assert abs(m['direct_em_percent'] - 100 * r['selected_correct'] / r['test_count']) < 1e-9
            paired.append({'backbone': QWEN, 'dataset': NAMES[d], 'comparison': 'Full_minus_local_B1',
                           'mode': 'direct', **c, 'net_correct': c['rescue'] - c['regression'], 'source_file': ref(bp)})
        b1.append(row(QWEN, d, 'local_B1', bm, bp,
                      'WN复现异常，原始分数存档，不解释巨大差距。' if d == 'wn18rr'
                      else '; '.join(qreports[d]['limitations']), pointer='matched_b1_test_em' if d != 'wn18rr' else 'test'))
    for d in DS:
        p = A / f'llama_four_seed2026/{d}/sccl_result.json'
        r = read(p)
        main.append(row(LLAMA, d, 'fixed_transfer', r['metrics'][0], p, '; '.join(r['limitations'])))
        if d == 'wn18rr':
            p = A / 'llama_four_seed2026/wn18rr/result.json'
            r = read(p)
            b1.append(row(LLAMA, d, 'local_B1', find_metric(r['metrics'], 'b1'), p,
                          '同本地历史任务口径；与Full直接EM差+4.02pp；不是原论文严格复现。'))
        else:
            b1.append({'backbone': LLAMA, 'dataset': NAMES[d], 'variant': 'local_B1', 'seed': 2026,
                       'n': None, **dict.fromkeys(KEYS), 'note': 'B1仅作冻结教师训练；按用户要求未进行独立完整测试。',
                       'source_file': '11_paper/artifacts/llama_four_seed2026/published_llama_reference.json',
                       'source_pointer': 'limitations'})
    hpfile = A / 'llama_four_seed2026/adaptive_hpo/fb15k237_2/result.json'
    hpo = read(hpfile)
    hpm = dict(zip(KEYS, [100 * hpo[k] for k in ['selected_test_em', 'selected_h1', 'selected_mrr', 'selected_h3']]))
    main.append(row(LLAMA, 'fb15k237_2', 'adaptive_hpo', {'n': 10000, **hpm}, hpfile,
                    '看过固定配置测试结果后触发的自适应开发；trial2 step64，由完整验证EM选定；不得拼接固定模型的H@1。',
                    pointer='selected_test_em/selected_h1/selected_mrr/selected_h3'))
    TABLES['01_main_metrics'] = main
    TABLES['02_local_B1'] = b1

    # Reported literature is deliberately a separate provenance class.
    lit = []
    values = {QWEN: {'raw': [14.74, 79.65, 83.09, 77.38], 'context': [41.19, 79.19, 73.32, 81.38],
                      'GRIP': [64.30, 88.75, 94.42, 87.74]},
              LLAMA: {'raw': [28.08, 56.66, 71.03, 20.05], 'context': [53.86, 44.68, 47.46, 53.33],
                       'GRIP': [63.26, 77.79, 91.58, 77.40]}}
    pubfile = A / 'llama_four_seed2026/published_llama_reference.json'
    published = read(pubfile)
    register(ROOT / '13_base_method/grip-exp/grip-paper.pdf')
    for backbone, variants in values.items():
        for variant, scores in variants.items():
            for d, score in zip(DS, scores):
                lit.append({'backbone': backbone, 'dataset': NAMES[d], 'method': variant,
                            'direct_em_percent': score, 'h1_percent': None, 'mrr_percent': None, 'h3_percent': None,
                            'provenance': 'paper_reported', 'reported_runs': 5 if d == 'wn18rr' else 1,
                            'paper_table': 2 if d in DS[:2] else 3, 'source_url': published['source_url'],
                            'note': 'arXiv v2 Tables 2/3；2026-11-26复核；不是本地实测，协议等价性未完成核验。'})
    TABLES['03_paper_reference'] = lit
    for m in main:
        d = next(k for k, v in NAMES.items() if v == m['dataset'])
        paper = values[m['backbone']]['GRIP'][DS.index(d)]
        local = next(x for x in b1 if x['backbone'] == m['backbone'] and x['dataset'] == m['dataset'])
        local_em = local['direct_em_percent']
        comparisons.append({'backbone': m['backbone'], 'dataset': m['dataset'], 'variant': m['variant'],
                            'SC_CL_EM_percent': m['direct_em_percent'], 'local_B1_EM_percent': local_em,
                            'delta_local_B1_pp': None if local_em is None or (d == 'wn18rr' and m['backbone'] == QWEN)
                            else m['direct_em_percent'] - local_em,
                            'paper_GRIP_EM_percent': paper, 'delta_paper_GRIP_pp': m['direct_em_percent'] - paper,
                            'interpretation': '文献差值仅数值参照；WN本地Qwen B1差值不作贡献量。',
                            'source_file': m['source_file']})
    TABLES['04_EM_comparisons'] = comparisons
    p = A / 'fb_component_ablation_seed2026/result.json'
    component = read(p)
    for m in component['methods']:
        if m['method'].startswith(('Profile', 'Violation')):
            controls.append(row(QWEN, 'fb15k237_2', m['method'],
                                {'n': m['n'], 'direct_em_percent': m['em_percent']}, p,
                                '组件消融，固定Full获选配置；尚无完整重排。', pointer='methods'))
    for k, z in component['comparisons'].items():
        paired.append({'backbone': QWEN, 'dataset': NAMES['fb15k237_2'], 'comparison': k, 'mode': 'direct',
                       **z['paired_counts'], 'net_correct': z['net_correct'], 'source_file': ref(p)})
    # Direct pairing for the quota and uniform controls.
    for filename, keys in [('fb_frequency_matched_control_seed2026/result.json',
                            ['full_minus_frequency_matched', 'frequency_matched_minus_random9']),
                           ('fb_random9_control_seed2026/result.json', [])]:
        p = A / filename
        r = read(p)
        for key in keys:
            z = r[key]
            paired.append({'backbone': QWEN, 'dataset': NAMES['fb15k237_2'], 'comparison': key, 'mode': 'direct',
                           **z['paired_counts'], 'net_correct': z['net_correct'], 'source_file': ref(p)})
        if not keys:
            paired.append({'backbone': QWEN, 'dataset': NAMES['fb15k237_2'], 'comparison': 'full_minus_random9',
                           'mode': 'direct', **r['paired_counts'], 'net_correct': r['net_correct'], 'source_file': ref(p)})
    TABLES['05_source_controls'] = controls
    p = A / 'fb_k_sensitivity_seed2026/result.json'
    TABLES['06_K_sensitivity'] = [{'backbone': QWEN, 'dataset': NAMES['fb15k237_2'], **m,
                                  'direct_em_percent': None, 'source_file': ref(p),
                                  'note': '仅原10选项排序；同优化步数，非等计算量；K9复用主模型。'} for m in read(p)['metrics']]
    p = A / 'fb_frequency_slices_seed2026/result.json'
    slices = read(p)
    TABLES['07_frequency_slices'] = [{**m, 'source_file': ref(p)} for m in slices['metrics']]
    TABLES['08_paired_changes'] = paired

    contract_path = Path('/home/kieran/grip-cu-runs/llama_four_20261111/contract.json')
    contract = read(contract_path)
    settings_keys = ['lora_r', 'lora_alpha', 'learning_rate', 'weight_decay', 'lambda_candidate', 'temperature',
                     'stop_after_step', 'involve_qa_epochs', 'per_device_train_batch_size',
                     'gradient_accumulation_steps', 'adam_epsilon', 'dtype', 'target_modules']
    datasets = []
    for e in contract['datasets']:
        d = e['dataset']
        for backbone in [QWEN, LLAMA]:
            cp = Path(e['reference_config']) if backbone == QWEN else LL / d / 'sccl/run_config.json'
            c = read(cp)
            settings.append({'backbone': backbone, 'dataset': NAMES[d], 'variant': 'selected_local' if backbone == QWEN else 'fixed_transfer',
                             **{k: c.get(k) for k in settings_keys}, 'seed': 2026, 'K': 9,
                             'effective_batch': c['per_device_train_batch_size'] * c['gradient_accumulation_steps'],
                             'evaluation_max_new_tokens': e['gen_max_length'],
                             'evaluation_options': e['candidate_count'], 'source_file': ref(cp),
                             'note': 'involve_qa_epochs为调度预算；实际在stop_after_step处保留，不表示跑完全部epoch。'})
        bankp = LL / d / 'bank/metadata.json'
        bank = read(bankp)
        trainp = register(Path(e['raw']) / 'train.txt')
        train_n, entities, relations = 0, set(), set()
        for line in trainp.open(encoding='utf-8'):
            if not line.strip():
                continue
            h, relation, t = line.strip().split()
            train_n += 1
            entities.update([h, t])
            relations.add(relation)
        validp = Path(e['valid'])
        valid = read(validp)
        assert len(valid['questions']) == len(valid['answers'])
        datasets.append({'dataset': NAMES[d], 'test_n': e['expected_test'], 'evaluation_options': e['candidate_count'],
                         'validation_n': len(valid['questions']), 'raw_train_triples': train_n,
                         'entities_observed_in_train': len(entities), 'relations_observed_in_train': len(relations),
                         'eligible_relation_QA': bank['rows_written'], 'negative_K': bank['requested_k'],
                         'bank_failed_rows': bank['rows_failed'], 'filter_splits': 'train', 'source_file': ref(bankp),
                         'raw_train_source': ref(trainp), 'validation_source': ref(validp)})
    cp = HP / 'trial_02/training/run_config.json'
    c = read(cp)
    settings.append({'backbone': LLAMA, 'dataset': NAMES['fb15k237_2'], 'variant': 'adaptive_hpo_selected64',
                     **{k: c.get(k) for k in settings_keys}, 'stop_after_step': 64, 'seed': 2026, 'K': 9,
                     'effective_batch': c['per_device_train_batch_size'] * c['gradient_accumulation_steps'],
                     'evaluation_max_new_tokens': 32, 'evaluation_options': 10, 'source_file': ref(cp),
                     'note': 'run_config可反映最终120步训练调用；选定并测试的是第64步冻结权重。'})
    TABLES['09_hyperparameters'] = settings
    TABLES['10_dataset_protocol'] = datasets

    search = []
    for d in report_names:
        p = QSEARCH / d / 'search/trials.json'
        for t in read(p):
            for step, val in t['intermediate_values'].items():
                search.append({'backbone': QWEN, 'dataset': NAMES[d], 'campaign': 'stage2_main_search',
                               'trial': t['number'], 'step': int(step), 'split': 'validation_screen1000',
                               'EM_percent': 100 * val, 'trial_state': t['state'], **t['params'],
                               'source_file': ref(p), 'note': 'PRUNED可能由完整验证提前关停产生，不表示该模型未完成此步。'})
        p = QSEARCH / d / 'search/selection.json'
        r = read(p)
        for z in r['finalists']:
            if 'full_validation_em' in z:
                search.append({'backbone': QWEN, 'dataset': NAMES[d], 'campaign': 'stage2_main_search',
                               'trial': z.get('trial'), 'step': z.get('step'), 'split': 'full_validation',
                               'EM_percent': 100 * z['full_validation_em'], 'source_file': ref(p)})
    for p in sorted(HP.glob('trial_*/rung_*.json')):
        r = read(p)
        search.append({'backbone': LLAMA, 'dataset': NAMES['fb15k237_2'], 'campaign': 'adaptive_hpo',
                       'trial': r['trial'], 'step': r['step'], 'split': 'validation_screen1000',
                       'EM_percent': 100 * r['validation_screen_em'], **r['params'], 'source_file': ref(p)})
    for z in hpo['selection']['candidates']:
        search.append({'backbone': LLAMA, 'dataset': NAMES['fb15k237_2'], 'campaign': 'adaptive_hpo',
                       'trial': z['trial'], 'step': z['step'], 'split': 'full_validation',
                       'EM_percent': 100 * z['full_validation_em'], 'source_file': ref(hpfile)})
    search.append({'backbone': LLAMA, 'dataset': NAMES['fb15k237_2'], 'campaign': 'fixed_parent_validation',
                   'step': 32, 'split': 'full_validation', 'EM_percent': 100 * hpo['selection']['parent_full_validation_em'],
                   'source_file': ref(hpfile)})
    no_go_p = A / 'nell23k_round2_no_go_20261105.json'
    no_go = read(no_go_p)
    for z in no_go['validation_candidates']:
        search.append({'backbone': QWEN, 'dataset': NAMES['nell23k'], 'campaign': 'round2_no_go',
                       'trial': z['trial'], 'step': z['step'], 'split': 'full_validation',
                       'EM_percent': 100 * z['full_validation_em'], **z['params'], 'source_file': ref(no_go_p),
                       'note': '两候选均未晋级，无新增测试结果。'})
    wn_search = ROOT / '08_experiments/Hard_Negative_Contrastive_GRIP/results/hpo/wn18rr_sccl_seed2026'
    for p in sorted(wn_search.glob('lambda*/summary.json')):
        if p.parent.name.endswith('_final_test'):
            continue
        r = read(p)
        slug = p.parent.name.split('_')[0].replace('lambda', '')
        search.append({'backbone': QWEN, 'dataset': NAMES['wn18rr'], 'campaign': 'historical_lambda_search',
                       'trial': p.parent.name, 'step': None,
                       'split': 'validation_screen500' if r['all']['count'] == 500 else 'full_validation',
                       'validation_n': r['all']['count'], 'EM_percent': 100 * r['all']['em'],
                       'lambda_candidate': float(slug.replace('p', '.')), 'source_file': ref(p),
                       'note': '沿用历史记录；源摘要的test字段实际对应processed_val，应按eval_file识别切分。'})
    refp = A / 'nell23k_refinement_test_20261104.json'
    refinement = read(refp)
    search.append({'backbone': QWEN, 'dataset': NAMES['nell23k'], 'campaign': 'adaptive_refinement',
                   'split': 'full_validation', 'validation_n': refinement['validation_count'],
                   'EM_percent': 100 * refinement['validation_correct'] / refinement['validation_count'],
                   'source_file': ref(refp), 'note': '该候选验证提高、测试少3题；作为负结果保留。'})
    TABLES['11_search_validation'] = search

    historical = []
    p = A / 'nell23k_refinement_test_20261104.json'
    r = read(p)
    historical.append(row(QWEN, 'nell23k', 'adaptive_refinement_negative',
                          {'n': r['test_count'], 'direct_em_percent': 100 * r['selected_test_em']}, p,
                          f"相对冻结主模型少{abs(r['delta_correct_vs_parent'])}题；验证净增24题不等于测试增益；不替代主表。"))
    base = ROOT / '08_experiments/Hard_Negative_Contrastive_GRIP/results/candidate_rerank'
    for p in sorted(base.glob('*/summary.json')):
        r = read(p)
        d = next(k for k in DS if p.parent.name.startswith(k))
        metric = {'n': r['count'], 'h1_percent': 100 * r['em']}
        preds = p.parent / 'predictions.jsonl'
        if preds.exists():
            count, reciprocal, h3, n_rank = 0, 0., 0, 0
            for line in register(preds).open(encoding='utf-8'):
                z = json.loads(line)
                count += 1
                rank = z.get('gold_rank')
                if rank is not None:
                    n_rank += 1
                    reciprocal += 1 / rank
                    h3 += rank <= 3
            assert count == r['count']
            if n_rank == count:
                metric.update(mrr_percent=100 * reciprocal / count, h3_percent=100 * h3 / count)
        historical.append(row(QWEN, d, p.parent.name, metric, p,
                              '历史模型/先导评测，不能并入当前获选主模型；200题为固定前缀；EM字段为候选重排H@1。'))
        if r.get('reference_em') is not None:
            historical.append(row(QWEN, d, p.parent.name + '_direct_reference',
                                  {'n': r['reference_count'], 'direct_em_percent': 100 * r['reference_em']},
                                  p, '与该历史重排模型对应的自由生成分数；不是当前主模型。', pointer='reference_em'))
    # Recover the historical reference metrics from retained predictions using
    # the original importer's answer normalization and stable score ordering.
    importer = register(ROOT / '08_experiments/Hard_Negative_Contrastive_GRIP/scripts/import_historical_candidate_rerank.py')
    exact_match = runpy.run_path(str(importer))['exact_match']
    for name in ['b1', 'i0']:
        p = register(Path('/mnt/e/GRIP-CU/artifacts/info_nce_fb15k237_qwen7b_20260921/evaluation') / f'{name}_candidate_score.jsonl')
        n, hits1, hits3, rr, response_correct = 0, 0, 0, 0., 0
        for line in p.open(encoding='utf-8'):
            z = json.loads(line)
            targets = z['target'] if isinstance(z['target'], list) else [z['target']]
            ranked = sorted(z['candidate_scores'], key=lambda x: x['score'], reverse=True)
            rank = next(i for i, item in enumerate(ranked, 1) if exact_match(item['candidate'], targets))
            n += 1
            hits1 += rank == 1
            hits3 += rank <= 3
            rr += 1 / rank
            response_correct += exact_match(z['response'], targets)
        assert n == 10000 and hits1 == response_correct
        historical.append(row(QWEN, 'fb15k237_2', f'historical_{name}_candidate_score_raw',
                              {'n': n, 'h1_percent': 100 * hits1 / n, 'mrr_percent': 100 * rr / n, 'h3_percent': 100 * hits3 / n},
                              p, 'CPU汇总既有逐候选分数；沿用历史导入器的规范化与稳定降序排序；历史B1/i0，i0不是SC-CL。',
                              pointer='all JSONL rows: candidate_scores/target'))
    p = register(ROOT / '13_base_method/grip-exp/outputs/grip_inf/nell23k/nell23k_qwen7b_full_seed2026.jsonl')
    n, correct = 0, 0
    for line in p.open(encoding='utf-8'):
        z = json.loads(line)
        targets = z['target'] if isinstance(z['target'], list) else [z['target']]
        n += 1
        correct += exact_match(z['response'], targets)
    assert n == 4943
    historical.append(row(QWEN, 'nell23k', 'historical_B1_direct_full', {'n': n, 'direct_em_percent': 100 * correct / n},
                          p, 'CPU汇总历史自由生成预测；与当前主表B1不是同一训练配置，不替换84.58%的当前B1。',
                          pointer='all JSONL rows: response/target'))
    TABLES['12_historical_pilots'] = historical
    for sheet, s in [('13_sampler_diagnostics', 'sampling_diagnostics_seed2026/source_data/method_summary.csv'),
                     ('14_sampling_distribution', 'sampling_distribution_seed2026/source_data/distribution_metrics.csv')]:
        p = register(A / s)
        TABLES[sheet] = [{**r, 'source_file': ref(p), 'note': '抽样分布描述量，不是测试集性能。'}
                         for r in csv.DictReader(p.open(encoding='utf-8-sig'))]
    for p in [A / 'llama_four_seed2026/completion_audit.json',
              A / 'llama_four_seed2026/adaptive_hpo/fb15k237_2/completion_audit.json']:
        read(p)
    TABLES['15_source_index'] = list(SOURCES.values())


def write_files():
    OUT.mkdir(parents=True, exist_ok=True)
    book = Workbook()
    book.remove(book.active)
    for name, rows in TABLES.items():
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with (OUT / f'{name}.csv').open('w', newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in r.items()})
        ws = book.create_sheet(name)
        ws.append(fields)
        for r in rows:
            ws.append([json.dumps(r.get(k), ensure_ascii=False) if isinstance(r.get(k), (dict, list)) else r.get(k) for k in fields])
        ws.freeze_panes = 'D2'
        ws.auto_filter.ref = ws.dimensions
        for cell in ws[1]:
            cell.fill = PatternFill('solid', fgColor='1F4E78')
            cell.font = Font(color='FFFFFF', bold=True)
            cell.alignment = Alignment(wrap_text=True)
        ws.row_dimensions[1].height = 32
        for idx, field in enumerate(fields, 1):
            ws.column_dimensions[get_column_letter(idx)].width = 58 if field in ('note', 'source_file', 'interpretation') else min(30, max(15, len(field) + 2))
            for cells in ws.iter_cols(min_col=idx, max_col=idx, min_row=2):
                for c in cells:
                    c.alignment = Alignment(vertical='top', wrap_text=True)
                    if isinstance(c.value, float):
                        c.number_format = '0.0000' if 'percent' in field or field.endswith('_pp') else '0.00000000'
    book.save(OUT / '实验结果汇总_四数据集_双基座.xlsx')
    (OUT / 'all_results.json').write_text(json.dumps({'as_of': '2026-11-26', 'units': 'percent; deltas are percentage points; null = not measured/not found',
                                                     'tables': TABLES}, ensure_ascii=False, indent=2) + '\n')
    # Standalone, manuscript-ready tabular body; needs booktabs in the host document.
    lines = ['% All values are percent. -- denotes unmeasured. WN is historical/exploratory.',
             r'\begin{tabular}{lllrrrr}', r'\toprule',
             r'Backbone & Dataset & Phase & EM & H@1 & MRR & H@3 \\', r'\midrule']
    for r in TABLES['01_main_metrics']:
        vals = ['--' if r[k] is None else f'{r[k]:.2f}' for k in KEYS]
        lines.append(' & '.join([r['backbone'], r['dataset'], r['variant'].replace('_', r'\_'), *vals]) + r' \\')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (OUT / 'main_metrics.tex').write_text('\n'.join(lines) + '\n')


def write_report():
    main = TABLES['01_main_metrics']
    columns = ['backbone', 'dataset', 'variant', 'n', *KEYS]
    text = '''# 四数据集、双基座实验结果与论文写作素材

核对日期：2026-11-26。基座为 Qwen2.5-7B-Instruct 与 Llama-3.1-8B-Instruct，方法在当前产物中统一记为 SC-CL（用户对话中的 sc-vl 对应此实验链）。这是写作素材包，未修改正式稿件，也未启动新训练或评测。

## 文件与口径

- `实验结果汇总_四数据集_双基座.xlsx`：15张工作表，主表、本地B1、文献参照、差值、消融/来源、K、切片、配对变化、超参、数据协议、验证搜索、历史试跑、采样统计和来源索引。
- `01_main_metrics.csv`：8个基座×数据集组合，加1行Llama–FB自适应调参结果。`all_results.json`保留原始精度；所有CSV用UTF-8 BOM便于Excel打开。
- `main_metrics.tex`：可复制的booktabs表体。`15_source_index.csv`记录每个已使用本地源文件的SHA256及大小，原始预测/权重仍保留在既有位置，不复制到材料包。
- EM为完整测试集自由生成答案的exact match；H@1/MRR/H@3为**同题原候选选项内排序**。后者不是全关系词表或传统全实体 filtered KGC 排名。所有主指标单位为百分数；差值为百分点。
- WN原候选为11选项，另外三图为10选项；训练负例K=9与评测选项数是两个参数。只比较同一测试集/规则下的结果。
- 空白/“—”是未测或未找到可核验的对应模型评测；不能补成0，不能用另一模型/另一检查点的指标补齐。
- 本包覆盖可追溯的两基座四图主实验、相关受控实验、已完成搜索及历史7B先导记录；环境smoke、进程重启和重复导出不计新实验。采样诊断中的uniform expected为数学期望参照，不是训练后性能。正式主表仍是单种子seed=2026，不提供虚构标准差、显著性或“所有数据集均提升”的说法。

## 主实验完整指标

'''
    text += md(main, columns)
    text += '''

Qwen–CoDEx-M对应主模型只核验到完整测试EM，未找到完整排名产物，三项排名指标留空。Qwen–WN属于历史探索性结果；其历史候选池、55/2709条实体对未核验和本地B1复现差异都必须保留。Qwen三图为各自验证选定配置，Llama固定配置沿用对应Qwen获选超参；两者不是相同调参预算下的基座优劣试验。

Llama–FB固定配置：EM=74.42，H@1=95.22；自适应调参：EM=77.60，H@1=88.92。直接EM提高3.18pp而H@1下降6.30pp。两行对应不同模型，不可写成“EM77.60、H@1 95.22”的虚构组合。调参是在固定配置测试结果暴露后触发，随后按验证集选模，并对获选模型做一次新完整测试；因此标注adaptive开发，不能称未触碰测试的确认性研究。

## 与本地B1及原论文比较

'''
    text += md(TABLES['04_EM_comparisons'], ['backbone', 'dataset', 'variant', 'SC_CL_EM_percent', 'local_B1_EM_percent', 'delta_local_B1_pp', 'paper_GRIP_EM_percent', 'delta_paper_GRIP_pp'])
    text += '''

文献数值取自[GRIP arXiv v2 Tables 2–3](https://arxiv.org/html/2511.07457v2)，2026-11-26已再次核对原网页。原文WN报告5次均值，其他图为单次结果；文献未提供可直接填入此表的同口径H@1/MRR/H@3。表中与文献的差值只是数值参照，不能等同于严格复现后的净方法收益。完整raw/context/GRIP三种文献参照共24行，见工作表03。

Qwen相对本地B1：FB +8.03pp、CoDEx-M +2.24pp、NELL23K +3.22pp；包含验证调参及部分优化设置差异，不能全归因于采样器。Qwen–WN本地B1为32.673899%，明显低于原文64.30%，故不报告该巨大差值为方法贡献。Llama–WN本地B1为80.185067%，SC-CL为84.205488%，同本地历史任务下+4.020421pp、净增126题；其余三图按用户要求只训练B1冻结教师，没有独立本地B1完整测试。

## 来源对照、组件消融

'''
    text += md(TABLES['05_source_controls'], ['dataset', 'variant', *KEYS])
    text += '''

可直接写入结果段落：在FB15K237-2上，固定获选配置下Full的EM为89.90%，均匀随机为86.48%，Profile-only为84.89%，Violation-only为87.09%；Full相对两单信号的观测差值分别为5.01pp与2.81pp。结构单信号低于均匀随机1.59pp，因此不能宣称结构单独带来稳定增益。

频率控制需保留两种定义：①Full逐题频率桶配额匹配的随机采样，EM89.83%，与Full只差0.07pp（纠错348、退化341、净增7题），H@1只差0.13pp；②独立按训练关系频次成比例、无放回采样，EM70.57%、H@1 87.01%。第二个负结果说明该特定独立频次规则在固定配置下不足，不能消除第一个强对照的解释压力，也不能证明所有频率规则无效。

跨图来源结果的边界：NELL Full比配额对照EM高约0.263pp、H@1低约0.303pp；WN高约8.488pp/8.073pp但有历史候选池等限制。CoDEx-M尚无完整同类来源对照，采样诊断图存在不等于该消融已经训练并评测。

## K值与关系频次切片

'''
    text += md(TABLES['06_K_sensitivity'], ['k', 'n', 'h1_percent', 'mrr_percent', 'h3_percent'])
    text += '''

K=3/9/15的排序结果变化有限、非单调；这是单种子固定步数下的排序敏感性，不支持K=9全局最优或自由生成跨K稳健性。训练步数相同不代表训练计算量相同。

FB分层完整20行及按关系等权宏平均见工作表07。低频组412题，Full EM60.92%，配额匹配65.05%，Full低4.13pp；全体215个测试关系的宏平均EM为75.21%和76.15%。因此不能把整体微平均领先写成长尾关系的普遍改善。划分阈值来自训练关系频率，未按测试效果挑阈值。

## 实验设置素材

'''
    text += md(TABLES['09_hyperparameters'], ['backbone', 'dataset', 'variant', 'lora_r', 'lora_alpha', 'learning_rate', 'lambda_candidate', 'temperature', 'stop_after_step', 'involve_qa_epochs', 'effective_batch'])
    text += '''

表格超参在Excel/CSV/JSON中保留完整精度；本文Markdown浮点数只作显示，**复现应读工作表09，不能采用此处两位小数的学习率**。默认有效batch为512；LoRA模块为down_proj/up_proj/gate_proj，bf16、Adam epsilon=1e-8；具体图的rank、alpha、调度预算和获选步数如表。调度epoch预算不等于实际完成epoch，实际保留步数WN125、其余固定配置32。Llama–FB追加模型选第64步。Qwen–NELL主结果记录方法Adam epsilon1e-8、B1为1e-4；Qwen–CoDEx-M方法microbatch1、B1为2，均需在公平性说明中披露。

构建关系负例时仅使用训练关系词表及训练图已知实体对关系过滤；结构画像与冻结B1分数用于构建固定、可审计的候选库。四图Llama候选库均K=9且无构建失败行，关系QA数量和评测选项数见工作表10。Llama沿用数据源与候选构建超参，但重新训练基座自身的图LoRA和冻结教师，并非将Qwen权重直接移植。评测生成预算WN1000、其余32，需保留该历史设置差异。

## 超参搜索和负结果

工作表11逐行列出Qwen三主图已有搜索的验证screen/full-validation记录，以及Llama–FB四配置、8个screen记录和两个完整验证候选。验证screen与完整验证集不是相同样本，不能直接按两者分数排模型；最终模型由完整验证EM选出。

Llama–FB：四配置累计184次优化更新，screen逐阶段保留4/2/1/1组；trial2第64步完整验证77.707442%，第120步73.601369%，固定父模型73.681209%，故选第64步。候选库及Stage1固定，主要搜索学习率/候选损失权重并分配步数。测试EM77.60低于文献77.79约0.19pp，不能写成已超越文献FB结果。

Qwen–NELL追加续训：完整验证较父模型增加24题，但测试4337/4943（87.740239%），比冻结主模型少3题。随后两候选完整验证87.575758%与87.939394%，均未晋级，没有新增测试。工作表12保留续训负结果、旧版NELL模型和固定前缀200题试跑，防止历史91.52%排名等数值误代当前主结果。

## 可复用写作表述与待补项

主结果表述：我们在Qwen2.5-7B-Instruct与Llama-3.1-8B-Instruct上，对WN18RR、FB15K237-2、CoDEx-M和NELL23K进行单种子评测。除自由生成EM外，我们单独报告原候选集合内的重排指标。Llama固定迁移配置在四图取得84.21%、74.42%、94.88%、85.88% EM；FB的验证驱动自适应跟进将EM提高到77.60%，并伴随排序H@1下降。上述结果展示方法在另一基座上的可运行性及性能，但不构成所有数据集统一超过原GRIP或跨种子稳定性的证据。

消融表述：受控来源替换显示Full在FB固定配置下优于均匀随机及两个单信号分支；Full诱导配额随机在整体指标上接近Full，且部分长尾指标更优。因此现有实验证据支持特定配置下的系统收益，尚未识别超出频率构成的独有联合选择收益。

写作中需明确留空/限制：Qwen–CoDEx-M完整重排、CoDEx-M来源对照、Llama三图本地B1完整测试、更多随机种子及不确定性、WN实体对核验与B1复现差异、严格原文任务/调度协议等价性；本次没有启动这些实验。对两基座的差异不作单纯模型能力因果解释。无需更改方法名字或论文类型来使用本素材，但不能把未完成项目写成已完成结论。

## 重建与存储

在仓库根目录运行：

```bash
/home/kieran/miniconda3/envs/guardenv/bin/python 11_paper/tools/collect_experiment_results_20261126.py
```

脚本只读已有结果与配置，输出轻量表格；不下载模型、不复制权重、不改正式稿件、不启动GPU任务。来源索引保留原始预测、配置、报告位置及SHA；E盘/HOME保留区若迁移，需同步更新来源路径。
'''
    # Precision-safe hyperparameter presentation in prose-facing table.
    text = text.replace('复现应读工作表09，不能采用此处两位小数的学习率', '复现应读工作表09；本表学习率以科学计数显示')
    start = text.index('| backbone | dataset | variant | lora_r |')
    end = text.index('\n\n表格超参', start)
    rows = []
    for r in TABLES['09_hyperparameters']:
        z = dict(r)
        z['learning_rate'] = f"{r['learning_rate']:.8g}"
        z['lambda_candidate'] = f"{r['lambda_candidate']:.6g}"
        z['temperature'] = f"{r['temperature']:.6g}"
        rows.append(z)
    text = text[:start] + md(rows, ['backbone', 'dataset', 'variant', 'lora_r', 'lora_alpha', 'learning_rate', 'lambda_candidate', 'temperature', 'stop_after_step', 'involve_qa_epochs', 'effective_batch']) + text[end:]
    data_table = md(TABLES['10_dataset_protocol'], ['dataset', 'raw_train_triples', 'entities_observed_in_train',
                    'relations_observed_in_train', 'validation_n', 'test_n', 'eligible_relation_QA', 'evaluation_options'])
    text = text.replace('## 超参搜索和负结果', '本地数据协议计数如下。实体/关系数量仅指训练集中实际出现的集合，不能直接写作包含所有切分的官方全局数量；FB报告的是本地10,000题评测队列。\n\n' + data_table + '\n\n## 超参搜索和负结果')
    text = text.replace('variant |', '配置阶段 |').replace('backbone |', '基座 |').replace('dataset |', '数据集 |')
    text = text.replace('direct_em_percent', '直接EM(%)').replace('h1_percent', 'H@1(%)').replace('mrr_percent', 'MRR(%)').replace('h3_percent', 'H@3(%)')
    (OUT / 'README.md').write_text(text, encoding='utf-8')


def validate():
    rows = TABLES['01_main_metrics']
    assert len(rows) == 9
    for r in rows:
        assert r['n'] == {'WN18RR': 3134, 'FB15K237-2': 10000, 'CoDEx-M': 10311, 'NELL23K': 4943}[r['dataset']]
        for k in KEYS:
            if r[k] is not None:
                assert 0 <= r[k] <= 100
        assert abs(r['n'] * r['direct_em_percent'] / 100 - round(r['n'] * r['direct_em_percent'] / 100)) < 1e-7
    codex = next(r for r in rows if r['backbone'] == QWEN and r['dataset'] == 'CoDEx-M')
    assert all(codex[k] is None for k in KEYS[1:])
    for r in TABLES['08_paired_changes']:
        assert r['rescue'] - r['regression'] == r['net_correct']
    assert len(TABLES['03_paper_reference']) == 24
    assert len(TABLES['07_frequency_slices']) == 20
    assert len([r for r in TABLES['11_search_validation'] if r['backbone'] == LLAMA and r['split'] == 'validation_screen1000']) == 8
    check = load_workbook(OUT / '实验结果汇总_四数据集_双基座.xlsx', data_only=True)
    assert check.sheetnames == list(TABLES)
    for name, values in TABLES.items():
        assert check[name].max_row == len(values) + 1
    main_sheet = check['01_main_metrics']
    header = [cell.value for cell in main_sheet[1]]
    for i, expected in enumerate(rows, 2):
        for k in KEYS:
            actual = main_sheet.cell(i, header.index(k) + 1).value
            assert actual is None if expected[k] is None else abs(actual - expected[k]) < 1e-10
    with (OUT / '01_main_metrics.csv').open(encoding='utf-8-sig') as f:
        exported = list(csv.DictReader(f))
    assert len(exported) == 9
    for expected, actual in zip(rows, exported):
        for k in KEYS:
            assert (actual[k] == '') if expected[k] is None else abs(float(actual[k]) - expected[k]) < 1e-10
    evidence = {'status': 'passed', 'main_rows': len(rows), 'sheets': {k: len(v) for k, v in TABLES.items()},
                'source_files': len(SOURCES), 'checks': ['source-derived main metrics and integer EM counts',
                'paired rescue minus regression equals net', 'literature separated from local results',
                'missing Qwen CoDEx ranking preserved as null', 'fixed versus adaptive model metrics kept separate',
                '8 Llama validation screens accounted for', 'XLSX reopened: all row counts and main metric cell values verified',
                'CSV numeric precision and null round-trip verified'],
                'new_training_or_gpu_evaluation': False,
                'package_bytes_excluding_this_audit': sum(p.stat().st_size for p in OUT.iterdir() if p.is_file() and p.name != 'validation.json')}
    (OUT / 'validation.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(evidence, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    collect()
    write_files()
    write_report()
    validate()
