"""Reporting scope is independent of SC-CL's frozen B1 teacher dependency."""
import math

PAIRED_SCOPE = 'local_paired'
LITERATURE_SCOPE = 'sccl_with_published_reference'
STAGES = ('preflight_s1', 's1', 'preflight_b1', 'b1', 'score', 'bank',
          'preflight_listed', 'sccl', 'test_b1', 'rank_b1', 'test_sccl', 'rank_sccl')
METRICS = ('direct_em_percent', 'h1_percent', 'mrr_percent', 'h3_percent')


def literature_scope(policy):
    scope = policy.get('comparison_scope', PAIRED_SCOPE)
    if scope not in (PAIRED_SCOPE, LITERATURE_SCOPE):
        raise ValueError('unknown Llama campaign comparison scope: ' + str(scope))
    return scope == LITERATURE_SCOPE


def evaluation_arms(policy):
    return ('sccl',) if literature_scope(policy) else ('b1', 'sccl')


def result_filename(policy):
    return 'sccl_result.json' if literature_scope(policy) else 'result.json'


def required_stages(policy):
    # B1 training and train-only scoring remain part of the method itself.
    arms = evaluation_arms(policy)
    return tuple(s for s in STAGES if not s.startswith(('test_', 'rank_')) or s.split('_', 1)[1] in arms)


def literature_table_rows(references, results):
    rows = []
    for reference in references:
        d = reference['dataset']
        rows.append(dict(dataset=d, method='grip_published', provenance='paper_reported',
            n=None, direct_em_percent=reference['direct_em_percent'], h1_percent=None,
            mrr_percent=None, h3_percent=None, source_url=reference['source_url'],
            reference_table=reference['table'], comparison_scope=LITERATURE_SCOPE))
        result = results.get(d)
        if result is None:
            continue
        if result.get('comparison_scope') != LITERATURE_SCOPE or result.get('status') != 'completed':
            raise ValueError('local result must declare completed literature-comparison scope')
        if result.get('published_reference') != reference:
            raise ValueError('published reference identity differs')
        if len(result['metrics']) != 1 or result['metrics'][0]['method'] != 'sccl':
            raise ValueError('only measured SC-CL belongs in the local main-table arm')
        m = result['metrics'][0]
        if m['dataset'] != d or not isinstance(m['n'], int) or m['n'] <= 0:
            raise ValueError('invalid local dataset/sample count')
        if not all(math.isfinite(m[k]) and 0 <= m[k] <= 100 for k in METRICS):
            raise ValueError('invalid local metrics')
        rows.append(dict(dataset=d, method='sccl', provenance='local_measured', n=m['n'],
            **{k: m[k] for k in METRICS}, source_url='', reference_table='',
            comparison_scope=LITERATURE_SCOPE))
    return rows
