"""Export manuscript-only figure views from immutable, audited plot sources.

This changes display membership only. No sampling, scoring or training is run.
The original exporters and all original figures remain unchanged.
"""
from pathlib import Path
import json
import hashlib

ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / '11_paper/main/figures'
EXCLUDED = 'quota_observed'


def replace_once(text, old, new):
    assert text.count(old) == 1, f'Archived plotting source changed: {old}'
    return text.replace(old, new)


def load_source(path, changes):
    text = path.read_text()
    for old, new in changes:
        text = replace_once(text, old, new)
    namespace = {'__file__': str(path), '__name__': '_manuscript_display_exporter'}
    exec(compile(text, str(path), 'exec'), namespace)
    return namespace


def main():
    source = FIGURES / 'sampling_diagnostics_seed2026/build_figures.py'
    changes = [
        ("ORDER = ['legal_uniform_expected','uniform_observed','quota_observed','full']",
         "ORDER = ['legal_uniform_expected','uniform_observed','full']"),
        ("chr(101+j)", "chr(100+j)"),
        ("methods=['uniform_observed','quota_observed','profile_only_observed','violation_only_observed','full']",
         "methods=['uniform_observed','profile_only_observed','violation_only_observed','full']"),
        ("range(5),[LABELS[m]", "range(len(methods)),[LABELS[m]"),
        ("controls=['uniform_observed','quota_observed']", "controls=['uniform_observed']"),
        ('Uniform and quota-matched curves use the completed, aligned control banks.',
         'Uniform curves use the completed, aligned control bank.'),
        ('codexm: no trained Uniform or quota-matched control bank',
         'codexm: no trained Uniform control bank'),
    ]
    diagnostics = load_source(source, changes)
    diagnostics['HERE'] = FIGURES / 'sampling_diagnostics_paper_20261126'
    diagnostics['HERE'].mkdir(parents=True, exist_ok=True)
    diagnostics['main']()

    source = FIGURES / 'sampling_distribution_seed2026/build_figures.py'
    distribution = load_source(source, [
        ('CoDEx-M: no trained Uniform/quota controls.', 'CoDEx-M: no trained Uniform control.'),
    ])
    original_csv = distribution['csv_rows']
    distribution['csv_rows'] = lambda path: [r for r in original_csv(path) if r.get('method') != EXCLUDED]
    original_legend = distribution['legend_handles']
    distribution['legend_handles'] = lambda methods: original_legend([m for m in methods if m != EXCLUDED])
    distribution['HERE'] = FIGURES / 'sampling_distribution_paper_20261126'
    distribution['HERE'].mkdir(parents=True, exist_ok=True)
    distribution['main']()
    for namespace, surface in [(diagnostics, 'paper_main_and_appendix'), (distribution, 'appendix')]:
        output = namespace['HERE']
        manifest = {
            'display_only': True,
            'excluded_method': EXCLUDED,
            'surface': surface,
            'source_builder': str(Path(namespace['__file__']).relative_to(ROOT)),
            'wrapper': str(Path(__file__).relative_to(ROOT)),
            'claim': 'Descriptive sampling diagnostics of the displayed, retained methods; no causal attribution.',
            'render_inspection': 'pending',
            'exports_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted(output.glob('*.pdf'))},
        }
        (output / 'presentation_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
