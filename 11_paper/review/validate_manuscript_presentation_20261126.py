"""CPU-only audit of the display revision; does not edit experimental evidence."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import re
import subprocess
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
MAIN = ROOT / '11_paper/main'
AUDIT = ROOT / '11_paper/artifacts/manuscript_presentation_20261126'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    baseline = json.loads((AUDIT / 'protected_before.json').read_text())
    changed = [p for p, digest in baseline['files'].items() if not (ROOT / p).exists() or sha(ROOT / p) != digest]
    assert not changed, changed
    old_method = (AUDIT / 'method_before.tex').read_text()
    new_method = (MAIN / 'sections/method.tex').read_text()
    # Only the paragraph's experiment pointer changed; all mathematical content
    # and other method text must remain exactly the same.
    def remove_bridge(s):
        return '\n'.join(line for line in s.splitlines() if not line.startswith('结构画像偏向统计特征接近的关系，'))
    assert remove_bridge(old_method) == remove_bridge(new_method)

    old_matrix = json.loads(subprocess.check_output(['git', 'show', baseline['git_head'] + ':11_paper/paper_experiment_matrix.json'], cwd=ROOT, text=True))
    current_matrix = json.loads((ROOT / '11_paper/paper_experiment_matrix.json').read_text())
    current_matrix.pop('manuscript_presentation')
    for row in current_matrix['experiments']:
        row.pop('paper_display', None)
    assert current_matrix == old_matrix, 'Only presentation fields may change in experiment JSON.'
    for filename in ['latest_direct.tex', 'fb_k_sensitivity.tex', 'grip_published_baselines.tex']:
        old = subprocess.check_output(['git', 'show', baseline['git_head'] + ':11_paper/main/tables/' + filename], cwd=ROOT)
        assert (MAIN / 'tables' / filename).read_bytes() == old
    old_manifest = subprocess.check_output(['git', 'show', baseline['git_head'] + ':11_paper/artifacts/table_sources.json'], cwd=ROOT)
    assert (ROOT / '11_paper/artifacts/table_sources.json').read_bytes() == old_manifest

    seen, graphics = {}, set()
    def visit(p):
        p = p.resolve()
        if p in seen:
            return
        text = p.read_text()
        # Ignore ordinary comments but retain escaped percent signs in text.
        text = '\n'.join(re.split(r'(?<!\\)%', line)[0] for line in text.splitlines())
        seen[p] = text
        for name in re.findall(r'\\(?:input|include)\{([^}]+)\}', text):
            target = MAIN / (name if name.endswith('.tex') else name + '.tex')
            if not target.exists():
                target = ROOT / '11_paper/template/iclr2026' / target.name
            assert target.exists(), name
            visit(target)
        for name in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', text):
            target = MAIN / name
            assert target.is_file(), name
            graphics.add(target)
    visit(MAIN / 'main.tex')
    combined = '\n'.join(seen.values())
    excluded = r'配额|quota|frequency[ _-]*matched|freq[ _-]*matched'
    assert not re.search(excluded, combined, re.I)
    labels = [k for k in re.findall(r'\\label\{([^}]+)\}', combined) if '#' not in k]
    duplicates = [k for k, v in Counter(labels).items() if v > 1]
    assert not duplicates, duplicates
    refs = [k for k in re.findall(r'\\(?:ref|eqref|pageref|autoref)\*?\{([^}]+)\}', combined) if '#' not in k]
    assert not (set(refs) - set(labels)), sorted(set(refs) - set(labels))
    cites = {k.strip() for group in re.findall(r'\\cite\w*(?:\[[^\]]*\]){0,2}\{([^}]+)\}', combined) for k in group.split(',') if '#' not in k}
    bib = set(re.findall(r'@\w+\s*\{\s*([^,]+),', (MAIN / 'references.bib').read_text()))
    assert cites <= bib, sorted(cites - bib)
    for p in graphics:
        if p.suffix.lower() == '.pdf':
            text = ''.join(page.extract_text() or '' for page in PdfReader(p).pages)
            assert not re.search(excluded, text, re.I), str(p)

    expected_table_rows = {'fb_controls.tex': 5, 'fb_rerank.tex': 3, 'fb_paired.tex': 5,
                           'fb_frequency_slices.tex': 3, 'fb_macro.tex': 4,
                           'cross_dataset_sources.tex': 4, 'cross_source_pairs.tex': 2}
    for name, expected in expected_table_rows.items():
        text = (MAIN / 'tables' / name).read_text()
        body = text.split(r'\midrule', 1)[1].split(r'\bottomrule')[0]
        assert len([line for line in body.splitlines() if '&' in line]) == expected, name
    assert '70.57' in (MAIN / 'tables/fb_controls.tex').read_text()
    assert '87.01' in (MAIN / 'tables/fb_rerank.tex').read_text()
    for group in ['low', 'middle', 'high']:
        result = json.loads((ROOT / '11_paper/artifacts/fb_frequency_slices_seed2026/result.json').read_text())
        count = next(r for r in result['paired_transitions'] if r['frequency_group'] == group and r['right'] == 'random9')
        assert count['rescue'] - count['regression'] == count['net_correct']
    assert '频率组成的替代解释仍未排除' in combined
    assert '也不证明结构信号具有独立因果收益' in combined

    log = (MAIN / 'build/main.log').read_text()
    assert not re.search(r'LaTeX Warning: (?:Citation|Reference).*undefined|There were undefined|multiply defined|Missing character|Overfull|^!', log, re.M), 'LaTeX reference, glyph or overflow issue'
    pdf = MAIN / 'main.pdf'
    assert sha(pdf) == sha(MAIN / 'build/main.pdf') == sha(ROOT / '11_paper/SC-CL_sota_paper.pdf')
    text = subprocess.check_output(['pdftotext', '-layout', str(pdf), '-'], text=True)
    assert not re.search(excluded, text, re.I)
    # These are the displayed rounded scores unique to the excluded rows.
    for number in ['89.83', '94.72', '97.1517', '87.54', '90.63', '94.73', '78.40', '80.34', '88.97']:
        assert not re.search(r'(?<!\d)' + re.escape(number) + r'(?!\d)', text), number
    assert '70.57' in text and '87.01' in text
    assert '配额' in ''.join(p.extract_text() or '' for p in PdfReader(AUDIT / 'manuscript_before.pdf').pages), 'Before PDF must preserve the original display.'
    compile_notes = []
    if 'Some font shapes were not available' in log:
        compile_notes.append('CJK small-caps font fallback; no missing glyphs')
    underfull_count = len(re.findall(r'Underfull \\vbox', log))
    if underfull_count:
        compile_notes.append(f'{underfull_count} underfull vbox; checked in visual review')
    visual_path = AUDIT / 'render_review.json'
    visual = json.loads(visual_path.read_text()) if visual_path.exists() else {}
    visual_status = 'passed' if visual.get('status') == 'passed' and visual.get('PDF_sha256') == sha(pdf) else 'pending; see render_review.json'
    result = {
        'status': 'passed', 'protected_files_unchanged': len(baseline['files']),
        'method_formulas_and_parameters_unchanged': True,
        'experiment_matrix_only_display_fields_changed': True,
        'main_results_K_and_literature_tables_unchanged': True,
        'reachable_tex_files': len(seen), 'labels': len(labels), 'reference_occurrences': len(refs),
        'citation_keys': len(cites), 'included_graphics': len(graphics),
        'excluded_comparator_in_reachable_tex_or_PDF': False,
        'independent_frequency_proportional_control_retained': True,
        'table_data_rows': expected_table_rows,
        'undefined_references_or_citations': 0, 'overfull_boxes': 0, 'missing_glyphs': 0,
        'compile_notes': compile_notes,
        'PDF_pages': len(PdfReader(pdf).pages), 'PDF_sha256': sha(pdf),
        'new_training_or_model_inference': False,
        'visual_inspection': visual_status,
        'reachable_inputs': sorted(str(p.relative_to(ROOT)) for p in seen),
        'graphics': sorted(str(p.relative_to(ROOT)) for p in graphics),
    }
    (AUDIT / 'validation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ['reachable_inputs', 'graphics']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
