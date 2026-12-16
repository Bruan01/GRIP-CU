"""Unadapted Qwen/Llama via the same GRIP greedy and continuation scorers as Stage 1."""
import json
import sys
import time
from types import SimpleNamespace

from common import CODE, Data, GRIP, PLAN, ROOT, RUN, SEED, digest, ref, require, save, space
from context import Template, sample_context
import torch
import train_listed_contrastive as train
import eval_listed_decode as decode
from ccfb_llama_runtime import load_llama
from hard_negative_grip.scoring import pack_decision_set_rows

MODELS = {'qwen': 'qwen-7b', 'llama': 'llama3-8b'}
GEN = 1000


def prepare(data, use_context, out):
    for path, sha in PLAN['reference_code_sha256'].items():
        require(digest(ROOT/path) == sha, path)
    require(digest(ROOT/'scripts/train_listed_contrastive.py') ==
            '6b661f7c421a503a2b404130409891d72b70b40e1d39d18ff093cae4a6a802e7', 'generation changed')
    meta = dict(context_sha256=None, empty_context=None)
    if use_context:
        manifest = sample_context(data)
        f = out/'context.jsonl'
        ref.write_jsonl(f, manifest)
        other = RUN/('llama_context' if out.parent.name == 'qwen_context' else 'qwen_context')/data.name/f.name
        if other.exists():
            require(digest(f) == digest(other), 'backbones received different subgraphs')
        meta.update(context_sha256=digest(f), empty_context=sum(not x['train_edge_indices'] for x in manifest))
        base = train.GRIPEvalDataset

        class GraphDataset(base):
            template = Template(base.template)

        train.GRIPEvalDataset = GraphDataset
        decode.QUESTION_TEMPLATE = Template(decode.QUESTION_TEMPLATE)
    for s in data.splits['test']:
        kwargs = dict(question=s['question'], title=data.record.get('title', 'nell23k'))
        a = train.GRIPEvalDataset.template.format(**kwargs) + train.GRIPEvalDataset.answer_format
        b = decode.QUESTION_TEMPLATE.format(**kwargs)
        require(a == b, f"Decoder prompts differ for {s['question_id']}")
        require(s['question'] in a, f"Question missing from prompt for {s['question_id']}")
    return meta


def check_windows(data, tokenizer, model_limit):
    """Measure the two actual decoder inputs without changing the frozen questions."""
    rows = data.splits['test']
    title = data.record.get('title', 'nell23k')
    limit = min(model_limit, tokenizer.model_max_length or model_limit)
    inputs = train.GRIPEvalDataset(
        questions=[s['question'] for s in rows], answers=[s['answer'] for s in rows],
        tokenizer=tokenizer, graph=data.record['graph'], title=title, no_graph_context=True)
    max_prompt = max_closed = 0
    for i, row in enumerate(rows):
        ids, _, _ = inputs[i]
        prompt = ids.shape[-1]
        prefix = decode.format_answer_prefix(
            tokenizer, title=title, question=row['question'], system_prompt=decode.SYSTEM_PROMPT,
            question_template=decode.QUESTION_TEMPLATE)
        packed, _ = pack_decision_set_rows(tokenizer, prefix, row['candidate_relations'])
        closed = max(map(len, packed))
        require(max(prompt + GEN, closed) <= limit,
                f"{row['question_id']} exceeds {limit} tokens (greedy {prompt}+{GEN}, closed {closed})")
        max_prompt = max(max_prompt, prompt)
        max_closed = max(max_closed, closed)
    return dict(limit=limit, longest_prompt=max_prompt, longest_closed=max_closed, reserved_for_generation=GEN)


def resume(path, samples):
    if not path.exists():
        return set()
    # Only an interrupted final line may be discarded. Preserve every finished row.
    raw = path.read_bytes().splitlines(keepends=True)
    if raw and not raw[-1].endswith(b'\n'):
        try:
            json.loads(raw[-1])
        except (UnicodeError, json.JSONDecodeError):
            raw.pop()
    rows = [json.loads(line) for line in raw]
    require(len(rows) <= len(samples), path)
    for row, s in zip(rows, samples):
        require(row['question_id'] == s['question_id'] and row['question'] == s['question']
                and row['target'] == [s['answer']] and row['split'] == 'test', path)
    ref.write_jsonl(path, rows)
    return {row['question_id'] for row in rows}


def run(method, name):
    start = time.monotonic()
    backbone, mode = method.split('_')
    require(mode in ('plain', 'context'), mode)
    out = RUN/method/name
    out.mkdir(parents=True, exist_ok=True)
    space()
    torch.manual_seed(SEED)
    data = Data(name)
    ctx = prepare(data, mode == 'context', out)
    model_name = MODELS[backbone]
    cache = GRIP/'model_cache'
    folder = cache/train.HF_DECODER_ONLY_LLMS[model_name].replace('/', '--')
    meta = dict(**data.info(), method=method, seed=SEED, max_new_tokens=GEN, **ctx,
                model=train.HF_DECODER_ONLY_LLMS[model_name], source_sha256=digest(__file__),
                context_code_sha256=digest(CODE/'context.py'), data_code_sha256=digest(CODE/'common.py'),
                model_metadata={p.name: digest(p) for p in sorted(folder.glob('*.json'))})
    require(meta['model_metadata'], folder)
    config = out/'inputs.json'
    if config.exists():
        require(json.loads(config.read_bytes()) == meta, 'Refusing resume with changed inputs')
    else:
        require(not list(out.glob('predictions*.jsonl')), 'unidentified rows')
        save(config, meta)
    if backbone == 'llama':
        train.get_hf_llm_tokenizer = load_llama
    model, tokenizer = train.load_base_model(SimpleNamespace(model_name=model_name, model_cache_dir=str(cache)))
    require(not hasattr(model, 'peft_config') or not model.peft_config, 'unexpected adapter')
    windows = check_windows(data, tokenizer, model.config.max_position_embeddings)
    print('Verified token budgets', windows, flush=True)
    samples = data.splits['test']
    full = {s['question_id']: s for s in samples}
    paths = {'closed': out/'predictions_closed_set.jsonl', 'greedy': out/'predictions_correct.jsonl'}
    # Exercise both decoders on the first real example before committing to a long pass.
    for count in (1, len(samples)):
        for kind, path in paths.items():
            space()
            seen = resume(path, samples)
            if len(seen) >= count:
                continue
            print(time.strftime('%F %T %z'), kind, 'resume', len(seen), 'of', count, flush=True)
            call = decode.evaluate_closed_set if kind == 'closed' else train.evaluate_adapter
            extra = {} if kind == 'closed' else {'max_new_tokens': GEN}
            record = dict(data.record, recurrent_questions=samples[:count])
            call(model, tokenizer, record, splits=('test',), progress_every=50, skip_question_ids=seen,
                 pred_path=path, **extra)
            rows = ref.load_predictions(path, {s['question_id']: s for s in samples[:count]})
            if kind == 'closed':
                ref.rank_outcomes(rows, {k: full[k]['candidate_relations'] for k in rows})
            else:
                for k, r in rows.items():
                    answer = train.official_parse_answer(r['raw_response'])
                    require(answer == r['official_response'] and r['official_correct'] ==
                            train.official_exact_match(answer, r['target']), k)
            print(time.strftime('%F %T %z'), kind, len(rows), round(time.monotonic()-start, 2), flush=True)
    save(out/'complete.json', dict(**meta, token_budget=windows, prediction_sha256=digest(paths['closed']),
                                   greedy_sha256=digest(paths['greedy']), seconds=round(time.monotonic()-start, 2)))


if __name__ == '__main__':
    run(*sys.argv[1:])
