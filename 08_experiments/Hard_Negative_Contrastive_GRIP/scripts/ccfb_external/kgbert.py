"""KG-BERT(b) adaptation. Classify relation text from an ordered entity text pair."""
from pathlib import Path
import math
import sys
import time

from common import Data, RUN, SEED, digest, finish_ranker, ref, require, save, space
import torch
from transformers import (BertForSequenceClassification, BertTokenizerFast,
                          get_linear_schedule_with_warmup, set_seed)

REVISION = '86b5e0934494bd15c9632b12f734a8a67f723594'
BASE = Path.home()/'.cache/huggingface/hub/models--google-bert--bert-base-uncased/snapshots'/REVISION
CONFIG = dict(model='google-bert/bert-base-uncased', revision=REVISION, seed=SEED,
              base_sha256='68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3',
              epochs=20, patience=3, batch=32, lr=5e-5, warmup=0.1, decay=0.01, max_tokens=128)


def load_base(n):
    require(digest(BASE/'model.safetensors') == CONFIG['base_sha256'], BASE)
    tok = BertTokenizerFast.from_pretrained(BASE, local_files_only=True)
    model = BertForSequenceClassification.from_pretrained(BASE, local_files_only=True,
                                                        use_safetensors=True, num_labels=n)
    return tok, model


def encode(tokenizer, pairs, device):
    h, t = zip(*pairs)
    return tokenizer(list(h), list(t), truncation='longest_first', max_length=CONFIG['max_tokens'],
                     padding=True, pad_to_multiple_of=8, return_tensors='pt').to(device)


@torch.no_grad()
def predict(model, tokenizer, data, split):
    model.eval()
    scores = []
    samples = data.splits[split]
    for i in range(0, len(samples), 128):
        rows = samples[i:i+128]
        tokens = encode(tokenizer, [(s['source_node'], s['target_node']) for s in rows], model.device)
        logits = model(**tokens).logits.cpu()
        choices = torch.tensor([[data.rel[k] for k in s['candidate_relations']] for s in rows])
        scores.append(logits.gather(1, choices))
    result = torch.cat(scores)
    require(torch.isfinite(result).all(), 'nonfinite logits')
    return result


def run(method, name):
    require(method == 'kgbert', method)
    space()
    start = time.monotonic()
    out = RUN/method/name
    out.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)
    data = Data(name)
    tok, model = load_base(len(data.labels))
    model.cuda()
    # Exclude biases and LayerNorm weights from AdamW weight decay.
    params = {True: [], False: []}
    for key, p in model.named_parameters():
        params[key.endswith(('bias', 'LayerNorm.weight'))].append(p)
    opt = torch.optim.AdamW([dict(params=p, weight_decay=0. if skip else CONFIG['decay'])
                             for skip, p in params.items()], lr=CONFIG['lr'])
    batch = CONFIG['batch']
    steps = math.ceil(len(data.train)/batch) * CONFIG['epochs']
    schedule = get_linear_schedule_with_warmup(opt, round(steps * CONFIG['warmup']), steps)
    history, stale, best = [], 0, -1
    ckpt = out/'best.pt'
    val = data.splits['validation']
    norm = ref.normalize_answer
    for epoch in range(1, CONFIG['epochs']+1):
        model.train()
        order = torch.randperm(len(data.train)).tolist()
        total = torch.zeros((), device=model.device)
        for i in range(0, len(order), batch):
            triples = [data.train[j] for j in order[i:i+batch]]
            inputs = encode(tok, [(data.nodes[h], data.nodes[t]) for h, _, t in triples], model.device)
            gold = torch.tensor([r for _, r, _ in triples], device=model.device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = model(**inputs, labels=gold).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            total += loss.detach() * len(triples)
            if i % (500*batch) == 0:
                print(name, epoch, i, len(order), round(time.monotonic()-start, 2), flush=True)
        preds = predict(model, tok, data, 'validation').argmax(1).tolist()
        hits = sum(norm(s['candidate_relations'][j]) == norm(s['answer'])
                   for s, j in zip(val, preds, strict=True))
        if hits > best:
            space()
            best, chosen, stale = hits, epoch, 0
            torch.save(model.state_dict(), out/'best.tmp')
            (out/'best.tmp').replace(ckpt)
        else:
            stale += 1
        row = dict(epoch=epoch, loss=float(total)/len(order), validation_correct=hits,
                   n=len(val), best_epoch=chosen, seconds=round(time.monotonic()-start, 2))
        print(method, name, row, flush=True)
        history.append(row)
        save(out/'validation.json', history)
        if stale >= CONFIG['patience']:
            break
    model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
    test = predict(model, tok, data, 'test')
    finish_ranker(data, out, test.tolist(), dict(method=method, config=CONFIG,
                  best_epoch=chosen, validation_correct=best, checkpoint_sha256=digest(ckpt),
                  seconds=round(time.monotonic()-start, 2), source_sha256=digest(__file__),
                  data_code_sha256=digest(Path(__file__).with_name('common.py'))))


if __name__ == '__main__':
    run(*sys.argv[1:])
