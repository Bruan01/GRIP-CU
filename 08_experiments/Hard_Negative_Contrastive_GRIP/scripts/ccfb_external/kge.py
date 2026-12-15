"""Train a graph embedding model on train edges, then rank the frozen relation choices."""
import math
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from common import Data, RUN, SEED, digest, finish_ranker, ref, require, save, space

SETTINGS = {
    'complex': dict(dim=256, epochs=100, batch=1024, lr=0.1, n3=0.005,
                    objective='bidirectional multiclass CE', optimizer='Adagrad'),
    'rotate': dict(dim=256, epochs=150, batch=1024, lr=0.001, gamma=12., temperature=1.,
                   negatives=64, objective='filtered self-adversarial', optimizer='Adam'),
}


def product(a, b, conjugate=False):
    ar, ai = a.chunk(2, dim=-1)
    br, bi = b.chunk(2, dim=-1)
    if conjugate:
        bi = -bi
    return torch.cat((ar * br - ai * bi, ar * bi + ai * br), -1)


class Embedding(nn.Module):
    def __init__(self, ne, nr, name, cfg):
        super().__init__()
        d = cfg['dim']
        self.cfg = cfg
        self.e = nn.Embedding(ne, 2*d)
        self.r = nn.Embedding(nr, d if name == 'rotate' else 2*d)
        self.rotate = name == 'rotate'
        if self.rotate:
            self.scale = (cfg['gamma'] + 2) / d
            for p in self.parameters():
                nn.init.uniform_(p, -self.scale, self.scale)
        else:
            for p in self.parameters():
                nn.init.normal_(p, std=0.001)

    def score(self, h, r, t):
        if not self.rotate:
            return (product(h, r) * t).sum(-1)
        theta = r * (math.pi / self.scale)
        diff = product(h, torch.cat((theta.cos(), theta.sin()), -1)) - t
        x, y = diff.chunk(2, dim=-1)
        return self.cfg['gamma'] - (x.square() + y.square() + 1e-15).sqrt().sum(-1)

    def complex_loss(self, batch):
        hi, ri, ti = batch.unbind(1)
        h, r, t = self.e(hi), self.r(ri), self.e(ti)
        tails = F.cross_entropy(product(h, r) @ self.e.weight.T, ti)
        heads = F.cross_entropy(product(t, r, conjugate=True) @ self.e.weight.T, hi)
        penalty = 0.
        for z in (h, r, t):
            real, imag = z.chunk(2, dim=-1)
            penalty = penalty + (real.square() + imag.square()).pow(1.5).sum(-1).mean()
        return 0.5*(heads+tails) + self.cfg['n3'] * penalty

    def key(self, h, r, t):
        return (h * self.r.num_embeddings + r) * self.e.num_embeddings + t

    def rotate_loss(self, batch, known, corrupt_head):
        # Ignore every sampled positive from the training graph, including alternative entities.
        hi, ri, ti = (v[:, None] for v in batch.unbind(1))
        neg = torch.randint(self.e.num_embeddings, (len(batch), self.cfg['negatives']),
                            device=batch.device)
        nh, nt = (neg, ti) if corrupt_head else (hi, neg)
        key = self.key(nh, ri, nt)
        valid = known[torch.searchsorted(known, key).clamp_max(len(known)-1)] != key
        r = self.r(ri)
        pos = self.score(self.e(hi), r, self.e(ti))
        scores = self.score(self.e(nh), r, self.e(nt))
        logits = scores.detach().masked_fill(~valid, -1e9) * self.cfg['temperature']
        w = logits.softmax(-1) * valid
        return -(F.logsigmoid(pos).mean() + (w * F.logsigmoid(-scores)).sum(-1).mean()) / 2


class Triples:
    def __init__(self, data, device):
        # Use node IDs, not surface names (FB15k-237 has duplicate names).
        self.entities = {i: j for j, i in enumerate(sorted(data.seen))}
        self.data = data
        self.train = torch.tensor([(self.entities[h], r, self.entities[t]) for h, r, t in data.train],
                                  dtype=torch.long, device=device)

    def query(self, split):
        rows = self.data.splits[split]
        pairs = [[self.entities.get(i, len(self.entities)) for i in self.data.nodes_of(s)] for s in rows]
        rels = [[self.data.rel[k] for k in s['candidate_relations']] for s in rows]
        return torch.tensor([p + r for p, r in zip(pairs, rels)], device=self.train.device)

    @torch.no_grad()
    def predict(self, model, queries):
        # Keep all questions. Unseen endpoints receive the train entity centroid.
        entities = torch.cat((model.e.weight, model.e.weight.mean(0, keepdim=True)))
        return torch.cat([model.score(entities[q[:, 0:1]], model.r(q[:, 2:]), entities[q[:, 1:2]])
                          for q in queries.split(512)]).cpu()


def check_scores():
    # Each training direction must induce the same triple score as candidate ranking.
    m = Embedding(3, 2, 'complex', SETTINGS['complex'])
    h, t, r = m.e.weight[:1], m.e.weight[1:2], m.r.weight[:1]
    h0, r0, t0 = [torch.view_as_complex(torch.stack(z.chunk(2, -1), -1)) for z in (h, r, t)]
    target = (h0 * r0 * t0.conj()).real.sum()
    torch.testing.assert_close(m.score(h, r, t).sum(), target)
    torch.testing.assert_close((product(t, r, True) * h).sum(), target)
    rot = Embedding(3, 2, 'rotate', SETTINGS['rotate'])
    # pi/2: i times (a+ib) = -b+ia.
    a, b = h.chunk(2, -1)
    test = rot.score(h, torch.full_like(a, rot.scale / 2), torch.cat((-b, a), -1))
    torch.testing.assert_close(test, torch.tensor([rot.cfg['gamma']]), atol=1e-4, rtol=0.)


def run(name, dataset, *, device='cuda', output_root=RUN):
    start = time.monotonic()
    out = output_root / name / dataset
    out.mkdir(parents=True, exist_ok=True)
    space()
    cfg = dict(SETTINGS[name], seed=SEED, device=device, torch_version=str(torch.__version__), validate_every=5, patience=6)
    data = Data(dataset)
    torch.manual_seed(SEED)
    check_scores()
    torch.manual_seed(SEED)
    triples = Triples(data, device)
    query = triples.query('validation')
    norm = ref.normalize_answer
    valid_correct = torch.tensor([[norm(r) == norm(s['answer']) for r in s['candidate_relations']]
                                  for s in data.splits['validation']])
    train = triples.train
    model = Embedding(len(triples.entities), len(data.labels), name, cfg).to(device)
    if model.rotate:
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
        known = model.key(*train.unbind(1)).sort().values
        decay = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[75, 120], gamma=0.2)
    else:
        optimizer = torch.optim.Adagrad(model.parameters(), lr=cfg['lr'])
    history, best, stale, step = [], -1, 0, 0
    checkpoint = out / 'best.pt'
    for epoch in range(1, cfg['epochs']+1):
        model.train()
        loss_sum = torch.zeros((), device=train.device)
        for batch in train[torch.randperm(len(train), device=train.device)].split(cfg['batch']):
            optimizer.zero_grad(set_to_none=True)
            if model.rotate:
                loss = model.rotate_loss(batch, known, step % 2 == 0)
            else:
                loss = model.complex_loss(batch)
            loss.backward()
            optimizer.step()
            step += 1
            loss_sum += loss.detach() * len(batch)
        if model.rotate:
            decay.step()
        if epoch != 1 and epoch % cfg['validate_every']:
            continue
        model.eval()
        pred = triples.predict(model, query)
        require(torch.isfinite(pred).all() and torch.isfinite(loss_sum), 'nonfinite training')
        n_ok = int(valid_correct.gather(1, pred.argmax(1, keepdim=True)).sum())
        if n_ok > best:
            space()
            best, chosen, stale = n_ok, epoch, 0
            torch.save(model.state_dict(), out / 'best.tmp')
            (out / 'best.tmp').replace(checkpoint)
        else:
            stale += 1
        row = dict(epoch=epoch, loss=float(loss_sum)/len(train), validation_correct=n_ok,
                   n=len(query), best_epoch=chosen, seconds=round(time.monotonic()-start, 2))
        print(name, dataset, row, flush=True)
        history.append(row)
        save(out/'validation.json', history)
        if stale >= cfg['patience']:
            break
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    test = triples.predict(model, triples.query('test'))
    finish_ranker(data, out, test.tolist(), dict(method=name, config=cfg,
                  best_epoch=chosen, validation_correct=best, checkpoint_sha256=digest(checkpoint),
                  seconds=round(time.monotonic()-start, 2), source_sha256=digest(__file__),
                  data_code_sha256=digest(Path(__file__).with_name('common.py'))))


if __name__ == '__main__':
    run(*sys.argv[1:])
