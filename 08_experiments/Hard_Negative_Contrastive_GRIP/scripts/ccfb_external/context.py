"""Select a fixed training-only context independently of relation labels or model outputs."""
import hashlib
import random
from collections import defaultdict

from common import SEED, require


class Question(str):
    """Preserve the original question in JSONL while carrying the rendered context in memory."""


class Template:
    def __init__(self, base):
        self.base = base

    def format(self, *, title, question):
        return question.context + '\n' + self.base.format(title=title, question=str(question))


def render(data, row, selected, dataset_class, serialize):
    edges = [data.record['graph']['edge_list'][i] for i in selected]
    row['question'] = Question(row['question'])
    row['question'].context = dataset_class.context_format.format(
        context_graph=serialize(edges, shuffle=False))


def sample_context(data):
    import numpy as np
    from scipy.sparse import csr_array
    from grip.tasks.utils import edge_list_to_sequence, sample_fixed_hop_size_neighbor
    from grip.tasks.eval_tasks.grip_eval import GRIPEvalDataset

    # Sample nodes with the original outgoing-neighbor routine. Recover directed
    # parallel edges from the train list, not from sums of IDs in a sparse matrix.
    n = len(data.nodes)
    source, target = np.asarray(data.record['graph']['edge_index']).T
    ids = np.arange(len(source))
    graph = csr_array((np.ones(len(source), dtype=np.int64), (source, target)), shape=(n, n))
    outgoing = defaultdict(list)
    for i, (h, _, t) in enumerate(data.train):
        outgoing[h].append((t, i))
    manifest = []
    state = np.random.get_state()
    try:
        for row in data.splits['test']:
            key = row['question_id']
            seed = int.from_bytes(hashlib.sha256(f'{SEED}/{data.name}/{key}'.encode()).digest()[:4], 'big')
            np.random.seed(seed)
            h, t = data.nodes_of(row)
            roots = sorted({h, t} & data.seen)
            chosen = []
            if roots:
                nodes, _ = sample_fixed_hop_size_neighbor(graph, ids, roots, num_nodes=n,
                                                          hop=3, max_nodes_per_hop=5)
                nodes = set(nodes.tolist())
                pool = [i for u in sorted(nodes) for v, i in outgoing[u]
                        if v in nodes and (u, v) not in ((h, t), (t, h))]
                random.Random(seed).shuffle(pool)
                for i in pool:
                    trial = [data.record['graph']['edge_list'][j] for j in [*chosen, i]]
                    if len(edge_list_to_sequence(trial, shuffle=False).encode()) > 2048:
                        break
                    chosen.append(i)
            require(all((data.train[i][0], data.train[i][2]) not in ((h, t), (t, h)) for i in chosen), key)
            render(data, row, chosen, GRIPEvalDataset, edge_list_to_sequence)
            manifest.append(dict(question_id=key, train_edge_indices=chosen,
                                 sha256=hashlib.sha256(row['question'].context.encode()).hexdigest()))
    finally:
        np.random.set_state(state)
    return manifest
