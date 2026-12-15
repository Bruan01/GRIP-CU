"""Run with python -B scripts/ccfb_external/test_external.py. No CUDA or weights needed."""
from types import SimpleNamespace
import unittest

from common import scored, ref
from context import Template, Question
from kge import check_scores, Embedding, SETTINGS, Triples, torch
from prior import evaluate


class ExternalTests(unittest.TestCase):
    def test_score_directions(self):
        torch.manual_seed(2026)
        check_scores()
        for kind, cfg in SETTINGS.items():
            triples = Triples(SimpleNamespace(train=[(1, 0, 2), (2, 1, 3)], seen={1, 2, 3}), 'cpu')
            model = Embedding(3, 2, kind, cfg)
            batch = triples.train
            if model.rotate:
                known = model.key(*batch.unbind(1)).sort().values
                loss = sum(model.rotate_loss(batch, known, side) for side in (False, True))
            else:
                loss = model.complex_loss(batch)
            loss.backward()
            for p in model.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())
            q = torch.tensor([[0, 1, 0, 1], [3, 2, 0, 1]])
            y = triples.predict(model, q)
            self.assertEqual(tuple(y.shape), (2, 2))
            x = model.score(model.e.weight.mean(0), model.r.weight[1], model.e.weight[2])
            torch.testing.assert_close(y[1, 1], x)

    def test_tied_and_normalized(self):
        s = dict(candidate_relations=['a car', 'car'], question_id='x', question='q', split='test', answer='car')
        r = scored(s, [1, 1])
        self.assertEqual(r['response'], 'a car')
        self.assertEqual(ref.rank_outcomes({'x': r}, {'x': s['candidate_relations']}), ({'x': True}, 1))
        with self.assertRaises(ValueError):
            ref.rank_outcomes({'x': r}, {'x': list(reversed(s['candidate_relations']))})
        r['scores']['car'] = float('nan')
        with self.assertRaises(ValueError):
            ref.rank_outcomes({'x': r}, {'x': s['candidate_relations']})

    def test_exclusion_and_prior(self):
        rows = [dict(question_id=k, question='q', candidate_relations=['r1', 'r2'],
                     answer=ans, split='test') for k, ans in [('x', 'r2'), ('excluded', 'r1')]]
        data = SimpleNamespace(train=[(0, 1, 2), (2, 1, 1), (0, 0, 1)], rel={'r1': 0, 'r2': 1},
                               test={'x': rows[0]}, splits={'test': rows}, ids={'x': 'r2'},
                               info=lambda: {}, spec={'exclude': 'excluded'})
        stats = evaluate(data)
        self.assertEqual(stats['first_listed']['correct'], 0)
        self.assertEqual(stats['most_frequent']['correct'], 1)
        self.assertEqual(stats['most_frequent']['n'], 1)
        self.assertEqual(stats['all_4944']['n'], 2)
        self.assertEqual(stats['exact_label_rank']['mrr'], 1.)

    def test_rendering(self):
        q = Question('q')
        q.context = 'edges'
        answer = '<answer>[answer]</answer>'
        a = Template('{title} {question}').format(title='graph', question=q) + answer
        b = Template('{title} {question}'+answer).format(title='graph', question=q)
        self.assertEqual(a, b)
        self.assertEqual(b, 'edges\ngraph q'+answer)
        self.assertEqual(str(q), 'q')


if __name__ == '__main__':
    unittest.main()
