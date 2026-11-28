# FB frequency×difficulty matched control: paired uncertainty

Intervals use a paired nonparametric bootstrap over the 10,000 test questions (20,000 resamples; seed 20261128; percentile 95% CI).

| Metric difference | Estimate (pp) | 95% CI (pp) |
|---|---:|---:|
| Direct EM: Full − joint-matched | +0.8400 | [+0.3200, +1.3600] |
| Direct EM: joint-matched − Random-9 | +2.5800 | [+2.0100, +3.1500] |
| Ranking H@1: Full − joint-matched | +0.2800 | [-0.0800, +0.6300] |
| Ranking H@3: Full − joint-matched | +0.1600 | [+0.0500, +0.2800] |
| Ranking MRR: Full − joint-matched | +0.1942 | [+0.0052, +0.3841] |

These intervals capture question-level sampling uncertainty only. They do not capture training-seed variability, HPO uncertainty, or historical test exposure, and they do not establish a structure-only causal effect.
