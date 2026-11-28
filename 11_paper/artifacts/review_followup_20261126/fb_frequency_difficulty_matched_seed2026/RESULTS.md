# Frequency x frozen-B1 difficulty matched Random-9

Direct EM: Full 89.9000%, joint-matched 89.0600%. Full minus joint-matched random: +0.8400 pp. Joint-matched random minus uniform random: +2.5800 pp.

Candidate ranking: H@1 94.5700%, MRR 97.0558%, H@3 99.5900%. Full minus joint-matched H@1: +0.2800 pp; MRR: +0.1942 pp.

The control preserves every listed training question's exact joint quota under floor(log2 train-edge count) x five per-question train-only frozen-B1 score-gap bins. It changes the maximum number of distinct relation identities allowed by the legal pool; unavoidable Full identities remain explicitly audited. One seed at the fixed Full optimizer configuration; no equal-FLOPs or equal-HPO claim. This test asks whether Full's selected identities add predictive value beyond matched frequency and B1 difficulty composition; it does not isolate a structure-only causal effect.
