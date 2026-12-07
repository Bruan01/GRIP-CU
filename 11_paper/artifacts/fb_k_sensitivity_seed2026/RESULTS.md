# Full SC-CL training-negative K sensitivity

K3 and K15 each use one seed and fixed32/120 optimization, evaluated on the same 10,000-question cohort as reused K9. Direct EM is measured by unconstrained generation; H@1/MRR/H@3 use the original ten test options. Direct EM is 85.42/89.90/90.41% for K=3/9/15; rerank H@1 is 95.28/94.85/95.03%. This single-seed sensitivity does not establish a globally optimal K or superiority to frequency controls across K. K9 total resumed training cost is not remeasured.
