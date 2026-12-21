"""Ablation of the prior width of the drift weights. Usage: _abl.py <case> then series.py arguments."""
import sys
import numpy as np
case = sys.argv.pop(1)
import refute_policy, tied_refute, chain_policies
if case == "narrow":     # 6 drift weights at 0.5, the others at 1.5, for the untied refutation and the told planner
    o = refute_policy.StructureBelief.__init__
    def f(self, K, lp, sd_prior=1.5, sd_noise=0.6):
        o(self, K, lp, np.array([0.5] * 6 + [1.5] * 4), sd_noise)
    refute_policy.StructureBelief.__init__ = f
    for cls in [c for c in vars(chain_policies).values() if isinstance(c, type) and "sd_prior" in
                c.__init__.__code__.co_varnames and "n_features" in c.__init__.__code__.co_varnames]:
        o2 = cls.__init__
        def g(self, n_actions, n_features, sd_prior=1.5, sd_noise=0.6, prior_mean=None, o2=o2):
            o2(self, n_actions, n_features, np.array([0.5] * 6 + [1.5] * (n_features - 6)), sd_noise, prior_mean)
        cls.__init__ = g
if case == "wide":       # drift weights at 1.5 for the tied refutation
    o3 = tied_refute.TiedRefutePolicy.__init__
    def h(self, *a, **k):
        o3(self, *a, **k); self.sd = np.full(8, 1.5)
    tied_refute.TiedRefutePolicy.__init__ = h
import series
series.main()
