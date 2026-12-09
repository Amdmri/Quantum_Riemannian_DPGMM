"""
RiemannianHelper: drop-in replacement for Helper that extends Kurihara's VDPGM M-step
with Riemannian optimisation on SPD matrices (Hosseini & Sra, Math. Programming 2020).

Only mk_hp_posterior changes:
    1. closed-form variational M-step (exactly Helper.mk_hp_posterior), then
    2. Riemannian refinement of (m_c, B_c) by minimising the collapsed free energy F*
       (q(z) optimised out, eta, xi, q(V) fixed) in the reformulated parameters S_c.
Every other routine (E-step, free energy, splitting, KD-tree, predictive) is inherited
unchanged, so the variational inference method and the bound are those of the paper.
"""

import torch
from Helper import Helper
from RiemannianSPD import VariationalSPDRefiner


class RiemannianHelper(Helper):

    def __init__(self, device=None, dtype=torch.float64):
        super().__init__(device=device, dtype=dtype)
        self.refiner = VariationalSPDRefiner(self)

    def mk_hp_posterior(self, data, q_of_z, hp_prior, opts):
        hp_posterior = super().mk_hp_posterior(data, q_of_z, hp_prior, opts)
        ropts = opts.get("riemannian", None)
        if ropts is None or not ropts.get("enabled", True):
            return hp_posterior
        return self.refiner.refine(data, hp_posterior, hp_prior, opts)
