"""Sensorimotor alignment baseline (S^2) metric and observation-only sensory readouts."""
from .s2_metric import compute_ee_dtw, compute_s2_score, cosine_gram, dtw_symmetric2, hsic_unbiased_directed
from .s2_readout import ReadoutSpec, ReadoutUnavailable, S2Readout, masked_mean

__all__ = [
    "ReadoutSpec",
    "ReadoutUnavailable",
    "S2Readout",
    "compute_ee_dtw",
    "compute_s2_score",
    "cosine_gram",
    "dtw_symmetric2",
    "hsic_unbiased_directed",
    "masked_mean",
]
