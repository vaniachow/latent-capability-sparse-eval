"""Ranking stability metrics with bootstrap confidence intervals."""

from __future__ import annotations

import logging

import numpy as np
from scipy.stats import kendalltau, spearmanr

logger = logging.getLogger(__name__)


def kendall_tau(
    theta_true: np.ndarray, theta_est: np.ndarray
) -> float:
    """Kendall's τ between true and estimated ability rankings.

    Both inputs must be 1-D scores where higher means more able.
    """
    t = _check_1d(theta_true, "theta_true")
    e = _check_1d(theta_est, "theta_est")
    tau, _ = kendalltau(t, e)
    return float(tau)


def spearman_rho(
    theta_true: np.ndarray, theta_est: np.ndarray
) -> float:
    """Spearman's ρ between true and estimated ability rankings."""
    t = _check_1d(theta_true, "theta_true")
    e = _check_1d(theta_est, "theta_est")
    rho, _ = spearmanr(t, e)
    return float(rho)


def observed_accuracy(R: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-model accuracy over observed cells (global mean if none)."""
    n = mask.sum(axis=1)
    acc = (R * mask).sum(axis=1) / np.maximum(n, 1)
    return np.where(n > 0, acc, R[mask].mean())


def bootstrap_kendall_ci(
    theta_true: np.ndarray,
    theta_est: np.ndarray,
    n_resamples: int = 200,
    ci: float = 0.95,
    seed: int = 0,
) -> dict:
    """Bootstrap confidence interval for Kendall's τ.

    Parameters
    ----------
    theta_true, theta_est : np.ndarray
        Ability estimates to compare.
    n_resamples : int
        Number of bootstrap resamples.
    ci : float
        Confidence level.
    seed : int
        Random seed.

    Returns
    -------
    dict with keys 'tau', 'ci_lower', 'ci_upper', 'bootstrap_taus'.
    """
    rng = np.random.RandomState(seed)
    t = _check_1d(theta_true, "theta_true")
    e = _check_1d(theta_est, "theta_est")
    n = len(t)

    taus = np.empty(n_resamples)
    for b in range(n_resamples):
        idx = rng.choice(n, size=n, replace=True)
        tau_b, _ = kendalltau(t[idx], e[idx])
        taus[b] = tau_b

    alpha = (1 - ci) / 2
    lo = np.nanpercentile(taus, 100 * alpha)
    hi = np.nanpercentile(taus, 100 * (1 - alpha))
    point = kendall_tau(theta_true, theta_est)

    logger.info(
        "Bootstrap Kendall τ = %.4f [%.4f, %.4f] (%d resamples)",
        point, lo, hi, n_resamples,
    )
    return {
        "tau": point,
        "ci_lower": float(lo),
        "ci_upper": float(hi),
        "bootstrap_taus": taus,
    }


def _check_1d(x: np.ndarray, name: str) -> np.ndarray:
    """Reject multidimensional abilities, which have no inherent order.

    Projecting them (e.g. onto PC1) gives a score with an arbitrary sign.
    Pass ``Estimator.ranking_scores()`` or ``SyntheticData.ranking_scores()``.
    """
    x = np.asarray(x)
    if x.ndim != 1:
        raise ValueError(
            f"{name} must be 1-D to define a ranking, got shape {x.shape}; "
            "use ranking_scores()."
        )
    return x
