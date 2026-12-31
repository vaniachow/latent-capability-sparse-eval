"""Active selection experiment runner.

Fixed budget B ∈ {500, 1000, 2000}; random vs Fisher-info on synthetic MCAR;
ability RMSE vs budget, over several seeds, for 1PL (primary) and 2PL.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..active.fisher import fisher_acquire
from ..active.random import random_acquire
from ..data.missingness import mcar_mask
from ..data.synthetic import generate_synthetic
from ..estimators.irt_1pl import IRT1PL
from ..estimators.irt_2pl import IRT2PL
from ..metrics.recovery import ability_rmse

logger = logging.getLogger(__name__)

BUDGETS = [500, 1000, 2000]
N_MODELS = 100
N_ITEMS = 200
BATCH_SIZE = 100
N_SEEDS = 10
ESTIMATORS = {"1PL": IRT1PL, "2PL": IRT2PL}


def run_active_experiment(
    budgets: list[int] | None = None,
    n_models: int = N_MODELS,
    n_items: int = N_ITEMS,
    seeds: list[int] | None = None,
    estimators: list[str] | None = None,
    output_dir: str = "results/active",
) -> pd.DataFrame:
    """Run the active-selection experiment.

    Starts from an MCAR mask with density min(5%, smallest budget / cells),
    i.e. 2.5% by default, then acquires observations in batches up to the
    largest budget.  Both policies share the data and starting mask per seed.

    Parameters
    ----------
    budgets : list[int]
        Total observation budgets.
    n_models, n_items : int
        Matrix dimensions.
    seeds : list[int], optional
        Seeds for data, starting mask and fits (default: range(N_SEEDS)).
    estimators : list[str], optional
        Keys of ESTIMATORS (default: all).
    output_dir : str
        Output directory.

    Returns
    -------
    pd.DataFrame
    """
    if budgets is None:
        budgets = BUDGETS

    results = []
    for name in estimators or list(ESTIMATORS):
        for seed in seeds if seeds is not None else range(N_SEEDS):
            data = generate_synthetic(
                n_models=n_models, n_items=n_items, latent_dim=1, seed=seed,
            )
            for policy in ("random", "fisher"):
                logger.info("Active: %s seed=%d policy=%s", name, seed, policy)
                results += _run_policy(data, name, policy, seed, budgets)

    df = pd.DataFrame(results)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path / "active_results.parquet", index=False)
    logger.info("Active experiment complete. Results at %s", out_path)
    return df


def _run_policy(
    data, estimator_name: str, policy: str, seed: int, budgets: list[int],
) -> list[dict]:
    """One learning curve: fit, record RMSE, acquire a batch, repeat."""
    n_models, n_items = data.R.shape
    max_budget = max(budgets)
    init_density = min(0.05, min(budgets) / (n_models * n_items))
    mask = mcar_mask(n_models, n_items, init_density, seed=seed)

    rows = []
    step = 0
    while True:
        t0 = time.time()
        est = ESTIMATORS[estimator_name](seed=seed, max_iter=1000, lr=0.05)
        est.fit(data.R, mask)
        n_observed = int(mask.sum())
        rows.append({
            "estimator": estimator_name,
            "seed": seed,
            "policy": policy,
            "n_observed": n_observed,
            "ability_rmse": ability_rmse(data.theta, est.theta),
            "step": step,
            "elapsed_sec": time.time() - t0,
        })

        batch = min(BATCH_SIZE, max_budget - n_observed)
        if batch <= 0:
            return rows
        if policy == "random":
            mask = random_acquire(mask, batch, seed=seed + step)
        else:
            mask = fisher_acquire(est, mask, batch)
        step += 1
