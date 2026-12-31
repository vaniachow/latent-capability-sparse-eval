"""Main entry point for all experiments.

Usage:
    python -m src.main --experiment quickstart
    python -m src.main --experiment synthetic
    python -m src.main --experiment metabench             # ARC from Zenodo (paper)
    python -m src.main --experiment metabench_sparsified  # sparsified ARC (paper)
    python -m src.main --experiment metabench_hf          # HuggingFace variant
    python -m src.main --experiment active
    python -m src.main --experiment figures
    python -m src.main --experiment numbers               # rewrite numbers.md
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def run_quickstart() -> None:
    """Smoke test: small grid, produces one figure."""
    from .data.missingness import mcar_mask
    from .data.splits import split_observed
    from .data.synthetic import generate_synthetic
    from .experiments.run_synthetic import run_single
    from .viz.figures import fig_ability_rmse

    results = []
    for est_name in ["1PL", "2PL", "MC"]:
        res = run_single(
            density=0.3,
            mechanism="mcar",
            estimator_name=est_name,
            seed=0,
            n_models=30,
            n_items=50,
            output_dir="results/quickstart",
        )
        results.append(res)

    df = pd.DataFrame(results)
    df.to_parquet("results/quickstart/summary.parquet", index=False)

    fig_ability_rmse(df)
    logger.info("Quickstart complete. Figure saved to figures/")


def run_synthetic() -> None:
    """Run the full synthetic experiment grid for both DGPs."""
    from .experiments.run_synthetic import run_full_grid

    for dgp in ["irt", "lowrank"]:
        df = run_full_grid(
            output_dir=f"results/synthetic_{dgp}",
            n_workers=1,
            dgp=dgp,
        )
        logger.info("Synthetic grid (%s): %d runs completed", dgp, len(df))


def run_active() -> None:
    """Run the active selection experiment."""
    from .experiments.run_active import run_active_experiment

    df = run_active_experiment()
    logger.info("Active experiment: %d rows", len(df))


def run_metabench() -> None:
    """Run the fully observed ARC experiment on the Zenodo data."""
    from .experiments.run_metabench_zenodo import run_metabench_zenodo

    df = run_metabench_zenodo()
    logger.info("Metabench ARC: %d rows", len(df))


def run_metabench_sparsified() -> None:
    """Run the sparsified ARC grid."""
    from .experiments.run_metabench_sparsified import run_full_grid

    df = run_full_grid()
    logger.info("Sparsified ARC: %d rows", len(df))


def run_metabench_hf() -> None:
    """Run the HuggingFace Metabench experiment (not used in the paper)."""
    from .experiments.run_metabench import run_metabench as _run

    df = _run()
    logger.info("Metabench: %d estimators evaluated", len(df))


def run_numbers() -> None:
    """Rewrite numbers.md from cached results."""
    from .summarize import write_numbers

    write_numbers()
    logger.info("numbers.md written.")


def run_figures() -> None:
    """Regenerate all figures from cached results."""
    from .viz.figures import (
        fig_ability_rmse,
        fig_active_learning,
        fig_item_rmse,
        fig_kendall_tau,
        fig_metabench,
        fig_metabench_sparsified_nll,
        fig_metabench_sparsified_tau,
        fig_nll_ece,
    )

    for dgp in ["irt", "lowrank"]:
        syn_path = Path(f"results/synthetic_{dgp}/summary.parquet")
        suffix = f"_{dgp}"
        if syn_path.exists():
            df = pd.read_parquet(syn_path)
            df_valid = df.dropna(subset=["ability_rmse"])
            if not df_valid.empty:
                fig_ability_rmse(df_valid, suffix=suffix)
                fig_item_rmse(df_valid, suffix=suffix)
                fig_nll_ece(df_valid, suffix=suffix)
                fig_kendall_tau(df_valid, suffix=suffix)
                logger.info("Synthetic figures (%s) generated.", dgp)
        else:
            logger.warning("No synthetic results found at %s", syn_path)

    active_path = Path("results/active/active_results.parquet")
    if active_path.exists():
        fig_active_learning(pd.read_parquet(active_path))
        logger.info("Active figure generated.")

    mb_path = Path("results/metabench/arc_results.parquet")
    if mb_path.exists():
        fig_metabench(pd.read_parquet(mb_path))
        logger.info("Metabench figure generated.")

    sp_path = Path("results/metabench_sparsified/arc_grid.parquet")
    if sp_path.exists():
        df = pd.read_parquet(sp_path)
        fig_metabench_sparsified_nll(df)
        fig_metabench_sparsified_tau(df)
        logger.info("Sparsified ARC figures generated.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Latent capability estimation experiments")
    parser.add_argument(
        "--experiment",
        choices=[
            "quickstart", "synthetic", "active", "metabench",
            "metabench_sparsified", "metabench_hf", "figures", "numbers",
        ],
        required=True,
        help="Which experiment to run.",
    )
    args = parser.parse_args()

    dispatch = {
        "quickstart": run_quickstart,
        "synthetic": run_synthetic,
        "metabench": run_metabench,
        "metabench_sparsified": run_metabench_sparsified,
        "metabench_hf": run_metabench_hf,
        "numbers": run_numbers,
        "active": run_active,
        "figures": run_figures,
    }
    dispatch[args.experiment]()


if __name__ == "__main__":
    main()
