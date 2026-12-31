"""Tests for the experiment runners' comparison design."""

from __future__ import annotations

from src.experiments.run_active import run_active_experiment
from src.experiments.run_synthetic import run_single


def test_all_estimators_see_the_same_data(tmp_path):
    """Baselines depend only on data and split, so they must agree."""
    rows = [
        run_single(0.5, "mcar", est, seed=0, n_models=20, n_items=30,
                   output_dir=str(tmp_path))
        for est in ("1PL", "MIRT", "MC")
    ]
    for key in ("test_nll_const", "test_nll_oracle", "ability_rmse_const",
                "item_b_rmse_zero", "kendall_tau_train_acc"):
        assert len({r[key] for r in rows}) == 1, key


def test_active_policies_share_start_and_reach_budget(tmp_path):
    df = run_active_experiment(
        budgets=[60, 200], n_models=20, n_items=30, seeds=[0, 1],
        output_dir=str(tmp_path),
    )
    assert set(df["estimator"]) == {"1PL", "2PL"}
    for _, g in df.groupby(["estimator", "seed"]):
        start = g[g["step"] == 0]
        assert start["ability_rmse"].nunique() == 1
        assert (g.groupby("policy")["n_observed"].max() == 200).all()
