"""Regenerate numbers.md from the parquet files in results/.

± is the standard deviation across seeds (ddof=0), not a bootstrap CI.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ORDER = ["1PL", "2PL", "Hybrid", "MC", "MIRT"]
MECHANISMS = {
    "mcar": "MCAR", "mar_topic": "MAR-topic",
    "mar_difficulty": "MAR-difficulty", "mnar_ability": "MNAR-ability",
}
BUDGETS = [500, 1000, 2000]


def _pm(x: pd.Series) -> str:
    x = x.dropna()
    return "—" if x.empty else f"{x.mean():.3f} ± {x.std(ddof=0):.3f}"


def _table(df: pd.DataFrame, cols: dict[str, str], baselines: dict[str, dict[str, str]]) -> list[str]:
    """Rows = estimators (lowest-NLL one bold), then baseline rows.

    ``cols`` maps metric column -> header.  ``baselines`` maps a row label to
    {metric column: column holding that baseline's value}.
    """
    out = ["| Estimator | " + " | ".join(cols.values()) + " |",
           "|---|" + "---:|" * len(cols)]
    best = df.groupby("estimator")["test_nll"].mean().idxmin()
    for est in ORDER:
        sub = df[df["estimator"] == est]
        name = f"**{est}**" if est == best else est
        out.append(f"| {name} | " + " | ".join(_pm(sub[c]) for c in cols) + " |")
    # Baselines depend only on data + split, so any one estimator's rows do
    ref = df[df["estimator"] == "1PL"]
    for label, src in baselines.items():
        cells = [_pm(ref[src[c]]) if c in src else "—" for c in cols]
        out.append(f"| *{label}* | " + " | ".join(cells) + " |")
    return out + [""]


def _grid(df: pd.DataFrame, cols: dict, baselines: dict) -> list[str]:
    out = []
    for rho in sorted(df["density"].unique()):
        for mech, label in MECHANISMS.items():
            cell = df[(df["density"] == rho) & (df["mechanism"] == mech)]
            if not cell.empty:
                out += [f"### ρ={rho}, {label}"] + _table(cell, cols, baselines)
    return out


def _active(df: pd.DataFrame) -> list[str]:
    out = [
        "Ability RMSE at the acquisition step closest to each budget. "
        "Fisher − random is paired by seed; positive means Fisher is worse.", "",
        "| Estimator | Budget | Random | Fisher | Fisher − random | Fisher worse in |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for est in df["estimator"].unique():
        sub = df[df["estimator"] == est]
        for budget in BUDGETS:
            gap = (sub["n_observed"] - budget).abs()
            near = sub.loc[gap.groupby([sub["seed"], sub["policy"]]).idxmin()]
            wide = near.pivot(index="seed", columns="policy", values="ability_rmse")
            diff = wide["fisher"] - wide["random"]
            out.append(
                f"| {est} | {budget} | {_pm(wide['random'])} | {_pm(wide['fisher'])} "
                f"| {diff.mean():+.3f} ± {diff.std(ddof=0):.3f} "
                f"| {(diff > 0).sum()}/{len(diff)} seeds |"
            )
    return out + [""]


def build(results: Path = Path("results")) -> str:
    syn_cols = {
        "ability_rmse": "Ability RMSE", "item_b_rmse": "Item difficulty RMSE",
        "test_nll": "NLL", "test_ece": "ECE", "kendall_tau": "Kendall τ",
    }
    syn_base = {
        "No-model baseline": {
            "ability_rmse": "ability_rmse_const", "item_b_rmse": "item_b_rmse_zero",
            "test_nll": "test_nll_const", "kendall_tau": "kendall_tau_train_acc",
        },
        "True probabilities": {"test_nll": "test_nll_oracle"},
    }
    arc_cols = {"test_nll": "NLL", "test_ece": "ECE", "kendall_tau": "Kendall τ vs full-data ranking"}
    arc_base = {"No-model baseline": {
        "test_nll": "test_nll_const", "kendall_tau": "kendall_tau_train_acc",
    }}

    arc = pd.read_parquet(results / "metabench/arc_results.parquet")
    arc = arc.rename(columns={"kendall_tau_vs_full": "kendall_tau"})
    sparse = pd.read_parquet(results / "metabench_sparsified/arc_grid.parquet")

    out = [
        "# Experiment numbers", "",
        "Generated from `results/` by `python -m src.main --experiment numbers`; do not edit by hand.", "",
        "- ± is the standard deviation across seeds, not a confidence interval. **Bold** = lowest NLL.",
        "- *No-model baseline*: ability = constant, item difficulty = 0, NLL = training mean "
        "everywhere, τ = accuracy on the training cells. For reference, a coin flip has NLL 0.693.",
        "- MIRT and MC are ranked by mean predicted P(correct); a raw multidimensional θ or "
        "singular vector has an arbitrary sign.",
        "- Lowrank DGP: true ability is mean P(correct), z-scored, so RMSE 1 = no information. "
        "Its true item difficulty is 0, so an estimator that shrinks to 0 scores well for free.", "",
        "## Synthetic IRT DGP", "",
        *_grid(pd.read_parquet(results / "synthetic_irt/summary.parquet"), syn_cols, syn_base),
        "## Synthetic lowrank DGP", "",
        *_grid(pd.read_parquet(results / "synthetic_lowrank/summary.parquet"), syn_cols, syn_base),
        "## Metabench ARC — fully observed", "",
        *_table(arc, arc_cols, arc_base),
        "## Metabench ARC — sparsified", "",
        *_grid(sparse, arc_cols, arc_base),
        "### Overall (all densities & mechanisms)", "",
        *_table(sparse, arc_cols, arc_base),
        "## Active selection", "",
        *_active(pd.read_parquet(results / "active/active_results.parquet")),
    ]
    return "\n".join(out)


def write_numbers(path: str = "numbers.md") -> None:
    Path(path).write_text(build())
