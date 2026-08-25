from __future__ import annotations

from pathlib import Path
import json
import math
import shutil
import time
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from nexreg.evaluation.statistics import paired_analysis, holm
from nexreg.protocols.granite.constants import TABLE5, BACKGROUND_SIZES, PAPER_ALPHA, MIN_SAMPLES_LEAF, B
from nexreg.protocols.granite.auxiliary import run_kin8nm_auxiliary, run_diabetes_auxiliary
from nexreg.protocols.granite.scalability import run_scalability
from nexreg.application.synthetic_study import _true_regimes
from nexreg.data.loaders import load_dataset
from nexreg.data.splitting import granite_split, granite_subsample_indices
from nexreg.models.registry import load_model
from nexreg.models.training import train_model
from nexreg.explainers.response_tensor import ResponseTensor
from nexreg.explainers.losses import GraniteLossOracle, marginal_conditional_effects
from nexreg.methods.granite import GraniteRegionalizer
from nexreg.methods.nex_reg import NexRegRegionalizer

ROOT = Path(__file__).resolve().parents[3]

PAIR_LABELS = {
    "PDP_vs_ICE": "PDP vs ICE",
    "PureRisk_vs_FullRisk": "Pure Risk vs Full Risk",
    "PDP_vs_Mplot": "PDP vs MPlot",
    "PFI_vs_CFI": "PFI vs CFI",
}
MODEL_LABELS = {"gbt": "GBT", "mlp": "MLP", "rf": "RF"}
SCENARIO_LABELS = {
    "synthetic_axis": "Axis-aligned",
    "synthetic_curved": "Curved",
    "synthetic_disconnected": "Disconnected",
}


def _pair_label(pair: str) -> str:
    return PAIR_LABELS.get(pair, pair.replace("_", " "))


def _model_label(model: str) -> str:
    return MODEL_LABELS.get(model, model.upper())


def _bootstrap_paired_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 12345) -> tuple[float, float]:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) == 0 or len(b) == 0:
        return float("nan"), float("nan")
    d = a - b
    if len(d) == 1:
        return float(d[0]), float(d[0])
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=float)
    n = len(d)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[i] = float(np.mean(d[idx]))
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def _savefig(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _ensure_frame(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_csv(path)
    return None


def _overview_table(df: pd.DataFrame) -> pd.DataFrame:
    out = (
        df.groupby(["method", "model", "pair", "depth"], as_index=False)
        .agg(
            n=("remaining_disagreement", "count"),
            mean=("remaining_disagreement", "mean"),
            std=("remaining_disagreement", "std"),
            median=("remaining_disagreement", "median"),
            mean_regions=("realized_regions", "mean"),
            mean_fit_runtime_s=("fit_runtime_s", "mean"),
            mean_eval_runtime_s=("eval_runtime_s", "mean"),
            mean_partition_stability=("partition_stability", "mean"),
        )
        .reset_index(drop=True)
    )
    refs = []
    for pair, mods in TABLE5.items():
        for model, vals in mods.items():
            for depth, val in enumerate(vals):
                refs.append({"pair": pair, "model": model, "depth": depth, "paper_granite_mean": val})
    ref = pd.DataFrame(refs)
    out = out.merge(ref, on=["pair", "model", "depth"], how="left")
    return out


def generate_statistics(input_csv=None, out=None):
    p = Path(input_csv or ROOT / "outputs/runs/table5/combined.csv")
    if not p.exists():
        raise FileNotFoundError(p)
    df = pd.read_csv(p)
    results = []
    keys = ["model", "pair", "depth"]
    for key, g in df.groupby(keys):
        pivot = g.pivot_table(index="seed", columns="method", values="remaining_disagreement", aggfunc="first").dropna()
        if {"GRANITE", "NEX-REG"}.issubset(pivot.columns) and len(pivot):
            nex = pivot["NEX-REG"].to_numpy(dtype=float)
            gra = pivot["GRANITE"].to_numpy(dtype=float)
            st = paired_analysis(nex, gra)
            ci_low, ci_high = _bootstrap_paired_ci(nex, gra)
            diff = nex - gra
            mean_diff = float(np.mean(diff))
            results.append(
                {
                    **dict(zip(keys, key)),
                    "n": int(len(pivot)),
                    "mean_nexreg": float(np.mean(nex)),
                    "std_nexreg": float(np.std(nex, ddof=1)) if len(nex) > 1 else 0.0,
                    "mean_granite": float(np.mean(gra)),
                    "std_granite": float(np.std(gra, ddof=1)) if len(gra) > 1 else 0.0,
                    "mean_diff": mean_diff,
                    "median_diff": float(np.median(diff)),
                    "min_diff": float(np.min(diff)),
                    "max_diff": float(np.max(diff)),
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "shapiro_W": st.get("shapiro", {}).get("statistic", np.nan),
                    "shapiro_p": st.get("shapiro", {}).get("pvalue", np.nan),
                    "t_stat": st.get("paired_t", {}).get("statistic", np.nan),
                    "t_p": st.get("paired_t", {}).get("pvalue", np.nan),
                    "wilcoxon_stat": st.get("wilcoxon", {}).get("statistic", np.nan),
                    "wilcoxon_p": st.get("wilcoxon", {}).get("pvalue", np.nan),
                    "cohen_dz": st.get("cohen_dz", np.nan),
                    "winner": "NEX-REG" if mean_diff < 0 else ("GRANITE" if mean_diff > 0 else "TIE"),
                }
            )
    outdf = pd.DataFrame(results)
    if len(outdf):
        mask = outdf.wilcoxon_p.notna()
        outdf.loc[mask, "wilcoxon_holm"] = holm(outdf.loc[mask, "wilcoxon_p"].values)
        mask_t = outdf.t_p.notna()
        outdf.loc[mask_t, "t_holm"] = holm(outdf.loc[mask_t, "t_p"].values)
    op = Path(out or ROOT / "outputs/statistics/paired.csv")
    op.parent.mkdir(parents=True, exist_ok=True)
    outdf.to_csv(op, index=False)
    return outdf


def generate_tables(input_csv=None, out=None):
    p = Path(input_csv or ROOT / "outputs/runs/table5/combined.csv")
    if not p.exists():
        raise FileNotFoundError(p)
    df = pd.read_csv(p)
    table_dir = Path(out).parent if out else ROOT / "outputs/tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    summary = _overview_table(df)
    table5_path = Path(out or table_dir / "table5_summary.csv")
    summary.to_csv(table5_path, index=False)

    stats_path = ROOT / "outputs/statistics/paired.csv"
    stats_df = _ensure_frame(stats_path)
    if stats_df is None:
        stats_df = generate_statistics(p, ROOT / "outputs/statistics/paired.csv")

    granite_rep = (
        summary[summary["method"] == "GRANITE"]
        .loc[:, ["model", "pair", "depth", "mean", "std", "paper_granite_mean"]]
        .rename(columns={"mean": "reproduced_granite_mean", "std": "reproduced_granite_std"})
    )
    granite_rep["abs_error"] = (granite_rep["reproduced_granite_mean"] - granite_rep["paper_granite_mean"]).abs()
    granite_rep.to_csv(table_dir / "granite_replication.csv", index=False)

    # Wins/losses/ties by model/pair/depth based on the 30 paired seeds.
    win_rows = []
    for (model, pair, depth), g in df.groupby(["model", "pair", "depth"]):
        piv = g.pivot_table(index="seed", columns="method", values="remaining_disagreement", aggfunc="first").dropna()
        if {"GRANITE", "NEX-REG"}.issubset(piv.columns):
            d = piv["NEX-REG"] - piv["GRANITE"]
            nex_wins = int((d < 0).sum())
            gra_wins = int((d > 0).sum())
            ties = int((d == 0).sum())
            win_rows.append(
                {
                    "model": model,
                    "pair": pair,
                    "depth": depth,
                    "nexreg_wins": nex_wins,
                    "granite_wins": gra_wins,
                    "ties": ties,
                    "winner": "NEX-REG" if nex_wins > gra_wins else ("GRANITE" if gra_wins > nex_wins else "TIE"),
                }
            )
    pd.DataFrame(win_rows).to_csv(table_dir / "wins_losses_summary.csv", index=False)

    regional_eff = summary.copy()
    regional_eff["disagreement_per_region"] = regional_eff["mean"] / regional_eff["mean_regions"].clip(lower=1.0)
    regional_eff.to_csv(table_dir / "regional_efficiency.csv", index=False)

    if stats_df is not None and len(stats_df):
        stats_df.to_csv(table_dir / "paired_statistics_table.csv", index=False)
        stats_df.loc[:, [
            "model", "pair", "depth", "n", "shapiro_W", "shapiro_p", "t_stat", "t_p", "t_holm",
            "wilcoxon_stat", "wilcoxon_p", "wilcoxon_holm", "cohen_dz", "ci95_low", "ci95_high", "winner"
        ]].to_csv(table_dir / "statistical_tests_summary.csv", index=False)

    # Partition stability summaries.
    if "partition_stability" in df.columns:
        (
            df.groupby(["dataset", "method", "model", "pair", "depth"], as_index=False)
            .agg(mean_partition_stability=("partition_stability", "mean"), std_partition_stability=("partition_stability", "std"), n=("partition_stability", "count"))
            .to_csv(table_dir / "partition_stability_bike.csv", index=False)
        )

    synth = _ensure_frame(ROOT / "outputs/runs/synthetic_controls.csv")
    if synth is not None and len(synth):
        (
            synth.groupby(["scenario", "method", "depth"], as_index=False)
            .agg(
                n=("synthetic_region_recovery", "count"),
                ari_mean=("synthetic_region_recovery", "mean"),
                ari_std=("synthetic_region_recovery", "std"),
                nmi_mean=("synthetic_region_recovery_nmi", "mean"),
                nmi_std=("synthetic_region_recovery_nmi", "std"),
                stability_mean=("partition_stability", "mean"),
                stability_std=("partition_stability", "std"),
                regions_mean=("regions", "mean"),
                train_fidelity_mean=("train_fidelity", "mean"),
            )
            .to_csv(table_dir / "synthetic_region_recovery.csv", index=False)
        )

    kin = _ensure_frame(ROOT / "outputs/runs/kin8nm_auxiliary.csv")
    if kin is not None and len(kin):
        (
            kin.groupby(["method", "depth"], as_index=False)
            .agg(
                n=("remaining_sobol_disagreement", "count"),
                mean_remaining_sobol_disagreement=("remaining_sobol_disagreement", "mean"),
                std_remaining_sobol_disagreement=("remaining_sobol_disagreement", "std"),
                mean_partition_stability=("partition_stability", "mean"),
            )
            .to_csv(table_dir / "kin8nm_summary.csv", index=False)
        )

    diabetes = _ensure_frame(ROOT / "outputs/runs/diabetes_auxiliary.csv")
    if diabetes is not None and len(diabetes):
        (
            diabetes.groupby(["group"], as_index=False)
            .agg(
                n=("disagreement", "count"),
                mean_disagreement=("disagreement", "mean"),
                std_disagreement=("disagreement", "std"),
                mean_closed_sobol=("closed_sobol", "mean"),
                mean_total_sobol=("total_sobol", "mean"),
            )
            .to_csv(table_dir / "diabetes_group_summary.csv", index=False)
        )

    scale = _ensure_frame(ROOT / "outputs/runs/scalability.csv")
    if scale is not None and len(scale):
        (
            scale.groupby(["method", "n", "d", "depth"], as_index=False)
            .agg(runtime_mean=("runtime_s", "mean"), runtime_std=("runtime_s", "std"), regions_mean=("regions", "mean"))
            .to_csv(table_dir / "scalability_summary.csv", index=False)
        )

    return summary


def _lineplot_with_error(df: pd.DataFrame, x: str, y: str, group: str, path: Path, xlabel: str, ylabel: str, title: str, order: Iterable | None = None):
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    levels = list(order) if order is not None else sorted(df[group].dropna().unique().tolist())
    for level in levels:
        g = df[df[group] == level].sort_values(x)
        if not len(g):
            continue
        ax.plot(g[x], g[y], marker="o", label=str(level))
        if f"{y}_std" in g.columns:
            lo = g[y] - g[f"{y}_std"].fillna(0)
            hi = g[y] + g[f"{y}_std"].fillna(0)
            ax.fill_between(g[x], lo, hi, alpha=0.15)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(frameon=False)
    return _savefig(fig, path)


def _series_stats(df: pd.DataFrame, value: str, by: list[str]) -> pd.DataFrame:
    return df.groupby(by, as_index=False).agg(**{value: (value, "mean"), f"{value}_std": (value, "std")})


def _plot_wins_losses(df: pd.DataFrame, path: Path):
    if not len(df):
        return None
    agg = []
    for pair, g in df.groupby("pair"):
        piv = g.pivot_table(index=["model", "depth", "seed"], columns="method", values="remaining_disagreement", aggfunc="first").dropna()
        if {"GRANITE", "NEX-REG"}.issubset(piv.columns):
            d = piv["NEX-REG"] - piv["GRANITE"]
            agg.append({"pair": pair, "NEX-REG wins": int((d < 0).sum()), "GRANITE wins": int((d > 0).sum()), "Ties": int((d == 0).sum())})
    if not agg:
        return None
    adf = pd.DataFrame(agg).set_index("pair")
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(adf))
    width = 0.25
    for i, col in enumerate(adf.columns):
        ax.bar(x + (i - 1) * width, adf[col].values, width=width, label=col)
    ax.set_xticks(x)
    ax.set_xticklabels([_pair_label(v) for v in adf.index], rotation=20, ha="right")
    ax.set_ylabel("Count across seeds, models and depths")
    ax.set_title("Win/loss/tie summary")
    ax.legend(frameon=False)
    return _savefig(fig, path)


def _plot_difference_distribution(stats_df: pd.DataFrame, path: Path):
    if stats_df is None or not len(stats_df):
        return None
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    vals = stats_df["mean_diff"].dropna().to_numpy(dtype=float)
    ax.hist(vals, bins=min(12, max(5, len(vals))), edgecolor="black")
    ax.axvline(0.0, linestyle="--", linewidth=1)
    ax.set_xlabel("Mean paired difference (NEX-REG - GRANITE)")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of paired mean differences")
    return _savefig(fig, path)


def _plot_geometry_representative(base_dir: Path):
    try:
        ds = load_dataset("bike")
        seed = 0
        sp = granite_split(len(ds.X), seed)
        Xtr = ds.X[sp.train_idx]
        ytr = ds.y[sp.train_idx]
        model_path = ROOT / "outputs/models/bike_gbt_seed0.joblib"
        if model_path.exists():
            model = load_model(model_path)
        else:
            model = train_model(Xtr, ytr, "gbt", "bike", seed, tune=False, validation=True)
        trsz = min(250, BACKGROUND_SIZES["gbt"][0], len(Xtr))
        idx = granite_subsample_indices(len(Xtr), trsz, seed)
        Xb = Xtr[idx]
        yb = ytr[idx]
        oracle = GraniteLossOracle.build(ResponseTensor.build(model, Xb), yb, "PDP_vs_Mplot", ds.categorical_for_conditioning)
        temp_idx = ds.feature_names.index("temp")
        hum_idx = ds.feature_names.index("hum")
        methods = [
            ("GRANITE", GraniteRegionalizer(1, PAPER_ALPHA, MIN_SAMPLES_LEAF, B)),
            ("NEX-REG", NexRegRegionalizer(PAPER_ALPHA, min_samples_leaf=MIN_SAMPLES_LEAF, seed=seed)),
        ]
        for name, reg in methods:
            fit = reg.fit(Xb, oracle, 2, ds.feature_types)
            labels = fit.partition.labels
            fig, ax = plt.subplots(figsize=(6.2, 5.0))
            for lab in sorted(np.unique(labels)):
                m = labels == lab
                ax.scatter(Xb[m, temp_idx], Xb[m, hum_idx], s=20, alpha=0.75, label=f"Region {int(lab)}")
            ax.set_xlabel("Temperature")
            ax.set_ylabel("Humidity")
            ax.set_title(f"Representative Bike regions ({name})")
            ax.legend(frameon=False)
            _savefig(fig, base_dir / f"bike_pdp_mplot_depth1_{name.lower().replace('-', '_')}_regions.pdf")
    except Exception:
        pass


def _plot_pdp_ice_profiles(base_dir: Path):
    try:
        ds = load_dataset("bike")
        seed = 0
        sp = granite_split(len(ds.X), seed)
        Xtr = ds.X[sp.train_idx]
        ytr = ds.y[sp.train_idx]
        model_path = ROOT / "outputs/models/bike_gbt_seed0.joblib"
        if model_path.exists():
            model = load_model(model_path)
        else:
            model = train_model(Xtr, ytr, "gbt", "bike", seed, tune=False, validation=True)
        idx = granite_subsample_indices(len(Xtr), min(220, len(Xtr)), seed)
        Xb = Xtr[idx]
        yb = ytr[idx]
        tensor = ResponseTensor.build(model, Xb)
        oracle = GraniteLossOracle.build(tensor, yb, "PDP_vs_ICE", ds.categorical_for_conditioning)
        methods = {
            "Global": np.zeros(len(Xb), dtype=int),
            "GRANITE": GraniteRegionalizer(1, PAPER_ALPHA, MIN_SAMPLES_LEAF, B).fit(Xb, oracle, 2, ds.feature_types).partition.labels,
            "NEX-REG": NexRegRegionalizer(PAPER_ALPHA, min_samples_leaf=MIN_SAMPLES_LEAF, seed=seed).fit(Xb, oracle, 2, ds.feature_types).partition.labels,
        }
        for feat in ["temp", "hum"]:
            j = ds.feature_names.index(feat)
            x = Xb[:, j]
            order = np.argsort(x)
            fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.0), sharey=True)
            H = tensor.H(j)
            # Global panel.
            pdp = tensor.R[j].mean(1)
            axes[0].plot(x[order], pdp[order], linewidth=2, label="PDP")
            sample_cols = np.linspace(0, len(Xb) - 1, num=min(8, len(Xb)), dtype=int)
            for c in sample_cols:
                axes[0].plot(x[order], tensor.R[j][order, c], linewidth=0.8, alpha=0.35)
            axes[0].set_title(f"Global {feat}")
            axes[0].set_xlabel(feat)
            axes[0].set_ylabel("Response")
            for ax, (name, labels) in zip(axes[1:], [("GRANITE", methods["GRANITE"]), ("NEX-REG", methods["NEX-REG"])]):
                for lab in sorted(np.unique(labels)):
                    ridx = np.where(labels == lab)[0]
                    rx = x[ridx]
                    rorder = np.argsort(rx)
                    region_curve = tensor.R[j][np.ix_(ridx, ridx)].mean(1)
                    ax.plot(rx[rorder], region_curve[rorder], linewidth=2, label=f"Region {int(lab)}")
                ax.set_title(name)
                ax.set_xlabel(feat)
                ax.legend(frameon=False, fontsize=8)
            _savefig(fig, base_dir / f"pdp_ice_{feat}_profiles.pdf")
    except Exception:
        pass


def _plot_pdp_mplot_profiles(base_dir: Path):
    try:
        ds = load_dataset("bike")
        seed = 0
        sp = granite_split(len(ds.X), seed)
        Xtr = ds.X[sp.train_idx]
        ytr = ds.y[sp.train_idx]
        model_path = ROOT / "outputs/models/bike_gbt_seed0.joblib"
        if model_path.exists():
            model = load_model(model_path)
        else:
            model = train_model(Xtr, ytr, "gbt", "bike", seed, tune=False, validation=True)
        idx = granite_subsample_indices(len(Xtr), min(220, len(Xtr)), seed)
        Xb = Xtr[idx]
        yb = ytr[idx]
        tensor = ResponseTensor.build(model, Xb)
        oracle = GraniteLossOracle.build(tensor, yb, "PDP_vs_Mplot", ds.categorical_for_conditioning)
        methods = {
            "Global": np.zeros(len(Xb), dtype=int),
            "GRANITE": GraniteRegionalizer(1, PAPER_ALPHA, MIN_SAMPLES_LEAF, B).fit(Xb, oracle, 2, ds.feature_types).partition.labels,
            "NEX-REG": NexRegRegionalizer(PAPER_ALPHA, min_samples_leaf=MIN_SAMPLES_LEAF, seed=seed).fit(Xb, oracle, 2, ds.feature_types).partition.labels,
        }
        for feat in ["temp", "hum"]:
            j = ds.feature_names.index(feat)
            x = Xb[:, j]
            order = np.argsort(x)
            fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.0), sharey=True)
            a, b = marginal_conditional_effects(oracle.bins[j], tensor.R[j])
            axes[0].plot(x[order], a[order], linewidth=2, label="PDP")
            axes[0].plot(x[order], b[order], linewidth=2, linestyle="--", label="MPlot")
            axes[0].set_title(f"Global {feat}")
            axes[0].set_xlabel(feat)
            axes[0].set_ylabel("Effect")
            axes[0].legend(frameon=False, fontsize=8)
            for ax, (name, labels) in zip(axes[1:], [("GRANITE", methods["GRANITE"]), ("NEX-REG", methods["NEX-REG"])]):
                for lab in sorted(np.unique(labels)):
                    ridx = np.where(labels == lab)[0]
                    rx = x[ridx]
                    rorder = np.argsort(rx)
                    ra, rb = marginal_conditional_effects(oracle.bins[j][ridx], tensor.R[j][np.ix_(ridx, ridx)])
                    ax.plot(rx[rorder], ra[rorder], linewidth=2, label=f"PDP R{int(lab)}")
                    ax.plot(rx[rorder], rb[rorder], linewidth=1.5, linestyle="--", label=f"MPlot R{int(lab)}")
                ax.set_title(name)
                ax.set_xlabel(feat)
                ax.legend(frameon=False, fontsize=7)
            _savefig(fig, base_dir / f"pdp_mplot_{feat}_profiles.pdf")
    except Exception:
        pass


def _plot_synthetic_recovery_visuals(base_dir: Path):
    try:
        scenarios = ["synthetic_axis", "synthetic_curved", "synthetic_disconnected"]
        for scenario in scenarios:
            ds = load_dataset(scenario)
            seed = 0
            sp = granite_split(len(ds.X), seed)
            X = ds.X[sp.train_idx]
            y = ds.y[sp.train_idx]
            anchor = ds.X[sp.test_idx][: min(250, len(sp.test_idx))]
            truth = _true_regimes(scenario, anchor)
            model = train_model(X, y, "gbt", scenario, seed, tune=False, validation=True)
            bg = X[: min(250, len(X))]
            yb = y[: len(bg)]
            oracle = GraniteLossOracle.build(ResponseTensor.build(model, bg), yb, "PDP_vs_ICE")
            preds = {
                "Truth": truth,
                "GRANITE": GraniteRegionalizer(3, PAPER_ALPHA, 10, 40).fit(bg, oracle, 8, ds.feature_types).assign(anchor),
                "NEX-REG": NexRegRegionalizer(PAPER_ALPHA, min_samples_leaf=10, seed=seed).fit(bg, oracle, 8, ds.feature_types).assign(anchor),
            }
            fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1), sharex=True, sharey=True)
            for ax, (name, labels) in zip(axes, preds.items()):
                for lab in sorted(np.unique(labels)):
                    m = labels == lab
                    ax.scatter(anchor[m, 0], anchor[m, 1], s=10, alpha=0.75, label=f"Region {int(lab)}")
                if name != "Truth":
                    ari = adjusted_rand_score(truth, labels)
                    nmi = normalized_mutual_info_score(truth, labels)
                    ax.set_title(f"{name}\nARI={ari:.2f} | NMI={nmi:.2f}")
                else:
                    ax.set_title("Truth")
                ax.set_xlabel("x0")
                ax.legend(frameon=False, fontsize=7)
            axes[0].set_ylabel("x1")
            _savefig(fig, base_dir / f"{scenario}_region_recovery.pdf")
    except Exception:
        pass


def generate_figures(input_csv=None, out=None):
    p = Path(input_csv or ROOT / "outputs/runs/table5/combined.csv")
    if not p.exists():
        raise FileNotFoundError(p)
    df = pd.read_csv(p)

    # Compatibility mode: when an explicit file path is given, create only the main overview there.
    if out is not None:
        op = Path(out)
        tmp = _series_stats(df, "remaining_disagreement", ["method", "depth"])
        return _lineplot_with_error(tmp, "depth", "remaining_disagreement", "method", op, "Depth / capacity level", "Remaining disagreement (%)", "GRANITE vs NEX-REG")

    fig_root = ROOT / "outputs/figures"
    main_dir = fig_root / "main"
    bike_dir = fig_root / "bike"
    geom_dir = fig_root / "geometry"
    synth_dir = fig_root / "synthetic"
    scale_dir = fig_root / "scalability"
    supp_dir = fig_root / "supplementary"
    for d in [main_dir, bike_dir, geom_dir, synth_dir, scale_dir, supp_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Main disagreement figures.
    overall = _series_stats(df, "remaining_disagreement", ["method", "depth"])
    _lineplot_with_error(overall, "depth", "remaining_disagreement", "method", main_dir / "remaining_disagreement_overall.pdf", "Depth / capacity level", "Remaining disagreement (%)", "Overall remaining disagreement", ["GRANITE", "NEX-REG"])

    by_pair = _series_stats(df, "remaining_disagreement", ["method", "pair", "depth"])
    for pair in sorted(by_pair["pair"].unique()):
        g = by_pair[by_pair["pair"] == pair]
        _lineplot_with_error(g, "depth", "remaining_disagreement", "method", bike_dir / f"{pair.lower()}_remaining_disagreement.pdf", "Depth / capacity level", "Remaining disagreement (%)", f"{_pair_label(pair)}", ["GRANITE", "NEX-REG"])

    by_model = _series_stats(df, "remaining_disagreement", ["method", "model", "depth"])
    for model in sorted(by_model["model"].unique()):
        g = by_model[by_model["model"] == model]
        _lineplot_with_error(g, "depth", "remaining_disagreement", "method", main_dir / f"{model}_remaining_disagreement.pdf", "Depth / capacity level", "Remaining disagreement (%)", f"{_model_label(model)}", ["GRANITE", "NEX-REG"])

    # Partition stability for bike.
    if "partition_stability" in df.columns:
        st = _series_stats(df, "partition_stability", ["method", "depth"])
        _lineplot_with_error(st, "depth", "partition_stability", "method", supp_dir / "partition_stability_bike.pdf", "Depth / capacity level", "Partition stability (ARI)", "Bike partition stability", ["GRANITE", "NEX-REG"])

    # Realized regions vs depth.
    if "realized_regions" in df.columns:
        rr = _series_stats(df, "realized_regions", ["method", "depth"])
        _lineplot_with_error(rr, "depth", "realized_regions", "method", supp_dir / "regions_vs_capacity.pdf", "Depth / capacity level", "Realized regions", "Regional budget usage", ["GRANITE", "NEX-REG"])

    # Statistical summary figures.
    stats_df = _ensure_frame(ROOT / "outputs/statistics/paired.csv")
    if stats_df is None:
        stats_df = generate_statistics(p, ROOT / "outputs/statistics/paired.csv")
    _plot_wins_losses(df, supp_dir / "wins_losses.pdf")
    _plot_difference_distribution(stats_df, supp_dir / "paired_difference_distribution.pdf")

    # Synthetic figures.
    synth = _ensure_frame(ROOT / "outputs/runs/synthetic_controls.csv")
    if synth is not None and len(synth):
        for scenario in sorted(synth["scenario"].unique()):
            g = synth[synth["scenario"] == scenario]
            summary = _series_stats(g, "synthetic_region_recovery", ["method", "depth"])
            _lineplot_with_error(summary, "depth", "synthetic_region_recovery", "method", synth_dir / f"{scenario}_recovery.pdf", "Depth / capacity level", "Region recovery (ARI)", f"{SCENARIO_LABELS.get(scenario, scenario)} recovery", ["GRANITE", "NEX-REG"])
            summary_nmi = _series_stats(g, "synthetic_region_recovery_nmi", ["method", "depth"])
            _lineplot_with_error(summary_nmi, "depth", "synthetic_region_recovery_nmi", "method", synth_dir / f"{scenario}_recovery_nmi.pdf", "Depth / capacity level", "Region recovery (NMI)", f"{SCENARIO_LABELS.get(scenario, scenario)} recovery (NMI)", ["GRANITE", "NEX-REG"])
        if "partition_stability" in synth.columns:
            summary_st = _series_stats(synth, "partition_stability", ["method", "depth"])
            _lineplot_with_error(summary_st, "depth", "partition_stability", "method", supp_dir / "partition_stability_synthetic.pdf", "Depth / capacity level", "Partition stability (ARI)", "Synthetic partition stability", ["GRANITE", "NEX-REG"])

    # Scalability figures.
    scale = _ensure_frame(ROOT / "outputs/runs/scalability.csv")
    if scale is not None and len(scale):
        g = _series_stats(scale, "runtime_s", ["method", "n"])
        _lineplot_with_error(g, "n", "runtime_s", "method", scale_dir / "runtime_by_n.pdf", "Number of samples (N)", "Runtime (s)", "Scalability by sample size", ["GRANITE", "NEX-REG"])
        g = _series_stats(scale, "runtime_s", ["method", "d"])
        _lineplot_with_error(g, "d", "runtime_s", "method", scale_dir / "runtime_by_dimension.pdf", "Dimensionality (d)", "Runtime (s)", "Scalability by dimensionality", ["GRANITE", "NEX-REG"])
        g = _series_stats(scale, "runtime_s", ["method", "depth"])
        _lineplot_with_error(g, "depth", "runtime_s", "method", scale_dir / "runtime_by_depth.pdf", "Depth / capacity level", "Runtime (s)", "Scalability by regional budget", ["GRANITE", "NEX-REG"])
        pivot = scale.groupby(["seed", "n", "d", "depth", "method"], as_index=False)["runtime_s"].mean().pivot_table(index=["seed", "n", "d", "depth"], columns="method", values="runtime_s", aggfunc="first").dropna()
        if {"GRANITE", "NEX-REG"}.issubset(pivot.columns):
            ratio = (pivot["NEX-REG"] / pivot["GRANITE"]).reset_index(name="runtime_ratio")
            g = _series_stats(ratio, "runtime_ratio", ["depth"])
            fig, ax = plt.subplots(figsize=(7, 4.8))
            ax.plot(g["depth"], g["runtime_ratio"], marker="o")
            ax.axhline(1.0, linestyle="--", linewidth=1)
            ax.set_xlabel("Depth / capacity level")
            ax.set_ylabel("Runtime ratio (NEX-REG / GRANITE)")
            ax.set_title("Relative runtime by depth")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            _savefig(fig, supp_dir / "runtime_ratio.pdf")

    # Diabetes and Kin8nm summaries.
    kin = _ensure_frame(ROOT / "outputs/runs/kin8nm_auxiliary.csv")
    if kin is not None and len(kin):
        g = _series_stats(kin, "remaining_sobol_disagreement", ["method", "depth"])
        _lineplot_with_error(g, "depth", "remaining_sobol_disagreement", "method", supp_dir / "kin8nm_remaining_sobol_disagreement.pdf", "Depth / capacity level", "Remaining Sobol disagreement (%)", "Kin8nm auxiliary track", ["GRANITE", "NEX-REG"])

    diabetes = _ensure_frame(ROOT / "outputs/runs/diabetes_auxiliary.csv")
    if diabetes is not None and len(diabetes):
        g = diabetes.groupby("group", as_index=False).agg(disagreement=("disagreement", "mean"), disagreement_std=("disagreement", "std"))
        fig, ax = plt.subplots(figsize=(7.2, 4.8))
        ax.bar(g["group"], g["disagreement"], yerr=g["disagreement_std"].fillna(0).to_numpy())
        ax.set_ylabel("|Total Sobol - Closed Sobol|")
        ax.set_title("Diabetes feature-group disagreement")
        ax.tick_params(axis="x", rotation=20)
        _savefig(fig, supp_dir / "diabetes_group_disagreement.pdf")

    # Representative qualitative figures.
    _plot_geometry_representative(geom_dir)
    _plot_pdp_ice_profiles(bike_dir)
    _plot_pdp_mplot_profiles(bike_dir)
    _plot_synthetic_recovery_visuals(synth_dir)

    return main_dir / "remaining_disagreement_overall.pdf"
