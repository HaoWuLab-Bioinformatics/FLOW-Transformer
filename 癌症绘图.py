#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完全重绘 cancer bridge framework 论文图。

特点
1) 不读取任何现成 PNG 作为子图。
2) 所有图都从 CSV 重新绘制。
3) 右键 Run 直接运行，无需命令行参数。
4) 路径写死，并兼容 BASE 下直接包含结果目录，或 BASE/cancer 下包含结果目录。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.ticker import MaxNLocator


# =============================
# 写死路径：改这里即可
# =============================
BASE = Path("/home/user012/experments/Desktop/pythonProjectexperments/FLOW-Transformer/medium/results/cancer")


def resolve_root(base: Path) -> Path:
    if (base / "cancer_key_results").exists() and (base / "deep_dive_storylines_fixed_v2").exists():
        return base
    if (base / "cancer").exists() and (base / "cancer" / "cancer_key_results").exists():
        return base / "cancer"
    raise FileNotFoundError(
        f"Cannot find result root under {base}. Expected either\n"
        f"  {base}/cancer_key_results\n"
        f"or\n"
        f"  {base}/cancer/cancer_key_results"
    )


ROOT = resolve_root(BASE)
OUT = ROOT / "cancer_redraw_from_csv_only"
KEY = ROOT / "cancer_key_results"
DD = ROOT / "deep_dive_storylines_fixed_v2"


FILES: Dict[str, Path] = {
    # Figure 1
    "pair_summary": KEY / "cross_cancer_pair_summary.csv",
    "modality_summary": KEY / "modality_summary.csv",
    "feature_corr": KEY / "feature_to_embedding_global_correlation.csv",

    # Figure 2 lung
    "lung_samples": DD / "1_lung_driver_state_split" / "lung_samples_with_scores.csv",
    "lung_panel_stats": DD / "1_lung_driver_state_split" / "lung_panel_stats.csv",
    "lung_driver_mut": DD / "1_lung_driver_state_split" / "lung_driver_mutation_stats.csv",
    "lung_c0_ora": DD / "1_lung_driver_state_split" / "lung_cluster0_up_ora_builtin.csv",
    "lung_c1_ora": DD / "1_lung_driver_state_split" / "lung_cluster1_up_ora_builtin.csv",
    "lung_c0_dep": KEY / "lung_cluster0_selective_dependencies.csv",
    "lung_c1_dep": KEY / "lung_cluster1_selective_dependencies.csv",
    "lung_boundary": KEY / "lung_boundary_only.csv",

    # Pair figures
    "hn_lung_samples": DD / "2_headneck_lung_squamous_shared_program" / "pair_samples_with_scores.csv",
    "hn_lung_stats": DD / "2_headneck_lung_squamous_shared_program" / "pair_panel_stats_bridge_vs_nonbridge.csv",
    "hn_lung_mut": DD / "2_headneck_lung_squamous_shared_program" / "pair_driver_mutation_stats.csv",
    "hn_lung_ora": DD / "2_headneck_lung_squamous_shared_program" / "pair_shared_up_ora_builtin.csv",
    "hn_lung_genes": DD / "2_headneck_lung_squamous_shared_program" / "top_shared_up_expr_genes.csv",
    "hn_lung_bridge": DD / "2_headneck_lung_squamous_shared_program" / "bridge_members.csv",

    "bone_soft_samples": DD / "3_bone_softtissue_sarcoma_bridge" / "pair_samples_with_scores.csv",
    "bone_soft_stats": DD / "3_bone_softtissue_sarcoma_bridge" / "pair_panel_stats_bridge_vs_nonbridge.csv",
    "bone_soft_mut": DD / "3_bone_softtissue_sarcoma_bridge" / "pair_driver_mutation_stats.csv",
    "bone_soft_ora": DD / "3_bone_softtissue_sarcoma_bridge" / "pair_shared_up_ora_builtin.csv",
    "bone_soft_genes": DD / "3_bone_softtissue_sarcoma_bridge" / "top_shared_up_expr_genes.csv",
    "bone_soft_bridge": DD / "3_bone_softtissue_sarcoma_bridge" / "bridge_members.csv",

    "ov_ut_samples": DD / "4_ovary_uterus_shared_state" / "pair_samples_with_scores.csv",
    "ov_ut_stats": DD / "4_ovary_uterus_shared_state" / "pair_panel_stats_bridge_vs_nonbridge.csv",
    "ov_ut_mut": DD / "4_ovary_uterus_shared_state" / "pair_driver_mutation_stats.csv",
    "ov_ut_ora": DD / "4_ovary_uterus_shared_state" / "pair_shared_up_ora_builtin.csv",
    "ov_ut_genes": DD / "4_ovary_uterus_shared_state" / "top_shared_up_expr_genes.csv",
    "ov_ut_bridge": DD / "4_ovary_uterus_shared_state" / "bridge_members.csv",

    "ly_my_samples": DD / "5_lymphoid_myeloid_shared_state" / "pair_samples_with_scores.csv",
    "ly_my_stats": DD / "5_lymphoid_myeloid_shared_state" / "pair_panel_stats_bridge_vs_nonbridge.csv",
    "ly_my_mut": DD / "5_lymphoid_myeloid_shared_state" / "pair_driver_mutation_stats.csv",
    "ly_my_ora": DD / "5_lymphoid_myeloid_shared_state" / "pair_shared_up_ora_builtin.csv",
    "ly_my_genes": DD / "5_lymphoid_myeloid_shared_state" / "top_shared_up_expr_genes.csv",
    "ly_my_bridge": DD / "5_lymphoid_myeloid_shared_state" / "bridge_members.csv",

    "hn_skin_samples": DD / "6_headneck_skin_squamous_bridge" / "pair_samples_with_scores.csv",
    "hn_skin_stats": DD / "6_headneck_skin_squamous_bridge" / "pair_panel_stats_bridge_vs_nonbridge.csv",
    "hn_skin_mut": DD / "6_headneck_skin_squamous_bridge" / "pair_driver_mutation_stats.csv",
    "hn_skin_ora": DD / "6_headneck_skin_squamous_bridge" / "pair_shared_up_ora_builtin.csv",
    "hn_skin_genes": DD / "6_headneck_skin_squamous_bridge" / "top_shared_up_expr_genes.csv",
    "hn_skin_bridge": DD / "6_headneck_skin_squamous_bridge" / "bridge_members.csv",

    "bi_pa_samples": DD / "7_biliary_pancreas_pancreatobiliary_bridge" / "pair_samples_with_scores.csv",
    "bi_pa_stats": DD / "7_biliary_pancreas_pancreatobiliary_bridge" / "pair_panel_stats_bridge_vs_nonbridge.csv",
    "bi_pa_mut": DD / "7_biliary_pancreas_pancreatobiliary_bridge" / "pair_driver_mutation_stats.csv",
    "bi_pa_ora": DD / "7_biliary_pancreas_pancreatobiliary_bridge" / "pair_shared_up_ora_builtin.csv",
    "bi_pa_genes": DD / "7_biliary_pancreas_pancreatobiliary_bridge" / "top_shared_up_expr_genes.csv",
    "bi_pa_bridge": DD / "7_biliary_pancreas_pancreatobiliary_bridge" / "bridge_members.csv",

    "ov_pa_samples": DD / "8_ovary_pancreas_secretory_epithelial_bridge" / "pair_samples_with_scores.csv",
    "ov_pa_stats": DD / "8_ovary_pancreas_secretory_epithelial_bridge" / "pair_panel_stats_bridge_vs_nonbridge.csv",
    "ov_pa_mut": DD / "8_ovary_pancreas_secretory_epithelial_bridge" / "pair_driver_mutation_stats.csv",
    "ov_pa_ora": DD / "8_ovary_pancreas_secretory_epithelial_bridge" / "pair_shared_up_ora_builtin.csv",
    "ov_pa_genes": DD / "8_ovary_pancreas_secretory_epithelial_bridge" / "top_shared_up_expr_genes.csv",
    "ov_pa_bridge": DD / "8_ovary_pancreas_secretory_epithelial_bridge" / "bridge_members.csv",
}


# -----------------------------
# global style
# -----------------------------
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 14,
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def must_exist(path: Path, label: str = "file") -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")
    return path


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(must_exist(path, "csv"))


def clean_label(x: str) -> str:
    return str(x).replace("_expr_score", "").replace("_", " ").title()


def add_panel_letter(ax: plt.Axes, letter: str) -> None:
    ax.text(-0.12, 1.08, letter, transform=ax.transAxes, fontsize=14, fontweight="bold", va="top", ha="left")


def split_gene_string(s: str) -> List[str]:
    if pd.isna(s) or str(s).strip() == "":
        return []
    return [x.strip() for x in str(s).replace(",", ";").split(";") if x.strip()]


# -----------------------------
# generic plotting helpers
# -----------------------------
def draw_heatmap(
    ax: plt.Axes,
    data: np.ndarray,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    title: str,
    cmap: str = "coolwarm",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    annotate: bool = True,
    fmt: str = ".2f",
    colorbar: bool = True,
    cbar_label: str = "",
) -> None:
    arr = np.array(data, dtype=float)
    mask = ~np.isfinite(arr)
    display = arr.copy()
    display[mask] = np.nan

    if vmin is None:
        finite = display[np.isfinite(display)]
        vmin = np.nanmin(finite) if finite.size else 0.0
    if vmax is None:
        finite = display[np.isfinite(display)]
        vmax = np.nanmax(finite) if finite.size else 1.0
        if abs(vmin + vmax) < max(abs(vmin), abs(vmax), 1e-9):
            lim = max(abs(vmin), abs(vmax))
            vmin, vmax = -lim, lim

    im = ax.imshow(display, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=45, ha="right")
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.set_title(title)

    if annotate:
        for i in range(display.shape[0]):
            for j in range(display.shape[1]):
                val = display[i, j]
                if np.isfinite(val):
                    ax.text(j, i, format(val, fmt), ha="center", va="center", fontsize=7)

    if colorbar:
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        if cbar_label:
            cbar.set_label(cbar_label)


def plot_matrix_from_pair_summary(df: pd.DataFrame, ax: plt.Axes, value_col: str = "n_sample_pairs") -> None:
    cancer_types = sorted(set(df["cancer_pair_a"]).union(df["cancer_pair_b"]))
    mat = pd.DataFrame(0.0, index=cancer_types, columns=cancer_types)
    for _, row in df.iterrows():
        a = row["cancer_pair_a"]
        b = row["cancer_pair_b"]
        v = float(row[value_col])
        mat.loc[a, b] = v
        mat.loc[b, a] = v
    np.fill_diagonal(mat.values, np.nan)
    draw_heatmap(ax, mat.values, mat.index.tolist(), mat.columns.tolist(), "Cross-cancer neighbor count matrix", cmap="viridis", annotate=True, fmt=".0f", cbar_label=value_col)


def plot_barh(df: pd.DataFrame, x: str, y: str, ax: plt.Axes, title: str, xlabel: str = "") -> None:
    tmp = df.copy().sort_values(x, ascending=True)
    ax.barh(tmp[y].astype(str), tmp[x].astype(float))
    ax.set_title(title)
    ax.set_xlabel(xlabel or x)


def plot_dot_effect(
    df: pd.DataFrame,
    effect_col: str,
    label_col: str,
    size_col: Optional[str],
    q_col: Optional[str],
    ax: plt.Axes,
    title: str,
    xzero: bool = True,
    top_n: int = 8,
    ascending: bool = False,
) -> None:
    tmp = df.copy()
    if q_col is not None and q_col in tmp.columns:
        tmp = tmp.sort_values([q_col, effect_col], ascending=[True, ascending])
    else:
        tmp = tmp.sort_values(effect_col, ascending=ascending)
    tmp = tmp.head(top_n).copy()
    if len(tmp) == 0:
        ax.axis("off")
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        return

    tmp = tmp.iloc[::-1]
    y = np.arange(len(tmp))
    if size_col is not None and size_col in tmp.columns:
        raw = tmp[size_col].astype(float).values
        size = 40 + 220 * (raw - np.nanmin(raw)) / (np.nanmax(raw) - np.nanmin(raw) + 1e-9)
    else:
        size = np.repeat(80.0, len(tmp))

    if q_col is not None and q_col in tmp.columns:
        color = -np.log10(np.clip(tmp[q_col].astype(float).values, 1e-300, 1))
        sc = ax.scatter(tmp[effect_col].astype(float), y, s=size, c=color)
        cbar = plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
        cbar.set_label("-log10(q)")
    else:
        ax.scatter(tmp[effect_col].astype(float), y, s=size)

    ax.set_yticks(y)
    ax.set_yticklabels(tmp[label_col].astype(str))
    ax.set_title(title)
    ax.set_xlabel(effect_col)
    if xzero:
        ax.axvline(0, linewidth=1)


def simple_boxplot_from_groups(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    group_order: Sequence,
    ax: plt.Axes,
    title: str,
    ylabel: Optional[str] = None,
) -> None:
    data = [df.loc[df[group_col] == g, value_col].dropna().values for g in group_order]
    labels = [str(g) for g in group_order]
    bp = ax.boxplot(data, labels=labels, widths=0.6, patch_artist=True, showfliers=False)

    for patch in bp["boxes"]:
        patch.set_alpha(0.6)
    rng = np.random.default_rng(0)
    for i, vals in enumerate(data, start=1):
        if len(vals) == 0:
            continue
        x = rng.normal(loc=i, scale=0.045, size=len(vals))
        ax.scatter(x, vals, s=8, alpha=0.45)
    ax.set_title(title)
    ax.set_ylabel(ylabel or value_col)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))


def plot_forest_from_panel_stats(
    df: pd.DataFrame,
    ax: plt.Axes,
    title: str,
    feature_order: Optional[Sequence[str]] = None,
    top_n: Optional[int] = None,
) -> None:
    tmp = df.copy()
    if feature_order is not None:
        tmp = tmp[tmp["feature"].isin(feature_order)].copy()
        tmp["_order"] = tmp["feature"].map({f: i for i, f in enumerate(feature_order)})
        tmp = tmp.sort_values("_order")
    else:
        tmp = tmp.sort_values("effect_size")
    if top_n is not None:
        tmp = tmp.head(top_n)
    if len(tmp) == 0:
        ax.axis("off")
        return
    y = np.arange(len(tmp))
    ax.errorbar(tmp["effect_size"].astype(float), y, xerr=None, fmt="o", capsize=0)
    ax.axvline(0, linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels([clean_label(f) for f in tmp["feature"]])
    ax.set_xlabel("Effect size")
    ax.set_title(title)


def plot_ora_dotplot(df: pd.DataFrame, ax: plt.Axes, title: str, top_n: int = 6) -> None:
    tmp = df.copy()
    if "Adjusted P-value" in tmp.columns:
        tmp = tmp.sort_values(["Adjusted P-value", "Combined Score"], ascending=[True, False])
    tmp = tmp.head(top_n).copy()
    if len(tmp) == 0:
        ax.axis("off")
        return

    def parse_overlap(x: str) -> float:
        num, den = str(x).split("/")
        return float(num) / max(float(den), 1.0)

    tmp["gene_ratio"] = tmp["Overlap"].map(parse_overlap)
    tmp["neglog10padj"] = -np.log10(np.clip(tmp["Adjusted P-value"].astype(float).values, 1e-300, 1))
    tmp = tmp.iloc[::-1]
    y = np.arange(len(tmp))
    sc = ax.scatter(
        tmp["gene_ratio"],
        y,
        s=80 + 320 * (tmp["Combined Score"] / max(tmp["Combined Score"].max(), 1e-9)),
        c=tmp["neglog10padj"],
    )
    ax.set_yticks(y)
    ax.set_yticklabels(tmp["Term"])
    ax.set_xlabel("Gene ratio")
    ax.set_title(title)
    cbar = plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("-log10(adj P)")


def plot_bridge_composition(df: pd.DataFrame, ax: plt.Axes, title: str) -> None:
    tmp = (
        df.groupby(["cancer_type", "bridge_member"]).size().reset_index(name="n")
        .pivot(index="cancer_type", columns="bridge_member", values="n")
        .fillna(0)
    )
    cols = [c for c in [0, 1] if c in tmp.columns]
    tmp = tmp[cols]
    tmp.plot(kind="bar", stacked=True, ax=ax)
    ax.set_title(title)
    ax.set_ylabel("N models")
    ax.legend(title="bridge_member")
    ax.tick_params(axis="x", rotation=30)


def plot_boundary_summary(df: pd.DataFrame, ax: plt.Axes, title: str) -> None:
    tmp = df.copy()
    if len(tmp) == 0:
        ax.axis("off")
        return
    show_cols = [
        "CellLineName",
        "OncotreeSubtype",
        "cluster_state_label",
        "pathology_state_label",
        "state_axis_ne_minus_yap",
        "strongest_cluster_dependency",
    ]
    show_cols = [c for c in show_cols if c in tmp.columns]
    sub = tmp[show_cols].copy()
    sub.columns = [
        "Cell line" if c == "CellLineName" else
        "Pathology" if c == "OncotreeSubtype" else
        "Embedding state" if c == "cluster_state_label" else
        "Pathology state" if c == "pathology_state_label" else
        "NE - YAP axis" if c == "state_axis_ne_minus_yap" else
        "Dependency" if c == "strongest_cluster_dependency" else c
        for c in sub.columns
    ]
    ax.axis("off")
    table = ax.table(cellText=sub.values, colLabels=sub.columns, cellLoc="left", colLoc="left", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.35)
    ax.set_title(title)


# -----------------------------
# redrawn heatmap builders (all CSV-only)
# -----------------------------
def plot_lung_summary_panels(axspec, samples: pd.DataFrame, panel_stats: pd.DataFrame, mut: pd.DataFrame, ora0: pd.DataFrame, ora1: pd.DataFrame) -> plt.Axes:
    gs = GridSpecFromSubplotSpec(3, 1, subplot_spec=axspec, hspace=0.35, height_ratios=[1.1, 1.0, 1.0])

    # A1 panel means by cluster
    ax1 = plt.subplot(gs[0, 0])
    order = [
        "yap_taz_expr_score",
        "neuroendocrine_expr_score",
        "interferon_expr_score",
        "luad_expr_score",
        "squamous_expr_score",
        "emt_expr_score",
        "cell_cycle_expr_score",
    ]
    rows = []
    row_labels = []
    for feat in order:
        if feat in samples.columns:
            mean0 = samples.loc[samples["subtype_id"] == 0, feat].mean()
            mean1 = samples.loc[samples["subtype_id"] == 1, feat].mean()
            rows.append([mean0, mean1])
            row_labels.append(clean_label(feat))
    draw_heatmap(ax1, np.array(rows), row_labels, ["Cluster0", "Cluster1"], "Lung state scores", cbar_label="mean z-score")

    # A2 mutation frequencies
    ax2 = plt.subplot(gs[1, 0])
    mut2 = mut.sort_values(["q_value", "p_value"]).head(6).copy()
    mrows = np.c_[mut2["freq_a"].astype(float).values, mut2["freq_b"].astype(float).values]
    draw_heatmap(ax2, mrows, mut2["gene"].tolist(), ["Cluster0", "Cluster1"], "Driver mutation frequencies", cmap="magma", vmin=0, vmax=1, cbar_label="frequency")

    # A3 signature membership from ORA terms
    ax3 = plt.subplot(gs[2, 0])
    sig0 = split_gene_string(ora0.iloc[0]["Genes"])[:8] if len(ora0) else []
    sig1 = split_gene_string(ora1.iloc[0]["Genes"])[:8] if len(ora1) else []
    genes = []
    for g in sig0 + sig1:
        if g not in genes:
            genes.append(g)
    mat = np.zeros((len(genes), 2), dtype=float)
    for i, g in enumerate(genes):
        mat[i, 0] = 1.0 if g in sig0 else 0.0
        mat[i, 1] = 1.0 if g in sig1 else 0.0
    if len(genes) == 0:
        ax3.axis("off")
    else:
        draw_heatmap(ax3, mat, genes, ["C0 signature", "C1 signature"], "Top signature genes", cmap="Greens", vmin=0, vmax=1, fmt=".0f", cbar_label="membership")
    return ax1
def build_lung_summary_matrices(
    samples: pd.DataFrame,
    mut: pd.DataFrame,
    ora0: pd.DataFrame,
    ora1: pd.DataFrame,
):
    out = {}

    # A1 state score heatmap
    order = [
        "yap_taz_expr_score",
        "neuroendocrine_expr_score",
        "interferon_expr_score",
        "luad_expr_score",
        "squamous_expr_score",
        "emt_expr_score",
        "cell_cycle_expr_score",
    ]
    rows = []
    row_labels = []
    for feat in order:
        if feat in samples.columns:
            mean0 = samples.loc[samples["subtype_id"] == 0, feat].mean()
            mean1 = samples.loc[samples["subtype_id"] == 1, feat].mean()
            rows.append([mean0, mean1])
            row_labels.append(clean_label(feat))
    out["state_scores"] = (np.array(rows), row_labels, ["Cluster0", "Cluster1"])

    # A2 mutation heatmap
    mut2 = mut.sort_values(["q_value", "p_value"]).head(6).copy()
    mrows = np.c_[mut2["freq_a"].astype(float).values, mut2["freq_b"].astype(float).values]
    out["mutation_freq"] = (mrows, mut2["gene"].tolist(), ["Cluster0", "Cluster1"])

    # A3 signature heatmap
    sig0 = split_gene_string(ora0.iloc[0]["Genes"])[:8] if len(ora0) else []
    sig1 = split_gene_string(ora1.iloc[0]["Genes"])[:8] if len(ora1) else []
    genes = []
    for g in sig0 + sig1:
        if g not in genes:
            genes.append(g)
    mat = np.zeros((len(genes), 2), dtype=float)
    for i, g in enumerate(genes):
        mat[i, 0] = 1.0 if g in sig0 else 0.0
        mat[i, 1] = 1.0 if g in sig1 else 0.0
    out["signature_membership"] = (mat, genes, ["C0 signature", "C1 signature"])

    return out
def build_pair_summary_matrices(
    samples: pd.DataFrame,
    mut: pd.DataFrame,
    genes: pd.DataFrame,
    score_features: Sequence[str],
):
    out = {}

    # state scores
    row_labels = []
    data = []
    for feat in score_features:
        if feat in samples.columns:
            bridge_mean = samples.loc[samples["bridge_member"] == 1, feat].mean()
            non_mean = samples.loc[samples["bridge_member"] == 0, feat].mean()
            data.append([bridge_mean, non_mean])
            row_labels.append(clean_label(feat))
    out["state_scores"] = (np.array(data), row_labels, ["Bridge", "Non-bridge"])

    # mutation bias
    if len(mut) > 0:
        mut2 = mut.sort_values(["q_value", "p_value"]).head(6).copy()
        mrows = np.c_[
            mut2["freq_a"].astype(float).values,
            mut2["freq_b"].astype(float).values,
            mut2["log2_odds_ratio"].astype(float).values
        ]
        out["mutation_bias"] = (mrows, mut2["gene"].tolist(), ["Bridge", "Non-bridge", "log2OR"])

    # shared up genes
    g2 = genes.head(12).copy()
    if len(g2) > 0:
        grows = g2[["diff_A", "diff_B", "shared_score"]].astype(float).values
        out["shared_genes"] = (grows, g2["gene"].tolist(), ["Diff A", "Diff B", "Shared"])

    return out

def new_single_panel_figure(figsize=(6, 5)):
    fig, ax = plt.subplots(figsize=figsize)
    return fig, ax


def save_single(fig: plt.Figure, out_dir: Path, filename: str) -> None:
    ensure_dir(out_dir)
    fig.savefig(out_dir / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_pair_summary_panels(
    axspec,
    samples: pd.DataFrame,
    stats: pd.DataFrame,
    mut: pd.DataFrame,
    genes: pd.DataFrame,
    score_features: Sequence[str],
    title_prefix: str,
) -> plt.Axes:
    gs = GridSpecFromSubplotSpec(3, 1, subplot_spec=axspec, hspace=0.35, height_ratios=[1.05, 0.95, 1.15])

    # row1: bridge vs non-bridge means for selected scores
    ax1 = plt.subplot(gs[0, 0])
    row_labels = []
    data = []
    for feat in score_features:
        if feat in samples.columns:
            bridge_mean = samples.loc[samples["bridge_member"] == 1, feat].mean()
            non_mean = samples.loc[samples["bridge_member"] == 0, feat].mean()
            data.append([bridge_mean, non_mean])
            row_labels.append(clean_label(feat))
    draw_heatmap(ax1, np.array(data), row_labels, ["Bridge", "Non-bridge"], f"{title_prefix} state scores", cbar_label="mean z-score")

    # row2: driver frequencies or OR effect top hits
    ax2 = plt.subplot(gs[1, 0])
    if len(mut) > 0:
        mut2 = mut.sort_values(["q_value", "p_value"]).head(6).copy()
        mrows = np.c_[mut2["freq_a"].astype(float).values, mut2["freq_b"].astype(float).values, mut2["log2_odds_ratio"].astype(float).values]
        draw_heatmap(ax2, mrows, mut2["gene"].tolist(), ["Bridge", "Non-bridge", "log2OR"], f"{title_prefix} driver bias", cmap="coolwarm", cbar_label="value")
    else:
        ax2.axis("off")

    # row3: top shared up genes
    ax3 = plt.subplot(gs[2, 0])
    g2 = genes.head(12).copy()
    if len(g2) > 0:
        grows = g2[["diff_A", "diff_B", "shared_score"]].astype(float).values
        draw_heatmap(ax3, grows, g2["gene"].tolist(), ["Diff A", "Diff B", "Shared"], f"{title_prefix} shared-up genes", cbar_label="effect")
    else:
        ax3.axis("off")
    return ax1


# -----------------------------
# main drawer
# -----------------------------
class FigureRedrawer:
    def __init__(self, out: Path):
        self.out = out
        ensure_dir(out)
        ensure_dir(out / "composites")

    def fig1(self) -> None:
        out_dir = self.out / "Figure1"
        ensure_dir(out_dir)

        pair_df = read_csv(FILES["pair_summary"])
        modality_df = read_csv(FILES["modality_summary"])
        feat_df = read_csv(FILES["feature_corr"])
        feat_df = feat_df.sort_values("abs_best_corr", ascending=False).head(12).copy()
        feat_df["short_feature"] = feat_df["feature"].str.replace(r"^[^:]+::", "", regex=True)

        fig, ax = new_single_panel_figure((8, 7))
        plot_matrix_from_pair_summary(pair_df, ax)
        save_single(fig, out_dir, "Figure1_A_cross_cancer_neighbor_matrix.png")

        fig, ax = new_single_panel_figure((6, 5))
        plot_barh(
            modality_df.sort_values("mean_abs_best_corr", ascending=True),
            x="mean_abs_best_corr",
            y="modality",
            ax=ax,
            title="Modality contribution summary",
            xlabel="Mean |best corr|",
        )
        save_single(fig, out_dir, "Figure1_B_modality_summary.png")

        fig, ax = new_single_panel_figure((7, 6))
        plot_barh(
            feat_df.sort_values("abs_best_corr", ascending=True),
            x="abs_best_corr",
            y="short_feature",
            ax=ax,
            title="Top embedding-associated features",
            xlabel="|best corr|",
        )
        save_single(fig, out_dir, "Figure1_C_top_embedding_features.png")

    def fig2(self) -> None:
        out_dir = self.out / "Figure2"
        ensure_dir(out_dir)

        samples = read_csv(FILES["lung_samples"])
        panel_stats = read_csv(FILES["lung_panel_stats"])
        mut = read_csv(FILES["lung_driver_mut"])
        dep0 = read_csv(FILES["lung_c0_dep"])
        dep1 = read_csv(FILES["lung_c1_dep"])
        boundary = read_csv(FILES["lung_boundary"])
        ora0 = read_csv(FILES["lung_c0_ora"])
        ora1 = read_csv(FILES["lung_c1_ora"])

        mats = build_lung_summary_matrices(samples, mut, ora0, ora1)

        fig, ax = new_single_panel_figure((6, 5.5))
        data, rows, cols = mats["state_scores"]
        draw_heatmap(ax, data, rows, cols, "Lung state scores", cbar_label="mean z-score")
        save_single(fig, out_dir, "Figure2_A1_lung_state_scores_heatmap.png")

        fig, ax = new_single_panel_figure((5.5, 4.8))
        data, rows, cols = mats["mutation_freq"]
        draw_heatmap(ax, data, rows, cols, "Driver mutation frequencies", cmap="magma", vmin=0, vmax=1,
                     cbar_label="frequency")
        save_single(fig, out_dir, "Figure2_A2_lung_driver_mutation_heatmap.png")

        if mats["signature_membership"][0].size > 0:
            fig, ax = new_single_panel_figure((5.5, 5.5))
            data, rows, cols = mats["signature_membership"]
            draw_heatmap(ax, data, rows, cols, "Top signature genes", cmap="Greens", vmin=0, vmax=1, fmt=".0f",
                         cbar_label="membership")
            save_single(fig, out_dir, "Figure2_A3_lung_signature_membership_heatmap.png")

        fig, ax = new_single_panel_figure((4.8, 4.8))
        simple_boxplot_from_groups(samples, "neuroendocrine_expr_score", "subtype_id", [0, 1], ax,
                                   clean_label("neuroendocrine_expr_score"), ylabel="z-score")
        save_single(fig, out_dir, "Figure2_B_neuroendocrine_boxplot.png")

        fig, ax = new_single_panel_figure((4.8, 4.8))
        simple_boxplot_from_groups(samples, "yap_taz_expr_score", "subtype_id", [0, 1], ax,
                                   clean_label("yap_taz_expr_score"), ylabel="z-score")
        save_single(fig, out_dir, "Figure2_C_yap_taz_boxplot.png")

        fig, ax = new_single_panel_figure((6.2, 5.2))
        plot_dot_effect(mut, effect_col="log2_odds_ratio", label_col="gene", size_col="freq_a", q_col="q_value", ax=ax,
                        title="Driver enrichment (cluster1 vs cluster0 sign by OR)", top_n=8)
        save_single(fig, out_dir, "Figure2_D_driver_enrichment_dotplot.png")

        fig, ax = new_single_panel_figure((5.5, 4.8))
        plot_barh(dep0.sort_values("priority_score", ascending=True).tail(8), x="priority_score", y="gene", ax=ax,
                  title="Cluster0 selective dependencies", xlabel="priority score")
        save_single(fig, out_dir, "Figure2_E_cluster0_dependencies.png")

        fig, ax = new_single_panel_figure((5.5, 4.8))
        plot_barh(dep1.sort_values("priority_score", ascending=True).tail(8), x="priority_score", y="gene", ax=ax,
                  title="Cluster1 selective dependencies", xlabel="priority score")
        save_single(fig, out_dir, "Figure2_F_cluster1_dependencies.png")

        fig, ax = plt.subplots(figsize=(12, 2.8))
        plot_boundary_summary(boundary.head(3), ax, "Boundary / mixed-state representative models")
        save_single(fig, out_dir, "Figure2_G_boundary_models_table.png")

    def _draw_pair_panels(
            self,
            samples_key: str,
            stats_key: str,
            mut_key: str,
            ora_key: str,
            genes_key: str,
            bridge_key: str,
            box_features: Sequence[str],
            out_dir_name: str,
            title_prefix: str,
            include_mut: bool = True,
            include_ora: bool = True,
            include_bridge_comp: bool = False,
    ) -> None:
        out_dir = self.out / out_dir_name
        ensure_dir(out_dir)

        samples = read_csv(FILES[samples_key])
        stats = read_csv(FILES[stats_key])
        mut = read_csv(FILES[mut_key]) if include_mut else pd.DataFrame()
        ora = read_csv(FILES[ora_key]) if include_ora else pd.DataFrame()
        genes = read_csv(FILES[genes_key])
        bridge = read_csv(FILES[bridge_key])

        mats = build_pair_summary_matrices(samples, mut, genes, box_features)

        fig, ax = new_single_panel_figure((6, 5.2))
        data, rows, cols = mats["state_scores"]
        draw_heatmap(ax, data, rows, cols, f"{title_prefix} state scores", cbar_label="mean z-score")
        save_single(fig, out_dir, f"{out_dir_name}_A_state_scores_heatmap.png")

        if "mutation_bias" in mats:
            fig, ax = new_single_panel_figure((6.2, 5.5))
            data, rows, cols = mats["mutation_bias"]
            draw_heatmap(ax, data, rows, cols, f"{title_prefix} driver bias", cmap="coolwarm", cbar_label="value")
            save_single(fig, out_dir, f"{out_dir_name}_A2_driver_bias_heatmap.png")

        if "shared_genes" in mats:
            fig, ax = new_single_panel_figure((6.5, 6.0))
            data, rows, cols = mats["shared_genes"]
            draw_heatmap(ax, data, rows, cols, f"{title_prefix} shared-up genes", cbar_label="effect")
            save_single(fig, out_dir, f"{out_dir_name}_A3_shared_genes_heatmap.png")

        for i, feat in enumerate(box_features, start=1):
            if feat in samples.columns:
                fig, ax = new_single_panel_figure((4.8, 4.8))
                simple_boxplot_from_groups(samples, feat, "bridge_member", [0, 1], ax, clean_label(feat),
                                           ylabel="z-score")
                save_single(fig, out_dir, f"{out_dir_name}_B{i}_{feat}_boxplot.png")

        if include_mut and len(mut) > 0:
            fig, ax = new_single_panel_figure((6.2, 5.0))
            plot_dot_effect(mut, "log2_odds_ratio", "gene", "freq_a", "q_value", ax, "Driver enrichment", top_n=6)
            save_single(fig, out_dir, f"{out_dir_name}_C_driver_enrichment_dotplot.png")

        if include_ora and len(ora) > 0:
            fig, ax = new_single_panel_figure((6.2, 5.0))
            plot_ora_dotplot(ora, ax, "Shared-up enrichment", top_n=6)
            save_single(fig, out_dir, f"{out_dir_name}_D_shared_up_ora.png")

        if include_bridge_comp:
            fig, ax = new_single_panel_figure((5.8, 4.8))
            plot_bridge_composition(bridge, ax, "Bridge composition")
            save_single(fig, out_dir, f"{out_dir_name}_E_bridge_composition.png")

    def fig3_headneck_skin(self) -> None:
        self._draw_pair_panels(
            samples_key="hn_skin_samples",
            stats_key="hn_skin_stats",
            mut_key="hn_skin_mut",
            ora_key="hn_skin_ora",
            genes_key="hn_skin_genes",
            bridge_key="hn_skin_bridge",
            box_features=["squamous_expr_score", "epithelial_expr_score", "interferon_expr_score", "emt_expr_score"],
            out_dir_name="Figure3_headneck_skin",
            title_prefix="Head & Neck–Skin",
            include_mut=True,
            include_ora=True,
            include_bridge_comp=False,
        )

    def fig4_bone_soft(self) -> None:
        self._draw_pair_panels(
            samples_key="bone_soft_samples",
            stats_key="bone_soft_stats",
            mut_key="bone_soft_mut",
            ora_key="bone_soft_ora",
            genes_key="bone_soft_genes",
            bridge_key="bone_soft_bridge",
            box_features=["sarcoma_bridge_expr_score", "emt_expr_score", "yap_taz_expr_score"],
            out_dir_name="Figure4_bone_soft_tissue",
            title_prefix="Bone–Soft tissue",
            include_mut=False,
            include_ora=True,
            include_bridge_comp=False,
        )

    def fig5_secretory(self) -> None:
        # Biliary–Pancreas
        self._draw_pair_panels(
            samples_key="bi_pa_samples",
            stats_key="bi_pa_stats",
            mut_key="bi_pa_mut",
            ora_key="bi_pa_ora",
            genes_key="bi_pa_genes",
            bridge_key="bi_pa_bridge",
            box_features=[
                "pancreatobiliary_expr_score",
                "secretory_epithelial_expr_score",
                "interferon_expr_score",
                "cell_cycle_expr_score",
                "emt_expr_score",
            ],
            out_dir_name="Figure5_biliary_pancreas",
            title_prefix="Biliary–Pancreas",
            include_mut=True,
            include_ora=True,
            include_bridge_comp=True,
        )

        # Ovary–Pancreas
        self._draw_pair_panels(
            samples_key="ov_pa_samples",
            stats_key="ov_pa_stats",
            mut_key="ov_pa_mut",
            ora_key="ov_pa_ora",
            genes_key="ov_pa_genes",
            bridge_key="ov_pa_bridge",
            box_features=[
                "pancreatobiliary_expr_score",
                "ov_pancreatic_secretory_expr_score",
                "mullerian_expr_score",
                "emt_expr_score",
                "cell_cycle_expr_score",
            ],
            out_dir_name="Figure5_ovary_pancreas",
            title_prefix="Ovary–Pancreas",
            include_mut=True,
            include_ora=True,
            include_bridge_comp=True,
        )

    def supplementary(self) -> None:
        self._draw_pair_panels(
            samples_key="hn_lung_samples",
            stats_key="hn_lung_stats",
            mut_key="hn_lung_mut",
            ora_key="hn_lung_ora",
            genes_key="hn_lung_genes",
            bridge_key="hn_lung_bridge",
            box_features=["squamous_expr_score", "epithelial_expr_score", "interferon_expr_score", "emt_expr_score"],
            out_dir_name="Supp_Figure_S1_headneck_lung",
            title_prefix="Head & Neck–Lung",
            include_mut=True,
            include_ora=True,
            include_bridge_comp=False,
        )

        self._draw_pair_panels(
            samples_key="ov_ut_samples",
            stats_key="ov_ut_stats",
            mut_key="ov_ut_mut",
            ora_key="ov_ut_ora",
            genes_key="ov_ut_genes",
            bridge_key="ov_ut_bridge",
            box_features=["mullerian_expr_score", "hormone_expr_score", "interferon_expr_score", "emt_expr_score"],
            out_dir_name="Supp_Figure_S2_ovary_uterus",
            title_prefix="Ovary–Uterus",
            include_mut=True,
            include_ora=True,
            include_bridge_comp=False,
        )

        self._draw_pair_panels(
            samples_key="ly_my_samples",
            stats_key="ly_my_stats",
            mut_key="ly_my_mut",
            ora_key="ly_my_ora",
            genes_key="ly_my_genes",
            bridge_key="ly_my_bridge",
            box_features=["hema_shared_expr_score", "lymphoid_expr_score", "myeloid_expr_score",
                          "interferon_expr_score"],
            out_dir_name="Supp_Figure_S3_lymphoid_myeloid",
            title_prefix="Lymphoid–Myeloid",
            include_mut=True,
            include_ora=True,
            include_bridge_comp=False,
        )

    def run_all(self, include_supplementary: bool = True) -> None:
        self.fig1()
        self.fig2()
        self.fig3_headneck_skin()
        self.fig4_bone_soft()
        self.fig5_secretory()
        if include_supplementary:
            self.supplementary()


if __name__ == "__main__":
    print("[INFO] Running with hard-coded file paths")
    print(f"[INFO] ROOT = {ROOT}")
    ensure_dir(OUT)
    redrawer = FigureRedrawer(out=OUT)
    redrawer.run_all(include_supplementary=True)
    print(f"[OK] figures written to: {OUT.resolve()}")
