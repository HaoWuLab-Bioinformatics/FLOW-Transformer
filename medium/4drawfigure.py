
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Pan-cancer latent space evidence atlas generator.

Default input root:
    /home/user012/experments/Desktop/pythonProjectexperments/FLOW-Transformer/medium/results/cancer

This script creates one named output folder and one subfolder per conclusion.
Each subfolder contains:
- summary.md
- source_manifest.json
- generated figures (*.png)

Usage
-----
python run_all.py \
    --results-root /home/user012/experments/Desktop/pythonProjectexperments/FLOW-Transformer/medium/results/cancer \
    --outdir ./pan_cancer_latent_space_evidence_atlas_20260408

You can also regenerate only one section:
python run_all.py --only 05_eye_lung_ne_bridge
"""

from __future__ import annotations

import argparse
import json
import math
import textwrap
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


DEFAULT_RESULTS_ROOT = Path(
    "/home/user012/experments/Desktop/pythonProjectexperments/FLOW-Transformer/medium/results/cancer"
)
DEFAULT_OUTDIR_NAME = "pan_cancer_latent_space_evidence_atlas_20260408"


def _clean_relpath(p: Path, root: Path) -> str:
    try:
        return str(p.relative_to(root)).replace("\\", "/")
    except Exception:
        return str(p).replace("\\", "/")


def _find_latest_paper_run(results_root: Path) -> Optional[Path]:
    base = results_root / "paper_focused_reanalysis_outputs"
    if not base.exists():
        return None
    runs = sorted([p for p in base.iterdir() if p.is_dir()])
    return runs[-1] if runs else None


def _ensure_file(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return path


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(_ensure_file(path))


def _read_json(path: Path) -> dict:
    with open(_ensure_file(path), "r", encoding="utf-8") as f:
        return json.load(f)


def _mkdir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _fmt(x, digits: int = 3) -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "NA"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if abs(float(x)) >= 1000 or (abs(float(x)) > 0 and abs(float(x)) < 1e-3):
        return f"{float(x):.3e}"
    return f"{float(x):.{digits}f}"


def _extract_gene_symbol(series: pd.Series) -> pd.Series:
    # Supports either "expr::YAP1 (10413)" in feature or "YAP1 (10413)" in name.
    extracted = series.astype(str).str.extract(r"(?:expr::)?([^ ]+)")[0]
    return extracted.fillna(series.astype(str))


def _save_series_barh(
    series: pd.Series,
    outpath: Path,
    title: str,
    xlabel: str,
    annotate_fmt: str = "{:.3f}",
) -> None:
    s = series.dropna().sort_values()
    plt.figure(figsize=(8, max(4, 0.4 * len(s) + 1.5)))
    ax = plt.gca()
    ax.barh(range(len(s)), s.values)
    ax.set_yticks(range(len(s)))
    ax.set_yticklabels(s.index)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    for i, v in enumerate(s.values):
        ax.text(v, i, " " + annotate_fmt.format(float(v)), va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close()


def _save_metric_profile(
    metrics: Dict[str, float],
    outpath: Path,
    title: str,
    subtitle: Optional[str] = None,
) -> None:
    s = pd.Series(metrics).dropna().sort_values()
    plt.figure(figsize=(8, 4.8))
    ax = plt.gca()
    ax.barh(range(len(s)), s.values)
    ax.set_yticks(range(len(s)))
    ax.set_yticklabels(s.index)
    ax.set_xlim(min(0.0, s.min() - 0.05), max(1.0, s.max() + 0.05))
    ax.set_xlabel("value")
    ttl = title if subtitle is None else f"{title}\n{subtitle}"
    ax.set_title(ttl)
    for i, v in enumerate(s.values):
        ax.text(v, i, " " + _fmt(v, 3), va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close()


def _save_effect_plot(
    df: pd.DataFrame,
    outpath: Path,
    label_col: str,
    value_col: str,
    title: str,
    q_col: Optional[str] = None,
    top_n: Optional[int] = None,
    abs_sort: bool = True,
    xlabel: str = "effect size",
) -> None:
    plot_df = df.copy()
    plot_df = plot_df.dropna(subset=[label_col, value_col])
    if abs_sort:
        plot_df = plot_df.assign(_sort=plot_df[value_col].abs()).sort_values("_sort", ascending=False)
    else:
        plot_df = plot_df.sort_values(value_col)
    if top_n is not None:
        plot_df = plot_df.head(top_n)
    plot_df = plot_df.iloc[::-1]
    plt.figure(figsize=(8.5, max(4, 0.42 * len(plot_df) + 1.5)))
    ax = plt.gca()
    ax.barh(range(len(plot_df)), plot_df[value_col].values)
    ax.set_yticks(range(len(plot_df)))
    ax.set_yticklabels(plot_df[label_col].astype(str))
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    for i, (_, row) in enumerate(plot_df.iterrows()):
        txt = _fmt(row[value_col], 3)
        if q_col and q_col in row and pd.notna(row[q_col]):
            txt += f" | q={_fmt(row[q_col], 3)}"
        ax.text(row[value_col], i, " " + txt, va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close()


def _save_scatter(
    df: pd.DataFrame,
    outpath: Path,
    x: str,
    y: str,
    title: str,
    xlabel: str,
    ylabel: str,
    annotate: Optional[str] = None,
) -> None:
    plot_df = df[[x, y]].dropna().copy()
    plt.figure(figsize=(6.8, 5.6))
    ax = plt.gca()
    ax.scatter(plot_df[x], plot_df[y], alpha=0.75)
    if len(plot_df) >= 2:
        xs = plot_df[x].to_numpy()
        ys = plot_df[y].to_numpy()
        coeff = np.polyfit(xs, ys, 1)
        line_x = np.linspace(xs.min(), xs.max(), 100)
        line_y = coeff[0] * line_x + coeff[1]
        ax.plot(line_x, line_y, linewidth=1.5)
        rho = plot_df[x].corr(plot_df[y], method="spearman")
        base_note = f"Spearman rho = {_fmt(rho, 3)}"
        if annotate:
            base_note = annotate + " | " + base_note
        ax.text(0.03, 0.97, base_note, transform=ax.transAxes, ha="left", va="top", fontsize=9)
    elif annotate:
        ax.text(0.03, 0.97, annotate, transform=ax.transAxes, ha="left", va="top", fontsize=9)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close()


def _save_term_q_plot(
    df: pd.DataFrame,
    outpath: Path,
    title: str,
    term_col: str = "term",
    q_col: str = "q_value",
    top_n: int = 10,
) -> None:
    plot_df = df.copy()
    plot_df = plot_df.dropna(subset=[term_col, q_col])
    plot_df = plot_df.assign(neglog10_q=-np.log10(plot_df[q_col].clip(lower=1e-300)))
    plot_df = plot_df.sort_values("neglog10_q", ascending=False).head(top_n).iloc[::-1]
    plt.figure(figsize=(8.5, max(4, 0.42 * len(plot_df) + 1.5)))
    ax = plt.gca()
    ax.barh(range(len(plot_df)), plot_df["neglog10_q"].values)
    ax.set_yticks(range(len(plot_df)))
    ax.set_yticklabels(plot_df[term_col].astype(str))
    ax.set_xlabel("-log10(q)")
    ax.set_title(title)
    for i, (_, row) in enumerate(plot_df.iterrows()):
        ax.text(row["neglog10_q"], i, " q=" + _fmt(row[q_col], 3), va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close()


def _save_metadata_or_plot(
    df: pd.DataFrame,
    outpath: Path,
    title: str,
    annotation_col: str = "annotation_value",
    or_col: str = "odds_ratio",
    p_col: str = "p_value",
    top_n: int = 8,
) -> None:
    plot_df = df.copy()
    plot_df = plot_df.replace([np.inf, -np.inf], np.nan)
    plot_df = plot_df.dropna(subset=[annotation_col, or_col])
    plot_df = plot_df[plot_df[or_col] > 0]
    plot_df = plot_df.assign(log2_or=np.log2(plot_df[or_col]))
    plot_df = plot_df.assign(_sort=plot_df[or_col].apply(lambda v: abs(np.log2(v))))
    plot_df = plot_df.sort_values("_sort", ascending=False).head(top_n).iloc[::-1]
    plt.figure(figsize=(9, max(4, 0.42 * len(plot_df) + 1.5)))
    ax = plt.gca()
    ax.barh(range(len(plot_df)), plot_df["log2_or"].values)
    ax.set_yticks(range(len(plot_df)))
    labels = [
        f"{row.get('annotation_col', '')}: {row[annotation_col]}"
        if "annotation_col" in plot_df.columns else str(row[annotation_col])
        for _, row in plot_df.iterrows()
    ]
    ax.set_yticklabels(labels)
    ax.set_xlabel("log2(odds ratio)")
    ax.set_title(title)
    for i, (_, row) in enumerate(plot_df.iterrows()):
        txt = f"OR={_fmt(row[or_col], 3)}"
        if p_col in row and pd.notna(row[p_col]):
            txt += f" | p={_fmt(row[p_col], 3)}"
        ax.text(row["log2_or"], i, " " + txt, va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close()


def _save_table_figure(df: pd.DataFrame, outpath: Path, title: str) -> None:
    # Compact summary table as a figure.
    plot_df = df.copy()
    nrows, ncols = plot_df.shape
    fig_h = max(2.5, 0.42 * nrows + 1.2)
    fig_w = max(7.5, 1.8 * ncols)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")
    tbl = ax.table(
        cellText=plot_df.values,
        colLabels=plot_df.columns,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.2)
    ax.set_title(title, pad=14)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close()


def _selected_gene_effects_from_de(
    de_df: pd.DataFrame,
    genes: List[str],
    gene_col_candidates: Tuple[str, ...] = ("gene_symbol", "gene", "name"),
) -> pd.DataFrame:
    plot_df = de_df.copy()
    if "gene_symbol" not in plot_df.columns:
        if "name" in plot_df.columns:
            plot_df["gene_symbol"] = _extract_gene_symbol(plot_df["name"])
        elif "feature" in plot_df.columns:
            plot_df["gene_symbol"] = _extract_gene_symbol(plot_df["feature"])
    out = plot_df[plot_df["gene_symbol"].isin(genes)].copy()
    if out.empty:
        # fallback: search on feature text
        mask = np.zeros(len(plot_df), dtype=bool)
        for g in genes:
            for col in ("gene_symbol", "name", "feature"):
                if col in plot_df.columns:
                    mask = mask | plot_df[col].astype(str).str.contains(rf"\b{g}\b", regex=True, na=False)
        out = plot_df[mask].copy()
    out["gene_symbol"] = pd.Categorical(out["gene_symbol"], categories=genes, ordered=True)
    out = out.sort_values("gene_symbol")
    return out


def _paper_run_paths(results_root: Path) -> dict:
    run = _find_latest_paper_run(results_root)
    if run is None:
        return {"run": None}
    return {
        "run": run,
        "pair_details": run / "pair_details",
        "tables": run / "tables",
        "lung_dependency": run / "lung_dependency",
        "report": run / "paper_focused_reanalysis_report.md",
    }


def _summary_block(title: str, conclusion: str, support: List[str], caveat: str, source_files: List[str]) -> str:
    lines = [f"# {title}", "", "## 结论", conclusion, "", "## 哪些数据支持这个结论"]
    for s in support:
        lines.append(f"- {s}")
    lines.extend(["", "## 边界与保守表述", caveat, "", "## 直接使用的源文件"])
    for f in source_files:
        lines.append(f"- `{f}`")
    lines.append("")
    return "\n".join(lines)


def build_global_architecture(results_root: Path, outdir: Path) -> dict:
    subdir = _mkdir(outdir / "00_global_architecture")
    modality_file = results_root / "FLOW_Transformer_embedding_analysis/3_embedding_to_multiomics/modality_summary.csv"
    top_file = results_root / "FLOW_Transformer_embedding_analysis/3_embedding_to_multiomics/top30_global_features.csv"
    modality = _read_csv(modality_file)
    top = _read_csv(top_file).copy()
    top["gene_symbol"] = _extract_gene_symbol(top["feature"])
    top10 = top.head(10).copy()

    _save_series_barh(
        modality.set_index("modality")["mean_abs_best_corr"],
        subdir / "01_mean_abs_best_corr_by_modality.png",
        "Global latent-space drivers: mean |best correlation| by modality",
        "mean |best correlation|",
    )
    _save_series_barh(
        modality.set_index("modality")["top10_mean_abs_best_corr"],
        subdir / "02_top10_mean_abs_best_corr_by_modality.png",
        "Top-10 feature strength by modality",
        "top-10 mean |best correlation|",
    )
    _save_effect_plot(
        top10.rename(columns={"gene_symbol": "label"}),
        subdir / "03_top10_global_features.png",
        label_col="label",
        value_col="abs_best_corr",
        title="Top 10 global features shaping the latent space",
        q_col=None,
        top_n=None,
        abs_sort=False,
        xlabel="absolute best correlation",
    )

    support = [
        "表达特征来自 `modality_summary.csv`，其 `top10_mean_abs_best_corr=0.594938`，显著高于 subtype (0.316859)、CNV (0.298411)、mutation (0.293500) 与 fusion (0.234843)，支持“转录组表达是潜空间第一驱动力”的结论。",
        "最强全局特征来自 `top30_global_features.csv`，前十位中包含 GPX8、CCN1、TNFRSF12A、EPHA2、AMOTL2、YAP1、CAVIN1、DOCK1 等；这些基因的 `abs_best_corr` 多在 0.58–0.64，支持“YAP/上皮黏附轴主导潜空间边界”的表述。",
    ]
    caveat = (
        "这里支撑的是“潜空间驱动相关性”，不是因果干预结果。更准确的说法是："
        "表达程序比基因组模态更能解释样本在 latent space 中的位置。"
    )
    source_files = [
        _clean_relpath(modality_file, results_root),
        _clean_relpath(top_file, results_root),
    ]
    summary = _summary_block(
        "00 Global architecture / 全局潜空间架构",
        "表达模态是潜空间的首要驱动力，而最强的全局信号集中在 YAP/上皮黏附相关基因轴。",
        support,
        caveat,
        source_files,
    )
    _write_text(subdir / "summary.md", summary)
    _write_json(
        subdir / "source_manifest.json",
        {
            "title": "Global architecture / 全局潜空间架构",
            "source_files": source_files,
            "key_metrics": {
                "expr_top10_mean_abs_best_corr": float(modality.loc[modality["modality"] == "expr", "top10_mean_abs_best_corr"].iloc[0]),
                "top_feature_1": top10.iloc[0]["gene_symbol"],
                "top_feature_1_abs_best_corr": float(top10.iloc[0]["abs_best_corr"]),
            },
        },
    )
    return {
        "subfolder": subdir.name,
        "conclusion": "全局潜空间由表达模态主导，YAP/上皮黏附轴是最强全局信号。",
        "support_level": "high",
        "primary_source_files": "; ".join(source_files),
        "key_metrics": f"expr top10 mean abs corr={_fmt(modality.loc[modality['modality']=='expr','top10_mean_abs_best_corr'].iloc[0])}; top feature={top10.iloc[0]['gene_symbol']} ({_fmt(top10.iloc[0]['abs_best_corr'])})",
        "caveat": "相关性驱动，不是因果验证。",
    }


def build_headneck_skin(results_root: Path, outdir: Path, paper: dict) -> dict:
    subdir = _mkdir(outdir / "01_headneck_skin_positive_control")
    cross = _read_csv(results_root / "FLOW_Transformer_embedding_analysis/2_cross_cancer_neighbors/cross_cancer_pair_summary.csv")
    bridge = _read_csv(results_root / "advanced_followup_tasks/1_bridge_strict_de_and_classifier/bridge_task_summary.csv")
    pair = _read_csv(paper["pair_details"] / "Head_and_Neck__Skin/pair_overview.csv").iloc[0]
    panel = _read_csv(results_root / "deep_dive_storylines_merged/6_headneck_skin_squamous_bridge/pair_panel_stats_bridge_vs_nonbridge.csv")
    marker = _read_csv(paper["pair_details"] / "Head_and_Neck__Skin/marker_table.csv")
    meta = _read_csv(paper["pair_details"] / "Head_and_Neck__Skin/metadata_enrichment.csv")

    _save_metric_profile(
        {
            "embedding_cosine": float(pair["embedding_cosine"]),
            "best_roc_auc": float(pair["best_roc_auc"]),
            "expr_similarity": float(pair["expr_similarity"]),
            "cnv_similarity": float(pair["cnv_similarity"]),
            "mut_similarity": float(pair["mut_similarity"]),
        },
        subdir / "01_pair_metric_profile.png",
        "Head and Neck–Skin pan-squamous positive control",
        subtitle=f"n_sample_pairs={int(pair['n_sample_pairs'])}; n_bridge={int(pair['n_bridge'])}; best_model={pair['best_model']}",
    )
    _save_effect_plot(
        panel,
        subdir / "02_bridge_vs_nonbridge_program_scores.png",
        label_col="feature",
        value_col="effect_size",
        title="Bridge vs non-bridge program shifts",
        q_col="q_value",
        top_n=None,
        abs_sort=False,
        xlabel="effect size",
    )
    sel = _selected_gene_effects_from_de(
        marker,
        ["TP63", "EGFR", "KRT17", "KRT5", "DSG3", "KRT14", "EPCAM", "KRT8", "KRT18", "VIM"],
    )
    _save_effect_plot(
        sel,
        subdir / "03_selected_marker_effects.png",
        label_col="gene_symbol",
        value_col="effect_size",
        title="Selected marker genes in the Head and Neck–Skin bridge",
        q_col="q_value",
        top_n=None,
        abs_sort=False,
        xlabel="bridge - nonbridge effect size",
    )
    meta_keep = meta[
        meta["annotation_value"].isin(
            ["Melanoma", "Head and Neck Squamous Cell Carcinoma", "Skin", "Head and Neck", "Oral Cavity Squamous Cell Carcinoma"]
        )
    ].copy()
    _save_metadata_or_plot(
        meta_keep,
        subdir / "04_metadata_enrichment_odds_ratio.png",
        "Metadata enrichment / depletion in bridge members",
        top_n=8,
    )

    source_files = [
        "FLOW_Transformer_embedding_analysis/2_cross_cancer_neighbors/cross_cancer_pair_summary.csv",
        "advanced_followup_tasks/1_bridge_strict_de_and_classifier/bridge_task_summary.csv",
        "deep_dive_storylines_merged/6_headneck_skin_squamous_bridge/pair_panel_stats_bridge_vs_nonbridge.csv",
        _clean_relpath(paper["pair_details"] / "Head_and_Neck__Skin/marker_table.csv", results_root),
        _clean_relpath(paper["pair_details"] / "Head_and_Neck__Skin/metadata_enrichment.csv", results_root),
    ]
    support = [
        f"`cross_cancer_pair_summary.csv` 与 `bridge_task_summary.csv` 共同支持该桥接：n_sample_pairs={int(pair['n_sample_pairs'])}、embedding_cosine={_fmt(pair['embedding_cosine'])}、n_bridge={int(pair['n_bridge'])}、best ROC-AUC={_fmt(pair['best_roc_auc'])}。",
        f"`pair_panel_stats_bridge_vs_nonbridge.csv` 显示 squamous_expr_score 的效应量为 {_fmt(panel.loc[panel['feature']=='squamous_expr_score','effect_size'].iloc[0])}，q={_fmt(panel.loc[panel['feature']=='squamous_expr_score','q_value'].iloc[0])}；同时 epithelial 上升、EMT 下降，支持 pan-squamous 程序而不是简单解剖部位聚类。",
        "`marker_table.csv` 直接给出 TP63、EGFR、KRT17、KRT5、DSG3、KRT14 等鳞状标记上升；`metadata_enrichment.csv` 显示 Melanoma 明显被排除（OR=0.034247, p=7e-6），因此支持“模型识别的是鳞状程序而非皮肤来源整体”。",
    ]
    caveat = (
        "这是很强的方法学正控，但仍属于内部数据集内的重构。"
        "`external_validation_report.csv` 对该 storyline 的记录为 `signature_exported_only / missing_expression_file`，"
        "说明独立外部表达队列的验证尚未完成。"
    )
    summary = _summary_block(
        "01 Head and Neck–Skin positive control / 头颈部-皮肤正控",
        "潜空间成功无监督重构了跨器官的 pan-squamous 程序，而且能够排除 Melanoma 这一非鳞状皮肤成分。",
        support,
        caveat,
        source_files,
    )
    _write_text(subdir / "summary.md", summary)
    _write_json(
        subdir / "source_manifest.json",
        {
            "title": "Head and Neck–Skin positive control / 头颈部-皮肤正控",
            "source_files": source_files,
            "key_metrics": {
                "n_sample_pairs": int(pair["n_sample_pairs"]),
                "embedding_cosine": float(pair["embedding_cosine"]),
                "n_bridge": int(pair["n_bridge"]),
                "best_roc_auc": float(pair["best_roc_auc"]),
                "squamous_effect_size": float(panel.loc[panel["feature"] == "squamous_expr_score", "effect_size"].iloc[0]),
                "squamous_q": float(panel.loc[panel["feature"] == "squamous_expr_score", "q_value"].iloc[0]),
                "melanoma_odds_ratio": float(meta.loc[meta["annotation_value"] == "Melanoma", "odds_ratio"].iloc[0]),
            },
        },
    )
    return {
        "subfolder": subdir.name,
        "conclusion": "头颈部-皮肤的桥接是可靠正控：它重构的是鳞状程序，不是单纯皮肤来源。",
        "support_level": "high",
        "primary_source_files": "; ".join(source_files),
        "key_metrics": f"pairs={int(pair['n_sample_pairs'])}; cosine={_fmt(pair['embedding_cosine'])}; ROC-AUC={_fmt(pair['best_roc_auc'])}; squamous effect={_fmt(panel.loc[panel['feature']=='squamous_expr_score','effect_size'].iloc[0])} (q={_fmt(panel.loc[panel['feature']=='squamous_expr_score','q_value'].iloc[0])})",
        "caveat": "外部独立表达队列验证尚未完成。",
    }


def build_ovary_uterus(results_root: Path, outdir: Path, paper: dict) -> dict:
    subdir = _mkdir(outdir / "02_ovary_uterus_positive_control")
    pair = _read_csv(paper["pair_details"] / "Ovary_Fallopian_Tube__Uterus/pair_overview.csv").iloc[0]
    panel = _read_csv(results_root / "deep_dive_storylines_merged/4_ovary_uterus_shared_state/pair_panel_stats_bridge_vs_nonbridge.csv")
    marker = _read_csv(paper["pair_details"] / "Ovary_Fallopian_Tube__Uterus/marker_table.csv")
    meta = _read_csv(paper["pair_details"] / "Ovary_Fallopian_Tube__Uterus/metadata_enrichment.csv")

    _save_metric_profile(
        {
            "embedding_cosine": float(pair["embedding_cosine"]),
            "best_roc_auc": float(pair["best_roc_auc"]),
            "expr_similarity": float(pair["expr_similarity"]),
            "subtype_similarity": float(pair["subtype_similarity"]),
            "cnv_similarity": float(pair["cnv_similarity"]),
        },
        subdir / "01_pair_metric_profile.png",
        "Ovary/Fallopian Tube–Uterus Müllerian positive control",
        subtitle=f"n_sample_pairs={int(pair['n_sample_pairs'])}; n_bridge={int(pair['n_bridge'])}; best_model={pair['best_model']}",
    )
    _save_effect_plot(
        panel,
        subdir / "02_bridge_vs_nonbridge_program_scores.png",
        label_col="feature",
        value_col="effect_size",
        title="Bridge vs non-bridge program shifts",
        q_col="q_value",
        top_n=None,
        abs_sort=False,
        xlabel="effect size",
    )
    sel = _selected_gene_effects_from_de(marker, ["PAX8", "EPCAM", "KRT19", "KRT18", "KRT8", "WT1", "VIM"])
    _save_effect_plot(
        sel,
        subdir / "03_selected_marker_effects.png",
        label_col="gene_symbol",
        value_col="effect_size",
        title="Selected Müllerian / epithelial markers",
        q_col="q_value",
        top_n=None,
        abs_sort=False,
        xlabel="bridge - nonbridge effect size",
    )
    meta_keep = meta[
        meta["annotation_value"].isin(
            ["Endometrial Carcinoma", "Endometrial Carcinoma", "Ovary/Fallopian Tube", "Uterus"]
        )
    ].copy()
    if len(meta_keep) == 0:
        meta_keep = meta.copy().head(8)
    _save_metadata_or_plot(
        meta_keep,
        subdir / "04_metadata_enrichment_odds_ratio.png",
        "Metadata enrichment in bridge members",
        top_n=8,
    )

    wt1 = marker.loc[marker["gene_symbol"] == "WT1"].iloc[0]
    mull = panel.loc[panel["feature"] == "mullerian_expr_score"].iloc[0]
    endo_or = meta.loc[meta["annotation_value"] == "Endometrial Carcinoma", "odds_ratio"].iloc[0]
    source_files = [
        "FLOW_Transformer_embedding_analysis/2_cross_cancer_neighbors/cross_cancer_pair_summary.csv",
        "advanced_followup_tasks/1_bridge_strict_de_and_classifier/bridge_task_summary.csv",
        "deep_dive_storylines_merged/4_ovary_uterus_shared_state/pair_panel_stats_bridge_vs_nonbridge.csv",
        _clean_relpath(paper["pair_details"] / "Ovary_Fallopian_Tube__Uterus/marker_table.csv", results_root),
        _clean_relpath(paper["pair_details"] / "Ovary_Fallopian_Tube__Uterus/metadata_enrichment.csv", results_root),
    ]
    support = [
        f"`cross_cancer_pair_summary.csv` / `bridge_task_summary.csv` 支持该对的拓扑接近：n_sample_pairs={int(pair['n_sample_pairs'])}、embedding_cosine={_fmt(pair['embedding_cosine'])}、n_bridge={int(pair['n_bridge'])}、best ROC-AUC={_fmt(pair['best_roc_auc'])}。",
        f"`pair_panel_stats_bridge_vs_nonbridge.csv` 给出 Müllerian 程序效应量 {_fmt(mull['effect_size'])}，q={_fmt(mull['q_value'])}，说明 latent space 的确恢复了跨器官同谱系连续性。",
        f"`marker_table.csv` 显示 PAX8、EPCAM、KRT19、KRT18、KRT8 上升；同时 WT1 的效应量仅 {_fmt(wt1['effect_size'])}、q={_fmt(wt1['q_value'])}，支持“更偏 endometrial-like 而非典型 serous WT1-high”这一保守解读。",
        f"`metadata_enrichment.csv` 显示 Endometrial Carcinoma 在 bridge 中富集，OR={_fmt(endo_or)}，进一步支持 Müllerian / endometrial 连续性。",
    ]
    caveat = (
        "这是强正控，但同样未完成外部独立表达队列的复现；"
        "`external_validation_report.csv` 中该 storyline 的状态是 `signature_exported_only / missing_expression_file`。"
    )
    summary = _summary_block(
        "02 Ovary/Fallopian Tube–Uterus positive control / 卵巢-子宫正控",
        "潜空间恢复了 Ovary/Fallopian Tube 与 Uterus 的 Müllerian 连续性，而且桥接更偏向 endometrial-like 上皮状态。",
        support,
        caveat,
        source_files,
    )
    _write_text(subdir / "summary.md", summary)
    _write_json(
        subdir / "source_manifest.json",
        {
            "title": "Ovary/Fallopian Tube–Uterus positive control / 卵巢-子宫正控",
            "source_files": source_files,
            "key_metrics": {
                "n_sample_pairs": int(pair["n_sample_pairs"]),
                "embedding_cosine": float(pair["embedding_cosine"]),
                "n_bridge": int(pair["n_bridge"]),
                "best_roc_auc": float(pair["best_roc_auc"]),
                "mullerian_effect": float(mull["effect_size"]),
                "mullerian_q": float(mull["q_value"]),
                "wt1_effect": float(wt1["effect_size"]),
                "wt1_q": float(wt1["q_value"]),
                "endometrial_or": float(endo_or),
            },
        },
    )
    return {
        "subfolder": subdir.name,
        "conclusion": "卵巢/输卵管-子宫桥接是 Müllerian 正控，更偏向 endometrial-like 共享状态。",
        "support_level": "high",
        "primary_source_files": "; ".join(source_files),
        "key_metrics": f"pairs={int(pair['n_sample_pairs'])}; cosine={_fmt(pair['embedding_cosine'])}; ROC-AUC={_fmt(pair['best_roc_auc'])}; Mullerian effect={_fmt(mull['effect_size'])} (q={_fmt(mull['q_value'])}); Endometrial OR={_fmt(endo_or)}",
        "caveat": "WT1 未显著升高，提示并非典型 serous WT1-high 模式。",
    }


def build_lung_ne_yap(results_root: Path, outdir: Path) -> dict:
    subdir = _mkdir(outdir / "03_lung_ne_yap_plasticity")
    cluster_file = results_root / "lung_anchor_boundary_followup_merged/lung_cluster_state_summary.csv"
    traj_file = results_root / "advanced_followup_tasks/2_lung_lymphoid_trajectory/Lung/Lung_trajectory_table.csv"
    traj_corr_file = results_root / "advanced_followup_tasks/2_lung_lymphoid_trajectory/Lung/Lung_trajectory_expr_correlations.csv"
    scores_file = results_root / "deep_dive_storylines_merged/1_lung_driver_state_split/lung_samples_with_scores.csv"
    cluster = _read_csv(cluster_file)
    traj = _read_csv(traj_file)
    scores = _read_csv(scores_file)
    traj_corr = _read_csv(traj_corr_file)
    merged = traj.merge(scores[["ModelID", "subtype_id", "neuroendocrine_expr_score", "yap_taz_expr_score", "squamous_expr_score", "luad_expr_score", "emt_expr_score"]], on="ModelID", how="left")

    # subtype state axis plot
    plt.figure(figsize=(7.2, 4.8))
    ax = plt.gca()
    xs = cluster["subtype_id"].astype(str)
    ys = cluster["state_axis_ne_minus_yap"]
    ax.bar(xs, ys)
    ax.set_title("Lung subtype state axis (NE minus YAP)")
    ax.set_xlabel("subtype_id")
    ax.set_ylabel("state_axis_ne_minus_yap")
    for x, y in zip(xs, ys):
        ax.text(x, y, _fmt(y, 3), ha="center", va="bottom" if y >= 0 else "top", fontsize=9)
    plt.tight_layout()
    plt.savefig(subdir / "01_subtype_state_axis.png", dpi=200, bbox_inches="tight")
    plt.close()

    _save_scatter(
        merged,
        subdir / "02_pseudotime_vs_neuroendocrine.png",
        x="pseudotime",
        y="neuroendocrine_expr_score",
        title="Lung trajectory: pseudotime vs neuroendocrine score",
        xlabel="pseudotime",
        ylabel="neuroendocrine_expr_score",
        annotate=f"n={len(merged)}",
    )
    _save_scatter(
        merged,
        subdir / "03_pseudotime_vs_yap_taz.png",
        x="pseudotime",
        y="yap_taz_expr_score",
        title="Lung trajectory: pseudotime vs YAP/TAZ score",
        xlabel="pseudotime",
        ylabel="yap_taz_expr_score",
        annotate=f"n={len(merged)}",
    )
    top_genes = traj_corr.copy()
    top_genes["gene_symbol"] = _extract_gene_symbol(top_genes["gene"])
    _save_effect_plot(
        top_genes.rename(columns={"gene_symbol": "label"}),
        subdir / "04_top_trajectory_correlated_genes.png",
        label_col="label",
        value_col="rho",
        title="Top trajectory-correlated genes in Lung",
        q_col="q_value",
        top_n=12,
        abs_sort=True,
        xlabel="Spearman rho",
    )

    rho_ne = merged["pseudotime"].corr(merged["neuroendocrine_expr_score"], method="spearman")
    rho_yap = merged["pseudotime"].corr(merged["yap_taz_expr_score"], method="spearman")
    subtype3 = cluster.loc[cluster["subtype_id"] == 3, "state_axis_ne_minus_yap"].iloc[0]
    source_files = [
        "lung_anchor_boundary_followup_merged/lung_cluster_state_summary.csv",
        "advanced_followup_tasks/2_lung_lymphoid_trajectory/Lung/Lung_trajectory_table.csv",
        "advanced_followup_tasks/2_lung_lymphoid_trajectory/Lung/Lung_trajectory_expr_correlations.csv",
        "deep_dive_storylines_merged/1_lung_driver_state_split/lung_samples_with_scores.csv",
    ]
    support = [
        f"`lung_cluster_state_summary.csv` 显示 5 个 lung subtype 中，subtype 3 的 `state_axis_ne_minus_yap={_fmt(subtype3)}`，是最明显的 NE-high / YAP-low 端点，支持“NE↔YAP 是肺癌内部主轴”。",
        f"将 `Lung_trajectory_table.csv` 与 `lung_samples_with_scores.csv` 按 `ModelID` 合并后，pseudotime 与 neuroendocrine score 的 Spearman 相关为 {_fmt(rho_ne)}，与 YAP/TAZ score 的相关为 {_fmt(rho_yap)}，说明拟时序确实沿着 NE→YAP 方向变化。",
        f"`Lung_trajectory_expr_correlations.csv` 给出该轨迹的顶级相关基因，例如 ITGB5、TNFRSF10B、IL18 等，支持这条轴不是随机噪声，而是有结构化表达程序支撑。",
    ]
    caveat = (
        "这里的相关性与轨迹仍然是内部计算结果；更保守的表述应为："
        "latent space 在肺癌内部揭示出一条与 NE/YAP 分数高度一致的连续塑性主轴。"
    )
    summary = _summary_block(
        "03 Lung NE↔YAP plasticity / 肺癌 NE↔YAP 塑性主轴",
        "肺癌内部最清晰的状态变化不是随机聚类，而是一条从神经内分泌样到 YAP/非神经内分泌样的连续塑性主轴。",
        support,
        caveat,
        source_files,
    )
    _write_text(subdir / "summary.md", summary)
    _write_json(
        subdir / "source_manifest.json",
        {
            "title": "Lung NE↔YAP plasticity / 肺癌 NE↔YAP 塑性主轴",
            "source_files": source_files,
            "key_metrics": {
                "subtype3_state_axis_ne_minus_yap": float(subtype3),
                "pseudotime_vs_ne_rho": float(rho_ne),
                "pseudotime_vs_yap_rho": float(rho_yap),
                "n_samples": int(len(merged)),
            },
        },
    )
    return {
        "subfolder": subdir.name,
        "conclusion": "肺癌内部存在结构化的 NE↔YAP 连续塑性主轴。",
        "support_level": "high",
        "primary_source_files": "; ".join(source_files),
        "key_metrics": f"subtype3 axis={_fmt(subtype3)}; pseudotime~NE rho={_fmt(rho_ne)}; pseudotime~YAP rho={_fmt(rho_yap)}; n={len(merged)}",
        "caveat": "轨迹与相关性为内部计算推断，尚非功能操纵实验证明。",
    }


def build_lymphoid_myeloid(results_root: Path, outdir: Path) -> dict:
    subdir = _mkdir(outdir / "04_lymphoid_myeloid_continuum")
    cross = _read_csv(results_root / "FLOW_Transformer_embedding_analysis/2_cross_cancer_neighbors/cross_cancer_pair_summary.csv")
    summary = _read_json(results_root / "advanced_followup_tasks/1_bridge_strict_de_and_classifier/Lymphoid__Myeloid/summary.json")
    panel = _read_csv(results_root / "deep_dive_storylines_merged/5_lymphoid_myeloid_shared_state/pair_panel_stats_bridge_vs_nonbridge.csv")
    de = _read_csv(results_root / "advanced_followup_tasks/1_bridge_strict_de_and_classifier/Lymphoid__Myeloid/bridge_vs_nonbridge_expr_de.csv")
    de["gene_symbol"] = _extract_gene_symbol(de["name"])
    pair_info = _read_json(results_root / "deep_dive_storylines_merged/5_lymphoid_myeloid_shared_state/pair_analysis_summary.json")

    _save_metric_profile(
        {
            "embedding_cosine": float(summary["embedding_cosine"]),
            "best_roc_auc": max(m["roc_auc"] for m in summary["classifier_mean_metrics"]),
            "expr_similarity": float(summary["expr_similarity"]),
            "cnv_similarity": float(summary["cnv_similarity"]),
            "subtype_similarity": float(summary["subtype_similarity"]),
        },
        subdir / "01_pair_metric_profile.png",
        "Lymphoid–Myeloid shared hematopoietic continuum",
        subtitle=f"n_sample_pairs={summary['n_sample_pairs']}; n_bridge={summary['n_bridge']}; bridge members: Lymphoid={pair_info['bridge_members_by_lineage']['Lymphoid']}, Myeloid={pair_info['bridge_members_by_lineage']['Myeloid']}",
    )
    _save_effect_plot(
        panel,
        subdir / "02_bridge_vs_nonbridge_program_scores.png",
        label_col="feature",
        value_col="effect_size",
        title="Bridge vs non-bridge program shifts",
        q_col="q_value",
        top_n=None,
        abs_sort=False,
        xlabel="effect size",
    )
    sel = _selected_gene_effects_from_de(de, ["CD79A", "IL7R", "MS4A1", "PAX5", "CD79B"])
    _save_effect_plot(
        sel,
        subdir / "03_selected_marker_effects.png",
        label_col="gene_symbol",
        value_col="effect_size",
        title="Selected lymphoid markers in the bridge",
        q_col="q_value",
        top_n=None,
        abs_sort=False,
        xlabel="bridge - nonbridge effect size",
    )

    lymph_panel = panel.loc[panel["feature"] == "lymphoid_expr_score"].iloc[0]
    source_files = [
        "FLOW_Transformer_embedding_analysis/2_cross_cancer_neighbors/cross_cancer_pair_summary.csv",
        "advanced_followup_tasks/1_bridge_strict_de_and_classifier/Lymphoid__Myeloid/summary.json",
        "deep_dive_storylines_merged/5_lymphoid_myeloid_shared_state/pair_panel_stats_bridge_vs_nonbridge.csv",
        "advanced_followup_tasks/1_bridge_strict_de_and_classifier/Lymphoid__Myeloid/bridge_vs_nonbridge_expr_de.csv",
        "deep_dive_storylines_merged/5_lymphoid_myeloid_shared_state/pair_analysis_summary.json",
    ]
    support = [
        f"`summary.json` / `cross_cancer_pair_summary.csv` 支持该对是全局最强近邻之一：n_sample_pairs={summary['n_sample_pairs']}、embedding_cosine={_fmt(summary['embedding_cosine'])}、best ROC-AUC={_fmt(max(m['roc_auc'] for m in summary['classifier_mean_metrics']))}。",
        f"`pair_panel_stats_bridge_vs_nonbridge.csv` 中 lymphoid_expr_score 效应量 {_fmt(lymph_panel['effect_size'])}，q={_fmt(lymph_panel['q_value'])}，说明 bridge 更偏向 lymphoid 程序，而不是位于 lymphoid / myeloid 的绝对中点。",
        f"`bridge_vs_nonbridge_expr_de.csv` 直接支持具体基因：CD79A、IL7R、MS4A1、PAX5、CD79B 在 bridge 中上升，和“共享造血连续谱但更偏淋巴样”的解读一致。",
    ]
    caveat = (
        "该结果的桥接成员在谱系上明显偏向 Lymphoid（13 vs 3），因此更保守的表述应该是："
        "这是一个偏淋巴样的共享造血连续谱状态，而不是两端对称的中间态。"
    )
    summary_md = _summary_block(
        "04 Lymphoid–Myeloid continuum / 淋巴样-髓样连续谱",
        "Lymphoid–Myeloid 是最强的跨癌种近邻之一，但 bridge 状态明显更偏向淋巴样程序。",
        support,
        caveat,
        source_files,
    )
    _write_text(subdir / "summary.md", summary_md)
    _write_json(
        subdir / "source_manifest.json",
        {
            "title": "Lymphoid–Myeloid continuum / 淋巴样-髓样连续谱",
            "source_files": source_files,
            "key_metrics": {
                "n_sample_pairs": int(summary["n_sample_pairs"]),
                "embedding_cosine": float(summary["embedding_cosine"]),
                "best_roc_auc": float(max(m["roc_auc"] for m in summary["classifier_mean_metrics"])),
                "lymphoid_effect": float(lymph_panel["effect_size"]),
                "lymphoid_q": float(lymph_panel["q_value"]),
                "bridge_members_lymphoid": int(pair_info["bridge_members_by_lineage"]["Lymphoid"]),
                "bridge_members_myeloid": int(pair_info["bridge_members_by_lineage"]["Myeloid"]),
            },
        },
    )
    return {
        "subfolder": subdir.name,
        "conclusion": "淋巴样-髓样桥接支持共享造血连续谱，但桥接更偏向淋巴样状态。",
        "support_level": "high",
        "primary_source_files": "; ".join(source_files),
        "key_metrics": f"pairs={summary['n_sample_pairs']}; cosine={_fmt(summary['embedding_cosine'])}; ROC-AUC={_fmt(max(m['roc_auc'] for m in summary['classifier_mean_metrics']))}; lymphoid effect={_fmt(lymph_panel['effect_size'])} (q={_fmt(lymph_panel['q_value'])})",
        "caveat": "不是对称中间态，bridge 成员以 Lymphoid 为主。",
    }


def build_eye_lung(results_root: Path, outdir: Path, paper: dict) -> dict:
    subdir = _mkdir(outdir / "05_eye_lung_ne_bridge")
    pair = _read_csv(paper["pair_details"] / "Eye__Lung/pair_overview.csv").iloc[0]
    marker = _read_csv(paper["pair_details"] / "Eye__Lung/marker_table.csv")
    enrich_up = _read_csv(paper["pair_details"] / "Eye__Lung/enrichment_up.csv")
    enrich_down = _read_csv(paper["pair_details"] / "Eye__Lung/enrichment_down.csv")
    meta = _read_csv(paper["pair_details"] / "Eye__Lung/metadata_enrichment.csv")
    eye_only = _read_csv(paper["pair_details"] / "Eye__Lung/eye_side_metadata_only.csv")

    _save_metric_profile(
        {
            "embedding_cosine": float(pair["embedding_cosine"]),
            "best_roc_auc": float(pair["best_roc_auc"]),
            "expr_similarity": float(pair["expr_similarity"]),
            "subtype_similarity": float(pair["subtype_similarity"]),
            "cnv_similarity": float(pair["cnv_similarity"]),
        },
        subdir / "01_pair_metric_profile.png",
        "Eye–Lung neuroendocrine bridge",
        subtitle=f"n_sample_pairs={int(pair['n_sample_pairs'])}; n_bridge={int(pair['n_bridge'])}; best_model={pair['best_model']}",
    )
    sel = _selected_gene_effects_from_de(marker, ["CHGA", "SYP", "INSM1", "CHGB", "NCAM1", "CRMP1", "SCG3", "TAGLN3", "YAP1", "WWTR1"])
    _save_effect_plot(
        sel,
        subdir / "02_selected_marker_effects.png",
        label_col="gene_symbol",
        value_col="effect_size",
        title="Selected neuroendocrine-high / YAP-low markers",
        q_col="q_value",
        top_n=None,
        abs_sort=False,
        xlabel="bridge - nonbridge effect size",
    )
    enrich_combined = pd.concat(
        [
            enrich_up.assign(direction="up"),
            enrich_down.assign(direction="down"),
        ],
        ignore_index=True,
    )
    _save_term_q_plot(
        enrich_combined,
        subdir / "03_enrichment_terms.png",
        "Enriched terms supporting the Eye–Lung bridge",
        top_n=10,
    )
    meta_keep = meta[
        meta["annotation_value"].isin(["Lung Neuroendocrine Tumor", "Small Cell Lung Cancer", "Non-Small Cell Lung Cancer", "Retinoblastoma"])
    ].copy()
    if len(meta_keep) == 0:
        meta_keep = meta.copy().head(8)
    _save_metadata_or_plot(
        meta_keep,
        subdir / "04_metadata_enrichment_odds_ratio.png",
        "Metadata enrichment / depletion in bridge members",
        top_n=8,
    )
    # Eye-side composition figure
    if {"OncotreePrimaryDisease", "bridge_member"}.issubset(eye_only.columns):
        comp = eye_only.groupby(["OncotreePrimaryDisease", "bridge_member"]).size().unstack(fill_value=0)
        comp = comp.sort_values(comp.columns.tolist(), ascending=False)
        plt.figure(figsize=(7.6, max(4, 0.5 * len(comp) + 1.2)))
        ax = plt.gca()
        bridge_counts = comp[1] if 1 in comp.columns else pd.Series(index=comp.index, data=0)
        nonbridge_counts = comp[0] if 0 in comp.columns else pd.Series(index=comp.index, data=0)
        ax.barh(range(len(comp)), nonbridge_counts.values, label="nonbridge")
        ax.barh(range(len(comp)), bridge_counts.values, left=nonbridge_counts.values, label="bridge")
        ax.set_yticks(range(len(comp)))
        ax.set_yticklabels(comp.index)
        ax.set_title("Eye-side disease composition")
        ax.set_xlabel("sample count")
        ax.legend()
        plt.tight_layout()
        plt.savefig(subdir / "05_eye_side_disease_composition.png", dpi=200, bbox_inches="tight")
        plt.close()

    ne_row = enrich_up.loc[enrich_up["term"] == "Neuroendocrine"].iloc[0]
    sclc_or = meta.loc[meta["annotation_value"] == "Small Cell Lung Cancer", "odds_ratio"].iloc[0]
    source_files = [
        _clean_relpath(paper["pair_details"] / "Eye__Lung/pair_overview.csv", results_root),
        _clean_relpath(paper["pair_details"] / "Eye__Lung/marker_table.csv", results_root),
        _clean_relpath(paper["pair_details"] / "Eye__Lung/enrichment_up.csv", results_root),
        _clean_relpath(paper["pair_details"] / "Eye__Lung/enrichment_down.csv", results_root),
        _clean_relpath(paper["pair_details"] / "Eye__Lung/metadata_enrichment.csv", results_root),
        _clean_relpath(paper["pair_details"] / "Eye__Lung/eye_side_metadata_only.csv", results_root),
    ]
    support = [
        f"`pair_overview.csv` 支持该桥接的几何与分类可分性：n_sample_pairs={int(pair['n_sample_pairs'])}、embedding_cosine={_fmt(pair['embedding_cosine'])}、n_bridge={int(pair['n_bridge'])}、best ROC-AUC={_fmt(pair['best_roc_auc'])}。",
        f"`enrichment_up.csv` 中 Neuroendocrine 程序 q={_fmt(ne_row['q_value'])}；`marker_table.csv` 显示 CHGA、SYP、INSM1、CHGB、NCAM1、CRMP1、SCG3、TAGLN3 上调，同时 YAP1、WWTR1 下调，支持“高 NE / 低 YAP”的核心叙事。",
        f"`metadata_enrichment.csv` 中 Small Cell Lung Cancer 的 OR={_fmt(sclc_or)}；`eye_side_metadata_only.csv` 显示 Eye 端 bridge 对应 Retinoblastoma，而非 Ocular Melanoma，支持“retinoblastoma-like Eye 与 SCLC-like Lung 的特异桥接”。",
    ]
    caveat = (
        "这是高价值新假说，但当前输出包里没有完成的外部独立验证结果。"
        "更稳妥的论文表述应写成：Eye–Lung bridge 提示一个 retinoblastoma-like / SCLC-like 的共享 NE 状态，有待外部队列和功能实验验证。"
    )
    summary_md = _summary_block(
        "05 Eye–Lung neuroendocrine bridge / 眼-肺神经内分泌桥接",
        "这不是“所有眼部肿瘤都接近肺癌”，而更像是 retinoblastoma-like Eye 与 SCLC/neuroendocrine-like Lung 之间的特异状态桥接。",
        support,
        caveat,
        source_files,
    )
    _write_text(subdir / "summary.md", summary_md)
    _write_json(
        subdir / "source_manifest.json",
        {
            "title": "Eye–Lung neuroendocrine bridge / 眼-肺神经内分泌桥接",
            "source_files": source_files,
            "key_metrics": {
                "n_sample_pairs": int(pair["n_sample_pairs"]),
                "embedding_cosine": float(pair["embedding_cosine"]),
                "n_bridge": int(pair["n_bridge"]),
                "best_roc_auc": float(pair["best_roc_auc"]),
                "neuroendocrine_q": float(ne_row["q_value"]),
                "small_cell_lung_cancer_or": float(sclc_or),
            },
        },
    )
    return {
        "subfolder": subdir.name,
        "conclusion": "Eye–Lung 桥接支持一个 retinoblastoma-like / SCLC-like 的共享神经内分泌状态。",
        "support_level": "high-hypothesis",
        "primary_source_files": "; ".join(source_files),
        "key_metrics": f"pairs={int(pair['n_sample_pairs'])}; cosine={_fmt(pair['embedding_cosine'])}; ROC-AUC={_fmt(pair['best_roc_auc'])}; Neuroendocrine q={_fmt(ne_row['q_value'])}; SCLC OR={_fmt(sclc_or)}",
        "caveat": "高价值新假说，仍需外部和功能验证。",
    }


def build_bowel_pancreas(results_root: Path, outdir: Path, paper: dict) -> dict:
    subdir = _mkdir(outdir / "06_bowel_pancreas_epithelial_bridge")
    pair = _read_csv(paper["pair_details"] / "Bowel__Pancreas/pair_overview.csv").iloc[0]
    marker = _read_csv(paper["pair_details"] / "Bowel__Pancreas/marker_table.csv")
    enrich_up = _read_csv(paper["pair_details"] / "Bowel__Pancreas/enrichment_up.csv")
    enrich_down = _read_csv(paper["pair_details"] / "Bowel__Pancreas/enrichment_down.csv")
    meta = _read_csv(paper["pair_details"] / "Bowel__Pancreas/metadata_enrichment.csv")
    de = _read_csv(results_root / "advanced_followup_tasks/1_bridge_strict_de_and_classifier/Bowel__Pancreas/bridge_vs_nonbridge_expr_de.csv")
    de["gene_symbol"] = _extract_gene_symbol(de["name"])

    _save_metric_profile(
        {
            "embedding_cosine": float(pair["embedding_cosine"]),
            "best_roc_auc": float(pair["best_roc_auc"]),
            "expr_similarity": float(pair["expr_similarity"]),
            "mut_similarity": float(pair["mut_similarity"]),
            "cnv_similarity": float(pair["cnv_similarity"]),
        },
        subdir / "01_pair_metric_profile.png",
        "Bowel–Pancreas epithelial / low-EMT bridge",
        subtitle=f"n_sample_pairs={int(pair['n_sample_pairs'])}; n_bridge={int(pair['n_bridge'])}; best_model={pair['best_model']}",
    )
    enrich_combined = pd.concat([enrich_up.assign(direction="up"), enrich_down.assign(direction="down")], ignore_index=True)
    _save_term_q_plot(
        enrich_combined,
        subdir / "02_enrichment_terms.png",
        "Enriched terms supporting the Bowel–Pancreas bridge",
        top_n=10,
    )
    sel = _selected_gene_effects_from_de(de, ["ELF3", "EPCAM", "CLDN3", "CDH1", "MUC13", "CLDN4", "SNAI2", "VIM", "ZEB1", "WWTR1"])
    _save_effect_plot(
        sel,
        subdir / "03_selected_marker_effects.png",
        label_col="gene_symbol",
        value_col="effect_size",
        title="Selected epithelial-high / EMT-low markers",
        q_col="q_value",
        top_n=None,
        abs_sort=False,
        xlabel="bridge - nonbridge effect size",
    )
    meta_keep = meta[
        meta["annotation_value"].isin(["Pancreatic Adenocarcinoma", "Rectal Adenocarcinoma", "Bowel", "Pancreas"])
    ].copy()
    if len(meta_keep) == 0:
        meta_keep = meta.copy().head(8)
    _save_metadata_or_plot(
        meta_keep,
        subdir / "04_metadata_enrichment_odds_ratio.png",
        "Metadata enrichment / depletion in bridge members",
        top_n=8,
    )

    emt_q = enrich_down.loc[enrich_down["term"] == "EMT", "q_value"].iloc[0]
    yap_q = enrich_down.loc[enrich_down["term"] == "YAP_TAZ", "q_value"].iloc[0]
    epi_q = enrich_up.loc[enrich_up["term"] == "Epithelial", "q_value"].iloc[0]
    panc_or = meta.loc[meta["annotation_value"] == "Pancreatic Adenocarcinoma", "odds_ratio"].iloc[0]
    source_files = [
        _clean_relpath(paper["pair_details"] / "Bowel__Pancreas/pair_overview.csv", results_root),
        _clean_relpath(paper["pair_details"] / "Bowel__Pancreas/enrichment_up.csv", results_root),
        _clean_relpath(paper["pair_details"] / "Bowel__Pancreas/enrichment_down.csv", results_root),
        "advanced_followup_tasks/1_bridge_strict_de_and_classifier/Bowel__Pancreas/bridge_vs_nonbridge_expr_de.csv",
        _clean_relpath(paper["pair_details"] / "Bowel__Pancreas/metadata_enrichment.csv", results_root),
    ]
    support = [
        f"`pair_overview.csv` 支持该桥接的强邻近性：n_sample_pairs={int(pair['n_sample_pairs'])}、embedding_cosine={_fmt(pair['embedding_cosine'])}、n_bridge={int(pair['n_bridge'])}、best ROC-AUC={_fmt(pair['best_roc_auc'])}。",
        f"`enrichment_up.csv` / `enrichment_down.csv` 给出最直接的功能支持：Epithelial q={_fmt(epi_q)}，EMT q={_fmt(emt_q)}，YAP_TAZ q={_fmt(yap_q)}，因此这更像一个 epithelial-high / low-EMT / low-YAP 的稳态上皮桥接，而不是间质化桥接。",
        "`bridge_vs_nonbridge_expr_de.csv` 显示 ELF3、EPCAM、CLDN3、CDH1、MUC13、CLDN4 上升，而 SNAI2、VIM、ZEB1、WWTR1 下降，分子方向与上述叙事一致。",
        f"`metadata_enrichment.csv` 显示 Pancreatic Adenocarcinoma 在 bridge 中反而减少（OR={_fmt(panc_or)}），因此更保守的说法是：这是一小部分 Bowel–Pancreas 稳态上皮子群，而不是泛胰腺癌共性。",
    ]
    caveat = (
        "这个结论的创新点在于状态，而不是器官整体。"
        "建议写成“Bowel–Pancreas 中存在一个 epithelial-high / low-EMT 的小亚群桥接状态”，避免写成泛器官共性。"
    )
    summary_md = _summary_block(
        "06 Bowel–Pancreas epithelial bridge / 肠道-胰腺上皮稳态桥接",
        "Bowel–Pancreas 的桥接由高上皮、低 EMT、低 YAP 的稳态上皮程序驱动，而不是传统的间质化程序。",
        support,
        caveat,
        source_files,
    )
    _write_text(subdir / "summary.md", summary_md)
    _write_json(
        subdir / "source_manifest.json",
        {
            "title": "Bowel–Pancreas epithelial bridge / 肠道-胰腺上皮稳态桥接",
            "source_files": source_files,
            "key_metrics": {
                "n_sample_pairs": int(pair["n_sample_pairs"]),
                "embedding_cosine": float(pair["embedding_cosine"]),
                "n_bridge": int(pair["n_bridge"]),
                "best_roc_auc": float(pair["best_roc_auc"]),
                "epithelial_q": float(epi_q),
                "emt_q": float(emt_q),
                "yap_taz_q": float(yap_q),
                "pancreatic_adenocarcinoma_or": float(panc_or),
            },
        },
    )
    return {
        "subfolder": subdir.name,
        "conclusion": "肠道-胰腺桥接是一个高上皮/低 EMT/低 YAP 的稳态上皮亚群，而非泛胰腺癌特征。",
        "support_level": "high-hypothesis",
        "primary_source_files": "; ".join(source_files),
        "key_metrics": f"pairs={int(pair['n_sample_pairs'])}; cosine={_fmt(pair['embedding_cosine'])}; ROC-AUC={_fmt(pair['best_roc_auc'])}; epithelial q={_fmt(epi_q)}; EMT q={_fmt(emt_q)}; YAP/TAZ q={_fmt(yap_q)}; PDAC OR={_fmt(panc_or)}",
        "caveat": "应表述为小亚群状态桥接，不能扩展成泛胰腺癌共性。",
    }


def build_ovary_pancreas(results_root: Path, outdir: Path) -> dict:
    subdir = _mkdir(outdir / "07_ovary_pancreas_secretory_bridge")
    summary = _read_json(results_root / "advanced_followup_tasks/1_bridge_strict_de_and_classifier/Ovary_Fallopian_Tube__Pancreas/summary.json")
    panel = _read_csv(results_root / "deep_dive_storylines_merged/8_ovary_pancreas_secretory_epithelial_bridge/pair_panel_stats_bridge_vs_nonbridge.csv")
    de = _read_csv(results_root / "advanced_followup_tasks/1_bridge_strict_de_and_classifier/Ovary_Fallopian_Tube__Pancreas/bridge_vs_nonbridge_expr_de.csv")
    de["gene_symbol"] = _extract_gene_symbol(de["name"])
    pair_info = _read_json(results_root / "deep_dive_storylines_merged/8_ovary_pancreas_secretory_epithelial_bridge/pair_analysis_summary.json")

    _save_metric_profile(
        {
            "embedding_cosine": float(summary["embedding_cosine"]),
            "best_roc_auc": float(max(m["roc_auc"] for m in summary["classifier_mean_metrics"])),
            "expr_similarity": float(summary["expr_similarity"]),
            "subtype_similarity": float(summary["subtype_similarity"]),
            "cnv_similarity": float(summary["cnv_similarity"]),
        },
        subdir / "01_pair_metric_profile.png",
        "Ovary/Fallopian Tube–Pancreas secretory epithelial bridge",
        subtitle=f"n_sample_pairs={summary['n_sample_pairs']}; n_bridge={summary['n_bridge']}; best ROC-AUC={_fmt(max(m['roc_auc'] for m in summary['classifier_mean_metrics']))}",
    )
    _save_effect_plot(
        panel,
        subdir / "02_bridge_vs_nonbridge_program_scores.png",
        label_col="feature",
        value_col="effect_size",
        title="Bridge vs non-bridge program shifts",
        q_col="q_value",
        top_n=None,
        abs_sort=False,
        xlabel="effect size",
    )
    sel = _selected_gene_effects_from_de(de, ["MSLN", "KRT19", "SOX9", "S100P", "CLDN4", "MUC1", "EPCAM", "WFDC2", "PAX8", "WT1"])
    _save_effect_plot(
        sel,
        subdir / "03_selected_marker_effects.png",
        label_col="gene_symbol",
        value_col="effect_size",
        title="Selected secretory / pancreatobiliary / Müllerian markers",
        q_col="q_value",
        top_n=None,
        abs_sort=False,
        xlabel="bridge - nonbridge effect size",
    )
    # lineage balance table
    _save_table_figure(
        pd.DataFrame(
            {
                "lineage": list(pair_info["bridge_members_by_lineage"].keys()),
                "bridge_members": list(pair_info["bridge_members_by_lineage"].values()),
            }
        ),
        subdir / "04_bridge_member_lineage_balance.png",
        "Bridge member lineage composition",
    )

    row_secret = panel.loc[panel["feature"] == "ov_pancreatic_secretory_expr_score"].iloc[0]
    row_pb = panel.loc[panel["feature"] == "pancreatobiliary_expr_score"].iloc[0]
    row_mull = panel.loc[panel["feature"] == "mullerian_expr_score"].iloc[0]
    source_files = [
        "advanced_followup_tasks/1_bridge_strict_de_and_classifier/Ovary_Fallopian_Tube__Pancreas/summary.json",
        "deep_dive_storylines_merged/8_ovary_pancreas_secretory_epithelial_bridge/pair_panel_stats_bridge_vs_nonbridge.csv",
        "advanced_followup_tasks/1_bridge_strict_de_and_classifier/Ovary_Fallopian_Tube__Pancreas/bridge_vs_nonbridge_expr_de.csv",
        "deep_dive_storylines_merged/8_ovary_pancreas_secretory_epithelial_bridge/pair_analysis_summary.json",
    ]
    support = [
        f"`summary.json` 支持几何与分类可分性：n_sample_pairs={summary['n_sample_pairs']}、embedding_cosine={_fmt(summary['embedding_cosine'])}、n_bridge={summary['n_bridge']}、best ROC-AUC={_fmt(max(m['roc_auc'] for m in summary['classifier_mean_metrics']))}。",
        f"`pair_panel_stats_bridge_vs_nonbridge.csv` 是最关键的证据：ov_pancreatic_secretory_expr_score 效应量 {_fmt(row_secret['effect_size'])}、q={_fmt(row_secret['q_value'])}；pancreatobiliary_expr_score 效应量 {_fmt(row_pb['effect_size'])}、q={_fmt(row_pb['q_value'])}；mullerian_expr_score 效应量 {_fmt(row_mull['effect_size'])}、q={_fmt(row_mull['q_value'])}。",
        "`bridge_vs_nonbridge_expr_de.csv` 进一步给出 MSLN、KRT19、SOX9、S100P、CLDN4 等分泌/胰胆管特征上升，支持“secretory epithelial / pancreatobiliary overlap”而不是单纯谱系混淆。",
    ]
    caveat = (
        "该桥接目前仍是内部计算发现。更稳妥的写法是："
        "Ovary/Fallopian Tube–Pancreas 之间存在一个 secretory epithelial / pancreatobiliary 程序重叠的候选状态。"
    )
    summary_md = _summary_block(
        "07 Ovary/Fallopian Tube–Pancreas secretory bridge / 卵巢-胰腺分泌性上皮桥接",
        "Ovary/Fallopian Tube 与 Pancreas 之间存在 secretory epithelial / pancreatobiliary 程序同时升高的桥接状态。",
        support,
        caveat,
        source_files,
    )
    _write_text(subdir / "summary.md", summary_md)
    _write_json(
        subdir / "source_manifest.json",
        {
            "title": "Ovary/Fallopian Tube–Pancreas secretory bridge / 卵巢-胰腺分泌性上皮桥接",
            "source_files": source_files,
            "key_metrics": {
                "n_sample_pairs": int(summary["n_sample_pairs"]),
                "embedding_cosine": float(summary["embedding_cosine"]),
                "n_bridge": int(summary["n_bridge"]),
                "best_roc_auc": float(max(m["roc_auc"] for m in summary["classifier_mean_metrics"])),
                "secretory_effect": float(row_secret["effect_size"]),
                "secretory_q": float(row_secret["q_value"]),
                "pancreatobiliary_effect": float(row_pb["effect_size"]),
                "pancreatobiliary_q": float(row_pb["q_value"]),
                "mullerian_effect": float(row_mull["effect_size"]),
                "mullerian_q": float(row_mull["q_value"]),
            },
        },
    )
    return {
        "subfolder": subdir.name,
        "conclusion": "卵巢/输卵管-胰腺桥接支持一个分泌性上皮/胰胆管程序重叠状态。",
        "support_level": "high-hypothesis",
        "primary_source_files": "; ".join(source_files),
        "key_metrics": f"pairs={summary['n_sample_pairs']}; cosine={_fmt(summary['embedding_cosine'])}; ROC-AUC={_fmt(max(m['roc_auc'] for m in summary['classifier_mean_metrics']))}; secretory effect={_fmt(row_secret['effect_size'])} (q={_fmt(row_secret['q_value'])}); pancreatobiliary effect={_fmt(row_pb['effect_size'])} (q={_fmt(row_pb['q_value'])})",
        "caveat": "目前仍属内部计算高价值假说。",
    }


def build_lung_dependencies(results_root: Path, outdir: Path, paper: dict) -> dict:
    subdir = _mkdir(outdir / "08_lung_state_selective_dependencies")
    dep = _read_csv(paper["lung_dependency"] / "lung_dependency_priority.csv")
    cluster = _read_csv(paper["lung_dependency"] / "lung_cluster_state_summary.csv")
    c0 = _read_csv(results_root / "lung_anchor_boundary_followup_merged/lung_cluster0_selective_dependencies_copy.csv")
    c1 = _read_csv(results_root / "lung_anchor_boundary_followup_merged/lung_cluster1_selective_dependencies_copy.csv")

    top = dep.sort_values("combined_priority", ascending=False).copy()
    _save_effect_plot(
        top.rename(columns={"gene": "label"}),
        subdir / "01_top_priority_genes.png",
        label_col="label",
        value_col="combined_priority",
        title="Top lung state-selective dependency candidates",
        q_col=None,
        top_n=10,
        abs_sort=False,
        xlabel="combined priority",
    )
    _save_table_figure(
        cluster[["subtype_id", "neuroendocrine_expr_score", "yap_taz_expr_score", "state_axis_ne_minus_yap"]],
        subdir / "02_lung_cluster_state_summary.png",
        "Lung cluster state summary",
    )
    clust_plot = pd.concat(
        [
            c0[["gene", "effect_diff_c1_minus_c0", "dep_prob_diff_c0_minus_c1", "cluster_more_dependent"]].assign(source="cluster0_table"),
            c1[["gene", "effect_diff_c1_minus_c0", "dep_prob_diff_c0_minus_c1", "cluster_more_dependent"]].assign(source="cluster1_table"),
        ],
        ignore_index=True,
    )
    clust_plot["effect_direction"] = np.where(
        clust_plot["cluster_more_dependent"] == "cluster0",
        -clust_plot["effect_diff_c1_minus_c0"],
        clust_plot["effect_diff_c1_minus_c0"],
    )
    _save_effect_plot(
        clust_plot.rename(columns={"gene": "label"}),
        subdir / "03_cluster_specific_effect_differences.png",
        label_col="label",
        value_col="effect_direction",
        title="Cluster-specific dependency effect differences",
        q_col=None,
        top_n=12,
        abs_sort=True,
        xlabel="signed stronger-dependency effect size",
    )
    # state-link scatter
    plt.figure(figsize=(6.8, 5.6))
    ax = plt.gca()
    ax.scatter(dep["state_link_score"], dep["combined_priority"], alpha=0.8)
    for _, row in dep.sort_values("combined_priority", ascending=False).head(7).iterrows():
        ax.text(row["state_link_score"], row["combined_priority"], str(row["gene"]), fontsize=8)
    ax.set_xlabel("state_link_score")
    ax.set_ylabel("combined_priority")
    ax.set_title("Priority vs state linkage for lung dependency candidates")
    plt.tight_layout()
    plt.savefig(subdir / "04_priority_vs_state_link.png", dpi=200, bbox_inches="tight")
    plt.close()

    top3 = dep.sort_values("combined_priority", ascending=False).head(3)
    source_files = [
        _clean_relpath(paper["lung_dependency"] / "lung_dependency_priority.csv", results_root),
        _clean_relpath(paper["lung_dependency"] / "lung_cluster_state_summary.csv", results_root),
        "lung_anchor_boundary_followup_merged/lung_cluster0_selective_dependencies_copy.csv",
        "lung_anchor_boundary_followup_merged/lung_cluster1_selective_dependencies_copy.csv",
        "advanced_followup_tasks/4_lung_dependency_state_integration/lung_candidate_priority_table.csv",
        "lung_followup_merged/lung_dependency_noncommonessential.csv",
    ]
    support = [
        f"`lung_dependency_priority.csv` 直接给出综合优先级排序：{top3.iloc[0]['gene']}={_fmt(top3.iloc[0]['combined_priority'])}、{top3.iloc[1]['gene']}={_fmt(top3.iloc[1]['combined_priority'])}、{top3.iloc[2]['gene']}={_fmt(top3.iloc[2]['combined_priority'])}。",
        "`lung_cluster0_selective_dependencies_copy.csv` 与 `lung_cluster1_selective_dependencies_copy.csv` 提供 cluster 方向性：TSKU / GTF3C3 更偏 cluster0，BCAP31 / C17ORF50 / SUCO / HAX1 更偏 cluster1。",
        "`lung_cluster_state_summary.csv` 给出 cluster 的 NE↔YAP 状态背景，因此这里的“新”主要不是新基因本身，而是这些基因对特定肺癌状态的选择性依赖关系。",
    ]
    caveat = (
        "这是最具转化潜力的部分，但当前仍是计算整合优先级，不是药物或 CRISPR 因果验证终点。"
        "更稳妥的行动建议是：优先推进 TSKU、BCAP31、C17ORF50 的功能验证。"
    )
    summary_md = _summary_block(
        "08 Lung state-selective dependencies / 肺癌状态选择性依赖",
        "不同肺癌潜空间状态对不同基因具有选择性依赖，最值得优先验证的是 TSKU、BCAP31、C17ORF50。",
        support,
        caveat,
        source_files,
    )
    _write_text(subdir / "summary.md", summary_md)
    _write_json(
        subdir / "source_manifest.json",
        {
            "title": "Lung state-selective dependencies / 肺癌状态选择性依赖",
            "source_files": source_files,
            "key_metrics": {
                row["gene"]: {
                    "combined_priority": float(row["combined_priority"]),
                    "cluster_more_dependent": str(row["cluster_more_dependent"]),
                }
                for _, row in top3.iterrows()
            },
        },
    )
    return {
        "subfolder": subdir.name,
        "conclusion": "肺癌状态选择性依赖为转化医学提供了按状态筛靶的新框架，TSKU/BCAP31/C17ORF50 最值得优先验证。",
        "support_level": "highest-functional",
        "primary_source_files": "; ".join(source_files),
        "key_metrics": "; ".join([f"{r['gene']}={_fmt(r['combined_priority'])} ({r['cluster_more_dependent']})" for _, r in top3.iterrows()]),
        "caveat": "优先级来自计算整合，不等于已经完成靶点因果验证。",
    }


def build_bone_soft_tissue(results_root: Path, outdir: Path) -> dict:
    subdir = _mkdir(outdir / "09_bone_soft_tissue_boundary_case")
    cross = _read_csv(results_root / "FLOW_Transformer_embedding_analysis/2_cross_cancer_neighbors/cross_cancer_pair_summary.csv")
    row = cross[(cross["cancer_pair_a"] == "Bone") & (cross["cancer_pair_b"] == "Soft Tissue")].iloc[0]
    panel = _read_csv(results_root / "deep_dive_storylines_merged/3_bone_softtissue_sarcoma_bridge/pair_panel_stats_bridge_vs_nonbridge.csv")
    within = _read_csv(results_root / "deep_dive_storylines_merged/3_bone_softtissue_sarcoma_bridge/pair_panel_stats_within_lineage.csv")

    _save_metric_profile(
        {
            "embedding_cosine": float(row["embedding_cosine"]),
            "expr_similarity": float(row["expr_similarity"]),
            "cnv_similarity": float(row["cnv_similarity"]),
            "mut_similarity": float(row["mut_similarity"]),
            "subtype_similarity": float(row["subtype_similarity"]),
        },
        subdir / "01_pair_metric_profile.png",
        "Bone–Soft Tissue boundary case",
        subtitle=f"n_sample_pairs={int(row['n_sample_pairs'])}",
    )
    _save_effect_plot(
        panel,
        subdir / "02_bridge_vs_nonbridge_panel_scores.png",
        label_col="feature",
        value_col="effect_size",
        title="Bridge vs non-bridge panel effects",
        q_col="q_value",
        top_n=None,
        abs_sort=False,
        xlabel="effect size",
    )
    _save_effect_plot(
        within,
        subdir / "03_within_lineage_panel_scores.png",
        label_col="lineage",
        value_col="effect_size",
        title="Within-lineage strongest panel effects (rows ordered as in file)",
        q_col="q_value",
        top_n=8,
        abs_sort=False,
        xlabel="effect size",
    )

    sarc = panel.loc[panel["feature"] == "sarcoma_bridge_expr_score"].iloc[0]
    source_files = [
        "FLOW_Transformer_embedding_analysis/2_cross_cancer_neighbors/cross_cancer_pair_summary.csv",
        "deep_dive_storylines_merged/3_bone_softtissue_sarcoma_bridge/pair_panel_stats_bridge_vs_nonbridge.csv",
        "deep_dive_storylines_merged/3_bone_softtissue_sarcoma_bridge/pair_panel_stats_within_lineage.csv",
    ]
    support = [
        f"`cross_cancer_pair_summary.csv` 显示该对在几何上确实接近：n_sample_pairs={int(row['n_sample_pairs'])}、embedding_cosine={_fmt(row['embedding_cosine'])}。",
        f"但 `pair_panel_stats_bridge_vs_nonbridge.csv` 中 sarcoma_bridge_expr_score 的效应量只有 {_fmt(sarc['effect_size'])}，q={_fmt(sarc['q_value'])}，不足以支撑“强桥接分子状态”这一更强表述。",
        "`pair_panel_stats_within_lineage.csv` 显示部分 Soft Tissue 内部是显著的，但跨两类一起比较时证据变弱，因此更适合降级成边界线索。",
    ]
    caveat = "最稳妥的说法是：Bone–Soft Tissue 共享间质/肉瘤邻域，但目前缺乏足够尖锐的 bridge-vs-nonbridge 分子签名。"
    summary_md = _summary_block(
        "09 Bone–Soft Tissue boundary case / 骨-软组织边界线索",
        "Bone–Soft Tissue 在潜空间中彼此接近，但目前不适合作为论文主结论，因为跨桥接签名不够尖锐。",
        support,
        caveat,
        source_files,
    )
    _write_text(subdir / "summary.md", summary_md)
    _write_json(
        subdir / "source_manifest.json",
        {
            "title": "Bone–Soft Tissue boundary case / 骨-软组织边界线索",
            "source_files": source_files,
            "key_metrics": {
                "n_sample_pairs": int(row["n_sample_pairs"]),
                "embedding_cosine": float(row["embedding_cosine"]),
                "sarcoma_bridge_effect": float(sarc["effect_size"]),
                "sarcoma_bridge_q": float(sarc["q_value"]),
            },
        },
    )
    return {
        "subfolder": subdir.name,
        "conclusion": "骨-软组织更像共享间质/肉瘤邻域的边界线索，而不是足够强的主结论。",
        "support_level": "medium-low",
        "primary_source_files": "; ".join(source_files),
        "key_metrics": f"pairs={int(row['n_sample_pairs'])}; cosine={_fmt(row['embedding_cosine'])}; sarcoma effect={_fmt(sarc['effect_size'])} (q={_fmt(sarc['q_value'])})",
        "caveat": "几何接近强于分子签名强度。",
    }


def build_headneck_lung(results_root: Path, outdir: Path) -> dict:
    subdir = _mkdir(outdir / "10_headneck_lung_local_neighborhood")
    cross = _read_csv(results_root / "FLOW_Transformer_embedding_analysis/2_cross_cancer_neighbors/cross_cancer_pair_summary.csv")
    row = cross[(cross["cancer_pair_a"] == "Head and Neck") & (cross["cancer_pair_b"] == "Lung")].iloc[0]
    panel = _read_csv(results_root / "deep_dive_storylines_merged/2_headneck_lung_squamous_shared_program/pair_panel_stats_bridge_vs_nonbridge.csv")
    within = _read_csv(results_root / "deep_dive_storylines_merged/2_headneck_lung_squamous_shared_program/pair_panel_stats_within_lineage.csv")

    _save_metric_profile(
        {
            "embedding_cosine": float(row["embedding_cosine"]),
            "expr_similarity": float(row["expr_similarity"]),
            "cnv_similarity": float(row["cnv_similarity"]),
            "mut_similarity": float(row["mut_similarity"]),
            "subtype_similarity": float(row["subtype_similarity"]),
        },
        subdir / "01_pair_metric_profile.png",
        "Head and Neck–Lung local neighborhood",
        subtitle=f"n_sample_pairs={int(row['n_sample_pairs'])}",
    )
    _save_effect_plot(
        panel,
        subdir / "02_bridge_vs_nonbridge_panel_scores.png",
        label_col="feature",
        value_col="effect_size",
        title="Bridge vs non-bridge panel effects",
        q_col="q_value",
        top_n=None,
        abs_sort=False,
        xlabel="effect size",
    )
    _save_effect_plot(
        within.head(10),
        subdir / "03_within_lineage_panel_scores.png",
        label_col="lineage",
        value_col="effect_size",
        title="Within-lineage panel effects (ordered as in file)",
        q_col="q_value",
        top_n=None,
        abs_sort=False,
        xlabel="effect size",
    )

    max_q = panel["q_value"].max()
    source_files = [
        "FLOW_Transformer_embedding_analysis/2_cross_cancer_neighbors/cross_cancer_pair_summary.csv",
        "deep_dive_storylines_merged/2_headneck_lung_squamous_shared_program/pair_panel_stats_bridge_vs_nonbridge.csv",
        "deep_dive_storylines_merged/2_headneck_lung_squamous_shared_program/pair_panel_stats_within_lineage.csv",
    ]
    support = [
        f"`cross_cancer_pair_summary.csv` 显示该对有较高几何邻近：n_sample_pairs={int(row['n_sample_pairs'])}、embedding_cosine={_fmt(row['embedding_cosine'])}。",
        "但是 `pair_panel_stats_bridge_vs_nonbridge.csv` 中所有主要 panel 的 q 值都很高（约 0.87），说明它更像局部共享邻域，而不是形成了一个独立且尖锐的新桥接状态。",
        "因此它适合作为补充分析，而不适合被写成主发现。",
    ]
    caveat = "保守表述应为：Head and Neck 与 Lung 在局部 squamous-like 邻域上有接近性，但缺乏独立桥接签名。"
    summary_md = _summary_block(
        "10 Head and Neck–Lung local neighborhood / 头颈部-肺局部邻域",
        "Head and Neck–Lung 更像共享局部鳞状邻域，而不是一个独立的新分子桥接状态。",
        support,
        caveat,
        source_files,
    )
    _write_text(subdir / "summary.md", summary_md)
    _write_json(
        subdir / "source_manifest.json",
        {
            "title": "Head and Neck–Lung local neighborhood / 头颈部-肺局部邻域",
            "source_files": source_files,
            "key_metrics": {
                "n_sample_pairs": int(row["n_sample_pairs"]),
                "embedding_cosine": float(row["embedding_cosine"]),
                "max_q_value_in_panel": float(max_q),
            },
        },
    )
    return {
        "subfolder": subdir.name,
        "conclusion": "头颈部-肺更像局部共享邻域，不适合作为独立新桥接状态主张。",
        "support_level": "medium-low",
        "primary_source_files": "; ".join(source_files),
        "key_metrics": f"pairs={int(row['n_sample_pairs'])}; cosine={_fmt(row['embedding_cosine'])}; bridge panel q≈{_fmt(max_q)}",
        "caveat": "几何近邻不等于独立状态。",
    }


def build_biliary_pancreas(results_root: Path, outdir: Path) -> dict:
    subdir = _mkdir(outdir / "11_biliary_pancreas_low_power")
    cross = _read_csv(results_root / "FLOW_Transformer_embedding_analysis/2_cross_cancer_neighbors/cross_cancer_pair_summary.csv")
    row = cross[(cross["cancer_pair_a"] == "Biliary Tract") & (cross["cancer_pair_b"] == "Pancreas")].iloc[0]
    summary = _read_json(results_root / "deep_dive_storylines_merged/7_biliary_pancreas_pancreatobiliary_bridge/pair_analysis_summary.json")
    panel = _read_csv(results_root / "deep_dive_storylines_merged/7_biliary_pancreas_pancreatobiliary_bridge/pair_panel_stats_bridge_vs_nonbridge.csv")

    _save_metric_profile(
        {
            "embedding_cosine": float(row["embedding_cosine"]),
            "expr_similarity": float(row["expr_similarity"]),
            "mut_similarity": float(row["mut_similarity"]),
            "cnv_similarity": float(row["cnv_similarity"]),
            "subtype_similarity": float(row["subtype_similarity"]),
        },
        subdir / "01_pair_metric_profile.png",
        "Biliary Tract–Pancreas low-power bridge",
        subtitle=f"n_sample_pairs={int(row['n_sample_pairs'])}; bridge_members_total={summary['bridge_members_total']}",
    )
    _save_effect_plot(
        panel,
        subdir / "02_bridge_vs_nonbridge_panel_scores.png",
        label_col="feature",
        value_col="effect_size",
        title="Bridge vs non-bridge panel effects",
        q_col="q_value",
        top_n=None,
        abs_sort=False,
        xlabel="effect size",
    )
    _save_table_figure(
        pd.DataFrame(
            {
                "lineage": list(summary["bridge_members_by_lineage"].keys()),
                "bridge_members": list(summary["bridge_members_by_lineage"].values()),
            }
        ),
        subdir / "03_bridge_member_lineage_balance.png",
        "Bridge member lineage composition",
    )

    source_files = [
        "FLOW_Transformer_embedding_analysis/2_cross_cancer_neighbors/cross_cancer_pair_summary.csv",
        "deep_dive_storylines_merged/7_biliary_pancreas_pancreatobiliary_bridge/pair_analysis_summary.json",
        "deep_dive_storylines_merged/7_biliary_pancreas_pancreatobiliary_bridge/pair_panel_stats_bridge_vs_nonbridge.csv",
    ]
    support = [
        f"`cross_cancer_pair_summary.csv` 中该对的 n_sample_pairs 只有 {int(row['n_sample_pairs'])}；`pair_analysis_summary.json` 的 bridge_members_total 也只有 {summary['bridge_members_total']}。这意味着统计功效非常有限。",
        "尽管该对符合解剖学预期，但 `pair_panel_stats_bridge_vs_nonbridge.csv` 中各 panel 的 q 值都不显著，因此目前不适合写成主结论。",
        "更保守的定位应是：可保留为补充材料中的低功效线索。",
    ]
    caveat = "低样本量/低功效是这里的首要限制，不应该过度解读。"
    summary_md = _summary_block(
        "11 Biliary Tract–Pancreas low-power clue / 胆道-胰腺低功效线索",
        "Biliary Tract–Pancreas 符合解剖邻近性，但当前样本与桥接成员过少，统计功效不足以支撑强结论。",
        support,
        caveat,
        source_files,
    )
    _write_text(subdir / "summary.md", summary_md)
    _write_json(
        subdir / "source_manifest.json",
        {
            "title": "Biliary Tract–Pancreas low-power clue / 胆道-胰腺低功效线索",
            "source_files": source_files,
            "key_metrics": {
                "n_sample_pairs": int(row["n_sample_pairs"]),
                "embedding_cosine": float(row["embedding_cosine"]),
                "bridge_members_total": int(summary["bridge_members_total"]),
            },
        },
    )
    return {
        "subfolder": subdir.name,
        "conclusion": "胆道-胰腺目前只是低功效线索，不能作为主结论。",
        "support_level": "low",
        "primary_source_files": "; ".join(source_files),
        "key_metrics": f"pairs={int(row['n_sample_pairs'])}; cosine={_fmt(row['embedding_cosine'])}; bridge_members_total={summary['bridge_members_total']}",
        "caveat": "低样本量是主要限制。",
    }


def build_external_validation(results_root: Path, outdir: Path) -> dict:
    subdir = _mkdir(outdir / "12_external_validation_status")
    ev_file = results_root / "advanced_followup_tasks/3_external_validation/external_validation_report.csv"
    ev = _read_csv(ev_file)
    # status count plot
    counts = ev["status"].value_counts()
    plt.figure(figsize=(6.5, 4.5))
    ax = plt.gca()
    ax.bar(counts.index.astype(str), counts.values)
    ax.set_title("External validation audit status")
    ax.set_ylabel("storyline count")
    ax.set_xlabel("status")
    for x, y in zip(counts.index.astype(str), counts.values):
        ax.text(x, y, str(int(y)), ha="center", va="bottom", fontsize=9)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(subdir / "01_status_counts.png", dpi=200, bbox_inches="tight")
    plt.close()

    _save_table_figure(ev, subdir / "02_external_validation_table.png", "External validation report")

    source_files = [
        "advanced_followup_tasks/3_external_validation/external_validation_report.csv",
        "advanced_followup_tasks/3_external_validation/Head_and_Neck__Skin_signature.json",
        "advanced_followup_tasks/3_external_validation/Ovary_Fallopian_Tube__Pancreas_signature.json",
        "advanced_followup_tasks/3_external_validation/Ovary_Fallopian_Tube__Uterus_signature.json",
        "advanced_followup_tasks/3_external_validation/Lymphoid__Myeloid_signature.json",
    ]
    support = [
        "`external_validation_report.csv` 中 4 条 storyline 都是 `signature_exported_only`，原因统一为 `missing_expression_file`。",
        "这说明目前完成的是 signature 导出，而不是独立外部表达矩阵上的真正复现分析。",
        "因此，已经进入外部验证流程的 storyline 也仍应写成“内部计算发现 + 待外部验证”，而不是“已独立证实”。",
    ]
    caveat = (
        "需要注意：该审计表只覆盖包中列出的 4 个 storyline。"
        "对于 Eye–Lung、Bowel–Pancreas 等没有出现在此表中的发现，更稳妥的处理是视作“当前输出包未见完成的外部验证记录”。"
    )
    summary_md = _summary_block(
        "12 External validation status / 外部验证状态",
        "当前输出包中可审计到的外部验证均停留在 signature 导出阶段，尚未完成独立外部表达队列验证。",
        support,
        caveat,
        source_files,
    )
    _write_text(subdir / "summary.md", summary_md)
    _write_json(
        subdir / "source_manifest.json",
        {
            "title": "External validation status / 外部验证状态",
            "source_files": source_files,
            "key_metrics": {
                "n_storylines_audited": int(len(ev)),
                "unique_status": sorted(ev["status"].astype(str).unique().tolist()),
                "unique_reason": sorted(ev["reason"].astype(str).unique().tolist()),
            },
        },
    )
    return {
        "subfolder": subdir.name,
        "conclusion": "当前可审计到的外部验证都尚未完成真正的独立表达队列复现。",
        "support_level": "high-for-audit",
        "primary_source_files": "; ".join(source_files),
        "key_metrics": f"audited_storylines={len(ev)}; status={','.join(sorted(ev['status'].astype(str).unique()))}; reason={','.join(sorted(ev['reason'].astype(str).unique()))}",
        "caveat": "仅覆盖审计表中列出的 storyline。",
    }


def _build_readme(
    outdir: Path,
    results_root: Path,
    evidence_rows: List[dict],
) -> str:
    lines = [
        "# 泛癌症转录组潜空间证据图谱（代码+图）",
        "",
        f"- 生成脚本默认输入目录：`{DEFAULT_RESULTS_ROOT}`",
        f"- 本次示例输出使用的输入目录：`{results_root}`",
        f"- 总文件夹名称：`{outdir.name}`",
        "",
        "## 你可以直接怎么用",
        "",
        "```bash",
        f"python run_all.py --results-root \"{DEFAULT_RESULTS_ROOT}\" --outdir \"./{outdir.name}\"",
        "```",
        "",
        "也可以只重跑某一个结论：",
        "",
        "```bash",
        "python run_all.py --results-root \"/path/to/results/cancer\" --outdir \"./pan_cancer_latent_space_evidence_atlas\" --only 05_eye_lung_ne_bridge",
        "```",
        "",
        "## 子文件夹说明",
        "",
    ]
    for row in evidence_rows:
        lines.append(f"- `{row['subfolder']}`：{row['conclusion']}")
    lines.extend(
        [
            "",
            "## 关键说明",
            "",
            "1. 每个子文件夹都包含 `summary.md`、`source_manifest.json` 和生成好的图。",
            "2. 总表在 `evidence_map.csv` 与 `evidence_map.md`。",
            "3. 本包强调“哪份数据支持哪条结论”，同时把需要保守表述的边界写进各子文件夹摘要。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate pan-cancer latent-space evidence atlas.")
    parser.add_argument("--results-root", type=str, default=str(DEFAULT_RESULTS_ROOT), help="Path to results/cancer root.")
    parser.add_argument("--outdir", type=str, default=None, help="Output folder.")
    parser.add_argument("--only", type=str, default=None, help="Generate only one subfolder ID, e.g. 05_eye_lung_ne_bridge.")
    args = parser.parse_args()

    results_root = Path(args.results_root).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve() if args.outdir else results_root.parent / DEFAULT_OUTDIR_NAME
    _mkdir(outdir)

    paper = _paper_run_paths(results_root)

    builders = [
        build_global_architecture,
        lambda r, o: build_headneck_skin(r, o, paper),
        lambda r, o: build_ovary_uterus(r, o, paper),
        build_lung_ne_yap,
        build_lymphoid_myeloid,
        lambda r, o: build_eye_lung(r, o, paper),
        lambda r, o: build_bowel_pancreas(r, o, paper),
        build_ovary_pancreas,
        lambda r, o: build_lung_dependencies(r, o, paper),
        build_bone_soft_tissue,
        build_headneck_lung,
        build_biliary_pancreas,
        build_external_validation,
    ]

    evidence_rows: List[dict] = []
    failures: List[dict] = []

    for builder in builders:
        try:
            row = builder(results_root, outdir)
            if args.only and row["subfolder"] != args.only:
                # If only-mode and this is not the requested folder, remove if newly created.
                maybe = outdir / row["subfolder"]
                if maybe.exists():
                    # Leave untouched if already existed; only-mode is best-effort.
                    pass
                continue
            if not args.only or row["subfolder"] == args.only:
                evidence_rows.append(row)
        except Exception as e:
            failures.append({"builder": getattr(builder, "__name__", str(builder)), "error": str(e)})

    if args.only:
        evidence_rows = [r for r in evidence_rows if r["subfolder"] == args.only]

    evidence_df = pd.DataFrame(evidence_rows)
    if len(evidence_df):
        evidence_df.to_csv(outdir / "evidence_map.csv", index=False)
        md_lines = ["# 结论-证据映射表", ""]
        for _, row in evidence_df.iterrows():
            md_lines.extend(
                [
                    f"## {row['subfolder']}",
                    f"- 结论：{row['conclusion']}",
                    f"- 证据强度：{row['support_level']}",
                    f"- 关键指标：{row['key_metrics']}",
                    f"- 主要源文件：{row['primary_source_files']}",
                    f"- 保守边界：{row['caveat']}",
                    "",
                ]
            )
        _write_text(outdir / "evidence_map.md", "\n".join(md_lines))
    else:
        _write_text(outdir / "evidence_map.md", "# No sections generated.\n")

    readme = _build_readme(outdir, results_root, evidence_rows)
    _write_text(outdir / "README_zh.md", readme)
    _write_text(outdir / "requirements.txt", "pandas\nnumpy\nmatplotlib\n")
    _write_json(
        outdir / "run_metadata.json",
        {
            "results_root": str(results_root),
            "default_results_root_in_script": str(DEFAULT_RESULTS_ROOT),
            "outdir": str(outdir),
            "paper_focused_run_detected": str(paper.get("run")) if paper.get("run") else None,
            "generated_sections": [r["subfolder"] for r in evidence_rows],
            "failures": failures,
        },
    )
    if failures:
        print("Completed with failures:")
        print(json.dumps(failures, ensure_ascii=False, indent=2))
    else:
        print(f"[OK] Generated atlas at: {outdir}")


if __name__ == "__main__":
    main()
