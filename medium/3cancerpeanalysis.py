#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
面向论文叙事的癌种重分析脚本（单文件版）

设计目标
--------
1. 适合在 PyCharm 中右键直接运行。
2. 默认使用用户给定的两个本地目录：
   - results_root: /home/user012/experments/Desktop/pythonProjectexperments/FLOW-Transformer/medium/results/cancer
   - data_root:    /mnt/mnt1/mzy/data/zijian/DepMap_cancer
3. 不修改任何现有结果文件；所有新输出全部写入新的文件夹。
4. 重点围绕四条主线：
   - Lung state-selective dependencies
   - Eye–Lung neuroendocrine bridge
   - Bowel–Pancreas epithelial / low-EMT bridge
   - Head and Neck–Skin / Ovary–Uterus 方法学正控
5. 自动扫描 data_root 中可用元数据文件，尽可能完成 histology / subtype 审计。

依赖
----
pandas, numpy, matplotlib
可选：openpyxl（写 Excel）、scipy（Fisher 精确检验）

运行方式
--------
方式 1：PyCharm 右键运行当前 py 文件
方式 2：命令行
    python cancer_paper_reanalysis_runner.py
    python cancer_paper_reanalysis_runner.py --results-root /path/to/results --data-root /path/to/data
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from scipy.stats import fisher_exact
except Exception:  # pragma: no cover
    fisher_exact = None

try:
    import openpyxl  # noqa: F401
    HAS_OPENPYXL = True
except Exception:  # pragma: no cover
    HAS_OPENPYXL = False


# =========================
# 默认路径（按你的本地环境写死）
# =========================
DEFAULT_RESULTS_ROOT = Path(
    "/home/user012/experments/Desktop/pythonProjectexperments/"
    "FLOW-Transformer/medium/results/cancer"
)
DEFAULT_DATA_ROOT = Path("/mnt/mnt1/mzy/data/zijian/DepMap_cancer")
DEFAULT_OUTPUT_FOLDER_NAME = "paper_focused_reanalysis_outputs"


# =========================
# 重点 pair 配置
# =========================
PAIR_CONFIGS = {
    "Eye__Lung": {
        "display_name": "Eye–Lung neuroendocrine bridge",
        "priority": "high",
        "theme": "跨器官神经内分泌重编程候选",
        "marker_genes": [
            "TAGLN3", "CRMP1", "SCG3", "CHGA", "CHGB", "SYP", "NCAM1",
            "ASCL1", "INSM1", "NEUROD1", "DLL3", "VGF", "STMN2",
            "YAP1", "WWTR1", "VIM", "EPCAM",
        ],
        "storyline_type": "hypothesis",
    },
    "Bowel__Pancreas": {
        "display_name": "Bowel–Pancreas epithelial / low-EMT bridge",
        "priority": "high",
        "theme": "发育学更自洽的内胚层腺上皮稳态",
        "marker_genes": [
            "EPCAM", "CDH1", "KRT8", "KRT18", "KRT19", "CLDN3", "CLDN4",
            "ELF3", "MUC1", "MUC13", "KRT20", "YAP1", "WWTR1", "CTGF",
            "CYR61", "VIM", "ZEB1", "SNAI2", "AXL",
        ],
        "storyline_type": "hypothesis",
    },
    "Head_and_Neck__Skin": {
        "display_name": "Head and Neck–Skin pan-squamous positive control",
        "priority": "high",
        "theme": "方法学正控：无监督重构跨器官鳞癌程序",
        "marker_genes": [
            "TP63", "SOX2", "KRT5", "KRT14", "KRT17", "DSG3", "EGFR",
            "EPCAM", "KRT8", "KRT18", "CLDN3", "VIM", "IFI27", "MX1",
        ],
        "storyline_type": "positive_control",
    },
    "Ovary_Fallopian_Tube__Uterus": {
        "display_name": "Ovary/Fallopian Tube–Uterus Müllerian positive control",
        "priority": "medium",
        "theme": "方法学正控：跨器官同谱系/同组织学连续性",
        "marker_genes": [
            "PAX8", "WT1", "EPCAM", "KRT8", "KRT18", "KRT19", "ESR1",
            "PGR", "MUC16", "VIM", "IFI27", "ARID1A", "PTEN",
        ],
        "storyline_type": "positive_control",
    },
}

# 深挖 storyline 文件夹映射（如果存在）
STORYLINE_DIR_MAP = {
    "Head_and_Neck__Skin": "deep_dive_storylines_merged/6_headneck_skin_squamous_bridge",
    "Ovary_Fallopian_Tube__Uterus": "deep_dive_storylines_merged/4_ovary_uterus_shared_state",
}

PAIR_SEARCH_ROOTS = [
    "advanced_followup_tasks/5_extra_high_value_pairs",
    "advanced_followup_tasks/1_bridge_strict_de_and_classifier",
]

PAIR_ORDER = [
    "Eye__Lung",
    "Bowel__Pancreas",
    "Head_and_Neck__Skin",
    "Ovary_Fallopian_Tube__Uterus",
]

METADATA_HINT_SAMPLE_COLS = [
    "ModelID", "model_id", "depmap_id", "DepMap_ID", "depmapid", "modelid",
    "sample_id", "sample", "ccle_name", "CCLE_Name", "stripped_cell_line_name",
    "cell_line_name", "cellline", "broad_id", "id",
]

METADATA_HINT_ANNOTATION_KEYWORDS = [
    "hist", "subtype", "disease", "lineage", "cancer", "tumor", "primary",
    "site", "path", "diagn", "origin", "sex",
]

TEXT_FILE_SUFFIXES = {".csv", ".tsv", ".txt", ".xlsx", ".xls"}
PLOT_DPI = 170


@dataclass
class PairBundle:
    pair_name: str
    pair_dir: Optional[Path]
    storyline_dir: Optional[Path]
    summary: Optional[dict]
    best_metrics: Optional[pd.DataFrame]
    labels: Optional[pd.DataFrame]
    expr_de: Optional[pd.DataFrame]
    top_features: Optional[pd.DataFrame]
    enrichment_up: Optional[pd.DataFrame]
    enrichment_down: Optional[pd.DataFrame]
    storyline_scores: Optional[pd.DataFrame]
    storyline_summary: Optional[dict]


# =========================
# 通用工具函数
# =========================
def log(msg: str) -> None:
    now = datetime.now().strftime("%H:%M:%S")
    print(f"[{now}] {msg}")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def normalize_text(x: object) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip()
    s = re.sub(r"\s+", " ", s)
    return s


def normalize_id(x: object) -> str:
    s = normalize_text(x).upper()
    s = s.replace(" ", "")
    return s


def safe_read_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except UnicodeDecodeError:
        with open(path, "r", encoding="utf-8-sig") as f:
            return json.load(f)
    except Exception:
        return None


def safe_read_table(path: Path, nrows: Optional[int] = None) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    try:
        suffix = path.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(path, nrows=nrows, low_memory=False)
        if suffix == ".tsv":
            return pd.read_csv(path, sep="\t", nrows=nrows, low_memory=False)
        if suffix == ".txt":
            # 尝试 tab，再 fallback 到逗号
            try:
                return pd.read_csv(path, sep="\t", nrows=nrows, low_memory=False)
            except Exception:
                return pd.read_csv(path, nrows=nrows, low_memory=False)
        if suffix in {".xlsx", ".xls"}:
            return pd.read_excel(path, nrows=nrows)
    except Exception:
        return None
    return None


def gene_symbol_from_any(x: object) -> str:
    s = normalize_text(x)
    if not s:
        return ""
    s = re.sub(r"^expr::", "", s)
    m = re.match(r"([A-Za-z0-9\-\.]+)", s)
    return (m.group(1) if m else s).upper()


def pick_existing(path_candidates: Sequence[Path]) -> Optional[Path]:
    for p in path_candidates:
        if p.exists():
            return p
    return None


def read_first_existing(base: Path, rels: Sequence[str]) -> Optional[pd.DataFrame]:
    for rel in rels:
        p = base / rel
        df = safe_read_table(p)
        if df is not None:
            return df
    return None


def fisher_or_na(a: int, b: int, c: int, d: int) -> Tuple[float, float]:
    """返回 odds_ratio, p_value。scipy 不在时给近似/NA。"""
    if fisher_exact is not None:
        try:
            odds, p = fisher_exact([[a, b], [c, d]])
            return float(odds), float(p)
        except Exception:
            pass

    # 无 scipy 时只给一个简单 OR，p 记为 NaN
    odds = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
    return float(odds), float("nan")


def write_excel_if_possible(output_path: Path, sheets: Dict[str, pd.DataFrame]) -> None:
    if not HAS_OPENPYXL:
        log("openpyxl 不可用，跳过 Excel 输出。")
        return
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            safe_sheet_name = re.sub(r"[^A-Za-z0-9_\-]", "_", sheet_name)[:31]
            df.to_excel(writer, index=False, sheet_name=safe_sheet_name)


def save_barh(df: pd.DataFrame, x_col: str, y_col: str, title: str, out_path: Path, top_n: int = 15) -> None:
    if df is None or df.empty or x_col not in df.columns or y_col not in df.columns:
        return
    plot_df = df.copy().head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, max(4, 0.42 * len(plot_df))))
    ax.barh(plot_df[y_col].astype(str), plot_df[x_col].astype(float))
    ax.set_title(title)
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    fig.tight_layout()
    fig.savefig(out_path, dpi=PLOT_DPI)
    plt.close(fig)


def save_grouped_box(values_by_group: Dict[str, Sequence[float]], title: str, ylabel: str, out_path: Path) -> None:
    if not values_by_group:
        return
    labels = []
    data = []
    for k, v in values_by_group.items():
        arr = [x for x in v if pd.notna(x)]
        if len(arr) == 0:
            continue
        labels.append(k)
        data.append(arr)
    if not data:
        return
    fig, ax = plt.subplots(figsize=(8, 4.8))
    try:
        ax.boxplot(data, tick_labels=labels, showfliers=False)
    except TypeError:
        ax.boxplot(data, labels=labels, showfliers=False)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(out_path, dpi=PLOT_DPI)
    plt.close(fig)


def save_stacked_bar(table: pd.DataFrame, title: str, out_path: Path) -> None:
    if table is None or table.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    bottom = np.zeros(len(table), dtype=float)
    x = np.arange(len(table))
    for col in table.columns:
        vals = table[col].values.astype(float)
        ax.bar(x, vals, bottom=bottom, label=str(col))
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in table.index], rotation=0)
    ax.set_title(title)
    ax.set_ylabel("Count")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=PLOT_DPI)
    plt.close(fig)


# =========================
# 结果目录读取
# =========================
def locate_pair_dir(results_root: Path, pair_name: str) -> Optional[Path]:
    candidates = [results_root / root / pair_name for root in PAIR_SEARCH_ROOTS]
    return pick_existing(candidates)


def locate_storyline_dir(results_root: Path, pair_name: str) -> Optional[Path]:
    rel = STORYLINE_DIR_MAP.get(pair_name)
    if not rel:
        return None
    p = results_root / rel
    return p if p.exists() else None


def load_best_metrics(pair_dir: Path) -> Optional[pd.DataFrame]:
    metrics = safe_read_table(pair_dir / "bridge_classifier_metrics.csv")
    if metrics is None or metrics.empty:
        summary = safe_read_json(pair_dir / "summary.json")
        rows = summary.get("classifier_mean_metrics", []) if isinstance(summary, dict) else []
        if rows:
            return pd.DataFrame(rows).sort_values(["roc_auc", "average_precision"], ascending=False)
        return None

    agg = (
        metrics.groupby("model", dropna=False)
        .agg(
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            ap_mean=("average_precision", "mean"),
            ap_std=("average_precision", "std"),
            n_folds=("fold", "nunique") if "fold" in metrics.columns else ("roc_auc", "size"),
        )
        .reset_index()
        .sort_values(["roc_auc_mean", "ap_mean"], ascending=False)
    )
    return agg


def load_pair_bundle(results_root: Path, pair_name: str) -> PairBundle:
    pair_dir = locate_pair_dir(results_root, pair_name)
    storyline_dir = locate_storyline_dir(results_root, pair_name)
    summary = safe_read_json(pair_dir / "summary.json") if pair_dir else None
    best_metrics = load_best_metrics(pair_dir) if pair_dir else None
    labels = safe_read_table(pair_dir / "pair_samples_bridge_labels.csv") if pair_dir else None
    expr_de = safe_read_table(pair_dir / "bridge_vs_nonbridge_expr_de.csv") if pair_dir else None
    top_features = safe_read_table(pair_dir / "bridge_classifier_top_features.csv") if pair_dir else None
    enrichment_up = safe_read_table(pair_dir / "enrichment/bridge_up_builtin_ora.csv") if pair_dir else None
    enrichment_down = safe_read_table(pair_dir / "enrichment/bridge_down_builtin_ora.csv") if pair_dir else None
    storyline_scores = safe_read_table(storyline_dir / "pair_samples_with_scores.csv") if storyline_dir else None
    storyline_summary = safe_read_json(storyline_dir / "pair_analysis_summary.json") if storyline_dir else None

    return PairBundle(
        pair_name=pair_name,
        pair_dir=pair_dir,
        storyline_dir=storyline_dir,
        summary=summary,
        best_metrics=best_metrics,
        labels=labels,
        expr_de=expr_de,
        top_features=top_features,
        enrichment_up=enrichment_up,
        enrichment_down=enrichment_down,
        storyline_scores=storyline_scores,
        storyline_summary=storyline_summary,
    )


# =========================
# 元数据自动扫描与匹配
# =========================
def discover_metadata_files(data_root: Path, scan_limit: int = 250) -> pd.DataFrame:
    rows = []
    if not data_root.exists():
        return pd.DataFrame(rows)

    candidates = []
    for p in data_root.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in TEXT_FILE_SUFFIXES:
            continue
        name = p.name.lower()
        score = 0
        if any(k in name for k in ["meta", "sample", "annot", "model", "depmap", "lineage", "hist", "subtype", "clinical"]):
            score += 5
        if p.suffix.lower() in {".csv", ".tsv", ".xlsx", ".xls"}:
            score += 1
        candidates.append((score, p))

    candidates.sort(key=lambda x: (-x[0], str(x[1])))
    candidates = [p for _, p in candidates[:scan_limit]]

    for p in candidates:
        preview = safe_read_table(p, nrows=200)
        if preview is None or preview.empty:
            continue
        cols = [str(c) for c in preview.columns]
        lower_cols = [c.lower() for c in cols]
        sample_cols = [c for c in cols if c in METADATA_HINT_SAMPLE_COLS or c.lower() in [x.lower() for x in METADATA_HINT_SAMPLE_COLS]]
        if not sample_cols:
            sample_cols = [c for c in cols if any(k in c.lower() for k in ["model", "depmap", "sample", "cell_line", "ccle", "broad"])]
        annotation_cols = [c for c in cols if any(k in c.lower() for k in METADATA_HINT_ANNOTATION_KEYWORDS)]
        if not sample_cols or not annotation_cols:
            continue
        rows.append(
            {
                "file_path": str(p),
                "suffix": p.suffix.lower(),
                "n_preview_rows": len(preview),
                "n_cols": len(cols),
                "sample_cols": " | ".join(sample_cols[:8]),
                "annotation_cols": " | ".join(annotation_cols[:15]),
                "score": len(sample_cols) * 2 + len(annotation_cols),
            }
        )

    return pd.DataFrame(rows).sort_values(["score", "n_preview_rows"], ascending=[False, False]) if rows else pd.DataFrame(rows)


def select_best_sample_col(df: pd.DataFrame, target_ids: Sequence[str]) -> Optional[str]:
    target_set = {normalize_id(x) for x in target_ids if normalize_id(x)}
    if not target_set:
        return None
    best_col = None
    best_cov = -1.0
    for col in df.columns:
        series = df[col].astype(str).map(normalize_id)
        cov = series.isin(target_set).mean()
        if cov > best_cov:
            best_cov = cov
            best_col = col
    return best_col if best_cov > 0 else None


def select_annotation_cols(df: pd.DataFrame) -> List[str]:
    ann = [c for c in df.columns if any(k in c.lower() for k in METADATA_HINT_ANNOTATION_KEYWORDS)]
    # 优先更像 histology / subtype 的列
    ann = sorted(
        ann,
        key=lambda c: (
            0 if any(k in c.lower() for k in ["hist", "subtype", "path", "primary_disease", "lineage", "disease"]) else 1,
            c.lower(),
        )
    )
    return ann[:8]


def join_pair_with_best_metadata(labels_df: pd.DataFrame, metadata_catalog: pd.DataFrame) -> Tuple[Optional[pd.DataFrame], Optional[dict]]:
    if labels_df is None or labels_df.empty or metadata_catalog is None or metadata_catalog.empty:
        return None, None

    target_ids = labels_df["ModelID"].astype(str).tolist() if "ModelID" in labels_df.columns else []
    if not target_ids:
        return None, None

    labels_tmp = labels_df.copy()
    labels_tmp["_join_id"] = labels_tmp["ModelID"].map(normalize_id)
    best = None
    best_join = None

    for _, row in metadata_catalog.iterrows():
        p = Path(row["file_path"])
        df = safe_read_table(p)
        if df is None or df.empty:
            continue
        sample_col = select_best_sample_col(df, target_ids)
        if not sample_col:
            continue
        ann_cols = select_annotation_cols(df)
        if not ann_cols:
            continue

        use_cols = [sample_col] + ann_cols
        meta = df[use_cols].copy()
        meta["_join_id"] = meta[sample_col].map(normalize_id)
        meta = meta.drop_duplicates("_join_id")
        joined = labels_tmp.merge(meta.drop(columns=[sample_col]), on="_join_id", how="left")
        coverage = joined[ann_cols].notna().any(axis=1).mean()
        richness = joined[ann_cols].nunique(dropna=True).sum()
        score = coverage * 1000 + richness
        if best is None or score > best["score"]:
            best = {
                "file_path": str(p),
                "sample_col": sample_col,
                "annotation_cols": ann_cols,
                "coverage": coverage,
                "richness": float(richness),
                "score": float(score),
            }
            best_join = joined.drop(columns=["_join_id"])

    return best_join, best


# =========================
# pair 解析函数
# =========================
def summarize_pair(bundle: PairBundle) -> pd.DataFrame:
    row = {
        "pair_name": bundle.pair_name,
        "display_name": PAIR_CONFIGS[bundle.pair_name]["display_name"],
        "theme": PAIR_CONFIGS[bundle.pair_name]["theme"],
        "priority": PAIR_CONFIGS[bundle.pair_name]["priority"],
        "pair_dir": str(bundle.pair_dir) if bundle.pair_dir else "",
        "storyline_dir": str(bundle.storyline_dir) if bundle.storyline_dir else "",
    }
    if bundle.summary:
        for k in [
            "lineage_a", "lineage_b", "n_samples", "n_bridge", "n_nonbridge",
            "n_sample_pairs", "embedding_cosine", "expr_similarity", "mut_similarity",
            "cnv_similarity", "fusion_similarity", "subtype_similarity", "status",
        ]:
            row[k] = bundle.summary.get(k)
    if bundle.best_metrics is not None and not bundle.best_metrics.empty:
        best = bundle.best_metrics.iloc[0].to_dict()
        if "model" in best:
            row["best_model"] = best.get("model")
            row["best_roc_auc"] = best.get("roc_auc_mean", best.get("roc_auc"))
            row["best_average_precision"] = best.get("ap_mean", best.get("average_precision"))
        else:
            row["best_roc_auc"] = best.get("roc_auc")
            row["best_average_precision"] = best.get("average_precision")
    if bundle.storyline_summary:
        row["storyline_pair_name"] = bundle.storyline_summary.get("pair_name")
        row["bridge_members_total"] = bundle.storyline_summary.get("bridge_members_total")
        row["n_edges"] = bundle.storyline_summary.get("n_edges")
    return pd.DataFrame([row])


def build_marker_table(expr_de: Optional[pd.DataFrame], marker_genes: Sequence[str]) -> pd.DataFrame:
    if expr_de is None or expr_de.empty:
        return pd.DataFrame()
    tmp = expr_de.copy()
    symbol_col = None
    for c in ["name", "feature"]:
        if c in tmp.columns:
            symbol_col = c
            break
    if symbol_col is None:
        return pd.DataFrame()
    tmp["gene_symbol"] = tmp[symbol_col].map(gene_symbol_from_any)
    marker_set = {m.upper() for m in marker_genes}
    out = tmp[tmp["gene_symbol"].isin(marker_set)].copy()
    if out.empty:
        return out
    sort_cols = [c for c in ["q_value", "abs_score", "effect_size"] if c in out.columns]
    ascending = [True, False, False][:len(sort_cols)]
    out = out.sort_values(sort_cols, ascending=ascending)
    return out


def build_top_de_table(expr_de: Optional[pd.DataFrame], direction: str = "up", top_n: int = 20) -> pd.DataFrame:
    if expr_de is None or expr_de.empty:
        return pd.DataFrame()
    tmp = expr_de.copy()
    if "name" in tmp.columns:
        tmp["gene_symbol"] = tmp["name"].map(gene_symbol_from_any)
    elif "feature" in tmp.columns:
        tmp["gene_symbol"] = tmp["feature"].map(gene_symbol_from_any)
    else:
        return pd.DataFrame()

    if direction == "up":
        tmp = tmp[tmp["effect_size"] > 0]
        tmp = tmp.sort_values(["q_value", "effect_size"], ascending=[True, False])
    else:
        tmp = tmp[tmp["effect_size"] < 0]
        tmp = tmp.sort_values(["q_value", "effect_size"], ascending=[True, True])
    return tmp.head(top_n).copy()


def build_feature_table(top_features: Optional[pd.DataFrame], top_n: int = 20) -> pd.DataFrame:
    if top_features is None or top_features.empty:
        return pd.DataFrame()
    tmp = top_features.copy().head(top_n)
    if "feature" in tmp.columns:
        tmp["gene_symbol"] = tmp["feature"].map(gene_symbol_from_any)
    return tmp


def build_enrichment_table(df: Optional[pd.DataFrame], top_n: int = 15) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    tmp = df.copy()
    qcol = "Adjusted P-value" if "Adjusted P-value" in tmp.columns else None
    if qcol is None:
        for c in tmp.columns:
            if "adjust" in c.lower() and "p" in c.lower():
                qcol = c
                break
    if qcol is None:
        return tmp.head(top_n)
    return tmp.sort_values(qcol, ascending=True).head(top_n).copy()


def pair_metadata_audit(joined: pd.DataFrame, info: dict) -> Dict[str, pd.DataFrame]:
    outputs: Dict[str, pd.DataFrame] = {}
    if joined is None or joined.empty or not info:
        return outputs

    ann_cols = info.get("annotation_cols", [])
    usable_cols = [c for c in ann_cols if c in joined.columns]
    if not usable_cols:
        return outputs

    outputs["metadata_match_info"] = pd.DataFrame([info])

    summary_rows = []
    for col in usable_cols:
        tmp = joined[["bridge_member", "cancer_type", col]].copy()
        tmp[col] = tmp[col].fillna("<NA>").astype(str)
        non_na = tmp[tmp[col] != "<NA>"]
        if non_na.empty:
            continue

        ct = pd.crosstab(non_na[col], non_na["bridge_member"])
        if 0 not in ct.columns:
            ct[0] = 0
        if 1 not in ct.columns:
            ct[1] = 0
        ct = ct[[0, 1]].sort_values([1, 0], ascending=[False, False])
        ct.columns = ["nonbridge_count", "bridge_count"]
        ct["bridge_fraction"] = ct["bridge_count"] / ct.sum(axis=1)
        ct = ct.reset_index().rename(columns={col: "annotation_value"})
        ct.insert(0, "annotation_col", col)
        summary_rows.append(ct)

        # 挑一个最像 subtype/histology 的列做 enrichment 审计
        for value in ct["annotation_value"].head(20):
            sub = non_na[col] == value
            a = int(((joined["bridge_member"] == 1) & sub).sum())
            b = int(((joined["bridge_member"] == 0) & sub).sum())
            c = int(((joined["bridge_member"] == 1) & (~sub)).sum())
            d = int(((joined["bridge_member"] == 0) & (~sub)).sum())
            odds, p = fisher_or_na(a, b, c, d)
            outputs.setdefault("metadata_enrichment_rows", []).append({
                "annotation_col": col,
                "annotation_value": value,
                "bridge_with_value": a,
                "nonbridge_with_value": b,
                "bridge_without_value": c,
                "nonbridge_without_value": d,
                "odds_ratio": odds,
                "p_value": p,
            })

    if summary_rows:
        outputs["metadata_distribution"] = pd.concat(summary_rows, ignore_index=True)
    if "metadata_enrichment_rows" in outputs:
        outputs["metadata_enrichment"] = pd.DataFrame(outputs.pop("metadata_enrichment_rows")).sort_values(
            ["p_value", "odds_ratio"], ascending=[True, False]
        )
    return outputs


# =========================
# 肺癌依赖性分析
# =========================
def load_lung_dependency_table(results_root: Path) -> Optional[pd.DataFrame]:
    p = results_root / "advanced_followup_tasks/4_lung_dependency_state_integration/lung_candidate_priority_table.csv"
    return safe_read_table(p)


def load_lung_cluster_state_table(results_root: Path) -> Optional[pd.DataFrame]:
    p = results_root / "lung_anchor_boundary_followup_merged/lung_cluster_state_summary.csv"
    return safe_read_table(p)


def analyze_lung_dependencies(results_root: Path, out_dir: Path) -> Dict[str, pd.DataFrame]:
    outputs: Dict[str, pd.DataFrame] = {}
    dep = load_lung_dependency_table(results_root)
    cluster = load_lung_cluster_state_table(results_root)

    if dep is None or dep.empty:
        return outputs

    dep = dep.copy()
    dep = dep.sort_values("combined_priority", ascending=False)
    dep["novelty_tier"] = np.where(
        dep["gene"].isin(["TSKU", "C17ORF50", "GTF3C3"]),
        "rare_reported_candidate",
        np.where(dep["gene"].isin(["BCAP31"]), "known_lung_gene_but_state_selective_angle", "other"),
    )
    dep["direction_hint"] = np.where(
        dep["cluster_more_dependent"].astype(str).str.contains("cluster0", case=False, na=False),
        "cluster0_more_dependent",
        np.where(
            dep["cluster_more_dependent"].astype(str).str.contains("cluster1", case=False, na=False),
            "cluster1_more_dependent",
            dep["cluster_more_dependent"],
        ),
    )
    outputs["lung_dependency_priority"] = dep

    top_dep = dep.head(20).copy()
    save_barh(
        top_dep.sort_values("combined_priority", ascending=False),
        x_col="combined_priority",
        y_col="gene",
        title="Lung state-selective dependency candidates",
        out_path=out_dir / "lung_dependency_top20_bar.png",
        top_n=min(20, len(top_dep)),
    )

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.scatter(dep["priority_score"], dep["state_link_score"], s=35)
    for _, row in dep.head(12).iterrows():
        ax.annotate(str(row["gene"]), (row["priority_score"], row["state_link_score"]), fontsize=8)
    ax.set_xlabel("priority_score")
    ax.set_ylabel("state_link_score")
    ax.set_title("Lung dependency prioritization map")
    fig.tight_layout()
    fig.savefig(out_dir / "lung_dependency_priority_scatter.png", dpi=PLOT_DPI)
    plt.close(fig)

    if cluster is not None and not cluster.empty:
        outputs["lung_cluster_state_summary"] = cluster
        state_cols = [c for c in [
            "neuroendocrine_expr_score", "yap_taz_expr_score",
            "squamous_expr_score", "luad_expr_score", "state_axis_ne_minus_yap"
        ] if c in cluster.columns]
        plot_df = cluster[["subtype_id"] + state_cols].copy()
        fig, ax = plt.subplots(figsize=(8.5, 5.0))
        x = np.arange(len(plot_df))
        width = 0.15 if len(state_cols) >= 4 else 0.18
        start = -(len(state_cols) - 1) / 2.0
        for i, col in enumerate(state_cols):
            ax.bar(x + (start + i) * width, plot_df[col], width=width, label=col)
        ax.set_xticks(x)
        ax.set_xticklabels(plot_df["subtype_id"].astype(str))
        ax.set_xlabel("lung subtype_id")
        ax.set_ylabel("score")
        ax.set_title("Lung cluster state summary")
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "lung_cluster_state_summary.png", dpi=PLOT_DPI)
        plt.close(fig)

    return outputs


# =========================
# pair 专题分析
# =========================
def analyze_pair(bundle: PairBundle, pair_output_dir: Path, metadata_catalog: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    outputs: Dict[str, pd.DataFrame] = {}
    cfg = PAIR_CONFIGS[bundle.pair_name]

    outputs["pair_overview"] = summarize_pair(bundle)

    if bundle.best_metrics is not None:
        outputs["classifier_metrics_summary"] = bundle.best_metrics

    if bundle.expr_de is not None:
        outputs["top_up_expr"] = build_top_de_table(bundle.expr_de, direction="up", top_n=25)
        outputs["top_down_expr"] = build_top_de_table(bundle.expr_de, direction="down", top_n=25)
        outputs["marker_table"] = build_marker_table(bundle.expr_de, cfg["marker_genes"])

        marker_table = outputs["marker_table"]
        if marker_table is not None and not marker_table.empty:
            marker_plot = marker_table.copy()
            marker_plot = marker_plot.sort_values(["q_value", "abs_score"], ascending=[True, False]).head(18)
            save_barh(
                marker_plot.assign(plot_value=np.where(marker_plot["effect_size"] >= 0, marker_plot["effect_size"], marker_plot["effect_size"])),
                x_col="effect_size",
                y_col="gene_symbol",
                title=f"{cfg['display_name']} marker genes (bridge - nonbridge)",
                out_path=pair_output_dir / "marker_gene_effects.png",
                top_n=min(18, len(marker_plot)),
            )

        if outputs["top_up_expr"] is not None and not outputs["top_up_expr"].empty:
            save_barh(
                outputs["top_up_expr"],
                x_col="effect_size",
                y_col="gene_symbol",
                title=f"{cfg['display_name']} top bridge-up genes",
                out_path=pair_output_dir / "top_bridge_up_expr_bar.png",
                top_n=min(20, len(outputs["top_up_expr"])),
            )
        if outputs["top_down_expr"] is not None and not outputs["top_down_expr"].empty:
            save_barh(
                outputs["top_down_expr"].assign(effect_size_abs=lambda x: np.abs(x["effect_size"])),
                x_col="effect_size_abs",
                y_col="gene_symbol",
                title=f"{cfg['display_name']} top bridge-down genes",
                out_path=pair_output_dir / "top_bridge_down_expr_bar.png",
                top_n=min(20, len(outputs["top_down_expr"])),
            )

    if bundle.top_features is not None:
        outputs["classifier_top_features"] = build_feature_table(bundle.top_features, top_n=25)

    if bundle.enrichment_up is not None:
        outputs["enrichment_up"] = build_enrichment_table(bundle.enrichment_up, top_n=20)
    if bundle.enrichment_down is not None:
        outputs["enrichment_down"] = build_enrichment_table(bundle.enrichment_down, top_n=20)

    if bundle.labels is not None and not bundle.labels.empty:
        joined_meta, meta_info = join_pair_with_best_metadata(bundle.labels, metadata_catalog)
        if joined_meta is not None and meta_info is not None:
            outputs["pair_samples_with_metadata"] = joined_meta
            meta_outputs = pair_metadata_audit(joined_meta, meta_info)
            outputs.update(meta_outputs)

            # 优先选择一个注释列做桥接构成图
            ann_cols = meta_info.get("annotation_cols", [])
            best_col = ann_cols[0] if ann_cols else None
            if best_col and best_col in joined_meta.columns:
                ct = pd.crosstab(joined_meta["bridge_member"], joined_meta[best_col].fillna("<NA>")).head(12)
                outputs["metadata_stacked_input"] = ct.reset_index()
                save_stacked_bar(ct, f"{cfg['display_name']} | {best_col} composition", pair_output_dir / "metadata_composition.png")

            # 针对 Eye–Lung 额外给 Eye 端细分表
            if bundle.pair_name == "Eye__Lung":
                eye_only = joined_meta[joined_meta["cancer_type"].astype(str).str.contains("Eye", case=False, na=False)].copy()
                if not eye_only.empty:
                    outputs["eye_side_metadata_only"] = eye_only
            if bundle.pair_name == "Ovary_Fallopian_Tube__Uterus":
                ov_ut_only = joined_meta.copy()
                outputs["ovary_uterus_histology_audit"] = ov_ut_only

    if bundle.storyline_scores is not None and not bundle.storyline_scores.empty:
        outputs["storyline_scores"] = bundle.storyline_scores
        score_cols = [c for c in bundle.storyline_scores.columns if c.endswith("_score")]
        if score_cols:
            rows = []
            for col in score_cols:
                sub = bundle.storyline_scores[["bridge_member", col]].dropna()
                if sub.empty:
                    continue
                bridge_vals = sub.loc[sub["bridge_member"] == 1, col].tolist()
                non_vals = sub.loc[sub["bridge_member"] == 0, col].tolist()
                rows.append(
                    {
                        "score_name": col,
                        "bridge_mean": np.mean(bridge_vals) if bridge_vals else np.nan,
                        "nonbridge_mean": np.mean(non_vals) if non_vals else np.nan,
                        "delta": (np.mean(bridge_vals) - np.mean(non_vals)) if bridge_vals and non_vals else np.nan,
                        "n_bridge": len(bridge_vals),
                        "n_nonbridge": len(non_vals),
                    }
                )
                save_grouped_box(
                    {"nonbridge": non_vals, "bridge": bridge_vals},
                    title=f"{cfg['display_name']} | {col}",
                    ylabel=col,
                    out_path=pair_output_dir / f"{col}_bridge_boxplot.png",
                )
            outputs["storyline_score_summary"] = pd.DataFrame(rows).sort_values("delta", ascending=False)

    return outputs


# =========================
# 总表与报告
# =========================
def build_storyline_master(pair_outputs: Dict[str, Dict[str, pd.DataFrame]], lung_outputs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for pair_name in PAIR_ORDER:
        po = pair_outputs.get(pair_name, {})
        overview = po.get("pair_overview")
        if overview is None or overview.empty:
            continue
        row = overview.iloc[0].to_dict()
        row["storyline_type"] = PAIR_CONFIGS[pair_name]["storyline_type"]
        row["recommended_usage"] = {
            "Eye__Lung": "深挖假说：先确认 Eye 端具体组织学，再做 NE marker 与起源审计",
            "Bowel__Pancreas": "深挖假说：强调内胚层腺上皮稳态，优先做 EMT/YAP 排除型验证",
            "Head_and_Neck__Skin": "方法学正控：证明无监督 latent space 能重构 pan-squamous 程序",
            "Ovary_Fallopian_Tube__Uterus": "方法学正控：先做 histotype 控制，再作为 Müllerian 连续性正控",
        }.get(pair_name, "")
        rows.append(row)

    if lung_outputs.get("lung_dependency_priority") is not None:
        dep = lung_outputs["lung_dependency_priority"]
        if not dep.empty:
            top = dep.head(8)
            for _, r in top.iterrows():
                rows.append(
                    {
                        "pair_name": "LUNG_DEPENDENCY",
                        "display_name": "Lung state-selective dependencies",
                        "theme": "最具转化潜力的功能性发现",
                        "priority": "highest",
                        "storyline_type": "functional_candidate",
                        "best_roc_auc": np.nan,
                        "gene": r.get("gene"),
                        "combined_priority": r.get("combined_priority"),
                        "cluster_more_dependent": r.get("cluster_more_dependent"),
                        "state_link_score": r.get("state_link_score"),
                        "recommended_usage": "优先推进 CRISPR / siRNA / 药敏验证",
                    }
                )

    df = pd.DataFrame(rows)
    sort_order = {"highest": 0, "high": 1, "medium": 2, "low": 3}
    if not df.empty and "priority" in df.columns:
        df["_sort"] = df["priority"].map(sort_order).fillna(9)
        df = df.sort_values(["_sort", "best_roc_auc"], ascending=[True, False]).drop(columns=["_sort"])
    return df


def write_markdown_report(out_path: Path, pair_outputs: Dict[str, Dict[str, pd.DataFrame]], lung_outputs: Dict[str, pd.DataFrame], run_info: dict) -> None:
    lines = []
    lines.append("# paper-focused cancer reanalysis\n")
    lines.append(f"- 运行时间: {run_info['timestamp']}\n")
    lines.append(f"- results_root: `{run_info['results_root']}`\n")
    lines.append(f"- data_root: `{run_info['data_root']}`\n")
    lines.append(f"- output_root: `{run_info['output_root']}`\n")
    lines.append("\n## 核心叙事建议\n")
    lines.append("1. 主转化主线：lung state-selective dependencies。\n")
    lines.append("2. 主生物学假说：Eye–Lung 神经内分泌桥接。\n")
    lines.append("3. 发育学更自洽的实体瘤桥接：Bowel–Pancreas。\n")
    lines.append("4. 方法学正控：Head and Neck–Skin、Ovary/Fallopian Tube–Uterus。\n")

    for pair_name in PAIR_ORDER:
        cfg = PAIR_CONFIGS[pair_name]
        po = pair_outputs.get(pair_name, {})
        overview = po.get("pair_overview")
        marker = po.get("marker_table")
        lines.append(f"\n## {cfg['display_name']}\n")
        lines.append(f"- 主题: {cfg['theme']}\n")
        if overview is not None and not overview.empty:
            row = overview.iloc[0].to_dict()
            lines.append(
                f"- bridge样本数: {row.get('n_bridge')} | 非bridge样本数: {row.get('n_nonbridge')} | "
                f"embedding_cosine: {row.get('embedding_cosine')} | best ROC AUC: {row.get('best_roc_auc')}\n"
            )
        if marker is not None and not marker.empty:
            top_markers = ", ".join(marker["gene_symbol"].astype(str).head(10).tolist())
            lines.append(f"- 关键marker: {top_markers}\n")
        if "metadata_match_info" in po:
            info = po["metadata_match_info"].iloc[0].to_dict()
            lines.append(
                f"- 已匹配元数据文件: `{info.get('file_path')}` | 覆盖率: {round(float(info.get('coverage', 0)) * 100, 1)}%\n"
            )
        else:
            lines.append("- 未匹配到可用 histology/subtype 元数据，需在本地数据源中补充。\n")

    dep = lung_outputs.get("lung_dependency_priority")
    if dep is not None and not dep.empty:
        lines.append("\n## Lung state-selective dependencies\n")
        for _, r in dep.head(8).iterrows():
            lines.append(
                f"- {r['gene']}: combined_priority={r['combined_priority']:.4f}, "
                f"cluster_more_dependent={r['cluster_more_dependent']}, novelty={r['novelty_tier']}\n"
            )

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("".join(lines))


# =========================
# 主流程
# =========================
def run_pipeline(results_root: Path, data_root: Path, output_folder_name: str, scan_limit: int = 250) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = ensure_dir(results_root / output_folder_name / timestamp)
    tables_dir = ensure_dir(output_root / "tables")
    plots_dir = ensure_dir(output_root / "plots")
    pair_root = ensure_dir(output_root / "pair_details")

    log(f"results_root = {results_root}")
    log(f"data_root    = {data_root}")
    log(f"output_root  = {output_root}")

    if not results_root.exists():
        raise FileNotFoundError(f"results_root 不存在: {results_root}")

    # 1) 元数据扫描
    log("扫描数据源中的候选元数据文件...")
    metadata_catalog = discover_metadata_files(data_root, scan_limit=scan_limit)
    metadata_catalog.to_csv(tables_dir / "metadata_catalog.csv", index=False, encoding="utf-8-sig")

    # 2) pair 分析
    log("加载重点 pair 结果...")
    pair_outputs: Dict[str, Dict[str, pd.DataFrame]] = {}
    pair_overviews = []
    for pair_name in PAIR_ORDER:
        log(f"分析 pair: {pair_name}")
        pair_output_dir = ensure_dir(pair_root / pair_name)
        bundle = load_pair_bundle(results_root, pair_name)
        outputs = analyze_pair(bundle, pair_output_dir, metadata_catalog)
        pair_outputs[pair_name] = outputs
        if "pair_overview" in outputs:
            pair_overviews.append(outputs["pair_overview"])

        # 每个 pair 的表单独落盘
        for name, df in outputs.items():
            if isinstance(df, pd.DataFrame):
                df.to_csv(pair_output_dir / f"{name}.csv", index=False, encoding="utf-8-sig")

    # 3) 肺癌依赖性
    log("分析 lung state-selective dependencies...")
    lung_dir = ensure_dir(output_root / "lung_dependency")
    lung_outputs = analyze_lung_dependencies(results_root, lung_dir)
    for name, df in lung_outputs.items():
        if isinstance(df, pd.DataFrame):
            df.to_csv(lung_dir / f"{name}.csv", index=False, encoding="utf-8-sig")

    # 4) 汇总表
    log("生成总汇总表和报告...")
    master = build_storyline_master(pair_outputs, lung_outputs)
    master.to_csv(tables_dir / "storyline_master_summary.csv", index=False, encoding="utf-8-sig")

    pair_overview_df = pd.concat(pair_overviews, ignore_index=True) if pair_overviews else pd.DataFrame()
    pair_overview_df.to_csv(tables_dir / "pair_overview_all.csv", index=False, encoding="utf-8-sig")

    # 正控方法学图：pair ROC AUC
    if not pair_overview_df.empty and "best_roc_auc" in pair_overview_df.columns:
        plot_df = pair_overview_df[["display_name", "best_roc_auc"]].dropna().sort_values("best_roc_auc", ascending=False)
        fig, ax = plt.subplots(figsize=(10, 4.8))
        ax.bar(plot_df["display_name"], plot_df["best_roc_auc"])
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("Best ROC AUC")
        ax.set_title("Priority pair classifier performance")
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        fig.savefig(plots_dir / "priority_pair_best_auc.png", dpi=PLOT_DPI)
        plt.close(fig)

    run_info = {
        "timestamp": timestamp,
        "results_root": str(results_root),
        "data_root": str(data_root),
        "output_root": str(output_root),
        "metadata_catalog_rows": int(len(metadata_catalog)),
    }
    pd.DataFrame([run_info]).to_csv(tables_dir / "run_info.csv", index=False, encoding="utf-8-sig")
    with open(output_root / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(run_info, f, ensure_ascii=False, indent=2)

    # 5) Excel
    excel_sheets = {
        "storyline_master": master,
        "pair_overview_all": pair_overview_df,
        "metadata_catalog": metadata_catalog,
    }
    if "lung_dependency_priority" in lung_outputs:
        excel_sheets["lung_dependency_priority"] = lung_outputs["lung_dependency_priority"]
    write_excel_if_possible(output_root / "paper_focused_reanalysis.xlsx", excel_sheets)

    # 6) Markdown 总报告
    write_markdown_report(output_root / "paper_focused_reanalysis_report.md", pair_outputs, lung_outputs, run_info)

    log("分析完成。")
    return output_root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="面向论文叙事的癌种重分析脚本（单文件版）")
    parser.add_argument("--results-root", type=str, default=str(DEFAULT_RESULTS_ROOT))
    parser.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--output-folder-name", type=str, default=DEFAULT_OUTPUT_FOLDER_NAME)
    parser.add_argument("--scan-limit", type=int, default=250, help="最多扫描多少个候选元数据文件")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_root = Path(args.results_root)
    data_root = Path(args.data_root)
    try:
        out = run_pipeline(
            results_root=results_root,
            data_root=data_root,
            output_folder_name=args.output_folder_name,
            scan_limit=args.scan_limit,
        )
        print("\n=== DONE ===")
        print(f"输出目录: {out}")
    except Exception as e:
        print("\n=== FAILED ===", file=sys.stderr)
        print(str(e), file=sys.stderr)
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
