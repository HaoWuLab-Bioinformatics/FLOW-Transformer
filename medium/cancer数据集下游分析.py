# -*- coding: utf-8 -*-
"""
targeted_storyline_analyses.py

基于已经生成好的 embedding_analysis 结果，做 5 条定向故事线分析：
1) Lung driver/state split
2) Head and Neck–Lung squamous shared program
3) Bone–Soft Tissue sarcoma bridge
4) Ovary/Fallopian Tube–Uterus shared Müllerian state
5) Lymphoid–Myeloid shared hematopoietic continuum state

依赖：
pip install numpy pandas scipy scikit-learn matplotlib openpyxl

运行示例：
python targeted_storyline_analyses.py \
    --dataset cancer \
    --analysis_dir results/cancer/embedding_analysis \
    --out_dir results/cancer/targeted_storylines

说明：
1) 该脚本会再次调用 load_nc_dataset(args) 读取原始 node_feat；
2) 并与 embedding_analysis/sample_embedding_table.csv 按 ModelID 对齐；
3) 然后在既有 cluster / cross-cancer neighbor 结果上做定向挖掘。
"""

import os
# 一定要在 numpy / scipy / sklearn / torch 之前设置
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["MKL_SERVICE_FORCE_INTEL"] = "1"

import re
import json
import math
import argparse
import warnings
import platform
import faulthandler

faulthandler.enable(all_threads=True)

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import ttest_ind, fisher_exact

from dataset import load_nc_dataset
from parse import parser_add_main_args

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

# -----------------------------
# 中文字体
# -----------------------------
if platform.system() == "Darwin":
    matplotlib.rcParams["font.sans-serif"] = ["Arial Unicode MS"]
elif platform.system() == "Windows":
    matplotlib.rcParams["font.sans-serif"] = ["SimHei"]
else:
    matplotlib.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei"]
matplotlib.rcParams["axes.unicode_minus"] = False


# =========================================================
# 配置：故事线 panel
# 可按你自己的数据集再改
# =========================================================
PANELS = {
    "lung_luad_expr": {
        "expr_pos": ["NKX2-1", "EPCAM", "KRT8", "KRT18", "MUC1", "MSLN", "KRT19"],
        "expr_neg": []
    },
    "lung_neuroendocrine_expr": {
        "expr_pos": ["ASCL1", "INSM1", "CHGA", "SYP", "NEUROD1", "DLL3"],
        "expr_neg": []
    },
    "lung_squamous_expr": {
        "expr_pos": ["TP63", "SOX2", "KRT5", "KRT14", "DSG3", "EGFR"],
        "expr_neg": []
    },
    "lung_emt_expr": {
        "expr_pos": ["VIM", "ZEB1", "SNAI2", "AXL", "COL1A1", "COL6A1"],
        "expr_neg": ["EPCAM", "CLDN3", "KRT8", "KRT18"]
    },

    "hn_lung_squamous_expr": {
        "expr_pos": ["TP63", "SOX2", "KRT5", "KRT14", "DSG3", "EGFR", "SLC2A1"],
        "expr_neg": []
    },
    "hn_lung_epithelial_expr": {
        "expr_pos": ["EPCAM", "KRT8", "KRT18", "CLDN3", "KRT19"],
        "expr_neg": []
    },

    "sarcoma_bridge_expr": {
        "expr_pos": ["VIM", "FN1", "COL1A1", "COL1A2", "COL3A1", "COL6A1", "COL6A2",
                     "TAGLN", "ACTA2", "POSTN", "PDGFRA", "PDGFRB", "DCN"],
        "expr_neg": []
    },

    "mullerian_expr": {
        "expr_pos": ["PAX8", "WT1", "EPCAM", "KRT8", "KRT18", "KRT19",
                     "MUC16", "WFDC2", "MSLN", "CLDN3"],
        "expr_neg": []
    },
    "hormone_expr": {
        "expr_pos": ["ESR1", "PGR", "FOXA2", "KRT8", "EPCAM"],
        "expr_neg": []
    },

    "hema_shared_expr": {
        "expr_pos": ["CD34", "KIT", "FLT3", "RUNX1", "SPI1", "GATA2",
                     "IKZF1", "WAS", "HLA-DRA", "LYZ"],
        "expr_neg": []
    },
    "lymphoid_expr": {
        "expr_pos": ["CD3D", "CD3E", "CD79A", "MS4A1", "DNTT", "IL7R", "IKZF1"],
        "expr_neg": []
    },
    "myeloid_expr": {
        "expr_pos": ["LYZ", "MPO", "ELANE", "CSF1R", "FCGR3A", "SPI1", "CEBPA"],
        "expr_neg": []
    },
}

DRIVER_MUTS = {
    "lung_drivers": ["EGFR", "KRAS", "RB1", "TP53", "STK11", "KEAP1", "SMARCA4", "PIK3CA"],
    "squamous_drivers": ["TP53", "CDKN2A", "FAT1", "PIK3CA", "EGFR", "NOTCH1", "SOX2"],
    "sarcoma_related": ["TP53", "RB1", "ATRX", "SMARCB1", "SMARCA4", "NF1", "IDH1", "IDH2"],
    "mullerian_related": ["TP53", "PIK3CA", "PTEN", "ARID1A", "KRAS", "CTNNB1", "PPP2R1A"],
    "hema_related": ["FLT3", "NPM1", "DNMT3A", "IDH1", "IDH2", "RUNX1", "IKZF1", "TP53"],
}

TARGET_PAIRS = [
    ("Head and Neck", "Lung"),
    ("Bone", "Soft Tissue"),
    ("Ovary/Fallopian Tube", "Uterus"),
    ("Lymphoid", "Myeloid"),
]


# =========================================================
# 基础工具
# =========================================================
def fix_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def safe_name(x: str) -> str:
    x = str(x)
    x = re.sub(r"[\\/:*?\"<>|]+", "_", x)
    x = re.sub(r"\s+", "_", x)
    return x

def zscore_np(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    mu = np.nanmean(x, axis=0, keepdims=True)
    sd = np.nanstd(x, axis=0, keepdims=True)
    sd[sd < eps] = 1.0
    out = (x - mu) / sd
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out.astype(np.float32)

def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    if n == 0:
        return pvals
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = ranked * n / (np.arange(n) + 1.0)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    out = np.empty_like(q)
    out[order] = q
    return out

def get_feature_names(dataset):
    if hasattr(dataset, "feature_names") and dataset.feature_names is not None:
        return list(dataset.feature_names)
    if hasattr(dataset, "feat_names") and dataset.feat_names is not None:
        return list(dataset.feat_names)
    f = dataset.graph["node_feat"].shape[1]
    return [f"feat_{i}" for i in range(f)]

def get_model_ids(dataset):
    if hasattr(dataset, "model_ids") and dataset.model_ids is not None:
        return list(dataset.model_ids)
    n = dataset.graph["num_nodes"]
    return [f"sample_{i}" for i in range(n)]

def get_class_names(dataset):
    if hasattr(dataset, "class_names") and dataset.class_names is not None:
        return list(dataset.class_names)
    y = dataset.label.detach().cpu().numpy().reshape(-1)
    num_class = int(np.max(y)) + 1
    return [str(i) for i in range(num_class)]


# =========================================================
# 数据加载与对齐
# =========================================================
def normalize_args_for_cancer(args):
    args.dataset = "cancer"
    if not hasattr(args, "label_col"):
        args.label_col = "OncotreeLineage"
    return args

def load_dataset_features(args):
    args = normalize_args_for_cancer(args)
    print(f"[Info] Loading dataset via load_nc_dataset(...), dataset={args.dataset}")

    ds = load_nc_dataset(args)
    X = ds.graph["node_feat"].detach().cpu().numpy().astype(np.float32)
    y = ds.label.detach().cpu().numpy().reshape(-1)
    model_ids = get_model_ids(ds)
    class_names = get_class_names(ds)
    feature_names = get_feature_names(ds)

    lineage = [class_names[int(i)] for i in y]
    sample_df = pd.DataFrame({
        "ModelID": model_ids,
        "label_id": y,
        "cancer_type": lineage
    })
    return sample_df, X, feature_names

def load_existing_results(analysis_dir: str):
    sample_embedding_path = os.path.join(analysis_dir, "sample_embedding_table.csv")
    pair_summary_path = os.path.join(analysis_dir, "2_cross_cancer_neighbors", "cross_cancer_pair_summary.csv")
    pair_undir_path = os.path.join(analysis_dir, "2_cross_cancer_neighbors", "cross_cancer_neighbors_undirected.csv")

    if not os.path.exists(sample_embedding_path):
        raise FileNotFoundError(sample_embedding_path)
    if not os.path.exists(pair_summary_path):
        raise FileNotFoundError(pair_summary_path)
    if not os.path.exists(pair_undir_path):
        raise FileNotFoundError(pair_undir_path)

    sample_emb_df = pd.read_csv(sample_embedding_path)
    pair_summary_df = pd.read_csv(pair_summary_path)
    pair_undir_df = pd.read_csv(pair_undir_path)
    return sample_emb_df, pair_summary_df, pair_undir_df

def align_to_sample_embedding(sample_emb_df: pd.DataFrame,
                              sample_df_raw: pd.DataFrame,
                              X_raw: np.ndarray):
    raw_idx = {mid: i for i, mid in enumerate(sample_df_raw["ModelID"].tolist())}

    keep = sample_emb_df["ModelID"].isin(raw_idx.keys())
    sample_emb_df = sample_emb_df.loc[keep].copy().reset_index(drop=True)

    aligned_rows = [raw_idx[mid] for mid in sample_emb_df["ModelID"].tolist()]
    X = X_raw[aligned_rows]

    sample_df = sample_emb_df[["ModelID", "label_id", "cancer_type"]].copy()
    return sample_df, X


# =========================================================
# feature 选择与 panel 打分
# =========================================================
def build_feature_meta(feature_names):
    rows = []
    for f in feature_names:
        if "::" in f:
            mod, name = f.split("::", 1)
        else:
            mod, name = "unknown", f
        rows.append({"feature": f, "modality": mod, "name": name})
    return pd.DataFrame(rows)

def normalize_gene_name(s: str) -> str:
    s = str(s).upper().strip()
    s = re.sub(r"\s*\(.*?\)\s*$", "", s)   # 去掉末尾括号ID
    return s

def find_exact_gene_indices(feature_meta: pd.DataFrame, modality: str, genes):
    genes_u = {normalize_gene_name(g) for g in genes}
    out = []
    sub = feature_meta[feature_meta["modality"] == modality]
    for i, row in sub.iterrows():
        name_u = normalize_gene_name(row["name"])
        if name_u in genes_u:
            out.append(i)
    return out


def find_fusion_gene_indices(feature_meta: pd.DataFrame, genes):
    genes_u = [g.upper() for g in genes]
    out = []
    sub = feature_meta[feature_meta["modality"] == "fusion"]
    for i, row in sub.iterrows():
        name_u = str(row["name"]).upper()
        if any(g in name_u for g in genes_u):
            out.append(i)
    return out

def available_feature_report(feature_meta: pd.DataFrame, modality: str, genes):
    genes_u = [g.upper() for g in genes]
    sub = feature_meta[feature_meta["modality"] == modality]
    present = []
    if modality == "fusion":
        for g in genes_u:
            hit = any(g in str(x).upper() for x in sub["name"].tolist())
            if hit:
                present.append(g)
    else:
        name_map = {str(x).upper() for x in sub["name"].tolist()}
        present = [g for g in genes_u if g in name_map]
    return present

def panel_score_expr(X: np.ndarray, feature_meta: pd.DataFrame, pos_genes, neg_genes=None):
    neg_genes = neg_genes or []
    pos_idx = find_exact_gene_indices(feature_meta, "expr", pos_genes)
    neg_idx = find_exact_gene_indices(feature_meta, "expr", neg_genes)

    parts = []
    if len(pos_idx) > 0:
        parts.append(zscore_np(X[:, pos_idx]))
    if len(neg_idx) > 0:
        parts.append(-zscore_np(X[:, neg_idx]))

    if len(parts) == 0:
        return np.full(X.shape[0], np.nan, dtype=np.float32), []

    M = np.concatenate(parts, axis=1)
    score = np.nanmean(M, axis=1).astype(np.float32)
    used_features = [feature_meta.iloc[i]["feature"] for i in pos_idx + neg_idx]
    return score, used_features

def panel_score_cnv(X: np.ndarray, feature_meta: pd.DataFrame, genes):
    idx = find_exact_gene_indices(feature_meta, "cnv", genes)
    if len(idx) == 0:
        return np.full(X.shape[0], np.nan, dtype=np.float32), []
    score = np.nanmean(zscore_np(X[:, idx]), axis=1).astype(np.float32)
    used_features = [feature_meta.iloc[i]["feature"] for i in idx]
    return score, used_features

def panel_rate_binary(X: np.ndarray, feature_meta: pd.DataFrame, modality: str, genes):
    if modality == "fusion":
        idx = find_fusion_gene_indices(feature_meta, genes)
    else:
        idx = find_exact_gene_indices(feature_meta, modality, genes)

    if len(idx) == 0:
        return np.full(X.shape[0], np.nan, dtype=np.float32), []

    score = np.nanmean(X[:, idx], axis=1).astype(np.float32)
    used_features = [feature_meta.iloc[i]["feature"] for i in idx]
    return score, used_features

def add_panel_scores(df: pd.DataFrame, X: np.ndarray, feature_meta: pd.DataFrame, panel_dict):
    used = {}
    for panel_name, cfg in panel_dict.items():
        expr_pos = cfg.get("expr_pos", [])
        expr_neg = cfg.get("expr_neg", [])
        cnv_genes = cfg.get("cnv", [])
        mut_genes = cfg.get("mut", [])
        fusion_genes = cfg.get("fusion", [])

        if len(expr_pos) > 0 or len(expr_neg) > 0:
            s, u = panel_score_expr(X, feature_meta, expr_pos, expr_neg)
            df[panel_name] = s
            used[panel_name] = u
        elif len(cnv_genes) > 0:
            s, u = panel_score_cnv(X, feature_meta, cnv_genes)
            df[panel_name] = s
            used[panel_name] = u
        elif len(mut_genes) > 0:
            s, u = panel_rate_binary(X, feature_meta, "mut", mut_genes)
            df[panel_name] = s
            used[panel_name] = u
        elif len(fusion_genes) > 0:
            s, u = panel_rate_binary(X, feature_meta, "fusion", fusion_genes)
            df[panel_name] = s
            used[panel_name] = u
        else:
            df[panel_name] = np.nan
            used[panel_name] = []
    return df, used


# =========================================================
# 统计与绘图
# =========================================================
def compare_continuous_by_group(df: pd.DataFrame, group_col: str, value_cols, group_a, group_b):
    rows = []
    for col in value_cols:
        x = df.loc[df[group_col] == group_a, col].dropna().values
        y = df.loc[df[group_col] == group_b, col].dropna().values
        if len(x) < 2 or len(y) < 2:
            p = np.nan
            effect = np.nan
        else:
            try:
                _, p = ttest_ind(x, y, equal_var=False, nan_policy="omit")
            except Exception:
                p = np.nan
            vx = np.nanvar(x)
            vy = np.nanvar(y)
            pooled = np.sqrt((vx + vy) / 2.0 + 1e-8)
            effect = (np.nanmean(x) - np.nanmean(y)) / pooled

        rows.append({
            "feature": col,
            "group_a": group_a,
            "group_b": group_b,
            "mean_a": np.nanmean(x) if len(x) > 0 else np.nan,
            "mean_b": np.nanmean(y) if len(y) > 0 else np.nan,
            "effect_size": effect,
            "p_value": p
        })

    out = pd.DataFrame(rows)
    if len(out) > 0:
        out["q_value"] = bh_fdr(out["p_value"].fillna(1.0).values)
        out = out.sort_values(["q_value", "effect_size"], ascending=[True, False])
    return out

def compare_binary_gene_rates(df: pd.DataFrame, X: np.ndarray, feature_meta: pd.DataFrame,
                              group_col: str, group_a, group_b, genes, modality="mut"):
    rows = []
    for g in genes:
        if modality == "fusion":
            idx = find_fusion_gene_indices(feature_meta, [g])
        else:
            idx = find_exact_gene_indices(feature_meta, modality, [g])

        if len(idx) == 0:
            continue

        v = (X[:, idx].sum(axis=1) > 0).astype(int)

        a_mask = (df[group_col].values == group_a)
        b_mask = (df[group_col].values == group_b)

        a1 = int(v[a_mask].sum())
        a0 = int(a_mask.sum() - a1)
        b1 = int(v[b_mask].sum())
        b0 = int(b_mask.sum() - b1)

        try:
            _, p = fisher_exact([[a1, a0], [b1, b0]], alternative="two-sided")
        except Exception:
            p = np.nan

        lor = math.log2(((a1 + 0.5) * (b0 + 0.5)) / ((a0 + 0.5) * (b1 + 0.5)))

        rows.append({
            "gene": g,
            "modality": modality,
            "group_a": group_a,
            "group_b": group_b,
            "freq_a": a1 / max(int(a_mask.sum()), 1),
            "freq_b": b1 / max(int(b_mask.sum()), 1),
            "log2_odds_ratio": lor,
            "p_value": p
        })

    out = pd.DataFrame(rows)
    if len(out) > 0:
        out["q_value"] = bh_fdr(out["p_value"].fillna(1.0).values)
        out = out.sort_values(["q_value", "log2_odds_ratio"], ascending=[True, False])
    return out

def plot_boxplot(df: pd.DataFrame, value_col: str, group_col: str, title: str, save_path: str):
    groups = df[group_col].dropna().unique().tolist()
    groups = sorted(groups, key=lambda x: str(x))
    data = [df.loc[df[group_col] == g, value_col].dropna().values for g in groups]

    plt.figure(figsize=(6, 4))
    plt.boxplot(data, labels=[str(g) for g in groups], showfliers=True)
    plt.ylabel(value_col)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    plt.close()

def plot_grouped_panel_boxplots(df: pd.DataFrame, group_col: str, value_cols, out_dir: str, prefix: str):
    ensure_dir(out_dir)
    for c in value_cols:
        plot_boxplot(
            df=df,
            value_col=c,
            group_col=group_col,
            title=f"{prefix}: {c} by {group_col}",
            save_path=os.path.join(out_dir, f"{prefix}_{c}_boxplot.png")
        )

def plot_selected_feature_heatmap(
    X: np.ndarray,
    feature_meta: pd.DataFrame,
    df: pd.DataFrame,
    feature_specs,
    group_col: str,
    title: str,
    save_path: str
):
    cols = []
    labels = []

    for modality, gene in feature_specs:
        if modality == "fusion":
            idx = find_fusion_gene_indices(feature_meta, [gene])
        else:
            idx = find_exact_gene_indices(feature_meta, modality, [gene])

        if len(idx) == 0:
            continue

        i = idx[0]
        v = X[:, i].astype(np.float32).reshape(-1, 1)

        if modality in ("expr", "cnv"):
            v = zscore_np(v)

        cols.append(v)
        labels.append(f"{modality}::{gene}")

    if len(cols) == 0:
        return

    M = np.concatenate(cols, axis=1)
    order = np.argsort(df[group_col].astype(str).values)
    M = M[order]
    grp = df[group_col].astype(str).values[order]

    plt.figure(figsize=(max(8, 0.35 * len(labels)), 6))
    im = plt.imshow(M.T, aspect="auto")
    plt.yticks(range(len(labels)), labels, fontsize=8)
    plt.xticks([])
    plt.colorbar(im, fraction=0.03, pad=0.02)
    plt.title(title)

    # group 边界线
    change_pos = np.where(grp[:-1] != grp[1:])[0]
    for p in change_pos:
        plt.axvline(p + 0.5, color="white", linewidth=1)

    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    plt.close()

def compute_shared_bridge_genes(
    X: np.ndarray,
    feature_meta: pd.DataFrame,
    df: pd.DataFrame,
    lineage_col: str,
    bridge_col: str,
    lineage_a: str,
    lineage_b: str,
    top_n: int = 40
):
    expr_idx = feature_meta.index[feature_meta["modality"] == "expr"].tolist()
    if len(expr_idx) == 0:
        return pd.DataFrame(), pd.DataFrame()

    XA = X[(df[lineage_col] == lineage_a).values][:, expr_idx]
    XB = X[(df[lineage_col] == lineage_b).values][:, expr_idx]
    dA = df[df[lineage_col] == lineage_a].reset_index(drop=True)
    dB = df[df[lineage_col] == lineage_b].reset_index(drop=True)

    a_bridge = dA[bridge_col].values.astype(bool)
    b_bridge = dB[bridge_col].values.astype(bool)

    if a_bridge.sum() < 2 or (~a_bridge).sum() < 2 or b_bridge.sum() < 2 or (~b_bridge).sum() < 2:
        return pd.DataFrame(), pd.DataFrame()

    ZA = zscore_np(XA)
    ZB = zscore_np(XB)

    meanA_bridge = ZA[a_bridge].mean(axis=0)
    meanA_bg = ZA[~a_bridge].mean(axis=0)
    meanB_bridge = ZB[b_bridge].mean(axis=0)
    meanB_bg = ZB[~b_bridge].mean(axis=0)

    diffA = meanA_bridge - meanA_bg
    diffB = meanB_bridge - meanB_bg

    shared_up = np.minimum(diffA, diffB)
    shared_down = np.minimum(-diffA, -diffB)

    gene_names = feature_meta.iloc[expr_idx]["name"].values

    up_df = pd.DataFrame({
        "gene": gene_names,
        "diff_A": diffA,
        "diff_B": diffB,
        "shared_score": shared_up
    }).sort_values("shared_score", ascending=False).head(top_n)

    down_df = pd.DataFrame({
        "gene": gene_names,
        "diff_A": diffA,
        "diff_B": diffB,
        "shared_score": shared_down
    }).sort_values("shared_score", ascending=False).head(top_n)

    return up_df, down_df


# =========================================================
# 分析 1：Lung driver/state split
# =========================================================
def analyze_lung_driver_state_split(sample_df, X, feature_meta, analysis_dir, out_dir):
    lung_dir = os.path.join(analysis_dir, "1_intra_cancer_subtypes", "Lung")
    assign_path = os.path.join(lung_dir, "subtype_assignments.csv")
    if not os.path.exists(assign_path):
        print(f"[Warn] missing {assign_path}, skip lung analysis")
        return

    ensure_dir(out_dir)

    assign_df = pd.read_csv(assign_path)
    df = sample_df.merge(assign_df[["ModelID", "subtype_id"]], on="ModelID", how="inner").copy()

    idx_map = {mid: i for i, mid in enumerate(sample_df["ModelID"].tolist())}
    rows = [idx_map[mid] for mid in df["ModelID"].tolist()]
    X_sub = X[rows]

    panel_cfg = {
        "luad_expr_score": PANELS["lung_luad_expr"],
        "neuroendocrine_expr_score": PANELS["lung_neuroendocrine_expr"],
        "squamous_expr_score": PANELS["lung_squamous_expr"],
        "emt_expr_score": PANELS["lung_emt_expr"],
    }
    df, used = add_panel_scores(df, X_sub, feature_meta, panel_cfg)

    panel_cols = list(panel_cfg.keys())
    panel_stats = compare_continuous_by_group(df, "subtype_id", panel_cols, 0, 1)
    panel_stats.to_csv(os.path.join(out_dir, "lung_panel_stats.csv"), index=False, encoding="utf-8-sig")

    mut_stats = compare_binary_gene_rates(
        df=df,
        X=X_sub,
        feature_meta=feature_meta,
        group_col="subtype_id",
        group_a=0,
        group_b=1,
        genes=DRIVER_MUTS["lung_drivers"],
        modality="mut"
    )
    mut_stats.to_csv(os.path.join(out_dir, "lung_driver_mutation_stats.csv"), index=False, encoding="utf-8-sig")

    # 也把几个重要 fusion 单独统计
    fusion_candidates = ["KRT8", "KRT7", "LINC01123", "USP18", "SLC36A4"]
    fusion_stats = compare_binary_gene_rates(
        df=df,
        X=X_sub,
        feature_meta=feature_meta,
        group_col="subtype_id",
        group_a=0,
        group_b=1,
        genes=fusion_candidates,
        modality="fusion"
    )
    fusion_stats.to_csv(os.path.join(out_dir, "lung_fusion_stats.csv"), index=False, encoding="utf-8-sig")

    df.to_csv(os.path.join(out_dir, "lung_samples_with_scores.csv"), index=False, encoding="utf-8-sig")
    plot_grouped_panel_boxplots(df, "subtype_id", panel_cols, out_dir, "lung")

    heat_specs = [
        ("mut", "RB1"), ("mut", "EGFR"), ("mut", "KRAS"), ("mut", "TP53"), ("mut", "SMARCA4"),
        ("expr", "ASCL1"), ("expr", "INSM1"), ("expr", "CHGA"), ("expr", "SYP"),
        ("expr", "NKX2-1"), ("expr", "EPCAM"), ("expr", "KRT8"), ("expr", "KRT18"),
        ("expr", "TP63"), ("expr", "SOX2"), ("expr", "KRT5"), ("expr", "KRT14"),
        ("expr", "VIM"), ("expr", "SNAI2"), ("expr", "AXL"),
    ]
    plot_selected_feature_heatmap(
        X=X_sub,
        feature_meta=feature_meta,
        df=df,
        feature_specs=heat_specs,
        group_col="subtype_id",
        title="Lung driver/state split heatmap",
        save_path=os.path.join(out_dir, "lung_driver_state_heatmap.png")
    )

    summary = {
        "n_samples": int(len(df)),
        "cluster_sizes": df["subtype_id"].value_counts().sort_index().to_dict(),
        "used_features": used
    }
    with open(os.path.join(out_dir, "lung_analysis_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("[Done] Lung driver/state split analysis saved.")


# =========================================================
# 通用 pair 分析
# =========================================================
def get_pair_edge_subset(pair_undir_df: pd.DataFrame, a: str, b: str):
    a0, b0 = sorted([a, b])
    sub = pair_undir_df[
        (pair_undir_df["cancer_pair_a"] == a0) &
        (pair_undir_df["cancer_pair_b"] == b0)
    ].copy()
    return sub

def mark_bridge_members(sample_df: pd.DataFrame, pair_edges: pd.DataFrame):
    bridge_ids = set(pair_edges["src_model"].astype(str).tolist()) | set(pair_edges["nbr_model"].astype(str).tolist())
    out = sample_df.copy()
    out["bridge_member"] = out["ModelID"].astype(str).isin(bridge_ids).astype(int)
    return out

def analyze_pair_shared_state(
    pair_name: str,
    lineage_a: str,
    lineage_b: str,
    sample_df: pd.DataFrame,
    X: np.ndarray,
    feature_meta: pd.DataFrame,
    pair_undir_df: pd.DataFrame,
    out_dir: str,
    panel_cfg: dict,
    driver_genes=None,
    heat_specs=None
):
    ensure_dir(out_dir)

    pair_edges = get_pair_edge_subset(pair_undir_df, lineage_a, lineage_b)
    if len(pair_edges) == 0:
        print(f"[Warn] no edges found for pair {lineage_a} - {lineage_b}")
        return

    pair_edges.to_csv(os.path.join(out_dir, "pair_edges.csv"), index=False, encoding="utf-8-sig")

    pair_df = sample_df[sample_df["cancer_type"].isin([lineage_a, lineage_b])].copy().reset_index(drop=True)
    pair_df = mark_bridge_members(pair_df, pair_edges)

    idx_map = {mid: i for i, mid in enumerate(sample_df["ModelID"].tolist())}
    rows = [idx_map[mid] for mid in pair_df["ModelID"].tolist()]
    X_sub = X[rows]

    pair_df, used = add_panel_scores(pair_df, X_sub, feature_meta, panel_cfg)
    pair_df.to_csv(os.path.join(out_dir, "pair_samples_with_scores.csv"), index=False, encoding="utf-8-sig")

    panel_cols = list(panel_cfg.keys())

    # 1) overall bridge vs non-bridge
    overall_stats = compare_continuous_by_group(pair_df, "bridge_member", panel_cols, 1, 0)
    overall_stats.to_csv(os.path.join(out_dir, "pair_panel_stats_bridge_vs_nonbridge.csv"), index=False, encoding="utf-8-sig")

    # 2) within-lineage bridge vs non-bridge
    within_rows = []
    for lineage in [lineage_a, lineage_b]:
        tmp = pair_df[pair_df["cancer_type"] == lineage].copy()
        if tmp["bridge_member"].sum() >= 2 and (len(tmp) - tmp["bridge_member"].sum()) >= 2:
            st = compare_continuous_by_group(tmp, "bridge_member", panel_cols, 1, 0)
            st["lineage"] = lineage
            within_rows.append(st)
    if len(within_rows) > 0:
        within_df = pd.concat(within_rows, axis=0, ignore_index=True)
        within_df.to_csv(os.path.join(out_dir, "pair_panel_stats_within_lineage.csv"), index=False, encoding="utf-8-sig")

    # 3) mutation rates in bridge members, overall
    if driver_genes is not None and len(driver_genes) > 0:
        mut_stats = compare_binary_gene_rates(
            df=pair_df,
            X=X_sub,
            feature_meta=feature_meta,
            group_col="bridge_member",
            group_a=1,
            group_b=0,
            genes=driver_genes,
            modality="mut"
        )
        mut_stats.to_csv(os.path.join(out_dir, "pair_driver_mutation_stats.csv"), index=False, encoding="utf-8-sig")

    plot_grouped_panel_boxplots(pair_df, "bridge_member", panel_cols, out_dir, safe_name(pair_name))

    # 4) shared bridge genes
    up_df, down_df = compute_shared_bridge_genes(
        X=X_sub,
        feature_meta=feature_meta,
        df=pair_df,
        lineage_col="cancer_type",
        bridge_col="bridge_member",
        lineage_a=lineage_a,
        lineage_b=lineage_b,
        top_n=40
    )
    if len(up_df) > 0:
        up_df.to_csv(os.path.join(out_dir, "top_shared_up_expr_genes.csv"), index=False, encoding="utf-8-sig")
    if len(down_df) > 0:
        down_df.to_csv(os.path.join(out_dir, "top_shared_down_expr_genes.csv"), index=False, encoding="utf-8-sig")

    if heat_specs is not None and len(heat_specs) > 0:
        plot_selected_feature_heatmap(
            X=X_sub,
            feature_meta=feature_meta,
            df=pair_df,
            feature_specs=heat_specs,
            group_col="bridge_member",
            title=f"{pair_name} heatmap (bridge vs non-bridge)",
            save_path=os.path.join(out_dir, f"{safe_name(pair_name)}_heatmap.png")
        )

    summary = {
        "pair_name": pair_name,
        "lineage_a": lineage_a,
        "lineage_b": lineage_b,
        "n_edges": int(len(pair_edges)),
        "n_samples_a": int((pair_df["cancer_type"] == lineage_a).sum()),
        "n_samples_b": int((pair_df["cancer_type"] == lineage_b).sum()),
        "bridge_members_total": int(pair_df["bridge_member"].sum()),
        "bridge_members_by_lineage": pair_df.groupby("cancer_type")["bridge_member"].sum().to_dict(),
        "used_features": used
    }
    with open(os.path.join(out_dir, "pair_analysis_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[Done] {pair_name} analysis saved.")


# =========================================================
# main
# =========================================================
def main():
    parser = argparse.ArgumentParser("Targeted storyline analyses on cancer embedding results")
    parser_add_main_args(parser)

    parser.add_argument("--analysis_dir", type=str, default="results/cancer/embedding_analysis")
    parser.add_argument("--out_dir", type=str, default="results/cancer/targeted_storylines")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    args = normalize_args_for_cancer(args)
    fix_seed(args.seed)
    ensure_dir(args.out_dir)

    print("[Info] analysis_dir =", args.analysis_dir)
    print("[Info] out_dir      =", args.out_dir)

    # 1) 原始数据
    sample_df_raw, X_raw, feature_names = load_dataset_features(args)
    feature_meta = build_feature_meta(feature_names)

    # 2) 已有 embedding 结果
    sample_emb_df, pair_summary_df, pair_undir_df = load_existing_results(args.analysis_dir)

    # 3) 对齐到 embedding sample table
    sample_df, X = align_to_sample_embedding(sample_emb_df, sample_df_raw, X_raw)
    print("[Info] aligned samples =", len(sample_df))
    print("[Info] X shape =", X.shape)

    # 保存 pair summary 副本
    pair_summary_df.to_csv(
        os.path.join(args.out_dir, "cross_cancer_pair_summary_copy.csv"),
        index=False, encoding="utf-8-sig"
    )

    # -----------------------------------------------------
    # 1. Lung
    # -----------------------------------------------------
    analyze_lung_driver_state_split(
        sample_df=sample_df,
        X=X,
        feature_meta=feature_meta,
        analysis_dir=args.analysis_dir,
        out_dir=os.path.join(args.out_dir, "1_lung_driver_state_split")
    )

    # -----------------------------------------------------
    # 2. Head and Neck – Lung
    # -----------------------------------------------------
    hn_lung_panels = {
        "squamous_expr_score": PANELS["hn_lung_squamous_expr"],
        "epithelial_expr_score": PANELS["hn_lung_epithelial_expr"],
        "emt_expr_score": PANELS["lung_emt_expr"],
    }
    hn_lung_heat = [
        ("expr", "TP63"), ("expr", "SOX2"), ("expr", "KRT5"), ("expr", "KRT14"),
        ("expr", "DSG3"), ("expr", "EGFR"), ("expr", "SLC2A1"),
        ("expr", "EPCAM"), ("expr", "KRT8"), ("expr", "KRT18"),
        ("mut", "TP53"), ("mut", "CDKN2A"), ("mut", "FAT1"), ("mut", "PIK3CA")
    ]
    analyze_pair_shared_state(
        pair_name="Head and Neck–Lung squamous shared program",
        lineage_a="Head and Neck",
        lineage_b="Lung",
        sample_df=sample_df,
        X=X,
        feature_meta=feature_meta,
        pair_undir_df=pair_undir_df,
        out_dir=os.path.join(args.out_dir, "2_headneck_lung_squamous_shared_program"),
        panel_cfg=hn_lung_panels,
        driver_genes=DRIVER_MUTS["squamous_drivers"],
        heat_specs=hn_lung_heat
    )

    # -----------------------------------------------------
    # 3. Bone – Soft Tissue
    # -----------------------------------------------------
    sarcoma_panels = {
        "sarcoma_bridge_expr_score": PANELS["sarcoma_bridge_expr"],
    }
    sarcoma_heat = [
        ("expr", "VIM"), ("expr", "FN1"), ("expr", "COL1A1"), ("expr", "COL1A2"),
        ("expr", "COL3A1"), ("expr", "COL6A1"), ("expr", "COL6A2"),
        ("expr", "TAGLN"), ("expr", "ACTA2"), ("expr", "POSTN"),
        ("expr", "PDGFRA"), ("expr", "PDGFRB"),
        ("mut", "TP53"), ("mut", "RB1"), ("mut", "ATRX"), ("mut", "SMARCB1")
    ]
    analyze_pair_shared_state(
        pair_name="Bone–Soft Tissue sarcoma bridge",
        lineage_a="Bone",
        lineage_b="Soft Tissue",
        sample_df=sample_df,
        X=X,
        feature_meta=feature_meta,
        pair_undir_df=pair_undir_df,
        out_dir=os.path.join(args.out_dir, "3_bone_softtissue_sarcoma_bridge"),
        panel_cfg=sarcoma_panels,
        driver_genes=DRIVER_MUTS["sarcoma_related"],
        heat_specs=sarcoma_heat
    )

    # -----------------------------------------------------
    # 4. Ovary – Uterus
    # -----------------------------------------------------
    ov_ut_panels = {
        "mullerian_expr_score": PANELS["mullerian_expr"],
        "hormone_expr_score": PANELS["hormone_expr"],
    }
    ov_ut_heat = [
        ("expr", "PAX8"), ("expr", "WT1"), ("expr", "MUC16"), ("expr", "WFDC2"),
        ("expr", "MSLN"), ("expr", "EPCAM"), ("expr", "KRT8"), ("expr", "KRT18"),
        ("expr", "CLDN3"), ("expr", "ESR1"), ("expr", "PGR"),
        ("mut", "TP53"), ("mut", "PIK3CA"), ("mut", "PTEN"), ("mut", "ARID1A"),
        ("mut", "KRAS"), ("mut", "CTNNB1")
    ]
    analyze_pair_shared_state(
        pair_name="Ovary/Fallopian Tube–Uterus shared Müllerian state",
        lineage_a="Ovary/Fallopian Tube",
        lineage_b="Uterus",
        sample_df=sample_df,
        X=X,
        feature_meta=feature_meta,
        pair_undir_df=pair_undir_df,
        out_dir=os.path.join(args.out_dir, "4_ovary_uterus_shared_mullerian_state"),
        panel_cfg=ov_ut_panels,
        driver_genes=DRIVER_MUTS["mullerian_related"],
        heat_specs=ov_ut_heat
    )

    # -----------------------------------------------------
    # 5. Lymphoid – Myeloid
    # -----------------------------------------------------
    hema_panels = {
        "hema_shared_expr_score": PANELS["hema_shared_expr"],
        "lymphoid_expr_score": PANELS["lymphoid_expr"],
        "myeloid_expr_score": PANELS["myeloid_expr"],
    }
    hema_heat = [
        ("expr", "CD34"), ("expr", "KIT"), ("expr", "FLT3"), ("expr", "RUNX1"),
        ("expr", "SPI1"), ("expr", "GATA2"), ("expr", "IKZF1"), ("expr", "WAS"),
        ("expr", "CD3D"), ("expr", "CD79A"), ("expr", "MS4A1"),
        ("expr", "LYZ"), ("expr", "MPO"), ("expr", "ELANE"), ("expr", "CSF1R"),
        ("mut", "FLT3"), ("mut", "NPM1"), ("mut", "DNMT3A"), ("mut", "RUNX1"), ("mut", "IKZF1")
    ]
    analyze_pair_shared_state(
        pair_name="Lymphoid–Myeloid shared hematopoietic continuum state",
        lineage_a="Lymphoid",
        lineage_b="Myeloid",
        sample_df=sample_df,
        X=X,
        feature_meta=feature_meta,
        pair_undir_df=pair_undir_df,
        out_dir=os.path.join(args.out_dir, "5_lymphoid_myeloid_shared_state"),
        panel_cfg=hema_panels,
        driver_genes=DRIVER_MUTS["hema_related"],
        heat_specs=hema_heat
    )

    print("\n==================== 定向故事线分析完成 ====================")
    print("输出目录：", os.path.abspath(args.out_dir))
    print("1) Lung：1_lung_driver_state_split/")
    print("2) Head and Neck–Lung：2_headneck_lung_squamous_shared_program/")
    print("3) Bone–Soft Tissue：3_bone_softtissue_sarcoma_bridge/")
    print("4) Ovary–Uterus：4_ovary_uterus_shared_mullerian_state/")
    print("5) Lymphoid–Myeloid：5_lymphoid_myeloid_shared_state/")
    print("============================================================\n")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
