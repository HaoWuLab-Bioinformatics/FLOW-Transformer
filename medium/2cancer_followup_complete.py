# -*- coding: utf-8 -*-
"""
高级后续分析（PyCharm 直接运行版）

目标：
1) 对 bridge vs non-bridge 做严格 DE + FDR + pathway enrichment
2) 训练 bridge-membership classifier
3) 对 Lung / Lymphoid 做 trajectory + neighborhood 分析
4) 导出 strongest storylines 的 external validation signature，并在提供外部队列时执行验证
5) 打通 lung dependency 与状态
6) 补做高价值未深挖 pairs 的系统分析

说明：
- 本文件适合放在项目根目录，和 dataset.py / parse.py / 1生物学分析完整.py 同目录。
- 默认优先复用已有：
    results/cancer/FLOW_Transformer_embedding_analysis
    results/cancer/deep_dive_storylines_merged
    results/cancer/lung_followup_merged
- 外部验证需要你自己提供外部队列；没有文件时，本脚本会先导出 discovery signature 和模板配置，不会报错。
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("MKL_SERVICE_FORCE_INTEL", "1")

import json
import math
import warnings
import argparse
import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Iterable

import numpy as np
import pandas as pd

from scipy.stats import ttest_ind, fisher_exact, pearsonr, spearmanr, hypergeom
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =========================================================
# 固定路径配置
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
BIO_SCRIPT = BASE_DIR / "1生物学分析完整.py"

RESULTS_ROOT = Path(
    "/home/user012/experments/Desktop/pythonProjectexperments/FLOW-Transformer/medium/results/cancer"
)
ANALYSIS_DIR = RESULTS_ROOT / "FLOW_Transformer_embedding_analysis"
DEEP_DIVE_DIR = RESULTS_ROOT / "deep_dive_storylines_merged"
LUNG_FOLLOWUP_DIR = RESULTS_ROOT / "lung_followup_merged"
ADVANCED_OUT_DIR = RESULTS_ROOT / "advanced_followup_tasks"
DEPMAP_DIR = Path("/mnt/mnt1/mzy/data/zijian/DepMap_cancer")

# 数据集参数
DATASET = "cancer"
LABEL_COL = "OncotreeLineage"

# 运行开关
RUN_BRIDGE_DE = True
RUN_BRIDGE_CLASSIFIER = True
RUN_TRAJECTORY = True
RUN_EXTERNAL_VALIDATION = True
RUN_LUNG_DEPENDENCY_STATE = True
RUN_EXTRA_PAIRS = True
AUTO_SKIP_EXISTING = True

# 统计参数
BRIDGE_DE_Q = 0.10
BRIDGE_DE_EFFECT = 0.50
MIN_BRIDGE = 6
MIN_NONBRIDGE = 6
MAX_CLASSIFIER_FEATURES = 2000
CLASSIFIER_N_SPLITS = 5
CLASSIFIER_N_REPEATS = 5

# 近邻 / trajectory
TRAJ_K = 12
LYMPHOID_MY_EVAL_K = 10

# 外部验证：没有文件时会只导出 signature 和模板
EXTERNAL_VALIDATION_CONFIG = {
    "Head_and_Neck__Skin": {
        "expression_file": None,
        "meta_file": None,
        "sample_id_col": "sample_id",
        "lineage_col": None,
        "bridge_label_col": None,
        "restrict_lineages": ["Head and Neck", "Skin"],
    },
    "Ovary_Fallopian_Tube__Pancreas": {
        "expression_file": None,
        "meta_file": None,
        "sample_id_col": "sample_id",
        "lineage_col": None,
        "bridge_label_col": None,
        "restrict_lineages": ["Ovary/Fallopian Tube", "Pancreas"],
    },
    "Ovary_Fallopian_Tube__Uterus": {
        "expression_file": None,
        "meta_file": None,
        "sample_id_col": "sample_id",
        "lineage_col": None,
        "bridge_label_col": None,
        "restrict_lineages": ["Ovary/Fallopian Tube", "Uterus"],
    },
    "Lymphoid__Myeloid": {
        "expression_file": None,
        "meta_file": None,
        "sample_id_col": "sample_id",
        "lineage_col": None,
        "bridge_label_col": None,
        "restrict_lineages": ["Lymphoid", "Myeloid"],
    },
}

# 要优先补做的高价值 pair
EXTRA_PAIRS: List[Tuple[str, str]] = [
    ("Bladder/Urinary Tract", "Head and Neck"),
    ("Esophagus/Stomach", "Head and Neck"),
    ("Biliary Tract", "Bowel"),
    ("Eye", "Lung"),
    ("Peripheral Nervous System", "Soft Tissue"),
]

# strongest four storylines
STRONGEST_FOUR: List[Tuple[str, str]] = [
    ("Head and Neck", "Skin"),
    ("Ovary/Fallopian Tube", "Pancreas"),
    ("Ovary/Fallopian Tube", "Uterus"),
    ("Lymphoid", "Myeloid"),
]

LUNG_CANDIDATE_GENES = ["BCAP31", "RFK", "C17ORF50", "SUCO", "HAX1", "GTF3C3", "TSKU"]

BUILTIN_GENE_SETS: Dict[str, List[str]] = {
    "EMT": ["VIM", "ZEB1", "ZEB2", "SNAI1", "SNAI2", "TWIST1", "AXL", "COL1A1", "COL1A2", "COL3A1", "FN1", "POSTN"],
    "Interferon": ["STAT1", "IRF1", "IRF7", "CXCL10", "CXCL11", "IFI6", "IFI27", "IFIT1", "IFIT2", "ISG15", "MX1", "OAS1", "OAS2"],
    "Cell_Cycle": ["MKI67", "TOP2A", "PCNA", "CDC20", "UBE2C", "CCNB1", "CDK1", "AURKA", "AURKB", "BUB1"],
    "YAP_TAZ": ["YAP1", "WWTR1", "CTGF", "CYR61", "AMOTL2", "ANKRD1", "AXL", "TGFB2", "TEAD1", "TEAD4", "CCN1", "TNFRSF12A"],
    "Neuroendocrine": ["ASCL1", "INSM1", "CHGA", "SYP", "DLL3", "NEUROD1", "NCAM1", "ENO2"],
    "Squamous": ["TP63", "SOX2", "KRT5", "KRT14", "KRT17", "DSG3", "EPCAM", "EGFR", "SLC2A1"],
    "Epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19", "CLDN3", "CLDN4", "MUC1", "CDH1"],
    "Mullerian": ["PAX8", "WT1", "MUC16", "WFDC2", "MSLN", "CLDN3", "CLDN4", "KRT8", "KRT18", "KRT19"],
    "Pancreatobiliary": ["KRT19", "MUC1", "SOX9", "S100P", "KRT8", "KRT18", "CLDN4", "MSLN"],
    "Secretory_Epithelial": ["MUC1", "MUC16", "KRT8", "KRT18", "KRT19", "EPCAM", "CLDN3", "CLDN4", "MSLN"],
    "Hematopoietic_Shared": ["CD34", "KIT", "FLT3", "RUNX1", "SPI1", "GATA2", "IKZF1", "WAS", "HLA-DRA", "LYZ"],
    "Lymphoid": ["CD3D", "CD3E", "CD79A", "MS4A1", "DNTT", "IL7R", "IKZF1", "PAX5"],
    "Myeloid": ["LYZ", "MPO", "ELANE", "CSF1R", "FCGR3A", "SPI1", "CEBPA", "MNDA"],
    "Sarcoma_Mesenchymal": ["VIM", "FN1", "COL1A1", "COL1A2", "COL3A1", "COL6A1", "COL6A2", "POSTN", "DCN", "TAGLN", "ACTA2"],
    "Apoptosis_Stress": ["BAX", "BBC3", "BCL2L11", "DDIT3", "ATF3", "JUN", "FOS", "GADD45A"],
    "DNA_Repair": ["BRCA1", "BRCA2", "RAD51", "CHEK1", "CHEK2", "FANCD2", "PARP1", "BARD1", "XRCC1"],
}


# =========================================================
# 工具
# =========================================================
def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)




import json
import math
from pathlib import Path
import numpy as np
import pandas as pd


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    if isinstance(obj, np.integer):
        return int(obj)

    if isinstance(obj, np.floating):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val

    if isinstance(obj, np.bool_):
        return bool(obj)

    if isinstance(obj, pd.Series):
        return {str(k): to_jsonable(v) for k, v in obj.to_dict().items()}

    if isinstance(obj, pd.DataFrame):
        return [
            {str(k): to_jsonable(v) for k, v in row.items()}
            for row in obj.to_dict(orient="records")
        ]

    if isinstance(obj, Path):
        return str(obj)

    if obj is None or isinstance(obj, (str, int, float, bool)):
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return None
        return obj

    try:
        if pd.isna(obj):
            return None
    except Exception:
        pass

    return str(obj)


def json_dump_safe(obj, fp, **kwargs):
    return json.dump(to_jsonable(obj), fp, **kwargs)

def safe_name(x: str) -> str:
    x = str(x)
    for a, b in [("/", "_"), ("\\", "_"), (":", "_"), (" ", "_"), ("|", "_")]:
        x = x.replace(a, b)
    return x


def normalize_gene_name(s: str) -> str:
    s = str(s).upper().strip()
    if "(" in s:
        s = s.split("(", 1)[0].strip()
    return s


def infer_modality(feature_name: str) -> str:
    if "::" in feature_name:
        return feature_name.split("::", 1)[0]
    return "unknown"


def infer_feature_name(feature_name: str) -> str:
    if "::" in feature_name:
        return feature_name.split("::", 1)[1]
    return feature_name


def bh_fdr(pvals: Iterable[float]) -> np.ndarray:
    pvals = np.asarray(list(pvals), dtype=float)
    if len(pvals) == 0:
        return pvals
    order = np.argsort(pvals)
    ranked = pvals[order]
    n = len(ranked)
    q = ranked * n / (np.arange(n) + 1.0)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    out = np.empty_like(q)
    out[order] = q
    return out


def zscore_np(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    mu = np.nanmean(x, axis=0, keepdims=True)
    sd = np.nanstd(x, axis=0, keepdims=True)
    sd[sd < eps] = 1.0
    out = (x - mu) / sd
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def rank_pct(x: np.ndarray) -> np.ndarray:
    s = pd.Series(x).rank(method="average", pct=True)
    return s.values.astype(float)


def try_pearson(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return np.nan, 1.0
    try:
        r, p = pearsonr(x[mask], y[mask])
        return float(r), float(p)
    except Exception:
        return np.nan, 1.0


def try_spearman(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return np.nan, 1.0
    try:
        r, p = spearmanr(x[mask], y[mask])
        return float(r), float(p)
    except Exception:
        return np.nan, 1.0


def plot_scatter(x: np.ndarray, y: np.ndarray, c: np.ndarray, title: str, save_path: str, colorbar_label: str = "score") -> None:
    plt.figure(figsize=(6, 5))
    sc = plt.scatter(x, y, c=c, s=24, alpha=0.85)
    plt.colorbar(sc, label=colorbar_label)
    plt.title(title)
    plt.xlabel("coord1")
    plt.ylabel("coord2")
    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    plt.close()


def plot_barh(df: pd.DataFrame, label_col: str, value_col: str, title: str, save_path: str, top_n: int = 20) -> None:
    if df.empty:
        return
    tmp = df.head(top_n).copy().iloc[::-1]
    plt.figure(figsize=(10, max(4.5, 0.3 * len(tmp))))
    plt.barh(range(len(tmp)), tmp[value_col].values)
    plt.yticks(range(len(tmp)), tmp[label_col].astype(str).values, fontsize=8)
    plt.title(title)
    plt.xlabel(value_col)
    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    plt.close()


def load_py_module(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"无法导入: {file_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_module_from_code(module_name: str, code_string: str, pseudo_file: str):
    import types
    mod = types.ModuleType(module_name)
    mod.__file__ = pseudo_file
    mod.__dict__["__name__"] = module_name
    exec(compile(code_string, pseudo_file, "exec"), mod.__dict__)
    return mod


def mark_done(out_dir: Path, name: str, payload: Optional[dict] = None) -> None:
    ensure_dir(out_dir)
    obj = {"done": True, "stage": name}
    if payload:
        obj.update(payload)
    with open(out_dir / f"_done_{name}.json", "w", encoding="utf-8") as f:
        json_dump_safe(obj, f, ensure_ascii=False, indent=2)


def has_any_files(path: Path) -> bool:
    return path.exists() and any(not p.name.startswith(".") for p in path.iterdir())


# =========================================================
# 数据加载
# =========================================================
@dataclass
class LoadedData:
    sample_df: pd.DataFrame
    X: np.ndarray
    emb: np.ndarray
    feature_meta: pd.DataFrame
    pair_summary: pd.DataFrame
    pair_edges: pd.DataFrame
    all_neighbors: pd.DataFrame


def get_feature_names(ds) -> List[str]:
    if hasattr(ds, "feature_names") and ds.feature_names is not None:
        return list(ds.feature_names)
    if hasattr(ds, "feat_names") and ds.feat_names is not None:
        return list(ds.feat_names)
    f = ds.graph["node_feat"].shape[1]
    return [f"feat_{i}" for i in range(f)]


def get_model_ids(ds) -> List[str]:
    if hasattr(ds, "model_ids") and ds.model_ids is not None:
        return list(ds.model_ids)
    return [f"sample_{i}" for i in range(int(ds.graph["num_nodes"]))]


def get_class_names(ds) -> List[str]:
    if hasattr(ds, "class_names") and ds.class_names is not None:
        return list(ds.class_names)
    y = ds.label.detach().cpu().numpy().reshape(-1)
    k = int(np.max(y)) + 1
    return [str(i) for i in range(k)]


def build_parser_defaults():
    from parse import parser_add_main_args
    parser = argparse.ArgumentParser()
    parser_add_main_args(parser)
    args = parser.parse_args([])
    args.dataset = DATASET
    args.label_col = LABEL_COL
    return args


def load_raw_dataset() -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    from dataset import load_nc_dataset

    args = build_parser_defaults()
    ds = load_nc_dataset(args)
    X = ds.graph["node_feat"].detach().cpu().numpy().astype(np.float32)
    y = ds.label.detach().cpu().numpy().reshape(-1)
    model_ids = get_model_ids(ds)
    class_names = get_class_names(ds)
    cancer_types = [class_names[int(v)] for v in y]
    feature_names = get_feature_names(ds)

    sample_df = pd.DataFrame({
        "ModelID": model_ids,
        "label_id": y,
        "cancer_type": cancer_types,
    })
    feature_meta = pd.DataFrame({
        "feature": feature_names,
        "modality": [infer_modality(f) for f in feature_names],
        "name": [infer_feature_name(f) for f in feature_names],
    })
    feature_meta["feature_type"] = np.where(
        feature_meta["modality"].isin(["mut", "fusion", "subtype"]),
        "binary",
        np.where(feature_meta["modality"].isin(["expr", "cnv"]), "continuous", "continuous")
    )
    # 对 unknown 再做一次二值检查
    unk = feature_meta["modality"].eq("unknown")
    if unk.any():
        vals = X[:, unk.values]
        for j, idx in enumerate(np.where(unk.values)[0]):
            u = np.unique(vals[:, j][np.isfinite(vals[:, j])])
            if len(u) == 0 or np.isin(u, [0.0, 1.0]).all():
                feature_meta.loc[idx, "feature_type"] = "binary"
            else:
                feature_meta.loc[idx, "feature_type"] = "continuous"
    return sample_df, X, feature_meta


def load_existing_results() -> LoadedData:
    sample_df_raw, X_raw, feature_meta = load_raw_dataset()

    sample_emb = pd.read_csv(ANALYSIS_DIR / "sample_embedding_table.csv")
    emb_cols = [c for c in sample_emb.columns if c.startswith("emb_dim_")]
    emb = sample_emb[emb_cols].values.astype(np.float32)

    raw_idx = {m: i for i, m in enumerate(sample_df_raw["ModelID"].tolist())}
    keep = sample_emb["ModelID"].isin(raw_idx.keys())
    sample_emb = sample_emb.loc[keep].reset_index(drop=True)
    aligned_rows = [raw_idx[m] for m in sample_emb["ModelID"].tolist()]
    X = X_raw[aligned_rows]
    sample_df = sample_emb[["ModelID", "label_id", "cancer_type"]].copy()

    pair_summary = pd.read_csv(ANALYSIS_DIR / "2_cross_cancer_neighbors" / "cross_cancer_pair_summary.csv")
    pair_edges = pd.read_csv(ANALYSIS_DIR / "2_cross_cancer_neighbors" / "cross_cancer_neighbors_undirected.csv")
    all_neighbors = pd.read_csv(ANALYSIS_DIR / "2_cross_cancer_neighbors" / "all_neighbors_directed.csv")

    return LoadedData(
        sample_df=sample_df,
        X=X,
        emb=emb,
        feature_meta=feature_meta,
        pair_summary=pair_summary,
        pair_edges=pair_edges,
        all_neighbors=all_neighbors,
    )


# =========================================================
# pair / bridge 构造
# =========================================================
def pair_key(a: str, b: str) -> Tuple[str, str]:
    return tuple(sorted([a, b]))


def get_pair_edges(pair_edges_df: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    x, y = pair_key(a, b)
    m = (pair_edges_df["cancer_pair_a"] == x) & (pair_edges_df["cancer_pair_b"] == y)
    return pair_edges_df.loc[m].copy().reset_index(drop=True)


def build_pair_sample_table(data: LoadedData, a: str, b: str) -> pd.DataFrame:
    pair_edge_df = get_pair_edges(data.pair_edges, a, b)
    bridge_members = set(pair_edge_df["src_model"].astype(str).tolist()) | set(pair_edge_df["nbr_model"].astype(str).tolist())
    m = data.sample_df["cancer_type"].isin([a, b]).values
    df = data.sample_df.loc[m].copy().reset_index(drop=True)
    df["bridge_member"] = df["ModelID"].astype(str).isin(bridge_members).astype(int)
    return df


def get_pair_summary_row(pair_summary_df: pd.DataFrame, a: str, b: str) -> pd.Series:
    x, y = pair_key(a, b)
    m = (pair_summary_df["cancer_pair_a"] == x) & (pair_summary_df["cancer_pair_b"] == y)
    tmp = pair_summary_df.loc[m]
    if tmp.empty:
        return pd.Series(dtype=object)
    return tmp.iloc[0]


# =========================================================
# 严格 DE / enrichment
# =========================================================
def vectorized_continuous_de(X_sub: np.ndarray, y: np.ndarray, feature_meta_sub: pd.DataFrame) -> pd.DataFrame:
    g1 = y == 1
    g0 = y == 0
    X1 = X_sub[g1]
    X0 = X_sub[g0]
    n1, n0 = X1.shape[0], X0.shape[0]
    mean1 = np.nanmean(X1, axis=0)
    mean0 = np.nanmean(X0, axis=0)
    var1 = np.nanvar(X1, axis=0)
    var0 = np.nanvar(X0, axis=0)
    try:
        _, p = ttest_ind(X1, X0, axis=0, equal_var=False, nan_policy="omit")
    except Exception:
        p = np.ones(X_sub.shape[1], dtype=float)
        for j in range(X_sub.shape[1]):
            try:
                _, pj = ttest_ind(X1[:, j], X0[:, j], equal_var=False, nan_policy="omit")
                p[j] = pj
            except Exception:
                p[j] = 1.0
    pooled = np.sqrt((var1 + var0) / 2.0 + 1e-8)
    effect = (mean1 - mean0) / pooled
    out = feature_meta_sub.copy().reset_index(drop=True)
    out["n_bridge"] = int(n1)
    out["n_nonbridge"] = int(n0)
    out["mean_bridge"] = mean1
    out["mean_nonbridge"] = mean0
    out["effect_size"] = effect
    out["p_value"] = p
    out["q_value"] = bh_fdr(p)
    out["abs_score"] = np.abs(effect)
    out["freq_bridge"] = np.nan
    out["freq_nonbridge"] = np.nan
    out["log2_odds_ratio"] = np.nan
    return out


def binary_de(X_sub: np.ndarray, y: np.ndarray, feature_meta_sub: pd.DataFrame) -> pd.DataFrame:
    g1 = y == 1
    g0 = y == 0
    n1 = int(g1.sum())
    n0 = int(g0.sum())
    rows = []
    for j in range(X_sub.shape[1]):
        x = X_sub[:, j]
        a = int(np.nansum(x[g1] > 0))
        b = int(n1 - a)
        c = int(np.nansum(x[g0] > 0))
        d = int(n0 - c)
        freq1 = a / max(n1, 1)
        freq0 = c / max(n0, 1)
        try:
            _, p = fisher_exact([[a, b], [c, d]], alternative="two-sided")
        except Exception:
            p = 1.0
        log2_or = math.log2(((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5)))
        rows.append({
            "feature": feature_meta_sub.iloc[j]["feature"],
            "modality": feature_meta_sub.iloc[j]["modality"],
            "name": feature_meta_sub.iloc[j]["name"],
            "feature_type": feature_meta_sub.iloc[j]["feature_type"],
            "n_bridge": n1,
            "n_nonbridge": n0,
            "mean_bridge": np.nan,
            "mean_nonbridge": np.nan,
            "effect_size": np.nan,
            "p_value": p,
            "freq_bridge": freq1,
            "freq_nonbridge": freq0,
            "log2_odds_ratio": log2_or,
            "abs_score": abs(log2_or),
        })
    out = pd.DataFrame(rows)
    out["q_value"] = bh_fdr(out["p_value"].values)
    return out


def strict_bridge_de(data: LoadedData, pair_df: pd.DataFrame) -> pd.DataFrame:
    idx = data.sample_df.index[data.sample_df["ModelID"].isin(pair_df["ModelID"])].tolist()
    X_sub = data.X[idx]
    y = pair_df.set_index("ModelID").loc[data.sample_df.iloc[idx]["ModelID"], "bridge_member"].values.astype(int)
    fm = data.feature_meta.reset_index(drop=True)

    cont_mask = fm["feature_type"].eq("continuous").values
    bin_mask = ~cont_mask

    frames = []
    if cont_mask.any():
        frames.append(vectorized_continuous_de(X_sub[:, cont_mask], y, fm.loc[cont_mask].reset_index(drop=True)))
    if bin_mask.any():
        frames.append(binary_de(X_sub[:, bin_mask], y, fm.loc[bin_mask].reset_index(drop=True)))
    out = pd.concat(frames, axis=0, ignore_index=True)
    out = out.sort_values(["q_value", "abs_score"], ascending=[True, False]).reset_index(drop=True)
    return out


def ora_with_gene_sets(genes: List[str], background: List[str], gene_sets: Dict[str, List[str]]) -> pd.DataFrame:
    genes = [normalize_gene_name(g) for g in genes]
    bg = set(normalize_gene_name(g) for g in background)
    genes = sorted(set(g for g in genes if g in bg))
    N = len(bg)
    n = len(genes)
    if N == 0 or n == 0:
        return pd.DataFrame(columns=["term", "overlap", "set_size", "p_value", "q_value", "overlap_genes"])
    rows = []
    gene_set_map = {k: sorted(set(normalize_gene_name(x) for x in v) & bg) for k, v in gene_sets.items()}
    for term, gs in gene_set_map.items():
        K = len(gs)
        overlap = sorted(set(genes) & set(gs))
        x = len(overlap)
        if K == 0 or x == 0:
            continue
        p = hypergeom.sf(x - 1, N, K, n)
        rows.append({
            "term": term,
            "overlap": x,
            "set_size": K,
            "p_value": float(p),
            "overlap_genes": ";".join(overlap),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["q_value"] = bh_fdr(out["p_value"].values)
    out = out.sort_values(["q_value", "p_value", "overlap"], ascending=[True, True, False]).reset_index(drop=True)
    return out


def robust_enrich(expr_de: pd.DataFrame, out_dir: Path, gmt_path: Optional[str] = None) -> Dict[str, pd.DataFrame]:
    ensure_dir(out_dir)
    expr_only = expr_de[expr_de["modality"] == "expr"].copy()
    background = sorted({normalize_gene_name(g) for g in expr_only["name"].tolist()})

    up = expr_only[(expr_only["q_value"] < BRIDGE_DE_Q) & (expr_only["effect_size"] >= BRIDGE_DE_EFFECT)]
    down = expr_only[(expr_only["q_value"] < BRIDGE_DE_Q) & (expr_only["effect_size"] <= -BRIDGE_DE_EFFECT)]
    up_genes = [normalize_gene_name(g) for g in up["name"].tolist()]
    down_genes = [normalize_gene_name(g) for g in down["name"].tolist()]

    res = {}
    up_res = ora_with_gene_sets(up_genes, background, BUILTIN_GENE_SETS)
    down_res = ora_with_gene_sets(down_genes, background, BUILTIN_GENE_SETS)
    up_res.to_csv(out_dir / "bridge_up_builtin_ora.csv", index=False, encoding="utf-8-sig")
    down_res.to_csv(out_dir / "bridge_down_builtin_ora.csv", index=False, encoding="utf-8-sig")
    res["up_builtin"] = up_res
    res["down_builtin"] = down_res

    # 可选 GMT
    if gmt_path and Path(gmt_path).exists():
        gene_sets = {}
        with open(gmt_path, "r", encoding="utf-8") as f:
            for line in f:
                arr = line.rstrip("\n").split("\t")
                if len(arr) >= 3:
                    gene_sets[arr[0]] = arr[2:]
        gmt_up = ora_with_gene_sets(up_genes, background, gene_sets)
        gmt_down = ora_with_gene_sets(down_genes, background, gene_sets)
        gmt_up.to_csv(out_dir / "bridge_up_gmt_ora.csv", index=False, encoding="utf-8-sig")
        gmt_down.to_csv(out_dir / "bridge_down_gmt_ora.csv", index=False, encoding="utf-8-sig")
        res["up_gmt"] = gmt_up
        res["down_gmt"] = gmt_down

    summary = {
        "n_background_expr_genes": len(background),
        "n_up": len(up_genes),
        "n_down": len(down_genes),
        "bridge_de_q": BRIDGE_DE_Q,
        "bridge_de_effect": BRIDGE_DE_EFFECT,
    }
    with open(out_dir / "enrichment_summary.json", "w", encoding="utf-8") as f:
        json_dump_safe(summary, f, ensure_ascii=False, indent=2)
    return res


def signature_from_de(expr_de: pd.DataFrame, top_n: int = 50) -> Dict[str, List[str]]:
    expr_only = expr_de[expr_de["modality"] == "expr"].copy()
    up = expr_only[(expr_only["q_value"] < BRIDGE_DE_Q) & (expr_only["effect_size"] > 0)]
    down = expr_only[(expr_only["q_value"] < BRIDGE_DE_Q) & (expr_only["effect_size"] < 0)]
    up = up.sort_values(["q_value", "effect_size"], ascending=[True, False]).head(top_n)
    down = down.sort_values(["q_value", "effect_size"], ascending=[True, True]).head(top_n)
    return {
        "up": [normalize_gene_name(g) for g in up["name"].tolist()],
        "down": [normalize_gene_name(g) for g in down["name"].tolist()],
    }


# =========================================================
# classifier
# =========================================================
def feature_score_for_selection(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    g1 = y == 1
    g0 = y == 0
    diff = np.nanmean(X[g1], axis=0) - np.nanmean(X[g0], axis=0)
    return np.abs(np.nan_to_num(diff, nan=0.0, posinf=0.0, neginf=0.0))


def pick_features(X: np.ndarray, y: np.ndarray, max_features: int) -> np.ndarray:
    var = np.nanvar(X, axis=0)
    keep = np.isfinite(var) & (var > 1e-8)
    if keep.sum() == 0:
        keep = np.ones(X.shape[1], dtype=bool)
    idx = np.where(keep)[0]
    if len(idx) <= max_features:
        return idx
    score = feature_score_for_selection(X[:, idx], y)
    order = np.argsort(score)[::-1][:max_features]
    return idx[order]


def fit_bridge_classifier(X: np.ndarray, y: np.ndarray, feature_names: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rkf = RepeatedStratifiedKFold(n_splits=CLASSIFIER_N_SPLITS, n_repeats=CLASSIFIER_N_REPEATS, random_state=42)
    metrics_rows = []
    pred_rows = []

    for fold_id, (tr, te) in enumerate(rkf.split(X, y), start=1):
        xtr, xte = X[tr], X[te]
        ytr, yte = y[tr], y[te]
        feat_idx = pick_features(xtr, ytr, MAX_CLASSIFIER_FEATURES)

        scaler = StandardScaler()
        xtr_s = scaler.fit_transform(xtr[:, feat_idx])
        xte_s = scaler.transform(xte[:, feat_idx])

        lr = LogisticRegression(
            penalty="l1", solver="liblinear", class_weight="balanced", max_iter=3000, random_state=42
        )
        rf = RandomForestClassifier(
            n_estimators=400, class_weight="balanced_subsample", random_state=42, n_jobs=1, min_samples_leaf=2
        )

        lr.fit(xtr_s, ytr)
        rf.fit(xtr[:, feat_idx], ytr)

        for model_name, model, xin in [
            ("logistic_l1", lr, xte_s),
            ("random_forest", rf, xte[:, feat_idx]),
        ]:
            prob = model.predict_proba(xin)[:, 1]
            try:
                roc = roc_auc_score(yte, prob)
            except Exception:
                roc = np.nan
            try:
                ap = average_precision_score(yte, prob)
            except Exception:
                ap = np.nan
            metrics_rows.append({
                "fold": fold_id,
                "model": model_name,
                "roc_auc": roc,
                "average_precision": ap,
                "n_train": len(tr),
                "n_test": len(te),
                "n_features": len(feat_idx),
            })
            for idx_local, sample_idx in enumerate(te):
                pred_rows.append({
                    "fold": fold_id,
                    "model": model_name,
                    "sample_index": int(sample_idx),
                    "y_true": int(yte[idx_local]),
                    "y_score": float(prob[idx_local]),
                })

    metrics_df = pd.DataFrame(metrics_rows)
    pred_df = pd.DataFrame(pred_rows)

    # 最终模型解释：在全量数据上拟合
    feat_idx = pick_features(X, y, MAX_CLASSIFIER_FEATURES)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X[:, feat_idx])
    lr = LogisticRegression(
        penalty="l1", solver="liblinear", class_weight="balanced", max_iter=3000, random_state=42
    )
    lr.fit(Xs, y)
    coef = lr.coef_.reshape(-1)
    coef_df = pd.DataFrame({
        "feature": [feature_names[i] for i in feat_idx],
        "coef": coef,
        "abs_coef": np.abs(coef),
    }).sort_values("abs_coef", ascending=False).reset_index(drop=True)
    return metrics_df, pred_df, coef_df


# =========================================================
# diffusion / trajectory
# =========================================================
def diffusion_coordinates(emb: np.ndarray, k: int = 12, n_components: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    emb = zscore_np(emb)
    n = emb.shape[0]
    nn = NearestNeighbors(n_neighbors=min(k + 1, n), metric="euclidean")
    nn.fit(emb)
    dist, nbr = nn.kneighbors(emb)
    sigma = np.median(dist[:, 1:]) if n > 1 else 1.0
    sigma = max(float(sigma), 1e-6)
    W = np.zeros((n, n), dtype=float)
    for i in range(n):
        for r in range(1, nbr.shape[1]):
            j = int(nbr[i, r])
            d = float(dist[i, r])
            w = math.exp(-(d * d) / (2 * sigma * sigma))
            W[i, j] = max(W[i, j], w)
            W[j, i] = max(W[j, i], w)
    np.fill_diagonal(W, 1.0)
    D = W.sum(axis=1)
    D[D <= 0] = 1.0
    K = (W / np.sqrt(D[:, None])) / np.sqrt(D[None, :])
    vals, vecs = np.linalg.eigh(K)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    take = min(n_components + 1, vecs.shape[1])
    coords = vecs[:, 1:take] * vals[1:take]
    if coords.shape[1] < n_components:
        pad = np.zeros((n, n_components - coords.shape[1]), dtype=float)
        coords = np.concatenate([coords, pad], axis=1)
    return coords, vals[:take]


def compute_lung_state_axis(lung_df: pd.DataFrame) -> np.ndarray:
    cols = [c for c in ["yap_taz_expr_score", "emt_expr_score", "squamous_expr_score", "neuroendocrine_expr_score"] if c in lung_df.columns]
    if len(cols) < 2:
        return np.zeros(len(lung_df), dtype=float)
    val = np.zeros(len(lung_df), dtype=float)
    if "yap_taz_expr_score" in lung_df.columns:
        val += rank_pct(lung_df["yap_taz_expr_score"].values)
    if "emt_expr_score" in lung_df.columns:
        val += rank_pct(lung_df["emt_expr_score"].values)
    if "squamous_expr_score" in lung_df.columns:
        val += 0.5 * rank_pct(lung_df["squamous_expr_score"].values)
    if "neuroendocrine_expr_score" in lung_df.columns:
        val -= rank_pct(lung_df["neuroendocrine_expr_score"].values)
    return zscore_np(val.reshape(-1, 1)).reshape(-1)


def correlate_expr_with_axis(X_sub: np.ndarray, feature_meta: pd.DataFrame, axis: np.ndarray) -> pd.DataFrame:
    expr_mask = feature_meta["modality"].eq("expr").values
    X_expr = X_sub[:, expr_mask]
    fm = feature_meta.loc[expr_mask].reset_index(drop=True)
    rows = []
    for j in range(X_expr.shape[1]):
        r, p = try_spearman(X_expr[:, j], axis)
        rows.append({"gene": fm.loc[j, "name"], "rho": r, "p_value": p})
    out = pd.DataFrame(rows)
    out["q_value"] = bh_fdr(out["p_value"].values)
    out["abs_rho"] = out["rho"].abs()
    out = out.sort_values(["q_value", "abs_rho"], ascending=[True, False]).reset_index(drop=True)
    return out


def run_lineage_trajectory(data: LoadedData, lineage: str, out_dir: Path, score_df: Optional[pd.DataFrame] = None, score_axis_name: Optional[str] = None, special_neighbor_score: Optional[pd.Series] = None) -> None:
    ensure_dir(out_dir)
    m = data.sample_df["cancer_type"].eq(lineage).values
    sub_df = data.sample_df.loc[m].copy().reset_index(drop=True)
    emb_sub = data.emb[m]
    X_sub = data.X[m]

    coords, eigvals = diffusion_coordinates(emb_sub, k=TRAJ_K, n_components=3)
    traj_df = sub_df.copy()
    traj_df["dc1"] = coords[:, 0]
    traj_df["dc2"] = coords[:, 1]
    traj_df["dc3"] = coords[:, 2]

    axis = coords[:, 0].copy()
    if score_df is not None and score_axis_name and score_axis_name in score_df.columns:
        tmp = score_df[["ModelID", score_axis_name]].copy()
        traj_df = traj_df.merge(tmp, on="ModelID", how="left")
        ref = traj_df[score_axis_name].values.astype(float)
        r, _ = try_spearman(axis, ref)
        if np.isfinite(r) and r < 0:
            axis = -axis
            traj_df["dc1"] = axis
    elif special_neighbor_score is not None:
        tmp = pd.DataFrame({"ModelID": special_neighbor_score.index.astype(str), "neighbor_axis": special_neighbor_score.values})
        traj_df = traj_df.merge(tmp, on="ModelID", how="left")
        ref = traj_df["neighbor_axis"].fillna(0.0).values.astype(float)
        r, _ = try_spearman(axis, ref)
        if np.isfinite(r) and r < 0:
            axis = -axis
            traj_df["dc1"] = axis
    traj_df["pseudotime"] = rank_pct(axis)

    # local neighborhood continuity
    nn = NearestNeighbors(n_neighbors=min(TRAJ_K + 1, len(traj_df)), metric="euclidean")
    nn.fit(emb_sub)
    _, nbr = nn.kneighbors(emb_sub)
    local_mean = []
    source = traj_df["pseudotime"].values.astype(float)
    for i in range(len(traj_df)):
        ids = [int(x) for x in nbr[i, 1:]]
        local_mean.append(float(np.mean(source[ids])) if ids else np.nan)
    traj_df["local_neighbor_pseudotime_mean"] = local_mean
    traj_df.to_csv(out_dir / f"{safe_name(lineage)}_trajectory_table.csv", index=False, encoding="utf-8-sig")

    gene_corr = correlate_expr_with_axis(X_sub, data.feature_meta, traj_df["pseudotime"].values)
    gene_corr.to_csv(out_dir / f"{safe_name(lineage)}_trajectory_expr_correlations.csv", index=False, encoding="utf-8-sig")

    plot_scatter(
        traj_df["dc1"].values,
        traj_df["dc2"].values,
        traj_df["pseudotime"].values,
        title=f"{lineage} diffusion-like trajectory",
        save_path=str(out_dir / f"{safe_name(lineage)}_trajectory_scatter.png"),
        colorbar_label="pseudotime",
    )
    plot_barh(gene_corr, "gene", "rho", f"{lineage} top pseudotime-associated genes", str(out_dir / f"{safe_name(lineage)}_trajectory_top_genes.png"), top_n=25)

    summary = {
        "lineage": lineage,
        "n_samples": int(len(traj_df)),
        "eigvals": [float(x) for x in eigvals.tolist()],
        "traj_k": TRAJ_K,
    }
    with open(out_dir / f"{safe_name(lineage)}_trajectory_summary.json", "w", encoding="utf-8") as f:
        json_dump_safe(summary, f, ensure_ascii=False, indent=2)


# =========================================================
# 外部验证
# =========================================================
def score_signature(expr_df: pd.DataFrame, sig: Dict[str, List[str]], sample_id_col: str) -> pd.DataFrame:
    df = expr_df.copy()
    gene_cols = [c for c in df.columns if c != sample_id_col]
    rename = {c: normalize_gene_name(c) for c in gene_cols}
    df = df.rename(columns=rename)
    gene_cols = [c for c in df.columns if c != sample_id_col]
    X = df[gene_cols].apply(pd.to_numeric, errors="coerce")
    Xz = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
    Xz = Xz.fillna(0.0)
    up = [g for g in sig.get("up", []) if g in Xz.columns]
    down = [g for g in sig.get("down", []) if g in Xz.columns]
    out = pd.DataFrame({sample_id_col: df[sample_id_col].astype(str)})
    out["signature_score"] = 0.0
    if up:
        out["signature_score"] += Xz[up].mean(axis=1).values
    if down:
        out["signature_score"] -= Xz[down].mean(axis=1).values
    out["n_up_present"] = len(up)
    out["n_down_present"] = len(down)
    return out


def run_external_validation(signature_map: Dict[str, Dict[str, List[str]]], out_dir: Path) -> None:
    ensure_dir(out_dir)
    template_path = out_dir / "external_validation_config_template.json"
    with open(template_path, "w", encoding="utf-8") as f:
        json_dump_safe(EXTERNAL_VALIDATION_CONFIG, f, ensure_ascii=False, indent=2)

    reports = []
    for key, cfg in EXTERNAL_VALIDATION_CONFIG.items():
        sig = signature_map.get(key)
        if not sig:
            continue
        sig_out = out_dir / f"{safe_name(key)}_signature.json"
        with open(sig_out, "w", encoding="utf-8") as f:
            json_dump_safe(sig, f, ensure_ascii=False, indent=2)

        expr_file = cfg.get("expression_file")
        meta_file = cfg.get("meta_file")
        sample_id_col = cfg.get("sample_id_col", "sample_id")
        if not expr_file or not Path(expr_file).exists():
            reports.append({"storyline": key, "status": "signature_exported_only", "reason": "missing_expression_file"})
            continue

        expr_df = pd.read_csv(expr_file)
        score_df = score_signature(expr_df, sig, sample_id_col=sample_id_col)
        if meta_file and Path(meta_file).exists():
            meta_df = pd.read_csv(meta_file)
            score_df = score_df.merge(meta_df, on=sample_id_col, how="left")
        score_df = score_df.sort_values("signature_score", ascending=False).reset_index(drop=True)
        score_df.to_csv(out_dir / f"{safe_name(key)}_external_signature_scores.csv", index=False, encoding="utf-8-sig")

        rep = {"storyline": key, "status": "validated_scored_only", "n_samples": int(len(score_df))}
        bridge_col = cfg.get("bridge_label_col")
        if bridge_col and bridge_col in score_df.columns:
            y = pd.to_numeric(score_df[bridge_col], errors="coerce").fillna(0).astype(int).values
            s = score_df["signature_score"].values.astype(float)
            if len(np.unique(y)) >= 2:
                rep["roc_auc"] = float(roc_auc_score(y, s))
                rep["average_precision"] = float(average_precision_score(y, s))
                rep["status"] = "validated_with_label"
        reports.append(rep)

    pd.DataFrame(reports).to_csv(out_dir / "external_validation_report.csv", index=False, encoding="utf-8-sig")


# =========================================================
# lung dependency-state integration
# =========================================================
def read_targeted_matrix(csv_path: Path, model_ids: List[str], target_genes: List[str]) -> pd.DataFrame:
    if not csv_path.exists():
        return pd.DataFrame()
    header = pd.read_csv(csv_path, nrows=0)
    cols = header.columns.tolist()
    keep_cols = [cols[0]]
    target_u = {normalize_gene_name(g) for g in target_genes}
    for c in cols[1:]:
        if normalize_gene_name(c) in target_u:
            keep_cols.append(c)
    if len(keep_cols) == 1:
        return pd.DataFrame()
    df = pd.read_csv(csv_path, usecols=keep_cols)
    first = keep_cols[0]
    df[first] = df[first].astype(str)
    df = df[df[first].isin(set(model_ids))].copy()
    rename = {c: normalize_gene_name(c) for c in keep_cols[1:]}
    df = df.rename(columns=rename)
    df = df.rename(columns={first: "ModelID"})
    return df


def load_common_essential_genes(depmap_dir: Path) -> set:
    candidates = [
        depmap_dir / "AchillesCommonEssentialControls.csv",
        depmap_dir / "common_essentials.csv",
        depmap_dir / "common_essential_genes.csv",
        depmap_dir / "CRISPR_common_essential.csv",
    ]
    for p in candidates:
        if p.exists():
            df = pd.read_csv(p)
            for col in df.columns:
                vals = df[col].astype(str).tolist()
                genes = {normalize_gene_name(x) for x in vals if str(x).strip() and str(x).lower() != "nan"}
                if genes:
                    return genes
    return set()


def run_lung_dependency_state(data: LoadedData, out_dir: Path) -> None:
    ensure_dir(out_dir)
    lung_path = DEEP_DIVE_DIR / "1_lung_driver_state_split" / "lung_samples_with_scores.csv"
    dep_path = LUNG_FOLLOWUP_DIR / "lung_dependency_full.csv"
    if not lung_path.exists() or not dep_path.exists():
        print("[Warn] 缺少 lung deep-dive 或 dependency 结果，跳过 lung dependency-state integration")
        return

    lung_df = pd.read_csv(lung_path)
    dep_df = pd.read_csv(dep_path)
    lung_df["ModelID"] = lung_df["ModelID"].astype(str)
    state_axis = compute_lung_state_axis(lung_df)
    lung_df["state_axis"] = state_axis

    effect_df = read_targeted_matrix(DEPMAP_DIR / "CRISPRGeneEffect.csv", lung_df["ModelID"].tolist(), LUNG_CANDIDATE_GENES)
    prob_df = read_targeted_matrix(DEPMAP_DIR / "CRISPRGeneDependency.csv", lung_df["ModelID"].tolist(), LUNG_CANDIDATE_GENES)
    common_ess = load_common_essential_genes(DEPMAP_DIR)
    common_from_dep = set(dep_df.loc[dep_df["is_common_essential"].fillna(False), "gene"].astype(str).map(normalize_gene_name).tolist())
    common_ess |= common_from_dep

    # raw expression
    lung_mask = data.sample_df["cancer_type"].eq("Lung").values
    X_lung = data.X[lung_mask]
    expr_mask = data.feature_meta["modality"].eq("expr").values
    expr_meta = data.feature_meta.loc[expr_mask].reset_index(drop=True)
    X_expr = X_lung[:, expr_mask]
    expr_map = {normalize_gene_name(g): X_expr[:, i] for i, g in enumerate(expr_meta["name"].tolist())}

    rows = []
    for gene in LUNG_CANDIDATE_GENES:
        g = normalize_gene_name(gene)
        row = {"gene": g, "is_common_essential": bool(g in common_ess)}
        dep_row = dep_df.loc[dep_df["gene"].astype(str).map(normalize_gene_name) == g]
        if not dep_row.empty:
            dep_row = dep_row.iloc[0]
            for col in ["cluster_more_dependent", "q_effect", "q_prob", "priority_score"]:
                if col in dep_row.index:
                    row[col] = dep_row[col]

        if not effect_df.empty and g in effect_df.columns:
            tmp = lung_df[["ModelID", "state_axis", "yap_taz_expr_score", "emt_expr_score", "squamous_expr_score", "neuroendocrine_expr_score"]].copy()
            tmp = tmp.merge(effect_df[["ModelID", g]], on="ModelID", how="left")
            dep_strength = -pd.to_numeric(tmp[g], errors="coerce").fillna(np.nan).values.astype(float)
            for col in ["state_axis", "yap_taz_expr_score", "emt_expr_score", "squamous_expr_score", "neuroendocrine_expr_score"]:
                rr, pp = try_spearman(dep_strength, pd.to_numeric(tmp[col], errors="coerce").values.astype(float))
                row[f"dep_vs_{col}_rho"] = rr
                row[f"dep_vs_{col}_p"] = pp
        if not prob_df.empty and g in prob_df.columns:
            tmp = lung_df[["ModelID", "state_axis"]].copy().merge(prob_df[["ModelID", g]], on="ModelID", how="left")
            rr, pp = try_spearman(pd.to_numeric(tmp[g], errors="coerce").values.astype(float), tmp["state_axis"].values.astype(float))
            row["dep_prob_vs_state_axis_rho"] = rr
            row["dep_prob_vs_state_axis_p"] = pp
        if g in expr_map:
            expr_vec = expr_map[g]
            for col in ["state_axis", "yap_taz_expr_score", "emt_expr_score", "squamous_expr_score", "neuroendocrine_expr_score"]:
                rr, pp = try_spearman(expr_vec, lung_df[col].values.astype(float))
                row[f"expr_vs_{col}_rho"] = rr
                row[f"expr_vs_{col}_p"] = pp
        rows.append(row)

    corr_df = pd.DataFrame(rows)
    p_cols = [c for c in corr_df.columns if c.endswith("_p")]
    for c in p_cols:
        qcol = c[:-2] + "_q"
        corr_df[qcol] = bh_fdr(pd.to_numeric(corr_df[c], errors="coerce").fillna(1.0).values)
    corr_df.to_csv(out_dir / "lung_candidate_dependency_state_correlations.csv", index=False, encoding="utf-8-sig")

    # candidate co-expression network
    net_rows = []
    present = [normalize_gene_name(g) for g in LUNG_CANDIDATE_GENES if normalize_gene_name(g) in expr_map]
    for i in range(len(present)):
        for j in range(i + 1, len(present)):
            gi, gj = present[i], present[j]
            r, p = try_spearman(expr_map[gi], expr_map[gj])
            net_rows.append({"gene_a": gi, "gene_b": gj, "rho": r, "p_value": p})
    net_df = pd.DataFrame(net_rows)
    if not net_df.empty:
        net_df["q_value"] = bh_fdr(net_df["p_value"].values)
        net_df = net_df.sort_values(["q_value", "rho"], ascending=[True, False]).reset_index(drop=True)
    net_df.to_csv(out_dir / "lung_candidate_expression_network.csv", index=False, encoding="utf-8-sig")

    # priority table
    pr = corr_df.copy()
    score_cols = [c for c in pr.columns if c.endswith("_rho")]
    pr["state_link_score"] = pr[score_cols].abs().sum(axis=1, skipna=True)
    if "priority_score" in pr.columns:
        pr["combined_priority"] = pr["state_link_score"] + pd.to_numeric(pr["priority_score"], errors="coerce").fillna(0.0)
    else:
        pr["combined_priority"] = pr["state_link_score"]
    pr = pr.sort_values(["is_common_essential", "combined_priority"], ascending=[True, False]).reset_index(drop=True)
    pr.to_csv(out_dir / "lung_candidate_priority_table.csv", index=False, encoding="utf-8-sig")

    plot_barh(pr, "gene", "combined_priority", "Lung candidate integrated priority", str(out_dir / "lung_candidate_priority.png"), top_n=len(pr))

    summary = {
        "n_candidates": len(LUNG_CANDIDATE_GENES),
        "n_candidates_with_expr": len(present),
        "effect_matrix_found": bool(not effect_df.empty),
        "prob_matrix_found": bool(not prob_df.empty),
        "common_essentials_loaded": int(len(common_ess)),
    }
    with open(out_dir / "lung_dependency_state_summary.json", "w", encoding="utf-8") as f:
        json_dump_safe(summary, f, ensure_ascii=False, indent=2)


# =========================================================
# 任务执行
# =========================================================
def analyze_one_pair(data: LoadedData, a: str, b: str, out_root: Path, do_classifier: bool = True, do_enrichment: bool = True) -> Optional[Dict[str, object]]:
    pair_dir = out_root / f"{safe_name(a)}__{safe_name(b)}"
    ensure_dir(pair_dir)

    pair_df = build_pair_sample_table(data, a, b)
    n_bridge = int(pair_df["bridge_member"].sum())
    n_non = int((pair_df["bridge_member"] == 0).sum())
    pair_row = get_pair_summary_row(data.pair_summary, a, b)

    summary = {
        "lineage_a": a,
        "lineage_b": b,
        "n_samples": int(len(pair_df)),
        "n_bridge": n_bridge,
        "n_nonbridge": n_non,
    }
    for c in ["n_sample_pairs", "embedding_cosine", "expr_similarity", "mut_similarity", "cnv_similarity", "fusion_similarity", "subtype_similarity"]:
        if c in pair_row.index:
            summary[c] = pair_row[c]

    pair_df.to_csv(pair_dir / "pair_samples_bridge_labels.csv", index=False, encoding="utf-8-sig")

    if n_bridge < MIN_BRIDGE or n_non < MIN_NONBRIDGE:
        summary["status"] = "skipped_small_groups"
        with open(pair_dir / "summary.json", "w", encoding="utf-8") as f:
            json_dump_safe(summary, f, ensure_ascii=False, indent=2)
        return summary

    de_df = strict_bridge_de(data, pair_df)
    de_df.to_csv(pair_dir / "bridge_vs_nonbridge_de_full.csv", index=False, encoding="utf-8-sig")

    expr_de = de_df[de_df["modality"] == "expr"].copy()
    expr_de.sort_values(["q_value", "effect_size"], ascending=[True, False]).to_csv(pair_dir / "bridge_vs_nonbridge_expr_de.csv", index=False, encoding="utf-8-sig")
    plot_barh(expr_de[expr_de["effect_size"] > 0], "name", "effect_size", f"{a} vs {b} bridge-up genes", str(pair_dir / "top_bridge_up_expr.png"), top_n=25)
    plot_barh(expr_de[expr_de["effect_size"] < 0].assign(neg_effect=lambda x: -x["effect_size"]), "name", "neg_effect", f"{a} vs {b} bridge-down genes", str(pair_dir / "top_bridge_down_expr.png"), top_n=25)

    sig = signature_from_de(expr_de, top_n=50)
    with open(pair_dir / "bridge_signature.json", "w", encoding="utf-8") as f:
        json_dump_safe(sig, f, ensure_ascii=False, indent=2)

    if do_enrichment:
        robust_enrich(de_df, pair_dir / "enrichment")

    if do_classifier:
        idx = data.sample_df.index[data.sample_df["ModelID"].isin(pair_df["ModelID"])].tolist()
        X_pair = data.X[idx]
        y = pair_df.set_index("ModelID").loc[data.sample_df.iloc[idx]["ModelID"], "bridge_member"].values.astype(int)
        feature_names = data.feature_meta["feature"].tolist()
        metrics_df, pred_df, coef_df = fit_bridge_classifier(X_pair, y, feature_names)
        metrics_df.to_csv(pair_dir / "bridge_classifier_metrics.csv", index=False, encoding="utf-8-sig")
        pred_df.to_csv(pair_dir / "bridge_classifier_cv_predictions.csv", index=False, encoding="utf-8-sig")
        coef_df.to_csv(pair_dir / "bridge_classifier_top_features.csv", index=False, encoding="utf-8-sig")
        plot_barh(coef_df.assign(abs_coef=np.abs(coef_df["coef"])), "feature", "abs_coef", f"{a} vs {b} classifier top features", str(pair_dir / "bridge_classifier_top_features.png"), top_n=30)

        agg = metrics_df.groupby("model")[["roc_auc", "average_precision", "n_features"]].mean().reset_index()
        summary["classifier_mean_metrics"] = agg.to_dict(orient="records")

    summary["status"] = "done"
    with open(pair_dir / "summary.json", "w", encoding="utf-8") as f:
        json_dump_safe(summary, f, ensure_ascii=False, indent=2)
    return summary


def run_bridge_tasks(data: LoadedData, out_dir: Path) -> Dict[str, Dict[str, List[str]]]:
    ensure_dir(out_dir)
    signature_map: Dict[str, Dict[str, List[str]]] = {}

    # 基于 strongest four + 现有 deep-dive pair + extra pairs 共同分析
    pair_set = {pair_key(a, b) for a, b in STRONGEST_FOUR + EXTRA_PAIRS}
    # 再补所有已有的 deep-dive pair
    if not data.pair_summary.empty:
        strong = data.pair_summary[data.pair_summary["n_sample_pairs"] >= 8].copy()
        for _, r in strong.iterrows():
            pair_set.add(pair_key(r["cancer_pair_a"], r["cancer_pair_b"]))

    summaries = []
    for a, b in sorted(pair_set):
        s = analyze_one_pair(data, a, b, out_dir, do_classifier=RUN_BRIDGE_CLASSIFIER, do_enrichment=RUN_BRIDGE_DE)
        if s:
            summaries.append(s)
            key = f"{safe_name(a)}__{safe_name(b)}"
            sig_path = out_dir / key / "bridge_signature.json"
            if sig_path.exists():
                with open(sig_path, "r", encoding="utf-8") as f:
                    signature_map[key] = json.load(f)

    if summaries:
        pd.DataFrame(summaries).to_csv(out_dir / "bridge_task_summary.csv", index=False, encoding="utf-8-sig")
    mark_done(out_dir, "bridge_tasks", {"n_pairs": len(summaries)})
    return signature_map


def run_trajectory_tasks(data: LoadedData, out_dir: Path) -> None:
    ensure_dir(out_dir)

    # Lung
    lung_path = DEEP_DIVE_DIR / "1_lung_driver_state_split" / "lung_samples_with_scores.csv"
    if lung_path.exists():
        lung_df = pd.read_csv(lung_path)
        lung_df["state_axis_ref"] = compute_lung_state_axis(lung_df)
        run_lineage_trajectory(data, "Lung", out_dir / "Lung", score_df=lung_df, score_axis_name="state_axis_ref")

    # Lymphoid: 用 myeloid 邻居比例当 continuum reference
    neigh = data.all_neighbors.copy()
    neigh = neigh[(neigh["src_cancer"] == "Lymphoid") & (neigh["nbr_rank"] <= LYMPHOID_MY_EVAL_K)].copy()
    prox = neigh.assign(is_myeloid=(neigh["nbr_cancer"] == "Myeloid").astype(int)).groupby("src_model")["is_myeloid"].mean()
    run_lineage_trajectory(data, "Lymphoid", out_dir / "Lymphoid", special_neighbor_score=prox)

    mark_done(out_dir, "trajectory", {"done_lineages": ["Lung", "Lymphoid"]})


def run_external_validation_tasks(signature_map: Dict[str, Dict[str, List[str]]], out_dir: Path) -> None:
    ensure_dir(out_dir)
    run_external_validation(signature_map, out_dir)
    mark_done(out_dir, "external_validation", {"n_signatures": len(signature_map)})


def run_extra_pair_focus(data: LoadedData, out_dir: Path) -> None:
    ensure_dir(out_dir)
    summaries = []
    for a, b in EXTRA_PAIRS:
        s = analyze_one_pair(data, a, b, out_dir, do_classifier=True, do_enrichment=True)
        if s:
            summaries.append(s)
    if summaries:
        pd.DataFrame(summaries).to_csv(out_dir / "extra_pair_focus_summary.csv", index=False, encoding="utf-8-sig")
    mark_done(out_dir, "extra_pairs", {"n_pairs": len(summaries)})


# =========================================================
# 主流程
# =========================================================
def print_config() -> None:
    print("=" * 96)
    print("高级后续分析：bridge DE/classifier + trajectory + external validation + lung integration")
    print("=" * 96)
    print("BASE_DIR          =", BASE_DIR)
    print("BIO_SCRIPT        =", BIO_SCRIPT)
    print("RESULTS_ROOT      =", RESULTS_ROOT)
    print("ANALYSIS_DIR      =", ANALYSIS_DIR)
    print("DEEP_DIVE_DIR     =", DEEP_DIVE_DIR)
    print("LUNG_FOLLOWUP_DIR =", LUNG_FOLLOWUP_DIR)
    print("ADVANCED_OUT_DIR  =", ADVANCED_OUT_DIR)
    print("DEPMAP_DIR        =", DEPMAP_DIR)
    print("AUTO_SKIP_EXISTING=", AUTO_SKIP_EXISTING)
    print("RUN_BRIDGE_DE     =", RUN_BRIDGE_DE)
    print("RUN_BRIDGE_CLASSIFIER =", RUN_BRIDGE_CLASSIFIER)
    print("RUN_TRAJECTORY    =", RUN_TRAJECTORY)
    print("RUN_EXTERNAL_VALIDATION =", RUN_EXTERNAL_VALIDATION)
    print("RUN_LUNG_DEPENDENCY_STATE =", RUN_LUNG_DEPENDENCY_STATE)
    print("RUN_EXTRA_PAIRS   =", RUN_EXTRA_PAIRS)
    print("=" * 96)


def validate_inputs() -> None:
    required = [ANALYSIS_DIR / "sample_embedding_table.csv", ANALYSIS_DIR / "2_cross_cancer_neighbors" / "cross_cancer_pair_summary.csv"]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("缺少必需输入：\n" + "\n".join(missing))
    if not (BASE_DIR / "dataset.py").exists():
        raise FileNotFoundError(f"未在当前目录找到 dataset.py：{BASE_DIR / 'dataset.py'}")
    if not (BASE_DIR / "parse.py").exists():
        raise FileNotFoundError(f"未在当前目录找到 parse.py：{BASE_DIR / 'parse.py'}")


def main() -> int:
    warnings.filterwarnings("ignore")
    os.chdir(BASE_DIR)
    ensure_dir(ADVANCED_OUT_DIR)
    print_config()
    validate_inputs()

    print("[1/6] 载入原始多组学 + embedding + pair results")
    data = load_existing_results()
    print("[Info] aligned samples =", len(data.sample_df))
    print("[Info] X shape =", data.X.shape)
    print("[Info] emb shape =", data.emb.shape)
    print("[Info] pair summary rows =", len(data.pair_summary))

    signature_map: Dict[str, Dict[str, List[str]]] = {}

    if RUN_BRIDGE_DE or RUN_BRIDGE_CLASSIFIER:
        out_dir = ADVANCED_OUT_DIR / "1_bridge_strict_de_and_classifier"
        if AUTO_SKIP_EXISTING and has_any_files(out_dir) and (out_dir / "_done_bridge_tasks.json").exists():
            print("[Skip] bridge strict DE/classifier 已存在，跳过。")
            # 仍然尽量回收 signature
            for p in out_dir.glob("*/*bridge_signature.json"):
                key = p.parent.name
                with open(p, "r", encoding="utf-8") as f:
                    signature_map[key] = json.load(f)
        else:
            print("[2/6] 运行 bridge strict DE + classifier")
            signature_map = run_bridge_tasks(data, out_dir)

    if RUN_TRAJECTORY:
        out_dir = ADVANCED_OUT_DIR / "2_lung_lymphoid_trajectory"
        if AUTO_SKIP_EXISTING and has_any_files(out_dir) and (out_dir / "_done_trajectory.json").exists():
            print("[Skip] trajectory 已存在，跳过。")
        else:
            print("[3/6] 运行 Lung / Lymphoid trajectory + neighborhood")
            run_trajectory_tasks(data, out_dir)

    if RUN_EXTERNAL_VALIDATION:
        out_dir = ADVANCED_OUT_DIR / "3_external_validation"
        if AUTO_SKIP_EXISTING and has_any_files(out_dir) and (out_dir / "_done_external_validation.json").exists():
            print("[Skip] external validation 已存在，跳过。")
        else:
            print("[4/6] 导出 signature 并执行可用的 external validation")
            run_external_validation_tasks(signature_map, out_dir)

    if RUN_LUNG_DEPENDENCY_STATE:
        out_dir = ADVANCED_OUT_DIR / "4_lung_dependency_state_integration"
        if AUTO_SKIP_EXISTING and has_any_files(out_dir) and (out_dir / "_done_lung_dep_state.json").exists():
            print("[Skip] lung dependency-state integration 已存在，跳过。")
        else:
            print("[5/6] 打通 lung dependency 与状态")
            run_lung_dependency_state(data, out_dir)
            mark_done(out_dir, "lung_dep_state", {"n_candidates": len(LUNG_CANDIDATE_GENES)})

    if RUN_EXTRA_PAIRS:
        out_dir = ADVANCED_OUT_DIR / "5_extra_high_value_pairs"
        if AUTO_SKIP_EXISTING and has_any_files(out_dir) and (out_dir / "_done_extra_pairs.json").exists():
            print("[Skip] high-value extra pairs 已存在，跳过。")
        else:
            print("[6/6] 补跑高价值未深挖 pairs")
            run_extra_pair_focus(data, out_dir)

    summary = {
        "advanced_out_dir": str(ADVANCED_OUT_DIR),
        "analysis_dir": str(ANALYSIS_DIR),
        "deep_dive_dir": str(DEEP_DIVE_DIR),
        "lung_followup_dir": str(LUNG_FOLLOWUP_DIR),
        "external_validation_requires_external_files": True,
        "strongest_four": STRONGEST_FOUR,
        "extra_pairs": EXTRA_PAIRS,
        "lung_candidate_genes": LUNG_CANDIDATE_GENES,
    }
    with open(ADVANCED_OUT_DIR / "advanced_followup_summary.json", "w", encoding="utf-8") as f:
        json_dump_safe(summary, f, ensure_ascii=False, indent=2)

    print("\n==================== 完成 ====================")
    print("输出目录：", ADVANCED_OUT_DIR)
    print("1) bridge strict DE/classifier :", ADVANCED_OUT_DIR / "1_bridge_strict_de_and_classifier")
    print("2) trajectory                 :", ADVANCED_OUT_DIR / "2_lung_lymphoid_trajectory")
    print("3) external validation        :", ADVANCED_OUT_DIR / "3_external_validation")
    print("4) lung dep-state integration :", ADVANCED_OUT_DIR / "4_lung_dependency_state_integration")
    print("5) extra high-value pairs     :", ADVANCED_OUT_DIR / "5_extra_high_value_pairs")
    print("=============================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
