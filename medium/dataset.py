import json
import os
import pickle as pkl
import random
import shutil
from os import path
import urllib.request        # ★ 没有这行就会 NameError
import urllib.error
from urllib.request import urlretrieve

import networkx as nx
import numpy as np
import pandas as pd
import scipy
import scipy.io
import scipy.sparse as sp
import torch
import torch.nn.functional as F
import torch_geometric.transforms as T
from scipy.sparse import coo_matrix
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from data_utils import normalize_feat, rand_train_test_idx, split_data
from sklearn.preprocessing import label_binarize
from torch_geometric.datasets import Planetoid, Coauthor
from torch_geometric.datasets import TUDataset
from torch_geometric.utils import to_networkx
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import kneighbors_graph
DATAPATH = '../data/'


class NCDataset(object):
    def __init__(self, name, root=f'{DATAPATH}'):
        """
        based off of ogb NodePropPredDataset
        https://github.com/snap-stanford/ogb/blob/master/ogb/nodeproppred/dataset.py
        Gives torch tensors instead of numpy arrays
            - name (str): name of the dataset
            - root (str): root directory to store the dataset folder
            - meta_dict: dictionary that stores all the meta-information about data. Default is None,
                    but when something is passed, it uses its information. Useful for debugging for external contributers.

        Usage after construction:

        split_idx = dataset.get_idx_split()
        train_idx, valid_idx, test_idx = split_idx["train"], split_idx["valid"], split_idx["test"]
        graph, label = dataset[0]

        Where the graph is a dictionary of the following form:
        dataset.graph = {'edge_index': edge_index,
                         'edge_feat': None,
                         'node_feat': node_feat,
                         'num_nodes': num_nodes}
        For additional documentation, see OGB Library-Agnostic Loader https://ogb.stanford.edu/docs/nodeprop/

        """

        self.name = name  # original name, e.g., ogbn-proteins
        self.graph = {}
        self.label = None

    def get_idx_split(
            self,
            train_prop: float = 0.7,
            valid_prop: float = 0.15,
            split_type: str = "random",
            seed: int = 42):
        """
        若已有 self.split_idx 直接返回；
        否则按比例随机切分 (train_prop, valid_prop, 1-两者之和)。
        """
        # ---------- 兼容旧错误调用 ----------
        if isinstance(train_prop, str):
            # 老代码传的是 (split_type, train_prop, valid_prop)
            split_type, train_prop, valid_prop = train_prop, valid_prop, split_type

        # ---------- 已缓存 ----------
        if getattr(self, "split_idx", None) is not None:
            return self.split_idx

        # ---------- random split ----------
        if split_type == "random":
            ignore_negative = (self.name != "ogbn-proteins")
            train_idx, valid_idx, test_idx = rand_train_test_idx(
                self.label,
                train_prop=train_prop,
                valid_prop=valid_prop,
                ignore_negative=ignore_negative,

            )
            split_idx = {"train": train_idx, "valid": valid_idx, "test": test_idx}

        else:
            raise ValueError(f"未知 split_type: {split_type}")

        self.split_idx = split_idx
        return split_idx

    def __getitem__(self, idx):
        assert idx == 0, 'This dataset has only one graph'
        return self.graph, self.label

    def __len__(self):
        return 1

    def __repr__(self):
        return '{}({})'.format(self.__class__.__name__, len(self))


def load_nc_dataset(args):
    """ Loader for NCDataset
        Returns NCDataset
    """
    global DATAPATH

    #DATAPATH = args.data_dir
    dataname = args.dataset
    print('>> Loading dataset: {}'.format(dataname))

    if  dataname in ('cora', 'citeseer', 'pubmed'):
        dataset = load_planetoid_dataset(dataname, args.no_feat_norm)
    elif dataname == 'mini':
        dataset = load_mini_imagenet()
    elif dataname == 'HeartDisease':#医疗预测
        dataset = load_heart_disease_data()
    elif dataname == 'cancer':  # DepMap_cancer Cancer Dependency Map（癌症依赖图谱）
        dataset = load_cancer_dataset()#用于 疾病预测 的图数据集
    else:
        raise ValueError('Invalid dataname')
    return dataset


from sklearn.preprocessing import LabelEncoder


import os
import math
import random
import numpy as np
import pandas as pd
import torch

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors


def load_cancer_dataset(
    data_dir="../data/zijian/DepMap_cancer",
    dataset_name="depmap_pan_cancer_multiomics",
    label_col="OncotreeLineage",   # 或 "PrimaryDisease"
    id_col="ModelID",
        min_class_size=10,
        # --- 修改处：将这些设为 None 表示使用全部列 ---
        top_expr_genes=3000,
        top_cnv_genes=1500,
        top_mut_genes=800,
        top_fusion_genes=150,
        # ------------------------------------------
        k_nn=10,
        make_undirected=True,
        use_portal_cnv=False,
#        seed=42,
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        graph_scope="within_split",
        #graph_scope="all",
        standardize_continuous_only=True,
):
    """
    无泄漏版本：
      1) 先分层切分 train/val/test
      2) 只用 train 做特征筛选
      3) 只用 train 做标准化
      4) 默认只在各 split 内部构图，避免跨 split 信息泄漏

    使用文件：
      - Model.csv
      - Gene.csv                         (可选，不强依赖)
      - OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv
      - OmicsCNGeneWGS.csv              或 PortalOmicsCNGeneLog2.csv
      - OmicsSomaticMutationsMAF.maf
      - OmicsFusionFiltered.csv
      - OmicsInferredMolecularSubtypes.csv
    """

    # -----------------------------
    # 0. 随机种子
    # -----------------------------
    """
    def _seed_everything(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    _seed_everything(seed)
    """
    # -----------------------------
    # 1. 一些辅助函数
    # -----------------------------
    def _truthy_mask(series):
        return (
            series.astype(str)
            .str.strip()
            .str.lower()
            .isin({"true", "1", "yes", "y"})
        )

    def _select_default_rows(df, default_cols):
        for c in default_cols:
            if c in df.columns:
                mask = _truthy_mask(df[c])
                if mask.any():
                    return df.loc[mask].copy()
        return df.copy()

    def _get_numeric_feature_cols(df, exclude_cols):
        cols = [c for c in df.columns if c not in exclude_cols]
        cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
        return cols

    def _select_top_columns_by_train(df, train_ids, top_k, mode="var"):
        """
        增强版：如果 top_k 为 None，则直接返回全量数据
        """
        if df is None or df.shape[1] == 0:
            return df
        # 修改逻辑：如果 top_k 为 None 或者大于等于现有列数，跳过筛选
        if top_k is None or top_k >= df.shape[1]:
            print(f"  [Info] 跳过特征筛选，保留全部 {df.shape[1]} 个特征。")
            return df

        train_df = df.loc[train_ids]
        if mode == "var":
            score = train_df.var(axis=0)
        elif mode == "freq":
            score = train_df.sum(axis=0)
        else:
            raise ValueError(f"未知 mode: {mode}")

        score = score.fillna(-np.inf).sort_values(ascending=False)
        keep_cols = score.index[:top_k]
        return df.loc[:, keep_cols].copy()

    def _fit_standardizer(train_array):
        mean = train_array.mean(axis=0, keepdims=True)
        std = train_array.std(axis=0, keepdims=True)
        zero_std_mask = std < 1e-8
        std[zero_std_mask] = 1.0
        return mean, std, zero_std_mask

    def _apply_standardizer(array, mean, std, zero_std_mask):
        out = (array - mean) / std
        out[:, zero_std_mask[0]] = 0.0
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        return out.astype(np.float32)

    def _stratified_split_indices(y, train_ratio, val_ratio, test_ratio):
        total = train_ratio + val_ratio + test_ratio
        if not np.isclose(total, 1.0):
            raise ValueError(f"train/val/test 比例之和必须为 1.0，当前为 {total}")

        y = np.asarray(y)
        rng = np.random.RandomState()

        use_train = train_ratio > 0
        use_val = val_ratio > 0
        use_test = test_ratio > 0
        n_active_splits = int(use_train) + int(use_val) + int(use_test)

        class_counts = pd.Series(y).value_counts().sort_index()

        # 如果某个类别样本数少于非空 split 数，就不可能每个 split 都有这个类
        too_small = class_counts[class_counts < n_active_splits]
        if len(too_small) > 0:
            raise ValueError(
                f"对齐后仍有类别样本过少，无法分到所有非空 split：{too_small.to_dict()}。"
                f"请增大 min_class_size，或调整 train/val/test 比例。"
            )

        train_idx, val_idx, test_idx = [], [], []

        for cls in np.unique(y):
            cls_idx = np.where(y == cls)[0]
            rng.shuffle(cls_idx)
            n = len(cls_idx)

            # 按比例初步分配
            n_val = int(round(n * val_ratio)) if use_val else 0
            n_test = int(round(n * test_ratio)) if use_test else 0

            # 如果某个 split 非空，则尽量保证每个类至少分到 1 个
            if use_val:
                n_val = max(1, n_val)
            if use_test:
                n_test = max(1, n_test)

            # 训练集至少保留 1 个
            while n_val + n_test > n - 1:
                if n_test >= n_val and n_test > int(use_test):
                    n_test -= 1
                elif n_val > int(use_val):
                    n_val -= 1
                else:
                    break

            n_train = n - n_val - n_test
            if n_train < 1:
                raise ValueError(
                    f"类别 {cls} 的样本数为 {n}，在当前比例下无法保证 train 至少 1 个样本。"
                )

            test_part = cls_idx[:n_test]
            val_part = cls_idx[n_test:n_test + n_val]
            train_part = cls_idx[n_test + n_val:]

            train_idx.extend(train_part.tolist())
            val_idx.extend(val_part.tolist())
            test_idx.extend(test_part.tolist())

        train_idx = np.array(sorted(train_idx), dtype=int)
        val_idx = np.array(sorted(val_idx), dtype=int)
        test_idx = np.array(sorted(test_idx), dtype=int)

        return train_idx, val_idx, test_idx

    def _build_knn_edges(features, split_indices, k_nn, make_undirected=True, scope="within_split"):
        """
        scope:
          - "within_split": 只在 train / val / test 内部各自构图（推荐，无泄漏）
          - "all": 所有节点一起构图（transductive，可能引入跨 split 信息）
        """
        num_nodes = features.shape[0]
        row, col = [], []

        if scope == "all":
            groups = [np.arange(num_nodes)]
        elif scope == "within_split":
            groups = [split_indices["train"], split_indices["valid"], split_indices["test"]]
        else:
            raise ValueError(f"未知 graph_scope: {scope}")

        for group in groups:
            group = np.asarray(group, dtype=int)
            if len(group) <= 1:
                continue

            n_neighbors = min(k_nn + 1, len(group))
            nbrs = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine")
            nbrs.fit(features[group])
            _, local_indices = nbrs.kneighbors(features[group])

            for src_local, neigh_local_list in enumerate(local_indices):
                src_global = group[src_local]
                for dst_local in neigh_local_list:
                    if dst_local == src_local:
                        continue
                    dst_global = group[dst_local]
                    row.append(src_global)
                    col.append(dst_global)

        if len(row) == 0:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            return edge_index

        edge_index = torch.tensor([row, col], dtype=torch.long)

        if make_undirected:
            rev = edge_index[[1, 0], :]
            edge_index = torch.cat([edge_index, rev], dim=1)
            edge_np = edge_index.t().cpu().numpy()
            edge_np = np.unique(edge_np, axis=0)
            edge_index = torch.tensor(edge_np.T, dtype=torch.long)

        return edge_index

    # -----------------------------
    # 2. 文件路径
    # -----------------------------
    model_path = os.path.join(data_dir, "Model.csv")
    gene_path = os.path.join(data_dir, "Gene.csv")
    expr_path = os.path.join(data_dir, "OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv")
    cnv_wgs_path = os.path.join(data_dir, "OmicsCNGeneWGS.csv")
    cnv_portal_path = os.path.join(data_dir, "PortalOmicsCNGeneLog2.csv")
    maf_path = os.path.join(data_dir, "OmicsSomaticMutationsMAF.maf")
    fusion_path = os.path.join(data_dir, "OmicsFusionFiltered.csv")
    subtype_path = os.path.join(data_dir, "OmicsInferredMolecularSubtypes.csv")

    required = [model_path, expr_path, maf_path, fusion_path, subtype_path]
    if use_portal_cnv:
        required.append(cnv_portal_path)
    else:
        required.append(cnv_wgs_path)

    for p in required:
        if not os.path.exists(p):
            raise FileNotFoundError(f"缺少文件: {p}")

    # 可选
    gene_df = pd.read_csv(gene_path, low_memory=False) if os.path.exists(gene_path) else None


    # -----------------------------
    # 3. 读取标签
    # -----------------------------
    model_df = pd.read_csv(model_path)

    if id_col not in model_df.columns:
        raise ValueError(f"Model.csv 中缺少列: {id_col}")
    if label_col not in model_df.columns:
        raise ValueError(f"Model.csv 中缺少标签列: {label_col}")

    model_df = model_df[[id_col, label_col]].copy()
    model_df = model_df.dropna(subset=[id_col, label_col])
    model_df[id_col] = model_df[id_col].astype(str)
    model_df[label_col] = model_df[label_col].astype(str).str.strip()
    model_df = model_df[model_df[label_col] != ""]

    class_counts = model_df[label_col].value_counts()
    keep_classes = class_counts[class_counts >= min_class_size].index.tolist()
    model_df = model_df[model_df[label_col].isin(keep_classes)].reset_index(drop=True)

    if len(model_df) == 0:
        raise ValueError("过滤小类别后没有样本，请减小 min_class_size。")

    model_id_set = set(model_df[id_col].tolist())

    # -----------------------------
    # 4. 表达矩阵
    # -----------------------------
    expr_df = pd.read_csv(expr_path)
    if "ModelID" not in expr_df.columns:
        raise ValueError("表达文件中缺少 ModelID 列。")

    expr_df = _select_default_rows(expr_df, ["is_default_entry"])
    expr_df["ModelID"] = expr_df["ModelID"].astype(str)
    expr_df = expr_df[expr_df["ModelID"].isin(model_id_set)].copy()

    expr_meta_cols = {"ProfileID", "is_default_entry", "ModelID"}
    expr_gene_cols = _get_numeric_feature_cols(expr_df, expr_meta_cols)
    expr_df = expr_df.groupby("ModelID", as_index=True)[expr_gene_cols].mean()
    X_expr = expr_df.copy()

    # -----------------------------
    # 5. CNV
    # -----------------------------
    cnv_path = cnv_portal_path if use_portal_cnv else cnv_wgs_path
    cnv_df = pd.read_csv(cnv_path)

    if "ModelID" not in cnv_df.columns:
        raise ValueError(f"CNV 文件中缺少 ModelID 列: {cnv_path}")

    cnv_df["ModelID"] = cnv_df["ModelID"].astype(str)
    cnv_df = cnv_df[cnv_df["ModelID"].isin(model_id_set)].copy()
    cnv_df = _select_default_rows(
        cnv_df,
        ["is_default_entry", "IsDefaultEntryForModel", "IsDefaultEntryForMC"]
    )

    cnv_meta_cols = {
        "ProfileID", "ModelID", "is_default_entry",
        "IsDefaultEntryForModel", "IsDefaultEntryForMC", "ModelConditionID"
    }
    cnv_gene_cols = _get_numeric_feature_cols(cnv_df, cnv_meta_cols)
    cnv_df = cnv_df.groupby("ModelID", as_index=True)[cnv_gene_cols].mean()
    X_cnv = cnv_df.copy()

    # -----------------------------
    # 6. MAF -> 二值突变矩阵
    # -----------------------------
    maf_df = pd.read_csv(maf_path, sep="\t", low_memory=False)
    if "ModelID" not in maf_df.columns:
        raise ValueError("MAF 文件中缺少 ModelID 列。")

    gene_col = None
    for c in ["Hugo_Symbol", "Gene", "GeneSymbol"]:
        if c in maf_df.columns:
            gene_col = c
            break
    if gene_col is None:
        raise ValueError("MAF 文件中找不到基因列（Hugo_Symbol / Gene / GeneSymbol）。")

    maf_df["ModelID"] = maf_df["ModelID"].astype(str)
    maf_df = maf_df[maf_df["ModelID"].isin(model_id_set)].copy()
    maf_df = maf_df.dropna(subset=["ModelID", gene_col])

    maf_pair = maf_df[["ModelID", gene_col]].drop_duplicates().copy()
    maf_pair["value"] = 1.0
    mut_matrix = maf_pair.pivot_table(
        index="ModelID",
        columns=gene_col,
        values="value",
        aggfunc="max",
        fill_value=0.0
    )
    X_mut = mut_matrix.copy()

    # -----------------------------
    # 7. Fusion -> 二值矩阵
    # -----------------------------
    fusion_df = pd.read_csv(fusion_path)
    if "ModelID" not in fusion_df.columns:
        raise ValueError("Fusion 文件中缺少 ModelID 列。")

    fusion_df["ModelID"] = fusion_df["ModelID"].astype(str)
    fusion_df = fusion_df[fusion_df["ModelID"].isin(model_id_set)].copy()

    fusion_name_col = None
    for c in ["FusionName", "Fusion", "FusionGene", "FusionGenes"]:
        if c in fusion_df.columns:
            fusion_name_col = c
            break

    if fusion_name_col is None:
        left_col, right_col = None, None
        for c in ["LeftGene", "Gene1", "GeneA"]:
            if c in fusion_df.columns:
                left_col = c
                break
        for c in ["RightGene", "Gene2", "GeneB"]:
            if c in fusion_df.columns:
                right_col = c
                break

        if left_col is not None and right_col is not None:
            fusion_df["FusionNameTmp"] = (
                fusion_df[left_col].astype(str) + "--" + fusion_df[right_col].astype(str)
            )
            fusion_name_col = "FusionNameTmp"

    if fusion_name_col is not None:
        fusion_df = fusion_df.dropna(subset=["ModelID", fusion_name_col])
        fusion_pair = fusion_df[["ModelID", fusion_name_col]].drop_duplicates().copy()
        fusion_pair["value"] = 1.0
        fusion_matrix = fusion_pair.pivot_table(
            index="ModelID",
            columns=fusion_name_col,
            values="value",
            aggfunc="max",
            fill_value=0.0
        )
        X_fusion = fusion_matrix.copy()
    else:
        X_fusion = pd.DataFrame(index=sorted(model_id_set))

    # -----------------------------
    # 8. 分子亚型
    # -----------------------------
    subtype_df = pd.read_csv(subtype_path)

    if "ModelID" in subtype_df.columns:
        subtype_df["ModelID"] = subtype_df["ModelID"].astype(str)
        subtype_df = subtype_df[subtype_df["ModelID"].isin(model_id_set)].copy()
        subtype_df = subtype_df.groupby("ModelID", as_index=True).max()
    else:
        first_col = subtype_df.columns[0]
        subtype_df[first_col] = subtype_df[first_col].astype(str)
        subtype_df = subtype_df.rename(columns={first_col: "ModelID"})
        subtype_df = subtype_df[subtype_df["ModelID"].isin(model_id_set)].copy()
        subtype_df = subtype_df.groupby("ModelID", as_index=True).max()

    for c in subtype_df.columns:
        if subtype_df[c].dtype == bool:
            subtype_df[c] = subtype_df[c].astype(float)
        elif subtype_df[c].dtype == object:
            subtype_df[c] = subtype_df[c].astype(str).str.lower().map(
                {"true": 1.0, "false": 0.0, "yes": 1.0, "no": 0.0}
            )

    subtype_df = subtype_df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    X_subtype = subtype_df.copy()

    # -----------------------------
    # 9. 对齐共同 ModelID
    # 至少要求 label + expr + cnv 存在
    # -----------------------------
    # -----------------------------
    # 9. 对齐共同 ModelID
    # 至少要求 label + expr + cnv 存在
    # -----------------------------
    common_ids = set(model_df[id_col].astype(str))
    common_ids &= set(X_expr.index.astype(str))
    common_ids &= set(X_cnv.index.astype(str))

    if len(common_ids) == 0:
        raise ValueError("标签 / 表达 / CNV 没有共同的 ModelID。")

    common_ids = sorted(common_ids)

    model_df = model_df.set_index(id_col).loc[common_ids].reset_index()
    X_expr = X_expr.reindex(common_ids).fillna(0.0)
    X_cnv = X_cnv.reindex(common_ids).fillna(0.0)
    X_mut = X_mut.reindex(common_ids).fillna(0.0)
    X_fusion = X_fusion.reindex(common_ids).fillna(0.0)
    X_subtype = X_subtype.reindex(common_ids).fillna(0.0)

    # -----------------------------
    # 9.5 对齐后再次过滤小类（关键修复）
    # -----------------------------
    aligned_class_counts = model_df[label_col].value_counts()
    keep_classes_after_align = aligned_class_counts[
        aligned_class_counts >= min_class_size
        ].index.tolist()

    model_df = model_df[model_df[label_col].isin(keep_classes_after_align)].copy().reset_index(drop=True)

    if len(model_df) == 0:
        raise ValueError(
            "对齐表达/CNV后，所有类别样本数都小于 min_class_size。"
            "请减小 min_class_size。"
        )

    # 用过滤后的 model_df 重新确定最终 common_ids
    common_ids = model_df[id_col].astype(str).tolist()

    X_expr = X_expr.reindex(common_ids).fillna(0.0)
    X_cnv = X_cnv.reindex(common_ids).fillna(0.0)
    X_mut = X_mut.reindex(common_ids).fillna(0.0)
    X_fusion = X_fusion.reindex(common_ids).fillna(0.0)
    X_subtype = X_subtype.reindex(common_ids).fillna(0.0)

    # -----------------------------
    # 10. 标签编码 + 先做分层切分
    # -----------------------------
    le = LabelEncoder()
    y = le.fit_transform(model_df[label_col].values)

    try:
        train_idx_np, valid_idx_np, test_idx_np = _stratified_split_indices(
            y=y,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,

        )
    except ValueError as e:
        raise ValueError(
            f"分层切分失败：{e}\n"
            f"建议增大 min_class_size，或调整 train/val/test 比例。"
        )

    train_ids = model_df.iloc[train_idx_np][id_col].astype(str).tolist()

    # -----------------------------
    # 11. 只用 train 做特征筛选
    # -----------------------------
    X_expr = _select_top_columns_by_train(X_expr, train_ids, top_expr_genes, mode="var")
    X_cnv = _select_top_columns_by_train(X_cnv, train_ids, top_cnv_genes, mode="var")
    X_mut = _select_top_columns_by_train(X_mut, train_ids, top_mut_genes, mode="freq")
    X_fusion = _select_top_columns_by_train(X_fusion, train_ids, top_fusion_genes, mode="freq")

    # -----------------------------
    # 12. 拼接特征
    # -----------------------------
    X_expr.columns = [f"expr::{c}" for c in X_expr.columns]
    X_cnv.columns = [f"cnv::{c}" for c in X_cnv.columns]
    X_mut.columns = [f"mut::{c}" for c in X_mut.columns]
    X_fusion.columns = [f"fusion::{c}" for c in X_fusion.columns]
    X_subtype.columns = [f"subtype::{c}" for c in X_subtype.columns]

    feat_df = pd.concat([X_expr, X_cnv, X_mut, X_fusion, X_subtype], axis=1).fillna(0.0)

    # -----------------------------
    # 13. 只用 train 做标准化
    # 默认只标准化连续模态：expr/cnv/subtype
    # mut/fusion 保持 0/1
    # -----------------------------
    if standardize_continuous_only:
        continuous_cols = [
            c for c in feat_df.columns
            if c.startswith("expr::") or c.startswith("cnv::") or c.startswith("subtype::")
        ]
        binary_cols = [c for c in feat_df.columns if c not in continuous_cols]

        cont_array = feat_df[continuous_cols].to_numpy(dtype=np.float32) if len(continuous_cols) > 0 else np.zeros((len(feat_df), 0), dtype=np.float32)
        bin_array = feat_df[binary_cols].to_numpy(dtype=np.float32) if len(binary_cols) > 0 else np.zeros((len(feat_df), 0), dtype=np.float32)

        if cont_array.shape[1] > 0:
            mean, std, zero_std_mask = _fit_standardizer(cont_array[train_idx_np])
            cont_array = _apply_standardizer(cont_array, mean, std, zero_std_mask)

        features = np.concatenate([cont_array, bin_array], axis=1).astype(np.float32)
        feature_names = continuous_cols + binary_cols
    else:
        full_array = feat_df.to_numpy(dtype=np.float32)
        mean, std, zero_std_mask = _fit_standardizer(full_array[train_idx_np])
        features = _apply_standardizer(full_array, mean, std, zero_std_mask)
        feature_names = feat_df.columns.tolist()

    num_nodes = features.shape[0]
    labels = torch.tensor(y, dtype=torch.long)

    # -----------------------------
    # 14. 无泄漏构图
    # 默认只在各 split 内部构图
    # -----------------------------
    split_indices = {
        "train": train_idx_np,
        "valid": valid_idx_np,
        "test": test_idx_np,
    }

    edge_index = _build_knn_edges(
        features=features,
        split_indices=split_indices,
        k_nn=k_nn,
        make_undirected=make_undirected,
        scope=graph_scope,
    )

    # -----------------------------
    # 15. 构建 NCDataset
    # -----------------------------
    dataset = NCDataset(dataset_name)
    dataset.graph = {
        "edge_index": edge_index,
        "edge_feat": None,
        "node_feat": torch.tensor(features, dtype=torch.float),
        "num_nodes": num_nodes,
    }
    dataset.label = labels

    dataset.class_names = list(le.classes_)
    dataset.model_ids = common_ids
    dataset.feature_names = feature_names
    dataset.gene_df = gene_df

    fixed_split = {
        "train": torch.tensor(train_idx_np, dtype=torch.long),
        "valid": torch.tensor(valid_idx_np, dtype=torch.long),
        "test": torch.tensor(test_idx_np, dtype=torch.long),
    }

    dataset.train_idx = fixed_split["train"]
    dataset.valid_idx = fixed_split["valid"]
    dataset.test_idx = fixed_split["test"]
    dataset._fixed_split = fixed_split

    def _get_fixed_idx_split(*args, **kwargs):
        return dataset._fixed_split

    dataset.get_idx_split = _get_fixed_idx_split

    # 调试信息
    dataset.split_summary = {
        "num_nodes": int(num_nodes),
        "num_features": int(features.shape[1]),
        "num_classes": int(len(le.classes_)),
        "train_size": int(len(train_idx_np)),
        "valid_size": int(len(valid_idx_np)),
        "test_size": int(len(test_idx_np)),
        "train_class_counts": model_df.iloc[train_idx_np][label_col].value_counts().to_dict(),
        "valid_class_counts": model_df.iloc[valid_idx_np][label_col].value_counts().to_dict(),
        "test_class_counts": model_df.iloc[test_idx_np][label_col].value_counts().to_dict(),
        "graph_scope": graph_scope,
    }

    return dataset


def bin_feat(feat, bins):
    digitized = np.digitize(feat, bins)
    return digitized - digitized.min()


def load_planetoid_dataset(name, no_feat_norm=False):
    # import pdb
    # pdb.set_trace()
    if not no_feat_norm:
        transform = T.NormalizeFeatures()
        torch_dataset = Planetoid(root=f'{DATAPATH}/Planetoid',
                                  name=name, transform=transform)
    else:
        torch_dataset = Planetoid(root=f'{DATAPATH}/Planetoid', name=name)
    data = torch_dataset[0]

    edge_index = data.edge_index
    node_feat = data.x
    label = data.y
    num_nodes = data.num_nodes
    print(f"Num nodes: {num_nodes}")

    dataset = NCDataset(name)

    dataset.train_idx = torch.where(data.train_mask)[0]
    dataset.valid_idx = torch.where(data.val_mask)[0]
    dataset.test_idx = torch.where(data.test_mask)[0]

    dataset.graph = {'edge_index': edge_index,
                     'node_feat': node_feat,
                     'edge_feat': None,
                     'num_nodes': num_nodes}
    dataset.label = label

    return dataset


def load_geom_gcn_dataset(name):
    # graph_adjacency_list_file_path = '../../data/geom-gcn/{}/out1_graph_edges.txt'.format(
    #     name)
    # graph_node_features_and_labels_file_path = '../../data/geom-gcn/{}/out1_node_feature_label.txt'.format(
    #     name)
    graph_adjacency_list_file_path = os.path.join(DATAPATH, 'geom-gcn/{}/out1_graph_edges.txt'.format(name))
    graph_node_features_and_labels_file_path = os.path.join(DATAPATH,
                                                            'geom-gcn/{}/out1_node_feature_label.txt'.format(name))

    G = nx.DiGraph()
    graph_node_features_dict = {}
    graph_labels_dict = {}

    if name == 'film':
        with open(graph_node_features_and_labels_file_path) as graph_node_features_and_labels_file:
            graph_node_features_and_labels_file.readline()
            for line in graph_node_features_and_labels_file:
                line = line.rstrip().split('\t')
                assert (len(line) == 3)
                assert (int(line[0]) not in graph_node_features_dict and int(
                    line[0]) not in graph_labels_dict)
                feature_blank = np.zeros(932, dtype=np.uint8)
                feature_blank[np.array(
                    line[1].split(','), dtype=np.uint16)] = 1
                graph_node_features_dict[int(line[0])] = feature_blank
                graph_labels_dict[int(line[0])] = int(line[2])
    else:
        with open(graph_node_features_and_labels_file_path) as graph_node_features_and_labels_file:
            graph_node_features_and_labels_file.readline()
            for line in graph_node_features_and_labels_file:
                line = line.rstrip().split('\t')
                assert (len(line) == 3)
                assert (int(line[0]) not in graph_node_features_dict and int(
                    line[0]) not in graph_labels_dict)
                graph_node_features_dict[int(line[0])] = np.array(
                    line[1].split(','), dtype=np.uint8)
                graph_labels_dict[int(line[0])] = int(line[2])

    with open(graph_adjacency_list_file_path) as graph_adjacency_list_file:
        graph_adjacency_list_file.readline()
        for line in graph_adjacency_list_file:
            line = line.rstrip().split('\t')
            assert (len(line) == 2)
            if int(line[0]) not in G:
                G.add_node(int(line[0]), features=graph_node_features_dict[int(line[0])],
                           label=graph_labels_dict[int(line[0])])
            if int(line[1]) not in G:
                G.add_node(int(line[1]), features=graph_node_features_dict[int(line[1])],
                           label=graph_labels_dict[int(line[1])])
            G.add_edge(int(line[0]), int(line[1]))

    adj = nx.adjacency_matrix(G, sorted(G.nodes()))
    adj = sp.coo_matrix(adj)
    adj = adj + sp.eye(adj.shape[0])
    adj = adj.tocoo().astype(np.float32)
    features = np.array(
        [features for _, features in sorted(G.nodes(data='features'), key=lambda x: x[0])])
    labels = np.array(
        [label for _, label in sorted(G.nodes(data='label'), key=lambda x: x[0])])
    print(features.shape)

    def preprocess_features(feat):
        """Row-normalize feature matrix and convert to tuple representation"""
        rowsum = np.array(feat.sum(1))
        rowsum = (rowsum == 0) * 1 + rowsum
        r_inv = np.power(rowsum, -1).flatten()
        r_inv[np.isinf(r_inv)] = 0.
        r_mat_inv = sp.diags(r_inv)
        feat = r_mat_inv.dot(feat)
        return feat

    features = preprocess_features(features)

    edge_index = torch.from_numpy(
        np.vstack((adj.row, adj.col)).astype(np.int64))
    node_feat = torch.FloatTensor(features)
    labels = torch.LongTensor(labels)
    num_nodes = node_feat.shape[0]
    print(f"Num nodes: {num_nodes}")

    dataset = NCDataset(name)

    dataset.graph = {'edge_index': edge_index,
                     'node_feat': node_feat,
                     'edge_feat': None,
                     'num_nodes': num_nodes}
    dataset.label = labels

    return dataset



def load_mini_imagenet():
    import pickle as pkl

    dataset = NCDataset('mini_imagenet')
    DATAPATH="../data/"
    data = pkl.load(open(os.path.join(DATAPATH, 'mini_imagenet/mini_imagenet.pkl'), 'rb'))
    x_train = data['x_train']
    x_val = data['x_val']
    x_test = data['x_test']
    y_train = data['y_train']
    y_val = data['y_val']
    y_test = data['y_test']

    features = torch.cat((x_train, x_val, x_test), dim=0)
    labels = np.concatenate((y_train, y_val, y_test))
    num_nodes = features.shape[0]

    dataset.graph = {'edge_index': None,
                     'edge_feat': None,
                     'node_feat': features,
                     'num_nodes': num_nodes}
    dataset.label = torch.LongTensor(labels)
    return dataset



def build_knn_graph(features, k=5):
    adj = kneighbors_graph(features, n_neighbors=k, mode='connectivity', include_self=False)
    adj = adj + adj.T  # 对称化
    adj.setdiag(0)
    edge_index = torch.tensor(np.vstack(adj.nonzero()), dtype=torch.long)
    return edge_index


DATA_ROOT = "../data/zijian"



def load_heart_disease_data():
    dataset_str = 'HeartDisease'
    local_path = os.path.join(DATA_ROOT, 'heart.csv')
    url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data'
    columns = ['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal','target']

    if not os.path.exists(local_path):
        df = pd.read_csv(url, names=columns)
        df.to_csv(local_path, index=False)
    else:
        df = pd.read_csv(local_path)

    df.replace('?', np.nan, inplace=True)
    df = df.dropna().astype(float)
    df['target'] = (df['target'] > 0).astype(int)

    features = StandardScaler().fit_transform(df.drop(columns=['target']))
    labels = df['target'].values

    edge_index = build_knn_graph(features)
    features = sp.csr_matrix(features)
    num_nodes = features.shape[0]

    dataset = NCDataset(dataset_str)
    dataset.graph = {
        'edge_index': edge_index,
        'edge_feat': None,
        'node_feat': torch.tensor(features.toarray(), dtype=torch.float),
        'num_nodes': num_nodes
    }
    dataset.label = torch.tensor(labels, dtype=torch.long)

    split = dataset.get_idx_split()
    dataset.train_idx = split['train']
    dataset.valid_idx = split['valid']
    dataset.test_idx = split['test']
    return dataset



def _safe_load_coauthor(name: str):
    """
    可靠地加载 PyG Coauthor 数据（root=DATA_DIR）。
    如遇到损坏的 raw/processed 缓存，会清理后重试一次。
    """
    transform = T.NormalizeFeatures()
    try:
        return Coauthor(root=DATA_DIR, name=name, transform=transform)
    except (pickle.UnpicklingError, EOFError, ValueError) as e:
        # 清理损坏缓存并重试
        base = os.path.join(DATA_DIR, name)
        for sub in ["raw", "processed"]:
            shutil.rmtree(os.path.join(base, sub), ignore_errors=True)
        return Coauthor(root=DATA_DIR, name=name, transform=transform)


def _build_nc_dataset(name: str, torch_data, split_npz_path: str):
    edge_index = torch_data.edge_index
    node_feat = torch_data.x
    label = torch_data.y
    num_nodes = int(torch_data.num_nodes)

    tr_mask, va_mask, te_mask, tr_idx, va_idx, te_idx = _load_splits(split_npz_path, num_nodes)

    dataset = NCDataset(name)
    dataset.graph = {
        "edge_index": edge_index,
        "node_feat": node_feat,
        "edge_feat": None,
        "num_nodes": num_nodes,
    }
    dataset.label = label
    dataset.train_mask, dataset.val_mask, dataset.test_mask = tr_mask, va_mask, te_mask
    dataset.train_idx,  dataset.val_idx,  dataset.test_idx  = tr_idx,  va_idx,  te_idx
    try:
        dataset.num_classes = int(label.max().item() + 1)
    except Exception:
        pass
    return dataset


def _manual_stratified_split(
    y: np.ndarray,
    train_prop: float = 0.8,
    valid_prop: float = 0.1,
    seed: int = 42,
):
    """
    Robust stratified split for long-tail labels.
    """
    assert 0 < train_prop < 1
    assert 0 <= valid_prop < 1
    assert train_prop + valid_prop < 1

    rng = np.random.RandomState(seed)
    train_idx, valid_idx, test_idx = [], [], []

    classes = np.unique(y)
    for cls in classes:
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n = len(idx)

        if n == 1:
            train_n, valid_n, test_n = 1, 0, 0
        elif n == 2:
            train_n, valid_n, test_n = 1, 0, 1
        else:
            train_n = int(round(n * train_prop))
            valid_n = int(round(n * valid_prop))

            train_n = max(train_n, 1)
            test_n = n - train_n - valid_n

            if test_n <= 0:
                test_n = 1
                if valid_n > 0:
                    valid_n -= 1
                else:
                    train_n -= 1

            if valid_prop > 0 and n >= 10 and valid_n == 0:
                valid_n = 1
                if train_n > test_n:
                    train_n -= 1
                else:
                    test_n -= 1

            while train_n + valid_n + test_n > n:
                if train_n >= valid_n and train_n >= test_n and train_n > 1:
                    train_n -= 1
                elif valid_n > 0:
                    valid_n -= 1
                else:
                    test_n -= 1

            while train_n + valid_n + test_n < n:
                train_n += 1

        train_idx.extend(idx[:train_n].tolist())
        valid_idx.extend(idx[train_n:train_n + valid_n].tolist())
        test_idx.extend(idx[train_n + valid_n:].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(valid_idx)
    rng.shuffle(test_idx)

    return {
        "train": torch.tensor(train_idx, dtype=torch.long),
        "valid": torch.tensor(valid_idx, dtype=torch.long),
        "test": torch.tensor(test_idx, dtype=torch.long),
    }


def _build_split_aware_bipartite_graph(
    X_bin: np.ndarray,
    split_codes: np.ndarray,
    graph_mode: str = "within_split",
    min_symptom_samples: int = 2,
    max_symptom_samples: int = 5000,
    max_symptom_ratio: float = 0.20,
    use_idf: bool = True,
    self_loop_weight: float = 1.0,
):
    """
    Build a patient-symptom bipartite graph.

    Complexity is roughly O(number_of_active_symptoms), much cheaper than patient-patient kNN.

    graph_mode:
        - "within_split":
            use split-specific symptom nodes:
            train patients only connect to train symptom nodes
            valid patients only connect to valid symptom nodes
            test patients only connect to test symptom nodes
            -> avoids cross-split leakage

        - "full_transductive":
            all patients share one global symptom-node set
            -> transductive benchmark mode
    """
    num_patients, num_symptoms = X_bin.shape

    if graph_mode not in {"within_split", "full_transductive"}:
        raise ValueError("graph_mode must be 'within_split' or 'full_transductive'")

    edge_src = []
    edge_dst = []
    edge_w = []

    symptom_node_features = []
    symptom_node_meta = []

    next_node_id = num_patients

    def add_edge(u: int, v: int, w: float):
        edge_src.append(u)
        edge_dst.append(v)
        edge_w.append(float(w))

    def process_group(patient_indices: np.ndarray, split_name: str):
        nonlocal next_node_id, symptom_node_features, symptom_node_meta

        if len(patient_indices) == 0:
            return

        Xg = X_bin[patient_indices]
        group_size = Xg.shape[0]

        symptom_df = Xg.sum(axis=0).astype(np.int64)

        ratio_cap = int(max_symptom_ratio * group_size) if max_symptom_ratio is not None else group_size
        abs_cap = max_symptom_samples if max_symptom_samples is not None else group_size
        max_df = min(max(2, ratio_cap), abs_cap)

        keep_symptom = (symptom_df >= min_symptom_samples) & (symptom_df <= max_df)
        keep_ids = np.where(keep_symptom)[0]

        if use_idf:
            idf = np.log((group_size + 1.0) / (symptom_df + 1.0)) + 1.0
        else:
            idf = np.ones(num_symptoms, dtype=np.float32)

        symptom_to_node = {}
        for s in keep_ids:
            s = int(s)
            symptom_to_node[s] = next_node_id

            one_hot = np.zeros(num_symptoms, dtype=np.float32)
            one_hot[s] = 1.0
            symptom_node_features.append(one_hot)
            symptom_node_meta.append((split_name, s))

            next_node_id += 1

        for local_i, patient_global_id in enumerate(patient_indices):
            active = np.flatnonzero(Xg[local_i] > 0)

            for s in active:
                s = int(s)
                if s not in symptom_to_node:
                    continue

                symptom_node_id = symptom_to_node[s]
                w = float(idf[s])

                add_edge(int(patient_global_id), symptom_node_id, w)
                add_edge(symptom_node_id, int(patient_global_id), w)

    if graph_mode == "full_transductive":
        process_group(np.arange(num_patients), split_name="global")
    else:
        process_group(np.where(split_codes == 0)[0], split_name="train")
        process_group(np.where(split_codes == 1)[0], split_name="valid")
        process_group(np.where(split_codes == 2)[0], split_name="test")

    # node features:
    # - patient nodes: original symptom vectors
    # - symptom nodes: one-hot feature for the corresponding symptom
    patient_node_feat = X_bin.astype(np.float32)
    if len(symptom_node_features) > 0:
        symptom_node_feat = np.stack(symptom_node_features, axis=0).astype(np.float32)
        node_feat = np.concatenate([patient_node_feat, symptom_node_feat], axis=0)
    else:
        symptom_node_feat = np.zeros((0, num_symptoms), dtype=np.float32)
        node_feat = patient_node_feat

    num_nodes = node_feat.shape[0]

    # self-loops
    for i in range(num_nodes):
        add_edge(i, i, self_loop_weight)

    edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long).contiguous()
    edge_weight = torch.tensor(edge_w, dtype=torch.float32)

    graph_meta = {
        "num_patients": int(num_patients),
        "num_symptoms_raw": int(num_symptoms),
        "num_symptom_nodes": int(symptom_node_feat.shape[0]),
        "num_total_nodes": int(num_nodes),
        "graph_mode": graph_mode,
    }

    return (
        torch.tensor(node_feat, dtype=torch.float32),
        edge_index,
        edge_weight,
        graph_meta,
        symptom_node_meta,
    )
import os
import random

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder

import os
import random

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder


# ---------------------------------------------------------------------
# Optional fallback dataset class.
# ---------------------------------------------------------------------
if "MultiSymptomsDataset" not in globals():
    class MultiSymptomsDataset:
        def __init__(self, name="MultiSymptoms"):
            self.name = name

        def get_idx_split(self, train_prop=0.8, valid_prop=0.1, seed=None):
            if not hasattr(self, "label"):
                raise AttributeError("Dataset has no attribute 'label'. Call loader first.")
            if seed is None:
                seed = np.random.randint(0, 1_000_000)

            y = self.label.detach().cpu().numpy()
            if y.ndim != 1:
                raise ValueError("label must be 1-D")
            if np.any(y < 0):
                y = y[y >= 0]

            return _manual_stratified_split(
                y=y,
                train_prop=train_prop,
                valid_prop=valid_prop,
                seed=seed,
            )



def _detect_label_column(df: pd.DataFrame) -> str:
    candidate_label_cols = [
        "disease", "Disease",
        "label", "Label",
        "target", "Target",
        "diagnosis", "Diagnosis",
        "prognosis", "Prognosis",
        "outcome", "Outcome",
    ]
    for col in candidate_label_cols:
        if col in df.columns:
            return col
    return df.columns[0]


def _coerce_feature_df(feature_df: pd.DataFrame) -> pd.DataFrame:
    out_cols = {}

    for col in feature_df.columns:
        s = feature_df[col]
        x = pd.to_numeric(s, errors="coerce")
        out_cols[col] = x

    out = pd.DataFrame(out_cols, index=feature_df.index)
    return out



def _stratified_subsample_indices_with_min_per_class(
    y: np.ndarray,
    n_samples: int,
    min_per_class: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    n_total = len(y)
    if n_samples is None or n_samples >= n_total:
        return np.arange(n_total)

    rng = np.random.RandomState(seed)
    classes, counts = np.unique(y, return_counts=True)
    num_classes = len(classes)

    if np.any(counts < min_per_class):
        too_small = classes[counts < min_per_class]
        raise ValueError(
            f"Some classes have fewer than min_per_class={min_per_class} samples in full data: {too_small.tolist()}"
        )

    if n_samples < num_classes * min_per_class:
        raise ValueError(
            f"sample_n={n_samples} is too small for {num_classes} classes with "
            f"min_per_class={min_per_class}. Need at least {num_classes * min_per_class}."
        )

    take = np.full(num_classes, min_per_class, dtype=int)
    remaining = n_samples - take.sum()

    surplus_capacity = counts - take
    total_surplus = surplus_capacity.sum()

    if remaining > 0 and total_surplus > 0:
        quotas = surplus_capacity / total_surplus * remaining
        extra = np.floor(quotas).astype(int)
        extra = np.minimum(extra, surplus_capacity)
        take += extra

        current = take.sum()
        if current < n_samples:
            frac = quotas - np.floor(quotas)
            order = np.argsort(-frac)
            ptr = 0
            while current < n_samples:
                c = order[ptr % len(order)]
                if take[c] < counts[c]:
                    take[c] += 1
                    current += 1
                ptr += 1

    selected = []
    for cls, n_take in zip(classes, take):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        selected.append(idx[:n_take])

    selected = np.concatenate(selected)
    rng.shuffle(selected)
    return np.sort(selected)


def _manual_stratified_split(
    y: np.ndarray,
    train_prop: float = 0.8,
    valid_prop: float = 0.1,
    seed: int = 42,
):
    assert 0 < train_prop < 1
    assert 0 <= valid_prop < 1
    assert train_prop + valid_prop < 1

    rng = np.random.RandomState(seed)
    train_idx, valid_idx, test_idx = [], [], []

    classes = np.unique(y)
    for cls in classes:
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n = len(idx)

        if n == 1:
            train_n, valid_n, test_n = 1, 0, 0
        elif n == 2:
            train_n, valid_n, test_n = 1, 0, 1
        else:
            train_n = int(round(n * train_prop))
            valid_n = int(round(n * valid_prop))

            train_n = max(train_n, 1)
            test_n = n - train_n - valid_n

            if test_n <= 0:
                test_n = 1
                if valid_n > 0:
                    valid_n -= 1
                else:
                    train_n -= 1

            if valid_prop > 0 and n >= 10 and valid_n == 0:
                valid_n = 1
                if train_n > test_n:
                    train_n -= 1
                else:
                    test_n -= 1

            while train_n + valid_n + test_n > n:
                if train_n >= valid_n and train_n >= test_n and train_n > 1:
                    train_n -= 1
                elif valid_n > 0:
                    valid_n -= 1
                else:
                    test_n -= 1

            while train_n + valid_n + test_n < n:
                train_n += 1

        train_idx.extend(idx[:train_n].tolist())
        valid_idx.extend(idx[train_n:train_n + valid_n].tolist())
        test_idx.extend(idx[train_n + valid_n:].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(valid_idx)
    rng.shuffle(test_idx)

    return {
        "train": torch.tensor(train_idx, dtype=torch.long),
        "valid": torch.tensor(valid_idx, dtype=torch.long),
        "test": torch.tensor(test_idx, dtype=torch.long),
    }


def _build_knn_graph(
    X: np.ndarray,
    split_codes: np.ndarray,
    k: int = 10,
    graph_mode: str = "within_split",
    metric: str = "cosine",
    self_loop_weight: float = 1.0,
):
    """
    Build a patient-patient kNN graph.
    graph_mode:
      - within_split: build separate kNN graph inside train/valid/test
      - full_transductive: build one kNN graph on all nodes
    """
    num_nodes = X.shape[0]
    edge_set = {}

    def add_edge(u: int, v: int, w: float):
        key = (u, v)
        prev = edge_set.get(key, None)
        if prev is None or w > prev:
            edge_set[key] = w

    if graph_mode not in {"within_split", "full_transductive"}:
        raise ValueError("graph_mode must be 'within_split' or 'full_transductive'")

    if graph_mode == "full_transductive":
        groups = [np.arange(num_nodes)]
    else:
        groups = [
            np.where(split_codes == 0)[0],
            np.where(split_codes == 1)[0],
            np.where(split_codes == 2)[0],
        ]

    for group_idx in groups:
        if len(group_idx) == 0:
            continue

        Xg = X[group_idx]
        n_g = len(group_idx)
        n_neighbors = min(k + 1, n_g)  # include self

        nbrs = NearestNeighbors(
            n_neighbors=n_neighbors,
            metric=metric,
            algorithm="brute",
        )
        nbrs.fit(Xg)
        distances, indices = nbrs.kneighbors(Xg)

        for i_local in range(n_g):
            u = int(group_idx[i_local])

            for dist, j_local in zip(distances[i_local], indices[i_local]):
                v = int(group_idx[int(j_local)])
                if u == v:
                    continue

                if metric == "cosine":
                    sim = float(1.0 - dist)
                else:
                    sim = float(1.0 / (1.0 + dist))

                add_edge(u, v, sim)
                add_edge(v, u, sim)

    for i in range(num_nodes):
        add_edge(i, i, self_loop_weight)

    edges = np.array(list(edge_set.keys()), dtype=np.int64)
    weights = np.array(list(edge_set.values()), dtype=np.float32)

    edge_index = torch.from_numpy(edges.T).long().contiguous()
    edge_weight = torch.from_numpy(weights).float()
    return edge_index, edge_weight

def _drop_classes_below_min_count(
    df: pd.DataFrame,
    label_col: str,
    min_count_per_class: int,
    feature_df: pd.DataFrame = None,
):
    """
    删除所有样本数 < min_count_per_class 的类别。
    如果传入 feature_df，会同步过滤，保证行对齐。
    """
    labels_str = df[label_col].astype(str).str.strip()
    label_counts = labels_str.value_counts()

    keep_labels = label_counts[label_counts >= min_count_per_class].index
    removed_labels = label_counts[label_counts < min_count_per_class].index.tolist()

    keep_mask = labels_str.isin(keep_labels)

    df = df.loc[keep_mask].reset_index(drop=True)
    if feature_df is not None:
        feature_df = feature_df.loc[keep_mask].reset_index(drop=True)

    return df, feature_df, removed_labels


def _stratified_subsample_indices(
    y: np.ndarray,
    n_samples: int,
    seed: int = 42,
) -> np.ndarray:
    n_total = len(y)
    if n_samples is None or n_samples >= n_total:
        return np.arange(n_total)

    rng = np.random.RandomState(seed)
    classes, counts = np.unique(y, return_counts=True)
    num_classes = len(classes)

    if n_samples < num_classes:
        raise ValueError(
            f"sample_n={n_samples} is smaller than number of classes={num_classes}, "
            f"cannot perform stratified sampling."
        )

    quotas = counts / counts.sum() * n_samples
    take = np.floor(quotas).astype(int)
    take = np.maximum(take, 1)
    take = np.minimum(take, counts)

    current = int(take.sum())

    while current > n_samples:
        reducible = np.where(take > 1)[0]
        if len(reducible) == 0:
            break
        c = reducible[np.argmax(take[reducible])]
        take[c] -= 1
        current -= 1

    if current < n_samples:
        frac = quotas - np.floor(quotas)
        order = np.argsort(-frac)
        ptr = 0
        while current < n_samples:
            c = order[ptr % len(order)]
            if take[c] < counts[c]:
                take[c] += 1
                current += 1
            ptr += 1

    selected = []
    for cls, n_take in zip(classes, take):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        selected.append(idx[:n_take])

    selected = np.concatenate(selected)
    rng.shuffle(selected)
    return np.sort(selected)





if __name__ == '__main__':
    # load_airport()
    # load_wikipedia('squirrel')
    # load_wiki_new('chameleon')
    pass
