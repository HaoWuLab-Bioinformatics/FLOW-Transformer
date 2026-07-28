
import math
import os
import pdb
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module
from torch_geometric.nn import GCNConv, GATConv

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from manifolds.hyp_layer import TrainableLorentz, HypCLS
from gnns import GraphConv

class AcoshSafe(torch.autograd.Function):
    """
    带有梯度截断的安全反双曲余弦函数，专门用于防止双曲图神经网络中的梯度爆炸。
    """

    @staticmethod
    def forward(ctx, x, eps=1e-6):
        ctx.eps = eps
        # 限制最小值，防止前向计算时内部出现负数或 0 导致 NaN
        x_clamp = torch.clamp(x, min=1.0 + eps)
        ctx.save_for_backward(x_clamp)
        return torch.log(x_clamp + torch.sqrt(x_clamp - 1.0) * torch.sqrt(x_clamp + 1.0))

    @staticmethod
    def backward(ctx, grad_output):
        x_clamp, = ctx.saved_tensors
        # 反向传播时给分母加一个平滑项，防止除以 0
        denom = torch.sqrt(torch.clamp(x_clamp * x_clamp - 1.0, min=ctx.eps))
        grad_x = grad_output / denom
        # 硬截断梯度，防止由于异常样本拉爆全局
        grad_x = torch.clamp(grad_x, -100.0, 100.0)
        return grad_x, None
def euc2lorentz(x: torch.Tensor, k=1.0) -> torch.Tensor:
    """将欧氏向量/切向量映射到洛伦兹双曲面上"""
    if isinstance(k, torch.Tensor):
        k = k.to(x.device, x.dtype)
    else:
        k = torch.tensor(float(k), device=x.device, dtype=x.dtype)

    # 【修复与提速】直接使用范数加上曲率，获得时间维 x_0
    t = torch.sqrt(torch.clamp((x * x).sum(dim=-1, keepdim=True) + k, min=1e-6))
    return torch.cat([t, x], dim=-1)
class LorentzMath:
    """
    极速、绝对数值稳定的 Lorentz 双曲面基础算子。
    完美替代易崩溃的 PoincareMath。
    """

    def __init__(self, k=1.0, eps: float = 1e-6):
        self.k = torch.tensor(float(k))
        self.eps = float(eps)

    def set_k(self, k):
        self.k = k if isinstance(k, torch.Tensor) else torch.tensor(float(k))

    def inner(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """极速闵可夫斯基内积: -x0*y0 + x1*y1 + ... + xd*yd"""
        xy = torch.matmul(x, y.transpose(-1, -2))  # 标准内积
        x0 = x[..., 0:1]
        y0 = y[..., 0:1]
        # 修正时间维度的符号 (减去两倍的时间维乘积即等于闵可夫斯基内积)
        return xy - 2.0 * torch.matmul(x0, y0.transpose(-1, -2))

    def dist(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """基于内积的极速双曲距离计算 O(N M)"""
        m_inner = -self.inner(x, y) / self.k.clamp_min(self.eps)
        # 根据洛伦兹性质，m_inner 必须 >= 1，这里做安全截断
        m_inner = m_inner.clamp_min(1.0 + self.eps)
        return torch.sqrt(self.k.clamp_min(self.eps)) * AcoshSafe.apply(m_inner, self.eps)

    def centroid(self, x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """
        Lorentz 空间下的 Einstein Midpoint 聚合。
        由于洛伦兹空间的线性性质，这比庞加莱球快好几个数量级！
        x: (N, D+1), weights: (N, E)
        """
        # 归一化权重
        W_sum = weights.sum(dim=0, keepdim=True).clamp_min(self.eps)
        W_norm = weights / W_sum

        # 欧氏环境下的加权求和
        S = torch.matmul(W_norm.transpose(0, 1), x)  # (E, D+1)

        # 强行投影回洛伦兹双曲面：保留空间维，重构时间维
        spatial = S[:, 1:]
        return euc2lorentz(spatial, self.k)
class TransConvLayer(nn.Module):
    def __init__(self, manifold, in_channels, out_channels,
                 num_heads, use_weight=True, args=None):
        super().__init__()
        self.manifold = manifold
        self.in_channels = in_channels    # 这里可以是 Minkowski维(例如 257)
        self.out_channels = out_channels
        self.num_heads = num_heads
        self.use_weight = use_weight
        self.attention_type = args.attention_type

        # 多头 Q,K
        from manifolds.hyp_layer import HypLinear  # 根据你的项目结构
        self.Wk = nn.ModuleList()
        self.Wq = nn.ModuleList()
        for _ in range(self.num_heads):
            self.Wk.append(HypLinear(self.manifold, self.in_channels, self.out_channels))
            self.Wq.append(HypLinear(self.manifold, self.in_channels, self.out_channels))

        if use_weight:
            self.Wv = nn.ModuleList()
            for _ in range(self.num_heads):
                self.Wv.append(HypLinear(self.manifold, self.in_channels, self.out_channels))

        self.scale = nn.Parameter(torch.tensor([math.sqrt(out_channels)]))
        self.bias = nn.Parameter(torch.zeros(()))
        self.norm_scale = nn.Parameter(torch.ones(()))
        self.v_map_mlp = nn.Linear(self.in_channels, self.out_channels, bias=True)
        self.power_k = args.power_k
        self.trans_heads_concat = args.trans_heads_concat

    @staticmethod
    def fp(x, p=2):
        norm_x = torch.norm(x, p=2, dim=-1, keepdim=True)
        norm_x_p = torch.norm(x ** p, p=2, dim=-1, keepdim=True)
        return (norm_x / norm_x_p) * x ** p

    def full_attention(self, qs, ks, vs, output_attn=False):
        # [N,H,D] => cinner => [H,N,N]
        att_weight = 2 + 2 * self.manifold.cinner(qs.transpose(0,1), ks.transpose(0,1))
        att_weight = att_weight / self.scale + self.bias
        att_weight = nn.Softmax(dim=-1)(att_weight)
        att_output = self.manifold.mid_point(vs.transpose(0,1), att_weight)  # => [N,H,D]
        att_output = att_output.transpose(0,1)
        att_output = self.manifold.mid_point(att_output)
        if output_attn:
            return att_output, att_weight
        else:
            return att_output

    def linear_focus_attention(self, hyp_qs, hyp_ks, hyp_vs, output_attn=False):
        # Minkowski => shape [N,H,D],  D = out_channels+1 if Minkowski
        # 只取后 D-1 维
        qs = hyp_qs[...,1:]
        ks = hyp_ks[...,1:]
        v  = hyp_vs[...,1:]

        phi_qs = (F.relu(qs)+1e-6)/(self.norm_scale.abs()+1e-6)
        phi_ks = (F.relu(ks)+1e-6)/(self.norm_scale.abs()+1e-6)

        phi_qs = self.fp(phi_qs, p=self.power_k)
        phi_ks = self.fp(phi_ks, p=self.power_k)

        k_transpose_v = torch.einsum('nhm,nhd->hmd', phi_ks,v)
        numerator = torch.einsum('nhm,hmd->nhd', phi_qs,k_transpose_v)
        denominator = torch.einsum('nhd,hd->nh', phi_qs, torch.einsum('nhd->hd', phi_ks))
        denominator = denominator.unsqueeze(-1)
        attn_output = numerator/(denominator+1e-6)

        vss = self.v_map_mlp(v)
        attn_output = attn_output + vss

        if self.trans_heads_concat:
            raise NotImplementedError("Concat not implemented yet.")
        else:
            attn_output = attn_output.mean(dim=1)

        # Minkowski time: [N, D-1] => => [N,D]
        attn_output_time = torch.sqrt(
            torch.clamp((attn_output ** 2).sum(dim=-1, keepdims=True) + self.manifold.k, min=1e-6))
        attn_output = torch.cat([attn_output_time, attn_output], dim=-1)
        if output_attn:
            return attn_output, attn_output
        else:
            return attn_output

    def forward(self, query_input, source_input, edge_index=None, edge_weight=None,
                output_attn=False):
        # query,key,value
        q_list, k_list, v_list = [], [], []
        for _ in range(self.num_heads):
            q_list.append(self.Wq[_](query_input))
            k_list.append(self.Wk[_](source_input))
            if self.use_weight:
                v_list.append(self.Wv[_](source_input))
            else:
                v_list.append(source_input)

        query = torch.stack(q_list, dim=1)
        key   = torch.stack(k_list, dim=1)
        value = torch.stack(v_list, dim=1)

        if output_attn:
            if self.attention_type=='linear_focused':
                attention_output, attn = self.linear_focus_attention(query, key, value, True)
            elif self.attention_type=='full':
                attention_output, attn = self.full_attention(query, key, value, True)
            else:
                raise NotImplementedError
        else:
            if self.attention_type=='linear_focused':
                attention_output = self.linear_focus_attention(query, key, value, False)
                attn = None
            elif self.attention_type=='full':
                attention_output = self.full_attention(query, key, value, False)
                attn = None
            else:
                raise NotImplementedError

        if output_attn:
            return attention_output, attn
        else:
            return attention_output
class TransConv(nn.Module):
    """
    改造后的TransConv, 允许 Minkowski维 (in_channels+1).
    """
    def __init__(self, manifold_in, manifold_hidden, manifold_out,
                 in_channels, hidden_channels, num_layers=1, num_heads=1,
                 dropout=0.5, use_bn=True, use_residual=True, use_weight=True,
                 use_act=True, args=None):
        super().__init__()
        self.manifold_in = manifold_in
        self.manifold_hidden = manifold_hidden
        self.manifold_out = manifold_out

        self.in_channels = in_channels       # 例如 256
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout_rate = dropout
        self.use_bn = use_bn
        self.residual = use_residual
        self.use_act = use_act
        self.use_weight = use_weight

        # Modules
        from manifolds.hyp_layer import HypLinear, HypLayerNorm, HypActivation, HypDropout

        self.convs = nn.ModuleList()
        self.fcs = nn.ModuleList()
        self.bns = nn.ModuleList()

        # 第一层： HypLinear( in_features = in_channels )
        # 如果 Minkowski => in_channels+1,
        # 你可以自定义.
        # 下例：假设外部已把 x_input=[N, in_channels+1].
        self.fcs.append(HypLinear(self.manifold_in,
                                  self.in_channels,
                                  self.hidden_channels,
                                  self.manifold_hidden))
        self.bns.append(HypLayerNorm(self.manifold_hidden, self.hidden_channels))

        self.add_pos_enc = args.add_positional_encoding
        self.positional_encoding = HypLinear(self.manifold_in,
                                             self.in_channels,
                                             self.hidden_channels,
                                             self.manifold_hidden)
        self.epsilon = torch.tensor([1.0], device=args.device)

        # 多层 conv
        for i in range(self.num_layers):
            self.convs.append(
                TransConvLayer(self.manifold_hidden,
                               self.hidden_channels,
                               self.hidden_channels,
                               num_heads=self.num_heads,
                               use_weight=self.use_weight,
                               args=args)
            )
            self.bns.append(HypLayerNorm(self.manifold_hidden, self.hidden_channels))

        self.dropout = HypDropout(self.manifold_hidden, self.dropout_rate)
        self.activation = HypActivation(self.manifold_hidden, activation=F.relu)

        # 最后一层
        self.fcs.append(HypLinear(self.manifold_hidden,
                                  self.hidden_channels,
                                  self.hidden_channels,
                                  self.manifold_out))

    def forward(self, x_input):
        layer_ = []

        # ========== 如果 Minkowski => x_input.shape[1] == in_channels+1, 继续即可 ==========
        # 如果 x_input=[N, in_channels], 也直接用.
        # ---------- 第1层：Eucl->Hyp -----------
        x = self.fcs[0](x_input, x_manifold='euc')

        if self.add_pos_enc:
            x_pos = self.positional_encoding(x_input, x_manifold='euc')
            x = self.manifold_hidden.mid_point(torch.stack((x, self.epsilon*x_pos), dim=1))

        if self.use_bn:
            x = self.bns[0](x)
        if self.use_act:
            x = self.activation(x)
        x = self.dropout(x, training=self.training)
        layer_.append(x)

        # ---------- 多层 TransConvLayer -----------
        for i, conv in enumerate(self.convs):
            new_x = conv(x, x)
            if self.residual:
                new_x = self.manifold_hidden.mid_point(torch.stack((new_x, layer_[i]), dim=1))
            if self.use_bn:
                new_x = self.bns[i+1](new_x)
            x = new_x
            layer_.append(x)

        x = self.fcs[-1](x)
        return x

    def get_attentions(self, x):
        # 如果要输出注意力
        layer_, attentions = [], []
        # 第1层
        x = self.fcs[0](x)
        if self.use_bn:
            x = self.bns[0](x)
        x = F.relu(x)
        layer_.append(x)

        for i, conv in enumerate(self.convs):
            x, attn = conv(x, x, output_attn=True)
            attentions.append(attn)
            if self.residual:
                x = self.manifold_hidden.mid_point(torch.stack((x, layer_[i]), dim=1))
            if self.use_bn:
                x = self.bns[i+1](x)
            layer_.append(x)
        return torch.stack(attentions, dim=0)
class SaturationGate(nn.Module):
    """论文里 saturation gate 的一个可运行实现。"""

    def __init__(self, phi: float = 5.0, tau_mode: str = "mean"):
        super().__init__()
        self.phi = float(phi)
        self.tau_mode = str(tau_mode)

    def forward(self, score: torch.Tensor) -> torch.Tensor:
        if self.tau_mode == "median":
            tau = score.median(dim=-1, keepdim=True).values
        else:
            tau = score.mean(dim=-1, keepdim=True)
        gate = torch.tanh(self.phi * F.relu(score - tau))
        prob = torch.sigmoid(score) * gate
        return prob
class GeometricGatingUnit(nn.Module):
    """空间流 / 频谱流的几何门控融合。"""

    def __init__(self, dim: int):
        super().__init__()
        self.gate = nn.Linear(dim * 2, dim)

    def forward(self, h_spatial: torch.Tensor, h_spectral: torch.Tensor) -> torch.Tensor:
        z = torch.sigmoid(self.gate(torch.cat([h_spatial, h_spectral], dim=-1)))
        return z * h_spatial + (1.0 - z) * h_spectral
class TreePositionalEncoder(nn.Module):
    """HGNNv2 中的 Vertex-Rooted Subtree 位置编码器"""

    def __init__(self, hidden_dim):
        super().__init__()
        self.mlp_v1 = nn.Linear(1, hidden_dim)
        self.mlp_v2 = nn.Linear(1, hidden_dim)
        self.fusion = nn.Linear(hidden_dim * 2, hidden_dim)
        self.phi_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, H, eps=1e-6):
        Dv = H.sum(dim=1, keepdim=True) + eps
        De = H.sum(dim=0, keepdim=True) + eps
        L_v1 = Dv

        L_e1 = torch.matmul(H.transpose(0, 1), L_v1) / De.transpose(0, 1)
        L_v2 = torch.matmul(H, L_e1) / Dv

        feat_v1 = self.mlp_v1(L_v1)
        feat_v2 = self.mlp_v2(L_v2)
        p_v = self.fusion(torch.cat([feat_v1, feat_v2], dim=-1))

        phi = self.phi_proj(p_v)
        return phi
class LBLaguerreGraphWavelet(nn.Module):
    """
    基于 Laplace-Beltrami 算子与 Laguerre 多项式的图小波变换。
    极速版：直接复用超图拓扑，在切空间内滤波。
    """

    def __init__(self, in_dim, out_dim, order=3):
        super().__init__()
        self.order = order
        self.coeffs = nn.Parameter(torch.Tensor(order + 1))
        nn.init.uniform_(self.coeffs, -0.1, 0.1)
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x_tan, H):
        Dv = H.sum(dim=1, keepdim=True).clamp(min=1e-5)

        # 极速 Laplace-Beltrami 算子: L x = x - D_v^{-1} H (H^T x)
        def apply_L(v):
            Ht_v = torch.matmul(H.transpose(0, 1), v)
            H_Ht_v = torch.matmul(H, Ht_v)
            return v - H_Ht_v / Dv

        Lx = apply_L(x_tan)

        L_0 = x_tan
        L_1 = x_tan - Lx
        out = self.coeffs[0] * L_0 + self.coeffs[1] * L_1

        for k_step in range(2, self.order + 1):
            term1 = (2 * k_step - 1) * L_1
            term2 = apply_L(L_1)
            term3 = (k_step - 1) * L_0
            L_2 = (term1 - term2 - term3) / k_step

            out = out + self.coeffs[k_step] * L_2
            L_0, L_1 = L_1, L_2

        return self.linear(out)
class HConstructor(nn.Module):
    """
    全程 Lorentz 双曲空间运行的超图构造器。
    集成了 Lorentz 极速内积、FRW (挫折随机游走) 和 Vertex-Rooted Subtree。
    """

    def __init__(
            self,
            num_edges: int,
            f_dim: int,
            iters: int = 1,
            eps: float = 1e-6,
            hidden_dim: int = 256,
            *,
            learnable_k: bool = True,
            k_init: float = 1.0,
            act: str = "gelu",
            adj_cache: bool = True,
            sat_beta: float = 5.0,
            sat_tau_mode: str = "mean",
            frw_steps: int = 4
    ):
        super().__init__()
        self.num_edges = int(num_edges)
        self.f_dim = int(f_dim)
        self.iters = int(iters)
        self.eps = float(eps)
        self.frw_steps = frw_steps

        # 边缘原型存储为切空间向量，随用随投影，保证灵活性
        self.edges_mu = nn.Parameter(torch.randn(max(1, self.num_edges), self.f_dim) * 0.02)
        self.edges_logsigma = nn.Parameter(torch.zeros(max(1, self.num_edges), self.f_dim))

        if learnable_k:
            self.k = nn.Parameter(torch.tensor(float(k_init)))
        else:
            self.register_buffer("k", torch.tensor(float(k_init)), persistent=False)

        # 替换为全新的洛伦兹几何引擎
        self.lmath = LorentzMath(k=k_init, eps=self.eps)

        self.v_q = nn.Linear(self.f_dim, self.f_dim, bias=False)
        self.v_k = nn.Linear(self.f_dim, self.f_dim, bias=False)

        self.ve_q = nn.Linear(self.f_dim, self.f_dim, bias=False)
        self.ve_k = nn.Linear(self.f_dim, self.f_dim, bias=False)

        self.norm_x = nn.LayerNorm(self.f_dim)
        self.norm_e = nn.LayerNorm(self.f_dim)

        self.nodes_fuse = nn.Linear(self.f_dim, self.f_dim, bias=False)
        self.ggu = GeometricGatingUnit(self.f_dim)

        self.beta = nn.Parameter(torch.tensor(1.0))
        self.gamma = nn.Parameter(torch.tensor(0.0))
        self.sat_gate = SaturationGate(phi=sat_beta, tau_mode=sat_tau_mode)

        self.lb_wavelet = LBLaguerreGraphWavelet(self.f_dim, self.f_dim)
        self.tree_encoder = TreePositionalEncoder(self.f_dim)

    def _positive_k(self) -> torch.Tensor:
        return F.softplus(self.k) + self.eps

    def _degree_norm(self, H: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
        Dv = H.sum(dim=1, keepdim=True) + eps
        De = H.sum(dim=0, keepdim=True) + eps
        return (H / De) / torch.sqrt(Dv)

    def forward(self, inputs: torch.Tensor, args, return_node_feat: bool = False):
        x_out = self.norm_x(inputs)
        N, D = x_out.shape
        k_e = getattr(args, "k_e", 16)

        k_curv = self._positive_k()
        self.lmath.set_k(k_curv)

        E = int(self.num_edges)
        sigma = self.edges_logsigma.exp()[:E]
        edges = self.edges_mu[:E] + sigma * torch.randn_like(sigma)

        H, H_raw = None, None

        for _ in range(self.iters):
            # 1. 投射到 Lorentz 空间
            v_ball = euc2lorentz(self.v_q(x_out), k_curv)
            v_keys = euc2lorentz(self.v_k(x_out), k_curv)

            # 2. Lorentz 距离矩阵与 FRW 挫折游走
            dist_vv = self.lmath.dist(v_ball, v_keys)

            k_v = min(20, N)
            topk_dist, topk_idx = torch.topk(dist_vv, k=k_v, dim=-1, largest=False)
            P_logits = torch.zeros_like(dist_vv).fill_(-1e9)
            P_logits.scatter_(-1, topk_idx, -self.beta.abs() * topk_dist)
            P = torch.softmax(P_logits, dim=-1)

            I = torch.eye(N, device=x_out.device, dtype=x_out.dtype)
            P_frw = P * (1.0 - I)
            P_frw = P_frw / (P_frw.sum(dim=-1, keepdim=True) + 1e-9)

            # 3. 节点到超边的 Lorentz 距离
            q_ball = euc2lorentz(self.ve_q(x_out), k_curv)
            e_ball = euc2lorentz(self.ve_k(self.norm_e(edges)), k_curv)
            dist_ne = self.lmath.dist(q_ball, e_ball)

            H_base_raw = -self.beta.abs() * dist_ne + self.gamma
            H_prob = self.sat_gate(H_base_raw)

            # 游走矩阵融合 P_frw改为P即可变成普通随机游走
            for _step in range(self.frw_steps):
                H_prob = torch.matmul(P_frw, H_prob)

            topk = torch.topk(H_prob, min(k_e, H_prob.size(-1)), dim=-1)
            mask = torch.zeros_like(H_prob, dtype=torch.bool).scatter_(-1, topk.indices, True)
            H = H_prob.masked_fill(~mask, 0.0)
            H_raw = H.clone()

            # 4. 各向异性扩散
            phi_v = self.tree_encoder(H, self.eps)
            H_aniso = H * phi_v

            # 5. 双流聚合与滤波 (切空间进行)
            Hn = self._degree_norm(H_aniso)
            x_spatial = Hn @ edges
            x_spectral = self.lb_wavelet(x_out, H_aniso)

            x_fused = self.ggu(x_spatial, x_spectral)
            x_out = self.norm_x(self.nodes_fuse(x_fused) + x_out)

            # 6. 更新超边原型 (Lorentz 空间聚合后取切向量)
            e_from_v_ball = self.lmath.centroid(q_ball, H_aniso)
            E_from_V = e_from_v_ball[:, 1:]  # 丢弃时间维回到切空间
            edges = self.norm_e(E_from_V + edges)

        if return_node_feat:
            return x_out, edges, H, H_raw
        return edges, H, H_raw

class FLOW_Transformer(nn.Module):
    """
    先走 Dysformer 风格空间-频谱动态超图块，再送入 Lorentz FLOW_Transformer Transformer。
    全程基于稳定、高效的切空间与 Lorentz 流形的交替映射！
    """

    def __init__(self, args):
        super().__init__()
        self.args = args

        self.manifold_in = TrainableLorentz(c_init=args.k_in, c_max=args.c_max)
        self.manifold_hidden = TrainableLorentz(c_init=args.k_hidden, c_max=args.c_max)
        self.manifold_out = TrainableLorentz(c_init=args.k_out, c_max=args.c_max)

        self.in_channels = args.in_channels
        self.hidden_channels = args.hidden_channels
        self.out_channels = args.out_channels

        self.use_graph = bool(getattr(args, "use_graph", False))
        self.use_dhyper = bool(getattr(args, "use_dhyper", True))
        self.ss_layers = int(getattr(args, "ss_layers", 1))

        self.input_map = nn.Linear(self.in_channels, self.hidden_channels, bias=False)
        self.input_norm = nn.LayerNorm(self.hidden_channels)

        self.ss_blocks = nn.ModuleList()
        if self.use_dhyper:
            for _ in range(self.ss_layers):
                self.ss_blocks.append(
                    HConstructor(
                        num_edges=getattr(args, "num_edges", 16),
                        f_dim=self.hidden_channels,
                        iters=getattr(args, "ss_iters", 1),
                        hidden_dim=max(self.hidden_channels, int(getattr(args, "ss_hidden_dim", self.hidden_channels))),
                        learnable_k=True,
                        k_init=float(getattr(args, "k_hidden", 1.0)),
                        act=getattr(args, "ss_act", "gelu"),
                        adj_cache=bool(getattr(args, "ss_adj_cache", True)),
                        sat_beta=float(getattr(args, "sat_beta", 5.0)),
                        sat_tau_mode=str(getattr(args, "sat_tau_mode", "mean")),
                    )
                )

        dh_init = float(getattr(args, "dh_weight", 0.5))
        dh_init = min(max(dh_init, 1e-4), 1.0 - 1e-4)
        self._w_dh_logits = nn.ParameterList([
            nn.Parameter(torch.tensor(math.log(dh_init / (1.0 - dh_init)), dtype=torch.float32))
            for _ in range(self.ss_layers)
        ])

        self.trans_conv = TransConv(
            manifold_in=self.manifold_in,
            manifold_hidden=self.manifold_hidden,
            manifold_out=self.manifold_out,
            in_channels=self.hidden_channels,
            hidden_channels=self.hidden_channels,
            args=args,
        )

        self.graph_conv = GraphConv(self.hidden_channels, self.hidden_channels, args=args) if self.use_graph else None

        self.decode_trans = HypCLS(self.manifold_out, self.hidden_channels, self.out_channels)
        self.decode_graph = HypCLS(self.manifold_out, self.hidden_channels, self.out_channels)

        graph_init = float(getattr(args, "graph_weight", 0.5))
        graph_init = min(max(graph_init, 1e-4), 1.0 - 1e-4)
        self._w_graph_logit = nn.Parameter(
            torch.tensor(math.log(graph_init / (1.0 - graph_init)), dtype=torch.float32)
        )

        self.last_H_list = []
        self.last_H_raw_list = []

    @staticmethod
    def _repeat_edge_index_over_time(edge_index, T: int, N: int, device, dtype=torch.long):
        row = edge_index[0].to(device=device, dtype=dtype)
        col = edge_index[1].to(device=device, dtype=dtype)
        offsets = (torch.arange(T, device=device, dtype=dtype).unsqueeze(1) * N)
        row_t = row.unsqueeze(0) + offsets
        col_t = col.unsqueeze(0) + offsets
        return torch.stack([row_t.reshape(-1), col_t.reshape(-1)], dim=0)

    @staticmethod
    def _sanitize_edge_index_for_size(edge_index, N_target: int):
        row, col = edge_index[0], edge_index[1]
        mask = (row >= 0) & (row < N_target) & (col >= 0) & (col < N_target)
        if mask.all():
            return edge_index, 1.0
        return torch.stack([row[mask], col[mask]], dim=0), mask.float().mean().item()

    def forward(self, dataset, *, epoch: int = 0):
        node_feat = dataset.graph["node_feat"]
        device = node_feat.device
        self.args.epoch = epoch

        x_euc = self.input_norm(self.input_map(node_feat))
        H_list, H_raw_list = [], []

        if self.use_dhyper and len(self.ss_blocks) > 0:
            for i, block in enumerate(self.ss_blocks):
                x_ss, _, H, H_raw = block(x_euc, self.args, return_node_feat=True)
                alpha = torch.sigmoid(self._w_dh_logits[i])
                x_euc = (1.0 - alpha) * x_euc + alpha * x_ss
                H_list.append(H)
                H_raw_list.append(H_raw)

        self.last_H_list = H_list
        self.last_H_raw_list = H_raw_list

        x_tr = self.trans_conv(x_euc)
        tr_logits = self.decode_trans(x_tr)

        edge_index = None
        if self.use_graph and "edge_index" in dataset.graph and dataset.graph["edge_index"] is not None:
            edge_index = dataset.graph["edge_index"].to(device)

        if edge_index is not None and self.graph_conv is not None:
            ei0 = edge_index.long()
            if x_euc.dim() == 2:
                ei_use, _ = self._sanitize_edge_index_for_size(ei0, x_euc.size(0))
                x_gc_euc = self.graph_conv(x_euc, ei_use)
                x_gc_hyp = euc2lorentz(x_gc_euc, k=self.manifold_out.k)
            elif x_euc.dim() == 3:
                T, N_step, Hdim = x_euc.shape
                x_gc_in = x_euc.reshape(T * N_step, Hdim)
                ei_time = self._repeat_edge_index_over_time(ei0, T=T, N=N_step, device=x_euc.device)
                ei_use, _ = self._sanitize_edge_index_for_size(ei_time, x_gc_in.size(0))
                x_gc_flat = self.graph_conv(x_gc_in, ei_use)
                x_gc_hyp = euc2lorentz(x_gc_flat, k=self.manifold_out.k)
            else:
                raise ValueError(f"x_euc should be 2D or 3D, got {tuple(x_euc.shape)}")

            gc_logits = self.decode_graph(x_gc_hyp)
            w_graph = torch.sigmoid(self._w_graph_logit)
            out = (1.0 - w_graph) * tr_logits + w_graph * gc_logits
        else:
            out = tr_logits

        if getattr(self.args, "return_emb", False):
            return out, x_tr, H_list, H_raw_list
        return out

    def get_attentions(self, x_euc: torch.Tensor):
        return self.trans_conv.get_attentions(x_euc)

    def get_fusion_weights(self):
        with torch.no_grad():
            return {
                "w_dh": [torch.sigmoid(w).item() for w in self._w_dh_logits],
                "w_graph": torch.sigmoid(self._w_graph_logit).item(),
                "k_ss": [F.softplus(block.k).item() for block in self.ss_blocks] if len(self.ss_blocks) > 0 else [],
            }