#!/usr/bin/env python3
"""
EEG v10 — 回流多被试共性架构 × 下一试次情绪预测 (蒸发→降水→回流, 独立文件)
==================================================================================
动机 (2026-09-01 用户指令): 把目标从"预测当前情绪标签"改成"预测下一秒的状态" —
  SEED-IV 上最诚实的落点 = 预测下一试次的情绪 (4 分类). 架构按用户构想:
    蒸发  每被试编码器 → 自由特征空间 Z (动态 PLV 序列, 0.5s×8 步)
    降水  注意力聚合所有被试的全局共性 C (情绪 CE 约束 C 是情绪信息)
    回流  C 依次流向每个被试的原型, 每次进来一个被试信息使共性更完备,
          不动点迭代强化 (共享权重, 收敛即停)
    分类  迭代得到的精华 C* 与样本 Z 融合 → 软分类输出下一试次情绪
  互助社会 = 脑区注意力 (定位脑区 + 调制全局共性中各区占比) + 被试门控 β
          (调制各被试在共性中的贡献) — 两者唯一优化指标 = 情绪 CE 损失本身,
          哪个脑区/被试对齐差、对降低 loss 贡献小, 梯度自动压低其占比 →
          架构本身对域变化不敏感 (未见被试走共享编码器 + 零对齐, 见协议).
  自监督防偷懒 (用户指令): 预测"下一秒状态"的模型只吃 CE 时会偷懒 — 塌缩到
          边际分布 / 被试捷径. 自监督借口任务 = 从当前试次尾部表征预测下一
          试次头部的静态耦合本征 (MSE, 标签无关, 主文件 P4 预迁移一脉) —
          编码器被迫提取转换相关的耦合动力学, 塌缩就没有借口任务奖励.
          消融臂 reflux-noss 直接测自监督防偷懒贡献 (附输出熵诊断).

特征口径 (用户指令: 时间段内动力学动态性 PLV, 非静态耦合 PLV):
  - 动态 PLV = 试次尾部 4s 窗内 0.5s×8 子块 PLV 序列 (B, F=5, P=66, Tc=8),
    复用主文件 plv_coupling (FFT 带通 + Hilbert 相位, 全可微) — 时间结构保留.
  - 静态 PLV (对照) = 同一窗整窗平均 (B, 330).

任务与数据事实 (诚实口径):
  - 每被试 3 会话 × 24 试次, 全体被试同标签顺序 (SESSION_LABELS); 试次间休息
    期 EEG 不在特征文件里 → "下一秒" = 下一试次情绪, 特征只能用本试次尾部.
  - 转换密度: session 1 的 23 个转换中仅 5 个保持 (保持率 ≈ 21.7%), 任务可证伪.
  - 转换样本 = (本试次末窗 4s 原始 EEG, 下一试次首窗 4s 原始 EEG, 标签 = 下一
    试次情绪), 复用主文件 pair_idx (同 session 内相邻试次, 1035 对/15 被试).

两坑规避 (用户点名):
  坑1 试次泄漏: T 协议 GroupKFold 按"尾部试次 id"整组切分 (同试次窗绝不跨折);
      特征仅来自本试次尾部窗 (raw 窗在试次内切片, 不跨界); 自监督目标仅来自
      下一试次头部 EEG (特征, 非标签).
  坑2 平凡基线: 每折报边际率基线 (训练集下一标签众数) 与保持率基线 (猜"和现在
      一样"); 模型不吃当前试次标签输入 (保持率基线即该策略的参考上限).
  标签纪律: 标签只进最终分类 CE (与主表口径一致); 自监督目标是特征非标签.

协议 (双轨):
  T  被试内试次级 GroupKFold(5) — StratifiedGroupKFold, group=尾部试次全局 id,
     3 种子 × 5 折, 主协议.
  LOSO 15 折 (1 种子): 训练 14 被试 / 测试 1 未见被试 — 回流架构主场, 直接检验
     "对域变化不敏感": 未见被试无原型无对齐 (proj_s 零初始化 = 纯共享编码器).
  与主表可比性声明: 本文件任务是"下一试次情绪预测", 与主表 LOSO 情绪分类
  (34.37) 不同任务, 数字不可并表; 文件内配对 Δ 为唯一可比口径.

臂 (全部 PLV 特征, 不用 DE — 用户指令 2026-09-01):
  marginal       边际率基线 (训练集下一标签众数, 恒猜)
  persist        保持率基线 (猜下一试次 = 当前试次情绪)
  static-plv-mlp 静态 PLV (330) → MLP (静态耦合对照)
  dyn-plv-lstm   动态 PLV 序列 (8×330) → LSTM (动态表征直接竞争者, 无社会结构)
  reflux         完整架构 (动态 PLV + 蒸发/降水/回流/不动点 + 互助社会 + 自监督)
  reflux-noss    消融: 去自监督借口任务 (测防偷懒贡献)
  reflux-static  消融: 静态 PLV 输入 (测动力学 vs 社会结构的贡献)

判读 (P6 伞条款): 配对 Δ 点单位 (×100), |Δ|<1.0 → NEUTRAL 优先; 配对 t 检验
  p 作参考 (折×种子对不独立). 关键裁决:
    1. reflux vs dyn-plv-lstm Δ ≥ +1.0 点 → 社会结构对纯时序动态做加法
    2. reflux vs reflux-noss Δ ≥ +1.0 点 或熵诊断回升 → 自监督确实防偷懒
    3. reflux vs reflux-static Δ ≥ +1.0 点 → 动力学表征本身做加法
    4. 全部训练臂必须打过 marginal 与 persist (低于任一者无信号)
  定位报告: 互助社会最终脑区占比 softmax(γ) → REGION_NAMES; 被试占比 softmax(β)
  → 与 v8j/v8k 的 FC/P/C + gamma/theta 收敛效度对照.

缓存纪律 (v5f 教训): PLV 缓存与 done 缓存 key 均带 n{subj}; --quick 自动加
  _quick 后缀隔离.
"""
import argparse, json, os, sys, time, warnings
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import ttest_rel
from sklearn.model_selection import StratifiedGroupKFold

import eeg_v5_coupling_experiment as M

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print(f"[v10-reflux-transition] Device: {M.DEVICE}")

R = len(M.REGION_GROUPS)                 # 12 脑区
PI, PJ = M.make_pairs(R)                 # 66 区对
P = len(PI)
NB = M.N_BANDS                           # 5 频带 (勿名 F — 与 nn.functional 冲突)
TC = M.T_COUP                            # 8 步动态 (0.5s/步)
D_IN_DYN = NB * P                        # 330 动态输入维
BS = 128
N_CLS = 4

ARMS = ["marginal", "persist", "static-plv-mlp", "dyn-plv-lstm",
        "reflux", "reflux-noss", "reflux-static"]

# =========================================================================
# 1. 转换数据集 (复用主文件 pair_idx: 本试次末窗 → 同会话下一试次首窗)
# =========================================================================
def build_transition_dataset(n_subjects):
    """→ Xa, Xb (原始 62×800 窗), y_next, y_cur, gid, subj_a.
    gid = 尾部试次全局 id (GroupKFold 组); 标签 = 下一试次情绪 (y[b_idx])."""
    X, y, subj, pair_idx, wid = M.load_raw_with_pairs(n_subjects)
    a_idx = pair_idx[:, 0].long()
    b_idx = pair_idx[:, 1].long()
    gid = (wid[a_idx, 0] * 100 + wid[a_idx, 1] * 24 + wid[a_idx, 2]).numpy()
    print(f"[v10-data] {len(a_idx)} 转换对 | 保持率 "
          f"{(y[a_idx] == y[b_idx]).float().mean().item():.3f} | "
          f"下一标签分布 {Counter(y[b_idx].tolist())}", flush=True)
    return (X[a_idx], X[b_idx], y[b_idx].numpy(), y[a_idx].numpy(),
            gid, subj[a_idx].numpy())


# =========================================================================
# 2. 动态 PLV 预计算 (缓存 key 带 n_subjects — v5f 教训)
# =========================================================================
@torch.no_grad()
def precompute_dyn_plv(Xa, Xb, n_subjects):
    """→ plv_a, plv_b: (M, F, P, Tc) float32, M = 转换对数."""
    cache = os.path.join(M.RESULTS_DIR, f"plv_transition_cache_{n_subjects}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        print(f"[plv] 缓存命中: {cache}")
        return torch.from_numpy(d["plv_a"]), torch.from_numpy(d["plv_b"])
    front = M.RegionCouplingV2(M.REGION_GROUPS).to(M.DEVICE)
    out = {}
    for name, Xw in (("plv_a", Xa), ("plv_b", Xb)):
        chunks = []
        t0 = time.time()
        for i in range(0, Xw.size(0), 64):
            _, _, plv = front(Xw[i:i + 64].to(M.DEVICE))
            chunks.append(plv.cpu())
        out[name] = torch.cat(chunks)
        print(f"[plv] {name} {out[name].shape} ({time.time() - t0:.0f}s)", flush=True)
    del front
    torch.cuda.empty_cache()
    np.savez_compressed(cache, plv_a=out["plv_a"].numpy(), plv_b=out["plv_b"].numpy())
    print(f"[plv] 缓存写入: {cache}")
    return out["plv_a"], out["plv_b"]


# =========================================================================
# 3. 模型
# =========================================================================
def _mlp(d_in, d_hid=256, n_out=N_CLS):
    return nn.Sequential(nn.Linear(d_in, d_hid), nn.ReLU(),
                         nn.Linear(d_hid, d_hid), nn.ReLU(), nn.Linear(d_hid, n_out))

class DynPLVLSTM(nn.Module):
    """动态 PLV 序列 (8×330) → LSTM → 4 分类 (无社会结构基线)."""
    def __init__(self, d_in=D_IN_DYN, h=64):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, h), nn.ReLU())
        self.lstm = nn.LSTM(h, h, batch_first=True)
        self.head = nn.Linear(h, N_CLS)

    def forward(self, x):
        h, _ = self.lstm(self.proj(x))
        return self.head(h[:, -1])


class RefluxNet(nn.Module):
    """蒸发→降水→回流→不动点→软分类 + 自监督下一试次头部耦合本征预测.

    蒸发: PLV 边特征 → 区证据 → 区注意力 γ (互助社会: 脑区占比) → 时序池化
          → Z + proj_s (被试对齐; 零初始化, 未见被试 = 纯共享编码器).
    降水: q 注意力聚合被试原型 → C0.
    回流: C ← C + β_s·tanh(W1·C + W2·proto_s) 逐个被试流入 (β = 被试占比),
          不动点迭代 (共享权重, 收敛即停).
    读出: Z_final = Z + tanh(W3·C*) → 软分类 + 自监督解码 (预测下一试次头部
          静态耦合本征, MSE — 防偷懒借口任务).
    """

    def __init__(self, n_subj=15, D=128, K_fp=3, use_dyn=True, use_ss=True,
                 lam_ss=1.0):
        super().__init__()
        self.D, self.K_fp = D, K_fp
        self.use_dyn, self.use_ss, self.lam_ss = use_dyn, use_ss, lam_ss
        self.n_subj = n_subj
        # 边→区 incidence (W[e, r] = 1/11 if r ∈ 区对 e)
        W_inc = torch.zeros(P, R)
        for e, (i, j) in enumerate(zip(PI, PJ)):
            W_inc[e, i] += 1.0; W_inc[e, j] += 1.0
        W_inc /= W_inc.sum(0, keepdim=True).clamp(min=1e-8)
        self.register_buffer('W_inc', W_inc)                     # (P, R)
        self.edge_proj = nn.Linear(NB, D)                        # 每边每步 NB→D
        self.gru = nn.GRU(D, D, batch_first=True) if use_dyn else None
        self.region_att = nn.Parameter(torch.zeros(R))           # 互助社会: 脑区占比
        self.proj_s = nn.Embedding(n_subj, D)
        nn.init.zeros_(self.proj_s.weight)                       # 零初始化对齐
        self.q = nn.Parameter(torch.randn(D) * 0.02)             # 降水查询
        self.w1 = nn.Linear(D, D)                                # 回流更新 (共享)
        self.w2 = nn.Linear(D, D)
        self.w3 = nn.Linear(D, D)                                # 精华读出
        self.subj_beta = nn.Parameter(torch.zeros(n_subj))       # 互助社会: 被试占比
        self.head = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, N_CLS))
        self.plv_dec = nn.Linear(D, NB * P)                      # 自监督解码
        self.C_star = None                                       # 评测用 (无梯度)

    def encode(self, x, subj_ids=None):
        """x: (B, Tc, F*P) 动态 或 (B, F*P) 静态 → Z (B, D)."""
        if self.use_dyn:
            B, T = x.size(0), x.size(1)
            # (B,T,NB*P) band-major → (B,T,P,NB) edge-major
            xe = self.edge_proj(x.view(B, T, NB, P).permute(0, 1, 3, 2)
                                .contiguous())                   # (B,T,P,D)
            xe = torch.einsum('btpd,pr->btrd', xe, self.W_inc)   # (B,T,R,D)
            g = torch.softmax(self.region_att, 0)                # (R,) 区占比
            xs = torch.einsum('btrd,r->btd', xe, g)              # (B,T,D)
            Z, _ = self.gru(xs)
            Z = Z[:, -1]                                         # (B,D)
        else:
            xe = self.edge_proj(x.view(-1, NB, P).permute(0, 2, 1)
                                .contiguous())                   # (B,P,D)
            xe = torch.einsum('bpd,pr->brd', xe, self.W_inc)
            g = torch.softmax(self.region_att, 0)
            Z = torch.einsum('brd,r->bd', xe, g)                 # (B,D)
        if subj_ids is not None:
            Z = Z + self.proj_s(subj_ids)
        return Z

    def precipitate(self, protos):
        """降水: 注意力聚合被试原型 → C0. protos: (S, D)."""
        w = torch.softmax((self.q.unsqueeze(0) * protos).sum(-1)
                          / np.sqrt(self.D), 0)
        return (w.unsqueeze(-1) * protos).sum(0)

    def fixed_point(self, protos):
        """回流 + 不动点: 逐被试流入更新 C, 收敛即停. protos: (S, D) → (D,)."""
        C = self.precipitate(protos)
        S = protos.size(0)
        beta = torch.tanh(self.subj_beta[:S])
        for _ in range(self.K_fp):
            C_prev = C.clone()
            if self.training:
                order = torch.randperm(S, device=protos.device)
            else:
                order = torch.arange(S, device=protos.device)
            for s in order:
                C = C + beta[s] * torch.tanh(self.w1(C) + self.w2(protos[s]))
            if (C - C_prev).norm() < 1e-3:
                break
        return C

    def readout(self, Z, C_star):
        Zf = Z + torch.tanh(self.w3(C_star))
        return self.head(Zf), self.plv_dec(Zf)

    def forward(self, x, subj_ids):
        """训练路径: 批量原型 → 有梯度不动点; 评测路径: 全训练集 C* (无梯度)."""
        Z = self.encode(x, subj_ids)
        if self.training or self.C_star is None:
            present = torch.unique(subj_ids)
            protos = torch.stack([Z[subj_ids == s].mean(0) for s in present])
            C_star = self.fixed_point(protos)
        else:
            C_star = self.C_star
        return self.readout(Z, C_star)


def train_plain(model, Xtr, ytr, epochs, seed):
    """MLP/LSTM 标准训练 → 返回测试预测概率函数."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    model.train()
    n = Xtr.size(0)
    for _ in range(epochs):
        idx = torch.randperm(n)
        for i in range(0, n, BS):
            xb = Xtr[idx[i:i + BS]].to(M.DEVICE)
            yb = ytr[idx[i:i + BS]].to(M.DEVICE)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb, label_smoothing=0.1)
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def compute_C_star(model, Xtr, subj_tr):
    """全训练集原型 → 确定性不动点 → C* (无梯度, 评测用)."""
    model.eval()
    present = torch.unique(subj_tr)
    Zs = []
    for i in range(0, Xtr.size(0), 256):
        Zs.append(model.encode(Xtr[i:i + 256].to(M.DEVICE),
                               subj_tr[i:i + 256].to(M.DEVICE)))
    Z = torch.cat(Zs)
    protos = torch.stack([Z[subj_tr == s].mean(0) for s in present])
    model.C_star = model.fixed_point(protos)


def train_reflux(model, Xtr, ytr, tgt_tr, subj_tr, epochs, seed):
    """CE + 自监督 MSE (预测下一试次头部耦合本征) 联合训练."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    model.train()
    n = Xtr.size(0)
    tgt_tr = tgt_tr.to(M.DEVICE)
    for ep in range(epochs):
        idx = torch.randperm(n)
        tot, n_b = 0.0, 0
        for i in range(0, n, BS):
            bi = idx[i:i + BS]
            xb = Xtr[bi].to(M.DEVICE)
            sb = subj_tr[bi].to(M.DEVICE)
            yb = ytr[bi].to(M.DEVICE)
            logits, plv_pred = model(xb, sb)
            loss = F.cross_entropy(logits, yb, label_smoothing=0.1)
            if model.use_ss:
                loss = loss + model.lam_ss * F.mse_loss(plv_pred, tgt_tr[bi])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item(); n_b += 1
        if ep == epochs - 1:
            print(f"    [reflux] ep{ep + 1} loss {tot / max(n_b, 1):.4f}",
                  flush=True)
    return model


@torch.no_grad()
def predict_arm(arm, model, Xte, subj_te=None):
    model.eval()
    probs = []
    for i in range(0, Xte.size(0), 256):
        xb = Xte[i:i + 256].to(M.DEVICE)
        if arm.startswith("reflux"):
            sb = subj_te[i:i + 256].to(M.DEVICE) if subj_te is not None else None
            logits, _ = model(xb, sb)
        else:
            logits = model(xb)
        probs.append(torch.softmax(logits, -1).cpu())
    return torch.cat(probs)


# =========================================================================
# 5. 协议执行
# =========================================================================
def arm_factory(arm, n_subj):
    if arm == "static-plv-mlp":
        return _mlp(NB * P).to(M.DEVICE)
    if arm == "dyn-plv-lstm":
        return DynPLVLSTM().to(M.DEVICE)
    if arm == "reflux":
        return RefluxNet(n_subj=n_subj).to(M.DEVICE)
    if arm == "reflux-noss":
        return RefluxNet(n_subj=n_subj, use_ss=False).to(M.DEVICE)
    if arm == "reflux-static":
        return RefluxNet(n_subj=n_subj, use_dyn=False).to(M.DEVICE)
    raise SystemExit(f"未知臂 {arm}")


def run_fold_arms(arms, Xdyn, Xstat, tgt, y_next, y_cur, subj_a,
                  tr, te, cfg, int_seed, epochs, n_subj, done, save_fn, proto):
    """单折单种子: 全部臂共享同一切分 (配对 Δ 前提). 返回 {arm: dict}.
    cfg = 缓存键后缀 (含折/种子), int_seed = RNG 种子."""
    res = {}
    tr_t = torch.from_numpy(tr)                 # 位置索引转 torch (整数索引)
    te_t = torch.from_numpy(te)
    # 平凡基线 (训练集边际率 / 保持率 — 坑2)
    marginal = Counter(y_next[tr]).most_common(1)[0][1] / len(tr)
    persist = float((y_cur[te] == y_next[te]).mean())
    res["marginal"] = {"acc": marginal}
    res["persist"] = {"acc": persist}

    subj_tr = torch.from_numpy(subj_a[tr]).long()
    ytr = torch.from_numpy(y_next[tr]).long()
    yte = y_next[te]

    for arm in arms:
        if arm in ("marginal", "persist"):
            continue
        key = f"{arm}|{proto}|{cfg}"
        if key in done:
            print(f"  [skip] {key} (done)", flush=True)
            res[arm] = done[key]
            continue
        t0 = time.time()
        torch.manual_seed(int_seed); np.random.seed(int_seed)
        if arm in ("static-plv-mlp", "reflux-static"):
            Xtr, Xte = Xstat[tr_t], Xstat[te_t]
        else:  # dyn 输入
            Xtr, Xte = Xdyn[tr_t], Xdyn[te_t]
        model = arm_factory(arm, n_subj)
        if arm.startswith("reflux"):
            model = train_reflux(model, Xtr, ytr, tgt[tr_t], subj_tr,
                                 epochs, int_seed)
            compute_C_star(model, Xtr, subj_tr)   # 训练后全训练集原型 → C*
            subj_te = torch.from_numpy(subj_a[te]).long()
            probs = predict_arm(arm, model, Xte, subj_te)
        else:
            model = train_plain(model, Xtr, ytr, epochs, int_seed)
            probs = predict_arm(arm, model, Xte)
        pred = probs.argmax(1).numpy()
        acc = float((pred == yte).mean())
        ent = float(-(probs * probs.clamp(min=1e-12).log()).sum(-1).mean())
        entry = {"acc": acc, "entropy": ent}
        if arm.startswith("reflux"):
            entry["region_importance"] = {
                name: float(v) for name, v in zip(
                    M.REGION_NAMES, torch.softmax(model.region_att, 0).tolist())}
            entry["subject_importance"] = torch.softmax(model.subj_beta, 0).tolist()
            with torch.no_grad():                      # 自监督 engagement
                sb = subj_te.to(M.DEVICE)
                _, pp = model(Xte[:256].to(M.DEVICE), sb[:256])
                entry["ss_mse"] = float(F.mse_loss(
                    pp, tgt[te_t][:256].to(M.DEVICE)).item())
        save_fn(key, entry)
        res[arm] = entry
        print(f"  [{key}] acc {acc * 100:5.1f}% | H {ent:.3f} | "
              f"{time.time() - t0:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()
    return res


def run_T(arms, Xdyn, Xstat, tgt, y_next, y_cur, gid, subj_a,
          seeds, epochs, n_subj, done, save_fn):
    print(f"\n{'=' * 66}\nT 协议 — 被试内试次级 GroupKFold(5) × {len(seeds)} 种子"
          f"\n{'=' * 66}", flush=True)
    all_res = defaultdict(list)
    for seed in seeds:
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for fi, (tr, te) in enumerate(sgk.split(np.zeros(len(y_next)), y_next, gid)):
            r = run_fold_arms(arms, Xdyn, Xstat, tgt, y_next, y_cur,
                              subj_a, tr, te, f"{seed}_f{fi}", seed, epochs,
                              n_subj, done, save_fn, "T")
            for arm, v in r.items():
                all_res[arm].append(v)
    return all_res


def run_LOSO(arms, Xdyn, Xstat, tgt, y_next, y_cur, gid, subj_a,
             epochs, n_subj, done, save_fn):
    print(f"\n{'=' * 66}\nLOSO 协议 — 15 折未见被试 (架构对域变化不敏感的直接检验)"
          f"\n{'=' * 66}", flush=True)
    all_res = defaultdict(list)
    for s in range(n_subj):
        te = subj_a == s
        tr = ~te
        r = run_fold_arms(arms, Xdyn, Xstat, tgt, y_next, y_cur,
                          subj_a, tr, te, f"L_s{s}", 42, epochs, n_subj,
                          done, save_fn, "LOSO")
        for arm, v in r.items():
            all_res[arm].append(v)
    return all_res


# =========================================================================
# 6. 汇总 (P6 伞条款)
# =========================================================================
def summarize(all_res, proto, arms):
    print(f"\n{'=' * 66}\nV10 SUMMARY — {proto}\n{'=' * 66}", flush=True)
    acc = {a: [r["acc"] for r in all_res[a]] for a in arms if all_res[a]}
    refs = {"marginal": None, "persist": None}
    for a in arms:
        if not acc.get(a):
            continue
        m, s = np.mean(acc[a]) * 100, np.std(acc[a]) * 100
        note = ""
        if a == "marginal":
            note = " (平凡基线: 训练集下一标签众数)"
        elif a == "persist":
            note = " (平凡基线: 保持=猜现在)"
        print(f"  {a:<15} {m:5.1f} ± {s:4.1f}{note}", flush=True)
    trained = [a for a in arms if a not in ("marginal", "persist") and acc.get(a)]
    pairs = [("reflux", "dyn-plv-lstm", "社会结构 vs 纯时序动态"),
             ("reflux", "reflux-noss", "自监督防偷懒"),
             ("reflux", "reflux-static", "动力学 vs 社会结构"),
             ("dyn-plv-lstm", "static-plv-mlp", "动态 vs 静态 PLV 表征")]
    print("--- 配对 Δ (点单位, |Δ|<1.0 = NEUTRAL; t 检验 p 仅参考) ---", flush=True)
    verdicts = {}
    for a, b, label in pairs:
        if not (acc.get(a) and acc.get(b)):
            continue
        common = min(len(acc[a]), len(acc[b]))
        d = np.mean(np.array(acc[a][:common]) - np.array(acc[b][:common])) * 100
        t, p = ttest_rel(acc[a][:common], acc[b][:common])
        v = "NEUTRAL" if abs(d) < 1.0 else f"{a} 胜" if d > 0 else f"{b} 胜"
        verdicts[(a, b)] = (d, float(p), v)
        print(f"  {a} vs {b:<14} Δ={d:+5.1f} 点 (p={p:.3f}) → {v}  [{label}]",
              flush=True)
    # 平凡基线裁决 (坑2)
    for a in trained:
        for bl, nm in (("marginal", "边际率"), ("persist", "保持率")):
            if acc.get(bl):
                d = (np.mean(acc[a]) - np.mean(acc[bl])) * 100
                if d < 1.0:
                    print(f"  [警告] {a} 未显著打过 {nm} (Δ={d:+.1f} 点) — 无信号",
                          flush=True)
    # 熵诊断 (自监督防偷懒)
    if "reflux" in acc and "reflux-noss" in acc:
        hr = np.mean([r["entropy"] for r in all_res["reflux"]])
        hn = np.mean([r["entropy"] for r in all_res["reflux-noss"]])
        print(f"  输出熵诊断: reflux {hr:.3f} vs reflux-noss {hn:.3f} "
              f"(低熵=向边际塌缩偷懒)", flush=True)
    return acc, verdicts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="smoke: 5 被试, 10ep (tag 加 _quick)")
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--protocol", type=str, default="both",
                    choices=["T", "LOSO", "both"])
    ap.add_argument("--models", type=str, default=",".join(ARMS))
    ap.add_argument("--tag", type=str, default="v10_reflux_transition")
    args = ap.parse_args()
    if args.quick:
        args.subjects, args.epochs, args.seeds = 5, 10, 1
        args.tag += "_quick"
        print("[QUICK MODE] 5 subjects, 10ep, 1 seed (smoke)")

    models = [m for m in args.models.split(",") if m in ARMS]
    n_subj = args.subjects

    out_path = os.path.join(M.RESULTS_DIR, f"eeg_{args.tag}_results.json")
    done = json.load(open(out_path)) if os.path.exists(out_path) else {}

    def save_fn(key, entry):
        done[key] = entry
        json.dump(done, open(out_path, "w"), indent=2, ensure_ascii=False)

    t0 = time.time()
    Xa, Xb, y_next, y_cur, gid, subj_a = build_transition_dataset(n_subj)
    plv_a, plv_b = precompute_dyn_plv(Xa, Xb, n_subj)      # (M,F,P,Tc)
    Xdyn = plv_a.permute(0, 3, 1, 2).reshape(-1, TC, D_IN_DYN)
    Xstat = plv_a.mean(-1).permute(0, 2, 1).reshape(-1, D_IN_DYN)
    tgt = plv_b.mean(-1).permute(0, 2, 1).reshape(-1, D_IN_DYN)  # 自监督目标
    del Xa, Xb, plv_a, plv_b
    print(f"[v10] 特征就绪: dyn {Xdyn.shape} | static {Xstat.shape} | "
          f"SS目标 {tgt.shape} | prep {time.time() - t0:.0f}s",
          flush=True)

    summaries = {}
    if args.protocol in ("T", "both"):
        res = run_T(models, Xdyn, Xstat, tgt, y_next, y_cur, gid,
                    subj_a, list(range(args.seeds)), args.epochs, n_subj,
                    done, save_fn)
        acc, verdicts = summarize(res, "T", models)
        summaries["T"] = {"acc": {a: (float(np.mean(v)), float(np.std(v)))
                                  for a, v in acc.items()},
                          "verdicts": {f"{a}_vs_{b}": list(v)
                                       for (a, b), v in verdicts.items()}}
    if args.protocol in ("LOSO", "both"):
        res = run_LOSO(models, Xdyn, Xstat, tgt, y_next, y_cur, gid,
                       subj_a, args.epochs, n_subj, done, save_fn)
        acc, verdicts = summarize(res, "LOSO", models)
        summaries["LOSO"] = {"acc": {a: (float(np.mean(v)), float(np.std(v)))
                                     for a, v in acc.items()},
                             "verdicts": {f"{a}_vs_{b}": list(v)
                                          for (a, b), v in verdicts.items()}}
    done["_summaries"] = summaries
    json.dump(done, open(out_path, "w"), indent=2, ensure_ascii=False)

    entry = {
        "tag": args.tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": "下一试次情绪预测 (4分类): 本试次尾部动态PLV(0.5s×8) → "
                    "下一试次情绪; T=试次级GroupKFold(5)×seeds, LOSO=15折; "
                    "回流架构(蒸发/降水/回流/不动点/互助社会) + 自监督"
                    "下一试次头部耦合本征预测; 坑1试次泄漏/坑2平凡基线已规避.",
        "subjects": n_subj, "epochs": args.epochs,
        "seeds_T": args.seeds, "protocols": args.protocol,
        "keep_rate": float((y_cur == y_next).mean()),
        "models": {k: v for k, v in done.items() if not k.startswith("_")},
    }
    it_path = os.path.join(M.RESULTS_DIR, "v10_reflux_transition_iterations.jsonl")
    with open(it_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[v10 log] {it_path}")


if __name__ == "__main__":
    main()
