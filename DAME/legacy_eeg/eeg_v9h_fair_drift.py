#!/usr/bin/env python3
"""
EEG v9h — 漂移机制公平仲裁 (fair arbitration): 可学习运输场的第一次真测试
================================================================================
背景 (2026-09-04, Codex 审计 + 本仓库逐行复核):
  漂移家族六版本 (v9b-v9g) 全部带同一组结构性病灶, 从未真正测试过"可学习的
  运输场":
    [病灶1] CE 一律在 transport 施加前计算 (v9b:233 / v9c:231 / v9d:215 /
            v9e:236 / v9g:255) — 分类主损失对 transport 完全失明;
    [病灶2] transport 输入/输出被 .detach() 截断 (v9d:219-220 / v9e:241-242 /
            v9f:170 是记录在案的 stop-gradient 设计; v9g 则是目标支
            loss += 0.0, transport 零梯度);
    [病灶3] 消融不公平 (v9g: no-drift 臂不调 adapt_flow, drift 臂多一个校准
            训练的 subject adapter) + 死参数 (v9g:137 adj_w 从未使用).
  六重判负判的其实是"手工几何场 + 适配器"的组合; "可学习漂移机制"从未被建过.
  Codex 独立审计得出同一结论并建议公平四臂仲裁 — 本文件即该仲裁.

设计:
  四臂共享同一阶段一主干 (正交时空编码器, 与 v9g 同构, 仅删除死参数 adj;
  每折每种子训一次, state_dict 克隆分发给四臂 — 消融公平的硬件保证),
  同一折/种子/校准切分 (draw_calibration 公式与 v9g 完全一致 → 跨文件配对
  合法):
    A. proto-ridge   : 冻结编码器 + 源类原型岭回归头 (零校准, 强诚实基线)
    B. adapter-only  : 冻结编码器 + 校准 CE 训 subject adapter (z+α·d, 无输运)
    C. adapter-flow  : B + 类条件输运, CE 在 K 步输运之后计算 (梯度穿过输运场,
                       逐类温度 τ_c 可学) — "机制是否有效"的唯一真测试臂
    D. finetune-l2sp : 全参微调 + L2-SP 拉回源权重 (防 1-shot 塌缩)
  剂量: shots ∈ {1,3,10}; shot0 仅 proto-ridge 作零样本参照行.

  裁决 (P6 伞条款, 自动打印): C vs B 逐 shot 配对 Δ; 显著且 ≥+1.0 → 机制有效
    → 升元学习线 (Codex 方案); |Δ|<1.0 判 NEUTRAL; 全负 → 七重确认, 收线.

协议红线 (本文件为校准协议线, 永不进 DAME 零校准主表):
  LOSO 15 折 × 试次级无泄漏 × 校准标签只进适配损失 × 同折同种子(42 起步).
缓存: results/eeg_v9h_fair_drift_results.json; --quick 独立 tag (v5f 教训).
"""
import argparse, json, math, os, sys, time, warnings
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import ttest_rel

import eeg_v5_coupling_experiment as M
import eeg_v8b_within_sanity as V8

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print(f"[v9h-fair] Device: {M.DEVICE}")

D_DE = 310
N_BANDS = 5
N_REG = 12
D_Z = 128
BS = 128
N_CLS = 4
EPOCHS = 50
STEPS = 50
K_FLOW = 3
ETA = 0.3
TAU0 = 1.0                      # 输运温度初值 (log_tau 初始化目标)
LAM_REG = 1e-3                  # adapter 增量范数正则
LAM_SP = 1e-3                   # L2-SP 强度 (finetune-l2sp)
LR_P1 = 1e-3
LR_P2 = 1e-3
LR_TAU = 1e-2                   # 输运温度独立学习率
MAX_WIN = 16                    # 每试次窗口序列截断长度 (均值~16)
ARMS = ["proto-ridge", "adapter-only", "adapter-flow", "finetune-l2sp"]
SHOTS_ALL = [0, 1, 3, 10]

# 12 脑区 (与 v5 REGION_GROUPS 一致的通道索引, 62ch → 12 区)
REGION_GROUPS = M.REGION_GROUPS


# =========================================================================
# 1. 数据: 官方 DE 窗序列 (与 v9g 完全同构 — 跨文件配对的基础)
# =========================================================================
def build_de_seqs(n_subjects, max_win=MAX_WIN):
    X, y, subj, sess, trial = V8.load_official_de_trial(n_subjects)
    X = X.astype(np.float64)
    for s in np.unique(subj):
        m = subj == s
        mu, sd = X[m].mean(0), X[m].std(0) + 1e-8
        X[m] = (X[m] - mu) / sd
    keys = np.unique(np.stack([subj, sess, trial], 1), axis=0)
    seqs, ys, sids, lens = [], [], [], []
    for k in keys:
        m = (subj == k[0]) & (sess == k[1]) & (trial == k[2])
        Xk = torch.from_numpy(X[m].astype(np.float32))
        L = Xk.size(0)
        if L > max_win:                    # 截断 (取尾部: 情绪充分诱发段)
            Xk = Xk[-max_win:]
            L = max_win
        pad = torch.zeros(max_win - L, D_DE)
        seqs.append(torch.cat([Xk, pad], 0))
        ys.append(y[m][0])
        sids.append(k[0])
        lens.append(L)
    print(f"[v9h-data] {len(keys)} 试次, 均长 {np.mean(lens):.1f} 窗", flush=True)
    return (torch.stack(seqs), np.array(ys), np.array(sids),
            torch.tensor(lens))


def draw_calibration(y_t, shots, s, seed):
    """与 v9g 完全一致: 相同 (s, seed, shots) → 相同校准切分."""
    if shots <= 0:
        return np.array([], dtype=np.int64)
    rng = np.random.default_rng(1000 + seed * 131 + s * 17)
    picks = []
    for c in range(N_CLS):
        idx_c = torch.nonzero(torch.from_numpy(y_t) == c,
                              as_tuple=False).flatten().numpy()
        k = min(shots, len(idx_c))
        picks.append(rng.choice(idx_c, size=k, replace=False))
    return np.concatenate(picks) if picks else np.array([], dtype=np.int64)


# =========================================================================
# 2. 正交时空编码器 (与 v9g 同构; adj 死参数已删 — 病灶3修复, 见 docstring)
# =========================================================================
class OrthogonalEncoder(nn.Module):
    """DE 窗序列 (B,T,310) → 区域图节点 (B,T,12,5) → 空间自注意力 → 时间注意力
    → z (B,128). 注意: 空间支为无拓扑约束的自注意力 (v9g 的可学习区域邻接
    adj_w 从未传入 attention, 本版删除并如实声明, 不改数值行为)."""

    def __init__(self, d_out=D_Z, n_head=4):
        super().__init__()
        reg_mat = torch.zeros(62, N_REG)
        for r, g in enumerate(REGION_GROUPS):
            for ch in g:
                reg_mat[ch, r] = 1.0 / len(g)
        self.register_buffer("reg_mat", reg_mat)
        self.node_proj = nn.Sequential(
            nn.Linear(N_BANDS, 32), nn.GELU())
        self.sp_att = nn.MultiheadAttention(32, n_head, batch_first=True)
        self.pos_embed = nn.Parameter(torch.randn(1, MAX_WIN, 32 * N_REG)
                                      * 0.02)
        self.t_att = nn.MultiheadAttention(32 * N_REG, n_head,
                                           batch_first=True)
        self.head = nn.Sequential(nn.Linear(32 * N_REG, d_out),
                                  nn.LayerNorm(d_out), nn.GELU())

    def forward(self, x, lens=None):
        B, T, _ = x.shape
        xr = x.reshape(B, T, 62, N_BANDS)             # 通道主序 (62, 5)
        xr = torch.einsum("btcf,cr->btrf", xr, self.reg_mat)   # → (B,T,12,5)
        h = self.node_proj(xr)                        # (B,T,12,32)
        h2 = h.reshape(B * T, N_REG, 32)
        h_sp, _ = self.sp_att(h2, h2, h2, attn_mask=None)
        g = h_sp.reshape(B, T, N_REG * 32) + self.pos_embed
        if lens is not None:                          # 时间掩码
            mask = torch.arange(T, device=x.device).unsqueeze(0) >= \
                lens.unsqueeze(1)
            g = g.masked_fill(mask.unsqueeze(-1), 0.0)
        g_out, _ = self.t_att(g, g, g, need_weights=False)
        if lens is not None:
            m2 = (torch.arange(T, device=x.device).unsqueeze(0) <
                  lens.unsqueeze(1)).float().unsqueeze(-1)
            g_out = (g_out * m2).sum(1) / lens.float().unsqueeze(-1).clamp(1)
        else:
            g_out = g_out.mean(1)
        return self.head(g_out)


# =========================================================================
# 3. 输运场: 逐类可学温度 (机制唯一真测试臂的机制参数)
# =========================================================================
def transport_field(zd, z_pool, tau_vec=None, class_mask=None):
    """吸引输运场 v(z) = Σ_j w_j (z_pool_j − z), w = softmax(−d²/τ).
    tau_vec: 逐源样本温度 (可学, 形状 (n_pool,)); class_mask: 类条件掩码."""
    d2 = ((zd.unsqueeze(1) - z_pool.unsqueeze(0)).pow(2).sum(-1))
    tau = tau_vec if tau_vec is not None else TAU0
    logits = -d2 / tau
    if class_mask is not None:
        logits = logits.masked_fill(~class_mask, float("-inf"))
    w = F.softmax(logits, dim=1)
    return (w.unsqueeze(-1) * (z_pool.unsqueeze(0) - zd.unsqueeze(1))).sum(1)


class EuDynNet(nn.Module):
    def __init__(self, n_subj=15, hidden=64):
        super().__init__()
        self.enc = OrthogonalEncoder()
        self.clf = nn.Sequential(
            nn.LayerNorm(D_Z), nn.Linear(D_Z, 128), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(128, N_CLS))
        self.subj_nets = nn.ModuleList([
            nn.Sequential(nn.Linear(D_Z, hidden), nn.GELU(),
                          nn.Linear(hidden, D_Z))
            for _ in range(n_subj)])
        self.alpha = nn.Parameter(torch.zeros(n_subj))
        # 输运温度逐类可学: softplus 保证 >0, 初值 TAU0 (log-space)
        self.log_tau = nn.Parameter(
            torch.full((N_CLS,), math.log(math.expm1(TAU0))))

    def z_global(self, x, lens=None):
        return self.enc(x, lens)

    def z_drift(self, x, k, lens=None):
        z = self.enc(x, lens)
        return z + self.alpha[k] * self.subj_nets[k](z)

    def logits(self, z):
        return self.clf(z)


# =========================================================================
# 4. 阶段一: DG 主干 (四臂共享; 每折每种子训一次, 克隆分发 — 消融公平)
# =========================================================================
def train_phase1(model, Xtr, ytr, lens_tr, epochs, seed):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=LR_P1)
    model.train()
    n = Xtr.size(0)
    idx = torch.randperm(n)
    for ep in range(epochs):
        perm = idx[torch.randperm(n)]
        for i in range(0, n, BS):
            bi = perm[i:i + BS]
            xb = Xtr[bi].to(M.DEVICE)
            yb = ytr[bi]
            lb = lens_tr[bi].to(M.DEVICE)
            opt.zero_grad()
            loss = F.cross_entropy(model.logits(model.z_global(xb, lb)), yb,
                                   label_smoothing=0.1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()


# =========================================================================
# 5. 四臂适配
# =========================================================================
def adapt_adapter(model, k, Xcal, ycal, lens_c, steps=STEPS, lr=LR_P2):
    """B 臂: 校准 CE 训 subject adapter (无输运; 训练与 v9g drift 臂同构,
    评估差异 = 不再施加输运)."""
    for p in model.parameters():
        p.requires_grad = False
    for p in model.subj_nets[k].parameters():
        p.requires_grad = True
    model.alpha.requires_grad = True
    opt = torch.optim.Adam([*model.subj_nets[k].parameters(), model.alpha],
                           lr=lr)
    for _ in range(steps):
        z0_c = model.z_global(Xcal, lens_c).detach()
        d_c = model.subj_nets[k](z0_c)
        zd_c = z0_c + model.alpha[k] * d_c
        loss = F.cross_entropy(model.logits(zd_c), ycal,
                               label_smoothing=0.1) \
            + LAM_REG * (d_c ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [*model.subj_nets[k].parameters(), model.alpha], 1.0)
        opt.step()
    model.eval()
    return model


def adapt_flow(model, k, z_pool, y_pool, Xcal, ycal, lens_c,
               steps=STEPS, lr=LR_P2, lr_tau=LR_TAU):
    """C 臂 (机制真测试): CE 在 K 步类条件输运之后计算 — 病灶1/2修复,
    梯度穿过输运场同时更新 adapter 与逐类温度 τ_c."""
    for p in model.parameters():
        p.requires_grad = False
    for p in model.subj_nets[k].parameters():
        p.requires_grad = True
    model.alpha.requires_grad = True
    model.log_tau.requires_grad = True
    opt = torch.optim.Adam([
        {"params": [*model.subj_nets[k].parameters(), model.alpha], "lr": lr},
        {"params": [model.log_tau], "lr": lr_tau}])
    cm = (ycal.unsqueeze(1) == y_pool.unsqueeze(0))
    for _ in range(steps):
        tau_src = F.softplus(model.log_tau)[y_pool]     # 每步重算 (log_tau 在变)
        z0_c = model.z_global(Xcal, lens_c).detach()
        d_c = model.subj_nets[k](z0_c)
        zd_c = z0_c + model.alpha[k] * d_c
        for _ in range(K_FLOW):          # 输运在前, 损失在后 (病灶1修复)
            zd_c = zd_c + ETA * transport_field(zd_c, z_pool, tau_src, cm)
        loss = F.cross_entropy(model.logits(zd_c), ycal,
                               label_smoothing=0.1) \
            + LAM_REG * (d_c ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [*model.subj_nets[k].parameters(), model.alpha, model.log_tau],
            1.0)
        opt.step()
    diag = {}
    with torch.no_grad():
        tau_src = F.softplus(model.log_tau)[y_pool]
        diag["tau_c"] = F.softplus(model.log_tau).cpu().tolist()
        z0_c = model.z_global(Xcal, lens_c)
        zd_c = z0_c + model.alpha[k] * model.subj_nets[k](z0_c)
        v = transport_field(zd_c, z_pool, tau_src, cm)
        diag["vnorm"] = float(v.norm(dim=1).mean().item())
        diag["alpha"] = float(model.alpha[k].item())
    model.eval()
    return model, diag


def adapt_finetune_l2sp(model, Xcal, ycal, lens_c, steps=STEPS, lr=LR_P2,
                        lam_sp=LAM_SP):
    """D 臂: 全参微调 + L2-SP (向阶段一源权重拉回, 防 1-shot 塌缩)."""
    theta0 = {n: p.detach().clone() for n, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad = True
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(steps):
        loss = F.cross_entropy(model.logits(model.z_global(Xcal, lens_c)),
                               ycal, label_smoothing=0.1)
        for n, p in model.named_parameters():
            loss = loss + lam_sp * ((p - theta0[n]) ** 2).sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    return model


def fit_ridge_head(z_pool, y_pool, lam=1e-3):
    """A 臂头: 源池岭回归 (冻结编码器) W = (ZᵀZ + λI)⁻¹ ZᵀY, Z 带偏置列."""
    Z = torch.cat([z_pool,
                   torch.ones(z_pool.size(0), 1, device=z_pool.device)], 1)
    Y = F.one_hot(y_pool, N_CLS).float()
    A = Z.T @ Z + lam * torch.eye(Z.size(1), device=Z.device)
    W = torch.linalg.solve(A, Z.T @ Y)
    return W.detach()


def collapse_diag(z_pool, y_pool):
    """类原型两两 |cos| 均值 (v10h 教训: 0.94→0.23 才是 engage 签名)."""
    with torch.no_grad():
        proto = torch.stack([z_pool[y_pool == c].mean(0)
                             for c in range(N_CLS)])
        pn = F.normalize(proto, dim=1)
        cos = (pn @ pn.T).abs()
        iu = torch.triu_indices(N_CLS, N_CLS, 1)
        return float(cos[iu[0], iu[1]].mean().item())


# =========================================================================
# 6. 评估
# =========================================================================
@torch.no_grad()
def eval_acc(model, X, y, k=None, z_pool=None, arm=None, W=None, y_pool=None,
             lens=None, log_tau=None):
    preds = []
    tau_vec = None
    if log_tau is not None and y_pool is not None:
        tau_vec = F.softplus(log_tau)[y_pool]
    for i in range(0, X.size(0), 256):
        xb = X[i:i + 256].to(M.DEVICE)
        lb = lens[i:i + 256].to(M.DEVICE) if lens is not None else None
        if arm == "proto-ridge":
            z = model.z_global(xb, lb)
            z1 = torch.cat([z, torch.ones(z.size(0), 1, device=z.device)], 1)
            lg = z1 @ W
        else:
            z = model.z_drift(xb, k, lb) if k is not None \
                else model.z_global(xb, lb)
            if arm == "adapter-flow":   # 评估时施加同款输运 (无类掩码)
                for _ in range(K_FLOW):
                    z = z + ETA * transport_field(z, z_pool, tau_vec, None)
            lg = model.logits(z)
        preds.append(lg.argmax(1).cpu())
    pred = torch.cat(preds)
    return float((pred == y).float().mean())


# =========================================================================
# 7. LOSO 驱动
# =========================================================================
def run_loso(X, y, subj, lens, shots_list, epochs, steps, arms, done,
             save_fn, tag, n_subjects, seed):
    Ns = int(subj.max()) + 1
    for s in range(Ns):
        tm = subj == s
        Xtr, ytr = X[~tm], torch.from_numpy(y[~tm]).long().to(M.DEVICE)
        lens_tr = lens[~tm]
        Xt, yt = X[tm], y[tm]
        lens_t = lens[tm]
        # 阶段一: 每折每种子只训一次, 四臂共享 (消融公平)
        torch.manual_seed(seed)
        np.random.seed(seed)
        model0 = EuDynNet(n_subj=n_subjects).to(M.DEVICE)
        train_phase1(model0, Xtr, ytr, lens_tr, epochs, seed)
        state0 = {k_: v.detach().clone()
                  for k_, v in model0.state_dict().items()}
        del model0
        torch.cuda.empty_cache()
        z_pool = None
        for shots in shots_list:
            calib_loc = draw_calibration(y[tm], shots, s, seed)
            calib_glob = np.where(tm)[0][calib_loc]
            test_final = np.ones(tm.sum(), dtype=bool)
            test_final[calib_loc] = False
            Xcal = X[calib_glob].to(M.DEVICE)
            ycal = torch.from_numpy(y[calib_glob]).long().to(M.DEVICE)
            lens_c = lens[calib_glob].to(M.DEVICE)
            Xt_test = Xt[test_final]
            yt_test = yt[test_final]
            lens_tt = lens_t[test_final]
            for arm in arms:
                if shots == 0 and arm != "proto-ridge":
                    continue   # 零样本只有 A 臂有意义
                key = f"{arm}_n{n_subjects}_s{s}_seed{seed}_shot{shots}"
                if key in done:
                    print(f"  [skip] {key}", flush=True)
                    continue
                t0 = time.time()
                model = EuDynNet(n_subj=n_subjects).to(M.DEVICE)
                model.load_state_dict(state0)
                # 源池 (冻结编码器特征) — 每折算一次, 惰性
                if z_pool is None:
                    with torch.no_grad():
                        z_pool = model.z_global(
                            Xtr.to(M.DEVICE), lens_tr.to(M.DEVICE)).detach()
                y_pool = ytr
                entry = {}
                if arm == "proto-ridge":
                    W = fit_ridge_head(z_pool, y_pool)
                    acc = eval_acc(model, Xt_test, yt_test, arm="proto-ridge",
                                   W=W, lens=lens_tt)
                elif arm == "adapter-only":
                    adapt_adapter(model, s, Xcal, ycal, lens_c, steps)
                    acc = eval_acc(model, Xt_test, yt_test, k=s,
                                   arm="adapter-only", lens=lens_tt)
                    entry["proto_cos"] = collapse_diag(z_pool, y_pool)
                elif arm == "adapter-flow":
                    model, diag = adapt_flow(model, s, z_pool, y_pool,
                                             Xcal, ycal, lens_c, steps)
                    acc = eval_acc(model, Xt_test, yt_test, k=s,
                                   z_pool=z_pool, y_pool=y_pool,
                                   arm="adapter-flow",
                                   log_tau=model.log_tau, lens=lens_tt)
                    entry.update(diag)
                    entry["proto_cos"] = collapse_diag(z_pool, y_pool)
                else:  # finetune-l2sp
                    adapt_finetune_l2sp(model, Xcal, ycal, lens_c, steps)
                    acc = eval_acc(model, Xt_test, yt_test,
                                   arm="finetune-l2sp", lens=lens_tt)
                entry["acc"] = acc
                save_fn(key, entry)
                print(f"    [{arm:<13} shot{shots:>2}] s{s} acc={acc*100:5.2f}%"
                      f" ({time.time()-t0:.0f}s)", flush=True)
                del model
                torch.cuda.empty_cache()


def _shot_of(key):
    last = key.split("_")[-1]
    return int(last[4:]) if last.startswith("shot") else -1


def summarize(done, arms, n_subjects, shots_list):
    print(f"\n{'='*80}\nV9H FAIR ARBITRATION SUMMARY "
          f"({n_subjects}subj, shots={shots_list})\n{'='*80}")
    stats = {}
    for arm in arms:
        for shots in shots_list:
            entries = [v for k_, v in done.items()
                       if k_.startswith(f"{arm}_n{n_subjects}_") and
                       _shot_of(k_) == shots]
            if entries:
                accs = np.array([e["acc"] for e in entries]) * 100
                stats[f"{arm}-s{shots}"] = dict(
                    mean=accs.mean(), std=accs.std(ddof=1), n=len(accs),
                    tau=np.mean([e.get("tau_c", [1]*N_CLS)[0]
                                 for e in entries]))
    for name, s_ in stats.items():
        print(f"  {name:<16} acc={s_['mean']:6.2f}±{s_['std']:.2f} "
              f"(n={s_['n']})")
    print("\n--- 仲裁裁决 (C vs B, P6 伞条款: |Δ|<1.0 判 NEUTRAL) ---")
    verdicts = []
    for shots in shots_list:
        if shots == 0:
            continue
        cs = [v for k_, v in done.items()
              if k_.startswith(f"adapter-flow_n{n_subjects}_") and
              _shot_of(k_) == shots]
        bs = [v for k_, v in done.items()
              if k_.startswith(f"adapter-only_n{n_subjects}_") and
              _shot_of(k_) == shots]
        if cs and bs and len(cs) == len(bs):
            ca = np.array([e["acc"] for e in cs]) * 100
            ba = np.array([e["acc"] for e in bs]) * 100
            d = ca - ba
            t, p = ttest_rel(ca, ba)
            if d.mean() >= 1.0 and p < 0.05:
                verdicts.append(f"shot{shots}: MECHANISM WIN "
                                f"Δ=+{d.mean():.2f} p={p:.3f}")
            elif abs(d.mean()) < 1.0:
                verdicts.append(f"shot{shots}: NEUTRAL "
                                f"Δ={d.mean():+.2f} p={p:.3f}")
            else:
                verdicts.append(f"shot{shots}: FAIL Δ={d.mean():+.2f} "
                                f"p={p:.3f}")
            print(f"  shot{shots:>2}: flow {ca.mean():.2f} vs "
                  f"adapter {ba.mean():.2f} → Δ={d.mean():+.2f} "
                  f"(t={t:.2f}, p={p:.3f})")
    print("\n".join(verdicts) if verdicts else "  (数据不足)")
    return verdicts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--fast", type=int, default=0)
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--shots", type=str, default="0,1,3,10")
    ap.add_argument("--models", type=str, default=None)
    ap.add_argument("--tag", type=str, default="v9h_fair_drift")
    args = ap.parse_args()
    if args.quick:
        args.subjects, args.seeds, args.epochs = 2, 1, 3
        args.steps = 20
        args.shots = "1,3"
        args.tag += "_quick"
        print("[QUICK MODE] 2 subjects, 1 seed, 3 epochs, 20 steps")
    if args.fast:
        args.subjects = args.fast
    seeds = M.ALL_SEEDS[args.seed_start: args.seed_start + args.seeds]
    if not seeds:
        raise SystemExit("--seed-start 越界")
    shots_list = [int(x) for x in args.shots.split(",")]
    arms = args.models.split(",") if args.models else ARMS
    assert all(a in ARMS for a in arms), arms

    X, y, subj, lens = build_de_seqs(args.subjects)
    out_path = os.path.join(M.RESULTS_DIR, f"eeg_{args.tag}_results.json")
    done = json.load(open(out_path)) if os.path.exists(out_path) else {}

    def save_fn(key, entry):
        done[key] = entry
        json.dump(done, open(out_path, "w"), indent=2)

    for seed in seeds:
        run_loso(X, y, subj, lens, shots_list, args.epochs, args.steps,
                 arms, done, save_fn, args.tag, args.subjects, seed)
    summarize(done, arms, args.subjects, shots_list)


if __name__ == "__main__":
    main()
