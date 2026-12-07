#!/usr/bin/env python3
"""
EEG v9g — 情绪动力系统 (Eu-dynamical): 场条件定律的第四个检验点
================================================================================
设计定位 (2026-09-03, 用户与 EADN 提案逐层对照仓库判决后收敛):
  不是"更强的网络追 60%", 而是"已有实验结果约束理论 → 可验证的新贡献".
  v9g = 表示升级 (正交时空编码器, 修错1输入瓶口) + 情绪吸引动力 (类条件输运,
  drift-cc 语义) + 校准剂量曲线 {0,1,3,10}shot (定律预注册预测) + 四探针
  (情绪/被试探针、流形分离、轨迹稳定性) + 排斥场对照臂 (复现 v9b −9.6 判决).

预注册预测 (P6 伞条款, |Δ|<1.0 判 NEUTRAL):
  P-v9g-1: Δ(drift − finetune-all) 随 shot 单调递减; 仅 shot=1 处可能为正.
  P-v9g-2: drift+rep 全剂量 ≤ drift (排斥场在低 κ 场为负 — 第五重确认).
  P-v9g-3: 几何重构可见 (流形分离度 drift > no-drift, 精度可 NEUTRAL):
           机制价值 = 结构重组而非直接分类边际.
  P-v9g-4: no-drift (新编码器) vs v9c-ce-reg (旧MLP, 同折同种子同协议):
           表示升级的净收益 (错1 修复的直接度量).

协议: v9c/v9d 同族 — LOSO 15 折 × 种子42 × N-shot 校准 × 试次级无泄漏 ×
  零校准/校准后双报告; 跨文件与 v9c 结果配对合法 (done 键同构).
缓存: 独立 results/eeg_v9g_eudynamical_results.json (v5f 教训: --quick 独立键).
"""
import argparse, json, os, sys, time, warnings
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

print(f"[v9g-eudyn] Device: {M.DEVICE}")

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
TAU = 1.0
LAM_REPEL = 0.1
LR_P1 = 1e-3
LR_P2 = 1e-3
MAX_WIN = 16                              # 每试次窗口序列截断长度 (均值~16)
ARMS = ["finetune-all", "no-drift", "drift", "drift-rep"]
SHOTS_ALL = [0, 1, 3, 10]

# 12 脑区 (与 v5 REGION_GROUPS 一致的通道索引, 62ch → 12 区)
REGION_GROUPS = M.REGION_GROUPS


# =========================================================================
# 1. 数据: 官方 DE 窗序列 (保留时间动态 — 修错1) + 逐被试 z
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
    print(f"[v9g-data] {len(keys)} 试次, 均长 {np.mean(lens):.1f} 窗", flush=True)
    return (torch.stack(seqs), np.array(ys), np.array(sids),
            torch.tensor(lens))


def draw_calibration(y_t, shots, s, seed):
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
# 2. 正交时空编码器 (主贡献: 空间图注意力 × 时间注意力)
# =========================================================================
class OrthogonalEncoder(nn.Module):
    """DE 窗序列 (B,T,310) → 区域图节点 (B,T,12,5) → 空间 GAT → 时间注意力
    → z (B,128). 空间支 = "哪里激活", 时间支 = "状态如何变化"."""

    def __init__(self, d_out=D_Z, n_head=4):
        super().__init__()
        # 区域均值投影: 310 = 62ch×5band (通道主序) → 12 区 × 5band
        reg_mat = torch.zeros(62, N_REG)
        for r, g in enumerate(REGION_GROUPS):
            for ch in g:
                reg_mat[ch, r] = 1.0 / len(g)
        self.register_buffer("reg_mat", reg_mat)
        self.node_proj = nn.Sequential(
            nn.Linear(N_BANDS, 32), nn.GELU())
        self.adj = nn.Parameter(torch.zeros(N_REG, N_REG) * 0.1)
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
        adj_w = torch.softmax(self.adj / 0.5, dim=-1)  # 可学习区域邻接
        h_sp, _ = self.sp_att(h2, h2, h2,
                              attn_mask=None)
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
# 3. 漂移动力: 情绪吸引 (类条件输运) + 被试排斥 (对照臂)
# =========================================================================
def transport_field(zd, z_pool, tau=TAU, class_mask=None):
    d2 = ((zd.unsqueeze(1) - z_pool.unsqueeze(0)).pow(2).sum(-1))
    if class_mask is not None:
        logits = -d2 / tau
        logits = logits.masked_fill(~class_mask, float("-inf"))
        w = F.softmax(logits, dim=1)
    else:
        w = F.softmax(-d2 / tau, dim=1)
    return (w.unsqueeze(-1) * (z_pool.unsqueeze(0) - zd.unsqueeze(1))).sum(1)


def subject_repel_field(zd, S, eps=1e-2):
    """排斥场: 远离全部被试原型 (提案 E_s=Σ1/(‖θ−S_j‖²+ε) 的 −∇ 方向)."""
    d2 = ((zd.unsqueeze(1) - S.unsqueeze(0)).pow(2).sum(-1)) + eps
    f = (zd.unsqueeze(1) - S.unsqueeze(0)) / d2.unsqueeze(-1)
    return f.sum(1)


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

    def z_global(self, x, lens=None):
        return self.enc(x, lens)

    def z_drift(self, x, k, lens=None):
        z = self.enc(x, lens)
        return z + self.alpha[k] * self.subj_nets[k](z)

    def logits(self, z):
        return self.clf(z)


# =========================================================================
# 4. 训练: 阶段一 DG 主干 (ce-reg / no-drift) + 阶段二 漂移适应
# =========================================================================
def train_phase1(model, Xtr, ytr, lens_tr, epochs, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=LR_P1, weight_decay=1e-4)
    model.train()
    n = Xtr.size(0)
    for _ in range(epochs):
        idx = torch.randperm(n)
        for i in range(0, n, BS):
            bi = idx[i:i + BS]
            xb = Xtr[bi].to(M.DEVICE)
            yb = ytr[bi].to(M.DEVICE)
            lb = lens_tr[bi].to(M.DEVICE)
            opt.zero_grad()
            loss = F.cross_entropy(model.logits(model.z_global(xb, lb)), yb,
                                   label_smoothing=0.1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()


@torch.no_grad()
def subject_centers(model, X, subj_x, n_subj, lens_x=None):
    zs = model.z_global(X.to(M.DEVICE), lens_x.to(M.DEVICE)
                        if lens_x is not None else None)
    out = []
    for k in range(n_subj):
        m = subj_x == k
        out.append(zs[m].mean(0) if m.any()
                   else torch.zeros(D_Z, device=zs.device))
    return torch.stack(out)


def adapt_flow(model, arm, k, z_pool, y_pool, Xtgt_unlab, Xcal, ycal,
               lens_t, lens_c, S, steps=STEPS, lr=LR_P2):
    for p in model.parameters():
        p.requires_grad = False
    for p in model.subj_nets[k].parameters():
        p.requires_grad = True
    model.alpha.requires_grad = True
    opt = torch.optim.Adam([*model.subj_nets[k].parameters(), model.alpha],
                           lr=lr)
    use_repel = (arm == "drift-rep")
    has_cal = Xcal.size(0) > 0
    for _ in range(steps):
        ce = torch.tensor(0.0, device=M.DEVICE)
        z_pool_g = z_pool.detach()
        if has_cal:
            z0_c = model.z_global(Xcal, lens_c).detach()
            d_c = model.subj_nets[k](z0_c)
            zd_c = z0_c + model.alpha[k] * d_c
            ce = F.cross_entropy(model.logits(zd_c), ycal,
                                 label_smoothing=0.1)
        loss = ce + 1e-3 * (d_c ** 2).mean() if has_cal else \
            torch.tensor(0.0, device=M.DEVICE)
        # 漂移: 校准窗类条件吸引 + 目标窗无类吸引 (drift-cc 语义)
        if has_cal:
            cm = (ycal.unsqueeze(1) == y_pool.unsqueeze(0))
            for _ in range(K_FLOW):
                zd_c = zd_c + ETA * transport_field(zd_c, z_pool_g, TAU, cm)
        if not has_cal or arm != "no-drift":
            z0_t = model.z_global(Xtgt_unlab, lens_t).detach()
            d_t = model.subj_nets[k](z0_t)
            zd_t = z0_t + model.alpha[k] * d_t
            for _ in range(K_FLOW):
                zd_t = zd_t + ETA * transport_field(zd_t, z_pool_g, TAU, None)
                if use_repel:
                    zd_t = zd_t + LAM_REPEL * subject_repel_field(zd_t, S)
            if has_cal:
                loss = loss + 0.0          # 目标无标签窗只走流, 无损失项
        else:
            zd_t = None
        if has_cal:
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [*model.subj_nets[k].parameters(), model.alpha], 1.0)
            opt.step()
        else:
            # 0-shot: 漂移臂退化为纯输运 (无梯度), 与 v9f 零样本局同义
            break
    return model


def adapt_finetune(model, Xcal, ycal, lens_c, steps=STEPS, lr=LR_P2):
    if Xcal.size(0) == 0:
        return model                       # 0-shot finetune-all = noadapt
    for p in model.parameters():
        p.requires_grad = True
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(model.logits(model.z_global(Xcal, lens_c)),
                               ycal, label_smoothing=0.1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()


@torch.no_grad()
def eval_acc(model, X, y, k=None, z_pool=None, lens=None, arm=None, S=None):
    preds = []
    for i in range(0, X.size(0), 256):
        xb = X[i:i + 256].to(M.DEVICE)
        lb = lens[i:i + 256].to(M.DEVICE) if lens is not None else None
        z = model.z_drift(xb, k, lb) if k is not None else model.z_global(xb, lb)
        if z_pool is not None and arm in ("drift", "drift-rep"):
            for _ in range(K_FLOW):
                z = z + ETA * transport_field(z, z_pool, TAU, None)
                if arm == "drift-rep":
                    z = z + LAM_REPEL * subject_repel_field(z, S)
        preds.append(model.logits(z).argmax(1).cpu())
    pred = torch.cat(preds)
    return float((pred == y).float().mean())


# =========================================================================
# 5. 探针: 情绪/被试线性探针 + 流形分离 + 轨迹稳定性
# =========================================================================
def linear_probe(z_tr, y_tr, z_te, y_te, n_out):
    W = nn.Linear(z_tr.size(1), n_out).to(M.DEVICE)
    opt = torch.optim.Adam(W.parameters(), lr=1e-3)
    for _ in range(100):
        opt.zero_grad()
        loss = F.cross_entropy(W(z_tr), y_tr)
        loss.backward(); opt.step()
    return float((W(z_te).argmax(1) == y_te).float().mean())


def probe_report(model, zs_src, ys_src, subj_src, Xt, yt, subj_t, lens_t,
                 k=None, z_pool=None, arm=None, S=None):
    """四探针: 情绪探针 / 被试探针 / 流形分离 / 轨迹稳定性."""
    with torch.no_grad():
        zt = model.z_drift(Xt.to(M.DEVICE), k, lens_t.to(M.DEVICE)) \
            if k is not None else model.z_global(Xt.to(M.DEVICE),
                                                 lens_t.to(M.DEVICE))
        if z_pool is not None and arm in ("drift", "drift-rep"):
            traj = [zt.norm(dim=1).mean().item()]
            for _ in range(K_FLOW):
                zt = zt + ETA * transport_field(zt, z_pool, TAU, None)
                if arm == "drift-rep":
                    zt = zt + LAM_REPEL * subject_repel_field(zt, S)
                traj.append(zt.norm(dim=1).mean().item())
            stab = float(np.mean([abs(traj[i] - traj[i - 1])
                                  for i in range(1, len(traj))]))
        else:
            stab = 0.0
        zt = zt.detach()
    emo = linear_probe(zs_src, ys_src, zt, torch.from_numpy(yt).long()
                       .to(M.DEVICE), N_CLS)
    sub = linear_probe(zs_src, subj_src, zt,
                       torch.from_numpy(subj_t).long().to(M.DEVICE), 15)
    # 流形分离: 类间均值距离 / 类内均值距离 (目标池)
    zc = zt.cpu().numpy(); yc = yt
    intra, inter = [], []
    for c in range(N_CLS):
        mc = yc == c
        if mc.sum() > 1:
            d = ((zc[mc] - zc[mc].mean(0)) ** 2).sum(1) ** 0.5
            intra.append(d.mean())
    for a in range(N_CLS):
        for b in range(a + 1, N_CLS):
            if (yc == a).sum() and (yc == b).sum():
                inter.append(np.linalg.norm(zc[yc == a].mean(0)
                                            - zc[yc == b].mean(0)))
    sep = float(np.mean(inter) / (np.mean(intra) + 1e-8)) \
        if intra and inter else 0.0
    return {"emo_probe": emo, "subj_probe": sub, "sep": sep, "stab": stab}


# =========================================================================
# 6. LOSO 驱动
# =========================================================================
def run_loso(X, y, subj, lens, shots_list, epochs, steps, arms, done,
             save_fn, tag, n_subjects, seed):
    Ns = int(subj.max()) + 1
    for s in range(Ns):
        tm = subj == s
        Xtr, ytr = X[~tm], torch.from_numpy(y[~tm]).long().to(M.DEVICE)
        subj_tr = subj[~tm]
        lens_tr = lens[~tm]
        Xt, yt = X[tm], y[tm]
        subj_t = subj[tm]
        lens_t = lens[tm]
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
                key = f"{arm}_n{n_subjects}_s{s}_seed{seed}_shot{shots}"
                if key in done:
                    print(f"  [skip] {key}", flush=True)
                    continue
                t0 = time.time()
                torch.manual_seed(seed); np.random.seed(seed)
                model = EuDynNet(n_subj=n_subjects).to(M.DEVICE)
                train_phase1(model, Xtr, ytr, lens_tr, epochs, seed)
                z_pool = model.z_global(Xtr.to(M.DEVICE),
                                        lens_tr.to(M.DEVICE)).detach()
                y_pool = ytr
                S = subject_centers(model, Xtr, subj_tr, n_subjects,
                                    lens_tr)
                k = s
                if arm == "finetune-all":
                    adapt_finetune(model, Xcal, ycal, lens_c, steps)
                    acc = eval_acc(model, Xt_test, yt_test,
                                   lens=lens_tt, arm=None)
                elif arm == "no-drift":
                    acc = eval_acc(model, Xt_test, yt_test,
                                   lens=lens_tt, arm=None)
                else:
                    # 无标签漂移池 = 非校准目标窗 (shot=0 时 = 全部测试窗,
                    # 零样本输运 v9f 语义; shot>0 时 = 校准窗之外的目标窗)
                    adapt_flow(model, arm, k, z_pool, y_pool,
                               Xt[test_final].to(M.DEVICE), Xcal, ycal,
                               lens_t[test_final].to(M.DEVICE), lens_c, S,
                               steps)
                    acc = eval_acc(model, Xt_test, yt_test, k=k,
                                   z_pool=z_pool, lens=lens_tt, arm=arm,
                                   S=S)
                zs_src = model.z_global(Xtr.to(M.DEVICE),
                                        lens_tr.to(M.DEVICE)).detach()
                probes = probe_report(
                    model, zs_src, ytr, torch.from_numpy(subj_tr).long()
                    .to(M.DEVICE), Xt_test, yt_test, subj_t[test_final],
                    lens_tt, k=(None if arm in ("finetune-all", "no-drift")
                                else k), z_pool=(None if arm in
                                                 ("finetune-all", "no-drift")
                                                 else z_pool), arm=arm, S=S)
                entry = {"acc": acc, **probes}
                save_fn(key, entry)
                print(f"    [{arm:<12} shot{shots:>2}] s{s} acc={acc*100:5.2f}%"
                      f" emo={probes['emo_probe']*100:5.2f} "
                      f"subj={probes['subj_probe']*100:5.2f} "
                      f"sep={probes['sep']:.2f} ({time.time()-t0:.0f}s)",
                      flush=True)
                del model
                torch.cuda.empty_cache()


def summarize(done, arms, n_subjects, shots_list):
    print(f"\n{'='*80}\nV9G EU-DYNAMICAL SUMMARY "
          f"({n_subjects}subj, shots={shots_list})\n{'='*80}")
    stats = {}
    for arm in arms:
        for shots in shots_list:
            entries = [v for k, v in done.items()
                       if k.startswith(f"{arm}_n{n_subjects}_") and
                       k.endswith(f"_shot{shots}")]
            if entries:
                accs = np.array([e["acc"] for e in entries]) * 100
                stats[f"{arm}-s{shots}"] = dict(
                    mean=accs.mean(), std=accs.std(ddof=1), n=len(accs),
                    emo=np.mean([e["emo_probe"] for e in entries]) * 100,
                    subj=np.mean([e["subj_probe"] for e in entries]) * 100,
                    sep=np.mean([e["sep"] for e in entries]))
    for name, s in stats.items():
        print(f"  {name:<16} acc={s['mean']:6.2f}±{s['std']:.2f} (n={s['n']}) "
              f"| emo={s['emo']:.1f} subj={s['subj']:.1f} sep={s['sep']:.2f}")
    print("\n--- 剂量曲线 (注册预测 P-v9g-1) ---")
    for shots in shots_list:
        d = stats.get(f"drift-s{shots}")
        f = stats.get(f"finetune-all-s{shots}")
        if d and f:
            print(f"  shot{shots:>2}: drift {d['mean']:.2f} vs "
                  f"finetune-all {f['mean']:.2f} "
                  f"→ Δ={d['mean']-f['mean']:+.2f}")
    print("\n--- 排斥场判决 (注册预测 P-v9g-2) ---")
    for shots in shots_list:
        d = stats.get(f"drift-s{shots}")
        r = stats.get(f"drift-rep-s{shots}")
        if d and r:
            print(f"  shot{shots:>2}: drift {d['mean']:.2f} vs "
                  f"drift-rep {r['mean']:.2f} "
                  f"→ Δ={r['mean']-d['mean']:+.2f}")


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
    ap.add_argument("--tag", type=str, default="v9g_eudynamical")
    args = ap.parse_args()
    if args.quick:
        args.subjects, args.seeds, args.epochs = 2, 1, 3
        args.steps = 20
        args.shots = "1,10"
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
