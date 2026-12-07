#!/usr/bin/env python3
"""
EEG v9c — 熵正则最优传输梯度流漂移 (OT-drift): 域泛化-适应统一框架
==================================================================================
数学原理 (2026-09-01 深夜, 用户指令: 不守生成原论文的 q=p, 找贴合"特征分布
  漂移到一起"的数学原理): **熵正则最优传输梯度流 (Entropic OT Gradient Flow)**.
  用户直觉 = Ben-David 域泛化界: 目标误差 ≤ 源误差 + 域间距离 — 把源/目标
  特征分布对齐 (域距离→0), 源分类器自然接管目标域.

元素映射 (与图像漂移模型逐项对照, 自熄语义真实回归):
  吸引场 V+ = 输运场 v(z) = Σ_s w(z,z_s)·(z_s − z) — 核平滑输运势的梯度流
              方向; **分布对齐时场自然消失** (自熄 = 收敛, 诊断 ‖v‖→0);
  排斥场 V- = 熵正则: 最大化输运后目标池的摊开度 (OT 经典退化 = 全部点塌缩
              到同一重心; 熵项防塌缩 — 原文 repeller 的忠实对应物);
  收敛判据 = 源⇄目标分布对齐 (域距离→0, 即场范数→0);
  判别性    = Ben-David 界: 源 CE + 校准 CE 提供类信号, 输运提供不变性;
  多步漂移  = 梯度流离散化 z_{t+1} = z_t + η·v(z_t), K=3 步 (P7 修复);
  类条件    = drift-cc 臂: 校准窗只向**同类**源样本输运 (P5 修复: 防边缘
              对齐混合类别).

残差结构 (用户 spec, 与 v9b 同): z(x,k) = z_global(x) + α_k·δ_k(x),
  δ_k = 每被试随机初始化小 MLP (破死鞍点), α_k 零起点 = 从纯泛化点出发.

协议/口径 (与 v9b/v10h 完全一致): LOSO 15 折 seed 42; 零校准(DG) 与
  校准后(DA) 双报告; 与 v10h 同折同种子同测试定义 → 跨文件配对合法.
判读 (P6 伞条款): 配对 Δ 点单位, |Δ|<1.0 → NEUTRAL; 硬裁决 = drift vs
  ce-reg ≥ +1.0 且 α engage ≥ 0.5 且 finetune-all 遗忘; 新增机制报告 =
  MMD²(源, 目标漂移表示) 从步0到步终的收缩曲线 (分布真的漂到一起的实锤).
缓存纪律 (v5f 教训): 键带 n{subj}, --quick 自动加 _quick 后缀.
"""
import argparse, json, os, sys, time, warnings
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import ttest_rel

import eeg_v5_coupling_experiment as M
import eeg_v5c_classic_uda as C5
import eeg_v8b_within_sanity as V8

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print(f"[v9c-otdrift] Device: {M.DEVICE}")

D_DE = 310
D_Z = 128
BS = 128
N_CLS = 4
EPOCHS = 50
STEPS = 50
N_SHOTS = 10
K_FLOW = 3                                # 多步漂移 (梯度流离散化步数)
ETA = 0.3                                 # 流步长 (smoke: 0.1 时 MMD 不收缩)
TAU = 1.0                                 # 输运权重温度
LAM_REPEL = 0.1                           # 熵正则 (smoke: 1.0 帮倒忙 −9.6 点)
BETA_REG = 1e-3
LR_P1 = 1e-3
LR_P2 = 1e-3
ARMS = ["noadapt", "ce-reg", "drift", "drift-cc", "drift-norepel",
        "finetune-all"]


# =========================================================================
# 1. 数据 (与 v9b 完全一致: 整试次 DE 均值 + 逐被试 z)
# =========================================================================
def build_de_trials(n_subjects):
    X, y, subj, sess, trial = V8.load_official_de_trial(n_subjects)
    X = X.astype(np.float64)
    for s in np.unique(subj):
        m = subj == s
        mu, sd = X[m].mean(0), X[m].std(0) + 1e-8
        X[m] = (X[m] - mu) / sd
    keys = np.unique(np.stack([subj, sess, trial], 1), axis=0)
    Xmean, ys, sids = [], [], []
    for k in keys:
        m = (subj == k[0]) & (sess == k[1]) & (trial == k[2])
        Xmean.append(X[m].mean(0).astype(np.float32))
        ys.append(y[m][0])
        sids.append(k[0])
    print(f"[v9c-data] {len(keys)} 试次", flush=True)
    return (torch.from_numpy(np.stack(Xmean)), np.array(ys), np.array(sids))


def draw_calibration(y_t, shots, s, seed):
    rng = np.random.default_rng(1000 + seed * 131 + s * 17)
    picks = []
    for c in range(N_CLS):
        idx_c = torch.nonzero(torch.from_numpy(y_t) == c,
                              as_tuple=False).flatten().numpy()
        k = min(shots, len(idx_c))
        picks.append(rng.choice(idx_c, size=k, replace=False))
    return np.concatenate(picks) if picks else np.array([], dtype=np.int64)


# =========================================================================
# 2. 网络 (与 v9b 同构)
# =========================================================================
class DriftNet(nn.Module):
    """z_global = enc(x); z(x,k) = z_global + α_k·δ_k(x). δ_k = 每被试
    随机初始化小 MLP (破死鞍点, v9b 教训); α 零起点 = 纯泛化点出发."""

    def __init__(self, d_in=D_DE, n_subj=15, hidden=64):
        super().__init__()
        self.enc, self.fd = C5.build_encoder(d_in)      # 310→256→128
        self.clf = nn.Sequential(
            nn.LayerNorm(self.fd), nn.Linear(self.fd, 128), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(128, N_CLS))
        self.subj_nets = nn.ModuleList([
            nn.Sequential(nn.Linear(self.fd, hidden), nn.GELU(),
                          nn.Linear(hidden, self.fd))
            for _ in range(n_subj)])
        self.alpha = nn.Parameter(torch.zeros(n_subj))

    def z_global(self, x):
        return self.enc(x)

    def z_drift(self, x, k):
        z = self.enc(x)
        return z + self.alpha[k] * self.subj_nets[k](z)

    def logits(self, z):
        return self.clf(z)


def rbf_mmd2(zs, zt):
    """无偏 MMD² (median sigma) — 机制报告用 (源池 vs 目标漂移表示)."""
    n, m = zs.size(0), zt.size(0)
    with torch.no_grad():
        cat = torch.cat([zs, zt], 0)
        pd = torch.pdist(cat, p=2)
        sigma = pd.median().clamp(min=1e-3) if pd.numel() > 0 \
            else torch.tensor(1.0, device=zs.device)

    def K(a, b):
        return torch.exp(-((a.unsqueeze(1) - b.unsqueeze(0))
                           .pow(2).sum(-1)) / (2.0 * sigma ** 2))
    kss, ktt, kst = K(zs, zs), K(zt, zt), K(zs, zt)
    return (kss.sum() - kss.diag().sum()) / max(n * (n - 1), 1) \
        - 2.0 * kst.mean() \
        + (ktt.sum() - ktt.diag().sum()) / max(m * (m - 1), 1)


# =========================================================================
# 3. 输运场 (吸引) 与 熵正则 (排斥)
# =========================================================================
def transport_field(zd, z_pool, tau=TAU, class_mask=None):
    """v(z) = Σ_s w(z,z_s)·(z_s − z) — 核平滑输运势的梯度流方向.
    class_mask (n, n_pool) bool → 类条件输运: 只向同类源样本漂移 (P5)."""
    d2 = ((zd.unsqueeze(1) - z_pool.unsqueeze(0)).pow(2).sum(-1))
    if class_mask is not None:
        logits = -d2 / tau
        logits = logits.masked_fill(~class_mask, float("-inf"))
        w = F.softmax(logits, dim=1)
    else:
        w = F.softmax(-d2 / tau, dim=1)
    return (w.unsqueeze(-1) * (z_pool.unsqueeze(0) - zd.unsqueeze(1))).sum(1)


def spread_potential(zd):
    """熵正则对应物 (排斥): 输运经典退化 = 全部点塌缩到同一重心.
    势 = −池内平均两两距离; 最小化 loss → 输运后分布保持摊开."""
    pd = torch.pdist(zd, p=2)
    return -pd.mean() if pd.numel() > 0 else torch.tensor(0.0, device=zd.device)


# =========================================================================
# 4. 阶段一 (与 v9b 同: 纯 DG 主干 ≡ de-full-mlp)
# =========================================================================
def train_phase1(model, Xtr, ytr, epochs, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=LR_P1, weight_decay=1e-4)
    model.train()
    n = Xtr.size(0)
    for _ in range(epochs):
        idx = torch.randperm(n)
        for i in range(0, n, BS):
            xb = Xtr[idx[i:i + BS]].to(M.DEVICE)
            yb = ytr[idx[i:i + BS]].to(M.DEVICE)
            opt.zero_grad()
            loss = F.cross_entropy(model.logits(model.z_global(xb)), yb,
                                   label_smoothing=0.1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()


@torch.no_grad()
def subject_global_centers(model, Xtr, subj_tr, n_subj):
    zs = model.z_global(Xtr.to(M.DEVICE))
    out = []
    for k in range(n_subj):
        m = subj_tr == k
        out.append(zs[m].mean(0) if m.any()
                   else torch.zeros(D_Z, device=zs.device))
    return torch.stack(out)


# =========================================================================
# 5. 阶段二 — OT 梯度流漂移
# =========================================================================
def adapt_flow(model, arm, k, z_pool, y_pool, Xtgt_unlab, Xcal, ycal,
               steps=STEPS, lr=LR_P2):
    """冻结 enc/clf, 训 net_k/α_k. 每步: 残差漂移 → K 步输运场迭代 →
    CE(校准) + 熵正则. drift-cc = 校准窗类条件输运; drift-norepel = 无熵项."""
    for p in model.parameters():
        p.requires_grad = False
    for p in model.subj_nets[k].parameters():
        p.requires_grad = True
    model.alpha.requires_grad = True
    opt = torch.optim.Adam([*model.subj_nets[k].parameters(), model.alpha],
                           lr=lr)
    use_flow = arm in ("drift", "drift-cc", "drift-norepel")
    use_cc = (arm == "drift-cc")
    use_repel = arm in ("drift", "drift-cc")
    diag = {"mmd0": 0.0, "mmdT": 0.0, "vnorm": 0.0}
    first = True
    for _ in range(steps):
        z0_c = model.z_global(Xcal).detach()
        d_c = model.subj_nets[k](z0_c)
        zd_c = z0_c + model.alpha[k] * d_c
        z0_t = model.z_global(Xtgt_unlab).detach()
        d_t = model.subj_nets[k](z0_t)
        zd_t = z0_t + model.alpha[k] * d_t
        ce = F.cross_entropy(model.logits(zd_c), ycal, label_smoothing=0.1)
        loss = ce + BETA_REG * (d_c ** 2).mean()
        if use_flow:
            cm = None
            if use_cc:
                cm = (ycal.unsqueeze(1) == y_pool.unsqueeze(0))   # (n_cal,n_src)
            for _ in range(K_FLOW):                # 多步漂移 (梯度流离散化)
                vc = transport_field(zd_c, z_pool, TAU, cm)
                vt = transport_field(zd_t, z_pool, TAU, None)
                zd_c = zd_c + ETA * vc
                zd_t = zd_t + ETA * vt
            if first:
                diag["mmd0"] = float(rbf_mmd2(z_pool, zd_t).item())
                first = False
            if use_repel:
                loss = loss + LAM_REPEL * spread_potential(zd_t)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [*model.subj_nets[k].parameters(), model.alpha], 1.0)
        opt.step()
    with torch.no_grad():
        z0_t = model.z_global(Xtgt_unlab)
        zd_t = z0_t + model.alpha[k] * model.subj_nets[k](z0_t)
        for _ in range(K_FLOW):
            zd_t = zd_t + ETA * transport_field(zd_t, z_pool, TAU, None)
        diag["mmdT"] = float(rbf_mmd2(z_pool, zd_t).item())
        diag["vnorm"] = float(
            transport_field(zd_t, z_pool, TAU, None).norm(dim=1).mean().item())
    diag.update({"alpha": float(model.alpha[k].item()),
                 "delta_norm": float(d_c.norm(dim=1).mean().item())})
    return model, diag


def adapt_finetune(model, Xcal, ycal, steps=STEPS, lr=LR_P2):
    for p in model.parameters():
        p.requires_grad = True
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(model.logits(model.z_global(Xcal)), ycal,
                               label_smoothing=0.1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()


@torch.no_grad()
def eval_acc(model, X, y, k=None, z_pool=None, bs=256):
    preds = []
    for i in range(0, X.size(0), bs):
        xb = X[i:i + bs].to(M.DEVICE)
        z = model.z_drift(xb, k) if k is not None else model.z_global(xb)
        if z_pool is not None:
            for _ in range(K_FLOW):      # 测试时同样输运 (与训练一致)
                z = z + ETA * transport_field(z, z_pool, TAU, None)
        preds.append(model.logits(z).argmax(1).cpu())
    pred = torch.cat(preds)
    return float((pred == y).float().mean())


# =========================================================================
# 6. LOSO 驱动 (与 v9b 同构)
# =========================================================================
def run_loso(X, y, subj, shots, epochs, steps, arms, done, save_fn, tag,
             n_subjects, seed):
    Ns = int(subj.max()) + 1
    for s in range(Ns):
        tm = subj == s
        test_glob = torch.nonzero(torch.from_numpy(tm),
                                  as_tuple=False).flatten()
        calib_loc = draw_calibration(y[tm], shots, s, seed)
        calib_glob = test_glob[calib_loc].tolist()
        test_mask = np.ones(len(y), dtype=bool)
        test_mask[calib_glob] = False
        test_final = np.where(tm & test_mask)[0]

        Xsrc = X[~tm].to(M.DEVICE)
        ysrc = torch.from_numpy(y[~tm]).long().to(M.DEVICE)
        subj_src = subj[~tm]
        Xtgt_unlab = X[test_final].to(M.DEVICE)
        Xcal = X[calib_glob].to(M.DEVICE)
        ycal = torch.from_numpy(y[calib_glob]).long().to(M.DEVICE)
        Xtest = X[test_final]
        ytest = y[test_final]
        Xtest_full = X[tm]
        ytest_full = y[tm]
        probe_glob = np.where(subj == (s + 1) % Ns)[0]
        Xprobe, yprobe = X[probe_glob], y[probe_glob]

        missing = [a for a in arms
                   if f"{tag}_{a}_n{n_subjects}_s{s}_seed{seed}_shot{shots}"
                   not in done]
        if not missing:
            print(f"  [skip] n{n_subjects} s{s} (all arms done)", flush=True)
            continue

        torch.manual_seed(seed)
        np.random.seed(seed)
        model = DriftNet(n_subj=n_subjects).to(M.DEVICE)
        train_phase1(model, Xsrc, ysrc, epochs, seed)
        with torch.no_grad():
            z_pool = model.z_global(Xsrc)          # 源池 (输运参照)
            y_pool = ysrc
        zs_acc = eval_acc(model, Xtest_full, ytest_full)
        src_before = eval_acc(model, Xprobe, yprobe)
        print(f"  [fold] n{n_subjects} s{s}: zero-shot={zs_acc * 100:.1f}% "
              f"calib={len(calib_glob)} test={len(test_final)}", flush=True)

        for arm in missing:
            key = f"{tag}_{arm}_n{n_subjects}_s{s}_seed{seed}_shot{shots}"
            torch.manual_seed(seed * 100 + ARMS.index(arm))
            t0 = time.time()
            entry = {"zero_shot": zs_acc, "src_before": src_before}
            if arm == "noadapt":
                acc = zs_acc
                entry.update(acc=zs_acc, alpha=0.0, delta_norm=0.0)
            elif arm in ("ce-reg", "drift", "drift-cc", "drift-norepel"):
                model, diag = adapt_flow(model, arm, s, z_pool, y_pool,
                                         Xtgt_unlab, Xcal, ycal, steps)
                acc = eval_acc(model, Xtest, ytest, k=s, z_pool=z_pool)
                entry.update(acc=acc, alpha=diag["alpha"],
                             delta_norm=diag["delta_norm"],
                             mmd0=diag["mmd0"], mmdT=diag["mmdT"],
                             vnorm=diag["vnorm"])
            elif arm == "finetune-all":
                adapt_finetune(model, Xcal, ycal, steps)
                acc = eval_acc(model, Xtest, ytest)
                src_after = eval_acc(model, Xprobe, yprobe)
                entry.update(acc=acc, src_after=src_after,
                             alpha=0.0, delta_norm=0.0)
            if arm != "finetune-all":
                src_after = eval_acc(model, Xprobe, yprobe)
                entry["src_after"] = src_after
            save_fn(key, entry)
            print(f"    [{arm:<14}] acc={acc * 100:.2f}% "
                  f"α={entry['alpha']:+.3f} ‖δ‖={entry['delta_norm']:.3f} "
                  f"mmd {entry.get('mmd0', 0):.3f}→{entry.get('mmdT', 0):.3f} "
                  f"‖v‖={entry.get('vnorm', 0):.3f} ({time.time() - t0:.0f}s)",
                  flush=True)
        del model
        torch.cuda.empty_cache()


# =========================================================================
# 7. 汇总 (与 v9b 同构 + 输运机制报告)
# =========================================================================
def load_v10h_ref(n_subj):
    fname = ("eeg_v10h_dame_de_quick_results.json" if n_subj < 15
             else "eeg_v10h_dame_de_results.json")
    path = os.path.join(M.RESULTS_DIR, fname)
    if not os.path.exists(path):
        print("  [ref] v10h 结果不存在 — 对照引用跳过", flush=True)
        return {}
    d = json.load(open(path))
    ref = defaultdict(dict)
    for k, v in d.items():
        if not (isinstance(k, str) and k.startswith(("de-full-mlp|", "dann-de|"))
                and isinstance(v, dict) and "acc" in v):
            continue
        arm, _, proto, cfg = k.split("|")
        if proto == "LOSO":
            ref[arm][cfg] = v["acc"]
    print(f"  [ref] v10h 对照载入: "
          f"{', '.join(f'{a}:{len(c)}折' for a, c in ref.items())}", flush=True)
    return ref


def summarize(done, tag, arms, n_subjects, shots, v10h_ref):
    stats = {}
    for arm in arms:
        entries = [v for k, v in done.items()
                   if k.startswith(f"{tag}_{arm}_n{n_subjects}_")
                   and isinstance(v, dict)]
        if not entries:
            continue
        accs = [e["acc"] for e in entries]
        stats[arm] = dict(mean=float(np.mean(accs)),
                          std=float(np.std(accs, ddof=1)) if len(accs) > 1
                          else 0.0, n=len(accs), entries=entries)
    print(f"\n{'=' * 80}\nV9C OT-DRIFT SUMMARY — {tag} "
          f"({n_subjects}subj x {shots}shot, LOSO)\n{'=' * 80}")
    print(f"  {'零校准(DG) 全局本征:':<24}"
          f"{np.mean([e['zero_shot'] for e in stats['noadapt']['entries']]) * 100:6.2f}%")
    for arm in arms:
        if arm not in stats:
            continue
        s = stats[arm]
        print(f"  {arm:<14} 校准后(DA) {s['mean'] * 100:6.2f}±{s['std'] * 100:.2f}"
              f" (n={s['n']})")
    for arm, cfg_acc in v10h_ref.items():
        name = {"de-full-mlp": "de-full-mlp(v10h)",
                "dann-de": "DANN(v10h,归纳式)"}[arm]
        print(f"  {name:<14} {'':8}{np.mean(list(cfg_acc.values())) * 100:6.2f}"
              f" (n={len(cfg_acc)}, v10h 同折引用)")
    print("--- 配对 Δ (点单位; |Δ|<1.0 = NEUTRAL; p 参考) ---", flush=True)
    base = stats.get("noadapt", {}).get("entries", [])
    ce_reg = stats.get("ce-reg", {}).get("entries", [])
    drift = stats.get("drift", {}).get("entries", [])
    drift_cc = stats.get("drift-cc", {}).get("entries", [])
    drift_nr = stats.get("drift-norepel", {}).get("entries", [])
    ft = stats.get("finetune-all", {}).get("entries", [])

    def paired(a, b):
        c = min(len(a), len(b))
        d = np.mean(np.array([x["acc"] for x in a[:c]])
                    - np.array([x["acc"] for x in b[:c]])) * 100
        _, p = ttest_rel([x["acc"] for x in a[:c]], [x["acc"] for x in b[:c]]) \
            if c > 1 else (None, float("nan"))
        return d, p

    verdicts = {}
    for a, b, key, label in (
            ("drift", "ce-reg", "drift>ce-reg", "OT 漂移对已知配方做加法"),
            ("drift-cc", "drift", "cc>drift", "类条件输运加法 (P5)"),
            ("drift", "drift-norepel", "drift>norepel", "熵正则防塌缩 (P6)"),
            ("drift", "noadapt", "drift>noadapt", "漂移对纯 DG 的净加法")):
        va, vb = stats.get(a, {}).get("entries", []), \
            stats.get(b, {}).get("entries", [])
        if va and vb:
            d, p = paired(va, vb)
            verdicts[key] = d >= 1.0
            print(f"  {a} vs {b}: Δ={d:+.2f} (p={p:.3f}) [{label}]", flush=True)
    if ft and base:
        d, p = paired(ft, base)
        print(f"  finetune-all vs noadapt: Δ={d:+.2f} (p={p:.3f}) "
              f"[全参微调对照]", flush=True)
    engage = float(np.mean([e["alpha"] > 0.05 and e["delta_norm"] > 0.1
                            for e in drift])) if drift else 0.0
    mmd0 = float(np.mean([e["mmd0"] for e in drift])) if drift else 0.0
    mmdT = float(np.mean([e["mmdT"] for e in drift])) if drift else 0.0
    vnorm = float(np.mean([e["vnorm"] for e in drift])) if drift else 0.0
    ft_src = float(np.mean([e["src_after"] - e["src_before"] for e in ft])) * 100 \
        if ft else 0.0
    verdicts["engage"] = engage >= 0.5
    verdicts["forgetting"] = ft_src < 0.0
    print(f"\n输运机制报告: MMD²(源,目标漂移) {mmd0:.3f}→{mmdT:.3f} "
          f"(→0 = 分布对齐实锤) | 终态场范数 ‖v‖={vnorm:.3f} (→0 = 自熄)")
    print(f"机制诊断: α engage={engage:.2f} | ft 源探针 Δ={ft_src:+.2f}pt")
    verdict = "PASS" if all(verdicts.values()) else "FAIL"
    print(f"硬裁决: {verdict}  " +
          " ".join(f"{k}={'✓' if v else '✗'}" for k, v in verdicts.items()))
    with open(os.path.join(M.RESULTS_DIR, "v9c_drift_ot_iterations.jsonl"),
              "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "tag": tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "subjects": n_subjects, "shots": shots,
            "stats": {k: {kk: vv for kk, vv in v.items() if kk != "entries"}
                      for k, v in stats.items()},
            "verdicts": verdicts, "engage": engage,
            "mmd0": mmd0, "mmdT": mmdT, "vnorm": vnorm,
            "ft_src_delta_pt": ft_src, "verdict": verdict,
        }, ensure_ascii=False) + "\n")
    print("[iter log] v9c_drift_ot_iterations.jsonl")


# =========================================================================
# 8. Main
# =========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="smoke: 2 被试, 1 种子, 2 epochs, 5 shots, 20 steps")
    ap.add_argument("--fast", type=int, default=0, help="前 N 被试")
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--n-shots", type=int, default=N_SHOTS)
    ap.add_argument("--adapt-steps", type=int, default=STEPS)
    ap.add_argument("--models", type=str, default=None, help="逗号分隔臂列表")
    ap.add_argument("--tag", type=str, default="v9c_drift_ot")
    args = ap.parse_args()
    if args.quick:
        args.subjects, args.seeds, args.epochs = 2, 1, 2
        args.n_shots, args.adapt_steps = 5, 20
        args.tag += "_quick"
        print("[QUICK MODE] 2 subjects, 1 seed, 2 epochs, 5 shots, 20 steps")
    if args.fast:
        args.subjects = args.fast
        print(f"[FAST MODE] {args.fast} subjects (iteration)")
    seeds = M.ALL_SEEDS[args.seed_start: args.seed_start + args.seeds]
    if not seeds:
        raise SystemExit("--seed-start 越界")
    models = args.models.split(",") if args.models else ARMS
    unknown = [m for m in models if m not in ARMS]
    if unknown:
        raise SystemExit(f"未知臂: {unknown} (可选 {ARMS})")

    X, y, subj = build_de_trials(args.subjects)
    out_path = os.path.join(M.RESULTS_DIR, f"eeg_{args.tag}_results.json")
    done = json.load(open(out_path)) if os.path.exists(out_path) else {}

    def save_fn(key, entry):
        done[key] = entry
        json.dump(done, open(out_path, "w"), indent=2)

    v10h_ref = load_v10h_ref(args.subjects)
    for seed in seeds:
        run_loso(X, y, subj, args.n_shots, args.epochs, args.adapt_steps,
                 models, done, save_fn, args.tag, args.subjects, seed)
    summarize(done, args.tag, models, args.subjects, args.n_shots, v10h_ref)


if __name__ == "__main__":
    main()
