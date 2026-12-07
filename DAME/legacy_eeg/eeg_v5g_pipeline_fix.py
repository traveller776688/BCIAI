#!/usr/bin/env python3
"""
EEG v5g — 管线修复 + DAME 冲高实验 (独立文件)
==================================================================================
动机 (2026-08-31 用户指令): 在 DAME 主架构 + PLV 耦合假设不变的前提下,
  尽一切合法手段把主表 LOSO 协议的正确率推向 80%+, 并与各基线同折同种子
  对比. 前期证据 (v5/v5b/v5c/v5d/v5e/v8): 直接迁移 34.37 / DeepCORAL 31.42
  / 经典 UDA ≈32 / 伪标签 NEUTRAL / 被试内协议仅 +3~4 点 — 缺口不来自协议
  或对齐机制. v8 审计 (未跑完 SVC 对比) 已定位数据管线三处嫌疑:
    ① 自算 DE (4s 窗段平均, 无平滑) vs 官方 de_movingAve (LDS 平滑)
    ② 窗口口径: 主管线 4s 窗 2s stride = 20 窗/trial (实测), 官方 4s 窗
       ≈1s stride = 35~42 窗/trial (实测, 随片段长度变化) — 样本少 ~2×
    ③ SVC 无超参搜索 (C=1, gamma=scale 固定)

设计 (全部在主表 LOSO 协议, 15 被试 × 3 种子, 同折同种子同测试集):
  诊断阶梯 (每级只变一个环节, 与历史数字逐级归因):
    L0 历史锚点: v5c NoAdapt-SVC 32.32 (自算DE) / v5d NoPL MLP / v5c DANN /
        主表 DAME 34.37
    L1 SVC-Fix:      官方 DE + v5c 同款源池化标准化 + C=1/scale
        → Δ vs L0 SVC = 纯特征差异 (自算 DE → 官方 DE)
    L2 SVC-Tune:     官方 DE + 逐被试 z-score + 源上网格调参 (C×γ)
        → Δ vs L1 = 标准化口径 + 调参
    L3 MLP-NoAdapt / DANN: v5c/v5d 同款深度臂实现, 官方 DE, 预算 args.epochs
        → Δ vs L0 深度臂 = 特征 + 预算 (两因素混合, 纯特征归因看 L1)
    L4 DAME-offwin:  M.DAME_Coupling 架构/损失/PLV 计算零改动, 原始窗改官方
        口径 (4s 窗 1s stride, 20→39 窗/trial), 预算 args.epochs
        → Δ vs 主表 DAME = 样本量×~2 + 预算 (两因素混合)

  被试内会话依赖臂 (2026-08-31 用户指令 "改成被试内迁移"; 折结构 = v5e,
  每被试 2 训 1 测 × 3 旋转, 可直接逐折配对 v5e 的 SVC 35.48 / NoPL 37.40):
    W1 SVC-Tune-W: 官方 DE + 逐被试 z + 网格调参 → Δ vs v5e SVC =
        特征 + 标准化 + 调参
    W2 MLP-W:      官方 DE + 训练会话统计量标准化 (v5e 同款防泄露口径) +
        args.epochs → Δ vs v5e NoPL = 特征 + 预算
    W3 DAME-W:     DAME 架构/PLV 零改动, 原始 4s/1s 窗, 被试内协议 (无历史锚点)
    若 W1/W2/W3 到 60~90 区间 → 管线无罪, 文献高分=深度主干能力, 论文主协议
    可改为会话依赖 (需在论文中明确标注, 与跨被试迁移是不同贡献); 若仍 ~40
    → 还有更底层的 bug (标签/文件映射/特征布局), 回查 v8 审计层.

诚实口径 (务必读):
  - 所有臂同折同种子同测试集 (LOSO, seeds=42/123/789); 标签绝不进损失.
  - L2 的网格 (C ∈ {0.1,1,10} × γ ∈ {scale,0.01}, 源内 3 折 CV) 只在源上
    选择; 网格选择用 ≤6000 分层采样, 最终拟合用 ≤12000 分层采样
    (rng=seed 确定性; 源全量 ≈35k 窗时 SVC 不可行) — 与 v5c 源全量口径
    的差异如实标注; L1 同样用 ≤12000 源采样.
  - L2 逐被试 z-score 用该被试全部窗口统计量 (文献标准做法, 传导式归一
    化, 不含标签信息); L1/L3 沿用 v5c 源池化统计量 — 两级分开标注.
  - L4 与主表 DAME 34.37 的差异 = 窗口 stride 2s→1s + epochs (15→args).
    架构/损失/PLV 计算零改动. 全量 15 被试时原始窗约 8.3GB RAM.
  - 80% 目标: 文献同协议 SOTA 为 78~88 (DDSPR/Coarse-to-Fine/DDA). 本文件
    只用合法手段 (特征/窗口/预算/调参), 达不成 80% 就如实报告, 不碰任何
    协议偷看或标签泄漏. --quick 的 tag 自动加 _quick 后缀 (v5f 教训:
    done 缓存只认名字不认口径).
"""
import json, os, sys, time, warnings
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.io import loadmat
from scipy.signal import decimate
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

import eeg_v5_coupling_experiment as M
import eeg_v5c_classic_uda as C5

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print(f"[v5g-pipeline-fix] Device: {M.DEVICE}")

FEAT_DIR = os.path.join(M.BASE_DIR, "SEED_IV", "eeg_feature_smooth")
GRIDCAP = 6000      # 网格选择用源采样上限
SVCCAP = 12000      # SVC 最终拟合用源采样上限
ARMS = ["SVC-Fix", "SVC-Tune", "MLP-NoAdapt", "DANN", "DAME-offwin",
        "SVC-Tune-W", "MLP-W", "DAME-W"]

# =========================================================================
# 1. 官方 DE 特征 (v8 移植, 增加缓存) + 逐被试 z-score
# =========================================================================
def load_official_de(n_subjects, variant="de_movingAve"):
    """官方 DE: 每被试 3 会话 × 24 试次 × W 窗 × 310. → X, y, subj, sess.
    标签映射 SESSION_LABELS 已由 v8 与 ReadMe.txt 逐位核对一致.
    缓存文件名带 _sess (v5f 教训: 缓存 key 必须反映内容)."""
    cache = os.path.join(M.RESULTS_DIR, f"de_cache_v5g_{n_subjects}_sess.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        print(f"[Official-DE] 缓存命中: {cache}")
        return d["X"], d["y"], d["subj"], d["sess"]
    subjects = sorted({int(f.split('_')[0])
                       for s in [1, 2, 3]
                       for f in os.listdir(os.path.join(FEAT_DIR, str(s)))
                       if f.endswith('.mat')})
    if n_subjects:
        subjects = subjects[:n_subjects]
    Xs, ys, ss, sesss = [], [], [], []
    t0 = time.time()
    for subj_id in subjects:
        for session in [1, 2, 3]:
            sess_dir = os.path.join(FEAT_DIR, str(session))
            fname = next((f for f in os.listdir(sess_dir)
                          if f.startswith(f"{subj_id}_") and f.endswith('.mat')), None)
            if fname is None:
                continue
            data = loadmat(os.path.join(sess_dir, fname))
            sess_labels = M.SESSION_LABELS[session]
            for t in range(24):
                var = next((k for k in data
                            if not k.startswith('__') and k.endswith(
                                f'{variant}{t + 1}')), None)
                if var is None:
                    continue
                feat = data[var]                      # (62, W, 5), W 随试次长度变化
                W = feat.shape[1]
                feat = feat.transpose(1, 0, 2).reshape(W, -1)     # (W, 310)
                Xs.append(feat)
                ys += [sess_labels[t]] * W
                ss += [subj_id - 1] * W
                sesss += [session] * W
        print(f"  [Official-DE] subject {subj_id}: {len(Xs)} windows "
              f"({time.time() - t0:.0f}s)", flush=True)
    X = np.concatenate(Xs, axis=0).astype(np.float32)
    y = np.array(ys, dtype=np.int64)
    subj = np.array(ss, dtype=np.int64)
    sess = np.array(sesss, dtype=np.int64)
    np.savez(cache, X=X, y=y, subj=subj, sess=sess)
    print(f"[Official-DE] {variant}: {X.shape} | {len(subjects)} subjects | "
          f"classes={np.bincount(y).tolist()} | cached {cache}")
    return X, y, subj, sess

def zscore_per_subject(X, subj):
    """逐被试 z-score (该被试全部窗口统计量, 传导式归一化 — 文献标准做法)."""
    Xz = X.copy()
    for s in np.unique(subj):
        m = subj == s
        mu, sd = Xz[m].mean(0, keepdims=True), Xz[m].std(0, keepdims=True) + 1e-8
        Xz[m] = (Xz[m] - mu) / sd
    return Xz

# =========================================================================
# 2. SVC 臂 (L1: 固定超参; L2: 网格调参)
# =========================================================================
def _standardize_source(Xs, Xt):
    """v5c 同款: 源池化统计量."""
    mu, sd = Xs.mean(0, keepdims=True), Xs.std(0, keepdims=True) + 1e-8
    return (Xs - mu) / sd, (Xt - mu) / sd

def _stratified_sample(y, cap, rng):
    """按类分层采样 ≤cap 个索引 (确定性, rng=seed)."""
    idx = []
    for c in np.unique(y):
        mc = np.where(y == c)[0]
        k = min(len(mc), max(cap // len(np.unique(y)), 1))
        idx.append(rng.choice(mc, k, replace=False))
    return np.concatenate(idx)

def _svc_fixed_fold(Zs, ys, Zt, yt, seed):
    svc = SVC(C=1.0, kernel="rbf", gamma="scale", random_state=seed)
    svc.fit(Zs, ys)
    return (svc.predict(Zt) == yt).mean()

def _svc_tuned_fold(Zs, ys, Zt, yt, seed):
    """网格 (C×γ, 源内 3 折 CV) 在 ≤GRIDCAP 源采样上选参, ≤SVCCAP 上最终拟合."""
    rng = np.random.RandomState(seed)
    gi = _stratified_sample(ys, min(len(Zs), GRIDCAP), rng)
    gs, gys = Zs[gi], ys[gi]
    best, best_acc = None, -1.0
    for C in (0.1, 1.0, 10.0):
        for gamma in ("scale", 0.01):
            skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
            accs = []
            for tri, vai in skf.split(gs, gys):
                svc = SVC(C=C, kernel="rbf", gamma=gamma, random_state=seed)
                svc.fit(gs[tri], gys[tri])
                accs.append((svc.predict(gs[vai]) == gys[vai]).mean())
            if np.mean(accs) > best_acc:
                best_acc, best = np.mean(accs), (C, gamma)
    fi = _stratified_sample(ys, min(len(Zs), SVCCAP), rng)
    svc = SVC(C=best[0], kernel="rbf", gamma=best[1], random_state=seed)
    svc.fit(Zs[fi], ys[fi])
    return (svc.predict(Zt) == yt).mean(), best

def run_svc_arm(arm, Xde, y, subj, seeds, done, save_fn, verbose=True):
    """L1 (SVC-Fix, 源池化 norm, C=1/scale) / L2 (SVC-Tune, 逐被试 z, 网格)."""
    tuned = (arm == "SVC-Tune")
    X_work = zscore_per_subject(Xde, subj) if tuned else Xde
    Ns = int(subj.max()) + 1
    for seed in seeds:
        np.random.seed(seed)
        for s in range(Ns):
            key = f"{arm}_s{s}_seed{seed}"
            if key in done:
                print(f"  [skip] {key} (done)")
                continue
            tm = subj == s
            t0 = time.time()
            if tuned:
                Zs, Zt = X_work[~tm], X_work[tm]   # 逐被试 z 已预置, 折内不再算统计量
                acc, info = _svc_tuned_fold(Zs, y[~tm], Zt, y[tm], seed)
                print(f"  [{s + 1}/{Ns}] seed{seed} acc={acc:.4f} "
                      f"best={info} ({time.time() - t0:.0f}s)", flush=True)
            else:
                Zs, Zt = _standardize_source(X_work[~tm], X_work[tm])
                fi = _stratified_sample(y[~tm], min(len(Zs), SVCCAP),
                                        np.random.RandomState(seed))
                acc = _svc_fixed_fold(Zs[fi], y[~tm][fi], Zt, y[tm], seed)
                print(f"  [{s + 1}/{Ns}] seed{seed} acc={acc:.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
            save_fn(key, acc)

# =========================================================================
# 3. MLP NoAdapt 深度臂 (v5e PL_MLP 编码器移植, 纯源 CE, 无偷看)
# =========================================================================
class NoAdaptMLP(nn.Module):
    def __init__(self, d_in=310, nc=M.N_CLASSES):
        super().__init__()
        self.enc, self.fd = C5.build_encoder(d_in)   # 310→256→128 (v5c/v5d 同款)
        self.task = nn.Linear(self.fd, nc)

    def forward(self, X):
        return self.task(self.enc(X))

def train_epoch_mlp(model, Xs, ys, opt, bs=M.BATCH_SIZE):
    """纯源 CE + label smoothing (与 v5d NoPL 无伪标签时同)."""
    model.train()
    n = Xs.size(0)
    idx = torch.randperm(n)
    tot = 0.0
    for i in range(0, n, bs):
        bidx = idx[i:i + bs]
        loss = F.cross_entropy(model(Xs[bidx]), ys[bidx], label_smoothing=0.1)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot += loss.item()
    return tot / max(1, int(np.ceil(n / bs)))

def run_mlp_arm(Xde, y, subj, seeds, epochs, done, save_fn, verbose=True):
    """MLP-NoAdapt: 源池化 norm (v5c 同款), 官方 DE, epochs 预算."""
    Ns = int(subj.max()) + 1
    for seed in seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        for s in range(Ns):
            key = f"MLP-NoAdapt_s{s}_seed{seed}"
            if key in done:
                print(f"  [skip] {key} (done)")
                continue
            tm = subj == s
            Zs, Zt = _standardize_source(Xde[~tm], Xde[tm])
            Xs = torch.from_numpy(Zs).float().to(M.DEVICE)
            Xt = torch.from_numpy(Zt).float().to(M.DEVICE)
            ys_t = torch.from_numpy(y[~tm]).long().to(M.DEVICE)
            yt_t = torch.from_numpy(y[tm]).long()
            model = NoAdaptMLP().to(M.DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=M.LR, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                opt, T_0=10, T_mult=2)
            t0 = time.time()
            for ep in range(epochs):
                loss = train_epoch_mlp(model, Xs, ys_t, opt)
                sched.step()
                if verbose and (ep % 5 == 4 or ep == epochs - 1):
                    acc, _ = M.evaluate(model, Xt, yt_t)
                    print(f"    [{s + 1}/{Ns}] ep{ep + 1}: loss={loss:.3f} "
                          f"val_acc={acc:.3f} ({time.time() - t0:.0f}s)", flush=True)
            acc, pred = M.evaluate(model, Xt, yt_t)
            print(f"  [{s + 1}/{Ns}] seed{seed} acc={acc:.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            save_fn(key, acc)
            del model, opt
            torch.cuda.empty_cache()

# =========================================================================
# 4. 被试内 session-dependent 臂 (v5e 同折结构: 每被试 2 训 1 测 × 3 旋转)
# =========================================================================
def run_svc_within(Xde, y, subj, sess, seeds, done, save_fn, verbose=True):
    """SVC-Tune-W: 逐被试 z + 网格调参, 被试内协议 (与 v5e SVC 35.48 同折结构,
    可直接逐折配对). 逐被试 z 用该被试全部窗口统计量 (传导式, 与 LOSO 臂同口径)."""
    X_work = zscore_per_subject(Xde, subj)
    Ns = int(subj.max()) + 1
    for seed in seeds:
        np.random.seed(seed)
        for s in range(Ns):
            tm = subj == s
            for sess_test in [1, 2, 3]:
                key = f"SVC-Tune-W_s{s}_sess{sess_test}_seed{seed}"
                if key in done:
                    print(f"  [skip] {key} (done)")
                    continue
                te = tm & (sess == sess_test)
                tr = tm & ~te
                if te.sum() == 0 or tr.sum() == 0:
                    print(f"  [skip] {key} (空折)")
                    continue
                t0 = time.time()
                acc, info = _svc_tuned_fold(X_work[tr], y[tr], X_work[te], y[te], seed)
                print(f"  [{s + 1}/{Ns} sess{sess_test}] seed{seed} acc={acc:.4f} "
                      f"best={info} ({time.time() - t0:.0f}s)", flush=True)
                save_fn(key, acc)

def run_mlp_within(Xde, y, subj, sess, seeds, epochs, done, save_fn, verbose=True):
    """MLP-W: 训练会话统计量标准化 (v5e 同款防泄露口径) + 官方 DE + epochs 预算.
    与 v5e NoPL 37.40 的差异 = 特征 (自算→官方) + 预算 (15→epochs)."""
    Ns = int(subj.max()) + 1
    for seed in seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        for s in range(Ns):
            tm = subj == s
            for sess_test in [1, 2, 3]:
                key = f"MLP-W_s{s}_sess{sess_test}_seed{seed}"
                if key in done:
                    print(f"  [skip] {key} (done)")
                    continue
                te = tm & (sess == sess_test)
                tr = tm & ~te
                if te.sum() == 0 or tr.sum() == 0:
                    print(f"  [skip] {key} (空折)")
                    continue
                Zs, Zt = _standardize_source(Xde[tr], Xde[te])
                Xs = torch.from_numpy(Zs).float().to(M.DEVICE)
                Xt = torch.from_numpy(Zt).float().to(M.DEVICE)
                ys_t = torch.from_numpy(y[tr]).long().to(M.DEVICE)
                yt_t = torch.from_numpy(y[te]).long()
                model = NoAdaptMLP().to(M.DEVICE)
                opt = torch.optim.AdamW(model.parameters(), lr=M.LR, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                    opt, T_0=10, T_mult=2)
                t0 = time.time()
                for ep in range(epochs):
                    loss = train_epoch_mlp(model, Xs, ys_t, opt)
                    sched.step()
                    if verbose and (ep % 5 == 4 or ep == epochs - 1):
                        acc, _ = M.evaluate(model, Xt, yt_t)
                        print(f"    [{s + 1}/{Ns} sess{sess_test}] ep{ep + 1}: "
                              f"loss={loss:.3f} val_acc={acc:.3f} "
                              f"({time.time() - t0:.0f}s)", flush=True)
                acc, pred = M.evaluate(model, Xt, yt_t)
                print(f"  [{s + 1}/{Ns} sess{sess_test}] seed{seed} acc={acc:.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
                save_fn(key, acc)
                del model, opt
                torch.cuda.empty_cache()

def dame_session_within(X, y, subj, wid, pair_idx, seeds, epochs, done, save_fn,
                        verbose=True):
    """DAME-W: DAME 架构/损失/PLV 零改动, 被试内 session-dependent (v5e 同折
    结构). 训练循环 = M.loso_v5 内循环的按被试移植 (set_epoch/train_epoch_dame/
    calibrate_omega/evaluate 原样)."""
    Ns = int(subj.max().item()) + 1
    for seed in seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        for s in range(Ns):
            for sess_test in [1, 2, 3]:
                key = f"DAME-W_dame_s{s}_sess{sess_test}_seed{seed}"
                if key in done:
                    print(f"  [skip] {key} (done)")
                    continue
                tm = (subj == s) & (wid[:, 1] == sess_test)
                trm = (subj == s) & (wid[:, 1] != sess_test)
                if tm.sum() == 0 or trm.sum() == 0:
                    print(f"  [skip] {key} (空折)")
                    continue
                X_train, y_train = X[trm], y[trm]
                X_test, y_test = X[tm], y[tm]
                train_glob = torch.nonzero(trm).flatten().tolist()
                g2l = {g: li for li, g in enumerate(train_glob)}
                pair_map = {g2l[a]: g2l[b] for a, b in pair_idx.tolist()
                            if a in g2l and b in g2l}
                plv_adj = M.compute_plv_adjacency(M.REGION_GROUPS, X_train)
                model = M.MODEL_SPECS["DAME-C5"]["fn"](plv_adj).to(M.DEVICE)
                opt = torch.optim.AdamW(model.parameters(), lr=M.LR, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                    opt, T_0=10, T_mult=2)
                t0 = time.time()
                for ep in range(epochs):
                    model.set_epoch(ep, epochs)
                    loss = M.train_epoch_dame(model, X_train, y_train, pair_map, opt)
                    sched.step()
                    if verbose and (ep % 5 == 4 or ep == epochs - 1):
                        acc, _ = M.evaluate(model, X_test, y_test, is_dame=True)
                        print(f"    [{s + 1}/{Ns} sess{sess_test}] ep{ep + 1}: "
                              f"loss={loss:.3f} val_acc={acc:.3f} "
                              f"({time.time() - t0:.0f}s)", flush=True)
                model.mutual.calibrate_omega()
                acc, pred = M.evaluate(model, X_test, y_test, is_dame=True)
                print(f"  [{s + 1}/{Ns} sess{sess_test}] seed{seed} acc={acc:.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
                save_fn(key, acc)
                del model, opt
                torch.cuda.empty_cache()

# =========================================================================
# 5. DAME 臂 (LOSO) — 架构/损失/PLV 零改动, 只换窗口口径 (4s 窗 1s stride)
# =========================================================================
def load_raw_offwin(n_subjects):
    """原始窗官方口径: 4s 窗 1s stride (20→39 窗/trial). 其余与
    M.load_raw_with_pairs 完全一致 (decimate 4, 逐被试 z-score,
    SESSION_LABELS, cross-trial pair 构建). 全量 15 被试 ≈8.3GB RAM."""
    subjects = sorted({int(f.split('_')[0])
                       for s in [1, 2, 3]
                       for f in os.listdir(os.path.join(M.RAW_DIR, str(s)))
                       if f.endswith('.mat')})
    if n_subjects:
        subjects = subjects[:n_subjects]
    stride = M.FS_TARGET              # 1s (官方口径); 主管线 = 2*FS_TARGET
    all_X, all_y, all_subj, all_wid = [], [], [], []
    t0 = time.time()
    for subj_id in subjects:
        trials, labels, wids = [], [], []
        for session in [1, 2, 3]:
            sess_dir = os.path.join(M.RAW_DIR, str(session))
            fname = next((f for f in os.listdir(sess_dir)
                          if f.startswith(f"{subj_id}_") and f.endswith('.mat')), None)
            if fname is None:
                continue
            data = loadmat(os.path.join(sess_dir, fname))
            sess_labels = M.SESSION_LABELS[session]
            for t in range(24):
                var = next((k for k in data
                            if not k.startswith('__') and k.endswith(f'_eeg{t + 1}')), None)
                if var is None:
                    continue
                trials.append(np.nan_to_num(data[var]).astype(np.float64))
                labels.append(sess_labels[t])
                wids.append((session, t))
        if not trials:
            continue
        trials = [decimate(tr, 4, axis=1).astype(np.float32) for tr in trials]
        cat = np.concatenate(trials, axis=1)
        mu = cat.mean(axis=1, keepdims=True)
        sd = cat.std(axis=1, keepdims=True) + 1e-8
        del cat
        for ds, lab, wid in zip(trials, labels, wids):
            ds = (ds - mu) / sd
            T = ds.shape[1]
            k = 0
            for st in range(0, T - M.WINDOW_SAMPLES + 1, stride):
                all_X.append(torch.from_numpy(ds[:, st:st + M.WINDOW_SAMPLES].copy()))
                all_y.append(lab); all_subj.append(subj_id - 1)
                all_wid.append((subj_id - 1, wid[0], wid[1], k))
                k += 1
        print(f"  [Raw-offwin] subject {subj_id}: {len(all_X)} windows "
              f"({time.time() - t0:.0f}s)", flush=True)
    X = torch.stack(all_X)
    y = torch.tensor(all_y, dtype=torch.long)
    subj = torch.tensor(all_subj, dtype=torch.long)
    wid = torch.tensor([[w[0], w[1], w[2], w[3]] for w in all_wid],
                       dtype=torch.long)   # (subj, session, trial, k)
    pos = {}
    for i, key in enumerate(all_wid):
        s, sess, tr, k = key
        pos.setdefault((s, sess, tr), {})[k] = i
    by_sess = {}
    for (s, sess, tr), win_map in pos.items():
        by_sess.setdefault((s, sess), {})[tr] = win_map
    pair_a, pair_b = [], []
    for (s, sess), trials_ in by_sess.items():
        trs = sorted(trials_)
        for t_cur, t_nxt in zip(trs[:-1], trs[1:]):
            pair_a.append(trials_[t_cur][max(trials_[t_cur].keys())])
            pair_b.append(trials_[t_nxt][min(trials_[t_nxt].keys())])
    pair_idx = torch.stack([torch.tensor(pair_a), torch.tensor(pair_b)], dim=1)
    print(f"[Raw-offwin] {X.shape[0]} windows | {len(subjects)} subjects | "
          f"classes={dict(Counter(all_y))} | pairs={len(pair_idx)} "
          f"({time.time() - t0:.0f}s)", flush=True)
    return X, y, subj, pair_idx, wid

# =========================================================================
# 5. Main
# =========================================================================
def main():
    import argparse
    from scipy import stats as sps
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: 2 subjects, 1 seed, 2 epochs (tag 自动加 _quick)")
    ap.add_argument("--fast", type=int, default=0,
                    help="fast iteration: use first N subjects")
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=50,
                    help="深度臂预算 (主表 DAME 为 15; L4 冲高用 50)")
    ap.add_argument("--tag", type=str, default="v5g_pipefix")
    ap.add_argument("--models", type=str, default=None,
                    help="逗号分隔, 默认全部: " + ",".join(ARMS))
    args = ap.parse_args()

    if args.quick:
        args.subjects, args.seeds, args.epochs = 2, 1, 2
        args.tag += "_quick"          # v5f 教训: done 缓存只认名字不认口径
        print("[QUICK MODE] 2 subjects, 1 seed, 2 epochs (smoke)")
    if args.fast:
        args.subjects = args.fast
        print(f"[FAST MODE] {args.fast} subjects (iteration)")

    seeds = M.ALL_SEEDS[args.seed_start: args.seed_start + args.seeds]
    if not seeds:
        raise SystemExit("--seed-start 越界 (ALL_SEEDS 共 3 个)")
    arms = args.models.split(",") if args.models else list(ARMS)
    for a in arms:
        if a not in ARMS:
            raise SystemExit(f"未知臂 {a}; 可选: {ARMS}")

    out_path = os.path.join(M.RESULTS_DIR, f"eeg_{args.tag}_results.json")
    done = json.load(open(out_path)) if os.path.exists(out_path) else {}

    def save_fn(key, acc):
        done[key] = float(acc)
        json.dump(done, open(out_path, "w"), indent=2)

    # ---- 官方 DE (基线臂共用) ----
    need_de = any(a in ("SVC-Fix", "SVC-Tune", "MLP-NoAdapt", "DANN",
                        "SVC-Tune-W", "MLP-W") for a in arms)
    if need_de:
        Xde, y, subj, sess = load_official_de(args.subjects)
        print(f"[官方 DE] {Xde.shape[0]} 窗 × {Xde.shape[1]} 维, "
              f"classes={np.bincount(y).tolist()}")

    for arm in arms:
        print(f"\n{'=' * 60}\nARM: {arm}\n{'=' * 60}", flush=True)
        if arm in ("SVC-Fix", "SVC-Tune"):
            run_svc_arm(arm, Xde, y, subj, seeds, done, save_fn)
        elif arm == "MLP-NoAdapt":
            run_mlp_arm(Xde, y, subj, seeds, args.epochs, done, save_fn)
        elif arm == "DANN":
            # v5c DANN 臂实现原样复用 (传导式, 源池化 norm), 只换特征与预算
            C5.run_deep_arm("DANN", Xde, y, subj, seeds, args.epochs, done, save_fn)
        elif arm == "SVC-Tune-W":
            run_svc_within(Xde, y, subj, sess, seeds, done, save_fn)
        elif arm == "MLP-W":
            run_mlp_within(Xde, y, subj, sess, seeds, args.epochs, done, save_fn)
        elif arm in ("DAME-offwin", "DAME-W"):
            Xr, yr, subjr, pair_idx, widr = load_raw_offwin(args.subjects)
            if arm == "DAME-offwin":
                M.loso_v5(MODEL_FN, Xr, yr, subjr, pair_idx, seeds,
                          epochs=args.epochs, kind="dame",
                          done_folds=done, save_fn=save_fn, tag="DAME-offwin")
            else:
                dame_session_within(Xr, yr, subjr, widr, pair_idx, seeds,
                                    args.epochs, done, save_fn)
            del Xr, yr, subjr, pair_idx, widr
            torch.cuda.empty_cache()

    # ---- Summary ----
    stats = {}
    for name in arms:
        fold_accs = [v for k, v in done.items()
                     if k.startswith(f"{name}_") and isinstance(v, float)]
        if not fold_accs:
            continue
        stats[name] = {
            "mean": float(np.mean(fold_accs)),
            "std": float(np.std(fold_accs, ddof=1)) if len(fold_accs) > 1 else 0.0,
            "n_folds": len(fold_accs), "folds": fold_accs,
        }

    print(f"\n{'=' * 70}\nV5G PIPELINE-FIX SUMMARY — {args.tag} "
          f"({args.subjects}subj x {args.seeds}seed x {args.epochs}ep, "
          f"LOSO, 官方 de_movingAve; DAME-offwin = 原始 4s/1s 窗)\n{'=' * 70}")
    for name in arms:
        if name not in stats:
            continue
        s = stats[name]
        print(f"{name:<16} {s['mean'] * 100:>6.2f}±{s['std'] * 100:.2f} "
              f"(n={s['n_folds']})")

    # ---- 历史锚点 + 配对 Δ (点单位, P6 |Δ|<1.0 → NEUTRAL) ----
    # 锚点文件固定 (2026-08-31 修复: 按前缀扫描会误挑 v5e 被试内 135 折文件 —
    # 被试内 NoPL 37.40 与 LOSO NoPL 33.12 前缀相同, 折数更多被误选)
    ANCHORS = {
        "SVC-Fix":      ("eeg_v5c_classic_results.json",     "NoAdapt-SVC_",
                         "v5c NoAdapt-SVC (自算DE, LOSO)"),
        "SVC-Tune":     ("eeg_v5c_classic_results.json",     "NoAdapt-SVC_",
                         "v5c NoAdapt-SVC (自算DE, LOSO)"),
        "MLP-NoAdapt":  ("eeg_v5d_pseudolabel_results.json", "NoPL_",
                         "v5d NoPL MLP (自算DE, LOSO, 15ep)"),
        "DANN":         ("eeg_v5f_ablation_results.json",    "DANN_",
                         "v5f DANN (自算DE, 1s窗, 50ep; v5c DANN 未跑完)"),
        "DAME-offwin":  ("eeg_v6p_results.json",             "DAME-C5_dame_",
                         "主表 DAME-C5 (2s stride, 15ep; 论文头条 34.37 为跨文件聚合)"),
        "SVC-Tune-W":   ("eeg_v5e_within_results.json",      "SVC_",
                         "v5e 被试内 SVC (自算DE, C=1/scale)"),
        "MLP-W":        ("eeg_v5e_within_results.json",      "NoPL_",
                         "v5e 被试内 NoPL (自算DE, 15ep)"),
        "DAME-W":       ("",                                  "NOSUCH_ANCHOR_",
                         "无历史锚点 (v5e 无 DAME 臂) — 只报绝对数字"),
    }
    anchor_vals = {}
    for arm, (fname, prefix, label) in ANCHORS.items():
        anchor_file = os.path.join(M.RESULTS_DIR, fname)
        best_file = None
        if os.path.exists(anchor_file):
            try:
                d = json.load(open(anchor_file))
                if any(k.startswith(prefix) for k in d):
                    best_file = fname
            except Exception:
                pass
        if best_file is None:       # 兜底: 扫描取折数最多的文件
            best_vals_n = 0
            for f in os.listdir(M.RESULTS_DIR):
                if not (f.startswith("eeg_") and f.endswith("_results.json")):
                    continue
                try:
                    d = json.load(open(os.path.join(M.RESULTS_DIR, f)))
                except Exception:
                    continue
                n = sum(1 for k in d if k.startswith(prefix) and isinstance(d[k], float))
                if n > best_vals_n:
                    best_file, best_vals_n = f, n
        anc = {}
        if best_file:
            d = json.load(open(os.path.join(M.RESULTS_DIR, best_file)))
            anc = {k: v for k, v in d.items()
                   if k.startswith(prefix) and isinstance(v, float)}
        anchor_vals[arm] = (best_file, label, anc)
        if best_file:
            print(f"\n[锚点] {arm} → {label}: "
                  f"{np.mean(list(anc.values())) * 100:.2f}% "
                  f"(n={len(anc)}, {best_file})")
        else:
            print(f"\n[锚点] {arm} → {label}: 未找到 (跳过配对)")

    print("\n配对 Δ vs 历史锚点 (同折同种子, 点单位):")
    for arm in arms:
        if arm not in stats or not anchor_vals[arm][2]:
            continue
        anc = anchor_vals[arm][2]
        prefix = ANCHORS[arm][1]
        deltas, wins, n_pairs = [], 0, 0
        for k in sorted(done):
            if not k.startswith(arm + "_"):
                continue
            ak = k.replace(arm + "_", prefix, 1)
            if ak in anc:
                d = float(done[k] - anc[ak]) * 100
                deltas.append(d); n_pairs += 1
                wins += int(d > 0)
        if n_pairs < 2:
            print(f"  {arm:<16} 配对不足 (n={n_pairs})")
            continue
        mean_d = float(np.mean(deltas))
        t, p = sps.ttest_rel(deltas, [0.0] * n_pairs)
        verdict = "NEUTRAL" if abs(mean_d) < 1.0 else \
            ("POS" if mean_d >= 1.0 else "NEG")
        print(f"  {arm:<16} Δ={mean_d:+.2f}点 ({wins}/{n_pairs}折为正) "
              f"p={p:.3f} → {verdict} | 绝对 {stats[arm]['mean'] * 100:.2f}% "
              f"vs 锚点 {np.mean(list(anc.values())) * 100:.2f}%")

    # ---- 落盘 (回溯) ----
    entry = {
        "tag": args.tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": "LOSO 主表协议 + 被试内 session-dependent (W 臂, v5e 同折结构), "
                    "官方 de_movingAve 特征 (SVC/MLP/DANN); "
                    "DAME-offwin/DAME-W = DAME 架构/PLV 零改动, 原始 4s 窗 1s stride; "
                    "SVC-Fix 源池化 norm + C=1/scale + 源采样≤12k; "
                    "SVC-Tune/SVC-Tune-W 逐被试 z-score + 源上网格调参; "
                    "MLP-W 训练会话统计量标准化 (v5e 同款); "
                    "深度臂预算 = epochs 参数; 同折同种子同测试集",
        "subjects": args.subjects, "seeds": args.seeds, "epochs": args.epochs,
        "models": stats,
    }
    it_path = os.path.join(M.RESULTS_DIR, "v5g_pipeline_iterations.jsonl")
    with open(it_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[v5g log] {it_path}")

MODEL_FN = M.MODEL_SPECS["DAME-C5"]["fn"]   # DAME-C5 完整版 (架构零改动)

if __name__ == "__main__":
    main()
