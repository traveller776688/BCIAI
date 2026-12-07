#!/usr/bin/env python3
"""
EEG v5e — 被试内协议复现 (session-dependent, 文献高分协议) — 独立文件
==================================================================================
动机 (2026-08-30 用户指令): 文献在 SEED-IV 上报告 72.6–88.2%
  (PMDA/MCTL-SLAC/DDSPR/Coarse-to-Fine), 而我们的严格跨被试 LOSO 下
  SVC 32.3 / MLP 33.1 / MLP+伪标签 33.6 (v5c/v5d), 伪标签机制判 NEUTRAL
  (Δ=+0.43 点, p=0.57). 为回答"文献高分到底哪来的", 本文件把协议换成
  文献主流的高分协议: **被试内 session-dependent** — 同被试 3 会话,
  留 1 会话测试、另 2 会话训练, 3 折旋转, 15 被试 × 3 折 = 45 折.

协议 (诚实口径, 与 LOSO 系的差异逐一写明):
  - 数据/特征/模型/预算与 v5c/v5d 完全一致 (DE 310d, MLP 310→256→128→4,
    SVC RBF, 15ep, AdamW lr=2e-4, bs=64, 同优化器调度) — 唯一变量 =
    训练窗来自同一被试的其他会话 (LOSO 是其他被试).
  - 归一化只用训练会话统计量 (防测试会话统计量泄露, 同主管线
    norm_sessions 审计口径).
  - 会话间无时间相邻 (SEED-IV 不同会话不同天), 窗口重叠只在 trial 内
    (与主表同窗口口径).

不可比声明 (务必读):
  1. 本文件数字**与主表 LOSO 不可比** — 它就是用来测协议差的; 与文献
     72.6–88.2 同方向 (被试内/会话内), 但文献各系统的划分细节
     (被试依赖 vs 会话依赖、伪标签成分) 各有不同, 本文件是协议级
     复现, 不是对任何单一系统的系统级复现.
  2. PL 臂沿用 v5d 机制 (每类 top-200 置信度伪标签, 逐轮刷新, λ=0.5):
     伪标签生成窗口 = 最终测试会话窗口本身, 自训练过拟合测试分布的
     效应即被测量对象; 真标签绝不进损失.

臂 (全同预算):
  SVC    RBF-SVC 直接迁移 (无偷看) — 被试内协议的下界锚点
  NoPL   纯源 CE MLP (无偷看)
  PL     MLP + 伪标签自训练 (偷看测试会话窗口特征)

判读 (P6 伞条款): 配对 Δ vs NoPL 点单位, |Δ|<1.0 → NEUTRAL;
  核心输出 = 三个臂的绝对水平 vs 同模型 LOSO 数字 (跨文件锚点打印),
  协议差一目了然; 无论符号一律如实落盘 within_subject_iterations.jsonl.
"""
import json, math, os, sys, time, warnings
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.svm import SVC

import eeg_v5_coupling_experiment as M

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print(f"[v5e-within-subject] Device: {M.DEVICE}")

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 14),
         "beta": (14, 31), "gamma": (31, 50)}
MLP_HID = [256, 128]   # 与 v5c/v5d 深度臂同编码器
PL_W = 0.5             # 伪标签 CE 权重 (与 v5d 同)
PL_CAP = 200           # 每类伪标签窗口数 (top-k 置信度, 与 v5d 同)
WARMUP_EPOCHS = 5      # 源预热轮数 (epochs<5 时按 epochs//3 收缩)

# =========================================================================
# 1. DE 特征 + 会话信息缓存 (会话 id 是被试内划分必需的)
# =========================================================================
def compute_de_features(X_np, fs=M.FS_TARGET):
    """X_np: (n, C, 800) → (n, C*5). 分段 FFT, 频带能量 → DE, 段平均."""
    n, C, T = X_np.shape
    nseg = 4
    seg = T // nseg                        # 200 样本 = 1s
    bins = np.fft.rfftfreq(seg, d=1.0 / fs)
    band_idx = {}
    for b, (lo, hi) in BANDS.items():
        band_idx[b] = np.where((bins >= lo) & (bins < hi))[0]
    out = np.empty((n, C * len(BANDS)), dtype=np.float32)
    log2pie = math.log(2 * math.pi * math.e)
    for i in range(0, n, 256):
        blk = X_np[i:i + 256].reshape(-1, C, nseg, seg).astype(np.float64)
        spec = np.abs(np.fft.rfft(blk, axis=3)) ** 2 / seg   # 能量密度
        feats = []
        for b in BANDS:
            e = spec[..., band_idx[b]].sum(axis=3)           # (m,C) 频带能量
            sigma2 = np.clip(e / band_idx[b].size, 1e-12, None)
            de = 0.5 * (log2pie + np.log(sigma2))            # (m,C)
            feats.append(de)
        out[i:i + 256] = np.stack(feats, axis=2).mean(axis=3).reshape(-1, C * len(BANDS))
    return out

def load_de_sess_cached(n_subjects):
    """DE 特征 + 会话 id. 缓存含 wid (subj, session, trial, k)."""
    cache = os.path.join(M.RESULTS_DIR, f"de_cache_v5e_{n_subjects}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        print(f"[DE] 缓存命中: {cache}")
        return d["X"], d["y"], d["subj"], d["wid"]
    t0 = time.time()
    X, y, subj, _pair, wid = M.load_raw_with_pairs(n_subjects=n_subjects)
    Xn = X.numpy()
    print(f"[DE] 原始窗口 {Xn.shape}, 提取 DE (310 维)…")
    Xde = compute_de_features(Xn)
    np.savez(cache, X=Xde, y=y.numpy(), subj=subj.numpy(), wid=wid.numpy())
    print(f"[DE] 完成并缓存 ({time.time() - t0:.0f}s): {cache}")
    return Xde, y.numpy(), subj.numpy(), wid.numpy()

# =========================================================================
# 2. 模型与训练 (与 v5d 完全相同)
# =========================================================================
def build_encoder(d_in=310, d_hid=MLP_HID):
    layers, prev = [], d_in
    for h in d_hid:
        layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(0.3)]
        prev = h
    return nn.Sequential(*layers), prev

class PL_MLP(nn.Module):
    def __init__(self, d_in=310, nc=M.N_CLASSES):
        super().__init__()
        self.enc, self.fd = build_encoder(d_in)
        self.task = nn.Linear(self.fd, nc)

    def forward(self, X):
        return self.task(self.enc(X))

def refresh_pseudolabels(model, Xt, cap):
    """eval 模式预测目标窗口; 每类取置信度最高的前 cap 个 → (sel_idx, plab)."""
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, Xt.size(0), 256):
            probs.append(F.softmax(model(Xt[i:i + 256]), 1).cpu())
    P = torch.cat(probs)
    conf, plab = P.max(1)
    sel = []
    for c in range(M.N_CLASSES):
        mc = (plab == c).nonzero(as_tuple=False).squeeze(1)
        if len(mc) > cap:
            mc = mc[torch.argsort(conf[mc], descending=True)[:cap]]
        sel.append(mc)
    sel_idx = torch.cat(sel) if any(len(s) for s in sel) else \
        torch.tensor([], dtype=torch.long)
    if not len(sel_idx):
        return sel_idx.to(Xt.device), None
    plab_sel = plab[sel_idx]                    # 先索引 (CPU), 再整体迁移
    return sel_idx.to(Xt.device), plab_sel.to(Xt.device)

def train_epoch_pl(model, Xs, ys, Xt, sel_idx, plab, opt, bs=M.BATCH_SIZE):
    """源真标签 CE (+ PL_W·目标伪标签 CE). sel_idx 空 → 纯源 (NoPL 复用)."""
    model.train()
    n = Xs.size(0)
    idx = torch.randperm(n)
    tot = 0.0
    use_pl = sel_idx.numel() > 0
    for i in range(0, n, bs):
        bidx = idx[i:i + bs]
        xb, yb = Xs[bidx], ys[bidx]
        loss = F.cross_entropy(model(xb), yb, label_smoothing=0.1)
        if use_pl:
            pi = torch.randint(0, sel_idx.numel(), (xb.size(0),),
                               device=sel_idx.device)
            xp = Xt[sel_idx[pi]]              # sel_idx[pi] = 窗口 id → Xt
            yp = plab[pi]                     # plab 与 sel_idx 位置对齐 → pi 直接取
            loss = loss + PL_W * F.cross_entropy(model(xp), yp)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot += loss.item()
    return tot / max(1, int(np.ceil(n / bs)))

def _standardize(Xs, Xt):
    mu, sd = Xs.mean(0, keepdims=True), Xs.std(0, keepdims=True) + 1e-8
    return (Xs - mu) / sd, (Xt - mu) / sd, (mu, sd)

def _svc_train_eval(Zs, ys, Zt, yt, seed):
    svc = SVC(C=1.0, kernel="rbf", gamma="scale", random_state=seed)
    svc.fit(Zs, ys)
    pred = svc.predict(Zt)
    return (pred == yt).mean(), pred

# =========================================================================
# 3. session-dependent 驱动器 (每被试: 留 1 会话测试, 2 会话训练, 3 折)
# =========================================================================
ARMS = {"SVC": "svc", "NoPL": "deep_none", "PL": "deep_pl"}

def run_arm(arm, Xde, y, subj, wid, seeds, epochs, done, save_fn, verbose=True):
    Ns = int(subj.max()) + 1
    session = wid[:, 1]
    do_pl = (arm == "PL")
    warmup = min(WARMUP_EPOCHS, max(1, epochs // 3))
    for seed in seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        for s in range(Ns):
            tm = subj == s
            for sess in [1, 2, 3]:
                key = f"{arm}_s{s}_sess{sess}_seed{seed}"
                if key in done:
                    print(f"  [skip] {key} (done)")
                    continue
                te = tm & (session == sess)
                tr = tm & ~te
                if te.sum() == 0 or tr.sum() == 0:
                    print(f"  [skip] {key} (空折)")
                    continue
                Xs_raw, ys = Xde[tr], y[tr]
                Xt_raw, yt = Xde[te], y[te]
                Zs, Zt, _ = _standardize(Xs_raw, Xt_raw)
                t0 = time.time()

                if arm == "SVC":
                    acc, pred = _svc_train_eval(Zs, ys, Zt, yt, seed)
                else:
                    Xs = torch.from_numpy(Zs).float().to(M.DEVICE)
                    Xt = torch.from_numpy(Zt).float().to(M.DEVICE)
                    ys_t = torch.from_numpy(ys).long().to(M.DEVICE)
                    yt_t = torch.from_numpy(yt).long()
                    model = PL_MLP().to(M.DEVICE)
                    opt = torch.optim.AdamW(model.parameters(), lr=M.LR,
                                            weight_decay=1e-4)
                    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                        opt, T_0=10, T_mult=2)
                    sel_idx = torch.tensor([], dtype=torch.long, device=M.DEVICE)
                    plab = torch.tensor([], dtype=torch.long, device=M.DEVICE)
                    for ep in range(epochs):
                        if do_pl and ep >= warmup:
                            sel_idx, plab = refresh_pseudolabels(model, Xt, PL_CAP)
                            if verbose and ep == warmup:
                                print(f"    [{s + 1}/{Ns} sess{sess}] 伪标签启动: "
                                      f"{sel_idx.numel()} 窗 (cap={PL_CAP}/类)",
                                      flush=True)
                        loss = train_epoch_pl(model, Xs, ys_t, Xt, sel_idx,
                                              plab, opt)
                        sched.step()
                        if verbose and (ep % 5 == 4 or ep == epochs - 1):
                            acc, _ = M.evaluate(model, Xt, yt_t)
                            print(f"    [{s + 1}/{Ns} sess{sess}] ep{ep + 1}: "
                                  f"loss={loss:.3f} val_acc={acc:.3f} "
                                  f"({time.time() - t0:.0f}s)", flush=True)
                    acc, pred = M.evaluate(model, Xt, yt_t)
                    del model, opt
                    torch.cuda.empty_cache()
                print(f"  [{s + 1}/{Ns} sess{sess}] seed{seed} acc={acc:.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
                save_fn(key, acc)

# =========================================================================
# 4. Main
# =========================================================================
def main():
    import argparse
    from scipy import stats as sps
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: 2 subjects, 1 seed, 2 epochs")
    ap.add_argument("--fast", type=int, default=0,
                    help="fast iteration: use first N subjects")
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=M.EPOCHS)
    ap.add_argument("--tag", type=str, default="v5e_within")
    ap.add_argument("--models", type=str, default=None,
                    help="逗号分隔, 默认全部 3 臂: " + ",".join(ARMS))
    args = ap.parse_args()

    if args.quick:
        args.subjects, args.seeds, args.epochs = 2, 1, 2
        print("[QUICK MODE] 2 subjects, 1 seed, 2 epochs (smoke)")
    if args.fast:
        args.subjects = args.fast
        print(f"[FAST MODE] {args.fast} subjects (iteration)")

    seeds = M.ALL_SEEDS[args.seed_start: args.seed_start + args.seeds]
    if not seeds:
        raise SystemExit("--seed-start 越界")
    arms = args.models.split(",") if args.models else list(ARMS)
    for a in arms:
        if a not in ARMS:
            raise SystemExit(f"未知臂 {a}; 可选: {list(ARMS)}")

    out_path = os.path.join(M.RESULTS_DIR, f"eeg_{args.tag}_results.json")
    done = json.load(open(out_path)) if os.path.exists(out_path) else {}

    Xde, y, subj, wid = load_de_sess_cached(args.subjects)

    def save_fn(key, acc):
        done[key] = float(acc)          # 统一 Python float, 防 numpy 标量污染 JSON
        json.dump(done, open(out_path, "w"), indent=2)

    for name in arms:
        print(f"\n{'=' * 60}\nARM: {name} ({ARMS[name]})\n{'=' * 60}",
              flush=True)
        run_arm(name, Xde, y, subj, wid, seeds, args.epochs, done, save_fn)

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

    print(f"\n{'=' * 70}\nWITHIN-SUBJECT SUMMARY — {args.tag} "
          f"({args.subjects}subj x {args.seeds}seed x {args.epochs}ep, "
          f"session-dependent, DE 310d)\n{'=' * 70}")
    for name in arms:
        if name not in stats:
            continue
        s = stats[name]
        print(f"{name:<6} {s['mean'] * 100:>6.2f}±{s['std'] * 100:.2f} "
              f"(n={s['n_folds']})")

    # ---- 配对裁决 vs NoPL (点单位, P6 伞条款 |Δ|<1.0 → NEUTRAL) ----
    base = stats.get("NoPL")
    paired = {}
    if base and base["n_folds"]:
        print("\n配对 Δ vs NoPL (同折同种子, 点单位):")
        for name in arms:
            if name == "NoPL" or name not in stats:
                continue
            deltas, wins, n_pairs = [], 0, 0
            for k in sorted(done):
                if not k.startswith(name + "_"):
                    continue
                bk = k.replace(name, "NoPL", 1)
                if bk in done:
                    d = float(done[k] - done[bk]) * 100
                    deltas.append(d); n_pairs += 1
                    wins += int(d > 0)
            if n_pairs < 2:
                print(f"  {name:<6} 配对不足 (n={n_pairs})")
                continue
            mean_d = float(np.mean(deltas))
            t, p = sps.ttest_rel(deltas, [0.0] * n_pairs)
            verdict = "NEUTRAL" if abs(mean_d) < 1.0 else \
                ("POS" if mean_d >= 1.0 else "NEG")
            paired[name] = {"delta_points": mean_d, "wins": wins,
                            "n": n_pairs, "p": float(p), "verdict": verdict}
            print(f"  {name:<6} Δ={mean_d:+.2f}点 ({wins}/{n_pairs}折为正) "
                  f"p={p:.3f} → {verdict}")
    else:
        print("\n(无 NoPL 结果, 跳过配对裁决)")

    # ---- 跨文件锚点: 同模型 LOSO 数字 (协议差) ----
    try:
        loso = {}
        v5c_path = os.path.join(M.RESULTS_DIR, "eeg_v5c_classic_results.json")
        v5d_path = os.path.join(M.RESULTS_DIR, "eeg_v5d_pseudolabel_results.json")
        if os.path.exists(v5c_path):
            a = [v for k, v in json.load(open(v5c_path)).items()
                 if k.startswith("NoAdapt-SVC_") and "seed42" in k]
            if a:
                loso["SVC"] = (np.mean(a), len(a))
        if os.path.exists(v5d_path):
            d = json.load(open(v5d_path))
            for arm in ("NoPL", "PL"):
                a = [v for k, v in d.items() if k.startswith(f"{arm}_")]
                if a:
                    loso[arm] = (np.mean(a), len(a))
        if loso:
            print("\n[锚点·跨文件] 同模型 LOSO (跨被试) 数字 — 协议差对照:")
            for arm in ("SVC", "NoPL", "PL"):
                if arm in loso and arm in stats:
                    m, n = loso[arm]
                    gap = (stats[arm]["mean"] - m) * 100
                    print(f"  {arm:<6} LOSO {m * 100:6.2f}% (n={n}) → "
                          f"被试内 {stats[arm]['mean'] * 100:6.2f}% "
                          f"({stats[arm]['n_folds']}折) | 协议差 {gap:+.2f} 点")
    except Exception:
        pass

    # ---- 落盘 (回溯) ----
    entry = {
        "tag": args.tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": "session-dependent (被试内: 留 1 会话测试, 2 会话训练, "
                    "3 折旋转 × 15 被试; DE 310d; 归一化只用训练会话统计量; "
                    "与主表 LOSO 不可比 — 文献高分协议复现)",
        "subjects": args.subjects, "seeds": args.seeds, "epochs": args.epochs,
        "models": stats, "paired_vs_nopl": paired,
    }
    it_path = os.path.join(M.RESULTS_DIR, "within_subject_iterations.jsonl")
    with open(it_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[within-subject log] {it_path}")

if __name__ == "__main__":
    main()
