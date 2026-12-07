#!/usr/bin/env python3
"""
EEG v5d — 伪标签臂 (DDSPR 式自训练, 传导式 LOSO) — 独立文件
==================================================================================
动机 (2026-08-30 用户指令): 文献 DDSPR (78.0, SEED-IV) 的高分机制之一是
  "伪标签精化" (pseudo-label refinement): 模型对目标无标签窗口预测,
  高置信度预测作为伪标签进入损失, 逐轮刷新. 本文件把该机制搬到我们的
  传导式 LOSO 上 (v5c 同款协议), 回答: 文献高分里伪标签贡献多少.

与 v5c 的关系: 协议/折叠/测试集与 v5c 完全一致 (DE 310d, 15ep, AdamW
  lr=2e-4, batch 64, label_smoothing=0.1, 同优化器调度) — 唯一变量 =
  目标窗口的伪标签是否进损失. 主管线零改动 (只 import 加载器).

协议 (诚实口径):
  - LOSO 折叠、被试划分、测试集与主表/v5c 完全一致; 每折训练喂源被试
    真标签窗口 + 目标被试窗口 (特征进训练, 无真标签).
  - 伪标签 = 模型对目标窗口特征的预测 (transductive 标准写法), 不是
    真标签. **真标签绝不进损失.**
  - 判读参照: NoPL (同架构同预算, 无伪标签) 为唯一正式配对基线;
    v5c 的 NoAdapt-SVC (SVC 直接迁移) 仅作跨文件锚点打印.

不可比声明 (务必读):
  1. 伪标签生成的窗口 = 最终测试窗口本身. 自训练对自身预测的过拟合
     会抬升测试成绩 — 这正是本实验要测量的效应, 因此本文件数字
     **与主表直接迁移不可比, 永不与主表并列比较.**
  2. 与 DDSPR 为机制级复现: 每类 top-200 置信度选择 (无阈值门,
     自训练文献标准做法; DDSPR 用动态类均值阈值), 无动态域选择/
     多分支/逐层精化. 不宣称复现 DDSPR 全文.
  3. 伪标签经时间邻近可能间接携带测试标签信息 (目标窗口与测试窗口
     同 session 相邻), 效果越好越要打折解读.

设计 (与 v5c 深度臂同编码器 MLP 310→256→128→4):
  NoPL   源真标签 CE, 15ep — 同架构下界 (无任何目标侧信号)
  PL     前 warmup 轮纯源预热, 之后逐轮刷新伪标签 (每类 top-k 置信度),
         λ_pl·CE 并入源损失, λ_pl=0.5 (与主文件 DeepCORAL/CORAL 预算同档)

判读 (P6 伞条款): 点单位 (Δ×100) vs NoPL, |Δ|<1.0 → NEUTRAL 优先于
  ±0.5 名义标注; 配对 t 检验 p 值作参考; 无论符号一律如实落盘
  pseudolabel_uda_iterations.jsonl.
"""
import json, math, os, sys, time, warnings
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

import eeg_v5_coupling_experiment as M

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print(f"[v5d-pseudolabel] Device: {M.DEVICE}")

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 14),
         "beta": (14, 31), "gamma": (31, 50)}
MLP_HID = [256, 128]   # 与 v5c 深度臂同编码器
PL_W = 0.5             # 伪标签 CE 权重 (= 主文件 DeepCORAL 对齐预算档)
PL_CAP = 200           # 每类伪标签窗口数 (top-k 置信度选择, 防类坍缩)
WARMUP_EPOCHS = 5      # 源预热轮数 (epochs<5 时按 epochs//3 收缩)

# =========================================================================
# 1. DE 特征 (与 v5c 同源同格式; 缓存优先 v5d 名, 回退复用 v5c 名)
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

def load_de_cached(n_subjects):
    cache = os.path.join(M.RESULTS_DIR, f"de_cache_v5d_{n_subjects}.npz")
    alt = os.path.join(M.RESULTS_DIR, f"de_cache_v5c_{n_subjects}.npz")
    if not os.path.exists(cache) and os.path.exists(alt):
        import shutil
        shutil.copy(alt, cache)
        print(f"[DE] 复用 v5c 缓存 → {cache}")
    if os.path.exists(cache):
        d = np.load(cache)
        print(f"[DE] 缓存命中: {cache}")
        return d["X"], d["y"], d["subj"]
    t0 = time.time()
    X, y, subj, _pair, _wid = M.load_raw_with_pairs(n_subjects=n_subjects)
    Xn = X.numpy()
    print(f"[DE] 原始窗口 {Xn.shape}, 提取 DE (310 维)…")
    Xde = compute_de_features(Xn)
    np.savez(cache, X=Xde, y=y.numpy(), subj=subj.numpy())
    print(f"[DE] 完成并缓存 ({time.time() - t0:.0f}s): {cache}")
    return Xde, y.numpy(), subj.numpy()

# =========================================================================
# 2. 模型 — 与 v5c 深度臂同编码器 (310→256→128→4)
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

# =========================================================================
# 3. 伪标签选择与训练循环
# =========================================================================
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

# =========================================================================
# 4. LOSO 驱动器 (与 v5c 深度臂同折同种子同测试集)
# =========================================================================
ARMS = {"NoPL": "deep_none", "PL": "deep_pl"}

def run_deep_arm(arm, Xde, y, subj, seeds, epochs, done, save_fn, verbose=True):
    Ns = int(subj.max()) + 1
    do_pl = (arm == "PL")
    warmup = min(WARMUP_EPOCHS, max(1, epochs // 3))
    for seed in seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        for s in range(Ns):
            key = f"{arm}_s{s}_seed{seed}"
            if key in done:
                print(f"  [skip] {key} (done)")
                continue
            tm = subj == s
            Xs_raw, ys = Xde[~tm], y[~tm]
            Xt_raw, yt = Xde[tm], y[tm]
            Xs_n, Xt_n, _ = _standardize(Xs_raw, Xt_raw)
            Xs = torch.from_numpy(Xs_n).float().to(M.DEVICE)
            Xt = torch.from_numpy(Xt_n).float().to(M.DEVICE)
            ys_t = torch.from_numpy(ys).long().to(M.DEVICE)
            yt_t = torch.from_numpy(yt).long()

            model = PL_MLP().to(M.DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=M.LR,
                                    weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                opt, T_0=10, T_mult=2)
            sel_idx = torch.tensor([], dtype=torch.long, device=M.DEVICE)
            plab = torch.tensor([], dtype=torch.long, device=M.DEVICE)

            t0 = time.time()
            for ep in range(epochs):
                if do_pl and ep >= warmup:
                    sel_idx, plab = refresh_pseudolabels(model, Xt, PL_CAP)
                    if ep == warmup:
                        print(f"    [{s + 1}/{Ns}] 伪标签启动: "
                              f"{sel_idx.numel()} 窗 (cap={PL_CAP}/类)",
                              flush=True)
                    if ep == epochs - 1:
                        print(f"    [{s + 1}/{Ns}] 末轮伪标签: "
                              f"{sel_idx.numel()} 窗", flush=True)
                loss = train_epoch_pl(model, Xs, ys_t, Xt, sel_idx, plab, opt)
                sched.step()
                if verbose and (ep % 5 == 4 or ep == epochs - 1):
                    acc, _ = M.evaluate(model, Xt, yt_t)
                    print(f"    [{s + 1}/{Ns}] ep{ep + 1}: loss={loss:.3f} "
                          f"val_acc={acc:.3f} ({time.time() - t0:.0f}s)",
                          flush=True)
            acc, pred = M.evaluate(model, Xt, yt_t)
            per_class = {c: (pred == c).float().mean().item()
                         for c in range(M.N_CLASSES)}
            print(f"  [{s + 1}/{Ns}] seed{seed} acc={acc:.4f} "
                  f"per_class={per_class} ({time.time() - t0:.0f}s)", flush=True)
            save_fn(key, acc)
            del model, opt
            torch.cuda.empty_cache()

# =========================================================================
# 5. Main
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
    ap.add_argument("--tag", type=str, default="v5d_pseudolabel")
    ap.add_argument("--models", type=str, default=None,
                    help="逗号分隔, 默认全部 2 臂: " + ",".join(ARMS))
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

    Xde, y, subj = load_de_cached(args.subjects)

    def save_fn(key, acc):
        done[key] = float(acc)          # 统一 Python float, 防 numpy 标量污染 JSON
        json.dump(done, open(out_path, "w"), indent=2)

    for name in arms:
        print(f"\n{'=' * 60}\nARM: {name} ({ARMS[name]})\n{'=' * 60}",
              flush=True)
        run_deep_arm(name, Xde, y, subj, seeds, args.epochs, done, save_fn)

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

    print(f"\n{'=' * 70}\nPSEUDOLABEL SUMMARY — {args.tag} "
          f"({args.subjects}subj x {args.seeds}seed x {args.epochs}ep, "
          f"transductive, DE 310d, top-k={PL_CAP}/类, λ={PL_W})\n"
          f"{'=' * 70}")
    for name in arms:
        if name not in stats:
            continue
        s = stats[name]
        print(f"{name:<8} {s['mean'] * 100:>6.2f}±{s['std'] * 100:.2f} "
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
                print(f"  {name:<8} 配对不足 (n={n_pairs})")
                continue
            mean_d = float(np.mean(deltas))
            t, p = sps.ttest_rel(deltas, [0.0] * n_pairs)
            verdict = "NEUTRAL" if abs(mean_d) < 1.0 else \
                ("POS" if mean_d >= 1.0 else "NEG")
            paired[name] = {"delta_points": mean_d, "wins": wins,
                            "n": n_pairs, "p": float(p), "verdict": verdict}
            print(f"  {name:<8} Δ={mean_d:+.2f}点 ({wins}/{n_pairs}折为正) "
                  f"p={p:.3f} → {verdict}")
    else:
        print("\n(无 NoPL 结果, 跳过配对裁决)")

    # ---- 跨文件锚点: v5c NoAdapt-SVC (仅打印, 不正式配对) ----
    try:
        v5c_path = os.path.join(M.RESULTS_DIR, "eeg_v5c_classic_results.json")
        v5c = json.load(open(v5c_path))
        anchor = [v for k, v in v5c.items()
                  if k.startswith("NoAdapt-SVC_") and "seed42" in k]
        if anchor:
            print(f"\n[锚点·跨文件] v5c NoAdapt-SVC seed42: "
                  f"{np.mean(anchor) * 100:.2f}% (n={len(anchor)}; "
                  f"SVC 直接迁移, 不作正式配对)")
    except Exception:
        pass

    # ---- 落盘 (回溯) ----
    entry = {
        "tag": args.tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": f"transductive-UDA-LOSO (DDSPR 式伪标签自训练: "
                    f"源真标签 CE + 目标窗口伪标签 λ·CE, λ={PL_W}, "
                    f"top-k={PL_CAP}/类; 真标签绝不进损失; "
                    f"DE 310d; 测试集与主表一致; 与主表直接迁移不可比)",
        "subjects": args.subjects, "seeds": args.seeds, "epochs": args.epochs,
        "models": stats, "paired_vs_nopl": paired,
    }
    it_path = os.path.join(M.RESULTS_DIR, "pseudolabel_uda_iterations.jsonl")
    with open(it_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[pseudolabel log] {it_path}")

if __name__ == "__main__":
    main()
