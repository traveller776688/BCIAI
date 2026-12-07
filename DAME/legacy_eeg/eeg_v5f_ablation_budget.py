#!/usr/bin/env python3
"""
EEG v5f — 文献口径消融: 1s 窗 + 全预算 (复用 v5c 方法实现, 独立文件)
==================================================================================
动机 (2026-08-30 用户指令): v5c/v5d/v5e 已证伪三个变量 — 偷看测试特征
  (经典 UDA ≈ 32%)、伪标签 (Δ=+0.43 NEUTRAL / 被试内 Δ=-6.07 NEG)、
  被试内协议 (协议差仅 +3~4 点) — 都不解释文献 72.6–88.2 与我们的 ~33%
  之间的差距. 文献与我们剩下的差异: (1) 1s 窗 (样本 ~2×, SEED-IV 标准),
  (2) 全预算训练 (文献数百 epochs, 我们为与主表可比锁死 15ep),
  (3) 方法复杂度 (类感知对齐/对比学习等多组件). 本文件只动前两个变量,
  方法实现原样复用 v5c (import eeg_v5c_classic_uda), 做最干净的消融.

协议 (诚实口径):
  - LOSO 折叠/种子/测试集与 v5c/主表完全一致 (同被试划分; 测试集 = 目标
    被试全部窗口).
  - 窗口: 4s→1s. 实现 = 每个 4s 滑窗 (2s stride) 取前 2 个 1s 段,
    [t,t+1) 与 [t+1,t+2) — 相邻 4s 窗的取段无缝衔接, 得到与文献一致的
    1s 无重叠窗口序列; 每 trial 末 2s 丢弃 (~6% 样本), 声明于此.
  - DE: 1s 段内单段 FFT (不再 4 段平均), 310 维不变.
  - 预算: 15→50 epochs (深臂); 优化器/调度/lr/bs 与 v5c 相同.
  - 浅层臂 (NoAdapt-SVC/TCA/CORAL) 无 epochs, 只体现窗口效应;
    深臂 (DANN/DAN-MMD) 体现窗口+预算联合效应.

不可比声明: 本文件同时改窗口与预算两个变量, 数字与主表/v5c 均不可比
  (这正是消融设计: 与 v5c 同臂对比即得两变量的联合贡献). 判读仍按
  P6 伞条款 vs 本文件自己的 NoAdapt-SVC (同折同种子, 点单位, |Δ|<1.0
  → NEUTRAL), 落盘 ablation_budget_iterations.jsonl.
"""
import json, math, os, sys, time, warnings
import numpy as np
import torch

import eeg_v5_coupling_experiment as M
import eeg_v5c_classic_uda as V5C          # 复用其全部臂实现 (零改动)

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print(f"[v5f-ablation] Device: {M.DEVICE}")

FULL_EPOCHS = 50            # 全预算 (v5c: 15; 文献数百 — 取 50 为可运行折中)

# =========================================================================
# 1. 1s 窗 DE 特征 — 4s 窗每窗前 2s 精确切出, 无缝覆盖, 无重叠
# =========================================================================
def load_de_1s_cached(n_subjects):
    cache = os.path.join(M.RESULTS_DIR, f"de_cache_v5f_{n_subjects}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        print(f"[DE-1s] 缓存命中: {cache}")
        return d["X"], d["y"], d["subj"]
    t0 = time.time()
    X4, y4, subj4, _pair, _wid = M.load_raw_with_pairs(n_subjects=n_subjects)
    Xn = X4.numpy()                                   # (n, C, 800) @200Hz
    # 每个 4s 窗 → [t,t+1s) 与 [t+1s,t+2s) 两段; 2s stride 保证全局无缝
    X1 = np.concatenate([Xn[:, :, :200], Xn[:, :, 200:400]], axis=0)
    y1 = np.concatenate([y4.numpy(), y4.numpy()], axis=0)
    subj1 = np.concatenate([subj4.numpy(), subj4.numpy()], axis=0)
    print(f"[DE-1s] 1s 窗口 {X1.shape[0]} (4s 窗口 {Xn.shape[0]} × 2; "
          f"每 trial 末 2s 丢弃)")
    Xde = compute_de_1s(X1)
    np.savez(cache, X=Xde, y=y1, subj=subj1)
    print(f"[DE-1s] 完成并缓存 ({time.time() - t0:.0f}s): {cache}")
    return Xde, y1, subj1

def compute_de_1s(X_np, fs=M.FS_TARGET):
    """X_np: (n, C, 200) → (n, C*5). 单段 FFT, 频带能量 → DE (文献 1s 口径)."""
    n, C, T = X_np.shape
    bins = np.fft.rfftfreq(T, d=1.0 / fs)
    band_idx = {}
    for b, (lo, hi) in V5C.BANDS.items():
        band_idx[b] = np.where((bins >= lo) & (bins < hi))[0]
    out = np.empty((n, C * len(V5C.BANDS)), dtype=np.float32)
    log2pie = math.log(2 * math.pi * math.e)
    for i in range(0, n, 512):
        blk = X_np[i:i + 512].astype(np.float64)
        spec = np.abs(np.fft.rfft(blk, axis=2)) ** 2 / T     # 能量密度
        feats = []
        for b in V5C.BANDS:
            e = spec[..., band_idx[b]].sum(axis=2)           # (m,C) 频带能量
            sigma2 = np.clip(e / band_idx[b].size, 1e-12, None)
            de = 0.5 * (log2pie + np.log(sigma2))            # (m,C)
            feats.append(de)
        out[i:i + 512] = np.stack(feats, axis=2).reshape(-1, C * len(V5C.BANDS))
    return out

# =========================================================================
# 2. 主流程 — 直接复用 v5c 的臂驱动器 (只改 Xde 口径与 epochs)
# =========================================================================
ARMS = {
    "DANN":        "deep_dann",
    "DAN-MMD":     "deep_danmmd",
    "NoAdapt-SVC": "shallow_none",
    "TCA":         "shallow_tca",
    "CORAL":       "shallow_coral",
}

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
    ap.add_argument("--epochs", type=int, default=FULL_EPOCHS)
    ap.add_argument("--tag", type=str, default="v5f_ablation")
    ap.add_argument("--models", type=str, default=None,
                    help="逗号分隔, 默认全部 5 臂: " + ",".join(ARMS))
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

    Xde, y, subj = load_de_1s_cached(args.subjects)

    def save_fn(key, acc):
        done[key] = float(acc)
        json.dump(done, open(out_path, "w"), indent=2)

    for name in arms:
        print(f"\n{'=' * 60}\nARM: {name} ({ARMS[name]})\n{'=' * 60}",
              flush=True)
        if ARMS[name].startswith("shallow"):
            V5C.run_shallow_arm(name, Xde, y, subj, seeds, done, save_fn)
        else:
            V5C.run_deep_arm(name, Xde, y, subj, seeds, args.epochs,
                             done, save_fn)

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

    print(f"\n{'=' * 70}\nABLATION SUMMARY — {args.tag} "
          f"({args.subjects}subj x {args.seeds}seed x {args.epochs}ep, "
          f"transductive, DE 1s 310d, 全预算)\n{'=' * 70}")
    for name in arms:
        if name not in stats:
            continue
        s = stats[name]
        print(f"{name:<12} {s['mean'] * 100:>6.2f}±{s['std'] * 100:.2f} "
              f"(n={s['n_folds']})")

    # ---- 配对裁决 vs NoAdapt-SVC (点单位, P6 伞条款 |Δ|<1.0 → NEUTRAL) ----
    noa = stats.get("NoAdapt-SVC")
    paired = {}
    if noa and noa["n_folds"]:
        print("\n配对 Δ vs NoAdapt-SVC (同折同种子, 点单位):")
        for name in arms:
            if name == "NoAdapt-SVC" or name not in stats:
                continue
            deltas, wins, n_pairs = [], 0, 0
            for k in sorted(done):
                if not k.startswith(name + "_"):
                    continue
                bk = k.replace(name, "NoAdapt-SVC", 1)
                if bk in done:
                    d = float(done[k] - done[bk]) * 100
                    deltas.append(d); n_pairs += 1
                    wins += int(d > 0)
            if n_pairs < 2:
                print(f"  {name:<12} 配对不足 (n={n_pairs})")
                continue
            mean_d = float(np.mean(deltas))
            t, p = sps.ttest_rel(deltas, [0.0] * n_pairs)
            verdict = "NEUTRAL" if abs(mean_d) < 1.0 else \
                ("POS" if mean_d >= 1.0 else "NEG")
            paired[name] = {"delta_points": mean_d, "wins": wins,
                            "n": n_pairs, "p": float(p), "verdict": verdict}
            print(f"  {name:<12} Δ={mean_d:+.2f}点 ({wins}/{n_pairs}折为正) "
                  f"p={p:.3f} → {verdict}")
    else:
        print("\n(无 NoAdapt-SVC 结果, 跳过配对裁决)")

    # ---- 跨文件对照: v5c 同臂 (4s 窗, 15ep) → 窗口+预算联合贡献 ----
    try:
        v5c_path = os.path.join(M.RESULTS_DIR, "eeg_v5c_classic_results.json")
        if os.path.exists(v5c_path):
            v5c = json.load(open(v5c_path))
            print("\n[对照·跨文件] v5c 同臂 (4s 窗, 15ep) → 本文件 (1s 窗, 50ep):")
            for name in arms:
                old = [v for k, v in v5c.items() if k.startswith(f"{name}_")]
                if old and name in stats:
                    gap = (stats[name]["mean"] - np.mean(old)) * 100
                    print(f"  {name:<12} v5c {np.mean(old) * 100:6.2f}% "
                          f"(n={len(old)}) → v5f {stats[name]['mean'] * 100:6.2f}% "
                          f"| 窗口+预算联合 {gap:+.2f} 点")
    except Exception:
        pass

    # ---- 落盘 (回溯) ----
    entry = {
        "tag": args.tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": "transductive-UDA-LOSO (文献口径消融: 1s 窗 DE 310d + "
                    "全预算 50ep; 臂复用 v5c 实现; 4s 窗每窗前 2s 切 1s 段, "
                    "无缝无重叠, 每 trial 末 2s 丢弃; 测试集与主表一致; "
                    "与主表不可比)",
        "subjects": args.subjects, "seeds": args.seeds, "epochs": args.epochs,
        "models": stats, "paired_vs_noadapt": paired,
    }
    it_path = os.path.join(M.RESULTS_DIR, "ablation_budget_iterations.jsonl")
    with open(it_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[ablation log] {it_path}")

if __name__ == "__main__":
    main()
