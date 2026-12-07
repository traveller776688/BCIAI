#!/usr/bin/env python3
"""
EEG v8b — 被试内随机切分判决性测试 (独立文件)
==================================================================================
动机 (2026-08-31): 全部 LOSO 实验 (主表 DAME 34.37 / DeepCORAL 31.42 / 经典 UDA
  ≈32 / 官方 DE 的 SVC 32–37, v5g L1-L4) 与被试内 session-dependent (v5e/v5g W
  臂, 仅 +3~4 点) 均停在 31–37, 微弱高于 25% 随机. 特征 (自算 vs 官方 DE)、
  模型复杂度 (SVC→DAME)、协议 (LOSO→session-dependent) 三个因素均已被消融排
  除. 本文件做"最大宽限"判决: 官方 DE 特征 + 被试内随机切分 — 文献被试内
  DE+SVM 的 85~95% 就是在这一协议下报出来的. 若此设定仍上不去, 则标签/文件
  映射/特征布局存在底层 bug, 继续调模型无意义.

协议 (与主表 LOSO 不可比 — 本文件是天花板检查, 不是对比实验):
  W-Fix   窗口级随机 5 折 (StratifiedKFold, shuffle) — 文献被试内标准协议.
          注意: 同一试次的窗口会同时进训练与测试 (试次级泄漏), 这是文献
          高分协议本身的特性, 如实标注 — 本臂目的就是复现文献口径.
  T-Fix   试次级 GroupKFold(5) — 无泄漏对照. 同试次窗口整组进同一折.
  *-Shuf  标签打乱对照 (被试内打乱, 类分布不变). 应回落到 ~25 — 检验本测试
          的统计效能 (若打乱也能 35+, 说明 SVC/评估代码本身有问题).
  W-Tune  窗口级随机 5 折 + 网格调参 (可选, --models 加入; 给管线最大机会).

判读阈值 (绝对数字, 非配对 Δ; 4 类随机 = 25):
  W-Fix ≥ 70 → 管线方向无罪, 差距在协议/方法/预算; 40~70 → 信号部分存在但
    严重缺失, 仍需查管线; ≤ 40 → 管线断裂实锤 (文献同协议 85~95).
  W-Fix 高而 T-Fix 低 → 文献高分含试次级泄漏, 我们的 31–37 是更诚实口径下的
    "真实信号上限"; 两者都高 → 管线基本无罪; 两者都低 → 管线断裂.

诚实口径:
  - 逐被试 z-score 用该被试全部窗口统计量 (传导式, 不含标签 — v5g 同款).
  - 窗口级切分的试次级泄漏如实标注 (见上); 本文件不与主表 LOSO 折配对.
  - 打乱标签的排列对每个 (seed, subject) 固定 (rng = seed*131+s), W-Shuf 与
    T-Shuf 用同一排列, 可横向比对.
  - done 缓存只认名字不认口径 (v5f 教训): --quick 自动加 _quick 后缀;
    DE 缓存文件名带 _sess_trial (key 反映内容).
"""
import argparse, json, os, sys, time, warnings
from collections import Counter

import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import StratifiedKFold, GroupKFold

import eeg_v5_coupling_experiment as M
import eeg_v5g_pipeline_fix as G5

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print(f"[v8b-sanity] Device: {M.DEVICE}")

FEAT_DIR = os.path.join(M.BASE_DIR, "SEED_IV", "eeg_feature_smooth")
ARMS = ["W-Fix", "T-Fix", "W-Fix-Shuf", "T-Fix-Shuf", "W-Tune"]

# =========================================================================
# 1. 官方 DE 特征 + 试次 id (v5g 移植, 增加 trial 维度)
# =========================================================================
def load_official_de_trial(n_subjects, variant="de_movingAve"):
    """官方 DE: 每被试 3 会话 × 24 试次 × W 窗 × 310.
    → X, y, subj, sess, trial. trial = (session-1)*24 + t ∈ [0, 72) 被试内唯一,
    供 GroupKFold 整组切分. 标签映射 SESSION_LABELS 已由 v8 与 ReadMe 逐位核对."""
    cache = os.path.join(M.RESULTS_DIR,
                         f"de_cache_v8b_{n_subjects}_sess_trial.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        print(f"[Official-DE] 缓存命中: {cache}")
        return d["X"], d["y"], d["subj"], d["sess"], d["trial"]
    subjects = sorted({int(f.split('_')[0])
                       for s in [1, 2, 3]
                       for f in os.listdir(os.path.join(FEAT_DIR, str(s)))
                       if f.endswith('.mat')})
    if n_subjects:
        subjects = subjects[:n_subjects]
    Xs, ys, ss, sesss, trs = [], [], [], [], []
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
                trs += [(session - 1) * 24 + t] * W
        print(f"  [Official-DE] subject {subj_id}: {len(Xs)} windows "
              f"({time.time() - t0:.0f}s)", flush=True)
    X = np.concatenate(Xs, axis=0).astype(np.float32)
    y = np.array(ys, dtype=np.int64)
    subj = np.array(ss, dtype=np.int64)
    sess = np.array(sesss, dtype=np.int64)
    trial = np.array(trs, dtype=np.int64)
    np.savez(cache, X=X, y=y, subj=subj, sess=sess, trial=trial)
    print(f"[Official-DE] {variant}: {X.shape} | {len(subjects)} subjects | "
          f"classes={np.bincount(y).tolist()} | cached {cache}")
    return X, y, subj, sess, trial

# =========================================================================
# 2. 判决臂
# =========================================================================
def run_arm(arm, Xde, y, subj, trial, seeds, done, save_fn, verbose=True):
    """每被试独立: 逐被试 z (G5 同款) → 随机切分 → SVC. 折键与主表无配对关系."""
    X_work = G5.zscore_per_subject(Xde, subj)
    Ns = int(subj.max()) + 1
    grouped = arm.startswith("T-")
    shuf = "Shuf" in arm
    tuned = (arm == "W-Tune")
    for seed in seeds:
        for s in range(Ns):
            tm = subj == s
            Xs_, ys_ = X_work[tm], y[tm]
            trs_ = trial[tm]
            if shuf:                      # 被试内打乱, (seed, s) 固定排列
                ys_ = np.random.RandomState(seed * 131 + s).permutation(ys_)
            if grouped:
                folds = list(GroupKFold(n_splits=5).split(Xs_, ys_, trs_))
            else:
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                folds = list(skf.split(Xs_, ys_))
            accs, bests = [], []
            for fi, (tri, vai) in enumerate(folds):
                key = f"{arm}_s{s}_f{fi}_seed{seed}"
                if key in done:
                    accs.append(done[key]); continue
                t0 = time.time()
                if tuned:
                    acc, info = G5._svc_tuned_fold(Xs_[tri], ys_[tri],
                                                   Xs_[vai], ys_[vai], seed)
                    bests.append(str(info))
                else:
                    acc = G5._svc_fixed_fold(Xs_[tri], ys_[tri],
                                             Xs_[vai], ys_[vai], seed)
                accs.append(acc)
                save_fn(key, acc)
                if verbose:
                    print(f"  [{arm}] s{s + 1}/{Ns} f{fi} seed{seed} "
                          f"acc={acc:.4f} ({time.time() - t0:.0f}s)", flush=True)
            info = f" best={Counter(bests).most_common(1)}" if bests else ""
            print(f"  [{arm}] s{s + 1}/{Ns} seed{seed} mean={np.mean(accs):.4f}"
                  f"{info}", flush=True)

# =========================================================================
# 3. Main
# =========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: 2 subjects, 1 seed (tag 自动加 _quick)")
    ap.add_argument("--fast", type=int, default=0,
                    help="fast iteration: use first N subjects")
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--tag", type=str, default="v8b_sanity")
    ap.add_argument("--models", type=str, default=None,
                    help="逗号分隔, 默认: " + ",".join(ARMS[:-1]) + " (W-Tune 可选)")
    args = ap.parse_args()

    if args.quick:
        args.subjects, args.seeds = 2, 1
        args.tag += "_quick"          # v5f 教训: done 缓存只认名字不认口径
        print("[QUICK MODE] 2 subjects, 1 seed (smoke)")
    if args.fast:
        args.subjects = args.fast
        print(f"[FAST MODE] {args.fast} subjects (iteration)")

    seeds = M.ALL_SEEDS[args.seed_start: args.seed_start + args.seeds]
    if not seeds:
        raise SystemExit("--seed-start 越界 (ALL_SEEDS 共 3 个)")
    arms = args.models.split(",") if args.models else list(ARMS[:-1])
    for a in arms:
        if a not in ARMS:
            raise SystemExit(f"未知臂 {a}; 可选: {ARMS}")

    out_path = os.path.join(M.RESULTS_DIR, f"eeg_{args.tag}_results.json")
    done = json.load(open(out_path)) if os.path.exists(out_path) else {}

    def save_fn(key, acc):
        done[key] = float(acc)
        json.dump(done, open(out_path, "w"), indent=2)

    Xde, y, subj, sess, trial = load_official_de_trial(args.subjects)
    print(f"[官方 DE] {Xde.shape[0]} 窗 × {Xde.shape[1]} 维, "
          f"classes={np.bincount(y).tolist()}")

    for arm in arms:
        print(f"\n{'=' * 60}\nARM: {arm}\n{'=' * 60}", flush=True)
        run_arm(arm, Xde, y, subj, trial, seeds, done, save_fn)

    # ---- Summary + 判读 ----
    print(f"\n{'=' * 70}\nV8B SANITY SUMMARY — {args.tag} "
          f"({args.subjects}subj x {args.seeds}seed, 官方 de_movingAve, "
          f"被试内随机切分, 4 类随机 = 25%)\n{'=' * 70}")
    stats = {}
    Ns = int(subj.max()) + 1
    for name in arms:
        per_s = []
        for s in range(Ns):
            accs = [v for k, v in done.items()
                    if k.startswith(f"{name}_s{s}_") and isinstance(v, float)]
            if accs:
                per_s.append(np.mean(accs))
        folds = [v for k, v in done.items()
                 if k.startswith(f"{name}_") and isinstance(v, float)]
        stats[name] = {
            "mean": float(np.mean(folds)) if folds else None,
            "std": float(np.std(folds, ddof=1)) if len(folds) > 1 else 0.0,
            "n_folds": len(folds),
            "per_subject": [float(x) for x in per_s],
        }
        if stats[name]["mean"] is None:
            print(f"{name:<14} (无结果)")
            continue
        print(f"{name:<14} {stats[name]['mean'] * 100:>6.2f}±"
              f"{stats[name]['std'] * 100:.2f} (n={stats[name]['n_folds']})  "
              f"per-subject: "
              + " ".join(f"{x * 100:4.1f}" for x in per_s))

    if "W-Fix" in stats and stats["W-Fix"]["mean"] is not None:
        wf = stats["W-Fix"]["mean"] * 100
        if wf >= 70:
            verdict = "管线方向无罪: 差距在协议/方法/预算, 继续 v5f/v5g 冲高"
        elif wf >= 40:
            verdict = "信号部分存在但严重缺失: 仍需回查管线 (标签/文件映射/特征布局)"
        else:
            verdict = "管线断裂实锤: 文献同协议 85~95, 回查底层, 停止调模型"
        print(f"\n判读 (W-Fix={wf:.2f}%): {verdict}")
        shuf = stats.get("W-Fix-Shuf", {}).get("mean")
        if shuf is not None:
            print(f"打乱对照 W-Fix-Shuf={shuf * 100:.2f}% "
                  f"({'≈25, 测试有效' if shuf * 100 < 30 else '>30, SVC/评估代码本身可疑'})")
        tf = stats.get("T-Fix", {}).get("mean")
        if tf is not None:
            gap = wf - tf * 100
            print(f"泄漏量级: W-Fix - T-Fix = {gap:+.1f} 点 "
                  f"({'文献高分主要靠试次级泄漏' if gap > 10 else '切分泄漏贡献有限'})")

    # ---- 落盘 (回溯) ----
    entry = {
        "tag": args.tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": "被试内随机切分 (窗口级 StratifiedKFold / 试次级 GroupKFold), "
                    "官方 de_movingAve, 逐被试 z-score (传导式). "
                    "天花板检查, 与主表 LOSO 折不配对. "
                    "Shuf = 被试内标签打乱 (rng=seed*131+s, W/T 同排列). "
                    "W-Tune = 源上网格调参 (G5 同款).",
        "subjects": args.subjects, "seeds": args.seeds,
        "models": stats,
    }
    it_path = os.path.join(M.RESULTS_DIR, "v8b_sanity_iterations.jsonl")
    with open(it_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[v8b log] {it_path}")

if __name__ == "__main__":
    main()
