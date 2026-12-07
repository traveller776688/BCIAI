#!/usr/bin/env python3
"""
EEG v8 — 数据口径审计: 官方 DE 特征 vs 我们的 DE 提取 (独立文件)
==================================================================================
动机 (2026-08-30): 全部实验口径 (直接/传导/被试内) 均停在 32–37, 与文献
  72.6–88.2 差距无法由协议/伪标签/窗口/预算解释。审计数据层: 用官方
  eeg_feature_smooth 的 DE 特征 (de_movingAve / de_LDS, 62×42×5/试次,
  4s 滑窗官方口径) 跑与 v5c 完全相同的 NoAdapt-SVC LOSO (同折同种子同
  测试集结构), 与我们的 DE 提取结果 (32.32) 对比。

  官方协议事实 (ReadMe.txt): 标签映射与主管线 SESSION_LABELS 逐位一致;
  官方特征窗口 = 4s; 每试次 42 窗 × 24 试次 × 3 会话 = 3024 窗/被试
  (我们的 4s 窗 2s stride = 1166 窗/被试 — 窗数少 2.6×, 口径差异如实记录)。

判读: 若官方 DE ≈ 我们的 DE (~32–35) → 数据无罪, 差距在方法与报告口径;
  若官方 DE 显著更高 → 我们的 DE 提取有 bug, 回查频带/分段实现。
"""
import json, os, sys, time, warnings
import numpy as np
from scipy.io import loadmat
from sklearn.svm import SVC

import eeg_v5_coupling_experiment as M

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

FEAT_DIR = os.path.join(M.BASE_DIR, "SEED_IV", "eeg_feature_smooth")
N_BANDS = 5

def load_official_de(n_subjects, variant="de_movingAve"):
    """官方 DE: 每被试 3 会话 × 24 试次 × 42 窗 × (62×5). → (n, 310) + y + subj"""
    subjects = sorted({int(f.split('_')[0])
                       for s in [1, 2, 3]
                       for f in os.listdir(os.path.join(FEAT_DIR, str(s)))
                       if f.endswith('.mat')})
    if n_subjects:
        subjects = subjects[:n_subjects]
    Xs, ys, ss = [], [], []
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
        print(f"  [Official-DE] subject {subj_id}: {len(Xs)} windows "
              f"({time.time() - t0:.0f}s)", flush=True)
    X = np.concatenate(Xs, axis=0).astype(np.float32)
    y = np.array(ys, dtype=np.int64)
    subj = np.array(ss, dtype=np.int64)
    print(f"[Official-DE] {variant}: {X.shape} | {len(subjects)} subjects | "
          f"classes={np.bincount(y).tolist()}")
    return X, y, subj

def _standardize(Xs, Xt):
    mu, sd = Xs.mean(0, keepdims=True), Xs.std(0, keepdims=True) + 1e-8
    return (Xs - mu) / sd, (Xt - mu) / sd

def svc_loso(X, y, subj, seed=42):
    """与 v5c run_shallow_arm 的 NoAdapt-SVC 完全同结构 (源全量, 无采样)."""
    Ns = int(subj.max()) + 1
    accs = []
    t0 = time.time()
    for s in range(Ns):
        tm = subj == s
        Zs, Zt = _standardize(X[~tm], X[tm])
        svc = SVC(C=1.0, kernel="rbf", gamma="scale", random_state=seed)
        svc.fit(Zs, y[~tm])
        acc = (svc.predict(Zt) == y[tm]).mean()
        accs.append(acc)
        print(f"  [SVC-LOSO] s{s} acc={acc:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    return np.mean(accs), accs

def band_stats_compare(n_subjects=3):
    """官方 DE vs 我们的 DE: 逐频带统计量对照 (同一批试次)."""
    # 官方 de_movingAve 的频带均值/方差
    Xo, _, _ = load_official_de(n_subjects, "de_movingAve")
    # 我们的 DE (v5c 缓存, 4s 窗)
    cache = os.path.join(M.RESULTS_DIR, f"de_cache_v5c_{n_subjects}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        Xm = d["X"]
    else:
        Xm = None
    bands = ["delta", "theta", "alpha", "beta", "gamma"]
    print("\n[Band stats] 官方 de_movingAve (每频带 62 通道):")
    for b in range(N_BANDS):
        col = Xo[:, b * 62:(b + 1) * 62]
        print(f"  {bands[b]:<6} mean={col.mean():.4f} std={col.std():.4f}")
    if Xm is not None:
        print("[Band stats] 我们的 DE (4s 窗, 段平均):")
        for b in range(N_BANDS):
            col = Xm[:, b * 62:(b + 1) * 62]
            print(f"  {bands[b]:<6} mean={col.mean():.4f} std={col.std():.4f}")

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--variants", type=str, default="de_movingAve,de_LDS",
                    help="官方 DE 变体 (逗号分隔)")
    ap.add_argument("--skip-stats", action="store_true")
    args = ap.parse_args()

    if not args.skip_stats:
        band_stats_compare(n_subjects=3)

    results = {}
    for variant in args.variants.split(","):
        variant = variant.strip()
        print(f"\n{'=' * 60}\nVARIANT: {variant}\n{'=' * 60}")
        X, y, subj = load_official_de(args.subjects, variant)
        mean, accs = svc_loso(X, y, subj, seed=42)
        results[variant] = {"mean": float(mean), "folds": [float(a) for a in accs]}
        print(f"[{variant}] NoAdapt-SVC LOSO seed42: {mean * 100:.2f}% (n={len(accs)})")

    out = os.path.join(M.RESULTS_DIR, "data_audit_results.json")
    json.dump(results, open(out, "w"), indent=2)
    print(f"\n[audit] 落盘 {out}")
    print("[对照] 我们的 DE (4s 窗) NoAdapt-SVC seed42: 32.32% (n=15, v5c)")

if __name__ == "__main__":
    main()
