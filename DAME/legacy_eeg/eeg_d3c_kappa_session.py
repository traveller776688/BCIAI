#!/usr/bin/env python3
"""
EEG d3c — κ̂ 协议终局复现: 附录E同款指纹 + 会话均值聚合
================================================================================
d3b 结果: 附录E指纹(390维)窗口级 κ̂ ≈ +0.91 (模型界恢复), 但定律 0.6 的
  W/B 比值 (0.126/0.211=0.60) 未匹配 (我测 0.94) → 会话均值把窗口噪声压掉,
  W 变小, κ̂ 下降. 本版: 会话均值 + 两种距离解释, 判据 κ̂ ∈ [0.4, 0.8].
若复现 → 协议完整定位 (附录E指纹+会话均值), 下步同管线测 DEEP 出普适性答案.
结果: results/eeg_d3c_kappa_session_results.json
"""
import json, os, sys, warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"C:\Users\LENOVO\Desktop\DAME科研过程")
import eeg_v5_coupling_experiment as C5
import eeg_d3b_kappa_protocol as D3B

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def kappa3_small(F, s_idx, g_idx, mode):
    """小样本 (45 会话指纹) 全对三矩. mode: euclid(全局z)/cosine."""
    n = len(F)
    if mode == "euclid":
        mu, sd = F.mean(0), F.std(0) + 1e-8
        G = (F - mu) / sd
        d2 = lambda a, b: ((G[a] - G[b]) ** 2).sum(-1)
    else:
        Fn = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-12)
        cos = Fn @ Fn.T
        d2 = lambda a, b: (1.0 - cos[a, b]) ** 2
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    I = np.array([p[0] for p in pairs])
    J = np.array([p[1] for p in pairs])
    D = d2(I, J)
    V2 = float(D.mean())
    mB = (s_idx[I] != s_idx[J])
    mW = (s_idx[I] == s_idx[J]) & (g_idx[I] != g_idx[J])
    B2 = float(D[mB].mean())
    W2 = float(D[mW].mean()) if mW.any() else float("nan")
    kappa = 1.0 - (B2 - W2) / (2 * V2 - W2 + 1e-12)
    return {"B2": B2, "W2": W2, "V2": V2, "kappa": kappa}


def main():
    print("[d3c] 收集 SEED-IV 附录E同款指纹...", flush=True)
    X, y, subj, pair_idx, wid = C5.load_raw_with_pairs(15)
    F = D3B.collect_fingerprints_seediv(X)
    s = subj.numpy()
    sess = wid[:, 1].numpy()
    # 会话均值聚合
    keys = np.unique(np.stack([s, sess], 1), axis=0)
    out, s_m, w_m = [], [], []
    for k in keys:
        m = (s == k[0]) & (sess == k[1])
        out.append(F[m].mean(0))
        s_m.append(k[0])
        w_m.append(k[1])
    Fm = np.stack(out)
    r_e = kappa3_small(Fm, np.array(s_m), np.array(w_m), "euclid")
    r_c = kappa3_small(Fm, np.array(s_m), np.array(w_m), "cosine")
    res = {"SEEDIV_附录E指纹_会话均值_euclid": r_e,
           "SEEDIV_附录E指纹_会话均值_cosine": r_c}
    json.dump(res, open(os.path.join(C5.RESULTS_DIR,
                                     "eeg_d3c_kappa_session_results.json"),
                        "w"), indent=2)
    print(f"\n=== κ̂ 会话均值复现 ({len(Fm)} 会话指纹) ===")
    for name, r in res.items():
        print(f"  {name:<36} B²={r['B2']:9.4f} W²={r['W2']:9.4f} "
              f"V²={r['V2']:9.4f} κ̂={r['kappa']:+.3f}")
    hit = any(0.4 <= r["kappa"] <= 0.8 for r in res.values())
    if hit:
        print("\n  PROTOCOL RECOVERED: 会话均值 + 附录E指纹复现 0.6 区间")
        print("  下一步: 同管线 (试次均值聚合, 单会话偏差) 测 DEEP → 普适性答案")
    else:
        print("\n  仍未入 [0.4, 0.8] — 0.6 的精确复现需要附录 E 之外的细节"
              " (可能含特定归一化/特征子集); 结论: 量化锚复现性按附录不完整,"
              " 如实写入定律论文, 定性定律 (符号翻转) 不受影响")
    print(f"\n[d3c] 落盘 results/eeg_d3c_kappa_session_results.json")


if __name__ == "__main__":
    main()
