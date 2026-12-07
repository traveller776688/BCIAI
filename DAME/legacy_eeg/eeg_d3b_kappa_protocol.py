#!/usr/bin/env python3
"""
EEG d3b — κ̂ 原协议复现 (附录 E 同款指纹: 未训练前端 [边级PLV 330 + 区级功率 60])
================================================================================
d3 v1/v2 教训: 会话均值/干净窗口级指纹全部违反模型界 (κ̂<0) → 定律 0.6 未复现.
本版严格复刻 z_invariance_probe.py 的 collect_fingerprints (附录 E 同款):
  指纹 = concat[边级 PLV(330, 8 子窗均值), 区级 log 功率(60)], 未训练 RegionCouplingV2,
  无全局标准化 (保持原管线).
两种距离解释都算:
  euclid : 全局 z 后欧氏平方距离三矩 → κ̂_e
  cosine : 原始指纹余弦距离 (1-cos) 三矩 → κ̂_c (附录 E 的漂移比用余弦)
判据 (预声明): 任一解释 κ̂ ∈ [0.4, 0.8] → 原协议复现; 两者皆否 →
  定律 0.6 按论文附录不可复现, 量化锚须重测 (诚实写入定律论文).
同管线对 DEEP (通道对 PLV + 通道 log 功率, 同构构造) 再算 — 复现成功后才有意义.
结果: results/eeg_d3b_kappa_protocol_results.json
"""
import json, os, sys, warnings

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"C:\Users\LENOVO\Desktop\DAME科研过程")
import eeg_d1_deep_loader as D1
import eeg_v5_coupling_experiment as C5

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

N_PAIRS = 200000
RNG = np.random.default_rng(20260906)


@torch.no_grad()
def collect_fingerprints_seediv(X_all):
    """附录 E 同款: 未训练 RegionCouplingV2 前端 → fp (n, 390)."""
    front = C5.RegionCouplingV2(C5.REGION_GROUPS).to(C5.DEVICE)
    front.eval()
    edge_l, pow_l = [], []
    for i in range(0, X_all.size(0), 128):
        xb = X_all[i:i + 128].to(C5.DEVICE)
        _, _, plv = front(xb)                              # (B,F,P,Tc)
        edge = plv.mean(-1).transpose(1, 2).reshape(plv.size(0), -1)
        reg = torch.stack([xb[:, g].mean(1) for g in C5.REGION_GROUPS], dim=1)
        pw = []
        for (lo, hi) in C5.BANDS.values():
            bb = C5.bandpass_fft(reg, lo, hi)
            pw.append((bb ** 2).mean(-1))
        powf = torch.log1p(torch.stack(pw, 1)).reshape(xb.size(0), -1)
        edge_l.append(edge.cpu())
        pow_l.append(powf.cpu())
    return torch.cat([torch.cat(edge_l), torch.cat(pow_l)], dim=1).numpy()


def kappa3_metrics(F, s_idx, g_idx, mode):
    """mode='euclid': 全局z+欧氏平方; mode='cosine': 原始指纹余弦距离."""
    n = len(F)
    if mode == "euclid":
        mu, sd = F.mean(0), F.std(0) + 1e-8
        G = (F - mu) / sd
        d2 = lambda a, b: ((G[a] - G[b]) ** 2).sum(-1)
    else:
        Fn = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-12)
        cos = Fn @ Fn.T
        d2 = lambda a, b: (1.0 - cos[a, b]) ** 2
    # V² = 全部随机对的均值
    i = RNG.integers(0, n, N_PAIRS)
    j = RNG.integers(0, n, N_PAIRS)
    V2 = float(d2(i, j).mean())
    def sample(cond):
        vals = []
        while sum(len(v) for v in vals) < N_PAIRS:
            i = RNG.integers(0, n, 20000)
            j = RNG.integers(0, n, 20000)
            ok = cond(i, j)
            vals.append(d2(i[ok], j[ok]))
        return float(np.concatenate(vals)[:N_PAIRS].mean())
    B2 = sample(lambda i, j: s_idx[i] != s_idx[j])
    W2 = sample(lambda i, j: (s_idx[i] == s_idx[j]) & (g_idx[i] != g_idx[j]))
    kappa = 1.0 - (B2 - W2) / (2 * V2 - W2 + 1e-12)
    return {"B2": B2, "W2": W2, "V2": V2, "kappa": kappa}


def main():
    print("[d3b] 收集 SEED-IV 附录E同款指纹 (17490 窗)...", flush=True)
    X, y, subj, pair_idx, wid = C5.load_raw_with_pairs(15)
    F = collect_fingerprints_seediv(X)
    s = subj.numpy()
    sess = wid[:, 1].numpy()
    print(f"[d3b] 指纹 {F.shape}", flush=True)
    r_e = kappa3_metrics(F, s, sess, "euclid")
    r_c = kappa3_metrics(F, s, sess, "cosine")
    res = {"SEEDIV_附录E指纹_euclid": r_e, "SEEDIV_附录E指纹_cosine": r_c}
    print("\n=== κ̂ 原协议复现 (SEED-IV, 附录E同款指纹) ===")
    for name, r in res.items():
        print(f"  {name:<28} B²={r['B2']:9.4f} W²={r['W2']:9.4f} "
              f"V²={r['V2']:9.4f} κ̂={r['kappa']:+.3f}")
    hit = None
    for name, r in res.items():
        if 0.4 <= r["kappa"] <= 0.8:
            hit = name
    if hit:
        print(f"\n  PROTOCOL RECOVERED: {hit} 复现 0.6 区间 — 原协议定位成功, "
              f"下一版用同管线测 DEEP")
    else:
        print("\n  两者皆未入 [0.4, 0.8] — 定律 0.6 按论文附录不可复现; "
              "量化锚须重测并诚实写入定律论文 (暂定值声明升级为复现性修复登记)")
    json.dump(res, open(os.path.join(C5.RESULTS_DIR,
                                     "eeg_d3b_kappa_protocol_results.json"),
                        "w"), indent=2)
    print(f"\n[d3b] 落盘 results/eeg_d3b_kappa_protocol_results.json")


if __name__ == "__main__":
    main()
