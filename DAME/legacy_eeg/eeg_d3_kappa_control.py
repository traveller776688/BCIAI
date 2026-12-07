#!/usr/bin/env python3
"""
EEG d3 v2 — κ̂ 普适性三向对照 (窗口级测量, 匹配定律附录 E 原协议)
================================================================================
v1 教训 (2026-09-06, 自检门 A FAIL): 会话均值指纹把窗口噪声平均掉,
  模型界 B²−W² ≤ 2V²−W² 被打破 → κ̂ 变负. 定律原测量是窗口级
  (附录 E: 单窗口噪声 0.539 / 脑间信号 0.0006 ≈ 900×). 本版:
  - 全部指纹 = 窗口级 (SEED-IV: 4s 窗; DEEP: 1s 窗抽样每试次 8 窗)
  - 配对采样 (每量 20 万对) 估计 B²/W²
  - A_sess 保留会话级读数, 记录"κ̂ 聚合层级敏感性"发现

三向矩阵 (预声明判据):
  A. κ̂(SEED-IV, 区域PLV, 窗口级) ∈ [0.4, 0.8] → 估计器复现定律 0.6 (自检)
  B. κ̂(SEED-IV, DE, 窗口级) — ≈0 → κ 表示依赖 (定律锚定耦合特征)
  C. κ̂(DEEP, 通道对PLV, 窗口级) ∈ [0.3, 0.9] → 定律几何跨数据集复现
结果: results/eeg_d3_kappa_results.json
"""
import json, os, sys, warnings

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"C:\Users\LENOVO\Desktop\DAME科研过程")
import eeg_d1_deep_loader as D1
import eeg_v5_coupling_experiment as C5
import eeg_v8b_within_sanity as V8

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

N_PAIRS = 200000
RNG = np.random.default_rng(20260906)


def glob_z(F):
    mu, sd = F.mean(0), F.std(0) + 1e-8
    return (F - mu) / sd


def kappa3_window(F, s_idx, g_idx, cross_group_for_W=True):
    """窗口级三矩. B²: 异被试对; W²: 同被试异组对 (SEED-IV 组=会话, DEEP 组=试次)."""
    n = len(F)
    V2 = float((F ** 2).sum(-1).mean())
    def sample_pairs(cond):
        vals = []
        while sum(len(v) for v in vals) < N_PAIRS:
            i = RNG.integers(0, n, 20000)
            j = RNG.integers(0, n, 20000)
            ok = cond(i, j)
            vals.append(((F[i[ok]] - F[j[ok]]) ** 2).sum(-1))
        v = np.concatenate(vals)[:N_PAIRS]
        return float(v.mean())
    B2 = sample_pairs(lambda i, j: s_idx[i] != s_idx[j])
    if cross_group_for_W:
        W2 = sample_pairs(lambda i, j: (s_idx[i] == s_idx[j])
                          & (g_idx[i] != g_idx[j]))
    else:
        W2 = sample_pairs(lambda i, j: (s_idx[i] == s_idx[j]))
    kappa = 1.0 - (B2 - W2) / (2 * V2 - W2 + 1e-12)
    return {"B2": B2, "W2": W2, "V2": V2, "kappa": kappa}


# =========================================================================
# A: SEED-IV 区域PLV 窗口级
# =========================================================================
def seediv_plv_windows():
    X, y, subj, pair_idx, wid = C5.load_raw_with_pairs(15)
    reg = torch.stack([X[:, g, :].mean(1) for g in C5.REGION_GROUPS], 1)
    pair_i, pair_j = C5.make_pairs(len(C5.REGION_GROUPS))
    feats = []
    for i in range(0, len(X), 512):
        r = reg[i:i + 512]
        out = []
        for bname in C5.BAND_NAMES:
            lo, hi = C5.BANDS[bname]
            xb = C5.bandpass_fft(r, lo, hi)
            ph = torch.angle(C5.hilbert_analytic(xb))
            d = ph[:, pair_i, :] - ph[:, pair_j, :]
            plv = torch.sqrt(torch.cos(d).mean(-1) ** 2
                             + torch.sin(d).mean(-1) ** 2)
            out.append(plv)
        feats.append(torch.cat(out, -1))
    F = glob_z(torch.cat(feats).numpy())
    s = subj.numpy()
    sess = wid[:, 1].numpy()
    return F, s, sess


# =========================================================================
# B: SEED-IV DE 窗口级
# =========================================================================
def seediv_de_windows():
    X, y, subj, sess, trial = V8.load_official_de_trial(15)
    F = glob_z(X.astype(np.float64))
    return F, subj, sess


# =========================================================================
# C: DEEP 通道对PLV 窗口级 (每试次抽样 8 窗)
# =========================================================================
def deep_plv_windows(n_subj=32, k_win=8):
    SR = D1.SR
    bands = D1.BANDS
    freqs = np.fft.rfftfreq(60 * SR, d=1.0 / SR)
    out, s_out, t_out = [], [], []
    for sid in range(1, n_subj + 1):
        eeg, _ = D1.load_subject(sid)
        stim = eeg[:, :, 3 * SR:]                      # (40,32,7680)
        band_feats = []
        for b, (lo, hi) in enumerate(bands.values()):
            m = (freqs >= lo) & (freqs < hi)
            spec = np.fft.rfft(stim, axis=-1)
            spec[..., ~m] = 0
            band = np.fft.irfft(spec, n=stim.shape[-1], axis=-1)
            ana = np.fft.fft(band, axis=-1)
            ana[..., len(freqs) // 2:] = 0
            ana[..., 1:len(freqs) // 2] *= 2
            phi = np.angle(np.fft.ifft(ana, axis=-1))
            z = np.exp(1j * phi)
            # 抽样窗: 每试次 k_win 个 1s 窗, 窗内 PLV
            idx = np.linspace(0, 60 * SR - SR, k_win, dtype=int)
            wins = []
            for w0 in idx:
                zw = z[:, :, w0:w0 + SR]
                plv = np.abs(np.einsum('ntc,ndc->ntd', zw, zw.conj())) / SR
                tri = np.triu_indices(D1.N_EEG, k=1)
                wins.append(plv[:, tri[0], tri[1]])
            band_feats.append(np.stack(wins, axis=1))   # (40, k_win, 496)
        # (40, k_win, 5*496) → (40*k_win, 2480)
        out.append(np.concatenate(band_feats, axis=-1)
                   .reshape(40 * k_win, -1))
        s_out.append(np.full(40 * k_win, sid - 1))
        t_out.append(np.repeat(np.arange(40), k_win))
        if sid % 8 == 0:
            print(f"  [d3-C] s{sid} done", flush=True)
    F = glob_z(np.concatenate(out))
    return F, np.concatenate(s_out), np.concatenate(t_out)


def main():
    print("[d3-v2] A: SEED-IV 区域PLV 窗口级...", flush=True)
    Fa, sa, sess_a = seediv_plv_windows()
    rA = kappa3_window(Fa, sa, sess_a)
    print("[d3-v2] B: SEED-IV DE 窗口级...", flush=True)
    Fb, sb, sess_b = seediv_de_windows()
    rB = kappa3_window(Fb, sb, sess_b)
    print("[d3-v2] C: DEEP 通道对PLV 窗口级...", flush=True)
    Fc, sc, tc = deep_plv_windows()
    rC = kappa3_window(Fc, sc, tc)

    res = {"A_SEEDIV_PLV_win": rA, "B_SEEDIV_DE_win": rB,
           "C_DEEP_PLV_win": rC}
    json.dump(res, open(os.path.join(D1.RESULTS,
                                     "eeg_d3_kappa_results.json"), "w"),
              indent=2)
    print("\n=== κ̂ 三向对照矩阵 (窗口级, 匹配附录 E 协议) ===")
    for name, r in res.items():
        print(f"  {name:<22} B²={r['B2']:9.4f} W²={r['W2']:9.4f} "
              f"V²={r['V2']:9.4f} κ̂={r['kappa']:+.3f}")
    print("\n=== 预声明判读 ===")
    if 0.4 <= rA["kappa"] <= 0.8:
        print("  A PASS: 估计器复现定律 0.6 (窗口级协议自检通过)")
    else:
        print(f"  A FAIL ({rA['kappa']:+.3f}): 窗口级仍未复现 — 定律 0.6 的"
              f"复现性存疑, B/C 不可解释, 需审计附录 E 的归一化/特征口径")
    if abs(rB["kappa"]) < 0.15:
        print("  B: κ̂(SEED-IV, DE) ≈ 0 → κ 是表示依赖量: 定律锚定耦合特征")
    else:
        print(f"  B: κ̂(SEED-IV, DE) = {rB['kappa']:+.3f} → 表示差异小")
    if 0.3 <= rC["kappa"] <= 0.9:
        print("  C PASS: 定律几何在耦合特征上跨数据集复现")
    else:
        print(f"  C FAIL ({rC['kappa']:+.3f}): 定律降级为 SEED-IV 局部规律")
    print(f"\n[d3-v2] 落盘 results/eeg_d3_kappa_results.json")


if __name__ == "__main__":
    main()
