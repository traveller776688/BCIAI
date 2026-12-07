#!/usr/bin/env python3
"""
EEG d3d — κ̂(DEEP) 同构构造终测: 通道对PLV + 通道功率 (附录E构造的32通道版本)
================================================================================
d3c 定位: SEED-IV 用附录E指纹族 (边级PLV+区级功率, 无标准化) → κ̂ ≈ 0.81-0.91.
本版: DEEP 同构构造 = 通道对PLV(496) + 通道log功率(160) per 1s 窗 (抽样每试次8窗),
  窗口级 + 试次均值级双测, 判据: 与 SEED-IV 同符号同量级 (κ̂ ≥ 0.4) → 普适性 PASS.
结果: results/eeg_d3d_kappa_deep_results.json
"""
import json, os, sys, warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"C:\Users\LENOVO\Desktop\DAME科研过程")
import eeg_d1_deep_loader as D1
import eeg_d3c_kappa_session as D3C

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

N_PAIRS = 200000
RNG = np.random.default_rng(20260907)


def deep_fingerprints(n_subj=32, k_win=8):
    """附录E同构: fp = [通道对PLV(5×496), 通道log功率(5×32)] per 1s 窗."""
    SR = D1.SR
    bands = D1.BANDS
    freqs = np.fft.rfftfreq(60 * SR, d=1.0 / SR)
    tri = np.triu_indices(D1.N_EEG, k=1)
    out, s_out, t_out = [], [], []
    for sid in range(1, n_subj + 1):
        eeg, _ = D1.load_subject(sid)
        stim = eeg[:, :, 3 * SR:]
        idx = np.linspace(0, 60 * SR - SR, k_win, dtype=int)
        band_plv, band_pow = [], []
        for lo, hi in bands.values():
            m = (freqs >= lo) & (freqs < hi)
            spec = np.fft.rfft(stim, axis=-1)
            spec[..., ~m] = 0
            band = np.fft.irfft(spec, n=stim.shape[-1], axis=-1)
            ana = np.fft.fft(band, axis=-1)
            ana[..., len(freqs) // 2:] = 0
            ana[..., 1:len(freqs) // 2] *= 2
            phi = np.angle(np.fft.ifft(ana, axis=-1))
            z = np.exp(1j * phi)
            wins_p, wins_q = [], []
            for w0 in idx:
                zw = z[:, :, w0:w0 + SR]
                plv = np.abs(np.einsum('ntc,ndc->ntd', zw, zw.conj())) / SR
                wins_p.append(plv[:, tri[0], tri[1]])          # (40, 496)
                bw = band[:, :, w0:w0 + SR]
                wins_q.append(np.log1p((bw ** 2).mean(-1)))    # (40, 32)
            band_plv.append(np.stack(wins_p, 1))               # (40, k, 496)
            band_pow.append(np.stack(wins_q, 1))               # (40, k, 32)
        fp = np.concatenate(band_plv + band_pow, axis=-1)      # (40, k, 2640)
        out.append(fp.reshape(40 * k_win, -1))
        s_out.append(np.full(40 * k_win, sid - 1))
        t_out.append(np.repeat(np.arange(40), k_win))
        if sid % 8 == 0:
            print(f"  [d3d] s{sid} done", flush=True)
    return np.concatenate(out), np.concatenate(s_out), np.concatenate(t_out)


def kappa3(F, s_idx, g_idx):
    """全局z + 欧氏平方距离三矩 (与 d3b euclid 同口径)."""
    n = len(F)
    mu, sd = F.mean(0), F.std(0) + 1e-8
    G = (F - mu) / sd
    def d2(i, j):
        return ((G[i] - G[j]) ** 2).sum(-1)
    def sample(cond):
        vals = []
        while sum(len(v) for v in vals) < N_PAIRS:
            i = RNG.integers(0, n, 20000)
            j = RNG.integers(0, n, 20000)
            ok = cond(i, j)
            vals.append(d2(i[ok], j[ok]))
        return float(np.concatenate(vals)[:N_PAIRS].mean())
    i = RNG.integers(0, n, N_PAIRS)
    j = RNG.integers(0, n, N_PAIRS)
    V2 = float(d2(i, j).mean())
    B2 = sample(lambda i, j: s_idx[i] != s_idx[j])
    W2 = sample(lambda i, j: (s_idx[i] == s_idx[j]) & (g_idx[i] != g_idx[j]))
    kappa = 1.0 - (B2 - W2) / (2 * V2 - W2 + 1e-12)
    return {"B2": B2, "W2": W2, "V2": V2, "kappa": kappa}


def main():
    print("[d3d] 收集 DEEP 附录E同构指纹 (32 被试)...", flush=True)
    F, s, t = deep_fingerprints()
    print(f"[d3d] 指纹 {F.shape}", flush=True)
    r_win = kappa3(F, s, t)
    # 试次均值聚合 (单会话 → 会话均值的最近似)
    keys = np.unique(np.stack([s, t], 1), axis=0)
    out, s_m, t_m = [], [], []
    for k in keys:
        m = (s == k[0]) & (t == k[1])
        out.append(F[m].mean(0))
        s_m.append(k[0])
        t_m.append(k[1])
    r_tm = D3C.kappa3_small(np.stack(out), np.array(s_m), np.array(t_m),
                            "euclid")
    res = {"DEEP_附录E同构_窗口级": r_win, "DEEP_附录E同构_试次均值": r_tm}
    json.dump(res, open(os.path.join(D1.RESULTS,
                                     "eeg_d3d_kappa_deep_results.json"), "w"),
              indent=2)
    print("\n=== κ̂(DEEP, 附录E同构指纹) ===")
    for name, r in res.items():
        print(f"  {name:<28} B²={r['B2']:9.4f} W²={r['W2']:9.4f} "
              f"V²={r['V2']:9.4f} κ̂={r['kappa']:+.3f}")
    print("\n=== 普适性最终判读 (对照 SEED-IV 同款 0.81-0.91) ===")
    any_pos = any(r["kappa"] >= 0.4 for r in res.values())
    if any_pos:
        print("  PASS 方向: DEEP 在定律特征族上 κ̂ 为正 — 定律几何跨数据集"
              "复现 (量化锚仍须以重测值 0.8-0.9 修正论文的 0.6)")
    else:
        print("  FAIL: DEEP 在定律特征族上 κ̂ 非正 — 定律降级为 SEED-IV 局部规律")
    print(f"\n[d3d] 落盘 results/eeg_d3d_kappa_deep_results.json")


if __name__ == "__main__":
    main()
