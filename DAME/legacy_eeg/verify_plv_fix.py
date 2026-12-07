"""verify_plv_fix.py — hilbert_analytic 修复后的合成验证 (2026-09-09)

实现 bug 1 的验收脚本。对照三种相位关系下 旧实现 vs 新实现 vs scipy 基准:
  A. 相位差恒为 0°   → 真 PLV = 1.0 (两实现都应接近 1)
  B. 相位差恒为 90°  → 真 PLV = 1.0 (锁相≠零相位差); 旧实现因 irfft 实值
                       相位只有 0/π, 会得到 ≈0 — 这是 bug 的判决性签名
  C. 相位差随机均匀  → 真 PLV 小 (≈1/sqrt(N))
  D. 奇长度信号      → 新实现不崩且结果合理 (mult 边界处理)
  E. 与 scipy.signal.hilbert 的相位逐点对照 (修复后应一致)

运行: python verify_plv_fix.py  (CPU 即可, 不依赖仓库数据)
口径: 与本仓库 eeg_v5_coupling_experiment.plv_coupling 相同 — 0.5s 子窗
(SUB_WIN=100 @200Hz), 频带内带通后取相位; 纯正弦无需带通, 直接等价。
"""
import numpy as np
import torch

FS = 200
SUB_WIN = 100          # 0.5s 子窗
FREQ = 10.0            # 10 Hz 正弦 (alpha 带内)


def hilbert_new(x):
    """与 eeg_v5_coupling_experiment.hilbert_analytic 修复版逐字一致."""
    f = torch.fft.rfft(x, dim=-1)
    mult = torch.ones(f.size(-1), device=x.device)
    mult[1:] = 2.0
    if x.size(-1) % 2 == 0:
        mult[-1] = 1.0
    return torch.fft.ifft(f * mult, n=x.size(-1), dim=-1)


def hilbert_old(x):
    """旧实现 (复刻 2026-09-09 修复前): irfft 返回实数."""
    f = torch.fft.rfft(x, dim=-1)
    mult = torch.ones(f.size(-1), device=x.device)
    mult[1:-1] = 2.0
    return torch.fft.irfft(f * mult, n=x.size(-1), dim=-1)


def subwin_plv(ph1, ph2):
    """v5 plv_coupling 同款: 每 0.5s 子窗内 |mean(e^{iΔφ})| 再取窗间均值."""
    T = ph1.size(0)
    vals = []
    for s in range(0, T, SUB_WIN):
        d = ph1[s:s + SUB_WIN] - ph2[s:s + SUB_WIN]
        cosv = torch.cos(d).mean()
        sinv = torch.sin(d).mean()
        vals.append(torch.sqrt(cosv ** 2 + sinv ** 2))
    return torch.stack(vals).mean().item()


def case(phi2_offset, label, T=8000):
    t = np.arange(T) / FS
    s1 = np.sin(2 * np.pi * FREQ * t)
    s2 = np.sin(2 * np.pi * FREQ * t + phi2_offset)
    x1 = torch.from_numpy(s1).float()
    x2 = torch.from_numpy(s2).float()
    plv_new = subwin_plv(torch.angle(hilbert_new(x1)), torch.angle(hilbert_new(x2)))
    plv_old = subwin_plv(torch.angle(hilbert_old(x1)), torch.angle(hilbert_old(x2)))
    return plv_new, plv_old


def case_random(T=8000):
    """相位差逐样本均匀随机 (两信号去相关) → 真 PLV 小 (~1/sqrt(窗内样本))."""
    t = np.arange(T) / FS
    rng = np.random.default_rng(42)
    s1 = np.sin(2 * np.pi * FREQ * t)
    s2 = np.sin(2 * np.pi * FREQ * t + rng.uniform(0, 2 * np.pi, T))
    x1 = torch.from_numpy(s1).float()
    x2 = torch.from_numpy(s2).float()
    return (subwin_plv(torch.angle(hilbert_new(x1)), torch.angle(hilbert_new(x2))),
            subwin_plv(torch.angle(hilbert_old(x1)), torch.angle(hilbert_old(x2))))


def main():
    print("=" * 72)
    print("hilbert_analytic 修复验证 (旧实现 vs 新实现, SUB_WIN=0.5s @200Hz)")
    print("=" * 72)
    rows = []
    nA, oA = case(0.0, "恒 0° 相位差")
    rows.append(("A 恒 0° (同相)", nA, oA, 1.0, 1.0))
    nB, oB = case(np.pi / 2, "恒 90° 相位差")
    rows.append(("B 恒 90° (完全锁相)", nB, oB, 1.0, 0.0))
    nC, oC = case_random()
    rows.append(("C 窗间随机相位差", nC, oC, None, None))

    print(f"{'对照':<22}{'新实现':>10}{'旧实现':>10}{'真值':>10}")
    for label, nv, ov, tn, to in rows:
        truth = "-" if tn is None else f"{tn:>10.3f}"
        print(f"{label:<22}{nv:>10.3f}{ov:>10.3f}{truth:>10}")

    # D: 奇长度
    t_odd = np.arange(801) / FS
    s1 = torch.from_numpy(np.sin(2 * np.pi * FREQ * t_odd)).float()
    s2 = torch.from_numpy(np.sin(2 * np.pi * FREQ * t_odd)).float()
    plv_odd = subwin_plv(torch.angle(hilbert_new(s1)), torch.angle(hilbert_new(s2)))
    print(f"\nD 奇长度 801 点 同相: 新实现 PLV = {plv_odd:.3f} (不崩且 ≈1)")

    # E: scipy 基准
    from scipy.signal import hilbert as scipy_hilbert
    t = np.arange(8000) / FS
    sig = np.sin(2 * np.pi * FREQ * t) + 0.3 * np.sin(2 * np.pi * 23.0 * t)
    x = torch.from_numpy(sig).float()
    ph_new = torch.angle(hilbert_new(x)).numpy()
    ph_old = torch.angle(hilbert_old(x)).numpy()
    ph_sci = np.angle(scipy_hilbert(sig))
    d_new = np.abs(np.angle(np.exp(1j * (ph_new - ph_sci))))
    d_old = np.abs(np.angle(np.exp(1j * (ph_old - ph_sci))))
    print(f"E 与 scipy.signal.hilbert 逐点相位差 (弧度, 圆环距离):")
    print(f"   新实现 max={d_new.max():.3f} mean={d_new.mean():.4f}  (应 ≈0)")
    print(f"   旧实现 max={d_old.max():.3f} mean={d_old.mean():.4f}  (0/π 假相位, 应远大于 0)")
    frac_old_wrong = (d_old > 0.5).mean()
    print(f"   旧实现 |Δφ|>0.5rad 的样本占比 = {frac_old_wrong:.1%} (预期 ~50%)")

    # 判定
    print("\n" + "-" * 72)
    checks = {
        "A 同相新实现 ≈1": abs(nA - 1.0) < 0.02,
        "B 恒90° 新实现 ≈1 (锁相≠零相差)": abs(nB - 1.0) < 0.05,
        "B 恒90° 旧实现 ≈0 (bug 签名)": oB < 0.1,
        "C 随机相位差 新实现 < 0.2": nC < 0.2,
        "D 奇长度不崩": 0.9 < plv_odd <= 1.0,
        "E 新实现与 scipy 一致 (max<0.05rad)": d_new.max() < 0.05,
        "E 旧实现与 scipy 不一致 (mean>0.5rad)": d_old.mean() > 0.5,
    }
    all_ok = True
    for k, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
        all_ok = all_ok and ok
    print("-" * 72)
    print("全部通过: 修复有效, 可重生成 _v2 缓存。" if all_ok
          else "存在 FAIL — 修复未生效, 不要重生成缓存。")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
