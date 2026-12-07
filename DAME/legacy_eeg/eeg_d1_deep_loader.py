# -*- coding: utf-8 -*-
"""DEEP 数据加载与特征缓存 (2026-09-04, 情绪转换预测项目)
========================================================
数据: BCIAI/DEEP_data/data_preprocessed_python/s01..s32.dat
  pickle dict: data (40试次, 40通道, 8064样本) @128Hz (3s 前静息 + 60s 视频 = 63s)
                labels (40, 4) = valence/arousal/dominance/liking (1-9 连续, 实测 1.36-9.0)
  EEG = 通道 0-31 (μV 量级); 通道 32-39 = 外周生理 (量级差万倍, 弃用)
特征: DE (5 频带 × 32 通道 = 160 维), 1s 窗 @0.5s 步长, 逐被试 z-score
  刺激起点 = 第 3s (样本 384), onset 窗口从刺激起点计; tail 窗口 = 试次末 K 秒
转换定义 (预注册): 相邻试次 valence 差 |Δv| >= TAU(=1.5) -> transition=1
协议: LOSO 32 折零校准主场; 标签绝不进特征; 宪法口径 (试次级无泄漏 GroupKFold)
缓存: results/deep_de_cache_{N}.npz (N = 被试数, 键 = f'de_s{sid}' 每被试 (5000,160))
"""
import os
import pickle
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, 'DEEP_data', 'data_preprocessed_python')
RESULTS = os.path.join(BASE, 'results')

SR = 128
TRIAL_SEC = 63.0
STIM_OFFSET = 3 * SR          # 前 3s 静息基线, 刺激从样本 384 开始
WIN, STRIDE = SR, SR // 2     # 1s 窗, 0.5s 步长
N_EEG = 32
BANDS = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 14), 'beta': (14, 31), 'gamma': (31, 50)}
BAND_NAMES = list(BANDS.keys())
N_BANDS = len(BANDS)
TAU = 1.5                      # 转换阈值 (预注册)
N_SUBJECTS = 32


def load_subject(sid):
    path = os.path.join(DATA_DIR, f's{sid:02d}.dat')
    with open(path, 'rb') as f:
        d = pickle.load(f, encoding='latin1')
    return d['data'][:, :N_EEG, :], d['labels']   # (40,32,8064) float64, (40,4)


def _band_power_fft(x):
    """x: (..., 128) -> 每频带平均功率 (log 后为 DE 近似)"""
    X = np.fft.rfft(x, axis=-1)                    # (..., 65)
    P = (np.abs(X) ** 2) / x.shape[-1]
    freqs = np.fft.rfftfreq(x.shape[-1], d=1.0 / SR)
    out = []
    for lo, hi in BANDS.values():
        m = (freqs >= lo) & (freqs < hi)
        out.append(P[..., m].mean(-1))
    return np.log(np.stack(out, axis=-1) + 1e-12)  # (..., 5)


def subject_de_windows(eeg):
    """eeg: (40,32,8064) -> (nwin,32,5) DE, 1s 窗 0.5s 步长, 全试次拼接
    2026-09-09 FIX (实现 bug 2): 原直接 reshape 把 (试次,通道,窗,采样点) 按 C 序
    拉平 — 列通道位 = (c*125+w) mod 32 随窗轮转, 通道身份混排; 先 transpose 归位.
    旧缓存 deep_de_cache_* 已改名 .broken 保留法医对照."""
    n_win = int((TRIAL_SEC * SR - WIN) // STRIDE) + 1     # 125
    X = np.lib.stride_tricks.sliding_window_view(eeg, WIN, axis=2)[:, :, ::STRIDE, :]
    X = X.transpose(0, 2, 1, 3)                            # (试次, 窗, 通道, 采样点)
    X = X.reshape(-1, N_EEG, WIN)                          # (5000, 32, 128)
    de = _band_power_fft(X)                                # (5000, 32, 5)
    return de.reshape(len(de), -1)                         # (5000, 160)


def dyn_plv_windows(seg):
    """seg: (32, k_samp) 原始 EEG 段 -> (nwin, 5) 频带级动态 PLV
    每 1s 窗内: 每频带 bandpass -> Hilbert 相位 -> 通道对 PLV 矩阵 -> 上三角均值"""
    n_win = int((seg.shape[1] - WIN) // STRIDE) + 1
    X = np.lib.stride_tricks.sliding_window_view(seg, WIN, axis=1)[:, ::STRIDE, :].transpose(1, 0, 2)  # (nwin,32,128)
    plv_feats = np.zeros((len(X), N_BANDS), dtype=np.float32)
    freqs = np.fft.rfftfreq(WIN, d=1.0 / SR)
    for b, (lo, hi) in enumerate(BANDS.values()):
        m = (freqs >= lo) & (freqs < hi)
        spec = np.fft.rfft(X, axis=-1)                 # (nwin,32,65)
        spec[..., ~m] = 0
        band = np.fft.irfft(spec, n=WIN, axis=-1)      # 带通信号
        ana = np.fft.fft(band, axis=-1)
        ana[..., WIN // 2:] = 0                        # 解析信号 (单边谱×2)
        ana[..., 1:WIN // 2] *= 2
        phi = np.angle(np.fft.ifft(ana, axis=-1))      # (nwin,32,128)
        z = np.exp(1j * phi)
        # 通道对 PLV: (nwin,32,32) / 128
        plv = np.abs(np.einsum('ntc,ndc->ntd', z, z.conj())) / WIN
        # 上三角均值 (不含对角)
        tri = np.triu_indices(N_EEG, k=1)
        plv_feats[:, b] = plv[:, tri[0], tri[1]].mean(-1)
    return plv_feats                                         # (nwin, 5)


def transition_labels(labels, tau=TAU):
    """(40,4) labels -> (39,) 转换标记: |valence[t+1]-valence[t]| >= tau"""
    v = labels[:, 0]
    return (np.abs(np.diff(v)) >= tau).astype(np.float32)


def onset_windows(eeg, K_sec):
    """T1: 新试次 t (t=1..39) 开头 K 秒的 DE 窗口, 标签 = transition[t-1] (进入 t 是否转换)"""
    k_samp = K_sec * SR
    n_win = int((k_samp - WIN) // STRIDE) + 1              # K=4s -> 7 窗
    Xs, ys, meta = [], [], []
    for t in range(1, 40):
        seg = eeg[t, :, STIM_OFFSET: STIM_OFFSET + k_samp]
        X = np.lib.stride_tricks.sliding_window_view(seg, WIN, axis=1)[:, ::STRIDE, :]
        X = X.transpose(1, 0, 2)                           # (n_win,32,128) 窗×通道×采样点
        de = _band_power_fft(X)                            # (n_win,32,5)
        Xs.append(de.reshape(len(de), -1))
        ys.append([t])                                     # 占位, 调用方填标签
    return Xs, ys


def tail_windows(eeg, K_sec):
    """T2: 旧试次 t-1 尾部 K 秒的 DE 窗口, 标签 = transition[t-1] (下一试次是否转换)"""
    k_samp = K_sec * SR
    n_win = int((k_samp - WIN) // STRIDE) + 1
    Xs, meta = [], []
    for t in range(0, 39):
        seg = eeg[t, :, -k_samp:]
        X = np.lib.stride_tricks.sliding_window_view(seg, WIN, axis=1)[:, ::STRIDE, :]
        X = X.transpose(1, 0, 2)                           # (n_win,32,128) 窗×通道×采样点
        de = _band_power_fft(X)
        Xs.append(de.reshape(len(de), -1))
        meta.append(t)
    return Xs, meta


def trial_de_sequence(eeg):
    """T3: 每试次的 DE 窗序列 (trial, n_win, 160) + 试次级 z 池化用"""
    n_win = int((TRIAL_SEC * SR - WIN) // STRIDE) + 1
    seqs = []
    for t in range(40):
        seg = eeg[t]
        X = np.lib.stride_tricks.sliding_window_view(seg, WIN, axis=1)[:, ::STRIDE, :]
        X = X.transpose(1, 0, 2)                           # (125,32,128) 窗×通道×采样点
        de = _band_power_fft(X)
        seqs.append(de.reshape(len(de), -1))
    return np.stack(seqs)                                   # (40, 125, 160)


def build_de_cache(n_subj=N_SUBJECTS, tag=''):
    """逐被试算 DE 并缓存 results/deep_de_cache_{n}.npz (每被试 (5000,160))"""
    os.makedirs(RESULTS, exist_ok=True)
    cache_path = os.path.join(RESULTS, f'deep_de_cache_{n_subj}{tag}.npz')
    if os.path.exists(cache_path):
        print(f'[cache] {cache_path} exists, skip')
        return cache_path
    store = {}
    for sid in range(1, n_subj + 1):
        eeg, _ = load_subject(sid)
        de = subject_de_windows(eeg)
        store[f'de_s{sid}'] = de.astype(np.float32)
        print(f'  [de] s{sid}: {de.shape} ({de.min():.2f}..{de.max():.2f})', flush=True)
    np.savez_compressed(cache_path, **store)
    print(f'[cache] wrote {cache_path}')
    return cache_path


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', type=int, default=2, help='smoke: 前 N 被试')
    ap.add_argument('--tag', type=str, default='', help='缓存后缀')
    ap.add_argument('--zscore', action='store_true', help='逐被试 z-score 后重写缓存')
    args = ap.parse_args()
    path = build_de_cache(args.quick, tag=('' if args.quick == N_SUBJECTS else f'_q{args.quick}') if not args.tag else args.tag)
    d = np.load(path)
    print('cache keys:', list(d.keys()))
    print('s01 de shape:', d['de_s1'].shape)
    if args.zscore:
        # 逐被试 z-score (宪法口径) 并重写
        out = {}
        for k in d.files:
            x = d[k]
            mu, sd = x.mean(0), x.std(0)
            out[k] = ((x - mu) / (sd + 1e-8)).astype(np.float32)
        np.savez_compressed(path.replace('.npz', '_z.npz'), **out)
        print('z-scored cache written:', path.replace('.npz', '_z.npz'))
