# -*- coding: utf-8 -*-
"""DEEP 原始 BDF -> 128Hz 预处理 (2026-09-04, 替代可疑的官方预处理包)
========================================================
步骤: 读 BDF -> Status 标记切 40 片段 (code 3 = 片段起点) -> 每片段取 63s (3s 基线 + 60s 视频)
      -> 1-50Hz 带通 (FIR, 防降采样混叠) -> 4x 抽取到 128Hz -> 存 npz
通道: 32 EEG (Fp1..Cz) + GSR1/GSR2/Resp/Plet/Temp (验签用)
输出: DEEP_data/bdf128/s{sid}.npz  {data_eeg: (40,32,8064) f32, gsr: (40,5), labels: (40,4)}
验签: GSR1 vs arousal 相关应为正 (皮肤电导随唤醒升高)
CLI: --quick N --subjects N
"""
import os, argparse, time
import numpy as np
import mne

BASE = os.path.dirname(os.path.abspath(__file__))
BDF_DIR = os.path.join(BASE, 'DEEP_data', 'original')
OUT_DIR = os.path.join(BASE, 'DEEP_data', 'bdf128')
PP_DIR = os.path.join(BASE, 'DEEP_data', 'data_preprocessed_python')
os.makedirs(OUT_DIR, exist_ok=True)

CLIP_SEC = 63.0
SR_RAW = 512.0
SR_OUT = 128
N_CLIPS = 40
N_EEG = 32
PERIPH = ['GSR1', 'GSR2', 'Resp', 'Plet', 'Temp']


def preprocess_subject(sid):
    import pickle
    out_path = os.path.join(OUT_DIR, f's{sid:02d}.npz')
    if os.path.exists(out_path):
        print(f'[s{sid:02d}] exists, skip', flush=True)
        return None
    bdf_path = os.path.join(BDF_DIR, f's{sid:02d}.bdf')
    raw = mne.io.read_raw_bdf(bdf_path, preload=True, verbose=False)
    stim_ch = None
    for cand in ['Status', 'STATUS']:
        if cand in raw.ch_names:
            stim_ch = cand
            break
    if stim_ch is None:
        # 末位通道 (部分被试为空名字的 Status 通道)
        raw.rename_channels({raw.ch_names[-1]: 'Status'})
        stim_ch = 'Status'
    ev = mne.find_events(raw, stim_channel=stim_ch, verbose=False)
    starts = ev[ev[:, 2] == 3][:, 0]
    if len(starts) > N_CLIPS:
        # 触发器抖动去抖: 相距 < 5s 的重复标记只留第一个
        keep = [starts[0]]
        for st in starts[1:]:
            if st - keep[-1] > int(5 * SR_RAW):
                keep.append(st)
        starts = np.array(keep)
    assert len(starts) >= N_CLIPS, f's{sid}: {len(starts)} clips'
    starts = starts[:N_CLIPS]
    # 1-50Hz 带通 (防混叠)
    raw.filter(1.0, 50.0, fir_design='firwin', verbose=False)
    n_samp = int(CLIP_SEC * SR_RAW)
    data_eeg = np.zeros((N_CLIPS, N_EEG, int(CLIP_SEC * SR_OUT)), dtype=np.float32)
    gsr = np.zeros((N_CLIPS, len(PERIPH)), dtype=np.float32)
    for k, st in enumerate(starts):
        seg = raw.get_data(start=int(st), stop=int(st) + n_samp)   # (48, 32256)
        eeg = seg[:N_EEG, ::4].astype(np.float32)                  # 抽取 -> 8064
        data_eeg[k] = eeg
        for j, name in enumerate(PERIPH):
            if name in raw.ch_names:
                gsr[k, j] = seg[raw.ch_names.index(name), ::4].mean()
    # 标签沿用现有评分 (待验签)
    with open(os.path.join(PP_DIR, f's{sid:02d}.dat'), 'rb') as f:
        labels = pickle.load(f, encoding='latin1')['labels'].astype(np.float32)
    out = os.path.join(OUT_DIR, f's{sid:02d}.npz')
    np.savez_compressed(out, data_eeg=data_eeg, gsr=gsr, labels=labels)
    r = np.corrcoef(gsr[:, 0], labels[:, 1])[0, 1]
    print(f'[s{sid:02d}] saved {out} | GSR1-arousal r={r:+.3f}', flush=True)
    return r


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--subjects', type=int, default=32)
    args = ap.parse_args()
    rs = []
    for sid in range(1, args.subjects + 1):
        t0 = time.time()
        rs.append(preprocess_subject(sid))
        print(f'    ({time.time()-t0:.0f}s)', flush=True)
    print('GSR1-arousal correlations:', [f'{r:+.2f}' for r in rs])
    print('mean:', f'{np.mean(rs):+.3f}')
