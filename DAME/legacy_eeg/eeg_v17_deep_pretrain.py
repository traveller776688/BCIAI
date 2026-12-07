# -*- coding: utf-8 -*-
"""eeg_v17_deep_pretrain — DEEP→SEED-IV 跨数据集预训练（唯一未试的数据侧杠杆）。

思路: DEEP 32 被试提供"跨被试稳定信号"的先验, 预训练编码器后迁移
SEED-IV LOSO 微调。跨数据集的障碍 = 维度不匹配 (DEEP 40ch×4band vs
SEED-IV 62ch×5band), 解法 = **通道共享频带编码器** (per-channel
Linear(5→h) 全通道共享 + 通道池化) — 通道数无关, 权重可直接迁移;
DEEP 缺 delta 频带 → 补零对齐 (预训练期 delta 权重无梯度信号, 迁移后
在 SEED-IV 微调期补上, docstring 登记).

两阶段:
  P 预训练: DEEP 32 被试, 4 象限标签 (valence/arousal 中位切分: HVHA/
    HVLA/LVHA/LVLA) CE, ~15ep; leave-one-subject 报预训练质量;
    权重存 results/deep_pretrain_encoder.pt
  T 迁移: SEED-IV LOSO (v10h hometurf 同折同种子, Xmean=官方 DE 310),
    同架构两臂: no-pre (随机初始化) vs pre (DEEP 权重初始化 band_enc),
    50ep; P6 配对裁决 Δ = pre − no-pre.

诚实口径: DEEP 标签是自评 valence/arousal 连续值, 中位切分是工程
二分 (预注册前冻结); 本实验只回答"跨数据集预训练有无增量", 不
声称 DEEP 象限=SEED-IV 四类语义。

缓存: results/eeg_v17_deep_pretrain_results.json + deep_pretrain_encoder.pt
用法:
  python eeg_v17_deep_pretrain.py --stage pretrain   # P 阶段
  python eeg_v17_deep_pretrain.py --stage transfer   # T 阶段 (需 P 完成)
  python eeg_v17_deep_pretrain.py --stage transfer --quick
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn

import eeg_d1_deep_loader as D1
import eeg_v5_coupling_experiment as V5

N_BANDS = 5          # SEED-IV 频带数 (DEEP 4 频带补零对齐)
D_H = 32
DEEP_BANDS = 4       # DEEP: theta/alpha/beta/gamma (d1_loader 口径)
EPOCHS_PRE = 15
EPOCHS_TRANSFER = 50
WEIGHTS_PATH = os.path.join(V5.RESULTS_DIR, "deep_pretrain_encoder.pt")


class ChannelSharedDE(nn.Module):
    """通道共享频带编码器: (B, C, N_BANDS) → 通道池化 → 4 类."""

    def __init__(self, h=D_H, n_classes=4):
        super().__init__()
        self.band_enc = nn.Linear(N_BANDS, h)      # 全通道共享 (迁移核心)
        self.head = nn.Sequential(
            nn.LayerNorm(h), nn.Linear(h, 128), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(128, n_classes))

    def forward(self, de):
        # de: (B, C*N_BANDS) → (B, C, N_BANDS)
        B = de.size(0)
        z = self.band_enc(de.view(B, -1, N_BANDS))  # (B, C, h)
        return self.head(z.mean(1))


# =========================================================================
# P 阶段: DEEP 预训练
# =========================================================================
def stage_pretrain(args):
    print("[v17 P] 加载 DEEP 32 被试 DE 特征 (修复后 d1_loader)...", flush=True)
    Xs, ys = [], []
    for sid in range(1, 33):
        try:
            eeg, labels = D1.load_subject(sid)
        except Exception:
            print(f"  [skip] s{sid} 加载失败", flush=True)
            continue
        de = D1.subject_de_windows(eeg)          # (W, 160) = (W, 40, 4)
        val, aro = labels[:, 0], labels[:, 1]
        quad = (val > np.median(val)).astype(int) * 2 \
            + (aro > np.median(aro)).astype(int)
        # 试次级标签广播到窗口级 (d1 口径: 每试次 125 窗)
        n_trial = len(quad)
        per_trial_w = len(de) // n_trial
        quad_w = np.repeat(quad, per_trial_w)[:len(de)]
        Xs.append(de); ys.append(quad_w)
    Xall = np.concatenate(Xs)                    # (N, 160)
    yall = np.concatenate(ys).astype(np.int64)
    sid_all = np.concatenate(
        [np.full(len(x), i) for i, x in enumerate(Xs)])
    n_subj = len(Xs)
    print(f"[v17 P] {n_subj} 被试, {len(Xall)} 窗, 类分布 "
          f"{np.bincount(yall)}", flush=True)

    # DEEP 4 频带 → 补零 delta 对齐 5 频带
    Xpad = np.zeros((len(Xall), 40, N_BANDS), dtype=np.float32)
    Xpad[:, :, 1:] = Xall.reshape(len(Xall), 40, DEEP_BANDS)
    Xpad = Xpad.reshape(len(Xall), 40 * N_BANDS)
    Xt = torch.from_numpy(Xpad)
    yt = torch.from_numpy(yall)

    # leave-one-subject 报告 + 全量预训练权重
    loso_acc = []
    for t in range(n_subj):
        tr = sid_all != t
        if tr.sum() < 1000:
            continue
        m = ChannelSharedDE().to(V5.DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
        for ep in range(EPOCHS_PRE):
            idx = np.random.permutation(tr.sum())
            for b in range(0, tr.sum(), 256):
                bi = np.where(tr)[0][idx[b:b + 256]]
                opt.zero_grad()
                loss = nn.functional.cross_entropy(
                    m(Xt[bi].to(V5.DEVICE)), yt[bi].to(V5.DEVICE),
                    label_smoothing=0.1)
                loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            te = sid_all == t
            acc = (m(Xt[te].to(V5.DEVICE)).argmax(1)
                   == yt[te].to(V5.DEVICE)).float().mean().item()
        loso_acc.append(acc)
        print(f"  [loso {t + 1}/{n_subj}] acc={acc * 100:.2f}%", flush=True)
    print(f"[v17 P] DEEP 4 象限 leave-one-subject: "
          f"{np.mean(loso_acc) * 100:.2f}±{np.std(loso_acc) * 100:.2f}% "
          f"(随机 25%)", flush=True)

    # 全量预训练 → 存权重 (band_enc 为迁移核心)
    m = ChannelSharedDE().to(V5.DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
    for ep in range(EPOCHS_PRE):
        idx = np.random.permutation(len(Xt))
        for b in range(0, len(Xt), 256):
            bi = idx[b:b + 256]
            opt.zero_grad()
            loss = nn.functional.cross_entropy(
                m(Xt[bi].to(V5.DEVICE)), yt[bi].to(V5.DEVICE),
                label_smoothing=0.1)
            loss.backward(); opt.step()
    torch.save({"band_enc": m.band_enc.state_dict(),
                "loso_acc": float(np.mean(loso_acc))}, WEIGHTS_PATH)
    print(f"[v17 P] 权重已存 {WEIGHTS_PATH}", flush=True)


# =========================================================================
# T 阶段: SEED-IV LOSO 迁移
# =========================================================================
def stage_transfer(args):
    import sys
    # v10h 主文件在 DAME科研过程 (v13a 同款 sys.path 处理)
    sys.path.insert(0, r"C:\Users\LENOVO\Desktop\DAME科研过程")
    import eeg_v10h_dame_de as V10
    Xseq, lens, Xmean, y, subj, Xraw = V10.build_hometurf(args.subjects)
    # v10h 返回 tensor — 统一转 numpy (v13a 有前置处理, v17 没有)
    Xmean = Xmean.numpy() if torch.is_tensor(Xmean) else np.asarray(Xmean)
    y = y.numpy() if torch.is_tensor(y) else np.asarray(y)
    subj = subj.numpy() if torch.is_tensor(subj) else np.asarray(subj)
    print(f"[v17 T] hometurf: {len(Xmean)} 窗, {int(subj.max()) + 1} 被试",
          flush=True)
    pre = torch.load(WEIGHTS_PATH, map_location="cpu")

    out_path = os.path.join(V5.RESULTS_DIR,
                            f"eeg_{args.tag}_results.json")
    done = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}

    def save_fn(key, entry):
        done[key] = entry
        json.dump(done, open(out_path, "w", encoding="utf-8"), indent=2)

    Ns = int(subj.max().item()) + 1
    for arm in ("no-pre", "pre"):
        for s in range(Ns):
            key = f"v17_{arm}_s{s}_seed{args.seed}"
            if key in done:
                print(f"  [skip] {key} (done)", flush=True)
                continue
            torch.manual_seed(args.seed); np.random.seed(args.seed)
            tm = subj == s
            tr, te = ~tm, tm
            Dtr = torch.from_numpy(Xmean[tr]).float()
            Dte = torch.from_numpy(Xmean[te]).float()
            ytr = torch.from_numpy(y[tr]).long()
            yte = torch.from_numpy(y[te]).long()
            m = ChannelSharedDE().to(V5.DEVICE)
            if arm == "pre":
                m.band_enc.load_state_dict(pre["band_enc"])
            opt = torch.optim.AdamW(m.parameters(), lr=3e-4,
                                    weight_decay=1e-4)
            for ep in range(EPOCHS_TRANSFER):
                idx = np.random.permutation(len(Dtr))
                for b in range(0, len(Dtr), 256):
                    bi = idx[b:b + 256]
                    opt.zero_grad()
                    loss = nn.functional.cross_entropy(
                        m(Dtr[bi].to(V5.DEVICE)), ytr[bi].to(V5.DEVICE),
                        label_smoothing=0.1)
                    loss.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                acc = (m(Dte.to(V5.DEVICE)).argmax(1)
                       == yte.to(V5.DEVICE)).float().mean().item()
            save_fn(key, {"acc": acc})
            print(f"  [{s + 1}/{Ns}] {arm} acc={acc * 100:.2f}%", flush=True)
            torch.cuda.empty_cache()

    for arm in ("no-pre", "pre"):
        accs = [v["acc"] for k, v in done.items()
                if k.startswith(f"v17_{arm}_") and isinstance(v, dict)]
        if accs:
            print(f"[v17 T] {arm}: {np.mean(accs) * 100:.2f}±"
                  f"{np.std(accs) * 100:.2f}% (n={len(accs)})", flush=True)
    pre_accs = [v["acc"] for k, v in done.items()
                if k.startswith("v17_pre_") and isinstance(v, dict)]
    no_accs = [v["acc"] for k, v in done.items()
               if k.startswith("v17_no-pre_") and isinstance(v, dict)]
    if len(pre_accs) == len(no_accs) and pre_accs:
        d = np.mean(pre_accs) - np.mean(no_accs)
        print(f"[v17 T] Δ(pre−no-pre) = {d * 100:+.2f} 点 (P6 配对裁决)",
              flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=str, default="pretrain",
                    choices=["pretrain", "transfer"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", type=str, default="v17_deep_pretrain")
    args = ap.parse_args()
    if args.quick:
        args.subjects, args.tag = 2, args.tag + "_q"
    if args.stage == "pretrain":
        stage_pretrain(args)
    else:
        stage_transfer(args)


if __name__ == "__main__":
    main()
