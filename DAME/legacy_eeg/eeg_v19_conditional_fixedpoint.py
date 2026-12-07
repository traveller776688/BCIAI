#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DAME v19 — 保留不动点水循环的源域类条件对齐。

目标不是替换 DAME，而是在严格外层 LOSO 中修正它最明显的失配：Z* 同时
携带情绪与被试信息。模型完整保留 RegionCouplingV2 -> WaterCycleV2
(Z_init -> reflux -> Z*) -> MutualSocietyV3，只新增：

1. 官方通道级 DE 主路，避免“先平均电压、后算功率”的信息损失；
2. DAME 表示以小门控残差进入 DE 主路，固定点机制始终在计算图内；
3. 仅用源被试真标签做类条件对齐：
   - 同类别的被试质心收拢（conditional centroid alignment）；
   - 不同类别全局质心保持 margin，防止全体塌缩；
   - 标签条件域对抗，去除每一类内部的被试指纹。

不使用外层测试被试的标签、特征或伪标签参与训练。base/cca/ccda 三臂拥有
完全相同的模型与固定点路径，仅对齐损失不同，便于 P6 配对归因。

数据单位沿用 v13a/v13b 的 1080 个完整试次：官方 DE 试次均值 + 对齐到同
试次的首个 4 s 原始窗。逐被试无标签 z-score 属于既有传导式口径，不能与
严格 inductive 口径混写。
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import eeg_v5_coupling_experiment as V5


N_CLASSES = 4
D_MODEL = V5.D_MODEL
ALIGN_D = 32
DEFAULT_EPOCHS = 50
DEFAULT_PATIENCE = 10


class UnitSpectralLinear(nn.Module):
    """每次前向精确投影到谱范数 <= 1（K=32，SVD代价可忽略）。"""

    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim, dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        nn.init.orthogonal_(self.weight)

    def forward(self, x):
        sigma = torch.linalg.matrix_norm(self.weight, ord=2)
        weight = self.weight / sigma.clamp(min=1.0)
        return F.linear(x, weight, self.bias)


class DrivenContractiveWaterCycle(V5.WaterCycleV2):
    """更强但仍可证收缩的水循环。

    T(z; H) = anchor(H) + q * tanh(SN(W) z),  0 < q < 0.45.

    对固定输入 H，anchor 与 z 无关；谱归一化线性层和 tanh 均为
    1-Lipschitz，故 Lip_z(T) <= q < 0.45，仍有唯一 Banach 不动点。
    与旧实现相比：降水 A 真正进入 anchor；噪声只在蒸发初始化采一次；
    训练固定展开全部步，测试才允许在最少三步后提前收敛。
    """

    def __init__(self, D=D_MODEL, K=V5.K_LATENT, max_iter=5,
                 converge_thresh=0.9995):
        super().__init__(D=D, K=K, max_iter=max_iter,
                         converge_thresh=converge_thresh, use_reflux=True)
        self.anchor_proj = nn.Linear(D, K)
        self.reflux_net = nn.Sequential(UnitSpectralLinear(K), nn.Tanh())
        # 0.45*sigmoid(logit(2/3)) = 0.30；严格小于0.45。
        self.contract_logit = nn.Parameter(torch.tensor(math.log(2.0)))
        # 0.5*sigmoid(0) = 0.25，降水驱动力有界。
        self.drive_logit = nn.Parameter(torch.tensor(0.0))

    def forward(self, H_seq):
        R_pooled = H_seq.mean(dim=1)
        Z_init, mu, _, kl = self.evaporate(R_pooled)
        A, attn = self.precipitate(Z_init, H_seq)
        q = 0.45 * torch.sigmoid(self.contract_logit)
        drive = 0.5 * torch.sigmoid(self.drive_logit)
        anchor = mu + drive * torch.tanh(self.anchor_proj(A))

        Z_current = Z_init
        convergence = []
        for t in range(self.max_iter - 1):
            Z_new = anchor + q * self.reflux_net(Z_current)
            cos = F.cosine_similarity(Z_current, Z_new, dim=-1).mean()
            rel = ((Z_new - Z_current).norm(dim=1) /
                   (Z_current.norm(dim=1) + 1e-8)).mean()
            convergence.append(float(cos.detach()))
            Z_current = Z_new  # 收敛步本身必须成为输出，旧实现此处会丢一步。
            if (not self.training and t >= 2 and
                    cos > self.converge_thresh and rel < 1e-3):
                break
        reflux_mag = ((Z_current - Z_init).norm() /
                      (Z_init.norm() + 1e-8))
        kl_weight = torch.exp(self.log_kl_w)
        return (Z_current, A, kl, kl_weight, convergence, Z_init,
                reflux_mag)

    @property
    def contraction(self):
        return 0.45 * torch.sigmoid(self.contract_logit)

    @property
    def drive(self):
        return 0.5 * torch.sigmoid(self.drive_logit)


class ConditionalFixedPointDAME(nn.Module):
    """DE 主路 + 完整 DAME 固定点支路；条件对齐作用于融合表示。"""

    def __init__(self, n_source_domains: int, plv_adj=None,
                 society: str = "mutual", water_mode: str = "driven"):
        super().__init__()
        if n_source_domains < 2:
            raise ValueError("条件对齐至少需要两个源被试")
        self.dame = V5.DAME_Coupling(
            plv_adj=plv_adj, society=society, use_coupling=True,
            use_water=True, use_reflux=True, use_mutual=True,
            use_pred=False, aux_losses=True)
        if water_mode == "driven":
            self.dame.water = DrivenContractiveWaterCycle()
        elif water_mode != "legacy":
            raise ValueError(f"未知 water_mode: {water_mode}")
        self.water_mode = water_mode
        # 通道级 62*5 DE 保留空间信息；不做通道平均。
        self.de_encoder = nn.Sequential(
            nn.LayerNorm(310), nn.Linear(310, 256), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(256, D_MODEL), nn.LayerNorm(D_MODEL))
        self.dame_adapter = nn.Sequential(
            nn.LayerNorm(D_MODEL), nn.Linear(D_MODEL, D_MODEL), nn.GELU(),
            nn.LayerNorm(D_MODEL))
        # v19b: 避免低位 sigmoid 饱和。DAME 残差始终占 15%--45%，初始 30%；
        # 既不给随机支路接管主干，也不允许优化器把固定点退化成装饰件。
        self.gate_logit = nn.Parameter(torch.tensor(0.0))
        self.classifier = nn.Sequential(
            nn.LayerNorm(D_MODEL), nn.Linear(D_MODEL, 128), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(128, N_CLASSES))
        self.z_head = nn.Linear(V5.K_LATENT, N_CLASSES)
        # 对齐视图显式包含 Z*；因此条件对齐梯度必经固定点支路，而不是只在
        # DE 融合层外围“做样子”。
        # 两条路径分别对齐。旧版对 concat 后的自由投影做约束，投影层可以把
        # Z* 权重学到接近零，形式上“经过固定点”、实际上绕开固定点。
        self.align_de = nn.Sequential(
            nn.Linear(D_MODEL, 64), nn.GELU(), nn.Linear(64, ALIGN_D))
        self.align_z = nn.Sequential(
            nn.Linear(V5.K_LATENT, 64), nn.GELU(), nn.Linear(64, ALIGN_D))
        # 标签条件域判别器：每类一套共享输出空间，GRL 只反转编码器梯度。
        self.domain_head = nn.Sequential(
            nn.Linear(2 * ALIGN_D * N_CLASSES, 64), nn.GELU(),
            nn.Linear(64, n_source_domains))

    def set_epoch(self, epoch: int, total_epochs: int):
        self.dame.set_epoch(epoch, total_epochs)

    def forward(self, raw, de, grl_lambda: float = 0.0,
                labels=None):
        dout = self.dame(raw)
        h_de = self.de_encoder(de)
        gate = 0.15 + 0.30 * torch.sigmoid(self.gate_logit)
        fused = h_de + gate * self.dame_adapter(dout["f"])
        logits = self.classifier(fused)
        direct_de = F.normalize(h_de, dim=1)
        direct_z = F.normalize(dout["Z_star"], dim=1)
        u_de = F.normalize(self.align_de(h_de), dim=1)
        u_z = F.normalize(self.align_z(dout["Z_star"]), dim=1)
        # 域判别器同时看到两路，且两路各自有直接质心约束。
        u = F.normalize(torch.cat([u_de, u_z], dim=1), dim=1)
        dom_logits = None
        if labels is not None:
            onehot = F.one_hot(labels, N_CLASSES).to(u.dtype)
            conditioned = (u.unsqueeze(2) * onehot.unsqueeze(1)).flatten(1)
            dom_logits = self.domain_head(
                V5.GradReverse.apply(conditioned, float(grl_lambda)))
        return {
            "logits": logits, "z_logits": self.z_head(dout["Z_star"]),
            "align": u, "align_de": direct_de, "align_z": direct_z,
            "domain_logits": dom_logits, "fused": fused, "gate": gate,
            "fixedpoint": dout,
        }


def conditional_centroid_loss(u, labels, domains):
    """同类跨域质心方差；只统计批内至少出现两个域的类别。"""
    losses = []
    for c in torch.unique(labels):
        cm = labels == c
        cents = []
        for d in torch.unique(domains[cm]):
            m = cm & (domains == d)
            if m.any():
                cents.append(u[m].mean(0))
        if len(cents) >= 2:
            z = torch.stack(cents)
            losses.append(((z - z.mean(0, keepdim=True)) ** 2).sum(1).mean())
    return torch.stack(losses).mean() if losses else u.sum() * 0.0


def class_separation_loss(u, labels, margin=0.25):
    """防塌缩项：不同情绪质心的余弦相似度不得高于 margin。"""
    cents = []
    for c in range(N_CLASSES):
        m = labels == c
        if m.any():
            cents.append(F.normalize(u[m].mean(0), dim=0))
    if len(cents) < 2:
        return u.sum() * 0.0
    z = torch.stack(cents)
    sim = z @ z.T
    off = sim[~torch.eye(len(z), device=z.device, dtype=torch.bool)]
    return F.relu(off - margin).mean()


def cross_domain_supcon_loss(u, labels, domains, temperature=0.10):
    """跨域监督对比：正对必须同类异被试，所有异类样本作为负对。

    与可学习投影后的质心方差不同，该目标直接作用于编码表示；全体塌缩时
    正负样本无法区分，损失不会得到虚假的低值。
    """
    u = F.normalize(u, dim=1)
    logits = (u @ u.T) / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    eye = torch.eye(len(u), device=u.device, dtype=torch.bool)
    valid_pair = ~eye
    positive = ((labels[:, None] == labels[None, :]) &
                (domains[:, None] != domains[None, :]) & valid_pair)
    log_denom = torch.logsumexp(logits.masked_fill(~valid_pair, -torch.inf),
                                dim=1)
    log_prob = logits - log_denom[:, None]
    n_pos = positive.sum(1)
    valid_anchor = n_pos > 0
    per_anchor = -(log_prob.masked_fill(~positive, 0.0).sum(1) /
                   n_pos.clamp_min(1))
    return per_anchor[valid_anchor].mean() if valid_anchor.any() \
        else u.sum() * 0.0


def domain_class_balanced_batches(labels, domains, samples_per_cell=2):
    """每批覆盖全部可用的 domain×class 单元，降低条件质心的抽样噪声。

    小单元循环重采样；每个 epoch 的批次数由最大单元决定，因此每个样本仍有
    机会被看到，同时每个条件质心都有相同的域支持。
    """
    cells = []
    for d in torch.unique(domains):
        for c in range(N_CLASSES):
            idx = torch.where((domains == d) & (labels == c))[0]
            if len(idx):
                cells.append(idx)
    if not cells:
        return [torch.randperm(len(labels))]
    n_batches = max(1, max(math.ceil(len(idx) / samples_per_cell)
                           for idx in cells))
    streams = []
    need = n_batches * samples_per_cell
    for idx in cells:
        chunks = []
        while sum(len(x) for x in chunks) < need:
            chunks.append(idx[torch.randperm(len(idx))])
        streams.append(torch.cat(chunks)[:need])
    batches = []
    for b in range(n_batches):
        batch = torch.cat([s[b * samples_per_cell:(b + 1) * samples_per_cell]
                           for s in streams])
        batches.append(batch[torch.randperm(len(batch))])
    return batches


def balanced_accuracy(y_true, y_pred):
    recalls = []
    for c in range(N_CLASSES):
        m = y_true == c
        if np.any(m):
            recalls.append(float(np.mean(y_pred[m] == c)))
    return float(np.mean(recalls)) if recalls else float("nan")


def macro_f1(y_true, y_pred):
    scores = []
    for c in range(N_CLASSES):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        scores.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(scores))


def stratified_source_sample(indices, subj, y, max_per_cell=3, seed=0):
    """为 PLV 邻接按源被试×类别均匀取样，避免只取首个被试前256窗。"""
    rng = np.random.default_rng(seed)
    picked = []
    for s in np.unique(subj[indices]):
        for c in range(N_CLASSES):
            pool = indices[(subj[indices] == s) & (y[indices] == c)]
            if len(pool):
                picked.extend(rng.choice(
                    pool, size=min(max_per_cell, len(pool)), replace=False).tolist())
    rng.shuffle(picked)
    return np.asarray(picked, dtype=np.int64)


def load_official_de_trial(n_subjects):
    """无 sklearn 依赖地加载官方 DE，并保留 (subject, session, trial)。"""
    cache = os.path.join(
        V5.RESULTS_DIR, f"de_cache_v8b_{n_subjects}_sess_trial.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["X"], d["y"], d["subj"], d["sess"], d["trial"]

    from scipy.io import loadmat
    feat_dir = os.path.join(V5.BASE_DIR, "SEED_IV", "eeg_feature_smooth")
    subjects = sorted({int(f.split("_")[0])
                       for sess in (1, 2, 3)
                       for f in os.listdir(os.path.join(feat_dir, str(sess)))
                       if f.endswith(".mat")})[:n_subjects]
    xs, ys, ss, sessions, trials = [], [], [], [], []
    for sid in subjects:
        for sess in (1, 2, 3):
            folder = os.path.join(feat_dir, str(sess))
            fname = next((f for f in os.listdir(folder)
                          if f.startswith(f"{sid}_") and f.endswith(".mat")), None)
            if fname is None:
                continue
            data = loadmat(os.path.join(folder, fname))
            for t in range(24):
                var = next((k for k in data if not k.startswith("__") and
                            k.endswith(f"de_movingAve{t + 1}")), None)
                if var is None:
                    continue
                feat = data[var].transpose(1, 0, 2).reshape(-1, 310)
                w = len(feat)
                xs.append(feat)
                ys.extend([V5.SESSION_LABELS[sess][t]] * w)
                ss.extend([sid - 1] * w)
                sessions.extend([sess] * w)
                trials.extend([(sess - 1) * 24 + t] * w)
    X = np.concatenate(xs).astype(np.float32)
    arrays = (X, np.asarray(ys, np.int64), np.asarray(ss, np.int64),
              np.asarray(sessions, np.int64), np.asarray(trials, np.int64))
    np.savez(cache, X=arrays[0], y=arrays[1], subj=arrays[2],
             sess=arrays[3], trial=arrays[4])
    return arrays


def build_trial_data(n_subjects):
    """构造官方 DE 试次均值，并按试次键对齐原始 4 s 窗。"""
    trial_cache = os.path.join(
        V5.RESULTS_DIR, f"v19_trial_cache_{n_subjects}.pt")
    if os.path.exists(trial_cache):
        cached = torch.load(trial_cache, map_location="cpu", weights_only=False)
        print(f"[v19-data] trial cache hit: {len(cached[2])} trials",
              flush=True)
        return cached
    X, y_win, subj_win, sess_win, trial_win = load_official_de_trial(n_subjects)
    X = X.astype(np.float64, copy=True)
    for s in np.unique(subj_win):
        m = subj_win == s
        X[m] = (X[m] - X[m].mean(0)) / (X[m].std(0) + 1e-8)

    keys = np.unique(np.stack([subj_win, sess_win, trial_win], 1), axis=0)
    de_mean, ys, subjects, trials = [], [], [], []
    for s, sess, trial in keys:
        m = ((subj_win == s) & (sess_win == sess) &
             (trial_win == trial))
        de_mean.append(X[m].mean(0).astype(np.float32))
        ys.append(int(y_win[m][0])); subjects.append(int(s)); trials.append(int(trial))

    Xraw_win, _, _, _, wid = V5.load_raw_with_pairs(n_subjects=n_subjects)
    raw_keys = (wid[:, 0].long() * 100 + (wid[:, 1].long() - 1) * 24 +
                wid[:, 2].long()).numpy()
    first = {}
    for i, key in enumerate(raw_keys):
        first.setdefault(int(key), i)
    raw_trial = torch.zeros(len(keys), 62, V5.WINDOW_SAMPLES)
    for i, (s, _sess, trial) in enumerate(keys):
        key = int(s * 100 + trial)
        if key not in first:
            raise RuntimeError(f"raw/DE 试次对齐失败: {key}")
        raw_trial[i] = Xraw_win[first[key]]
    print(f"[v19-data] {len(keys)} trials | classes="
          f"{dict(zip(*np.unique(ys, return_counts=True)))}", flush=True)
    result = (torch.from_numpy(np.stack(de_mean)), raw_trial,
              np.asarray(ys), np.asarray(subjects), np.asarray(trials))
    torch.save(result, trial_cache)
    return result


@torch.no_grad()
def predict(model, raw, de, bs=128):
    model.eval()
    probs = []
    fp_mag, fp_cos = [], []
    for i in range(0, len(de), bs):
        out = model(raw[i:i + bs].to(V5.DEVICE),
                    de[i:i + bs].to(V5.DEVICE))
        probs.append(F.softmax(out["logits"], -1).cpu())
        fp = out["fixedpoint"]
        fp_mag.append(float(fp["reflux_mag"].detach().cpu()))
        if fp["convergence"]:
            fp_cos.extend(float(x) for x in fp["convergence"])
    return (torch.cat(probs).numpy(), float(np.mean(fp_mag)),
            float(np.mean(fp_cos)) if fp_cos else float("nan"))


def train_fold(model, raw_tr, de_tr, y_tr, domain_tr,
               raw_val, de_val, y_val, arm, epochs, patience, seed):
    cfg = {
        # cent, sep, cross-domain SupCon, conditional adversary
        "base": (0.0, 0.0, 0.0, 0.0),
        "cca": (0.10, 0.0, 0.20, 0.0),
        "ccda": (0.10, 0.0, 0.20, 0.10),
    }
    lam_cent, lam_sep, lam_supcon, lam_adv = cfg[arm]
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_score, best_state, bad = -float("inf"), None, 0
    last_audit = {}
    for ep in range(epochs):
        model.train()
        model.set_epoch(ep, epochs)
        # 对齐从 0 平滑升温，避免随机初始质心主导分类器。
        warm = min(1.0, (ep + 1) / max(1, int(epochs * 0.3)))
        grl = warm * (2.0 / (1.0 + math.exp(-10.0 * ep /
                                             max(epochs - 1, 1))) - 1.0)
        batches = domain_class_balanced_batches(y_tr, domain_tr, 2)
        epoch_audit = defaultdict(float)
        for bi in batches:
            rb = raw_tr[bi].to(V5.DEVICE)
            db = de_tr[bi].to(V5.DEVICE)
            yb = y_tr[bi].to(V5.DEVICE)
            sb = domain_tr[bi].to(V5.DEVICE)
            out = model(rb, db, grl_lambda=grl, labels=yb)
            main_ce = F.cross_entropy(out["logits"], yb,
                                      label_smoothing=0.05)
            z_ce = F.cross_entropy(out["z_logits"], yb)
            loss = main_ce
            # Z* 直监确保固定点支路不是可被 gate 绕开的装饰支路。
            loss = loss + 0.25 * z_ce
            # 保留原水循环/社会正则，但不重复其旧分类头 CE。
            fp = out["fixedpoint"]
            loss = loss + V5.KL_W * min(1.0, (ep + 1) /
                                        V5.KL_WARMUP_EPOCHS) * fp["kl_loss"]
            if model.water_mode == "driven":
                # 只规定“有效但不过激”的运动带，不规定方向；方向仍由情绪
                # 监督与条件对齐决定。
                mag = fp["reflux_mag"]
                # SupCon 会显著拉动 Z*；提高带约束权重，允许强运动但不允许
                # 通过远离初始化来取巧。Banach 收缩常数约束本身保持不变。
                loss = loss + 0.02 * (F.relu(0.05 - mag) +
                                      F.relu(mag - 0.50))
            if model.dame.use_mutual:
                loss = loss + V5.ORTHO_W * model.dame.mutual.ortho_loss()
                loss = loss + V5.MUTUAL_W * model.dame.mutual.mutual_loss()
                loss = loss + V5.SPEC_W * model.dame.mutual.specialization_loss(
                    fp["gates"])
            cent = loss.new_zeros(())
            sep = loss.new_zeros(())
            supcon = loss.new_zeros(())
            adv = loss.new_zeros(())
            if lam_cent:
                # 对 DE 与固定点 Z* 分别施加约束，任一路都不能被投影层绕过。
                cent = 0.5 * (conditional_centroid_loss(
                    out["align_de"], yb, sb) + conditional_centroid_loss(
                    out["align_z"], yb, sb))
                sep = 0.5 * (class_separation_loss(out["align_de"], yb) +
                             class_separation_loss(out["align_z"], yb))
                loss = loss + warm * lam_cent * cent
                loss = loss + warm * lam_sep * sep
                supcon = 0.5 * (cross_domain_supcon_loss(
                    out["align_de"], yb, sb) + cross_domain_supcon_loss(
                    out["align_z"], yb, sb))
                loss = loss + warm * lam_supcon * supcon
            if lam_adv:
                adv = F.cross_entropy(out["domain_logits"], sb)
                loss = loss + warm * lam_adv * adv
            opt.zero_grad()
            loss.backward()
            epoch_audit["main_ce"] += float(main_ce.detach())
            epoch_audit["z_ce"] += float(z_ce.detach())
            epoch_audit["centroid"] += float(cent.detach())
            epoch_audit["separation"] += float(sep.detach())
            epoch_audit["cross_domain_supcon"] += float(supcon.detach())
            epoch_audit["domain_ce"] += float(adv.detach())
            epoch_audit["gate_grad"] += abs(float(
                model.gate_logit.grad.detach())) if model.gate_logit.grad is not None else 0.0
            water_grads = [p.grad.detach().norm() for p in model.dame.water.parameters()
                           if p.grad is not None]
            epoch_audit["water_grad"] += float(torch.stack(water_grads).norm()) \
                if water_grads else 0.0
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        last_audit = {k: v / len(batches) for k, v in epoch_audit.items()}
        sched.step()

        p, _, _ = predict(model, raw_val, de_val)
        score = balanced_accuracy(y_val.numpy(), p.argmax(1))
        if score > best_score + 1e-5:
            best_score, bad = score, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break
    # 无论是否触发 patience，都恢复源验证最优点。
    if best_state is not None:
        model.load_state_dict(best_state)
    return best_score, ep + 1, last_audit


def run(args):
    V5.SOCIETY = args.society
    Xde, Xraw, y, subj, trial = build_trial_data(args.subjects)
    Xde = Xde.float()
    Xraw = Xraw.float()
    y_t = torch.from_numpy(y).long()
    out_path = os.path.join(V5.RESULTS_DIR, f"eeg_{args.tag}_results.json")
    done = json.load(open(out_path, encoding="utf-8")) \
        if os.path.exists(out_path) else {}

    outer_subjects = list(range(int(subj.max()) + 1))
    if args.folds:
        outer_subjects = outer_subjects[:args.folds]
    arms = [x.strip() for x in args.arms.split(",")]
    for arm in arms:
        if arm not in ("base", "cca", "ccda"):
            raise ValueError(f"未知 arm: {arm}")

    for seed in args.seeds:
        for test_s in outer_subjects:
            source_subjects = [int(s) for s in np.unique(subj) if s != test_s]
            val_s = source_subjects[seed % len(source_subjects)]
            tr = np.where((subj != test_s) & (subj != val_s))[0]
            va = np.where(subj == val_s)[0]
            te = np.where(subj == test_s)[0]
            source_ids = sorted(np.unique(subj[tr]).tolist())
            remap = {int(s): i for i, s in enumerate(source_ids)}
            domain_tr = torch.tensor([remap[int(s)] for s in subj[tr]],
                                     dtype=torch.long)
            adj_idx = stratified_source_sample(
                tr, subj, y, max_per_cell=args.adj_per_cell, seed=seed + test_s)
            plv_adj = V5.compute_plv_adjacency(
                V5.REGION_GROUPS, Xraw[torch.from_numpy(adj_idx)],
                max_win=len(adj_idx))

            for arm in arms:
                key = (f"v19_{arm}_s{test_s}_seed{seed}_"
                       f"{args.society}_{args.water}")
                if key in done:
                    print(f"  [skip] {key}", flush=True)
                    continue
                torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
                model = ConditionalFixedPointDAME(
                    len(source_ids), plv_adj=plv_adj,
                    society=args.society,
                    water_mode=args.water).to(V5.DEVICE)
                t0 = time.time()
                best, n_ep, audit = train_fold(
                    model, Xraw[tr], Xde[tr], y_t[tr], domain_tr,
                    Xraw[va], Xde[va], y_t[va], arm,
                    args.epochs, args.patience, seed)
                prob, fp_mag, fp_cos = predict(model, Xraw[te], Xde[te])
                pred = prob.argmax(1)
                entry = {
                    "acc": float(np.mean(pred == y[te])),
                    "balanced_acc": balanced_accuracy(y[te], pred),
                    "macro_f1": macro_f1(y[te], pred),
                    "best_source_val_bal_acc": float(best),
                    "epochs_ran": int(n_ep),
                    "gate": float((0.15 + 0.30 * torch.sigmoid(
                        model.gate_logit)).detach().cpu()),
                    "reflux_mag": fp_mag,
                    "fixedpoint_cos": fp_cos,
                    "water_mode": args.water,
                    "test_subject": int(test_s), "val_subject": int(val_s),
                    "alignment_revision": "direct_dual_balanced_v19b",
                    "train_audit_last_epoch": audit,
                }
                if args.water == "driven":
                    entry["contraction_q"] = float(
                        model.dame.water.contraction.detach().cpu())
                    entry["precipitation_drive"] = float(
                        model.dame.water.drive.detach().cpu())
                done[key] = entry
                with open(out_path, "w", encoding="utf-8") as fh:
                    json.dump(done, fh, ensure_ascii=False, indent=2)
                print(f"  [{key}] acc={entry['acc']*100:.2f}% "
                      f"bacc={entry['balanced_acc']*100:.2f}% "
                      f"F1={entry['macro_f1']*100:.2f}% gate={entry['gate']:.3f} "
                      f"reflux={fp_mag:.4f} cos={fp_cos:.4f} ep={n_ep} "
                      f"({time.time()-t0:.0f}s)", flush=True)
                del model
                torch.cuda.empty_cache()

    print("\nV19 CONDITIONAL FIXED-POINT SUMMARY", flush=True)
    for arm in arms:
        rows = [v for k, v in done.items()
                if k.startswith(f"v19_{arm}_") and
                k.endswith(f"_{args.society}_{args.water}")]
        if rows:
            for metric in ("acc", "balanced_acc", "macro_f1"):
                a = np.asarray([r[metric] for r in rows]) * 100
                print(f"  {arm:<5} {metric:<12} {a.mean():.2f}±"
                      f"{a.std(ddof=1) if len(a)>1 else 0:.2f} (n={len(a)})",
                      flush=True)


def self_test():
    # 相同的类条件域质心 -> 0；引入域偏移 -> 正值。
    u0 = F.normalize(torch.tensor([
        [1., 0.], [1., 0.], [0., 1.], [0., 1.]]), dim=1)
    y = torch.tensor([0, 0, 1, 1])
    d = torch.tensor([0, 1, 0, 1])
    assert conditional_centroid_loss(u0, y, d).item() < 1e-7
    u1 = F.normalize(torch.tensor([
        [1., 0.], [0., 1.], [0., 1.], [-1., 0.]]), dim=1)
    assert conditional_centroid_loss(u1, y, d).item() > 0.1
    assert class_separation_loss(u0, y).item() == 0.0
    collapsed = F.normalize(torch.ones(4, 2), dim=1)
    assert class_separation_loss(collapsed, y).item() > 0.5
    # 跨域 SupCon 对类别可分表征的损失应显著小于全塌缩表征。
    separated = F.normalize(torch.tensor([
        [1., 0.], [1., 0.], [0., 1.], [0., 1.]]), dim=1)
    assert cross_domain_supcon_loss(separated, y, d) < \
        cross_domain_supcon_loss(collapsed, y, d)
    by = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])
    bd = torch.tensor([0, 0, 1, 1, 0, 0, 1, 1])
    for batch in domain_class_balanced_batches(by, bd, 2):
        assert len(torch.unique(bd[batch])) == 2
        assert len(torch.unique(by[batch])) == 2
    yt = np.array([0, 0, 1, 1]); yp = np.array([0, 1, 1, 1])
    assert abs(balanced_accuracy(yt, yp) - 0.75) < 1e-8
    water = DrivenContractiveWaterCycle(D=16, K=8).eval()
    with torch.no_grad():
        out = water(torch.randn(6, 5, 16))
        assert out[0].shape == (6, 8)
        assert len(out[4]) >= 3
        assert 0.0 < float(water.contraction) < 0.45
        assert 0.0 < float(water.drive) < 0.5
        # 数值检查 z 依赖项的 Lipschitz 比不超过硬上界（留少量浮点裕量）。
        z1, z2 = torch.randn(32, 8), torch.randn(32, 8)
        ratio = ((water.contraction * (water.reflux_net(z1) -
                  water.reflux_net(z2))).norm(dim=1) /
                 ((z1 - z2).norm(dim=1) + 1e-8)).max()
        assert float(ratio) < 0.451
    print("v19 self-test: PASS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--folds", type=int, default=0,
                    help="只跑前 N 个外层折；0=全部")
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--arms", default="base,cca,ccda")
    ap.add_argument("--society", choices=["mutual", "personality"],
                    default="mutual")
    ap.add_argument("--water", choices=["legacy", "driven"],
                    default="driven",
                    help="legacy=原 WaterCycleV2；driven=受降水驱动的强收缩不动点")
    ap.add_argument("--adj-per-cell", type=int, default=3)
    ap.add_argument("--tag", default="v19_conditional_fixedpoint")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test(); return
    if args.quick:
        args.subjects, args.folds, args.epochs, args.patience = 4, 2, 2, 2
        args.tag += "_q"
    run(args)


if __name__ == "__main__":
    main()
