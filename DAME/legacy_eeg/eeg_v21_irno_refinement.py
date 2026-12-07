#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DAME v21 — IRNO 式残差预测 + 轨迹控制 (第六代 v19 迭代机制的结构升级).

参考: Liu et al., "Iterative Refinement Neural Operators are Learned
Fixed-Point Solvers: A Principled Approach to Spectral Bias Mitigation"
(ICML 2026 Spotlight, arXiv:2605.24041)。

IRNO 机制 → DAME 水循环不动点迭代的映射
--------------------------------------
IRNO 核心          h_{k+1} = h_k + α·Φ_θ(x, h_k)   (共享权重残差模块, 收缩映射)
v21 水循环         Z_{t+1} = Z_t + α·(Ψ(Z_t) − Z_t),
                   Ψ(Z) = anchor + q·tanh(SN(W)Z)   (与 v19 相同的目标算子)

1. 残差预测: Φ(Z) := Ψ(Z) − Z 显式预测"离不动点还差多少", 收敛时 Φ→0,
   与 IRNO 的逐迭代空间残差 ‖h_ℓ − y‖² 同构; 每步残差落盘作收敛监视器。
2. 轨迹控制 (四处, 均不改变不动点解 Z* = Ψ(Z*)):
   (a) 步长 α∈(0,1) 可学习, 收缩常数 (1−α)+α·q < 1 保持唯一 Banach 不动点;
       α 只改轨迹不改解 (IRNO 定理语义); α≡1 时残差形式逐点退化为 v19 更新。
   (b) 渐进谱监督: 共享 z_head 沿轨迹各步直监, 权重随步数线性增大
       (IRNO progressive spectral loss 的离散对应)。
   (c) 截断偏差控制: ‖Z_T − Ψ(Z_T)‖² 终态自洽惩罚, Ψ 侧 detach
       (IRNO bias-controlled error floor; 轨迹落地时自动归零)。
   (d) 测试期外推诊断: 收敛后继续迭代 4 步记录残差衰减
       (IRNO extrapolation beyond training iterations)。

协议与 v19 逐字一致 (同折同种子, 可与 v19/v20 结果 json 跨文件配对):
官方 DE 试次均值 + 同试次首个 4s 原始窗, 1080 试次, 外层 LOSO 15 折,
逐被试无标签 z 传导式, 零测试分布, 种子 42 (全量 42/123/789), P6 配对 Δ。

臂 (同预算消融: z 直监总权重恒为 0.25, 仅监督分布不同; 自洽惩罚除外):
  base      = v19 架构逐字复现 (driven 水循环原类, α≡1, 只监督终态 Z*)
  irno-res  = 残差预测 (可学习 α, 11 步展开) + 终态直监           [残差单项]
  irno-traj = α≡1 冻结 (与 driven 数学恒等, 仅补轨迹暂存)
              + 渐进轨迹直监 + 截断自洽惩罚                       [轨迹单项]
  irno      = 残差预测 + 轨迹控制                                 [全机制]

诚实预期: 残差形式只改轨迹不改不动点解, 全部新损失都在 0.25 z-直监预算内
(自洽惩罚除外), 故机制增益预期 NEUTRAL 到小幅正; 判据同 v19 主表
(base 48.73±10.08 / DANN-DE 48.06) 口径。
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

import eeg_v19_conditional_fixedpoint as V19

V5 = V19.V5

N_CLASSES = V19.N_CLASSES
D_MODEL = V19.D_MODEL
K_LATENT = V5.K_LATENT
Z_SUP_W = 0.25            # z 直监总权重 (与 v19 的 0.25*z_ce 同预算)
CONS_W = 5.0              # 截断自洽惩罚权重 (起始值, 由 audit["cons"] 看 engage)
IRNO_MAX_ITER = 12        # 11 步更新: 0.65^11 ≈ 0.0081 ≈ v19 终态收缩 0.30^4
DEFAULT_EPOCHS = V19.DEFAULT_EPOCHS
DEFAULT_PATIENCE = V19.DEFAULT_PATIENCE

ARM_WATER = {"base": "driven", "irno-res": "irno",
             "irno-traj": "irno-frozen", "irno": "irno"}
ARM_CFG = {"base": (False, 0.0), "irno-res": (False, 0.0),
           "irno-traj": (True, CONS_W), "irno": (True, CONS_W)}


class IrnoResidualWaterCycle(V19.DrivenContractiveWaterCycle):
    """IRNO 式残差预测水循环。

    更新: Z_{t+1} = Z_t + α·(Ψ(Z_t) − Z_t),  Ψ(Z) = anchor + q·tanh(SN(W)Z).
    收缩: Lip(Z + α(Ψ−Z)) <= (1−α) + α·q < 1  (q<0.45, α∈(0,1]),
    唯一 Banach 不动点保留; 不动点与 α 无关 → 轨迹控制不改解。
    """

    def __init__(self, D=D_MODEL, K=K_LATENT, max_iter=IRNO_MAX_ITER,
                 converge_thresh=0.9995, learnable_alpha=True):
        super().__init__(D=D, K=K, max_iter=max_iter,
                         converge_thresh=converge_thresh)
        # α=0.5 起步: 每步半步修正, 轨迹可观测 (IRNO 从粗初始化逐级精修);
        # α→1 时残差形式逐点退化为 v19 更新 (self_test 验证恒等)。
        self.alpha_logit = (nn.Parameter(torch.tensor(0.0))
                            if learnable_alpha else None)
        self._anchor = None
        self.last_traj = None        # [Z_init, Z_1, ..., Z_T] (live, 供轨迹直监)
        self.residuals = None        # 每步空间残差 RMSE ‖Φ(Z_t)‖ (IRNO 诊断)
        self.extra_residuals = None  # 测试期外推诊断 (收敛后再走 4 步)
        self._psi_target = None      # 终态一步预测 Ψ(Z_T) (自洽惩罚目标)

    def alpha(self):
        return (torch.sigmoid(self.alpha_logit)
                if self.alpha_logit is not None else 1.0)

    def psi(self, Z):
        """目标算子 Ψ(Z) = anchor + q·tanh(SN(W)Z) (强收缩, Lip=q<0.45)。"""
        return self._anchor + self.contraction * self.reflux_net(Z)

    def residual_step(self, Z):
        """IRNO 残差修正: Z + α·Φ(Z), Φ(Z) = Ψ(Z) − Z 为预测的残差。"""
        a = self.alpha()
        return Z + a * (self.psi(Z) - Z)

    @property
    def effective_contraction(self):
        a, q = self.alpha(), self.contraction
        return (1.0 - a) + a * q

    def forward(self, H_seq):
        R_pooled = H_seq.mean(dim=1)
        Z_init, mu, _, kl = self.evaporate(R_pooled)
        A, attn = self.precipitate(Z_init, H_seq)
        drive = 0.5 * torch.sigmoid(self.drive_logit)
        self._anchor = mu + drive * torch.tanh(self.anchor_proj(A))

        Z = Z_init
        traj, resids, convergence = [Z_init], [], []
        for t in range(self.max_iter - 1):
            phi = self.psi(Z) - Z                      # 预测残差 (live)
            Z_new = Z + self.alpha() * phi
            resids.append(float(phi.pow(2).mean().sqrt().detach()))
            cos = F.cosine_similarity(Z, Z_new, dim=-1).mean()
            rel = ((Z_new - Z).norm(dim=1) /
                   (Z.norm(dim=1) + 1e-8)).mean()
            convergence.append(float(cos.detach()))
            traj.append(Z_new)
            Z = Z_new
            # 小步长下 cos 判据先行满足 (相邻态几乎共线), 残差相对量才是真
            # 收敛判据; α≡1 时双条件与 v19 driven 逐字一致。
            if (not self.training and t >= 2 and
                    cos > self.converge_thresh and rel < 1e-3):
                break
        if not self.training:
            # 外推诊断: 收敛后继续迭代, 残差应持续衰减 (IRNO extrapolation)。
            Zx, extra = Z, []
            for _ in range(4):
                phi_x = self.psi(Zx) - Zx
                Zx = Zx + self.alpha() * phi_x
                extra.append(float(phi_x.pow(2).mean().sqrt().detach()))
            self.extra_residuals = extra
        self._psi_target = self.psi(Z)                # 终态一步预测 (live)
        self.last_traj = traj
        self.residuals = resids
        reflux_mag = ((Z - Z_init).norm() /
                      (Z_init.norm() + 1e-8))
        kl_weight = torch.exp(self.log_kl_w)
        return (Z, A, kl, kl_weight, convergence, Z_init, reflux_mag)


class IrnoRefinementDAME(V19.ConditionalFixedPointDAME):
    """v21: v19 架构 + IRNO 式水循环 (残差预测 + 轨迹控制)。

    water_mode: "driven" = v19 原类逐字 (base 臂);
                "irno" = 可学习 α 残差水循环 (11 步);
                "irno-frozen" = α≡1 冻结残差形式, 5 步 — 与 driven 数学
                恒等, 仅补轨迹暂存 (irno-traj 臂的干净对照)。
    """

    def __init__(self, n_source_domains, plv_adj=None, society="mutual",
                 water_mode="driven"):
        super().__init__(n_source_domains, plv_adj=plv_adj, society=society,
                         water_mode="driven")
        if water_mode == "irno":
            self.dame.water = IrnoResidualWaterCycle()
        elif water_mode == "irno-frozen":
            self.dame.water = IrnoResidualWaterCycle(max_iter=5,
                                                     learnable_alpha=False)
        elif water_mode != "driven":
            raise ValueError(f"未知 water_mode: {water_mode}")
        self.water_mode = water_mode


def trajectory_supervision(z_traj, z_head, y):
    """渐进谱监督: 共享分类头沿轨迹各步直监, 权重随步数线性增大
    (IRNO progressive spectral loss 的离散对应)。权重和为 1, 终态最大。"""
    t = torch.arange(1, len(z_traj) + 1, dtype=torch.float32,
                     device=z_traj[0].device)
    ws = t / t.sum()
    loss = z_traj[0].sum() * 0.0
    for w, z in zip(ws, z_traj):
        loss = loss + w * F.cross_entropy(z_head(z), y)
    return loss


def terminal_consistency_loss(water):
    """截断偏差控制: ‖Z_T − Ψ(Z_T)‖², Ψ 侧 detach (IRNO 的 bias-controlled
    error floor 对应; 轨迹落地时自动归零, 只在欠收敛时咬合)。"""
    return (water.last_traj[-1] - water._psi_target.detach()).pow(2).mean()


@torch.no_grad()
def predict(model, raw, de, bs=128):
    model.eval()
    probs = []
    fp_mag, fp_cos = [], []
    resid_lists, extra = [], []
    for i in range(0, len(de), bs):
        out = model(raw[i:i + bs].to(V5.DEVICE),
                    de[i:i + bs].to(V5.DEVICE))
        probs.append(F.softmax(out["logits"], -1).cpu())
        fp = out["fixedpoint"]
        fp_mag.append(float(fp["reflux_mag"].detach().cpu()))
        if fp["convergence"]:
            fp_cos.extend(float(x) for x in fp["convergence"])
        water = model.dame.water
        if getattr(water, "residuals", None):
            resid_lists.append(list(water.residuals))
        if getattr(water, "extra_residuals", None):
            extra.extend(list(water.extra_residuals))
    step_means = None
    if resid_lists and all(len(r) == len(resid_lists[0])
                           for r in resid_lists):
        step_means = np.mean(resid_lists, axis=0).tolist()
    diag = {
        "terminal_residual": (float(np.mean([r[-1] for r in resid_lists]))
                              if resid_lists else float("nan")),
        "extra_iter_residual": (float(np.mean(extra))
                                if extra else float("nan")),
        "residual_step_means": step_means,
    }
    return (torch.cat(probs).numpy(), float(np.mean(fp_mag)),
            float(np.mean(fp_cos)) if fp_cos else float("nan"), diag)


def train_fold(model, raw_tr, de_tr, y_tr, domain_tr,
               raw_val, de_val, y_val, arm, epochs, patience, seed):
    use_traj, cons_w = ARM_CFG[arm]
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_score, best_state, bad = -float("inf"), None, 0
    last_audit = {}
    for ep in range(epochs):
        model.train()
        model.set_epoch(ep, epochs)
        warm = min(1.0, (ep + 1) / max(1, int(epochs * 0.3)))
        grl = warm * (2.0 / (1.0 + math.exp(-10.0 * ep /
                                             max(epochs - 1, 1))) - 1.0)
        batches = V19.domain_class_balanced_batches(y_tr, domain_tr, 2)
        epoch_audit = defaultdict(float)
        for bi in batches:
            rb = raw_tr[bi].to(V5.DEVICE)
            db = de_tr[bi].to(V5.DEVICE)
            yb = y_tr[bi].to(V5.DEVICE)
            sb = domain_tr[bi].to(V5.DEVICE)
            out = model(rb, db, grl_lambda=grl, labels=yb)
            main_ce = F.cross_entropy(out["logits"], yb,
                                      label_smoothing=0.05)
            loss = main_ce
            water = model.dame.water
            if use_traj and water.last_traj is not None:
                # 同 0.25 预算沿轨迹重分配 (渐进权重), 终态仍占最大份额。
                z_sup = trajectory_supervision(
                    water.last_traj, model.z_head, yb)
            else:
                z_sup = F.cross_entropy(out["z_logits"], yb)
            loss = loss + Z_SUP_W * z_sup
            fp = out["fixedpoint"]
            loss = loss + V5.KL_W * min(1.0, (ep + 1) /
                                        V5.KL_WARMUP_EPOCHS) * fp["kl_loss"]
            # 运动带: 有效但不过激的轨迹 (与 v19 逐字相同; α 过小时 reflux
            # 幅度被压进带下界, 该损失自然推回 α)。
            mag = fp["reflux_mag"]
            loss = loss + 0.02 * (F.relu(0.05 - mag) +
                                  F.relu(mag - 0.50))
            if model.dame.use_mutual:
                loss = loss + V5.ORTHO_W * model.dame.mutual.ortho_loss()
                loss = loss + V5.MUTUAL_W * model.dame.mutual.mutual_loss()
                loss = loss + V5.SPEC_W * model.dame.mutual.specialization_loss(
                    fp["gates"])
            cons = loss.new_zeros(())
            if cons_w and getattr(water, "_psi_target", None) is not None:
                cons = terminal_consistency_loss(water)
                loss = loss + cons_w * cons
            opt.zero_grad()
            loss.backward()
            epoch_audit["main_ce"] += float(main_ce.detach())
            epoch_audit["z_sup"] += float(z_sup.detach())
            epoch_audit["cons"] += float(cons.detach())
            epoch_audit["gate_grad"] += abs(float(
                model.gate_logit.grad.detach())) if model.gate_logit.grad is not None else 0.0
            water_grads = [p.grad.detach().norm() for p in water.parameters()
                           if p.grad is not None]
            epoch_audit["water_grad"] += float(torch.stack(water_grads).norm()) \
                if water_grads else 0.0
            if isinstance(water, IrnoResidualWaterCycle):
                a = water.alpha()
                epoch_audit["alpha"] += (float(a.detach())
                                         if torch.is_tensor(a) else float(a))
                epoch_audit["eff_contraction"] += float(
                    water.effective_contraction.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        last_audit = {k: v / len(batches) for k, v in epoch_audit.items()}
        sched.step()

        p, _, _, _ = predict(model, raw_val, de_val)
        score = V19.balanced_accuracy(y_val.numpy(), p.argmax(1))
        if score > best_score + 1e-5:
            best_score, bad = score, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return best_score, ep + 1, last_audit


def run(args):
    V5.SOCIETY = args.society
    Xde, Xraw, y, subj, trial = V19.build_trial_data(args.subjects)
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
        if arm not in ARM_WATER:
            raise ValueError(f"未知 arm: {arm} (可选 {sorted(ARM_WATER)})")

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
            adj_idx = V19.stratified_source_sample(
                tr, subj, y, max_per_cell=args.adj_per_cell, seed=seed + test_s)
            plv_adj = V5.compute_plv_adjacency(
                V5.REGION_GROUPS, Xraw[torch.from_numpy(adj_idx)],
                max_win=len(adj_idx))

            for arm in arms:
                key = f"v21_{arm}_s{test_s}_seed{seed}_{args.society}"
                if key in done:
                    print(f"  [skip] {key}", flush=True)
                    continue
                torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
                model = IrnoRefinementDAME(
                    len(source_ids), plv_adj=plv_adj,
                    society=args.society,
                    water_mode=ARM_WATER[arm]).to(V5.DEVICE)
                t0 = time.time()
                best, n_ep, audit = train_fold(
                    model, Xraw[tr], Xde[tr], y_t[tr], domain_tr,
                    Xraw[va], Xde[va], y_t[va], arm,
                    args.epochs, args.patience, seed)
                prob, fp_mag, fp_cos, diag = predict(model, Xraw[te], Xde[te])
                pred = prob.argmax(1)
                entry = {
                    "acc": float(np.mean(pred == y[te])),
                    "balanced_acc": V19.balanced_accuracy(y[te], pred),
                    "macro_f1": V19.macro_f1(y[te], pred),
                    "best_source_val_bal_acc": float(best),
                    "epochs_ran": int(n_ep),
                    "gate": float((0.15 + 0.30 * torch.sigmoid(
                        model.gate_logit)).detach().cpu()),
                    "reflux_mag": fp_mag,
                    "fixedpoint_cos": fp_cos,
                    "water_mode": ARM_WATER[arm],
                    "test_subject": int(test_s), "val_subject": int(val_s),
                    "mechanism": "irno_residual_trajectory_v21",
                    "terminal_residual": diag["terminal_residual"],
                    "extra_iter_residual": diag["extra_iter_residual"],
                    "train_audit_last_epoch": audit,
                }
                if diag["residual_step_means"] is not None:
                    entry["residual_step_means"] = diag["residual_step_means"]
                w = model.dame.water
                entry["contraction_q"] = float(w.contraction.detach().cpu())
                entry["precipitation_drive"] = float(w.drive.detach().cpu())
                if isinstance(w, IrnoResidualWaterCycle):
                    a = w.alpha()
                    entry["alpha_step"] = (float(a.detach().cpu())
                                           if torch.is_tensor(a) else float(a))
                    entry["effective_contraction"] = float(
                        w.effective_contraction.detach().cpu())
                done[key] = entry
                with open(out_path, "w", encoding="utf-8") as fh:
                    json.dump(done, fh, ensure_ascii=False, indent=2)
                print(f"  [{key}] acc={entry['acc']*100:.2f}% "
                      f"bacc={entry['balanced_acc']*100:.2f}% "
                      f"F1={entry['macro_f1']*100:.2f}% gate={entry['gate']:.3f} "
                      f"reflux={fp_mag:.4f} res={diag['terminal_residual']:.2e} "
                      f"ep={n_ep} ({time.time()-t0:.0f}s)", flush=True)
                del model
                torch.cuda.empty_cache()

    print("\nV21 IRNO REFINEMENT SUMMARY", flush=True)
    for arm in arms:
        rows = [v for k, v in done.items()
                if k.startswith(f"v21_{arm}_s")]
        if rows:
            for metric in ("acc", "balanced_acc", "macro_f1"):
                a = np.asarray([r[metric] for r in rows]) * 100
                print(f"  {arm:<10} {metric:<12} {a.mean():.2f}±"
                      f"{a.std(ddof=1) if len(a)>1 else 0:.2f} (n={len(a)})",
                      flush=True)


def self_test():
    torch.manual_seed(0)
    # 1) α≡1 冻结残差形式与 v19 driven 更新逐点恒等 (同权同噪, 全步展开)。
    driven = V19.DrivenContractiveWaterCycle(D=16, K=8, max_iter=5).train()
    frozen = IrnoResidualWaterCycle(D=16, K=8, max_iter=5,
                                    learnable_alpha=False).train()
    frozen.load_state_dict(driven.state_dict(), strict=False)
    H = torch.randn(6, 5, 16)
    with torch.no_grad():
        torch.manual_seed(7); od = driven(H)
        torch.manual_seed(7); of = frozen(H)
    assert (od[0] - of[0]).abs().max().item() < 1e-5
    assert abs(float(od[6]) - float(of[6])) < 1e-6          # reflux_mag
    assert len(frozen.residuals) == 4

    # 2) 不动点解与步长无关 (轨迹控制不改解): α=0.3 与 α=1.0 收敛到同一点。
    slow = IrnoResidualWaterCycle(D=16, K=8, max_iter=60,
                                  learnable_alpha=True).eval()
    slow.load_state_dict(frozen.state_dict(), strict=False)
    with torch.no_grad():
        slow.alpha_logit.fill_(math.log(0.3 / 0.7))          # α=0.3
        zs = slow(H)[0]
        fast = IrnoResidualWaterCycle(D=16, K=8, max_iter=60,
                                      learnable_alpha=False).eval()
        fast.load_state_dict(frozen.state_dict(), strict=False)
        zf = fast(H)[0]
    assert ((zs - zf).norm(dim=1) / (zf.norm(dim=1) + 1e-8)).mean() < 1e-2

    # 3) 残差映射 G(Z)=Z+α(Ψ(Z)−Z) 的 Lipschitz 比 ≤ (1−α)+αq (v19 同款检查)。
    w = IrnoResidualWaterCycle(D=16, K=8, learnable_alpha=True).eval()
    with torch.no_grad():
        w._anchor = torch.zeros(32, 8)
        a, q = w.alpha(), w.contraction
        z1, z2 = torch.randn(32, 8), torch.randn(32, 8)
        g1 = z1 + a * (w.psi(z1) - z1)
        g2 = z2 + a * (w.psi(z2) - z2)
        ratio = ((g1 - g2).norm(dim=1) / ((z1 - z2).norm(dim=1) + 1e-8)).max()
        assert float(ratio) < float((1 - a) + a * q) + 1e-3
        assert float(w.effective_contraction) < 1.0

    # 4) 渐进轨迹监督: 权重和为 1、终态最大, 梯度贯穿整条轨迹。
    z = [torch.randn(4, 8, requires_grad=True) for _ in range(3)]
    head = nn.Linear(8, 4)
    yb = torch.tensor([0, 1, 2, 3])
    loss = trajectory_supervision(z, head, yb)
    loss.backward()
    assert all(zi.grad is not None for zi in z)
    with torch.no_grad():
        t = torch.arange(1, 4, dtype=torch.float32)
        assert float(t[-1] / t.sum()) > float(t[0] / t.sum())

    # 5) 截断自洽惩罚: 残差越小 → 损失越小。
    class _Stub:
        pass
    zt = torch.randn(4, 8)
    s1, s2 = _Stub(), _Stub()
    s1.last_traj = [torch.randn(4, 8), zt]
    s1._psi_target = zt + 0.5 * torch.randn(4, 8)
    s2.last_traj = [torch.randn(4, 8), zt]
    s2._psi_target = zt + 0.05 * torch.randn(4, 8)
    assert terminal_consistency_loss(s1) > terminal_consistency_loss(s2)

    # 6) 三臂模型构造: base=原类逐字 / irno=可学习 α / irno-frozen=α≡1 5步。
    m = IrnoRefinementDAME(14, plv_adj=None, society="mutual",
                           water_mode="driven")
    assert isinstance(m.dame.water, V19.DrivenContractiveWaterCycle)
    assert m.water_mode == "driven"
    mi = IrnoRefinementDAME(14, plv_adj=None, society="mutual",
                            water_mode="irno")
    assert isinstance(mi.dame.water, IrnoResidualWaterCycle)
    assert mi.dame.water.max_iter == IRNO_MAX_ITER
    mf = IrnoRefinementDAME(14, plv_adj=None, society="mutual",
                            water_mode="irno-frozen")
    assert mf.dame.water.max_iter == 5
    assert mf.dame.water.alpha_logit is None
    print("v21 self-test: PASS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--folds", type=int, default=0,
                    help="只跑前 N 个外层折；0=全部")
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--arms", default="base,irno",
                    help="base / irno-res / irno-traj / irno, 逗号分隔")
    ap.add_argument("--society", choices=["mutual", "personality"],
                    default="mutual")
    ap.add_argument("--adj-per-cell", type=int, default=3)
    ap.add_argument("--tag", default="v21_irno_refinement")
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
