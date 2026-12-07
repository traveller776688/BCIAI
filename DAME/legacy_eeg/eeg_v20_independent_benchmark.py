#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""独立文献基线：在与 DAME v19 相同的 trial / LOSO / 早停口径下评测。

这里的 DE-MLP、DANN-DE、DeepCORAL-DE 都是独立网络，不包含、包装或调用
DAME_Coupling。协议为 inductive multi-source DG：外层测试被试的特征、标签
均不参与训练；一名源被试用于无泄漏早停，其余源被试用于训练。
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

import eeg_v19_conditional_fixedpoint as D


DEVICE = D.V5.DEVICE
N_CLASSES = D.N_CLASSES


class DEFeatureEncoder(nn.Module):
    """DANN/DeepCORAL 共用的文献式 MLP 特征提取器（不是 DAME）。"""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(310),
            nn.Linear(310, 256), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.LayerNorm(64))

    def forward(self, x):
        return self.net(x)


class DEMLP(nn.Module):
    def __init__(self, n_domains: int):
        super().__init__()
        self.feature = DEFeatureEncoder()
        self.task_head = nn.Linear(64, N_CLASSES)

    def forward(self, x, domains=None, grl=0.0):
        f = self.feature(x)
        return {"logits": self.task_head(f), "features": f}


class DANNDE(DEMLP):
    """Ganin et al. 风格：特征编码器 + 标签头 + GRL 源被试域判别器。"""

    def __init__(self, n_domains: int):
        super().__init__(n_domains)
        self.domain_head = nn.Sequential(
            nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, n_domains))

    def forward(self, x, domains=None, grl=0.0):
        out = super().forward(x)
        if domains is not None:
            out["domain_logits"] = self.domain_head(
                D.V5.GradReverse.apply(out["features"], float(grl)))
        return out


class DeepCORALDE(DEMLP):
    """Sun & Saenko 风格：独立编码器 + 标签头 + 多源二阶统计对齐。"""


def multi_source_coral(features, domains):
    covs = []
    for domain in torch.unique(domains):
        z = features[domains == domain]
        if len(z) >= 2:
            z = z - z.mean(0, keepdim=True)
            covs.append((z.T @ z) / (len(z) - 1))
    if len(covs) < 2:
        return features.sum() * 0.0
    covs = torch.stack(covs)
    center = covs.mean(0, keepdim=True)
    return ((covs - center) ** 2).mean()


@torch.no_grad()
def predict(model, x, bs=256):
    model.eval()
    probs = []
    for i in range(0, len(x), bs):
        probs.append(F.softmax(model(x[i:i + bs].to(DEVICE))["logits"], -1).cpu())
    return torch.cat(probs).numpy()


def train_fold(model, x_tr, y_tr, d_tr, x_va, y_va, arm,
               epochs=50, patience=10):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, best_state, bad, last_audit = -float("inf"), None, 0, {}
    for ep in range(epochs):
        model.train()
        warm = min(1.0, (ep + 1) / max(1, int(epochs * 0.3)))
        grl = warm * (2.0 / (1.0 + math.exp(
            -10.0 * ep / max(epochs - 1, 1))) - 1.0)
        audit = defaultdict(float)
        batches = D.domain_class_balanced_batches(y_tr, d_tr, 2)
        for bi in batches:
            xb, yb = x_tr[bi].to(DEVICE), y_tr[bi].to(DEVICE)
            db = d_tr[bi].to(DEVICE)
            out = model(xb, domains=db, grl=grl)
            task = F.cross_entropy(out["logits"], yb, label_smoothing=0.05)
            align = task.new_zeros(())
            if arm == "dann-de":
                align = F.cross_entropy(out["domain_logits"], db)
                loss = task + warm * 0.10 * align
            elif arm == "deepcoral-de":
                align = multi_source_coral(out["features"], db)
                loss = task + warm * 0.50 * align
            else:
                loss = task
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            audit["task_ce"] += float(task.detach())
            audit["alignment"] += float(align.detach())
        last_audit = {k: v / len(batches) for k, v in audit.items()}
        sched.step()
        pred = predict(model, x_va).argmax(1)
        score = D.balanced_accuracy(y_va.numpy(), pred)
        if score > best + 1e-5:
            best, bad = score, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return best, ep + 1, last_audit


def run(args):
    x_de, _x_raw, y, subj, _trial = D.build_trial_data(args.subjects)
    x_de = x_de.float()
    y_t = torch.from_numpy(y).long()
    out_path = os.path.join(D.V5.RESULTS_DIR, f"eeg_{args.tag}_results.json")
    done = json.load(open(out_path, encoding="utf-8")) \
        if os.path.exists(out_path) else {}
    factories = {
        "de-mlp": DEMLP,
        "dann-de": DANNDE,
        "deepcoral-de": DeepCORALDE,
    }
    arms = [a.strip() for a in args.arms.split(",")]
    if any(a not in factories for a in arms):
        raise ValueError(f"arms must be chosen from {sorted(factories)}")
    outer = list(range(int(subj.max()) + 1))
    if args.folds:
        outer = outer[:args.folds]
    for seed in args.seeds:
        for test_s in outer:
            source = [int(s) for s in np.unique(subj) if s != test_s]
            val_s = source[seed % len(source)]
            tr = np.where((subj != test_s) & (subj != val_s))[0]
            va = np.where(subj == val_s)[0]
            te = np.where(subj == test_s)[0]
            remap = {s: i for i, s in enumerate(sorted(np.unique(subj[tr])))}
            domains = torch.tensor([remap[int(s)] for s in subj[tr]],
                                   dtype=torch.long)
            for arm in arms:
                key = f"v20_{arm}_s{test_s}_seed{seed}_inductive"
                if key in done:
                    print(f"  [skip] {key}", flush=True)
                    continue
                torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
                model = factories[arm](len(remap)).to(DEVICE)
                t0 = time.time()
                best, n_ep, audit = train_fold(
                    model, x_de[tr], y_t[tr], domains,
                    x_de[va], y_t[va], arm, args.epochs, args.patience)
                pred = predict(model, x_de[te]).argmax(1)
                row = {
                    "acc": float(np.mean(pred == y[te])),
                    "balanced_acc": D.balanced_accuracy(y[te], pred),
                    "macro_f1": D.macro_f1(y[te], pred),
                    "best_source_val_bal_acc": float(best),
                    "epochs_ran": int(n_ep),
                    "test_subject": int(test_s), "val_subject": int(val_s),
                    "protocol": "inductive-source-only-trial-LOSO",
                    "input": "official-310D-DE-trial-mean",
                    "contains_dame": False,
                    "train_audit_last_epoch": audit,
                }
                done[key] = row
                with open(out_path, "w", encoding="utf-8") as fh:
                    json.dump(done, fh, ensure_ascii=False, indent=2)
                print(f"  [{key}] acc={row['acc']*100:.2f}% "
                      f"bacc={row['balanced_acc']*100:.2f}% "
                      f"F1={row['macro_f1']*100:.2f}% ep={n_ep} "
                      f"({time.time()-t0:.1f}s)", flush=True)
                del model
                torch.cuda.empty_cache()
    print("\nV20 INDEPENDENT BASELINE SUMMARY", flush=True)
    for arm in arms:
        rows = [v for k, v in done.items() if k.startswith(f"v20_{arm}_")]
        vals = np.asarray([r["acc"] for r in rows]) * 100
        if len(vals):
            print(f"  {arm:<14} {vals.mean():.2f}±"
                  f"{vals.std(ddof=1) if len(vals)>1 else 0:.2f} "
                  f"(n={len(vals)})", flush=True)


def self_test():
    x = torch.randn(16, 310)
    d = torch.arange(16) % 4
    for cls in (DEMLP, DANNDE, DeepCORALDE):
        model = cls(4)
        assert not any("dame" in type(m).__name__.lower() for m in model.modules())
        out = model(x, domains=d, grl=0.5)
        assert out["logits"].shape == (16, N_CLASSES)
    same = torch.cat([torch.eye(4), torch.eye(4)], 0)
    assert multi_source_coral(same, torch.tensor([0]*4 + [1]*4)) < 1e-8
    print("v20 independent baseline self-test: PASS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--folds", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--arms", default="de-mlp,dann-de,deepcoral-de")
    ap.add_argument("--tag", default="v20_independent_benchmark")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    else:
        run(args)


if __name__ == "__main__":
    main()
