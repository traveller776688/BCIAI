#!/usr/bin/env python3
"""
EEG v5h — 公平叙事臂: 归纳式 DANN 吃耦合表示 (DANN-Coup) + 孪生对照 (Coup-MLP)
================================================================================
回答审稿人问题: "旧论文的 DANN 基线吃原始波形, 如果给它同样的 PLV 耦合表示, 会怎样?"
- DANN-Coup: RegionCouplingV2 前端 (与 C5-Base/DAME 完全相同的 H_pool+H_pow_pooled
  表示) → MLP 编码器 320→128→128 → 任务头; 域判别器 = GradReverse(编码特征) →
  64 → 15, 域标签 = 训练折被试 id (归纳式, 零测试分布 — 与主文件 DANN_Raw 同款
  "饿着跑"口径, 唯一区别 = 输入表示从原始波形换成耦合特征).
- Coup-MLP:  同上但无判别器 (对抗增益的归因对照; 与 C5-Base 的差 = 编码器深度).
预算与主文件 DANN_Raw 逐字对齐: CE(ls 0.1) + 0.1·域CE, lam=min(1,2ep/(EPOCHS-1)),
  AdamW lr 2e-4 wd 1e-4, 批 64, 15 epoch, 裁剪 1.0. 协议 = 宪法 LOSO 15 折 × 零校准
  × 种子 42/123/789, 同折同种子与 v5_confirm15 配对 (缓存隔离: 本文件独立 json).
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import eeg_v5_coupling_experiment as M

DEVICE = M.DEVICE
D_MODEL = M.D_MODEL          # 256
D_POW = M.D_POW              # 64
N_CLASSES = M.N_CLASSES      # 4
EPOCHS = M.EPOCHS            # 15
LR = M.LR                    # 2e-4
BATCH_SIZE = M.BATCH_SIZE    # 64
N_SUBJECTS_ALL = 15


class DANN_Coup(nn.Module):
    """归纳式 DANN on 耦合表示: 与主文件 DANN_Raw 同预算同口径, 仅表示不同."""

    def __init__(self, use_adv=True, n_subjects=N_SUBJECTS_ALL):
        super().__init__()
        self.use_adv = use_adv
        self.front = M.RegionCouplingV2(M.REGION_GROUPS)   # (B,62,T) → H_coup,H_pow
        d_in = D_MODEL + D_POW                             # 256 + 64
        self.enc = nn.Sequential(
            nn.Linear(d_in, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.3))
        self.task = nn.Linear(128, N_CLASSES)
        if use_adv:
            self.disc = nn.Sequential(
                nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(64, n_subjects))
        self._lam = 0.0

    def forward(self, x, subject_ids=None):
        H_coup, H_pow, _ = self.front(x)
        f0 = torch.cat([H_coup.mean(1), H_pow.mean(1)], dim=1)  # 与 C5-Base 同表示
        f = self.enc(f0)
        out = {"logits": self.task(f)}
        if self.use_adv and subject_ids is not None:
            out["domain_logits"] = self.disc(M.GradReverse.apply(f, self._lam))
            out["domain_labels"] = subject_ids
        return out


def train_epoch(model, X, y, subj, opt, epoch):
    model.train()
    n = X.size(0)
    idx = torch.randperm(n)
    total, nb = 0.0, 0
    for i in range(0, n, BATCH_SIZE):
        bi = idx[i:i + BATCH_SIZE]
        xb = X[bi].to(DEVICE)
        yb = y[bi].to(DEVICE)
        lam = min(1.0, 2.0 * epoch / max(EPOCHS - 1, 1))
        model._lam = lam
        if model.use_adv:
            db = subj[bi].to(DEVICE)
            out = model(xb, subject_ids=db)
            loss = F.cross_entropy(out["logits"], yb, label_smoothing=0.1) \
                + 0.1 * F.cross_entropy(out["domain_logits"], out["domain_labels"])
        else:
            out = model(xb)
            loss = F.cross_entropy(out["logits"], yb, label_smoothing=0.1)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += loss.item(); nb += 1
    return total / max(nb, 1)


@torch.no_grad()
def evaluate(model, X, y, bs=256):
    model.eval()
    preds = []
    for i in range(0, X.size(0), bs):
        out = model(X[i:i + bs].to(DEVICE))
        preds.append(out["logits"].argmax(1).cpu())
    pred = torch.cat(preds)
    return float((pred == y).float().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--fast", type=int, default=0)
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--models", type=str, default="DANN-Coup,Coup-MLP")
    ap.add_argument("--tag", type=str, default="v5h_dann_coupling")
    args = ap.parse_args()
    if args.quick:
        args.subjects, args.seeds, args.epochs = 2, 1, 2
        args.tag += "_quick"
        print("[QUICK MODE] 2 subjects, 1 seed, 2 epochs")
    if args.fast:
        args.subjects = args.fast
    seeds = M.ALL_SEEDS[args.seed_start: args.seed_start + args.seeds]
    if not seeds:
        raise SystemExit("--seed-start 越界")
    arms = args.models.split(",")
    assert all(a in ("DANN-Coup", "Coup-MLP") for a in arms), arms

    X, y, subj, pair_idx, wid = M.load_raw_with_pairs(n_subjects=args.subjects)
    out_path = os.path.join(M.RESULTS_DIR, f"eeg_{args.tag}_results.json")
    done = json.load(open(out_path)) if os.path.exists(out_path) else {}

    def save_fn(key, acc):
        done[key] = acc
        json.dump(done, open(out_path, "w"), indent=2)

    Ns = int(subj.max()) + 1
    for s in range(Ns):
        tm = subj == s
        X_train, y_train = X[~tm], y[~tm]
        subj_train = subj[~tm]
        X_test, y_test = X[tm], y[tm]
        for arm in arms:
            for seed in seeds:
                key = f"{arm}_s{s}_seed{seed}"
                if key in done:
                    print(f"  [skip] {key} (done)", flush=True)
                    continue
                torch.manual_seed(seed); np.random.seed(seed)
                t0 = time.time()
                model = DANN_Coup(use_adv=(arm == "DANN-Coup")).to(DEVICE)
                opt = torch.optim.AdamW(model.parameters(), lr=LR,
                                        weight_decay=1e-4)
                for ep in range(args.epochs):
                    loss = train_epoch(model, X_train, y_train, subj_train,
                                       opt, ep)
                    if (ep + 1) % 5 == 0 or ep == args.epochs - 1:
                        print(f"  [{arm} s{s}] ep{ep+1}: loss={loss:.3f} "
                              f"({time.time()-t0:.0f}s)", flush=True)
                acc = evaluate(model, X_test, y_test)
                save_fn(key, acc)
                print(f"  [{arm} s{s} seed{seed}] acc={acc*100:.2f}% "
                      f"({time.time()-t0:.0f}s)", flush=True)
                del model
                torch.cuda.empty_cache()

    # 汇总
    stats = {}
    for arm in arms:
        accs = [v for k, v in done.items() if k.startswith(f"{arm}_")]
        if accs:
            a = np.array(accs) * 100
            stats[arm] = (a.mean(), a.std(ddof=1) if len(a) > 1 else 0.0)
    print(f"\n{'='*60}\nV5H SUMMARY — {args.tag} "
          f"({args.subjects}subj x {len(seeds)}seed)\n{'='*60}")
    for arm, (m, sd) in stats.items():
        print(f"  {arm:<12} {m:6.2f} ± {sd:.2f} (n={len([k for k in done if k.startswith(arm+'_')])})")
    if all(a in done for a in []) and False:
        pass


if __name__ == "__main__":
    main()
