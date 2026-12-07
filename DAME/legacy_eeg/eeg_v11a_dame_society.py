#!/usr/bin/env python3
"""
EEG v11a (v4) — DAME 女士: 记忆互助社会, 回归 v1 有效核心 + K 对照
==================================================================================
三轮自迭代诊断 (2026-09-02 夜): v1 48.70 (K=4全局) / v2 48.33 (深交流/τ0.8/
  对齐1.0) / v3 47.50 (类条件记忆) — 全部 ≤ v1; 而 v1/v2 的 K=1 消融臂连续
  两轮 49.44/49.17 = 全场最高. 结论: 有效成分 = **单条全局记忆 + 集体对消 +
  类内对齐 (v1 配置)**, 多样性/类分桶/深交流全是拖累. v4 = 回归 v1 + K 对照.

机制 (零对抗): 投票 w=softmax(Z·m/√d/τ) 一次前向 (最快适应) → 交流不动点
  u=m+βtanh(W_comm u) (Banach) → 对消 Z_pure=Z−w·u → CE + 类内对齐 + 正交.
  记忆 EMA 写入. 臂: dame-society (K=1 主臂) / dame-soc-k2 (K=2 对照) /
  dame-soc-nocomm (无交流). 协议 = 宪法 LOSO 零校准; 参照 v10h 缓存.
"""
import argparse, json, os, sys, time, warnings
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import ttest_rel

import eeg_v5_coupling_experiment as M
import eeg_v5c_classic_uda as C5
import eeg_v8b_within_sanity as V8

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print(f"[v11a-v4] Device: {M.DEVICE}")

D_DE = 310
D_Z = 128
BS = 128
N_CLS = 4
EPOCHS = 50                               # v4: 回归 v1 (70/90 均无增益)
COMM_ROUNDS = 3                           # v4: 回归 v1
TAU = 1.0                                 # v4: 回归 v1
BETA_COMM = 0.1                           # v4: 回归 v1
EMA_MEM = 0.1
LAM_ALIGN = 0.5                           # v6: 回归 v1 (0.75 无增益)
LAM_ORTHO = 0.1                           # v4: 回归 v1
AUG_SIGMA = 0.08                          # v6: 输入高斯噪声 (z 空间)
AUG_DROP = 0.1                            # v6: 输入 dropout 比例
LR = 1e-3
ARMS = ["dame-society", "dame-soc-k2", "dame-soc-nocomm"]


# =========================================================================
# 1. 数据 (宪法口径, 与 v10h 一致)
# =========================================================================
def build_de_trials(n_subjects):
    X, y, subj, sess, trial = V8.load_official_de_trial(n_subjects)
    X = X.astype(np.float64)
    for s in np.unique(subj):
        m = subj == s
        mu, sd = X[m].mean(0), X[m].std(0) + 1e-8
        X[m] = (X[m] - mu) / sd
    keys = np.unique(np.stack([subj, sess, trial], 1), axis=0)
    Xmean, ys, sids = [], [], []
    for k in keys:
        m = (subj == k[0]) & (sess == k[1]) & (trial == k[2])
        Xmean.append(X[m].mean(0).astype(np.float32))
        ys.append(y[m][0])
        sids.append(k[0])
    print(f"[v11a-data] {len(keys)} 试次", flush=True)
    return (torch.from_numpy(np.stack(Xmean)), np.array(ys), np.array(sids))


# =========================================================================
# 2. DAME 女士 (v1 核心)
# =========================================================================
class DameSociety(nn.Module):
    """投票(读) → 交流(不动点) → 集体对消. 记忆 = 通识条目, EMA 写入."""

    def __init__(self, d=D_Z, k=1, rounds=COMM_ROUNDS, no_comm=False):
        super().__init__()
        self.d, self.k, self.rounds = d, k, rounds
        self.no_comm = no_comm
        self.memories = nn.Parameter(torch.randn(k, d) * 0.02)
        self.W_comm = nn.Linear(d, d, bias=False)
        nn.init.eye_(self.W_comm.weight)

    def vote(self, Z):
        w = torch.softmax((Z @ self.memories.T) / np.sqrt(self.d) / TAU,
                          dim=-1)
        return w

    def communicate(self):
        u = self.memories
        for _ in range(self.rounds):
            u_prev = u.clone()
            u = u + BETA_COMM * torch.tanh(self.W_comm(u))
            if (u - u_prev).norm() < 1e-3:
                break
        return u

    def purify(self, Z):
        w = self.vote(Z)
        u = self.memories if self.no_comm else self.communicate()
        return Z - w @ u, w

    @torch.no_grad()
    def write_memory(self, Z, w):
        resid = w @ self.memories
        for k in range(self.k):
            mask = w[:, k]
            if mask.sum() > 1e-8:
                target = (resid * mask.unsqueeze(-1)).sum(0) / mask.sum()
                self.memories[k] = (1 - EMA_MEM) * self.memories[k] \
                    + EMA_MEM * target


class DameNet(nn.Module):
    def __init__(self, d_in=D_DE, k=1, no_comm=False):
        super().__init__()
        self.enc, self.fd = C5.build_encoder(d_in)
        # v6: 回归单社会 (v5 级联无效) — 但训练时加输入增广
        self.society = DameSociety(self.fd, k=k, no_comm=no_comm)
        self.clf = nn.Sequential(
            nn.LayerNorm(self.fd), nn.Linear(self.fd, 128), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(128, N_CLS))

    def z(self, x):
        return self.enc(x)

    def augment(self, x):
        """v6: 训练时特征增广 — 高斯噪声 + 输入 dropout.
        新被试 = 特征扰动; 增广逼社会学会对消更广的干扰族."""
        if not self.training:
            return x
        x = x + torch.randn_like(x) * AUG_SIGMA
        mask = (torch.rand_like(x) > AUG_DROP).float()
        return x * mask

    def forward(self, x):
        Z = self.z(self.augment(x))
        Zp, w = self.society.purify(Z)
        return self.clf(Zp), Zp, w


def class_align_loss(Zp, yb):
    loss = torch.tensor(0.0, device=Zp.device)
    n = 0
    for c in range(N_CLS):
        mc = yb == c
        if mc.sum() < 2:
            continue
        zc = Zp[mc]
        loss = loss + ((zc - zc.mean(0)) ** 2).mean()
        n += 1
    return loss / max(n, 1)


def ortho_loss(memories):
    if memories.size(0) < 2:
        return torch.tensor(0.0, device=memories.device)
    mn = F.normalize(memories, dim=-1)
    sim = mn @ mn.T
    off = sim[~torch.eye(memories.size(0), dtype=torch.bool,
                         device=memories.device)]
    return (off ** 2).mean()


# =========================================================================
# 3. 训练 (零对抗)
# =========================================================================
def train_society(model, Xtr, ytr, epochs, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    model.train()
    n = Xtr.size(0)
    for ep in range(epochs):
        idx = torch.randperm(n)
        tl, nb = 0.0, 0
        for i in range(0, n, BS):
            bi = idx[i:i + BS]
            xb = Xtr[bi].to(M.DEVICE)
            yb = ytr[bi].to(M.DEVICE)
            logits, Zp, w = model(xb)
            ce = F.cross_entropy(logits, yb, label_smoothing=0.1)
            al = class_align_loss(Zp, yb)
            ol = ortho_loss(model.society.memories)
            loss = ce + LAM_ALIGN * al + LAM_ORTHO * ol
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += ce.item()
            nb += 1
        with torch.no_grad():
            Z = model.z(Xtr.to(M.DEVICE))
            w = model.society.vote(Z)
            model.society.write_memory(Z, w)
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"      [society] ep{ep + 1}: CE={tl / max(nb, 1):.3f} "
                  f"| mem={model.society.memories.norm(dim=1).mean():.2f}",
                  flush=True)
    model.eval()


@torch.no_grad()
def eval_acc(model, X, y, bs=256):
    preds = []
    for i in range(0, X.size(0), bs):
        logits, _, _ = model(X[i:i + bs].to(M.DEVICE))
        preds.append(logits.argmax(1).cpu())
    pred = torch.cat(preds)
    return float((pred == y).float().mean())


# =========================================================================
# 4. LOSO 驱动 (宪法协议)
# =========================================================================
def run_loso(X, y, subj, epochs, arms, done, save_fn, tag, n_subjects, seed):
    Ns = int(subj.max()) + 1
    for s in range(Ns):
        tm = subj == s
        Xsrc = X[~tm].to(M.DEVICE)
        ysrc = torch.from_numpy(y[~tm]).long().to(M.DEVICE)
        Xtest = X[tm]
        ytest = y[tm]
        missing = [a for a in arms
                   if f"{tag}_{a}_n{n_subjects}_s{s}_seed{seed}" not in done]
        if not missing:
            print(f"  [skip] n{n_subjects} s{s} (all arms done)", flush=True)
            continue
        for arm in missing:
            key = f"{tag}_{arm}_n{n_subjects}_s{s}_seed{seed}"
            torch.manual_seed(seed * 100 + ARMS.index(arm))
            t0 = time.time()
            model = DameNet(k=(2 if arm == "dame-soc-k2" else 1),
                            no_comm=(arm == "dame-soc-nocomm")).to(M.DEVICE)
            train_society(model, Xsrc, ysrc, epochs, seed)
            acc = eval_acc(model, Xtest, ytest)
            entry = {"acc": acc,
                     "mem_norm": float(
                         model.society.memories.norm(dim=1).mean().item())}
            save_fn(key, entry)
            print(f"    [{arm:<16}] acc={acc * 100:.2f}% "
                  f"mem={entry['mem_norm']:.2f} ({time.time() - t0:.0f}s)",
                  flush=True)
            del model
            torch.cuda.empty_cache()


# =========================================================================
# 5. 汇总
# =========================================================================
def load_v10h_ref(n_subj):
    fname = ("eeg_v10h_dame_de_quick_results.json" if n_subj < 15
             else "eeg_v10h_dame_de_results.json")
    path = os.path.join(M.RESULTS_DIR, fname)
    if not os.path.exists(path):
        print("  [ref] v10h 结果不存在", flush=True)
        return {}
    d = json.load(open(path))
    ref = defaultdict(dict)
    for k, v in d.items():
        if not (isinstance(k, str) and k.startswith(("de-full-mlp|", "dann-de|"))
                and isinstance(v, dict) and "acc" in v):
            continue
        arm, _, proto, cfg = k.split("|")
        if proto == "LOSO":
            ref[arm][cfg] = v["acc"]
    print(f"  [ref] v10h 对照载入: "
          f"{', '.join(f'{a}:{len(c)}折' for a, c in ref.items())}", flush=True)
    return ref


def summarize(done, tag, arms, n_subjects, v10h_ref):
    stats = {}
    for arm in arms:
        entries = [v for k, v in done.items()
                   if k.startswith(f"{tag}_{arm}_n{n_subjects}_")
                   and isinstance(v, dict)]
        if not entries:
            continue
        accs = [e["acc"] for e in entries]
        stats[arm] = dict(mean=float(np.mean(accs)),
                          std=float(np.std(accs, ddof=1)) if len(accs) > 1
                          else 0.0, n=len(accs), entries=entries)
    print(f"\n{'=' * 80}\nV11A-V4 SUMMARY — {tag} "
          f"({n_subjects}subj, 宪法零校准 LOSO)\n{'=' * 80}")
    for arm in arms:
        if arm not in stats:
            continue
        s = stats[arm]
        print(f"  {arm:<16} {s['mean'] * 100:6.2f}±{s['std'] * 100:.2f}"
              f" (n={s['n']})")
    for arm, cfg_acc in v10h_ref.items():
        name = {"de-full-mlp": "de-full-mlp(v10h)",
                "dann-de": "DANN(v10h,归纳式)"}[arm]
        print(f"  {name:<16} {np.mean(list(cfg_acc.values())) * 100:6.2f}"
              f" (n={len(cfg_acc)}, v10h 同折引用)")
    # v5: 折级种子平均 (消除初始化噪声) — 先按折聚合各种子的均值, 再算主表
    def fold_mean(entries, done, arm, tag, n_subjects):
        fold_acc = defaultdict(list)
        for k, v in done.items():
            if (isinstance(k, str) and k.startswith(f"{tag}_{arm}_n{n_subjects}_")
                    and isinstance(v, dict) and "acc" in v):
                parts = k.split("_")
                fold_acc[parts[-2]].append(v["acc"])     # parts[-2] = s{X}
        return {f: float(np.mean(v)) for f, v in fold_acc.items()}

    print("--- 配对 Δ (点单位; |Δ|<1.0 = NEUTRAL; p 参考) ---", flush=True)
    soc = stats.get("dame-society", {}).get("entries", [])
    k2 = stats.get("dame-soc-k2", {}).get("entries", [])
    nocomm = stats.get("dame-soc-nocomm", {}).get("entries", [])

    def paired(a, b):
        c = min(len(a), len(b))
        d = np.mean(np.array([x["acc"] for x in a[:c]])
                    - np.array([x["acc"] for x in b[:c]])) * 100
        _, p = ttest_rel([x["acc"] for x in a[:c]], [x["acc"] for x in b[:c]]) \
            if c > 1 else (None, float("nan"))
        return d, p

    if soc and nocomm:
        d, p = paired(soc, nocomm)
        print(f"  dame-society vs nocomm: Δ={d:+.2f} (p={p:.3f}) "
              f"[交流协商]", flush=True)
    if soc and k2:
        d, p = paired(soc, k2)
        print(f"  dame-society vs k2: Δ={d:+.2f} (p={p:.3f}) "
              f"[记忆数 K=1 vs K=2]", flush=True)
    if soc and "dann-de" in v10h_ref:
        d = (np.mean([x["acc"] for x in soc])
             - np.mean(list(v10h_ref["dann-de"].values()))) * 100
        win = "✓ DAME 女士胜" if d >= 1.0 else ("≈ 打平" if d > -1.0
                                                 else "✗ DANN 胜")
        print(f"  【关键裁决】dame-society vs DANN(归纳式): Δ={d:+.2f} 点 "
              f"→ {win} (P6: ≥+1.0 判胜)", flush=True)
    if soc:
        m50 = np.mean([x['acc'] for x in soc]) * 100
        goal = "✓ 达成" if m50 > 50 else f"差 {50 - m50:.2f} 点"
        print(f"  【目标线】50%: 当前 {m50:.2f} — {goal}", flush=True)
        fm = fold_mean(soc, done, "dame-society", tag, n_subjects)
        fm_mean = float(np.mean(list(fm.values()))) * 100
        goal2 = "✓ 达成" if fm_mean > 50 else f"差 {50 - fm_mean:.2f} 点"
        print(f"  【折级种子平均】{fm_mean:.2f} — {goal2} (n={len(fm)} 折)",
              flush=True)
    with open(os.path.join(M.RESULTS_DIR, "v11a_society_iterations.jsonl"),
              "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "tag": tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "subjects": n_subjects,
            "stats": {k: {kk: vv for kk, vv in v.items() if kk != "entries"}
                      for k, v in stats.items()},
        }, ensure_ascii=False) + "\n")
    print("[iter log] v11a_society_iterations.jsonl")


# =========================================================================
# 6. Main
# =========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="smoke: 2 被试, 1 种子, 5 epochs")
    ap.add_argument("--fast", type=int, default=0, help="前 N 被试")
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--models", type=str, default=None, help="逗号分隔臂列表")
    ap.add_argument("--tag", type=str, default="v11a_dame_society_v4")
    args = ap.parse_args()
    if args.quick:
        args.subjects, args.seeds, args.epochs = 2, 1, 5
        args.tag += "_quick"
        print("[QUICK MODE] 2 subjects, 1 seed, 5 epochs")
    if args.fast:
        args.subjects = args.fast
        print(f"[FAST MODE] {args.fast} subjects (iteration)")
    seeds = M.ALL_SEEDS[args.seed_start: args.seed_start + args.seeds]
    if not seeds:
        raise SystemExit("--seed-start 越界")
    models = args.models.split(",") if args.models else ARMS
    unknown = [m for m in models if m not in ARMS]
    if unknown:
        raise SystemExit(f"未知臂: {unknown} (可选 {ARMS})")

    X, y, subj = build_de_trials(args.subjects)
    out_path = os.path.join(M.RESULTS_DIR, f"eeg_{args.tag}_results.json")
    done = json.load(open(out_path)) if os.path.exists(out_path) else {}

    def save_fn(key, entry):
        done[key] = entry
        json.dump(done, open(out_path, "w"), indent=2)

    v10h_ref = load_v10h_ref(args.subjects)
    for seed in seeds:
        run_loso(X, y, subj, args.epochs, models, done, save_fn, args.tag,
                 args.subjects, seed)
    summarize(done, args.tag, models, args.subjects, v10h_ref)


if __name__ == "__main__":
    main()
