#!/usr/bin/env python3
"""
EEG v13b — Round 2 训练目标消融 (Codex 任务 3/4): 瓶颈直监 L_z + 监督对比
================================================================================
底座: v13a 的 fusion-vib-T2 (DE+PLV(T2)+VIB, 47.41±7.53, 种子42).
任务 3 (水循环保留情绪判别): 给瓶颈 z 加直接分类头
  L = CE_main + λ_z·CE(W_z z + b_z, y) + β(t)·KL_per-dim
  λ_z ∈ {0, 0.1, 0.3} (Codex 顺序: 先直监, 容量/ KL 后续轮)
任务 4 (跨被试共同情绪结构): 监督对比, 正样本 = 同情绪 ∧ 异被试 ∧ 异试次
  L += λ_c·SupCon(h_f), 投影头 64 维 τ=0.1, λ_c 预热 1/3
  C0 = 原采样器无对比 (≡Lz03); C1 = 被试+类别平衡采样无对比; C2 = C1+SupCon
  (Codex: 必须区分涨点来自采样器还是损失 — C2 需稳超 C1 才留对比)

协议: v13a 同款 — LOSO 15 折 × 零校准 × 种子42 × 50ep × 试次级无泄漏;
  折切分与 v13a 逐位一致 (同键结构 |FULL|LOSO|tag_s{s}_seed{seed}).
缓存: results/eeg_v13b_objective_results.json; --quick 独立 tag (v5f 教训).
"""
import argparse, json, os, sys, time, warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, r"C:\Users\LENOVO\Desktop\DAME科研过程")
import eeg_v10h_dame_de as V10
import eeg_v5_coupling_experiment as C5
import eeg_v13a_input_ablation as V13

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print(f"[v13b-obj] Device: {C5.DEVICE}")

D_PLV, D_DE, D_HID, K_LAT = V13.D_PLV, V13.D_DE, V13.D_HID, V13.K_LAT
SEGS = V13.SEGS
BETA_MAX = 0.2
WARM_FRAC = 1 / 3
EPOCHS = 50
BS = 128
LR = 1e-3
TAU_C = 0.1
PROJ_D = 64
ARMS = ["Lz0", "Lz01", "Lz03", "C1", "C2"]
LZ_OF = {"Lz0": 0.0, "Lz01": 0.1, "Lz03": 0.3, "C1": 0.3, "C2": 0.3}


# =========================================================================
# 1. 数据: 与 v13a/v10h 同折切分, 额外保留试次号 (对比正样本需"异试次")
# =========================================================================
def _build(n_subjects):
    import eeg_v8b_within_sanity as V8
    X, y, subj, sess, trial = V8.load_official_de_trial(n_subjects)
    X = X.astype(np.float64)
    for s in np.unique(subj):
        m = subj == s
        mu, sd = X[m].mean(0), X[m].std(0) + 1e-8
        X[m] = (X[m] - mu) / sd
    keys = np.unique(np.stack([subj, sess, trial], 1), axis=0)
    seqs, ys, sids, tids = [], [], [], []
    for k in keys:
        m = (subj == k[0]) & (sess == k[1]) & (trial == k[2])
        seqs.append(torch.from_numpy(X[m].astype(np.float32)))
        ys.append(y[m][0])
        sids.append(k[0])
        tids.append(k[2])
    lens = torch.tensor([s.size(0) for s in seqs])
    Tmax = int(lens.max())
    Xseq = torch.zeros(len(seqs), Tmax, D_DE)
    for i, s in enumerate(seqs):
        Xseq[i, :s.size(0)] = s
    Xmean = Xseq.sum(1) / lens.unsqueeze(1)
    # raw 对齐 (与 v10h build_hometurf 同法)
    Xr, yr, _pr, _pairr, widr = C5.load_raw_with_pairs(n_subjects)
    raw_key = (widr[:, 0].long() * 100 + (widr[:, 1].long() - 1) * 24
               + widr[:, 2].long()).numpy()
    first_row = {}
    for j, k in enumerate(raw_key):
        if k not in first_row:
            first_row[k] = j
    Xraw = torch.zeros(len(keys), 62, 800)
    for i in range(len(keys)):
        k = int(keys[i, 0] * 100 + keys[i, 2])
        if k not in first_row:
            raise RuntimeError(f"[v13b] raw 对齐失败: {k}")
        Xraw[i] = Xr[first_row[k]]
    print(f"[v13b-home] {len(keys)} 试次 | 标签分布 "
          f"{dict(zip(*np.unique(np.array(ys), return_counts=True)))}",
          flush=True)
    return Xmean, Xraw, np.array(ys), np.array(sids), np.array(tids)


# =========================================================================
# 2. 模型: v13a FusionModel + z 直监头 + 对比投影头
# =========================================================================
class ObjModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.plv_enc = nn.Sequential(nn.Linear(D_PLV, D_HID), nn.GELU())
        self.de_enc = nn.Sequential(nn.Linear(D_DE, D_HID), nn.GELU())
        self.vib = V13.VIB(2 * D_HID, K_LAT)
        self.z_head = nn.Linear(K_LAT, 4)          # Task 3: 瓶颈直监头
        self.proj = nn.Sequential(nn.Linear(2 * D_HID, PROJ_D))   # Task 4
        self.head = nn.Sequential(
            nn.LayerNorm(K_LAT), nn.Linear(K_LAT, 128), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(128, 4))

    def forward(self, h_plv, x_de, return_hf=False):
        hp = self.plv_enc(h_plv)
        hd = self.de_enc(x_de)
        hf = torch.cat([hp, hd], -1)
        z, kl = self.vib(hf)
        logits = self.head(z)
        out = (logits, z, kl)
        if return_hf:
            out = out + (hf,)
        return out


def beta_of(ep, total):
    return BETA_MAX * min(1.0, ep / max(1, int(total * WARM_FRAC)))


def supcon_loss(u, yb, sb, tb, tau=TAU_C):
    """监督对比: 正样本 = 同情绪 ∧ 异被试 ∧ 异试次 (批内)."""
    u = F.normalize(u, dim=1)
    sim = u @ u.T / tau
    eye = torch.eye(len(u), device=u.device, dtype=torch.bool)
    pos = (yb[:, None] == yb[None, :]) & (sb[:, None] != sb[None, :]) \
        & (tb[:, None] != tb[None, :]) & ~eye
    has_pos = pos.any(1)
    if has_pos.sum() == 0:
        return torch.tensor(0.0, device=u.device)
    loss = torch.tensor(0.0, device=u.device)
    n = 0
    for i in range(len(u)):
        if not has_pos[i]:
            continue
        pi = pos[i]
        neg = (~pi) & ~eye[i]
        if neg.sum() == 0:
            continue
        num = torch.logsumexp(sim[i, pi], 0)
        den = torch.logsumexp(torch.cat([sim[i, pi], sim[i, neg]]), 0)
        loss = loss - (num - den)
        n += 1
    return loss / max(1, n)


def balanced_batch(idx_by_key, subj_arr, trial_arr, y_arr, n_subj_pick=4,
                   n_trial=4, seed=None):
    """4 被试 × 4 类 × 4 试次 = 64; 返回行索引 + 被试/试次/标签数组."""
    rng = np.random.default_rng(seed)
    tr_subjs = np.unique(subj_arr)
    picks = []
    subs = list(rng.choice(tr_subjs, size=min(n_subj_pick, len(tr_subjs)),
                           replace=False))
    for s in subs:
        for c in range(4):
            pool = [i for i in range(len(y_arr))
                    if subj_arr[i] == s and y_arr[i] == c]
            if len(pool) < n_trial:
                pool = pool * (n_trial // max(1, len(pool)) + 1)
            picks.extend(rng.choice(pool, size=n_trial, replace=False))
    idx = np.array(picks)
    rng.shuffle(idx)
    return idx, subj_arr[idx], trial_arr[idx], y_arr[idx]


def train_obj(model, Ptr, Dtr, ytr, subj_tr, trial_tr, epochs, seed,
              lz, use_supcon, use_bal):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    n = Ptr.size(0)
    y_np = ytr.numpy()
    subj_np = subj_tr
    trial_np = trial_tr
    lam_c = 0.1
    for ep in range(epochs):
        model.train()
        beta = beta_of(ep, epochs)
        lam_t = lam_c * min(1.0, ep / max(1, int(epochs * WARM_FRAC)))
        if use_bal:
            batches = [balanced_batch(None, subj_np, trial_np, y_np,
                                      seed=seed * 1000 + ep)
                       for _ in range(max(1, n // 64))]
        else:
            batches = [(torch.randperm(n)[i:i + BS], subj_np, trial_np, y_np)
                       for i in range(0, n, BS)]
        for bi, _sb, _tb, _yb in batches:
            pb = Ptr[bi].to(C5.DEVICE)
            db = Dtr[bi].to(C5.DEVICE)
            yb = torch.from_numpy(y_np[bi]).long().to(C5.DEVICE)
            logits, z, kl, hf = model(pb, db, return_hf=True)
            loss = F.cross_entropy(logits, yb, label_smoothing=0.1)
            if lz > 0:
                loss = loss + lz * F.cross_entropy(model.z_head(z), yb)
            loss = loss + beta * kl
            if use_supcon:
                sb = torch.from_numpy(subj_np[bi]).long().to(C5.DEVICE)
                tb = torch.from_numpy(trial_np[bi]).long().to(C5.DEVICE)
                loss = loss + lam_t * supcon_loss(model.proj(hf), yb, sb, tb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()


@torch.no_grad()
def predict_obj(model, Pte, Dte, bs=256):
    outs = []
    for i in range(0, Pte.size(0), bs):
        pb = Pte[i:i + bs].to(C5.DEVICE)
        db = Dte[i:i + bs].to(C5.DEVICE)
        outs.append(F.softmax(model(pb, db)[0], -1).cpu())
    return torch.cat(outs)


# =========================================================================
# 3. 折驱动
# =========================================================================
def run_fold(Xmean, Xraw, y, subj, trial, tr, te, cfg, int_seed, epochs,
             done, save_fn):
    ytr = torch.from_numpy(y[tr]).long()
    yte = y[te]
    Dtr = Xmean[tr].float()
    Dte = Xmean[te].float()
    subj_tr = subj[tr]
    trial_tr = trial[tr]
    with torch.no_grad():
        reg = V13.region_signal(Xraw.to(C5.DEVICE))
        Ptr = V13.plv_timescale(reg[tr], SEGS["T2"]).cpu()
        Pte = V13.plv_timescale(reg[te], SEGS["T2"]).cpu()
    del reg
    torch.cuda.empty_cache()
    for arm in ARMS:
        key = f"{arm}|FULL|LOSO|{cfg}"
        if key in done:
            print(f"  [skip] {key} (done)", flush=True)
            continue
        t0 = time.time()
        torch.manual_seed(int_seed)
        np.random.seed(int_seed)
        model = ObjModel().to(C5.DEVICE)
        train_obj(model, Ptr, Dtr, ytr, subj_tr, trial_tr, epochs, int_seed,
                  LZ_OF[arm], use_supcon=(arm == "C2"),
                  use_bal=(arm in ("C1", "C2")))
        probs = predict_obj(model, Pte, Dte)
        pred = probs.argmax(1).numpy()
        entry = {"acc": float((pred == yte).mean())}
        save_fn(key, entry)
        print(f"  [{key}] acc {entry['acc'] * 100:5.1f}% "
              f"| {time.time() - t0:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()


def summarize(done, cfg):
    print(f"\n{'=' * 70}\nV13B OBJECTIVE ABLATION ({cfg})\n{'=' * 70}")
    for arm in ARMS:
        entries = [v for k_, v in done.items()
                   if k_.startswith(f"{arm}|FULL|LOSO|{cfg}")]
        if entries:
            accs = np.array([e["acc"] for e in entries]) * 100
            print(f"  {arm:<6} {accs.mean():6.2f} ± {accs.std(ddof=1):.2f} "
                  f"(n={len(accs)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--fast", type=int, default=0)
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--tag", type=str, default="v13b_objective")
    args = ap.parse_args()
    if args.quick:
        args.subjects, args.epochs = 2, 3
        args.tag += "_quick"
        print("[QUICK MODE] 2 subjects, 3 epochs")
    if args.fast:
        args.subjects = args.fast
    seeds = C5.ALL_SEEDS[args.seed_start: args.seed_start + args.seeds]
    if not seeds:
        raise SystemExit("--seed-start 越界")

    Xmean, Xraw, y, subj, trial = _build(args.subjects)
    out_path = os.path.join(C5.RESULTS_DIR, f"eeg_{args.tag}_results.json")
    done = json.load(open(out_path)) if os.path.exists(out_path) else {}

    def save_fn(key, entry):
        done[key] = entry
        json.dump(done, open(out_path, "w"), indent=2)

    for seed in seeds:
        for s in range(args.subjects):
            te = subj == s
            tr = ~te
            cfg = f"{args.tag}_s{s}_seed{seed}"
            run_fold(Xmean, Xraw, y, subj, trial, tr, te, cfg, seed,
                     args.epochs, done, save_fn)
    summarize(done, args.tag)


if __name__ == "__main__":
    main()
