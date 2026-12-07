#!/usr/bin/env python3
"""
EEG v10g — 类感知新 DAME × 纯标签预测, 修复版 (精确原型 + MLP 头 + 塌缩诊断)
==================================================================================
动机 (2026-09-01): v10f 定案 (T 协议) — 类感知 DAME 24.5 vs 朴素 LSTM 31.6
  (-7.1, p=0.000), 熵卡在 1.37 ≈ 均匀分布. 诊断: 这不是"结构负担", 是训练没
  建立 — 两个病灶:
    ① EMA 原型 (decay 0.9) 滞后 → 类共性建立在陈旧原型上 → 相似度分类梯度弱
       → 编码器更慢 → 死循环;
    ② 纯相似度分类 (Z 与 4 个类共性的点积) 比 MLP 头弱得多 — 要求 Z 线性
       可分, 过强约束. 用户 spec 说"加一个分类层", 未限定必须相似度 — 实现
       选型失误.
  本文件修复 (其余与 v10f 完全同构, 忠实用户 spec):
    ① 原型 = 每 epoch 精确全训练集类感知均值 (无滞后, 无梯度);
    ② 分类层 = 两层 MLP 头吃融合精华 Zf; 相似度 CE 保留为**对齐情绪特征损失**
       (λ_align=1.0) — 用户"互助社会对齐情绪特征损失, 让水循环提取的共性是
       共性情绪"的显式条款: 样本 Z 仍被拉向本类共性, 但分类不再受限于它;
    ③ 塌缩诊断: 每 10 epoch 打印 4 个类共性的两两余弦 (趋近 1 = 塌缩),
       终值落盘 — 直接区分"架构塌缩" vs "训练建立".

架构 (用户 spec, 与 v10f 同): 蒸发(编码器→Z+γ+被试对齐)→降水(每类一个跨被试
  共性 C_c, 查询 q_c)→回流(固定序不动点, β 被试占比)→精华融合(Z+tanh(W₃·att·C))
  →MLP 软分类; 自监督 = 下一窗耦合本征 (防偷懒). DE 完全不出场 (用户指令).
  任务 = 纯标签预测: 试次开头 K∈{1,4}s 动态 PLV → 该试次情绪 4 分类.
  两坑/协议/臂/判读 与 v10f 完全一致 (T 试次级 GroupKFold(5)×3 种子 +
  LOSO 15 折; 与 v10c/v10f 同折同种子, 跨文件配对合法).
"""
import argparse, json, os, sys, time, warnings
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import ttest_rel
from sklearn.model_selection import StratifiedGroupKFold

import eeg_v5_coupling_experiment as M

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print(f"[v10g-dame-fix] Device: {M.DEVICE}")

R = len(M.REGION_GROUPS)
PI, PJ = M.make_pairs(R)
P = len(PI)
NB = M.N_BANDS
D_IN = NB * P                            # 330
BS = 128
N_CLS = 4
FS = M.FS_TARGET
K_MAIN = [1.0, 4.0]
K_FAST = [1.0, 2.0, 4.0]
LAM_SS = 1.0
LAM_ALIGN = 1.0                          # 对齐情绪特征损失权重 (互助社会条款)

ARMS = ["marginal", "persist", "static-plv-mlp", "dyn-plv-lstm", "raw-cnn",
        "dame-dual", "dame-ce"]


# =========================================================================
# 1. 数据集 (与 v10f 同)
# =========================================================================
def build_transition_dataset(n_subjects):
    X, y, subj, pair_idx, wid = M.load_raw_with_pairs(n_subjects)
    a_idx = pair_idx[:, 0].long()
    b_idx = pair_idx[:, 1].long()
    gid = (wid[b_idx, 0] * 100 + wid[b_idx, 1] * 24 + wid[b_idx, 2]).numpy()
    print(f"[v10g-data] {len(a_idx)} 试次 (非首试次) | 情绪分布 "
          f"{Counter(y[b_idx].tolist())}", flush=True)
    by_trial = defaultdict(list)
    for i in range(len(wid)):
        by_trial[(int(wid[i, 0]), int(wid[i, 1]), int(wid[i, 2]))].append(i)
    next_idx = []
    for i in range(len(b_idx)):
        key = (int(wid[b_idx[i], 0]), int(wid[b_idx[i], 1]),
               int(wid[b_idx[i], 2]))
        ks = sorted(by_trial[key])
        next_idx.append(ks[1] if len(ks) >= 2 else ks[0])
    return (X[b_idx], y[b_idx].numpy(), y[a_idx].numpy(), gid,
            subj[b_idx].numpy(), X[torch.tensor(next_idx)])


# =========================================================================
# 2. 动态 PLV 预计算 (与 v10f 共用缓存)
# =========================================================================
@torch.no_grad()
def precompute_plv(Xb, Xnext, n_subjects):
    out = {}
    cache = os.path.join(M.RESULTS_DIR, f"plv_onset_cache_{n_subjects}.npz")
    d = np.load(cache)
    for k in set(K_MAIN) | set(K_FAST):
        out[k] = torch.from_numpy(d[f"k{int(k * 10):02d}"])
    nxt_cache = os.path.join(M.RESULTS_DIR, f"plv_next_cache_{n_subjects}.npz")
    out["next"] = torch.from_numpy(np.load(nxt_cache)["plv_next"])
    print(f"[plv] 缓存就绪 (onset + next)", flush=True)
    return out


# =========================================================================
# 3. 模型 — 类感知新 DAME 修复版
# =========================================================================
def _mlp(d_in, d_hid=256, n_out=N_CLS):
    return nn.Sequential(nn.Linear(d_in, d_hid), nn.ReLU(),
                         nn.Linear(d_hid, d_hid), nn.ReLU(), nn.Linear(d_hid, n_out))


class DynPLVLSTM(nn.Module):
    def __init__(self, d_in=D_IN, h=64):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, h), nn.ReLU())
        self.lstm = nn.LSTM(h, h, batch_first=True)
        self.head = nn.Linear(h, N_CLS)

    def forward(self, x):
        h, _ = self.lstm(self.proj(x))
        return self.head(h[:, -1])


class RawCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(62, 32, kernel_size=25, stride=5), nn.BatchNorm1d(32),
            nn.GELU(), nn.Conv1d(32, 64, kernel_size=9), nn.BatchNorm1d(64),
            nn.GELU(), nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.head = nn.Linear(64, N_CLS)

    def forward(self, x):
        return self.head(self.conv(x))


class DAME_fixed(nn.Module):
    """类感知 DAME 修复版: 蒸发→降水(每类一个共性)→固定序回流→精华融合
    →MLP 软分类 + 相似度对齐损失. 修复①精确原型 ②MLP 分类头."""

    def __init__(self, n_subj=15, D=128, K_fp=3, use_ss=True):
        super().__init__()
        self.D, self.K_fp, self.use_ss = D, K_fp, use_ss
        self.n_subj = n_subj
        W_inc = torch.zeros(P, R)
        for e, (i, j) in enumerate(zip(PI, PJ)):
            W_inc[e, i] += 1.0
            W_inc[e, j] += 1.0
        W_inc /= W_inc.sum(0, keepdim=True).clamp(min=1e-8)
        self.register_buffer('W_inc', W_inc)
        self.edge_proj = nn.Linear(NB, D)
        self.gru = nn.GRU(D, D, batch_first=True)
        self.region_att = nn.Parameter(torch.zeros(R))           # 互助社会: 脑区占比
        self.proj_s = nn.Embedding(n_subj, D)
        nn.init.zeros_(self.proj_s.weight)
        self.q_c = nn.Parameter(torch.randn(N_CLS, D) * 0.02)    # 降水: 类查询
        self.w1 = nn.Linear(D, D)
        self.w2 = nn.Linear(D, D)
        self.w3 = nn.Linear(D, D)                                # 精华融合
        self.subj_beta = nn.Parameter(torch.zeros(n_subj))       # 互助社会: 被试占比
        self.tau = nn.Parameter(torch.tensor(1.0))
        self.head = nn.Sequential(nn.Linear(D, D), nn.GELU(),
                                  nn.Linear(D, N_CLS))           # 修复②: MLP 分类头
        if use_ss:
            self.plv_dec = nn.Sequential(nn.Linear(D, D), nn.ReLU(),
                                         nn.Linear(D, D_IN))
        self.C_star = None

    def encode(self, x, subj_ids=None):
        B, T = x.size(0), x.size(1)
        xe = self.edge_proj(x.view(B, T, NB, P).permute(0, 1, 3, 2)
                            .contiguous())
        xe = torch.einsum('btpd,pr->btrd', xe, self.W_inc)
        g = torch.softmax(self.region_att, 0)
        xs = torch.einsum('btrd,r->btd', xe, g)
        Z, _ = self.gru(xs)
        Z = Z[:, -1]
        if subj_ids is not None:
            Z = Z + self.proj_s(subj_ids)
        return Z

    def precipitate(self, protos):
        S, C, D = protos.shape
        w = torch.softmax((self.q_c.unsqueeze(0) * protos).sum(-1)
                          / np.sqrt(D), dim=0)                   # (S, C)
        return (w.unsqueeze(-1) * protos).sum(0)

    def fixed_point(self, protos):
        C = self.precipitate(protos)
        S = protos.size(0)
        beta = torch.tanh(self.subj_beta[:S])
        order = torch.arange(S, device=protos.device)
        for _ in range(self.K_fp):
            C_prev = C.clone()
            for s in order:
                C = C + beta[s] * torch.tanh(self.w1(C) + self.w2(protos[s]))
            if (C - C_prev).norm() < 1e-3:
                break
        return C

    def readout(self, Z, C_star):
        """精华融合 → MLP 分类 + 相似度 logits (对齐损失用)."""
        C_n = F.normalize(C_star, dim=-1)
        att = torch.softmax((Z @ C_n.T) / np.sqrt(self.D), dim=-1)
        Zf = Z + torch.tanh(self.w3(att @ C_star))
        return self.head(Zf), (Z @ C_n.T) / self.tau, Zf

    def forward(self, x, subj_ids, C_star):
        Z = self.encode(x, subj_ids)
        logits, sim_logits, Zf = self.readout(Z, C_star)
        if self.use_ss:
            return logits, sim_logits, self.plv_dec(Zf)
        return logits, sim_logits


@torch.no_grad()
def compute_protos(model, Xtr, ytr, subj_tr):
    """修复①: 每 epoch 精确全训练集类感知原型 (无梯度, 无滞后)."""
    present = torch.unique(subj_tr)
    Zs, ys = [], []
    for i in range(0, Xtr.size(0), 256):
        sb = subj_tr[i:i + 256].to(M.DEVICE)
        Zs.append(model.encode(Xtr[i:i + 256].to(M.DEVICE), sb))
        ys.append(ytr[i:i + 256])
    Z, Y = torch.cat(Zs), torch.cat(ys).to(M.DEVICE)
    subj_dev = subj_tr.to(M.DEVICE)

    def safe_mean(mask):
        v = Z[mask]
        return v.mean(0) if len(v) else torch.zeros(model.D, device=Z.device)

    return torch.stack([torch.stack(
        [safe_mean((subj_dev == s) & (Y == c)) for c in range(N_CLS)])
        for s in present])


def train_dame(model, Xtr, ytr, tgt_z_tr, subj_tr, epochs, seed):
    """CE(MLP头) + λ_align·CE(相似度对齐) + SS-MSE. 精确原型每 epoch 重算."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    tgt_g = tgt_z_tr.to(M.DEVICE)
    model.train()
    n = Xtr.size(0)
    for ep in range(epochs):
        protos = compute_protos(model, Xtr, ytr, subj_tr)    # 精确, 无梯度
        C_star = model.fixed_point(protos)                   # 有梯度
        if ep % 10 == 0 or ep == epochs - 1:                 # 塌缩诊断
            Cn = F.normalize(C_star, dim=-1)
            sim = (Cn @ Cn.T).abs()
            off = sim[~torch.eye(N_CLS, dtype=torch.bool, device=sim.device)]
            print(f"    [dame] ep{ep + 1} 类共性两两|cos| max {off.max():.3f} "
                  f"mean {off.mean():.3f} (→1 = 塌缩)", flush=True)
        idx = torch.randperm(n)
        for i in range(0, n, BS):
            bi = idx[i:i + BS]
            xb = Xtr[bi].to(M.DEVICE)
            sb = subj_tr[bi].to(M.DEVICE)
            yb = ytr[bi].to(M.DEVICE)
            Z = model.encode(xb, sb)
            logits, sim_logits, Zf = model.readout(Z, C_star)
            loss = F.cross_entropy(logits, yb, label_smoothing=0.1) \
                + LAM_ALIGN * F.cross_entropy(sim_logits, yb)
            if model.use_ss:
                loss = loss + LAM_SS * F.mse_loss(model.plv_dec(Zf), tgt_g[bi])
            opt.zero_grad()
            # C_star 子图每 epoch 算一次并被所有 batch 共享 — retain 使梯度
            # 跨 batch 累积到 q_c/w1/w2/β (子图极小, 无内存负担)
            loss.backward(retain_graph=True)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


@torch.no_grad()
def compute_C_star(model, Xtr, ytr, subj_tr):
    model.eval()
    protos = compute_protos(model, Xtr, ytr, subj_tr)
    model.C_star = model.fixed_point(protos)


def train_plain(model, Xtr, ytr, epochs, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    model.train()
    n = Xtr.size(0)
    for _ in range(epochs):
        idx = torch.randperm(n)
        for i in range(0, n, BS):
            xb = Xtr[idx[i:i + BS]].to(M.DEVICE)
            yb = ytr[idx[i:i + BS]].to(M.DEVICE)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb, label_smoothing=0.1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


@torch.no_grad()
def predict_arm(arm, model, Xte, subj_te=None):
    model.eval()
    probs, ss_pred = [], []
    for i in range(0, Xte.size(0), 256):
        xb = Xte[i:i + 256].to(M.DEVICE)
        if arm.startswith("dame"):
            sb = subj_te[i:i + 256].to(M.DEVICE)
            if model.use_ss:
                logits, _, pred = model(xb, sb, model.C_star)
                ss_pred.append(pred.cpu())
            else:
                logits, _ = model(xb, sb, model.C_star)
        else:
            logits = model(xb)
        probs.append(torch.softmax(logits, -1).cpu())
    return torch.cat(probs), (torch.cat(ss_pred) if ss_pred else None)


# =========================================================================
# 4. 协议执行 (与 v10f 同构)
# =========================================================================
def run_fold(arms, plv_feats, Xb_raw, tgt_next, y_lab, y_cur, subj_a,
             tr, te, cfg, int_seed, epochs, n_subj, done, save_fn, proto):
    res = {}
    tr_t, te_t = torch.from_numpy(tr), torch.from_numpy(te)
    marginal = Counter(y_lab[tr]).most_common(1)[0][1] / len(tr)
    persist = float((y_cur[te] == y_lab[te]).mean())
    res["marginal"] = {"acc": marginal}
    res["persist"] = {"acc": persist}
    ytr = torch.from_numpy(y_lab[tr]).long()
    yte = y_lab[te]
    subj_tr = torch.from_numpy(subj_a[tr]).long()
    subj_te = torch.from_numpy(subj_a[te]).long()
    tgt_raw = tgt_next[tr_t]
    mu, sd = tgt_raw.mean(0, keepdim=True), tgt_raw.std(0, keepdim=True) + 1e-8
    tgt_z = (tgt_raw - mu) / sd

    for K in set(K_MAIN) | set(K_FAST):
        T_k = int(K * FS)
        plv = plv_feats[K]
        Xdyn = plv.permute(0, 3, 1, 2).reshape(-1, plv.size(-1), D_IN)
        Xstat = plv.mean(-1).permute(0, 2, 1).reshape(-1, D_IN)
        for arm in arms:
            if arm in ("marginal", "persist"):
                continue
            if arm.startswith("dame") and K not in K_MAIN:
                continue
            key = f"{arm}|K{K}|{proto}|{cfg}"
            if key in done:
                print(f"  [skip] {key} (done)", flush=True)
                res[(K, arm)] = done[key]
                continue
            t0 = time.time()
            torch.manual_seed(int_seed); np.random.seed(int_seed)
            entry = {}
            if arm == "static-plv-mlp":
                model = _mlp(D_IN).to(M.DEVICE)
                model = train_plain(model, Xstat[tr_t], ytr, epochs, int_seed)
                probs, _ = predict_arm(arm, model, Xstat[te_t])
            elif arm == "dyn-plv-lstm":
                model = DynPLVLSTM().to(M.DEVICE)
                model = train_plain(model, Xdyn[tr_t], ytr, epochs, int_seed)
                probs, _ = predict_arm(arm, model, Xdyn[te_t])
            elif arm == "raw-cnn":
                model = RawCNN().to(M.DEVICE)
                model = train_plain(model, Xb_raw[tr_t][:, :, :T_k].to(M.DEVICE),
                                    ytr, epochs, int_seed)
                probs, _ = predict_arm(arm, model,
                                       Xb_raw[te_t][:, :, :T_k].to(M.DEVICE))
            else:  # dame-dual / dame-ce
                model = DAME_fixed(n_subj=n_subj, use_ss=(arm == "dame-dual")) \
                    .to(M.DEVICE)
                model = train_dame(model, Xdyn[tr_t], ytr, tgt_z, subj_tr,
                                   epochs, int_seed)
                compute_C_star(model, Xdyn[tr_t], ytr, subj_tr)
                probs, ss_pred = predict_arm(arm, model, Xdyn[te_t], subj_te)
                if arm == "dame-dual":
                    tgt_te_z = (tgt_next[te_t] - mu) / sd
                    n_e = min(256, ss_pred.size(0))
                    entry["ss_mse"] = float(F.mse_loss(
                        ss_pred[:n_e], tgt_te_z[:n_e]).item())
                entry["region_importance"] = {
                    name: float(v) for name, v in zip(
                        M.REGION_NAMES, torch.softmax(model.region_att, 0).tolist())}
                entry["subject_importance"] = torch.softmax(
                    model.subj_beta, 0).tolist()
            del model
            torch.cuda.empty_cache()
            pred = probs.argmax(1).numpy()
            entry.update({"acc": float((pred == yte).mean()),
                          "entropy": float(-(probs * probs.clamp(min=1e-12).log())
                                           .sum(-1).mean())})
            save_fn(key, entry)
            res[(K, arm)] = entry
            print(f"  [{key}] acc {entry['acc'] * 100:5.1f}% | "
                  f"H {entry['entropy']:.3f} | {time.time() - t0:.0f}s", flush=True)
    return res


def run_proto(plv_feats, Xb_raw, tgt_next, y_lab, y_cur, gid, subj_a, seeds,
              epochs, n_subj, done, save_fn, proto):
    all_res = defaultdict(list)
    if proto == "T":
        print(f"\n{'=' * 66}\nT 协议 — 试次级 GroupKFold(5) × {len(seeds)} 种子"
              f"\n{'=' * 66}", flush=True)
        for seed in seeds:
            sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            for fi, (tr, te) in enumerate(
                    sgk.split(np.zeros(len(y_lab)), y_lab, gid)):
                r = run_fold(ARMS, plv_feats, Xb_raw, tgt_next, y_lab, y_cur,
                             subj_a, tr, te, f"{seed}_f{fi}", seed, epochs,
                             n_subj, done, save_fn, "T")
                for k, v in r.items():
                    all_res[k].append(v)
    else:
        print(f"\n{'=' * 66}\nLOSO 协议 — 15 折未见被试 (DAME 主场)\n{'=' * 66}",
              flush=True)
        for s in range(int(subj_a.max()) + 1):
            te = subj_a == s
            tr = ~te
            r = run_fold(ARMS, plv_feats, Xb_raw, tgt_next, y_lab, y_cur,
                         subj_a, tr, te, f"L_s{s}", 42, epochs, n_subj,
                         done, save_fn, "LOSO")
            for k, v in r.items():
                all_res[k].append(v)
    return all_res


# =========================================================================
# 5. 汇总 (与 v10f 同构)
# =========================================================================
def load_v10c_ref(n_subj):
    fname = ("eeg_v10c_onset_switch_quick_results.json" if n_subj < 15
             else "eeg_v10c_onset_switch_results.json")
    path = os.path.join(M.RESULTS_DIR, fname)
    if not os.path.exists(path):
        print(f"  [ref] {fname} 不存在", flush=True)
        return {}
    d = json.load(open(path))
    ref = defaultdict(dict)
    for k, v in d.items():
        if not (isinstance(k, str) and k.startswith("dyn-plv-ss|")):
            continue
        parts = k.split("|")
        if len(parts) != 4:
            continue
        arm, Kstr, proto, cfg = parts
        ref[(float(Kstr[1:]), proto)][cfg] = v["acc"]
    print(f"  [ref] v10c dyn-plv-ss 载入: {sum(len(v) for v in ref.values())} 配置",
          flush=True)
    return ref


def summarize(all_res, v10c_ref, proto):
    print(f"\n{'=' * 66}\nV10G SUMMARY — {proto} (DAME 修复版 × 纯标签预测)\n"
          f"{'=' * 66}", flush=True)
    acc = {"marginal": [r["acc"] for r in all_res["marginal"]],
           "persist": [r["acc"] for r in all_res["persist"]]}
    for key, v in all_res.items():
        if isinstance(key, tuple):
            K, arm = key
            acc[(K, arm)] = [r["acc"] for r in v]
    for (K, pr), cfg_acc in v10c_ref.items():
        if pr == proto:
            acc[(K, "dyn-plv-ss(v10c)")] = list(cfg_acc.values())
    print(f"  基线: marginal {np.mean(acc['marginal']) * 100:.1f} | "
          f"persist {np.mean(acc['persist']) * 100:.1f}", flush=True)
    print("  " + "".join(f"{k:>8.0f}s" for k in [1.0, 2.0, 4.0]), flush=True)
    for arm in ("static-plv-mlp", "dyn-plv-lstm", "raw-cnn", "dame-dual",
                "dame-ce", "dyn-plv-ss(v10c)"):
        row = f"  {arm:<18}"
        for K in [1.0, 2.0, 4.0]:
            v = acc.get((K, arm))
            row += f"{np.mean(v) * 100:8.1f}" if v else f"{'—':>8}"
        print(row, flush=True)
    print("--- 配对 Δ (点单位; |Δ|<1.0 = NEUTRAL; t 检验 p 仅参考) ---", flush=True)
    for K in [1.0, 4.0]:
        for a, b, label in (("dame-dual", "dyn-plv-lstm", "社会结构在纯标签的加法"),
                            ("dame-dual", "dyn-plv-ss(v10c)", "DAME 修复版 vs 精简臂")):
            va, vb = acc.get((K, a)), acc.get((K, b))
            if not (va and vb):
                continue
            c = min(len(va), len(vb))
            d = np.mean(np.array(va[:c]) - np.array(vb[:c])) * 100
            t, p = ttest_rel(va[:c], vb[:c])
            v = "NEUTRAL" if abs(d) < 1.0 else f"{a} 胜" if d > 0 else f"{b} 胜"
            print(f"  K={K}s: {a} vs {b:<16} Δ={d:+5.1f} 点 (p={p:.3f}) → {v} "
                  f"[{label}]", flush=True)
    va, vb = acc.get((4.0, "dame-dual")), acc.get((4.0, "dame-ce"))
    if va and vb:
        c = min(len(va), len(vb))
        d = np.mean(np.array(va[:c]) - np.array(vb[:c])) * 100
        t, p = ttest_rel(va[:c], vb[:c])
        v = "NEUTRAL" if abs(d) < 1.0 else "dame-dual 胜" if d > 0 else "dame-ce 胜"
        print(f"  K=4s: dame-dual vs dame-ce Δ={d:+5.1f} 点 (p={p:.3f}) → {v} "
              f"[自监督防偷懒]", flush=True)
    regs, subs = [], []
    for r in all_res.get((4.0, "dame-dual"), []):
        if "region_importance" in r:
            regs.append(r["region_importance"])
            subs.append(r["subject_importance"])
    if regs:
        rm = {k: np.mean([x[k] for x in regs]) for k in regs[0]}
        top = sorted(rm.items(), key=lambda kv: -kv[1])[:4]
        print(f"  互助社会脑区占比 (γ, 前 4): "
              f"{', '.join(f'{k}:{v:.3f}' for k, v in top)}", flush=True)
        sm = np.mean(subs, 0)
        print(f"  被试占比 (β, 均): {', '.join(f'{v:.3f}' for v in sm)}",
              flush=True)
    sse = [r["ss_mse"] for r in all_res.get((4.0, "dame-dual"), [])
           if "ss_mse" in r]
    if sse:
        print(f"  自监督 engagement (z MSE): {np.mean(sse):.3f} (≈1=未学, <0.7=咬上)",
              flush=True)
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="smoke: 5 被试, 10ep (tag 加 _quick)")
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--protocol", type=str, default="both",
                    choices=["T", "LOSO", "both"])
    ap.add_argument("--tag", type=str, default="v10g_dame_fix")
    args = ap.parse_args()
    if args.quick:
        args.subjects, args.epochs, args.seeds = 5, 10, 1
        args.tag += "_quick"
        print("[QUICK MODE] 5 subjects, 10ep, 1 seed (smoke)")

    n_subj = args.subjects
    out_path = os.path.join(M.RESULTS_DIR, f"eeg_{args.tag}_results.json")
    done = json.load(open(out_path)) if os.path.exists(out_path) else {}

    def save_fn(key, entry):
        done[key] = entry
        json.dump(done, open(out_path, "w"), indent=2, ensure_ascii=False)

    t0 = time.time()
    Xb, y_lab, y_cur, gid, subj_a, Xnext = build_transition_dataset(n_subj)
    plv_feats = precompute_plv(Xb, Xnext, n_subj)
    tgt_next = plv_feats["next"].mean(-1).permute(0, 2, 1).reshape(-1, D_IN)
    del Xnext
    print(f"[v10g] 特征就绪 | prep {time.time() - t0:.0f}s", flush=True)
    v10c_ref = load_v10c_ref(n_subj)

    summaries = {}
    if args.protocol in ("T", "both"):
        res = run_proto(plv_feats, Xb, tgt_next, y_lab, y_cur, gid, subj_a,
                        list(range(args.seeds)), args.epochs, n_subj,
                        done, save_fn, "T")
        acc = summarize(res, v10c_ref, "T")
        summaries["T"] = {"acc": {
            f"K{k}_{a}": (float(np.mean(v)), float(np.std(v)))
            for key, v in acc.items() if isinstance(key, tuple)
            for (k, a) in [key]}}
    if args.protocol in ("LOSO", "both"):
        res = run_proto(plv_feats, Xb, tgt_next, y_lab, y_cur, gid, subj_a,
                        None, args.epochs, n_subj, done, save_fn, "LOSO")
        acc = summarize(res, v10c_ref, "LOSO")
        summaries["LOSO"] = {"acc": {
            f"K{k}_{a}": (float(np.mean(v)), float(np.std(v)))
            for key, v in acc.items() if isinstance(key, tuple)
            for (k, a) in [key]}}
    done["_summaries"] = summaries
    json.dump(done, open(out_path, "w"), indent=2, ensure_ascii=False)

    entry = {
        "tag": args.tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": "纯标签预测 (DAME 修复版): 精确类感知原型每 epoch 重算 + "
                    "MLP 分类头 + 相似度 CE 作对齐情绪损失(λ=1) + 塌缩诊断; "
                    "其余与 v10f 完全同构 (类感知共性/固定序回流/互助社会/"
                    "自监督/无DE/同折同种子).",
        "subjects": n_subj, "epochs": args.epochs, "seeds_T": args.seeds,
        "keep_rate": float((y_cur == y_lab).mean()),
        "models": {k: v for k, v in done.items() if not k.startswith("_")},
    }
    it_path = os.path.join(M.RESULTS_DIR, "v10g_dame_fix_iterations.jsonl")
    with open(it_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[v10g log] {it_path}")


if __name__ == "__main__":
    main()
