#!/usr/bin/env python3
"""
EEG v10d — 切换检测融合臂: DE + 动态 PLV (冲 60, 独立文件)
==================================================================================
动机 (2026-09-01): v10c 定案 — PLV+开头 4s 的切换检测 T 协议 ~32-33 (离 60 远;
  我此前预估 40-48 落空: v8c 的 42.5 是全试次 PLV, 只取开头 4s 丢信息); 但三个
  正面判决成立: 转换信息住新试次头部 / PLV >> 原始EEG / 自监督咬上. 已知 DE 是
  被试内最强表征 (v8b/v8d: T 协议 SVC 54.6 / MLP 58.5 / DANN 59.4). 本文件 =
  同一切换检测协议 (新试次开头 K 秒 → 新情绪, K∈{1,2,4}s — 官方 DE 为 1s 窗,
  0.5s 无 DE 对应故舍弃) + DE 臂 + DE+动态PLV 融合臂:
    de-mlp        DE 前 K 窗均值 (310) → MLP
    de-svc        DE 前 K 窗均值 → PCA+RBF-SVC
    de-full-mlp   整试次全部 DE 窗均值 → MLP (上界参照: 经典当前情绪分类,
                  校准 "开头 K 秒 vs 整试次" 的信息损失)
    fusion        [DE 前 K 窗均值 310 | 动态 PLV 展平 (T_k×330)] → MLP — 冲 60 主臂
    fusion-svc    同特征 → PCA+RBF-SVC
    PLV 参照臂    从 v10c 结果 json 直接载入 (dyn-plv-ss/static-plv-mlp,
                  K1/K2/K4) — 同标签同 gid 同种子 → 折切分逐位一致, 跨文件配对合法
  SS 不再新增 (v10c 已讲完自监督故事); 本文件只回答特征融合的精度问题.

数据事实 (已核实): 15 被试 DE 数据完整 — 37575 窗 / 15 被试 × 3 会话 × 24 试次
  全在, 与 raw 的 1035 转换对逐位对应 (5 被试缓存不完整是旧缓存 bug, 全量无碍).

两坑规避 (与 v10c 同): 坑1 试次级 GroupKFold(5) 按新试次全局 id 整组切分,
  K 变体共享同一试次绝不跨折; 坑2 边际率/保持率平凡基线, 模型不吃旧试次情绪.
  标签纪律: 标签只进最终分类 CE (SVC 同理). DE 逐被试 z (v8k 同口径).

协议: T = 3 种子 × 5 折; LOSO = 15 折. 与 v10c 完全同构同切分; 与主表
  (LOSO 情绪分类 34.37) 不同任务不可并表; 文件内/跨文件配对 Δ 为唯一口径.

判读 (P6 伞条款): 配对 Δ 点单位 (×100), |Δ|<1.0 → NEUTRAL 优先; t 检验 p 参考.
  关键裁决:
    1. fusion vs de-mlp — 动态 PLV 在 DE 之上是否做加法 (冲 60 的关键一步)
    2. de-mlp vs dyn-plv-ss(v10c) — DE vs PLV 表征在切换检测的差距
    3. fusion vs de-full — 开头 K 秒 vs 整试次的信息损失 (延迟曲线意义)
    4. 60% 追踪: fusion 各 K 的均值与 60 的距离 (T 协议)
    5. 全部训练臂必须打过 marginal 与 persist
"""
import argparse, json, os, sys, time, warnings
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import ttest_rel
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import eeg_v5_coupling_experiment as M
import eeg_v8b_within_sanity as V8

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print(f"[v10d-onset-fusion] Device: {M.DEVICE}")

R = len(M.REGION_GROUPS)
NB = M.N_BANDS
P = len(M.make_pairs(R)[0])
D_IN = NB * P                            # 330
D_DE = 310
BS = 128
N_CLS = 4
KSEC = [1.0, 2.0, 4.0]                  # 官方 DE 1s 窗 → 0.5s 无对应

ARMS = ["marginal", "persist", "de-mlp", "de-svc", "de-full-mlp",
        "fusion", "fusion-svc"]
REF_PLV = ["dyn-plv-ss", "static-plv-mlp"]        # 从 v10c 载入


# =========================================================================
# 1. 转换数据集 + DE onset 特征 (与 v10c 同折同种子)
# =========================================================================
def build_transition_dataset(n_subjects):
    X, y, subj, pair_idx, wid = M.load_raw_with_pairs(n_subjects)
    a_idx = pair_idx[:, 0].long()
    b_idx = pair_idx[:, 1].long()
    gid = (wid[b_idx, 0] * 100 + wid[b_idx, 1] * 24 + wid[b_idx, 2]).numpy()
    b_trial = wid[b_idx, 2].numpy()                # 新试次在会话内的序号 (0-23)
    b_sess = wid[b_idx, 1].numpy()
    print(f"[v10d-data] {len(a_idx)} 转换对 | 保持率 "
          f"{(y[a_idx] == y[b_idx]).float().mean().item():.3f} | "
          f"下一标签分布 {Counter(y[b_idx].tolist())}", flush=True)
    return (X[b_idx], y[b_idx].numpy(), y[a_idx].numpy(), gid,
            subj[b_idx].numpy(), b_sess, b_trial)


def build_de_features(n_subjects, subj_a, sess_a, trial_a):
    """DE onset 特征: {K: (M,310)} 前 K 窗均值; de_full: 整试次均值. 逐被试 z."""
    X, y, subj, sess, trial = V8.load_official_de_trial(n_subjects)
    X = X.astype(np.float64)
    for s in np.unique(subj):                      # 逐被试 z (v8k 同口径)
        m = subj == s
        mu, sd = X[m].mean(0), X[m].std(0) + 1e-8
        X[m] = (X[m] - mu) / sd
    # 每个 (subj, sess, trial) 的窗按时间序排列 (loader 按序追加)
    out = {k: np.zeros((len(subj_a), D_DE), dtype=np.float32) for k in KSEC}
    de_full = np.zeros((len(subj_a), D_DE), dtype=np.float32)
    for i in range(len(subj_a)):
        m = (subj == subj_a[i]) & (sess == sess_a[i]) & (trial == trial_a[i])
        win = X[m]
        for k in KSEC:
            out[k][i] = win[:int(k)].mean(0)       # 前 K 秒 (官方 DE 1s/窗)
        de_full[i] = win.mean(0)
    print(f"[v10d-de] DE onset 特征就绪: K∈{KSEC} + 整试次, 每项 {len(subj_a)} 对",
          flush=True)
    return out, de_full


def load_plv_ref(n_subj):
    """从 v10c 结果 json 载入 PLV 参照臂 (同折同种子, 跨文件配对合法).
    必须取同被试数的文件 — 否则 5 被试 smoke 会与 15 被试全量错配 (v5f 教训)."""
    fname = ("eeg_v10c_onset_switch_quick_results.json" if n_subj < 15
             else "eeg_v10c_onset_switch_results.json")
    path = os.path.join(M.RESULTS_DIR, fname)
    if not os.path.exists(path):
        print(f"  [ref] {fname} 不存在 — PLV 参照臂跳过", flush=True)
        return {}
    d = json.load(open(path))
    ref = defaultdict(dict)                        # (K, arm, proto) → {cfg: acc}
    for k, v in d.items():
        if not isinstance(k, str) or not k.startswith(tuple(
                f"{a}|K" for a in REF_PLV)):
            continue
        parts = k.split("|")
        if len(parts) != 4:
            continue
        arm, Kstr, proto, cfg = parts
        if arm not in REF_PLV:
            continue
        try:
            K = float(Kstr[1:])
        except ValueError:
            continue
        if K in KSEC:
            ref[(K, arm, proto)][cfg] = v["acc"]
    print(f"  [ref] v10c PLV 参照臂载入: "
          f"{sum(len(v) for v in ref.values())} 个配置", flush=True)
    return ref


# =========================================================================
# 2. 模型
# =========================================================================
def _mlp(d_in, d_hid=256, n_out=N_CLS):
    return nn.Sequential(nn.Linear(d_in, d_hid), nn.ReLU(),
                         nn.Linear(d_hid, d_hid), nn.ReLU(), nn.Linear(d_hid, n_out))


def train_torch(model, Xtr, ytr, epochs, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    model.train()
    n = Xtr.size(0)
    for _ in range(epochs):
        idx = torch.randperm(n)
        for i in range(0, n, BS):
            bi = idx[i:i + BS]
            xb = Xtr[bi].to(M.DEVICE)
            yb = ytr[bi].to(M.DEVICE)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb, label_smoothing=0.1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


@torch.no_grad()
def predict_torch(model, Xte):
    model.eval()
    probs = []
    for i in range(0, Xte.size(0), 256):
        probs.append(torch.softmax(model(Xte[i:i + 256].to(M.DEVICE)), -1).cpu())
    return torch.cat(probs)


def fit_svc_proba(Xtr, ytr, Xte):
    """PCA(128) + 标准化 + RBF-SVC (decision 软最大; 不用 predict_proba 省时)."""
    n_comp = min(128, Xtr.shape[1], Xtr.shape[0] - 1)
    pca = PCA(n_components=n_comp, random_state=0).fit(Xtr)
    sc = StandardScaler().fit(pca.transform(Xtr))
    clf = SVC(kernel="rbf", C=1.0, gamma="scale", probability=False)
    clf.fit(sc.transform(pca.transform(Xtr)), ytr)
    d = clf.decision_function(sc.transform(pca.transform(Xte)))
    if d.ndim == 1:
        d = np.stack([-d, d], axis=1)
    d = d - d.max(1, keepdims=True)
    return torch.from_numpy(np.exp(d) / np.exp(d).sum(1, keepdims=True)).float()


# =========================================================================
# 3. 协议执行
# =========================================================================
def run_fold(arms, feats, y_next, y_cur, tr, te, cfg, int_seed, epochs,
             done, save_fn, proto):
    """feats: {K: {'de': (M,310), 'fusion': (M,310+T_k*330)}, 'de_full': (M,310)}"""
    res = {}
    tr_t, te_t = torch.from_numpy(tr), torch.from_numpy(te)
    marginal = Counter(y_next[tr]).most_common(1)[0][1] / len(tr)
    persist = float((y_cur[te] == y_next[te]).mean())
    res["marginal"] = {"acc": marginal}
    res["persist"] = {"acc": persist}
    ytr = torch.from_numpy(y_next[tr]).long()
    yte = y_next[te]

    for K in [None] + KSEC:                        # None = 整试次
        tag_k = "FULL" if K is None else f"K{K}"
        arm_list = ["de-full-mlp"] if K is None else \
            [a for a in arms if a not in ("marginal", "persist", "de-full-mlp")]
        for arm in arm_list:
            key = f"{arm}|{tag_k}|{proto}|{cfg}"
            if key in done:
                print(f"  [skip] {key} (done)", flush=True)
                res[(tag_k, arm)] = done[key]
                continue
            t0 = time.time()
            torch.manual_seed(int_seed); np.random.seed(int_seed)
            if K is None:
                Xf = feats["de_full"]
            else:
                Xf = feats[K]["de"] if arm.startswith("de-") \
                    else feats[K]["fusion"]
            Xtr, Xte = torch.from_numpy(Xf[tr]), torch.from_numpy(Xf[te])
            if arm.endswith("-svc"):
                probs = fit_svc_proba(Xtr.numpy(), ytr.numpy(), Xte.numpy())
            else:
                model = _mlp(Xtr.size(1)).to(M.DEVICE)
                model = train_torch(model, Xtr, ytr, epochs, int_seed)
                probs = predict_torch(model, Xte)
                del model
                torch.cuda.empty_cache()
            pred = probs.argmax(1).numpy()
            entry = {"acc": float((pred == yte).mean()),
                     "entropy": float(-(probs * probs.clamp(min=1e-12).log())
                                      .sum(-1).mean())}
            save_fn(key, entry)
            res[(tag_k, arm)] = entry
            print(f"  [{key}] acc {entry['acc'] * 100:5.1f}% | "
                  f"H {entry['entropy']:.3f} | {time.time() - t0:.0f}s", flush=True)
    return res


def run_proto(feats, y_next, y_cur, gid, subj_a, seeds, epochs,
              done, save_fn, proto):
    all_res = defaultdict(list)
    if proto == "T":
        print(f"\n{'=' * 66}\nT 协议 — 试次级 GroupKFold(5) × {len(seeds)} 种子"
              f"\n{'=' * 66}", flush=True)
        for seed in seeds:
            sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            for fi, (tr, te) in enumerate(
                    sgk.split(np.zeros(len(y_next)), y_next, gid)):
                r = run_fold(ARMS, feats, y_next, y_cur, tr, te,
                             f"{seed}_f{fi}", seed, epochs, done, save_fn, "T")
                for k, v in r.items():
                    all_res[k].append(v)
    else:
        print(f"\n{'=' * 66}\nLOSO 协议 — 15 折未见被试\n{'=' * 66}", flush=True)
        for s in range(int(subj_a.max()) + 1):
            te = subj_a == s
            tr = ~te
            r = run_fold(ARMS, feats, y_next, y_cur, tr, te,
                         f"L_s{s}", 42, epochs, done, save_fn, "LOSO")
            for k, v in r.items():
                all_res[k].append(v)
    return all_res


# =========================================================================
# 4. 汇总
# =========================================================================
def summarize(all_res, plv_ref, proto):
    print(f"\n{'=' * 66}\nV10D SUMMARY — {proto} (DE+PLV 融合切换检测)\n"
          f"{'=' * 66}", flush=True)
    acc = {}
    for key in ("marginal", "persist"):
        acc[key] = [r["acc"] for r in all_res[key]]
    for K in KSEC:
        for arm in ("de-mlp", "de-svc", "fusion", "fusion-svc"):
            if all_res.get((f"K{K}", arm)):
                acc[(K, arm)] = [r["acc"] for r in all_res[(f"K{K}", arm)]]
    if all_res.get(("FULL", "de-full-mlp")):
        acc[("FULL", "de-full-mlp")] = [r["acc"] for r in all_res[("FULL", "de-full-mlp")]]
    # v10c PLV 参照
    for (K, arm, pr), cfg_acc in plv_ref.items():
        if pr == proto and K in KSEC:
            acc[(K, f"{arm}(v10c)")] = list(cfg_acc.values())
    print(f"  基线: marginal {np.mean(acc['marginal']) * 100:.1f} | "
          f"persist {np.mean(acc['persist']) * 100:.1f}", flush=True)
    print("  " + "".join(f"{k:>8.0f}s" for k in KSEC) + f"{'整试次':>10}",
          flush=True)
    rows = ["de-mlp", "de-svc", "fusion", "fusion-svc",
            "dyn-plv-ss(v10c)", "static-plv-mlp(v10c)"]
    for arm in rows:
        row = f"  {arm:<22}"
        for K in KSEC:
            v = acc.get((K, arm))
            row += f"{np.mean(v) * 100:8.1f}" if v else f"{'—':>8}"
        v = acc.get(("FULL", "de-full-mlp")) if arm == "de-mlp" else None
        row += f"{np.mean(v) * 100:10.1f}" if v else f"{'—':>10}"
        print(row, flush=True)
    print("--- 配对 Δ (点单位; |Δ|<1.0 = NEUTRAL; t 检验 p 仅参考) ---", flush=True)
    for K in KSEC:
        for a, b, label in (("fusion", "de-mlp", "PLV 在 DE 上的加法"),
                            ("de-mlp", "dyn-plv-ss(v10c)", "DE vs PLV 表征"),
                            ("fusion", "dyn-plv-ss(v10c)", "融合 vs 纯 PLV")):
            va, vb = acc.get((K, a)), acc.get((K, b))
            if not (va and vb):
                continue
            c = min(len(va), len(vb))
            d = np.mean(np.array(va[:c]) - np.array(vb[:c])) * 100
            t, p = ttest_rel(va[:c], vb[:c])
            v = "NEUTRAL" if abs(d) < 1.0 else f"{a} 胜" if d > 0 else f"{b} 胜"
            print(f"  K={K}s: {a} vs {b:<16} Δ={d:+5.1f} 点 (p={p:.3f}) → {v} "
                  f"[{label}]", flush=True)
    # onset vs 整试次 (de-mlp 各 K vs de-full)
    vfull = acc.get(("FULL", "de-full-mlp"))
    for K in KSEC:
        va = acc.get((K, "de-mlp"))
        if va and vfull:
            c = min(len(va), len(vfull))
            d = np.mean(np.array(va[:c]) - np.array(vfull[:c])) * 100
            print(f"  K={K}s: de-mlp vs de-full 整试次 Δ={d:+5.1f} 点 "
                  f"(信息损失 {abs(d):.1f} 点)", flush=True)
    # 60% 追踪 (T 协议专属)
    if proto == "T":
        for arm in ("fusion", "de-mlp"):
            v4 = acc.get((4.0, arm))
            if v4:
                m = np.mean(v4) * 100
                print(f"  [60%追踪] {arm} K=4s: {m:.1f}% — "
                      f"距 60 还差 {max(60 - m, 0):.1f} 点", flush=True)
    # 平凡基线裁决
    for arm in ("de-mlp", "fusion"):
        for bl, nm in (("marginal", "边际率"), ("persist", "保持率")):
            for K in KSEC:
                va = acc.get((K, arm))
                if va:
                    d = (np.mean(va) - np.mean(acc[bl])) * 100
                    if d < 1.0:
                        print(f"  [警告] {arm} K={K} 未显著打过 {nm} "
                              f"(Δ={d:+.1f} 点)", flush=True)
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
    ap.add_argument("--tag", type=str, default="v10d_onset_fusion")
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
    Xb, y_next, y_cur, gid, subj_a, b_sess, b_trial = \
        build_transition_dataset(n_subj)
    de_feats, de_full = build_de_features(
        n_subj, subj_a, b_sess,
        (b_sess - 1) * 24 + b_trial)               # 新试次全局 id (v8b 口径)
    # 动态 PLV 载入 (v10c 缓存)
    cache = os.path.join(M.RESULTS_DIR, f"plv_onset_cache_{n_subj}.npz")
    d = np.load(cache)
    feats = {}
    for K in KSEC:
        plv = torch.from_numpy(d[f"k{int(K * 10):02d}"])        # (M,F,P,T_k)
        T_k = plv.size(-1)
        plv_flat = plv.permute(0, 3, 1, 2).reshape(-1, T_k * D_IN)
        feats[K] = {
            "de": de_feats[K],
            "fusion": np.concatenate([de_feats[K], plv_flat.numpy()], axis=1)}
    feats["de_full"] = de_full
    del Xb, d
    print(f"[v10d] 特征就绪: K∈{KSEC} (fusion 维 {feats[1.0]['fusion'].shape[1]}) "
          f"| prep {time.time() - t0:.0f}s", flush=True)
    plv_ref = load_plv_ref(n_subj)

    summaries = {}
    if args.protocol in ("T", "both"):
        res = run_proto(feats, y_next, y_cur, gid, subj_a,
                        list(range(args.seeds)), args.epochs, done, save_fn, "T")
        acc = summarize(res, plv_ref, "T")
        summaries["T"] = {"acc": {
            f"{k}_{a}": (float(np.mean(v)), float(np.std(v)))
            for key, v in acc.items() if isinstance(key, tuple)
            for (k, a) in [key]}}
    if args.protocol in ("LOSO", "both"):
        res = run_proto(feats, y_next, y_cur, gid, subj_a,
                        None, args.epochs, done, save_fn, "LOSO")
        acc = summarize(res, plv_ref, "LOSO")
        summaries["LOSO"] = {"acc": {
            f"{k}_{a}": (float(np.mean(v)), float(np.std(v)))
            for key, v in acc.items() if isinstance(key, tuple)
            for (k, a) in [key]}}
    done["_summaries"] = summaries
    json.dump(done, open(out_path, "w"), indent=2, ensure_ascii=False)

    entry = {
        "tag": args.tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": "切换检测融合: 新试次开头 K∈{1,2,4}s 的 DE(前K窗均值) + "
                    "动态PLV → 新情绪; de-full=整试次上界参照; PLV 臂从 v10c "
                    "载入 (同折同种子跨文件配对); T=试次级GroupKFold(5)×seeds, "
                    "LOSO=15折; 坑1/坑2 规避与 v10c 同.",
        "subjects": n_subj, "epochs": args.epochs, "seeds_T": args.seeds,
        "keep_rate": float((y_cur == y_next).mean()),
        "models": {k: v for k, v in done.items() if not k.startswith("_")},
    }
    it_path = os.path.join(M.RESULTS_DIR, "v10d_onset_fusion_iterations.jsonl")
    with open(it_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[v10d log] {it_path}")


if __name__ == "__main__":
    main()
