#!/usr/bin/env python3
"""
EEG v10b — 精简架构 × 下一试次情绪预测 (去社会负担, 留动态PLV + 修好的自监督)
==================================================================================
动机 (2026-09-01): v10.0 全量 T 协议中期裁决 (用户叫停) — 回流社会架构 (蒸发/
  降水/回流/不动点/互助社会) 约 21.7, 低于边际率基线 26.1, 与 v8 系列 iid 判决
  一致: 复杂社会结构在 iid 小样本上是负担 (用户指令: "负担架构去掉, 20多肯定
  不对"). 保留 v10.0 中被数据验证有效的两件:
    ① 动态 PLV 表征: dyn-plv-lstm ≈30.7 稳定过边际率, 静态 PLV ≈25.8 停在边际
       率 — 试次尾部 0.5s×8 耦合动力学携带"下一秒变成哪种情绪"的信息 (实锤).
    ② 自监督防偷懒: v10.0 的 bug — λ_ss=1.0 下 SS-MSE (~0.01-0.1) 相对 CE
       (~1.35) 弱 10-100 倍, 借口任务形同虚设 (reflux ≈ reflux-noss). v10b 修复:
       SS 目标逐维 z 标准化 (训练集统计) → MSE 尺度 ~1 → λ_ss=1.0 与 CE 同量级,
       编码器被迫提取转换相关耦合动力学, 塌缩到边际率就拿不到借口任务奖励.

架构 (v10b 主臂 dyn-plv-ss): 动态 PLV 序列 (8×330) → 共享 GRU 编码器 →
  双头: 软分类 4 类 + 自监督解码 (预测下一试次头部静态耦合本征, MSE, 标签无关).
  无被试嵌入 — LOSO 直接检验共享编码器本身的域不敏感性 (诚实: 不再声称社会
  结构, 域不敏感机制 = 共享编码器 + 被试内 z 归一 + 自监督动力学先验).

任务与数据事实 (与 v10.0 同): 每被试 3 会话 × 24 试次 (全体被试同标签顺序),
  试次间休息期 EEG 不在特征里 → "下一秒" = 下一试次情绪; 保持率 ≈ 21.7%,
  任务可证伪. 转换样本 = (本试次末窗 4s, 下一试次首窗 4s, 标签 = 下一试次情绪),
  复用主文件 pair_idx (1035 对/15 被试). PLV 缓存复用 v10.0
  (results/plv_transition_cache_{n}.npz, key 带 n_subjects).

两坑规避 (用户点名, 与 v10.0 同):
  坑1 试次泄漏: T 协议 StratifiedGroupKFold(5) 按尾部试次全局 id 整组切分
      (同试次窗绝不跨折); 特征仅来自本试次尾部; 自监督目标仅来自下一试次头部
      EEG (特征非标签, 训练集内).
  坑2 平凡基线: 每折报边际率 (训练集下一标签众数) 与保持率; 模型不吃当前试次
      标签输入. 标签纪律: 标签只进最终分类 CE.

协议 (双轨):
  T  被试内试次级 GroupKFold(5), 3 种子 × 5 折, 主协议.
  LOSO 15 折 (1 种子): 训练 14 / 测试 1 未见被试.
  与主表可比性声明: 任务 = 下一试次情绪预测, 与主表 LOSO 情绪分类 (34.37)
  不同任务不可并表; 文件内配对 Δ 为唯一可比口径.

臂:
  marginal       边际率基线 (训练集下一标签众数, 恒猜)
  persist        保持率基线 (猜下一试次 = 当前试次情绪)
  static-plv-mlp 静态 PLV (330) → MLP (静态耦合对照)
  dyn-plv-lstm   动态 PLV 序列 (8×330) → LSTM, 纯 CE (无自监督 — SS 消融靶)
  dyn-plv-ss     主臂: 同编码器 + 自监督头 (SS 目标 z 标准化, λ_ss=1.0)

判读 (P6 伞条款): 配对 Δ 点单位 (×100), |Δ|<1.0 → NEUTRAL 优先; 配对 t 检验
  p 作参考 (折×种子对不独立). 关键裁决:
    1. dyn-plv-ss vs dyn-plv-lstm Δ ≥ +1.0 点 → 自监督防偷懒做加法
    2. dyn-plv-lstm vs static-plv-mlp Δ ≥ +1.0 点 → 动力学表征做加法
    3. 全部训练臂必须打过 marginal 与 persist (低于任一者无信号)
  熵诊断: dyn-plv-ss vs dyn-plv-lstm 输出熵 (低熵=向边际塌缩偷懒).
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

print(f"[v10b-lean-transition] Device: {M.DEVICE}")

R = len(M.REGION_GROUPS)                 # 12 脑区
PI, PJ = M.make_pairs(R)                 # 66 区对
P = len(PI)
NB = M.N_BANDS                           # 5 频带
TC = M.T_COUP                            # 8 步动态 (0.5s/步)
D_IN = NB * P                            # 330
BS = 128
N_CLS = 4
LAM_SS = 1.0                             # SS 目标 z 标准化后与 CE 同量级

ARMS = ["marginal", "persist", "static-plv-mlp", "dyn-plv-lstm", "dyn-plv-ss"]


# =========================================================================
# 1. 转换数据集 (复用主文件 pair_idx; 与 v10.0 同口径)
# =========================================================================
def build_transition_dataset(n_subjects):
    X, y, subj, pair_idx, wid = M.load_raw_with_pairs(n_subjects)
    a_idx = pair_idx[:, 0].long()
    b_idx = pair_idx[:, 1].long()
    gid = (wid[a_idx, 0] * 100 + wid[a_idx, 1] * 24 + wid[a_idx, 2]).numpy()
    print(f"[v10b-data] {len(a_idx)} 转换对 | 保持率 "
          f"{(y[a_idx] == y[b_idx]).float().mean().item():.3f} | "
          f"下一标签分布 {Counter(y[b_idx].tolist())}", flush=True)
    return (X[a_idx], X[b_idx], y[b_idx].numpy(), y[a_idx].numpy(),
            gid, subj[a_idx].numpy())


# =========================================================================
# 2. 动态 PLV 预计算 (缓存与 v10.0 共用 — key 带 n_subjects)
# =========================================================================
@torch.no_grad()
def precompute_dyn_plv(Xa, Xb, n_subjects, cache_path=None):
    cache = cache_path or os.path.join(M.RESULTS_DIR, f"plv_transition_cache_v2_{n_subjects}.npz")  # v2 = hilbert_analytic 修复后口径
    if os.path.exists(cache):
        d = np.load(cache)
        print(f"[plv] 缓存命中: {cache}")
        return torch.from_numpy(d["plv_a"]), torch.from_numpy(d["plv_b"])
    front = M.RegionCouplingV2(M.REGION_GROUPS).to(M.DEVICE)
    out = {}
    for name, Xw in (("plv_a", Xa), ("plv_b", Xb)):
        chunks = []
        t0 = time.time()
        for i in range(0, Xw.size(0), 64):
            _, _, plv = front(Xw[i:i + 64].to(M.DEVICE))
            chunks.append(plv.cpu())
        out[name] = torch.cat(chunks)
        print(f"[plv] {name} {out[name].shape} ({time.time() - t0:.0f}s)", flush=True)
    del front
    torch.cuda.empty_cache()
    np.savez_compressed(cache, plv_a=out["plv_a"].numpy(), plv_b=out["plv_b"].numpy())
    print(f"[plv] 缓存写入: {cache}")
    return out["plv_a"], out["plv_b"]


# =========================================================================
# 3. 模型
# =========================================================================
def _mlp(d_in, d_hid=256, n_out=N_CLS):
    return nn.Sequential(nn.Linear(d_in, d_hid), nn.ReLU(),
                         nn.Linear(d_hid, d_hid), nn.ReLU(), nn.Linear(d_hid, n_out))


class DynPLVNet(nn.Module):
    """动态 PLV 序列 → GRU 编码器 → 双头 (软分类 + 自监督下一试次头部耦合本征).
    use_ss=False 即 dyn-plv-lstm (同一主干, 纯 CE — SS 干净消融)."""

    def __init__(self, d_in=D_IN, h=96, use_ss=True):
        super().__init__()
        self.use_ss = use_ss
        self.proj = nn.Sequential(nn.Linear(d_in, h), nn.ReLU())
        self.gru = nn.GRU(h, h, batch_first=True)
        self.head = nn.Linear(h, N_CLS)
        if use_ss:
            self.plv_dec = nn.Sequential(nn.Linear(h, h), nn.ReLU(),
                                         nn.Linear(h, d_in))

    def forward(self, x):
        z = self.gru(self.proj(x))[0][:, -1]           # (B, h)
        logits = self.head(z)
        if self.use_ss:
            return logits, self.plv_dec(z)
        return logits


def train_dyn(model, Xtr, ytr, tgt_z_tr, epochs, seed, lam_ss=LAM_SS):
    """CE (+ SS-MSE, 目标已 z 标准化)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    model.train()
    n = Xtr.size(0)
    tgt_g = tgt_z_tr.to(M.DEVICE)
    for ep in range(epochs):
        idx = torch.randperm(n)
        tot, n_b = 0.0, 0
        for i in range(0, n, BS):
            bi = idx[i:i + BS]
            xb = Xtr[bi].to(M.DEVICE)
            yb = ytr[bi].to(M.DEVICE)
            if model.use_ss:
                logits, pred = model(xb)
                loss = F.cross_entropy(logits, yb, label_smoothing=0.1) \
                    + lam_ss * F.mse_loss(pred, tgt_g[bi])
            else:
                logits = model(xb)
                loss = F.cross_entropy(logits, yb, label_smoothing=0.1)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item(); n_b += 1
    return model


def train_plain(model, Xtr, ytr, epochs, seed):
    """标准 CE 训练 (static-plv-mlp 等无自监督模型)."""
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
            opt.step()
    return model


@torch.no_grad()
def predict_arm(model, Xte, use_ss):
    model.eval()
    probs, ss_pred = [], []
    for i in range(0, Xte.size(0), 256):
        xb = Xte[i:i + 256].to(M.DEVICE)
        if use_ss:
            logits, pred = model(xb)
            ss_pred.append(pred.cpu())
        else:
            logits = model(xb)
        probs.append(torch.softmax(logits, -1).cpu())
    return torch.cat(probs), (torch.cat(ss_pred) if ss_pred else None)


# =========================================================================
# 4. 协议执行
# =========================================================================
def run_fold_arms(arms, Xdyn, Xstat, tgt, y_next, y_cur, subj_a,
                  tr, te, cfg, int_seed, epochs, done, save_fn, proto):
    """单折单种子: 全部臂共享同一切分 (配对 Δ 前提). tr/te = 位置索引."""
    res = {}
    tr_t, te_t = torch.from_numpy(tr), torch.from_numpy(te)
    marginal = Counter(y_next[tr]).most_common(1)[0][1] / len(tr)
    persist = float((y_cur[te] == y_next[te]).mean())
    res["marginal"] = {"acc": marginal}
    res["persist"] = {"acc": persist}

    ytr = torch.from_numpy(y_next[tr]).long()
    yte = y_next[te]

    for arm in arms:
        if arm in ("marginal", "persist"):
            continue
        key = f"{arm}|{proto}|{cfg}"
        if key in done:
            print(f"  [skip] {key} (done)", flush=True)
            res[arm] = done[key]
            continue
        t0 = time.time()
        torch.manual_seed(int_seed); np.random.seed(int_seed)
        if arm == "static-plv-mlp":
            Xtr, Xte = Xstat[tr_t], Xstat[te_t]
            model = _mlp(D_IN).to(M.DEVICE)
            model = train_plain(model, Xtr, ytr, epochs, int_seed)
            probs, _ = predict_arm(model, Xte, False)
            entry = {}
        else:  # dyn 两臂 (同一主干)
            Xtr, Xte = Xdyn[tr_t], Xdyn[te_t]
            use_ss = (arm == "dyn-plv-ss")
            model = DynPLVNet(use_ss=use_ss).to(M.DEVICE)
            # SS 目标逐维 z 标准化 (训练集统计 — 尺度 ~1, 与 CE 同量级)
            tgt_tr_raw = tgt[tr_t]
            mu, sd = tgt_tr_raw.mean(0, keepdim=True), \
                tgt_tr_raw.std(0, keepdim=True) + 1e-8
            tgt_z = (tgt_tr_raw - mu) / sd
            model = train_dyn(model, Xtr, ytr, tgt_z, epochs, int_seed)
            probs, ss_pred = predict_arm(model, Xte, use_ss)
            entry = {}
            if use_ss:                       # 自监督 engagement (测试集, z 空间)
                tgt_te_z = (tgt[te_t] - mu) / sd
                n_e = min(256, ss_pred.size(0))
                entry["ss_mse"] = float(F.mse_loss(
                    ss_pred[:n_e], tgt_te_z[:n_e]).item())
        pred = probs.argmax(1).numpy()
        entry.update({"acc": float((pred == yte).mean()),
                      "entropy": float(-(probs * probs.clamp(min=1e-12).log())
                                       .sum(-1).mean())})
        save_fn(key, entry)
        res[arm] = entry
        print(f"  [{key}] acc {entry['acc'] * 100:5.1f}% | H {entry['entropy']:.3f}"
              f" | {time.time() - t0:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()
    return res


def run_T(arms, Xdyn, Xstat, tgt, y_next, y_cur, gid, subj_a,
          seeds, epochs, done, save_fn):
    print(f"\n{'=' * 66}\nT 协议 — 被试内试次级 GroupKFold(5) × {len(seeds)} 种子"
          f"\n{'=' * 66}", flush=True)
    all_res = defaultdict(list)
    for seed in seeds:
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for fi, (tr, te) in enumerate(sgk.split(np.zeros(len(y_next)), y_next, gid)):
            r = run_fold_arms(arms, Xdyn, Xstat, tgt, y_next, y_cur,
                              subj_a, tr, te, f"{seed}_f{fi}", seed, epochs,
                              done, save_fn, "T")
            for arm, v in r.items():
                all_res[arm].append(v)
    return all_res


def run_LOSO(arms, Xdyn, Xstat, tgt, y_next, y_cur, gid, subj_a,
             epochs, done, save_fn):
    print(f"\n{'=' * 66}\nLOSO 协议 — 15 折未见被试 (共享编码器域不敏感性检验)"
          f"\n{'=' * 66}", flush=True)
    all_res = defaultdict(list)
    for s in range(int(subj_a.max()) + 1):
        te = subj_a == s
        tr = ~te
        r = run_fold_arms(arms, Xdyn, Xstat, tgt, y_next, y_cur,
                          subj_a, tr, te, f"L_s{s}", 42, epochs,
                          done, save_fn, "LOSO")
        for arm, v in r.items():
            all_res[arm].append(v)
    return all_res


# =========================================================================
# 5. 汇总 (P6 伞条款)
# =========================================================================
def summarize(all_res, proto, arms):
    print(f"\n{'=' * 66}\nV10B SUMMARY — {proto}\n{'=' * 66}", flush=True)
    acc = {a: [r["acc"] for r in all_res[a]] for a in arms if all_res[a]}
    for a in arms:
        if not acc.get(a):
            continue
        m, s = np.mean(acc[a]) * 100, np.std(acc[a]) * 100
        note = {"marginal": " (平凡基线: 训练集下一标签众数)",
                "persist": " (平凡基线: 保持=猜现在)"}.get(a, "")
        print(f"  {a:<15} {m:5.1f} ± {s:4.1f}{note}", flush=True)
    trained = [a for a in arms if a not in ("marginal", "persist") and acc.get(a)]
    pairs = [("dyn-plv-ss", "dyn-plv-lstm", "自监督防偷懒"),
             ("dyn-plv-lstm", "static-plv-mlp", "动态 vs 静态 PLV 表征"),
             ("dyn-plv-ss", "static-plv-mlp", "动态+自监督 vs 静态")]
    print("--- 配对 Δ (点单位, |Δ|<1.0 = NEUTRAL; t 检验 p 仅参考) ---", flush=True)
    verdicts = {}
    for a, b, label in pairs:
        if not (acc.get(a) and acc.get(b)):
            continue
        common = min(len(acc[a]), len(acc[b]))
        d = np.mean(np.array(acc[a][:common]) - np.array(acc[b][:common])) * 100
        t, p = ttest_rel(acc[a][:common], acc[b][:common])
        v = "NEUTRAL" if abs(d) < 1.0 else f"{a} 胜" if d > 0 else f"{b} 胜"
        verdicts[(a, b)] = (d, float(p), v)
        print(f"  {a} vs {b:<15} Δ={d:+5.1f} 点 (p={p:.3f}) → {v}  [{label}]",
              flush=True)
    for a in trained:                        # 平凡基线裁决 (坑2)
        for bl, nm in (("marginal", "边际率"), ("persist", "保持率")):
            if acc.get(bl):
                d = (np.mean(acc[a]) - np.mean(acc[bl])) * 100
                if d < 1.0:
                    print(f"  [警告] {a} 未显著打过 {nm} (Δ={d:+.1f} 点) — 无信号",
                          flush=True)
    if "dyn-plv-ss" in acc and "dyn-plv-lstm" in acc:
        h1 = np.mean([r["entropy"] for r in all_res["dyn-plv-ss"]])
        h2 = np.mean([r["entropy"] for r in all_res["dyn-plv-lstm"]])
        print(f"  输出熵诊断: dyn-plv-ss {h1:.3f} vs dyn-plv-lstm {h2:.3f} "
              f"(低熵=向边际塌缩偷懒)", flush=True)
    if "dyn-plv-ss" in acc:
        sse = np.mean([r.get("ss_mse", float("nan"))
                       for r in all_res["dyn-plv-ss"] if "ss_mse" in r])
        print(f"  自监督 engagement (测试集 z 空间 MSE): {sse:.3f} "
              f"(≈1=未学, <0.7=借口任务真正咬上)", flush=True)
    return acc, verdicts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="smoke: 5 被试, 10ep (tag 加 _quick)")
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--protocol", type=str, default="both",
                    choices=["T", "LOSO", "both"])
    ap.add_argument("--models", type=str, default=",".join(ARMS))
    ap.add_argument("--tag", type=str, default="v10b_lean_transition")
    ap.add_argument("--plv-cache", type=str, default=None,
                    help="覆盖 PLV 缓存路径 — 法医对照用: 指向 .broken 旧测度缓存 "
                         "与默认 _v2 新测度同折同种子对比 (2026-09-09 廉价判别)")
    args = ap.parse_args()
    if args.quick:
        args.subjects, args.epochs, args.seeds = 5, 10, 1
        args.tag += "_quick"
        print("[QUICK MODE] 5 subjects, 10ep, 1 seed (smoke)")

    models = [m for m in args.models.split(",") if m in ARMS]
    n_subj = args.subjects

    out_path = os.path.join(M.RESULTS_DIR, f"eeg_{args.tag}_results.json")
    done = json.load(open(out_path)) if os.path.exists(out_path) else {}

    def save_fn(key, entry):
        done[key] = entry
        json.dump(done, open(out_path, "w"), indent=2, ensure_ascii=False)

    t0 = time.time()
    Xa, Xb, y_next, y_cur, gid, subj_a = build_transition_dataset(n_subj)
    plv_a, plv_b = precompute_dyn_plv(Xa, Xb, n_subj, cache_path=args.plv_cache)  # (M,F,P,Tc)
    Xdyn = plv_a.permute(0, 3, 1, 2).reshape(-1, TC, D_IN)
    Xstat = plv_a.mean(-1).permute(0, 2, 1).reshape(-1, D_IN)
    tgt = plv_b.mean(-1).permute(0, 2, 1).reshape(-1, D_IN)  # 自监督目标
    del Xa, Xb, plv_a, plv_b
    print(f"[v10b] 特征就绪: dyn {Xdyn.shape} | static {Xstat.shape} | "
          f"SS目标 {tgt.shape} | prep {time.time() - t0:.0f}s", flush=True)

    summaries = {}
    if args.protocol in ("T", "both"):
        res = run_T(models, Xdyn, Xstat, tgt, y_next, y_cur, gid,
                    subj_a, list(range(args.seeds)), args.epochs, done, save_fn)
        acc, verdicts = summarize(res, "T", models)
        summaries["T"] = {"acc": {a: (float(np.mean(v)), float(np.std(v)))
                                  for a, v in acc.items()},
                          "verdicts": {f"{a}_vs_{b}": list(v)
                                       for (a, b), v in verdicts.items()}}
    if args.protocol in ("LOSO", "both"):
        res = run_LOSO(models, Xdyn, Xstat, tgt, y_next, y_cur, gid,
                       subj_a, args.epochs, done, save_fn)
        acc, verdicts = summarize(res, "LOSO", models)
        summaries["LOSO"] = {"acc": {a: (float(np.mean(v)), float(np.std(v)))
                                     for a, v in acc.items()},
                             "verdicts": {f"{a}_vs_{b}": list(v)
                                          for (a, b), v in verdicts.items()}}
    done["_summaries"] = summaries
    json.dump(done, open(out_path, "w"), indent=2, ensure_ascii=False)

    entry = {
        "tag": args.tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": "下一试次情绪预测 (4分类): 本试次尾部动态PLV(0.5s×8) → "
                    "下一试次情绪; T=试次级GroupKFold(5)×seeds, LOSO=15折; "
                    "精简架构 = 共享GRU + 自监督下一试次头部耦合本征预测 "
                    "(目标z标准化, λ_ss=1.0); 社会结构已按 v10.0 裁决移除; "
                    "坑1试次泄漏/坑2平凡基线已规避.",
        "subjects": n_subj, "epochs": args.epochs,
        "seeds_T": args.seeds, "protocols": args.protocol,
        "keep_rate": float((y_cur == y_next).mean()),
        "models": {k: v for k, v in done.items() if not k.startswith("_")},
    }
    it_path = os.path.join(M.RESULTS_DIR, "v10b_lean_transition_iterations.jsonl")
    with open(it_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[v10b log] {it_path}")


if __name__ == "__main__":
    main()
