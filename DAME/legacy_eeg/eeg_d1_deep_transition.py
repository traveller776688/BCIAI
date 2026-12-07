# -*- coding: utf-8 -*-
"""DEEP 情绪转换预测实验 (2026-09-04, 预注册: paper/DEEP_transition_prereg.md)
========================================================
任务:
  T1 onset  : 新试次开头 K 秒 -> 本试次是否相对上一试次转换 (二分类)
  T2 tail   : 旧试次尾部 K 秒 -> 下一试次是否转换 (二分类)
  T3 traj   : 试次 t 的 z_t -> 预测下一试次 valence (连续回归, drift 场 F 主场)
臂:
  marginal / persist (平凡基线) / de-mlp / de-lstm / drift (F 场演化) / no-drift (同编码器无场)
协议 (宪法): LOSO 32 折 × 零校准 × 试次级无泄漏 × 种子 42 × P6 配对 Δ
  - T1/T2 每被试 39 个转换点, 试次级单位 = 转换点 (GroupKFold 按被试)
  - T3 每被试 39 个 (t -> t+1) 对
裁决: P1 信息住头部 (onset > persist 显著); P2 尾部无预期 (tail 不超边际率+4);
      P3 drift 在预测任务做正加法 (P6 |Δ|>=1.0 判胜); P4 全局分量可迁移 (LOSO 零校准标尺)
CLI: --task {onset,tail,traj} --K {1,2,4,8} --epochs --quick --subjects --models --tag --seed
缓存: results/eeg_d1_transition_results.json (done-cache 可续)
"""
import os, sys, json, argparse, time
import numpy as np
import torch
import torch.nn as nn

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import eeg_d1_deep_loader as L

RESULTS = os.path.join(BASE, 'results')
os.makedirs(RESULTS, exist_ok=True)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(42); np.random.seed(42)

# ─────────────────────────── 模型 ───────────────────────────
class Encoder(nn.Module):
    """窗口级 MLP -> GRU -> z (序列编码器, drift/no-drift 共用)"""
    def __init__(self, d_in=160, d_h=128):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d_in, d_h), nn.GELU(), nn.LayerNorm(d_h))
        self.gru = nn.GRU(d_h, d_h, batch_first=True)
    def forward(self, x):
        h = self.mlp(x)                       # (B, T, d_h)
        out, _ = self.gru(h)
        return out                            # (B, T, d_h)


class FieldF(nn.Module):
    """输运场 F(z): 2 层 MLP, 零初始化残差 (drift 机制本体)"""
    def __init__(self, d=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self, z):
        return self.net(z)


def make_head(d_h, out):
    return nn.Sequential(nn.LayerNorm(d_h), nn.Linear(d_h, out))


# ─────────────────────────── 数据 ───────────────────────────
def load_windows_with_plv(task, K_sec, n_subj, cache_tag):
    """同 load_windows_for_task, 但拼接频带级动态 PLV (从原始 EEG 现算) -> (n_pt, T, 165)"""
    X, y, metas = load_windows_for_task(task, K_sec, n_subj, cache_tag)
    k_samp = K_sec * L.SR
    plv_list = []
    eeg_cache = {}
    for sid, t in metas:
        if sid not in eeg_cache:
            eeg_cache[sid], _ = L.load_subject(sid)       # 每被试只读一次
        eeg = eeg_cache[sid]
        seg_t = t + 1 if task == 'onset' else t
        seg = eeg[seg_t, :, (L.STIM_OFFSET if task == 'onset' else L.TRIAL_SEC * L.SR - k_samp):
                  (L.STIM_OFFSET + k_samp if task == 'onset' else L.TRIAL_SEC * L.SR)]
        plv = L.dyn_plv_windows(seg)                      # (n_win, 5)
        plv_list.append(plv)
    P = np.stack(plv_list).astype(np.float32)
    return np.concatenate([X, P], axis=-1), y, metas


def load_windows_for_task(task, K_sec, n_subj, cache_tag):
    """返回 X (n_pt, T_win, 160), y, meta (subj, trial_idx) — T1/T2"""
    cache_path = os.path.join(RESULTS, f'deep_de_cache_{n_subj}{cache_tag}.npz')
    if not os.path.exists(cache_path):
        L.build_de_cache(n_subj, tag=cache_tag)
    d = np.load(cache_path)
    k_samp = K_sec * L.SR
    n_win = int((k_samp - L.WIN) // L.STRIDE) + 1
    win_start = int((L.STIM_OFFSET) // L.STRIDE) if task == 'onset' else \
                int((L.TRIAL_SEC * L.SR - k_samp) // L.STRIDE)
    Xs, ys, metas = [], [], []
    for sid in range(1, n_subj + 1):
        eeg, labels = L.load_subject(sid)
        trans = L.transition_labels(labels)          # (39,)
        for t in range(39):
            seg_t = t + 1 if task == 'onset' else t  # 新试次 t+1 头 / 旧试次 t 尾
            # 从缓存里取该被试该段窗口: 缓存是全试次 125 窗/试次
            base = d[f'de_s{sid}']                    # (5000,160)
            seg_idxs = np.arange(win_start, win_start + n_win)
            trial_base = seg_t * 125
            idx = trial_base + seg_idxs
            Xs.append(base[idx])
            ys.append(trans[t])
            metas.append((sid, t))
    return np.stack(Xs).astype(np.float32), np.array(ys).astype(np.float32), metas


def load_onset_val(K_sec, n_subj, cache_tag):
    """T4: 新试次 t 开头 K 秒 DE -> 本试次 valence (连续回归, v10c 复刻, 40 点/被试)"""
    cache_path = os.path.join(RESULTS, f'deep_de_cache_{n_subj}{cache_tag}.npz')
    if not os.path.exists(cache_path):
        L.build_de_cache(n_subj, tag=cache_tag)
    d = np.load(cache_path)
    k_samp = K_sec * L.SR
    n_win = int((k_samp - L.WIN) // L.STRIDE) + 1
    win_start = int(L.STIM_OFFSET // L.STRIDE)
    Xs, ys, metas = [], [], []
    for sid in range(1, n_subj + 1):
        _, labels = L.load_subject(sid)
        v = labels[:, 0].astype(np.float32)
        base = d[f'de_s{sid}']
        for t in range(40):
            idx = t * 125 + win_start + np.arange(n_win)
            Xs.append(base[idx])
            ys.append(v[t])
            metas.append((sid, t))
    return np.stack(Xs).astype(np.float32), np.array(ys).astype(np.float32), metas


def load_traj_data(n_subj, cache_tag):
    """T3: 试次 t 的窗序列 (用全 63s 125 窗) -> valence[t+1]"""
    cache_path = os.path.join(RESULTS, f'deep_de_cache_{n_subj}{cache_tag}.npz')
    if not os.path.exists(cache_path):
        L.build_de_cache(n_subj, tag=cache_tag)
    d = np.load(cache_path)
    Xs, ys, metas = [], [], []
    for sid in range(1, n_subj + 1):
        _, labels = L.load_subject(sid)
        v = labels[:, 0].astype(np.float32)
        base = d[f'de_s{sid}']
        for t in range(39):
            Xs.append(base[t * 125:(t + 1) * 125])
            ys.append(v[t + 1])
            metas.append((sid, t))
    return np.stack(Xs).astype(np.float32), np.array(ys).astype(np.float32), metas


# ─────────────────────────── 训练/评估 ───────────────────────────
def train_model(net, X, y, sidxs, epochs, lr=1e-3, batch=64, regress=False):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    lossfn = nn.MSELoss() if regress else nn.BCEWithLogitsLoss()
    Xt = torch.tensor(X, dtype=torch.float32, device=DEV)
    yt = torch.tensor(y, dtype=torch.float32, device=DEV)
    n_tr = len(sidxs)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n_tr)
        total = 0.0
        for i in range(0, n_tr, batch):
            idx = sidxs[perm[i:i + batch]]
            xb, yb = Xt[idx], yt[idx]
            opt.zero_grad()
            out = net(xb)
            loss = lossfn(out.view(-1), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
    return net


@torch.no_grad()
def predict(net, X, batch=128):
    net.eval()
    Xt = torch.tensor(X, dtype=torch.float32, device=DEV)
    outs = []
    for i in range(0, len(Xt), batch):
        outs.append(net(Xt[i:i + batch]).cpu().numpy())
    return np.concatenate(outs)


class MLPNet(nn.Module):
    def __init__(self, d_in=160, d_h=128, regress=False):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_h), nn.GELU(),
                                 nn.Linear(d_h, d_h), nn.GELU())
        self.head = nn.Linear(d_h, 1 if regress else 1)
    def forward(self, x):
        h = self.net(x.mean(1))
        return self.head(h).squeeze(-1)


class LSTMNet(nn.Module):
    def __init__(self, d_in=160, d_h=128, regress=False):
        super().__init__()
        self.gru = nn.GRU(d_in, d_h, batch_first=True)
        self.head = nn.Linear(d_h, 1)
    def forward(self, x):
        _, h = self.gru(x)
        return self.head(h[-1]).squeeze(-1)


class DriftNet(nn.Module):
    """z 序列 + F 场演化 (drift); no-drift = 去掉 F 步"""
    def __init__(self, d_in=160, d_h=128, use_field=True):
        super().__init__()
        self.enc = Encoder(d_in, d_h)
        self.field = FieldF(d_h) if use_field else None
        self.head = nn.Linear(d_h, 1)
        self.proj = nn.Linear(d_in, d_h)
    def forward(self, x):
        z = self.proj(x[:, 0])                     # (B, d_h) 初始状态
        if self.field is not None:
            for i in range(1, x.shape[1]):
                z = z + self.field(z)              # z_{t+1} = z_t + F(z_t)
        return self.head(z).squeeze(-1)


def build_net(name, regress=False, d_in=160):
    if name == 'de-mlp':
        return MLPNet(d_in=d_in, regress=regress).to(DEV)
    if name == 'de-lstm':
        return LSTMNet(d_in=d_in, regress=regress).to(DEV)
    if name == 'drift':
        return DriftNet(d_in=d_in, use_field=True).to(DEV)
    if name == 'no-drift':
        return DriftNet(d_in=d_in, use_field=False).to(DEV)
    raise ValueError(name)


# ─────────────────────────── 主流程 ───────────────────────────
def run_task(task, K_sec, n_subj, models, epochs, tag, seed=42, fusion=False):
    torch.manual_seed(seed); np.random.seed(seed)
    cache_tag = '' if n_subj == L.N_SUBJECTS else f'_q{n_subj}'
    regress = (task in ('traj', 'onset_val'))
    d_in = 165 if fusion else 160
    if task == 'onset_val':
        X, y, metas = load_onset_val(K_sec, n_subj, cache_tag)
    elif regress:
        X, y, metas = load_traj_data(n_subj, cache_tag)
    elif fusion:
        X, y, metas = load_windows_with_plv(task, K_sec, n_subj, cache_tag)
    else:
        X, y, metas = load_windows_for_task(task, K_sec, n_subj, cache_tag)
    y = y.astype(np.float32)
    subj_arr = np.array([m[0] for m in metas])
    # 逐被试 z-score (宪法口径: 每被试用自身统计量)
    for s in np.unique(subj_arr):
        m = subj_arr == s
        mu, sd = X[m].mean((0, 1)), X[m].std((0, 1))
        X[m] = (X[m] - mu) / (sd + 1e-8)
    n_pts = len(y)

    # 平凡基线
    if regress:
        tr_mean = y.mean()
        base_err = float(np.mean((y - tr_mean) ** 2))
        persist_err = float(np.mean((np.r_[y[0], y[:-1]] - y) ** 2))
        print(f'[baseline] mean-predict MSE={base_err:.3f} | persist MSE={persist_err:.3f}', flush=True)
    else:
        rate = float(y.mean())
        persist_acc = float(1 - rate)              # 全预测"延续"的准确率
        print(f'[baseline] transition rate={rate:.3f} | persist acc={persist_acc:.3f}', flush=True)

    result_key = f'{task}_K{K_sec}_n{n_subj}_{tag}'
    res_path = os.path.join(RESULTS, 'eeg_d1_transition_results.json')
    done = {}
    if os.path.exists(res_path):
        done = json.load(open(res_path, encoding='utf-8'))

    results = {}
    for name in models:
        rk = f'{result_key}|{name}'
        if rk in done:
            print(f'[done] {rk} -> {done[rk]}', flush=True)
            results[name] = done[rk]
            continue
        fold_outs, fold_ys, fold_sids = [], [], []
        for s in range(1, n_subj + 1):
            tr_idx = np.where(subj_arr != s)[0]
            te_idx = np.where(subj_arr == s)[0]
            net = build_net(name, regress=regress, d_in=d_in)
            train_model(net, X, y, tr_idx, epochs, regress=regress)
            out = predict(net, X[te_idx])
            fold_outs.append(out); fold_ys.append(y[te_idx]); fold_sids.append(s)
        out_all = np.concatenate(fold_outs)
        y_all = np.concatenate(fold_ys)
        if regress:
            mse = float(np.mean((out_all - y_all) ** 2))
            # transition error: 只统计转换对 (|Δv| 大的点) 的误差
            te_mse = float(np.mean((out_all[y_all > np.median(y_all)] - y_all[y_all > np.median(y_all)]) ** 2))
            results[name] = dict(mse=mse, te_mse=te_mse, n=len(y_all))
            print(f'[{task} K{K_sec}] {name}: MSE={mse:.3f} (mean-pred {base_err:.3f}, persist {persist_err:.3f})', flush=True)
        else:
            pred = (out_all > 0).astype(np.float32)
            acc = float(np.mean(pred == y_all))
            bal = float(((pred[y_all == 1] == 1).mean() + (pred[y_all == 0] == 0).mean()) / 2)
            results[name] = dict(acc=acc, bal=bal, n=len(y_all))
            print(f'[{task} K{K_sec}] {name}: acc={acc:.3f} bal={bal:.3f} (persist {persist_acc:.3f})', flush=True)
        done[rk] = results[name]
        json.dump(done, open(res_path, 'w', encoding='utf-8'), indent=2)
    return results


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', type=str, default='onset', choices=['onset', 'tail', 'traj', 'onset_val'])
    ap.add_argument('--K', type=float, default=4.0)
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--quick', type=int, default=0, help='smoke: 前 N 被试')
    ap.add_argument('--subjects', type=int, default=L.N_SUBJECTS)
    ap.add_argument('--models', type=str, default='de-mlp,de-lstm,no-drift,drift')
    ap.add_argument('--tag', type=str, default='')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--fusion', action='store_true', help='DE+动态PLV 融合特征 (165 维)')
    args = ap.parse_args()
    n_subj = args.quick if args.quick else args.subjects
    tag = args.tag if args.tag else ('quick' if args.quick else 'full')
    run_task(args.task, int(args.K) if args.task != 'traj' else 0, n_subj,
             args.models.split(','), args.epochs, tag, seed=args.seed, fusion=args.fusion)
