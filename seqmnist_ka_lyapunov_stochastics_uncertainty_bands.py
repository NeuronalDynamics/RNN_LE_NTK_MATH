#!/usr/bin/env python3
# seqmnist_ka_lyapunov_stochastics.py
# Lyapunov→KA predictor on sequential MNIST with:
# - Multi-step training (frozen / re-linearized predictor)
# - Adjoint CLVs, bi-orthonormalization (W^T V = I)
# - Loss/logits NTK; KA tracking
# - Denominator time-weighting for Δλ and mixing terms
# - Orientation-aware mixing with skew-symmetric generator + damping
# - FIXED exponent reference m0 for KA stability
# - STOCHASTIC predictor (SGD-as-diffusion) with micro-batch noise → λ-variance
# - Amplitude TRANSPORT across re-linearizations (removes KA jumps)
# - Weight refresh policy (--weights-refresh)
# - Dataset-aware noise estimator (--stoch-source dataset)
# - Optional stochastic training (--resample-data)
# - === NEW === CI / Uncertainty bands for KA (--stoch-ci with delta or MC)

# Delta‑method band (fast):
# python seqmnist_ka_lyapunov_stochastics_uncertainty_bands.py --batch 32 --hidden 64 --gain 1.10 --rank 2 --eta 1e-5 --normalize-grad batchT --kernel-type loss --overlap-weights --orientation-aware --mixing-damp 0.6 --mixing-mode skew --time-weighting denom --target-rel-step 6e-5 --rel-step-max 1.5e-4 --num-steps 200 --predictor relin --relin-interval 2 --time-stride 2 --weights-refresh init --stoch-predictor --stoch-source dataset --stoch-ci --stoch-ci-method delta --stoch-ci-alpha 0.95

# Monte‑Carlo band (faithful, a bit slower):
# python seqmnist_ka_lyapunov_stochastics_uncertainty_bands.py  --batch 32 --hidden 64 --gain 1.10  --rank 2 --eta 1e-5 --normalize-grad batchT  --kernel-type loss --overlap-weights --orientation-aware  --mixing-damp 0.6 --mixing-mode skew --time-weighting denom  --target-rel-step 6e-5 --rel-step-max 1.5e-4  --num-steps 200 --predictor relin --relin-interval 2  --time-stride 2  --weights-refresh init  --stoch-predictor --stoch-source dataset  --stoch-ci --stoch-ci-method mc --stoch-mc-samples 200 --stoch-ci-alpha 0.95

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse, math, time
from dataclasses import dataclass
from typing import Optional
from statistics import NormalDist  # for z-score

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
import matplotlib.pyplot as plt


# =========================
# Configuration dataclasses
# =========================

@dataclass
class ModelCfg:
    N: int = 64
    M: int = 1
    T: int = 784
    dt: float = 1.0
    g: float = 1.1

@dataclass
class TrainCfg:
    eta: float = 1e-3
    step_time: float = 1.0

@dataclass
class ExpCfg:
    batch: int = 32
    permuted: bool = False
    rank: int = 1
    rank_adaptive: bool = False
    r_max: int = 4
    gap_thr: float = 0.05
    time_stride: int = 1              # CLV subsampling only; NTK uses full T
    normalize_grad: str = "batchT"    # 'none' | 'batch' | 'batchT'
    rel_step_max: float = 5e-4
    target_rel_step: Optional[float] = None
    overlap_weights: bool = False
    num_steps: int = 1
    predictor: str = "relin"          # 'frozen' | 'relin'
    relin_interval: int = 50
    kernel_type: str = "loss"         # 'logits' | 'loss'
    orientation_aware: bool = False
    mixing_damp: float = 1.0          # β in M = I + 0.5 β G
    mixing_mode: str = "skew"         # 'skew' | 'offdiag'
    time_weighting: str = "denom"     # 'none' | 'denom'

    # Amplitude/weights policy & stochastic source
    weights_refresh: str = "init"     # 'init' (default), 'relin', or 'none'
    stoch_predictor: bool = False     # enable stochastic KA predictor
    stoch_source: str = "batch"       # 'batch' or 'dataset'
    stoch_M: int = 8                  # # micro-batches to estimate noise
    stoch_micro: int = 16             # micro-batch size for noise estimator
    stoch_Tsub: int = 32              # # time slices sub-sampled for noise estimator
    resample_data: bool = False       # if True, train with fresh batch each step

    # === CI / Uncertainty bands ===
    stoch_ci: bool = False            # enable KA confidence band
    stoch_ci_method: str = "delta"    # 'delta' or 'mc'
    stoch_ci_alpha: float = 0.95      # confidence level
    stoch_mc_samples: int = 200       # # samples for MC CI

    seed: int = 123
    outdir: str = "outputs"


# =========
# Utilities
# =========

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)

def ensure_dir(d):
    os.makedirs(d, exist_ok=True)


# ===================
# Data (sequential MNIST)
# ===================

def load_seq_mnist(batch, permuted=False, seed=0):
    """Return one evaluation batch (U_eval, y_eval)."""
    transform = transforms.Compose([transforms.ToTensor()])
    ds = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    idx = torch.randperm(len(ds))[:batch]
    x = torch.stack([ds[i][0] for i in idx], dim=0)  # (n,1,28,28)
    y = torch.tensor([ds[i][1] for i in idx], dtype=torch.long)
    x = x.view(batch, 28*28)
    if permuted:
        gen = torch.Generator().manual_seed(seed)
        perm = torch.randperm(28*28, generator=gen)
        x = x[:, perm]
    x = x.unsqueeze(-1).contiguous()  # (n, 784, 1)
    return x.numpy().astype(np.float32), y.numpy().astype(np.int64)

def draw_seq_from_dataset(ds, batch, permuted=False, seed=0):
    """Draw a fresh batch from the full dataset (used for resample_data and dataset-aware noise)."""
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(ds), generator=gen)[:batch]
    x = torch.stack([ds[i][0] for i in idx], dim=0)
    y = torch.tensor([ds[i][1] for i in idx], dtype=torch.long)
    x = x.view(batch, 28*28)
    if permuted:
        perm = torch.randperm(28*28, generator=gen)
        x = x[:, perm]
    x = x.unsqueeze(-1).contiguous().numpy().astype(np.float32)
    return x, y.numpy().astype(np.int64)


# ===================
# Rate RNN (tanh) & linearization
# ===================

def init_params(cfg: ModelCfg, seed=0):
    rng = np.random.RandomState(seed)
    J = rng.normal(0.0, cfg.g/np.sqrt(cfg.N), size=(cfg.N, cfg.N)).astype(np.float32)
    np.fill_diagonal(J, 0.0)
    B = rng.normal(0.0, 1.0/np.sqrt(cfg.M), size=(cfg.N, cfg.M)).astype(np.float32)
    Wout = rng.normal(0.0, 1.0/np.sqrt(cfg.N), size=(cfg.N, 10)).astype(np.float32)
    return J, B, Wout

def phi(x):  return np.tanh(x)
def dphi(x):
    y = np.tanh(x)
    return 1.0 - y*y

def forward_unroll(J, B, u_seq, cfg: ModelCfg, h0=None):
    T, dt, N = cfg.T, cfg.dt, cfg.N
    h = np.zeros((T+1, N), dtype=np.float32) if h0 is None else np.vstack([h0[None], np.zeros((T, N), np.float32)])
    for t in range(T):
        z = phi(h[t])
        h[t+1] = (1.0 - dt) * h[t] + dt * (J @ z + (B @ u_seq[t]))
    return h

def logits_from_hT(hT, Wout):
    return hT @ Wout  # (10,)

def A_times_X(J, Dphi_t, X, dt=1.0):
    return (1.0 - dt) * X + dt * (J @ (Dphi_t[None, :] * X.T).T)

def AT_times_X(J, Dphi_t, X, dt=1.0):
    return (1.0 - dt) * X + dt * (Dphi_t[:, None] * (J.T @ X))


# ===================
# BPTT (for NTK & training)
# ===================

def backprop_sensitivities(J, h, Wout, cfg: ModelCfg, terminal_vec):
    T = cfg.T
    delta = np.zeros((T+1, cfg.N), dtype=np.float32)
    delta[T] = terminal_vec.astype(np.float32)
    for t in reversed(range(T)):
        Dphi_t = dphi(h[t]).astype(np.float32)
        delta[t] = AT_times_X(J, Dphi_t, delta[t+1][:, None], cfg.dt).squeeze()
    return delta

def grad_J_from_delta_and_h(delta, h, cfg: ModelCfg):
    G = np.zeros((cfg.N, cfg.N), dtype=np.float32)
    for t in range(cfg.T):
        G += np.outer(delta[t+1], phi(h[t]))
    return G

def emp_ntk_gram_J(J, B, Wout, U_batch, cfg: ModelCfg,
                   time_stride=1, kernel_type="logits", y_batch=None):
    """
    kernel_type='logits': sum_k <∇_J f_k(x^α), ∇_J f_k(x^β)>
    kernel_type='loss'  : <∇_J L(x^α), ∇_J L(x^β)>  (cross-entropy)
    """
    n = U_batch.shape[0]
    grads = []
    for a in range(n):
        u = U_batch[a]
        h = forward_unroll(J, B, u, cfg)
        if kernel_type == "logits":
            g_a = np.zeros((cfg.N*cfg.N,), dtype=np.float32)
            for k in range(10):
                delta = backprop_sensitivities(J, h, Wout, cfg, Wout[:, k])
                if time_stride > 1:
                    mask = np.zeros((cfg.T+1,), dtype=np.float32); mask[::time_stride] = 1.0
                    delta = (delta.T * mask).T
                G = grad_J_from_delta_and_h(delta, h, cfg)
                g_a += G.reshape(-1)
        else:
            logits = logits_from_hT(h[-1], Wout)
            p = F.softmax(torch.tensor(logits), dim=0).numpy()
            onehot = np.zeros((10,), dtype=np.float32); onehot[y_batch[a]] = 1.0
            terminal = Wout @ (p - onehot)
            delta = backprop_sensitivities(J, h, Wout, cfg, terminal)
            if time_stride > 1:
                mask = np.zeros((cfg.T+1,), dtype=np.float32); mask[::time_stride] = 1.0
                delta = (delta.T * mask).T
            G = grad_J_from_delta_and_h(delta, h, cfg)
            g_a = G.reshape(-1)
        grads.append(g_a)
    Gmat = np.stack(grads, axis=0)
    return Gmat @ Gmat.T

def kernel_alignment(K1, K0):
    num = np.trace(K1 @ K0)
    den = np.linalg.norm(K1, "fro") * np.linalg.norm(K0, "fro") + 1e-20
    return float(num / den)


# ===================
# CLVs: Ginelli + adjoint + LR Δλ + mixing
# ===================

def ginelli_right_CLV(J, h, cfg: ModelCfg, r=2, seed=0, time_stride=1):
    rng = np.random.RandomState(seed)
    steps = list(range(0, cfg.T)) if time_stride == 1 else list(range(0, cfg.T, time_stride))
    Q = np.linalg.qr(rng.normal(0.0, 1.0, size=(cfg.N, r)))[0]
    Q_list = [Q]; R_list = []
    for t in steps:
        Dphi_t = dphi(h[t]).astype(np.float32)
        Z = A_times_X(J, Dphi_t, Q, cfg.dt)
        Q, R = np.linalg.qr(Z)
        Q_list.append(Q); R_list.append(R)
    C_list = [None] * (len(steps)+1)
    C = np.eye(r, dtype=np.float32); C_list[-1] = C.copy()
    for i in reversed(range(len(steps))):
        R = R_list[i]
        C = np.linalg.solve(R, C)
        for k in range(r):
            nk = np.linalg.norm(C[:, k]) + 1e-20
            C[:, k] /= nk
        C_list[i] = C.copy()
    Vtimeline = {}
    for idx, t in enumerate([0] + steps):
        Vtimeline[t] = Q_list[idx] @ C_list[idx]
    return Vtimeline

def left_CLV_from_adjoint_biorth(J, h, Vtimeline, cfg: ModelCfg, r=2, seed=0, time_stride=1):
    rng = np.random.RandomState(seed + 7)
    steps = sorted(Vtimeline.keys())
    Q = np.linalg.qr(rng.normal(0.0, 1.0, size=(cfg.N, r)))[0]
    Q_list = [Q]; R_list = []
    for t in steps[1:]:
        Dphi_prev = dphi(h[t-1]).astype(np.float32)
        Z = AT_times_X(J, Dphi_prev, Q, cfg.dt)
        Q, R = np.linalg.qr(Z)
        Q_list.append(Q); R_list.append(R)
    C_list = [None] * len(steps)
    C = np.eye(r, dtype=np.float32); C_list[-1] = C.copy()
    for i in reversed(range(len(R_list))):
        R = R_list[i]
        C = np.linalg.solve(R, C)
        for k in range(r):
            nk = np.linalg.norm(C[:, k]) + 1e-20
            C[:, k] /= nk
        C_list[i] = C.copy()
    Wtimeline = {}
    for i, t in enumerate(steps):
        W = Q_list[i] @ C_list[i]
        V = Vtimeline[t]
        G = W.T @ V
        Ginv = np.linalg.pinv(G)
        Wtimeline[t] = W @ Ginv   # enforce W^T V = I
    return Wtimeline

def sort_modes_desc(lam_vec, Vt, Wt):
    order = np.argsort(lam_vec)[::-1]
    lam_sorted = lam_vec[order]
    Vt_sorted = {t: Vt[t][:, order] for t in Vt}
    Wt_sorted = {t: Wt[t][:, order] for t in Wt}
    return lam_sorted.astype(np.float32), Vt_sorted, Wt_sorted

def lam_from_local_gammas(J, h, Vt, Wt, cfg: ModelCfg, r=2, time_stride=1):
    steps = sorted(Vt.keys())
    lam = np.zeros((r,), dtype=np.float64)
    for k in range(r):
        s = 0.0; cnt = 0
        for idx, t in enumerate(steps[:-1]):
            t1 = steps[idx+1]
            v = Vt[t][:, k]
            w_next = Wt[t1][:, k]
            Dphi_t = dphi(h[t]).astype(np.float32)
            Av = A_times_X(J, Dphi_t, v[:, None], cfg.dt).squeeze()
            gamma = float(w_next @ Av)
            s += math.log(abs(gamma) + 1e-20); cnt += 1
        lam[k] = s / max(1, cnt)
    return lam.astype(np.float32)

def predict_delta_lambda(J, h, Vt, Wt, dJ, cfg: ModelCfg, r=2, time_stride=1, weighting="none"):
    """Time-weighted Δλ prediction (first-order)."""
    steps = sorted(Vt.keys())
    dlam = np.zeros((r,), dtype=np.float64)
    wsum = 0.0
    for idx, t in enumerate(steps[:-1]):
        t1 = steps[idx+1]
        Dphi_t = dphi(h[t]).astype(np.float32)

        Av = np.zeros((r,), dtype=np.float64)
        dAv = np.zeros((r,), dtype=np.float64)
        for k in range(r):
            v = Vt[t][:, k]
            w_next = Wt[t1][:, k]
            Av_k = A_times_X(J, Dphi_t, v[:, None], cfg.dt).squeeze()
            Av[k]  = float(w_next @ Av_k)
            dAv[k] = float(w_next @ (cfg.dt * (dJ @ (Dphi_t * v))))

        wt = float(np.sum(np.abs(Av))) + 1e-20 if weighting == "denom" else 1.0

        for k in range(r):
            denom = Av[k]
            dlam[k] += wt * (dAv[k] / (denom if abs(denom) > 1e-20 else np.sign(denom)*1e-20))
        wsum += wt

    if wsum > 0:
        dlam /= wsum
    return dlam.astype(np.float32)

def lr_scale_estimate(J, h, Vt, Wt, dJ, cfg: ModelCfg, r=1):
    steps = sorted(Vt.keys())
    vals = []
    for idx, t in enumerate(steps[:-1]):
        t1 = steps[idx+1]
        Dphi_t = dphi(h[t]).astype(np.float32)
        for k in range(r):
            v = Vt[t][:, k]; w_next = Wt[t1][:, k]
            Av = A_times_X(J, Dphi_t, v[:, None], cfg.dt).squeeze()
            denom = float(w_next @ Av)
            dAv = cfg.dt * (dJ @ (Dphi_t * v))
            num = float(w_next @ dAv)
            vals.append(abs(num) / (abs(denom) + 1e-20))
    return float(np.mean(vals)) if len(vals) else 0.0

def mode_response_matrix(J, h, Vt, Wt, dJ, cfg: ModelCfg, r=2, weighting="none"):
    """Time-weighted first-order response matrix; diagonals=Δλ_k, off-diagonals=mixing."""
    steps = sorted(Vt.keys())
    R = np.zeros((r, r), dtype=np.float64)
    wsum = 0.0
    for idx, t in enumerate(steps[:-1]):
        t1 = steps[idx+1]
        Dphi_t = dphi(h[t]).astype(np.float32)

        Av = np.zeros((r,), dtype=np.float64)
        dAv = np.zeros((r,), dtype=np.float64)
        for k in range(r):
            v = Vt[t][:, k]
            w_next = Wt[t1][:, k]
            Av_k = A_times_X(J, Dphi_t, v[:, None], cfg.dt).squeeze()
            Av[k]  = float(w_next @ Av_k)
            dAv[k] = float(w_next @ (cfg.dt * (dJ @ (Dphi_t * v))))

        wt = float(np.sum(np.abs(Av))) + 1e-20 if weighting == "denom" else 1.0

        for k in range(r):
            R[k, k] += wt * (dAv[k] / (Av[k] if abs(Av[k]) > 1e-20 else np.sign(Av[k])*1e-20))
            for ell in range(r):
                if ell == k: continue
                denom = (Av[ell] - Av[k])
                if abs(denom) < 1e-20: continue
                v_k = Vt[t][:, k]
                w_ell_next = Wt[t1][:, ell]
                num = float(w_ell_next @ (cfg.dt * (dJ @ (Dphi_t * v_k))))
                R[ell, k] += wt * (num / denom)

        wsum += wt

    if wsum > 0:
        R /= wsum
    return R.astype(np.float32)


# ===================
# KA utilities
# ===================

def KA_from_core(vs_s, vs_0):
    K_s = sum(np.outer(v, v) for v in vs_s)
    K_0 = sum(np.outer(v, v) for v in vs_0)
    num = np.trace(K_s @ K_0)
    den = np.linalg.norm(K_s, "fro") * np.linalg.norm(K_0, "fro") + 1e-20
    return float(num / den)

def choose_rank_from_gaps(lam0_all, gap_thr=0.05, r_max=4):
    r = 1
    for k in range(r_max-1):
        gap = float(np.mean(lam0_all[:, k] - lam0_all[:, k+1]))
        if gap < gap_thr:
            r = k+2
        else:
            break
    return r

def compute_overlap_weights(Vt, Wt, c_vec, h, r):
    """
    ω_k = |w_k(T)^T c|^{1/2} * (mean_t ||φ(h_t)||^2)^{1/4} for k<=r.
    """
    steps = sorted(Vt.keys())
    tT = steps[-1]
    W_T = Wt[tT][:, :r]
    w_read = np.abs(W_T.T @ c_vec) ** 0.5
    feat_amp = (np.mean([np.sum(phi(h[t])**2) for t in steps[:-1]]) + 1e-20) ** 0.25
    return w_read * feat_amp


# ===================
# Training step (returns scale correction)
# ===================

def small_step_dJ(J, B, Wout, U_batch, y_batch, cfg: ModelCfg, tr: TrainCfg,
                  time_stride=1, normalize='batchT', rel_step_max=None, target_rel_step=None):
    """
    Returns (dJ, scale_corr) where scale_corr is the global rescale applied
    to match target_rel_step / rel_step_max.
    """
    n, T = U_batch.shape[0], cfg.T
    dJ = np.zeros((cfg.N, cfg.N), dtype=np.float32)

    for a in range(n):
        u = U_batch[a]
        h = forward_unroll(J, B, u, cfg)
        logits = logits_from_hT(h[-1], Wout)
        p = F.softmax(torch.tensor(logits), dim=0).numpy()
        onehot = np.zeros((10,), dtype=np.float32); onehot[y_batch[a]] = 1.0
        terminal = Wout @ (p - onehot)
        delta = backprop_sensitivities(J, h, Wout, cfg, terminal)
        if time_stride > 1:
            mask = np.zeros((cfg.T+1,), dtype=np.float32); mask[::time_stride] = 1.0
            delta = (delta.T * mask).T
        G = grad_J_from_delta_and_h(delta, h, cfg)
        dJ += G

    if normalize in ('batch','batchT'):
        dJ /= float(n)
    if normalize == 'batchT':
        dJ /= float(T)

    # base scaling
    dJ *= (-tr.eta * tr.step_time)
    scale_corr = 1.0

    # match target relative step (global rescale)
    if target_rel_step is not None:
        cur = float(np.linalg.norm(dJ) / (np.linalg.norm(J) + 1e-20))
        if cur > 0:
            s = (target_rel_step / cur)
            dJ *= s
            scale_corr *= s

    rel_step = float(np.linalg.norm(dJ) / (np.linalg.norm(J) + 1e-20))
    print(f"[STEP] ||ΔJ||_F/||J||_F = {rel_step:.3e} (normalize={normalize})")

    # optional clip (additional rescale)
    if rel_step_max is not None and rel_step > rel_step_max:
        s = rel_step_max / rel_step
        dJ *= s
        scale_corr *= s
        print(f"[STEP] Clipped ΔJ by {s:.3e} to meet rel_step_max={float(rel_step_max):g}")

    return dJ, scale_corr


# ===================
# Stochastic extension (noise on λ)
# ===================

def compute_grad_J(J, B, Wout, U_batch, y_batch, cfg: ModelCfg,
                   time_stride=1, normalize='batchT'):
    """Loss gradient ∂L/∂J with the same normalization used in training (no -η factor)."""
    n, T = U_batch.shape[0], cfg.T
    Gtot = np.zeros((cfg.N, cfg.N), dtype=np.float32)
    for a in range(n):
        u = U_batch[a]
        h = forward_unroll(J, B, u, cfg)
        logits = logits_from_hT(h[-1], Wout)
        p = F.softmax(torch.tensor(logits), dim=0).numpy()
        onehot = np.zeros((10,), dtype=np.float32); onehot[y_batch[a]] = 1.0
        terminal = Wout @ (p - onehot)
        delta = backprop_sensitivities(J, h, Wout, cfg, terminal)
        if time_stride > 1:
            mask = np.zeros((cfg.T+1,), dtype=np.float32); mask[::time_stride] = 1.0
            delta = (delta.T * mask).T
        G = grad_J_from_delta_and_h(delta, h, cfg)
        Gtot += G
    if normalize in ('batch','batchT'):
        Gtot /= float(n)
    if normalize == 'batchT':
        Gtot /= float(T)
    return Gtot

def precompute_local_quantities(J, V_base, W_base, h_base, cfgM_clv, r_use, Tsub, seed):
    """
    Precompute for noise projection:
    - selected time indices (same across examples),
    - s_tk = Dphi ⊙ v_k(t),
    - w_next(t,k),
    - denom m_{k,t} = w_{k,t+1}^T A_t v_{k,t},
    - normalized time weights Wnorm (denominator weighting).
    """
    rng = np.random.RandomState(seed + 777)
    n = len(V_base)
    steps = sorted(V_base[0].keys())
    steps_eff = steps[:-1] if len(steps) > 1 else steps
    if Tsub is not None and Tsub < len(steps_eff):
        sel_idx = sorted(rng.choice(len(steps_eff), size=Tsub, replace=False))
    else:
        sel_idx = list(range(len(steps_eff)))
    sel_steps = [steps_eff[i] for i in sel_idx]

    s_tk = [[None for _ in range(len(sel_steps))] for __ in range(n)]  # (a)[j]->(N,r)
    wnext = [[None for _ in range(len(sel_steps))] for __ in range(n)] # (a)[j]->(N,r)
    denom = [[None for _ in range(len(sel_steps))] for __ in range(n)] # (a)[j]->(r,)
    Wtime = np.zeros((n, len(sel_steps)), dtype=np.float32)

    for a in range(n):
        for jj, t in enumerate(sel_steps):
            idx_full = steps.index(t)
            t1 = steps[idx_full + 1] if idx_full + 1 < len(steps) else steps[idx_full]
            Dphi_t = dphi(h_base[a][t]).astype(np.float32)
            Vmat = V_base[a][t][:,:r_use]
            Wn1 = W_base[a][t1][:,:r_use]
            s = (Dphi_t[:, None] * Vmat).astype(np.float32)  # (N,r)
            Av = A_times_X(J, Dphi_t, Vmat, cfgM_clv.dt)      # (N,r)
            m = np.sum(Wn1 * Av, axis=0).astype(np.float32)   # (r,)
            s_tk[a][jj] = s
            wnext[a][jj] = Wn1
            denom[a][jj] = m
            Wtime[a, jj] = float(np.abs(m).sum())

    Wsum = np.sum(Wtime, axis=1, keepdims=True) + 1e-20
    Wnorm = Wtime / Wsum
    return sel_steps, s_tk, wnext, denom, Wnorm

def estimate_lambda_noise_block(
    J, B, Wout,
    U_noise, y_noise, ds_noise,             # either (U_noise,y_noise) or ds_noise (dataset)
    cfgM_clv,
    V_base, W_base, h_base, r_use,
    time_stride, eta, step_time, scale_corr_for_step, normalize_grad,
    M, micro_sz, Tsub, seed, permuted, stoch_source
):
    """
    Estimate σ^2_{λ_k}(a) per example/mode from micro-batch gradient variance.
    If stoch_source=='dataset', draw fresh micro-batches from the full MNIST train set.
    Else sample micro-batches from U_noise (current training/eval batch).
    """
    n = len(V_base)
    denom_eps = 1e-20

    sel_steps, s_tk, wnext, denom, Wnorm = precompute_local_quantities(
        J, V_base, W_base, h_base, cfgM_clv, r_use, Tsub, seed
    )

    accum = np.zeros((M, n, r_use), dtype=np.float64)
    rng = np.random.RandomState(seed + 1001)

    for jj in range(M):
        if stoch_source == "dataset" and ds_noise is not None:
            idx = rng.choice(len(ds_noise), size=micro_sz, replace=False)
            x = torch.stack([ds_noise[i][0] for i in idx], dim=0)  # (m,1,28,28)
            y = torch.tensor([ds_noise[i][1] for i in idx], dtype=torch.long)
            x = x.view(micro_sz, 28*28)
            if permuted:
                gen = torch.Generator().manual_seed(seed + jj)
                perm = torch.randperm(28*28, generator=gen)
                x = x[:, perm]
            U_sub = x.unsqueeze(-1).contiguous().numpy().astype(np.float32)
            y_sub = y.numpy().astype(np.int64)
        else:
            m_eff = min(micro_sz, U_noise.shape[0])
            idx = rng.choice(U_noise.shape[0], size=m_eff, replace=False)
            U_sub = U_noise[idx]
            y_sub = y_noise[idx]

        # gradient with training normalization; then scale as in actual step
        G = compute_grad_J(J, B, Wout, U_sub, y_sub, cfgM_clv,
                           time_stride=time_stride, normalize=normalize_grad)
        G_step = (-eta * step_time) * scale_corr_for_step * G  # (N,N)

        # project along CLV-induced directions per example/mode
        for a in range(n):
            for k in range(r_use):
                acc = 0.0
                for j, t in enumerate(sel_steps):
                    s = s_tk[a][j][:, k]               # (N,)
                    w = wnext[a][j][:, k]             # (N,)
                    m = denom[a][j][k]
                    val = float(w @ (G_step @ s))
                    acc += Wnorm[a, j] * (val / (m if abs(m) > denom_eps else np.sign(m)*denom_eps))
                accum[jj, a, k] = acc

    sigma2 = np.var(accum, axis=0, ddof=1).astype(np.float32)  # (n,r)
    return sigma2


# ===================
# Amplitude TRANSPORT across re-linearizations
# ===================

def transport_amplitudes(A_amp, V_old, W_old, V_new, W_new,
                         h_new, J_new, cfgM_clv, r, weighting="denom"):
    """
    Transport per-example amplitudes A_amp[a] (shape r,) from old CLV basis to new CLV basis:
    A_new = T_a @ A_old, where T_a is a time-weighted average of W_new^T V_old (r x r).
    """
    n = len(V_new)
    A_new = np.zeros_like(A_amp)  # (n,r)
    for a in range(n):
        steps = sorted(V_new[a].keys())
        Ts = []
        wt = []
        for idx, t in enumerate(steps[:-1]):
            t1 = steps[idx+1]
            Dphi_t = dphi(h_new[a][t]).astype(np.float32)
            Vn = V_new[a][t][:,:r]
            Wn1 = W_new[a][t1][:,:r]
            # denominator weight from NEW basis
            Av = A_times_X(J_new, Dphi_t, Vn, cfgM_clv.dt)
            m = np.abs(np.sum(Wn1 * Av, axis=0)).sum() + 1e-20
            wt.append(m)
            # overlap map W_new^T V_old at time t
            Ts.append(Wn1.T @ V_old[a][t][:,:r])  # (r,r)
        wt = np.array(wt, dtype=np.float64); wt /= wt.sum()
        T = sum(w*Ti for w,Ti in zip(wt, Ts)).astype(np.float32)
        A_new[a,:] = (T @ A_amp[a,:]).astype(np.float32)
    return A_new


# ===================
# === CI / Uncertainty bands ===
# ===================

def ka_ci_delta(vsp, K0, lam_var):
    """
    Delta-method sd for KA: sd ≈ sqrt( Σ_{a,k} (∂KA/∂λ_{ak})^2 Var[λ_{ak}] ).
    Using: ∇_K KA = 1/||K0|| [ K0/||K|| - (tr(K K0)/||K||^3) K ], and
           ∂K/∂λ_{ak} = (∂v_k/∂λ_{ak}) v_k^T + v_k (∂v_k/∂λ_{ak})^T
           with ∂v_k[a]/∂λ_{ak} = 0.5 v_k[a] ⇒ total contribution = v_k ⊙ (∇_K KA v_k).
    """
    n = vsp[0].shape[0]; r = len(vsp)
    K = sum(np.outer(v, v) for v in vsp)
    K0_norm = np.linalg.norm(K0, "fro") + 1e-20
    g = float(np.trace(K @ K0))
    h2 = float(np.trace(K @ K)) + 1e-30
    h = math.sqrt(h2)
    gradK = (K0 / (h * K0_norm)) - (g / ((h**3) * K0_norm)) * K  # symmetric

    var_KA = 0.0
    for k in range(r):
        v = vsp[k]                             # (n,)
        svec = gradK @ v                       # (n,)
        grad_lam = v * svec                    # elementwise
        var_KA += float(np.sum((grad_lam**2) * lam_var[:, k]))
    sd = math.sqrt(max(var_KA, 0.0))
    return sd

def ka_ci_mc(amplitudes, lam_mean, lam_var, m0, K0, vs0, nsamp=200):
    """
    Monte-Carlo CI: sample λ ~ N(mean, var), build v_k = amp * exp(0.5*(λ - m0)),
    compute KA for each sample against vs0.
    amplitudes: (n,r) matrix (A_amp for orientation-aware, else weights_cur)
    """
    n, r = amplitudes.shape
    S = nsamp
    kalist = []
    for _ in range(S):
        lam_s = lam_mean + np.random.normal(0.0, 1.0, size=lam_mean.shape) * np.sqrt(np.maximum(lam_var, 0.0))
        vsp_s = [ amplitudes[:,k] * np.exp(0.5*(lam_s[:,k] - m0[k])) for k in range(r) ]
        K_s = sum(np.outer(v, v) for v in vsp_s)
        K0_norm = np.linalg.norm(K0, "fro") + 1e-20
        num = np.trace(K_s @ sum(np.outer(v, v) for v in vs0))
        den = np.linalg.norm(K_s, "fro") * np.linalg.norm(sum(np.outer(v, v) for v in vs0), "fro") + 1e-20
        kalist.append(float(num/den))
    kalist = np.array(kalist, dtype=np.float64)
    return kalist


# ===================
# Main
# ===================

def run(cfgM: ModelCfg, cfgT: TrainCfg, cfgE: ExpCfg):
    set_seed(cfgE.seed)
    ensure_dir(cfgE.outdir)

    # Evaluation batch (fixed): used for K0 and measured KA each step
    U_eval, y_eval = load_seq_mnist(cfgE.batch, permuted=cfgE.permuted, seed=cfgE.seed)
    U_clv = U_eval[:, ::cfgE.time_stride, :] if cfgE.time_stride > 1 else U_eval
    cfgM_clv = ModelCfg(N=cfgM.N, M=cfgM.M, T=U_clv.shape[1], dt=cfgM.dt, g=cfgM.g)

    # Training data source
    ds_train = datasets.MNIST(root="./data", train=True, download=True, transform=transforms.ToTensor())

    print(f"[Data] sMNIST batch={cfgE.batch}, permuted={cfgE.permuted}, T={cfgM.T} (CLV T'={cfgM_clv.T})")
    J, B, Wout = init_params(cfgM, seed=cfgE.seed)
    print(f"[Init] N={cfgM.N}, g={cfgM.g}, dt={cfgM.dt}; rank={cfgE.rank}, rank_adaptive={cfgE.rank_adaptive}")

    # K0 at initialization (measured on the *evaluation* batch)
    t0 = time.time()
    K0 = emp_ntk_gram_J(J, B, Wout, U_eval, cfgM, time_stride=1,
                        kernel_type=cfgE.kernel_type, y_batch=y_eval)
    print(f"[NTK] Built K0 in {time.time()-t0:.2f}s; KA(K0,K0)=1.0")

    # Helper: CLVs/FTLEs bundle at a given J on the EVAL batch
    def compute_clv_bundle(J_base, r0):
        lam0_all = np.zeros((U_eval.shape[0], r0), dtype=np.float32)
        Vts, Wts, hs = [], [], []
        for a in range(U_eval.shape[0]):
            h = forward_unroll(J_base, B, U_clv[a], cfgM_clv)
            Vt = ginelli_right_CLV(J_base, h, cfgM_clv, r=r0, seed=cfgE.seed+a, time_stride=cfgE.time_stride)
            Wt = left_CLV_from_adjoint_biorth(J_base, h, Vt, cfgM_clv, r=r0, seed=cfgE.seed+a, time_stride=cfgE.time_stride)
            lam0 = lam_from_local_gammas(J_base, h, Vt, Wt, cfgM_clv, r=r0, time_stride=cfgE.time_stride)
            lam0, Vt, Wt = sort_modes_desc(lam0, Vt, Wt)
            lam0_all[a] = lam0
            Vts.append(Vt); Wts.append(Wt); hs.append(h)
        return lam0_all, Vts, Wts, hs

    # Initial CLVs/FTLEs (EVAL)
    r0 = cfgE.r_max if cfgE.rank_adaptive else max(cfgE.rank, 1)
    print(f"[LE] Computing CLVs and FTLEs up to rank r0={r0} for each example...")
    lam_init, V_init, W_init, h_init = compute_clv_bundle(J, r0)
    mean_gap12 = np.mean(lam_init[:,0]-lam_init[:,1]) if r0 >= 2 else np.nan

    r_use = choose_rank_from_gaps(lam_init, gap_thr=cfgE.gap_thr, r_max=cfgE.r_max) if cfgE.rank_adaptive else cfgE.rank
    print(f"[LE] Mean gap λ1-λ2={mean_gap12:.4f}; using rank r={r_use}")

    # ----- Overlap weights (policy) -----
    weights_init = np.ones((U_eval.shape[0], r_use), dtype=np.float32)
    if cfgE.overlap_weights:
        if cfgE.kernel_type == "loss":
            for a in range(U_eval.shape[0]):
                logits0 = logits_from_hT(h_init[a][-1], Wout)
                p0 = F.softmax(torch.tensor(logits0), dim=0).numpy()
                onehot = np.zeros((10,), dtype=np.float32); onehot[y_eval[a]] = 1.0
                c_vec_a = Wout @ (p0 - onehot)
                wts = compute_overlap_weights(V_init[a], W_init[a], c_vec_a, h_init[a], r_use)
                weights_init[a, :len(wts)] = wts[:r_use]
        else:
            c_vec = Wout.mean(axis=1)
            for a in range(U_eval.shape[0]):
                wts = compute_overlap_weights(V_init[a], W_init[a], c_vec, h_init[a], r_use)
                weights_init[a, :len(wts)] = wts[:r_use]
    weights_cur = weights_init.copy()     # carried across steps per policy

    # vs0 (initial "core") with per-mode stabilization; m0 is fixed reference for KA
    m0 = np.array([np.max(lam_init[:,k]) for k in range(r_use)], dtype=np.float32)
    vs0 = [weights_init[:,k] * np.exp(0.5*(lam_init[:,k] - m0[k])) for k in range(r_use)]

    # Predictor state (EVAL)
    J_cur = J.copy()
    lam_base, V_base, W_base, h_base = lam_init, V_init, W_init, h_init
    lam_mean = lam_base[:, :r_use].copy()
    lam_var  = np.zeros_like(lam_mean)

    # Orientation-aware amplitude A_amp on EVAL examples
    A_amp = None  # shape (n_eval, r_use)

    KA_pred_series, KA_meas_series, rel_steps_series, lr_series = [], [], [], []
    KA_lo_series, KA_hi_series = [], []

    # Stochastic: per-block variance & scale reference
    sigma2_block = np.zeros_like(lam_mean)
    scale_ref_block = 1.0

    # cache for K0 norm and K0_core used in MC
    K0_core = sum(np.outer(v, v) for v in vs0)
    K0_norm = np.linalg.norm(K0_core, "fro") + 1e-20

    # ==========================
    # Multi-step training loop
    # ==========================
    for s in range(1, cfgE.num_steps + 1):

        # Choose TRAINING batch for this step
        if cfgE.resample_data:
            U_train, y_train = draw_seq_from_dataset(ds_train, cfgE.batch, permuted=cfgE.permuted, seed=cfgE.seed + 10000 + s)
        else:
            U_train, y_train = U_eval, y_eval

        # Re-linearize at START of block (on EVAL)
        if cfgE.predictor == "relin" and (s == 1 or (s-1) % cfgE.relin_interval == 0):
            print(f"[RELIN] Recomputing CLVs/FTLEs at step {s-1} ...")
            V_prev, W_prev = V_base, W_base  # save to TRANSPORT from
            lam_base, V_base, W_base, h_base = compute_clv_bundle(J_cur, r0)
            lam_mean = lam_base[:, :r_use].copy()
            lam_var  = np.zeros_like(lam_mean)

            # (A) Overlap weights refresh policy
            if cfgE.weights_refresh == "relin":
                if cfgE.overlap_weights:
                    if cfgE.kernel_type == "loss":
                        for a in range(U_eval.shape[0]):
                            logits_b = logits_from_hT(h_base[a][-1], Wout)
                            p_b = F.softmax(torch.tensor(logits_b), dim=0).numpy()
                            onehot = np.zeros((10,), dtype=np.float32); onehot[y_eval[a]] = 1.0
                            c_vec_a = Wout @ (p_b - onehot)
                            wts = compute_overlap_weights(V_base[a], W_base[a], c_vec_a, h_base[a], r_use)
                            weights_cur[a, :len(wts)] = wts[:r_use]
                    else:
                        c_vec = Wout.mean(axis=1)
                        for a in range(U_eval.shape[0]):
                            wts = compute_overlap_weights(V_base[a], W_base[a], c_vec, h_base[a], r_use)
                            weights_cur[a, :len(wts)] = wts[:r_use]
            elif cfgE.weights_refresh == "none":
                weights_cur[:] = 1.0
            # else 'init': keep weights_cur untouched (frozen from init)

            # (B) Orientation amplitudes: initialize or TRANSPORT
            if cfgE.orientation_aware:
                if A_amp is None:
                    A_amp = np.stack([weights_cur[:,k] for k in range(r_use)], axis=1).astype(np.float32)
                else:
                    A_amp = transport_amplitudes(A_amp, V_prev, W_prev, V_base, W_base,
                                                 h_base, J_cur, cfgM_clv, r_use, weighting=cfgE.time_weighting)

            # (C) stochastic σ²_λ for the new block (optional)
            if cfgE.stoch_predictor:
                # Probe scaling (do not advance J)
                dJ_probe, scale_corr_probe = small_step_dJ(
                    J_cur, B, Wout, U_train, y_train, cfgM, TrainCfg(cfgT.eta, cfgT.step_time),
                    time_stride=cfgE.time_stride,
                    normalize=cfgE.normalize_grad,
                    rel_step_max=cfgE.rel_step_max,
                    target_rel_step=cfgE.target_rel_step
                )
                scale_ref_block = scale_corr_probe

                # Choose source for noise estimation
                if cfgE.stoch_source == "dataset":
                    U_noise, y_noise, ds_noise = None, None, ds_train
                else:
                    U_noise, y_noise, ds_noise = U_train, y_train, None

                sigma2_block = estimate_lambda_noise_block(
                    J_cur, B, Wout,
                    U_noise, y_noise, ds_noise,
                    cfgM_clv,
                    V_base, W_base, h_base, r_use,
                    time_stride=cfgE.time_stride, eta=cfgT.eta, step_time=cfgT.step_time,
                    scale_corr_for_step=1.0, normalize_grad=cfgE.normalize_grad,
                    M=cfgE.stoch_M, micro_sz=cfgE.stoch_micro, Tsub=cfgE.stoch_Tsub,
                    seed=cfgE.seed, permuted=cfgE.permuted, stoch_source=cfgE.stoch_source
                )
                print(f"[STOCH] Estimated mean σ²_λ over (a,k): {float(np.mean(sigma2_block)):.3e}")

        # Controlled step on current J (TRAIN batch)
        dJ, scale_corr_step = small_step_dJ(J_cur, B, Wout, U_train, y_train, cfgM, TrainCfg(cfgT.eta, cfgT.step_time),
                           time_stride=cfgE.time_stride,
                           normalize=cfgE.normalize_grad,
                           rel_step_max=cfgE.rel_step_max,
                           target_rel_step=cfgE.target_rel_step)
        rel_steps_series.append(float(np.linalg.norm(dJ) / (np.linalg.norm(J_cur) + 1e-20)))

        # Predict deterministic Δλ for this step (EVAL CLVs)
        dlam_block = np.zeros((U_eval.shape[0], r_use), dtype=np.float32)
        for a in range(U_eval.shape[0]):
            Vt_use = {t: V_base[a][t][:,:r_use] for t in V_base[a]}
            Wt_use = {t: W_base[a][t][:,:r_use] for t in W_base[a]}
            dlam_block[a] = predict_delta_lambda(J_cur, h_base[a], Vt_use, Wt_use, dJ,
                                                 cfgM_clv, r=r_use, time_stride=cfgE.time_stride,
                                                 weighting=cfgE.time_weighting)

        # Linear-response sanity (report on example 0)
        lr_scale = lr_scale_estimate(J_cur, h_base[0],
                                     {t: V_base[0][t][:,:r_use] for t in V_base[0]},
                                     {t: W_base[0][t][:,:r_use] for t in W_base[0]},
                                     dJ, cfgM_clv, r=r_use)
        lr_series.append(lr_scale)
        print(f"[LR] mean |num/den| ≈ {lr_scale:.3e} (smaller is better for first-order)")

        # Stochastic update on λ mean/var (per step)
        if cfgE.stoch_predictor:
            scale_ratio = (scale_corr_step / (scale_ref_block if scale_ref_block != 0 else 1.0))
            sigma2_step = (scale_ratio ** 2) * sigma2_block
            lam_var  = lam_var  + sigma2_step
            lam_mean = lam_mean + dlam_block - 0.5 * sigma2_step
        else:
            lam_mean = lam_mean + dlam_block

        # Orientation-aware amplitude update (deterministic mixing)
        if cfgE.orientation_aware:
            if A_amp is None:
                A_amp = np.stack([weights_cur[:,k] for k in range(r_use)], axis=1).astype(np.float32)
            for a in range(U_eval.shape[0]):
                Vt_use = {t: V_base[a][t][:,:r_use] for t in V_base[a]}
                Wt_use = {t: W_base[a][t][:,:r_use] for t in W_base[a]}
                Rmat = mode_response_matrix(J_cur, h_base[a], Vt_use, Wt_use, dJ, cfgM_clv,
                                            r=r_use, weighting=cfgE.time_weighting)
                if cfgE.mixing_mode == "skew":
                    G = 0.5 * (Rmat - Rmat.T)
                else:
                    G = Rmat - np.diag(np.diag(Rmat))
                Mmix = np.eye(r_use, dtype=np.float32) + 0.5 * cfgE.mixing_damp * G
                A_amp[a, :] = (Mmix @ A_amp[a, :]).astype(np.float32)

            if cfgE.stoch_predictor:
                vsp = [ (A_amp[:,k] * np.exp(0.5*(lam_mean[:,k] - m0[k]) + 0.125*lam_var[:,k])).astype(np.float32)
                        for k in range(r_use) ]
            else:
                vsp = [ (A_amp[:,k] * np.exp(0.5*(lam_mean[:,k] - m0[k]))).astype(np.float32)
                        for k in range(r_use) ]
            amplitudes_for_mc = A_amp
        else:
            if cfgE.stoch_predictor:
                vsp = [ (weights_cur[:,k] * np.exp(0.5*(lam_mean[:,k] - m0[k]) + 0.125*lam_var[:,k])).astype(np.float32)
                        for k in range(r_use) ]
            else:
                vsp = [ (weights_cur[:,k] * np.exp(0.5*(lam_mean[:,k] - m0[k]))).astype(np.float32)
                        for k in range(r_use) ]
            amplitudes_for_mc = weights_cur

        # Predicted KA to initialization (EVAL)
        KA_pred_s = KA_from_core(vsp, vs0)
        KA_pred_series.append(KA_pred_s)

        # === CI computation (optional) ===
        if cfgE.stoch_predictor and cfgE.stoch_ci:
            alpha = cfgE.stoch_ci_alpha
            z = NormalDist().inv_cdf(0.5 * (1.0 + alpha))
            if cfgE.stoch_ci_method == "delta":
                sd = ka_ci_delta(vsp, K0_core, lam_var)
                lo = max(0.0, min(1.0, KA_pred_s - z * sd))
                hi = max(0.0, min(1.0, KA_pred_s + z * sd))
            else:  # 'mc'
                samples = ka_ci_mc(amplitudes_for_mc, lam_mean, lam_var, m0, K0_core, vs0,
                                   nsamp=cfgE.stoch_mc_samples)
                lo = float(np.quantile(samples, (1.0 - alpha)/2.0))
                hi = float(np.quantile(samples, 1.0 - (1.0 - alpha)/2.0))
                lo = max(0.0, min(1.0, lo)); hi = max(0.0, min(1.0, hi))
            KA_lo_series.append(lo); KA_hi_series.append(hi)
        else:
            KA_lo_series.append(KA_pred_s)
            KA_hi_series.append(KA_pred_s)

        # Apply actual step and measure KA to K0 (EVAL)
        J_next = J_cur + dJ
        K_s = emp_ntk_gram_J(J_next, B, Wout, U_eval, cfgM, time_stride=1,
                             kernel_type=cfgE.kernel_type, y_batch=y_eval)
        KA_meas_s = kernel_alignment(K_s, K0)
        KA_meas_series.append(KA_meas_s)
        print(f"[STEP {s:04d}] KA_pred={KA_pred_s:.6f}   KA_meas={KA_meas_s:.6f}")

        J_cur = J_next

    # ==========================
    # Final diagnostics
    # ==========================
    lam_final, V_fin, W_fin, h_fin = compute_clv_bundle(J_cur, r0)
    dlam_meas_final = lam_final[:, :r_use] - lam_init[:, :r_use]
    dlam_pred_final = lam_mean - lam_init[:, :r_use]

    def safe_corr(x,y):
        sx, sy = np.std(x), np.std(y)
        return float(np.cov(x,y, bias=True)[0,1]/(sx*sy+1e-20)) if sx>0 and sy>0 else 0.0

    for k in range(r_use):
        c = safe_corr(dlam_pred_final[:,k], dlam_meas_final[:,k])
        print(f"[FINAL Δλ{k+1}] corr(pred, meas) = {c:.3f}")

    ensure_dir(cfgE.outdir)
    np.savez(os.path.join(cfgE.outdir, "seqmnist_ka_results_multistep.npz"),
             KA_pred=np.array(KA_pred_series),
             KA_meas=np.array(KA_meas_series),
             KA_lo=np.array(KA_lo_series),
             KA_hi=np.array(KA_hi_series),
             rel_steps=np.array(rel_steps_series),
             lr_scale=np.array(lr_series),
             lam_init=lam_init, lam_final=lam_final,
             dlam_pred_final=dlam_pred_final, dlam_meas_final=dlam_meas_final)

    # Plots
    plt.figure()
    steps = np.arange(1, len(KA_pred_series)+1)
    plt.plot(steps, KA_meas_series, label="Measured KA")
    plt.plot(steps, KA_pred_series, label="Predicted KA (mean)")
    if cfgE.stoch_predictor and cfgE.stoch_ci:
        plt.fill_between(steps, KA_lo_series, KA_hi_series, alpha=0.25, label=f"{int(cfgE.stoch_ci_alpha*100)}% CI")
    plt.xlabel("Training step"); plt.ylabel("KA to init")
    tag = ("stoch," + cfgE.stoch_source) if cfgE.stoch_predictor else "det"
    plt.title(f"sMNIST KA drift (predictor={cfgE.predictor}, r={r_use}, kernel={cfgE.kernel_type}, {tag})")
    plt.legend(); plt.savefig(os.path.join(cfgE.outdir, "ka_vs_steps.png"), dpi=150); plt.close()

    plt.figure()
    plt.plot(lr_series)
    plt.xlabel("Training step"); plt.ylabel("LR scale 〈|num/den|〉")
    plt.title("Linear-response scale per step (smaller is better)")
    plt.savefig(os.path.join(cfgE.outdir, "lr_scale_vs_steps.png"), dpi=150); plt.close()

    plt.figure()
    plt.scatter([KA_pred_series[-1]],[KA_meas_series[-1]])
    lo = min(KA_pred_series[-1], KA_meas_series[-1]) - 0.05
    hi = max(KA_pred_series[-1], KA_meas_series[-1]) + 0.05
    plt.plot([lo,hi],[lo,hi])
    plt.xlabel("Predicted KA"); plt.ylabel("Measured KA")
    plt.title(f"sMNIST KA (final, r={r_use})")
    plt.savefig(os.path.join(cfgE.outdir, "ka_pred_vs_meas_final.png"), dpi=150); plt.close()

    plt.figure()
    plt.scatter(dlam_pred_final[:,0], dlam_meas_final[:,0])
    lo = float(min(dlam_pred_final[:,0].min(), dlam_meas_final[:,0].min()) - 0.01)
    hi = float(max(dlam_pred_final[:,0].max(), dlam_meas_final[:,0].max()) + 0.01)
    plt.plot([lo,hi],[lo,hi])
    plt.xlabel("Predicted Δλ1"); plt.ylabel("Measured Δλ1")
    plt.title("Δλ1 per example (final)")
    plt.savefig(os.path.join(cfgE.outdir, "dlambda1_pred_vs_meas_final.png"), dpi=150); plt.close()

    print(f"[SAVE] Wrote results & figures to {cfgE.outdir}")


# ===================
# CLI
# ===================

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Sequential MNIST: Lyapunov→KA predictor (deterministic + stochastic + CIs)")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--gain", type=float, default=1.1)
    p.add_argument("--eta", type=float, default=1e-3)
    p.add_argument("--rank", type=int, default=1)
    p.add_argument("--rank-adaptive", action="store_true")
    p.add_argument("--r-max", type=int, default=4)
    p.add_argument("--gap-thr", type=float, default=0.05)
    p.add_argument("--time-stride", type=int, default=1)
    p.add_argument("--permuted", action="store_true")
    p.add_argument("--normalize-grad", type=str, default="batchT", choices=["none","batch","batchT"])
    p.add_argument("--rel-step-max", type=float, default=5e-4)
    p.add_argument("--target-rel-step", type=float, default=None)
    p.add_argument("--overlap-weights", action="store_true")
    p.add_argument("--num-steps", type=int, default=1)
    p.add_argument("--predictor", type=str, default="relin", choices=["frozen","relin"])
    p.add_argument("--relin-interval", type=int, default=50)
    p.add_argument("--kernel-type", type=str, default="loss", choices=["logits","loss"])
    p.add_argument("--orientation-aware", action="store_true")
    p.add_argument("--mixing-damp", type=float, default=1.0)
    p.add_argument("--mixing-mode", type=str, default="skew", choices=["skew","offdiag"])
    p.add_argument("--time-weighting", type=str, default="denom", choices=["none","denom"])
    p.add_argument("--weights-refresh", type=str, default="init", choices=["init","relin","none"])
    p.add_argument("--stoch-predictor", action="store_true")
    p.add_argument("--stoch-source", type=str, default="batch", choices=["batch","dataset"])
    p.add_argument("--stoch-M", type=int, default=8)
    p.add_argument("--stoch-micro", type=int, default=16)
    p.add_argument("--stoch-Tsub", type=int, default=32)
    p.add_argument("--resample-data", action="store_true")
    # CI flags
    p.add_argument("--stoch-ci", action="store_true")
    p.add_argument("--stoch-ci-method", type=str, default="delta", choices=["delta","mc"])
    p.add_argument("--stoch-ci-alpha", type=float, default=0.95)
    p.add_argument("--stoch-mc-samples", type=int, default=200)

    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--outdir", type=str, default="outputs")
    args = p.parse_args()

    cfgM = ModelCfg(N=args.hidden, M=1, T=784, dt=1.0, g=args.gain)
    cfgT = TrainCfg(eta=args.eta, step_time=1.0)
    cfgE = ExpCfg(batch=args.batch, permuted=args.permuted,
                  rank=args.rank, rank_adaptive=args.rank_adaptive,
                  r_max=args.r_max, gap_thr=args.gap_thr,
                  time_stride=args.time_stride,
                  normalize_grad=args.normalize_grad,
                  rel_step_max=args.rel_step_max,
                  target_rel_step=args.target_rel_step,
                  overlap_weights=args.overlap_weights,
                  num_steps=args.num_steps,
                  predictor=args.predictor,
                  relin_interval=args.relin_interval,
                  kernel_type=args.kernel_type,
                  orientation_aware=args.orientation_aware,
                  mixing_damp=args.mixing_damp,
                  mixing_mode=args.mixing_mode,
                  time_weighting=args.time_weighting,
                  weights_refresh=args.weights_refresh,
                  stoch_predictor=args.stoch_predictor,
                  stoch_source=args.stoch_source,
                  stoch_M=args.stoch_M,
                  stoch_micro=args.stoch_micro,
                  stoch_Tsub=args.stoch_Tsub,
                  resample_data=args.resample_data,
                  stoch_ci=args.stoch_ci,
                  stoch_ci_method=args.stoch_ci_method,
                  stoch_ci_alpha=args.stoch_ci_alpha,
                  stoch_mc_samples=args.stoch_mc_samples,
                  seed=args.seed, outdir=args.outdir)
    run(cfgM, cfgT, cfgE)
