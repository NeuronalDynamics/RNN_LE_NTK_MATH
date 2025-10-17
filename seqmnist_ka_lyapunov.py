#!/usr/bin/env python3
# seqmnist_ka_lyapunov.py
# Empirical test of the Lyapunov→KA predictor on sequential MNIST.
# Multi-step training + (frozen / re-linearized) predictor + adjoint CLVs + overlap weights
# + loss/logits NTK + orientation-aware subspace mixing (skew/offdiag) with damping
# + time-weighted linear response (denominator weighting option).

#python seqmnist_ka_lyapunov.py --batch 32 --hidden 64 --gain 1.10 --rank 2 --eta 1e-5 --normalize-grad batchT --kernel-type loss --overlap-weights --orientation-aware --mixing-damp 0.6 --mixing-mode skew --time-weighting denom --target-rel-step 6e-5 --rel-step-max 1.5e-4 --num-steps 200 --predictor relin --relin-interval 2 --time-stride 2

import os
# Optional: helps some Windows/Python stacks with MKL/OpenMP
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse, math, time
from dataclasses import dataclass
from typing import Optional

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
    time_stride: int = 1              # CLV/LE subsampling only; NTK uses full T
    normalize_grad: str = "batchT"    # 'none' | 'batch' | 'batchT'
    rel_step_max: float = 5e-4
    target_rel_step: Optional[float] = None
    overlap_weights: bool = False
    num_steps: int = 1
    predictor: str = "frozen"         # 'frozen' or 'relin'
    relin_interval: int = 50
    kernel_type: str = "logits"       # 'logits' or 'loss'
    orientation_aware: bool = False   # enable subspace-mixing response
    mixing_damp: float = 1.0          # β in M = I + 0.5 β G
    mixing_mode: str = "skew"         # 'skew' or 'offdiag'
    time_weighting: str = "denom"     # 'none' or 'denom'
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

# Jacobian-times-vector
def A_times_X(J, Dphi_t, X, dt=1.0):
    return (1.0 - dt) * X + dt * (J @ (Dphi_t[None, :] * X.T).T)

def AT_times_X(J, Dphi_t, X, dt=1.0):
    return (1.0 - dt) * X + dt * (Dphi_t[:, None] * (J.T @ X))


# ===================
# BPTT pieces (for NTK & training step)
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
    kernel_type='loss'  : <∇_J L(x^α), ∇_J L(x^β)>, with cross-entropy loss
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
        else:  # 'loss'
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
# CLVs (Ginelli) + linear-response Δλ and subspace mixing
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
    """
    Time-weighted first-order prediction of Δλ_k.
    weighting='denom' uses sum_k |w_k^T A v_k| as local weight; 'none' is uniform.
    """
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
    """Mean |num/den| from Δλ formula; keep this small for reliable linear response."""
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
    """
    r x r time-weighted first-order response matrix for subspace mixing.
    Diagonals: local Δλ_k contributions (not used in mixing generator).
    Off-diagonals: first-order invariant-subspace mixing terms.
    """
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

        # accumulate diagonal (Δλ) and off-diagonal mixing
        for k in range(r):
            R[k, k] += wt * (dAv[k] / (Av[k] if abs(Av[k]) > 1e-20 else np.sign(Av[k])*1e-20))
            for ell in range(r):
                if ell == k:
                    continue
                denom = (Av[ell] - Av[k])
                if abs(denom) < 1e-20:
                    continue
                v_k = Vt[t][:, k]
                w_ell_next = Wt[t1][:, ell]
                num = float(w_ell_next @ (cfg.dt * (dJ @ (Dphi_t * v_k))))
                R[ell, k] += wt * (num / denom)

        wsum += wt

    if wsum > 0:
        R /= wsum
    return R.astype(np.float32)


# ===================
# KA predictor pieces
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
# Single-step on J with normalization & control
# ===================

def small_step_dJ(J, B, Wout, U_batch, y_batch, cfg: ModelCfg, tr: TrainCfg,
                  time_stride=1, normalize='batchT', rel_step_max=None, target_rel_step=None):
    n, T = U_batch.shape[0], cfg.T
    dJ = np.zeros((cfg.N, cfg.N), dtype=np.float32)

    for a in range(n):
        u = U_batch[a]
        h = forward_unroll(J, B, u, cfg)
        logits = logits_from_hT(h[-1], Wout)
        p = F.softmax(torch.tensor(logits), dim=0).numpy()
        onehot = np.zeros((10,), dtype=np.float32); onehot[y_batch[a]] = 1.0
        terminal = Wout @ (p - onehot)  # loss gradient wrt h_T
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

    dJ *= (-tr.eta * tr.step_time)

    if target_rel_step is not None:
        cur = float(np.linalg.norm(dJ) / (np.linalg.norm(J) + 1e-20))
        if cur > 0:
            dJ *= (target_rel_step / cur)

    rel_step = float(np.linalg.norm(dJ) / (np.linalg.norm(J) + 1e-20))
    print(f"[STEP] ||ΔJ||_F/||J||_F = {rel_step:.3e} (normalize={normalize})")
    if rel_step_max is not None and rel_step > rel_step_max:
        scale = rel_step_max / rel_step
        dJ *= scale
        print(f"[STEP] Clipped ΔJ by {scale:.3e} to meet rel_step_max={float(rel_step_max):g}")

    return dJ


# ===================
# Main
# ===================

def run(cfgM: ModelCfg, cfgT: TrainCfg, cfgE: ExpCfg):
    set_seed(cfgE.seed)
    ensure_dir(cfgE.outdir)

    U, y = load_seq_mnist(cfgE.batch, permuted=cfgE.permuted, seed=cfgE.seed)
    U_clv = U[:, ::cfgE.time_stride, :] if cfgE.time_stride > 1 else U
    cfgM_clv = ModelCfg(N=cfgM.N, M=cfgM.M, T=U_clv.shape[1], dt=cfgM.dt, g=cfgM.g)

    print(f"[Data] sMNIST batch={cfgE.batch}, permuted={cfgE.permuted}, T={cfgM.T} (CLV T'={cfgM_clv.T})")
    J, B, Wout = init_params(cfgM, seed=cfgE.seed)
    print(f"[Init] N={cfgM.N}, g={cfgM.g}, dt={cfgM.dt}; rank={cfgE.rank}, rank_adaptive={cfgE.rank_adaptive}")

    # K0 at initialization (full time resolution)
    t0 = time.time()
    K0 = emp_ntk_gram_J(J, B, Wout, U, cfgM, time_stride=1,
                        kernel_type=cfgE.kernel_type, y_batch=y)
    print(f"[NTK] Built K0 in {time.time()-t0:.2f}s; KA(K0,K0)=1.0")

    # Helper: CLVs/FTLEs bundle at a given J
    def compute_clv_bundle(J_base, r0):
        lam0_all = np.zeros((U.shape[0], r0), dtype=np.float32)
        Vts, Wts, hs = [], [], []
        for a in range(U.shape[0]):
            h = forward_unroll(J_base, B, U_clv[a], cfgM_clv)
            Vt = ginelli_right_CLV(J_base, h, cfgM_clv, r=r0, seed=cfgE.seed+a, time_stride=cfgE.time_stride)
            Wt = left_CLV_from_adjoint_biorth(J_base, h, Vt, cfgM_clv, r=r0, seed=cfgE.seed+a, time_stride=cfgE.time_stride)
            lam0 = lam_from_local_gammas(J_base, h, Vt, Wt, cfgM_clv, r=r0, time_stride=cfgE.time_stride)
            lam0, Vt, Wt = sort_modes_desc(lam0, Vt, Wt)
            lam0_all[a] = lam0
            Vts.append(Vt); Wts.append(Wt); hs.append(h)
        return lam0_all, Vts, Wts, hs

    # Initial CLVs/FTLEs up to r0
    r0 = cfgE.r_max if cfgE.rank_adaptive else max(cfgE.rank, 1)
    print(f"[LE] Computing CLVs and FTLEs up to rank r0={r0} for each example...")
    lam_init, V_init, W_init, h_init = compute_clv_bundle(J, r0)
    mean_gap12 = np.mean(lam_init[:,0]-lam_init[:,1]) if r0 >= 2 else np.nan

    r_use = choose_rank_from_gaps(lam_init, gap_thr=cfgE.gap_thr, r_max=cfgE.r_max) if cfgE.rank_adaptive else cfgE.rank
    print(f"[LE] Mean gap λ1-λ2={mean_gap12:.4f}; using rank r={r_use}")

    # ----- weights at initialization (weights_init) and current (weights_cur) -----
    weights_init = np.ones((U.shape[0], r_use), dtype=np.float32)
    if cfgE.overlap_weights:
        if cfgE.kernel_type == "loss":
            for a in range(U.shape[0]):
                logits0 = logits_from_hT(h_init[a][-1], Wout)
                p0 = F.softmax(torch.tensor(logits0), dim=0).numpy()
                onehot = np.zeros((10,), dtype=np.float32); onehot[y[a]] = 1.0
                c_vec_a = Wout @ (p0 - onehot)
                wts = compute_overlap_weights(V_init[a], W_init[a], c_vec_a, h_init[a], r_use)
                weights_init[a, :len(wts)] = wts[:r_use]
        else:
            c_vec = Wout.mean(axis=1)
            for a in range(U.shape[0]):
                wts = compute_overlap_weights(V_init[a], W_init[a], c_vec, h_init[a], r_use)
                weights_init[a, :len(wts)] = wts[:r_use]
    # current weights start equal to init and will be refreshed at re-linearizations
    weights_cur = weights_init.copy()

    # vs0 (initial "core") with per-mode stabilization; m0 is fixed reference for all steps
    m0 = np.array([np.max(lam_init[:,k]) for k in range(r_use)], dtype=np.float32)
    vs0 = [weights_init[:,k] * np.exp(0.5*(lam_init[:,k] - m0[k])) for k in range(r_use)]

    # Predictor state
    J_cur = J.copy()
    lam_base, V_base, W_base, h_base = lam_init, V_init, W_init, h_init
    lam_pred = lam_base[:, :r_use].copy()  # will be updated each step

    # Orientation-aware amplitude (per example, r_use modes), initialized lazily
    A_amp = None  # shape (n, r_use)

    KA_pred_series, KA_meas_series, rel_steps_series, lr_series = [], [], [], []

    # ==========================
    # Multi-step training loop
    # ==========================
    for s in range(1, cfgE.num_steps + 1):

        # Re-linearize at START of block for 'relin'
        if cfgE.predictor == "relin" and (s == 1 or (s-1) % cfgE.relin_interval == 0):
            print(f"[RELIN] Recomputing CLVs/FTLEs at step {s-1} ...")
            lam_base, V_base, W_base, h_base = compute_clv_bundle(J_cur, r0)
            lam_pred = lam_base[:, :r_use].copy()

            # Refresh overlap weights at the NEW baseline
            if cfgE.overlap_weights:
                if cfgE.kernel_type == "loss":
                    for a in range(U.shape[0]):
                        logits_b = logits_from_hT(h_base[a][-1], Wout)
                        p_b = F.softmax(torch.tensor(logits_b), dim=0).numpy()
                        onehot = np.zeros((10,), dtype=np.float32); onehot[y[a]] = 1.0
                        c_vec_a = Wout @ (p_b - onehot)
                        wts = compute_overlap_weights(V_base[a], W_base[a], c_vec_a, h_base[a], r_use)
                        weights_cur[a, :len(wts)] = wts[:r_use]
                else:
                    c_vec = Wout.mean(axis=1)
                    for a in range(U.shape[0]):
                        wts = compute_overlap_weights(V_base[a], W_base[a], c_vec, h_base[a], r_use)
                        weights_cur[a, :len(wts)] = wts[:r_use]
            else:
                weights_cur[:] = 1.0

            # (Re)initialize orientation-aware amplitudes at this baseline (weights only)
            if cfgE.orientation_aware:
                A_amp = np.stack([weights_cur[:,k] for k in range(r_use)], axis=1).astype(np.float32)  # (n,r)

        # Build controlled step on current J
        dJ = small_step_dJ(J_cur, B, Wout, U, y, cfgM, TrainCfg(cfgT.eta, cfgT.step_time),
                           time_stride=cfgE.time_stride,
                           normalize=cfgE.normalize_grad,
                           rel_step_max=cfgE.rel_step_max,
                           target_rel_step=cfgE.target_rel_step)
        rel_steps_series.append(float(np.linalg.norm(dJ) / (np.linalg.norm(J_cur) + 1e-20)))

        # Predict Δλ for this step using current baseline CLVs (time-weighted)
        dlam_block = np.zeros((U.shape[0], r_use), dtype=np.float32)
        for a in range(U.shape[0]):
            Vt_use = {t: V_base[a][t][:,:r_use] for t in V_base[a]}
            Wt_use = {t: W_base[a][t][:,:r_use] for t in W_base[a]}
            dlam_block[a] = predict_delta_lambda(
                J_cur, h_base[a], Vt_use, Wt_use, dJ, cfgM_clv,
                r=r_use, time_stride=cfgE.time_stride, weighting=cfgE.time_weighting
            )

        # Linear-response scale (quick sanity; use example 0)
        lr_scale = lr_scale_estimate(J_cur, h_base[0],
                                     {t: V_base[0][t][:,:r_use] for t in V_base[0]},
                                     {t: W_base[0][t][:,:r_use] for t in W_base[0]},
                                     dJ, cfgM_clv, r=r_use)
        lr_series.append(lr_scale)
        print(f"[LR] mean |num/den| ≈ {lr_scale:.3e} (smaller is better for first-order)")

        # Update predicted exponents
        lam_pred = lam_pred + dlam_block

        # Orientation-aware update for amplitudes (subspace mixing)
        if cfgE.orientation_aware:
            if A_amp is None:
                A_amp = np.stack([weights_cur[:,k] for k in range(r_use)], axis=1).astype(np.float32)
            for a in range(U.shape[0]):
                Vt_use = {t: V_base[a][t][:,:r_use] for t in V_base[a]}
                Wt_use = {t: W_base[a][t][:,:r_use] for t in W_base[a]}
                Rmat = mode_response_matrix(
                    J_cur, h_base[a], Vt_use, Wt_use, dJ, cfgM_clv,
                    r=r_use, weighting=cfgE.time_weighting
                )
                # Build mixing generator
                if cfgE.mixing_mode == "skew":
                    # skew-symmetric (near-orthogonal) generator
                    G = 0.5 * (Rmat - Rmat.T)
                else:
                    # raw off-diagonal
                    G = Rmat - np.diag(np.diag(Rmat))
                Mmix = np.eye(r_use, dtype=np.float32) + 0.5 * cfgE.mixing_damp * G
                A_amp[a, :] = (Mmix @ A_amp[a, :]).astype(np.float32)

            # Predicted core vectors from mixed amplitudes + exponent drift (fixed reference m0)
            vsp = [ (A_amp[:,k] * np.exp(0.5*(lam_pred[:,k] - m0[k]))).astype(np.float32)
                    for k in range(r_use) ]
        else:
            # Exponent-only predictor with current overlap weights (fixed reference m0)
            vsp = [ (weights_cur[:,k] * np.exp(0.5*(lam_pred[:,k] - m0[k]))).astype(np.float32)
                    for k in range(r_use) ]

        # Predicted KA to initialization
        KA_pred_s = KA_from_core(vsp, vs0)
        KA_pred_series.append(KA_pred_s)

        # Apply actual step and measure KA to initialization
        J_next = J_cur + dJ
        K_s = emp_ntk_gram_J(J_next, B, Wout, U, cfgM, time_stride=1,
                             kernel_type=cfgE.kernel_type, y_batch=y)
        KA_meas_s = kernel_alignment(K_s, K0)
        KA_meas_series.append(KA_meas_s)
        print(f"[STEP {s:04d}] KA_pred={KA_pred_s:.6f}   KA_meas={KA_meas_s:.6f}")

        J_cur = J_next

    # ==========================
    # Final diagnostics
    # ==========================
    lam_final, V_fin, W_fin, h_fin = compute_clv_bundle(J_cur, r0)
    dlam_meas_final = lam_final[:, :r_use] - lam_init[:, :r_use]
    dlam_pred_final = lam_pred - lam_init[:, :r_use]

    def safe_corr(x,y):
        sx, sy = np.std(x), np.std(y)
        return float(np.cov(x,y, bias=True)[0,1]/(sx*sy+1e-20)) if sx>0 and sy>0 else 0.0

    for k in range(r_use):
        c = safe_corr(dlam_pred_final[:,k], dlam_meas_final[:,k])
        print(f"[FINAL Δλ{k+1}] corr(pred, meas) = {c:.3f}")

    # Save arrays
    ensure_dir(cfgE.outdir)
    np.savez(os.path.join(cfgE.outdir, "seqmnist_ka_results_multistep.npz"),
             KA_pred=np.array(KA_pred_series),
             KA_meas=np.array(KA_meas_series),
             rel_steps=np.array(rel_steps_series),
             lr_scale=np.array(lr_series),
             lam_init=lam_init, lam_final=lam_final,
             dlam_pred_final=dlam_pred_final, dlam_meas_final=dlam_meas_final)

    # Plots
    plt.figure()
    plt.plot(KA_meas_series, label="Measured KA")
    plt.plot(KA_pred_series, label="Predicted KA")
    plt.xlabel("Training step"); plt.ylabel("KA to init")
    plt.title(f"sMNIST KA drift (predictor={cfgE.predictor}, r={r_use}, kernel={cfgE.kernel_type})")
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
    p = argparse.ArgumentParser(description="Sequential MNIST: Lyapunov→KA predictor test (multi-step)")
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
    p.add_argument("--predictor", type=str, default="frozen", choices=["frozen","relin"])
    p.add_argument("--relin-interval", type=int, default=50)
    p.add_argument("--kernel-type", type=str, default="logits", choices=["logits","loss"])
    p.add_argument("--orientation-aware", action="store_true")
    p.add_argument("--mixing-damp", type=float, default=1.0)
    p.add_argument("--mixing-mode", type=str, default="skew", choices=["skew","offdiag"])
    p.add_argument("--time-weighting", type=str, default="denom", choices=["none","denom"])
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
                  seed=args.seed, outdir=args.outdir)
    run(cfgM, cfgT, cfgE)
