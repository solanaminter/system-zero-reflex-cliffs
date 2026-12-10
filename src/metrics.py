"""Evaluation metrics, calibration, drift-diffusion linearity, and cliff detection."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import stats


def compute_brier_score(probs: np.ndarray, labels: np.ndarray, n_classes: int = 3) -> float:
    """Multi-class Brier score: mean sum_c (p_c - y_c)^2."""
    one_hot = np.eye(n_classes)[labels]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) on max-probability confidence."""
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == labels).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        in_bin = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if np.any(in_bin):
            ece += (np.sum(in_bin) / n) * abs(np.mean(correct[in_bin]) - np.mean(conf[in_bin]))
    return float(ece)


def evaluate_commitments(
    probs_at_commit: np.ndarray,
    commit_tokens: np.ndarray,
    seq_lengths: np.ndarray,
    labels: np.ndarray,
    regret_pairs: List[Tuple[int, int]],
    ms_per_token: float,
    regimes: List[str] | None = None,
) -> Dict[str, Any]:
    """Compute accuracy, irreversible regret, latency savings, Brier, and ECE."""
    preds = np.argmax(probs_at_commit, axis=1)
    correct = (preds == labels).astype(float)

    regret_set = set(regret_pairs)
    regret = np.array([1.0 if (int(p), int(y)) in regret_set else 0.0 for p, y in zip(preds, labels)])

    frac_commit = commit_tokens / np.maximum(1.0, seq_lengths)
    latency_saving = 1.0 - frac_commit
    tokens_saved = seq_lengths - commit_tokens
    ms_commit = commit_tokens * ms_per_token
    ms_saved = tokens_saved * ms_per_token

    out: Dict[str, Any] = {
        "accuracy": float(np.mean(correct)),
        "regret_rate": float(np.mean(regret)),
        "mean_commit_token": float(np.mean(commit_tokens)),
        "mean_seq_len": float(np.mean(seq_lengths)),
        "mean_commit_frac": float(np.mean(frac_commit)),
        "latency_saving_pct": float(np.mean(latency_saving) * 100.0),
        "mean_commit_ms": float(np.mean(ms_commit)),
        "mean_ms_saved": float(np.mean(ms_saved)),
        "brier_score": compute_brier_score(probs_at_commit, labels, probs_at_commit.shape[1]),
        "ece": compute_ece(probs_at_commit, labels),
    }

    if regimes is not None:
        regimes_arr = np.array(regimes)
        late_mask = regimes_arr == "late_flip"
        if np.any(late_mask):
            out["late_flip_regret_rate"] = float(np.mean(regret[late_mask]))
            out["late_flip_accuracy"] = float(np.mean(correct[late_mask]))
        early_mask = regimes_arr == "early_clear"
        if np.any(early_mask):
            out["early_clear_latency_saving_pct"] = float(np.mean(latency_saving[early_mask]) * 100.0)
            out["early_clear_accuracy"] = float(np.mean(correct[early_mask]))

    return out


def compute_drift_diffusion_linearity(
    logits_list: List[np.ndarray],
    labels: List[int],
    reveal_fracs: List[float],
) -> Dict[str, float]:
    """Measure linear drift-diffusion R^2 and drift velocity of evidence margin over tokens.

    For each trajectory i with ground-truth class y, define evidence margin:
        M_i(t) = z_i(t, y) - max_{c != y} z_i(t, c)
    Fit linear regression M_i(tau) ~ v_drift * tau + b over normalized time tau in [0, 1]
    and over the post-reveal segment [reveal_frac, 1.0].
    """
    full_r2s, post_r2s, full_slopes, post_slopes, snrs = [], [], [], [], []
    for logits, y, rev in zip(logits_list, labels, reveal_fracs):
        T, C = logits.shape
        if T < 6:
            continue
        other_idx = [c for c in range(C) if c != y]
        margin = logits[:, y] - np.max(logits[:, other_idx], axis=1)
        tau = np.linspace(1.0 / T, 1.0, T)

        # Full-stream linear fit
        if np.std(margin) > 1e-6:
            res = stats.linregress(tau, margin)
            full_r2s.append(float(res.rvalue ** 2))
            full_slopes.append(float(res.slope))
            resid = margin - (res.slope * tau + res.intercept)
            snrs.append(float(abs(res.slope) / (np.std(resid) + 1e-6)))

        # Post-reveal linear fit
        start = max(0, min(T - 4, int(rev * T) - 2))
        tau_p = tau[start:]
        m_p = margin[start:]
        if len(tau_p) >= 4 and np.std(m_p) > 1e-6:
            res_p = stats.linregress(tau_p, m_p)
            post_r2s.append(float(res_p.rvalue ** 2))
            post_slopes.append(float(res_p.slope))

    return {
        "mean_full_r2": float(np.mean(full_r2s)) if full_r2s else 0.0,
        "std_full_r2": float(np.std(full_r2s)) if full_r2s else 0.0,
        "mean_post_reveal_r2": float(np.mean(post_r2s)) if post_r2s else 0.0,
        "mean_drift_velocity": float(np.mean(full_slopes)) if full_slopes else 0.0,
        "mean_post_drift_velocity": float(np.mean(post_slopes)) if post_slopes else 0.0,
        "mean_drift_snr": float(np.mean(snrs)) if snrs else 0.0,
    }


def detect_urgency_cliff(
    lambdas: List[float],
    regret_rates: List[float],
) -> Dict[str, float]:
    """Identify the urgency cliff lambda* where irreversible regret accelerates sharply.

    Uses both maximum discrete slope (dRegret / d(log(1+lambda))) and piecewise-linear
    hinge-regression breakpoint detection.
    """
    lam = np.array(lambdas, dtype=float)
    reg = np.array(regret_rates, dtype=float)
    if len(lam) < 4:
        return {"cliff_lambda": float(lam[-1]), "max_slope": 0.0, "pre_cliff_regret": float(reg[0]), "post_cliff_regret": float(reg[-1])}

    # Piecewise two-segment linear fit to find hinge breakpoint
    best_sse = float("inf")
    best_idx = 1
    for k in range(1, len(lam) - 2):
        # Left segment [0..k], right segment [k..end]
        x1, y1 = lam[: k + 1], reg[: k + 1]
        x2, y2 = lam[k:], reg[k:]
        p1 = np.polyfit(x1, y1, 1) if len(x1) >= 2 else [0.0, y1[0]]
        p2 = np.polyfit(x2, y2, 1) if len(x2) >= 2 else [0.0, y2[0]]
        sse = float(np.sum((y1 - np.polyval(p1, x1)) ** 2) + np.sum((y2 - np.polyval(p2, x2)) ** 2))
        if sse < best_sse:
            best_sse = sse
            best_idx = k

    # Discrete jump derivative
    d_reg = np.diff(reg)
    d_lam = np.maximum(1e-6, np.diff(lam))
    slopes = d_reg / d_lam
    max_slope_idx = int(np.argmax(slopes))

    return {
        "cliff_lambda": float(lam[best_idx]),
        "max_slope_lambda": float(0.5 * (lam[max_slope_idx] + lam[max_slope_idx + 1])),
        "max_dregret_dlambda": float(slopes[max_slope_idx]),
        "pre_cliff_regret": float(np.mean(reg[: best_idx + 1])),
        "post_cliff_regret": float(np.mean(reg[best_idx + 1 :])),
        "regret_jump": float(reg[-1] - reg[0]),
    }


def aggregate_seed_metrics(seed_dicts: List[Dict[str, float]]) -> Dict[str, Any]:
    """Compute mean, std, and 95% t-confidence interval across seeds."""
    keys = [k for k in seed_dicts[0].keys() if isinstance(seed_dicts[0][k], (int, float))]
    agg: Dict[str, Any] = {"n_seeds": len(seed_dicts)}
    for k in keys:
        vals = np.array([d[k] for d in seed_dicts], dtype=float)
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        if len(vals) > 1:
            t_crit = float(stats.t.ppf(0.975, df=len(vals) - 1))
            ci95 = t_crit * std / np.sqrt(len(vals))
        else:
            ci95 = 0.0
        agg[k] = {"mean": mean, "std": std, "ci95": float(ci95), "values": [float(v) for v in vals]}
    return agg
