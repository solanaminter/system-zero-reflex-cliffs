"""Commitment heads and anytime loss functions for System Zero experiments.

Implements:
1. StandardAnytimeProbe: LayerNorm -> MLP probe trained with uniform cross-entropy
   across token positions (used for Oracle-End, Fixed-Horizon, and Confidence-Threshold Early Exit).
2. DriftDiffusionEvidenceHead: Leaky drift-diffusion accumulator z_t = alpha * z_{t-1} + mu(h_t)
   over transformer residual streams h_t.
3. ReflexHazardGate: Lightweight commitment hazard gate g_t = sigmoid(f_hazard(s_t))
   trained with hazard-weighted asymmetric-regret anytime loss at urgency lambda.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class StandardAnytimeProbe(nn.Module):
    """MLP probe mapping residual stream h_t -> class logits."""

    def __init__(self, d_model: int, n_classes: int = 3, hidden_dim: int = 256, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h: [B, T, d_model] -> logits: [B, T, C]."""
        return self.net(h)


class DriftDiffusionEvidenceHead(nn.Module):
    """Leaky drift-diffusion evidence accumulator over transformer residual streams.

    At each token t:
      - feat_t = Encoder(h_t)
      - drift_t = W_drift(feat_t) in R^C
      - z_t = alpha * z_{t-1} + drift_t (when use_drift_accumulator=True)
      - probs_t = softmax(z_t)
    """

    def __init__(
        self,
        d_model: int,
        n_classes: int = 3,
        hidden_dim: int = 256,
        dropout: float = 0.25,
        use_drift_accumulator: bool = True,
    ):
        super().__init__()
        self.n_classes = n_classes
        self.use_drift_accumulator = use_drift_accumulator
        self.encoder = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.drift_proj = nn.Linear(hidden_dim, n_classes)
        self.raw_alpha = nn.Parameter(torch.tensor(1.5))  # sigmoid(1.5) ~= 0.82

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, T, _ = h.shape
        device = h.device
        feat = self.encoder(h)  # [B, T, H]
        drift = self.drift_proj(feat)  # [B, T, C]

        if self.use_drift_accumulator:
            alpha = torch.sigmoid(self.raw_alpha)
            idx = torch.arange(T, device=device)
            diff = idx.unsqueeze(1) - idx.unsqueeze(0)
            weights = torch.where(
                diff >= 0, alpha.pow(diff.clamp(min=0).float()), torch.zeros(T, T, device=device)
            )
            logits = torch.einsum("ts,bsc->btc", weights.to(drift.dtype), drift)
        else:
            logits = drift

        probs = F.softmax(logits, dim=-1)
        entropy = -(probs * torch.clamp(probs, min=1e-7).log()).sum(dim=-1, keepdim=True)
        norm_entropy = entropy / float(torch.log(torch.tensor(float(self.n_classes))))

        # Evidence margin (top1 - top2 logit) and instantaneous margin velocity
        top2 = torch.topk(logits, k=2, dim=-1).values
        margin = (top2[..., 0:1] - top2[..., 1:2])  # [B, T, 1]
        prev_margin = torch.cat([torch.zeros(B, 1, 1, device=device, dtype=margin.dtype), margin[:, :-1, :]], dim=1)
        delta_margin = margin - prev_margin

        lengths = mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        pos = torch.arange(1, T + 1, device=device, dtype=torch.float32).unsqueeze(0)
        tau = (pos / lengths).clamp(max=1.0).unsqueeze(-1)  # [B, T, 1]

        # Compact state vector for the hazard gate (dim = C + C + 4 = 10 for C=3)
        gate_features = torch.cat(
            [probs, torch.tanh(logits / 3.0), norm_entropy, torch.tanh(margin / 4.0), torch.tanh(delta_margin), tau],
            dim=-1,
        )

        return {
            "logits": logits,
            "probs": probs,
            "drift": drift,
            "tau": tau.squeeze(-1),
            "gate_features": gate_features,
            "alpha": torch.sigmoid(self.raw_alpha).detach(),
        }


class ReflexHazardGate(nn.Module):
    """System Zero commitment hazard gate operating on drift-diffusion evidence state."""

    def __init__(self, in_dim: int = 10, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        nn.init.constant_(self.net[-1].bias, -2.5)

    def forward(self, gate_features: torch.Tensor, mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, T, _ = gate_features.shape
        device = gate_features.device
        hazard = torch.sigmoid(self.net(gate_features)).squeeze(-1) * mask.float()

        one_minus_g = (1.0 - hazard).clamp(min=1e-7)
        cum_surv_after = torch.cumprod(one_minus_g, dim=1)
        surv_before = torch.cat(
            [torch.ones(B, 1, device=device, dtype=gate_features.dtype), cum_surv_after[:, :-1]], dim=1
        )

        last_idx = (mask.sum(dim=1) - 1).clamp(min=0)
        t_grid = torch.arange(T, device=device).unsqueeze(0)
        is_last = t_grid == last_idx.unsqueeze(1)

        stop_probs = torch.where(is_last, surv_before, surv_before * hazard)
        stop_probs = torch.where(mask, stop_probs, torch.zeros_like(stop_probs))
        cum_commit = torch.where(is_last, torch.ones_like(cum_surv_after), 1.0 - cum_surv_after)
        cum_commit = torch.where(mask, cum_commit, torch.ones_like(cum_commit))

        return {
            "hazard": hazard,
            "stop_probs": stop_probs,
            "cum_commit": cum_commit,
        }


def build_asymmetric_cost_matrix(
    n_classes: int,
    regret_pairs: List[Tuple[int, int]],
    kappa: float = 3.0,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Cost matrix C[true_y, pred_c] with kappa multiplier on irreversible regret pairs."""
    cost = torch.ones(n_classes, n_classes, device=device)
    cost.fill_diagonal_(0.0)
    for pred_c, true_y in regret_pairs:
        cost[true_y, pred_c] = kappa
    return cost


def hazard_anytime_loss(
    stop_probs: torch.Tensor,
    logits: torch.Tensor,
    probs: torch.Tensor,
    tau: torch.Tensor,
    y: torch.Tensor,
    cost_matrix: torch.Tensor,
    urgency_lambda: float = 0.5,
    hazard_schedule: str = "linear",
) -> torch.Tensor:
    """Hazard-weighted anytime commitment loss over frozen drift-diffusion evidence."""
    B, T, C = logits.shape
    y_exp = y.unsqueeze(1).expand(B, T)
    ce = F.cross_entropy(logits.reshape(-1, C), y_exp.reshape(-1), reduction="none").reshape(B, T)

    cost_rows = cost_matrix[y].unsqueeze(1)  # [B, 1, C]
    asym_cost = (probs * cost_rows).sum(dim=-1)  # [B, T]

    if hazard_schedule == "linear":
        latency_pen = tau
    elif hazard_schedule == "exponential":
        latency_pen = (torch.exp(2.0 * tau) - 1.0) / (float(torch.e) ** 2 - 1.0)
    elif hazard_schedule == "quadratic":
        latency_pen = tau ** 2
    else:
        latency_pen = tau

    per_token_obj = ce + 0.65 * asym_cost + urgency_lambda * latency_pen
    return (stop_probs * per_token_obj).sum(dim=1).mean()
