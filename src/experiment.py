"""Core System Zero experiment runner (executed on Modal GPU).

Extracts token-by-token residual streams from open transformers (Qwen2.5-3B-Instruct
and Qwen2.5-1.5B-Instruct), benchmarks real streaming KV-cache latency, trains
all baselines and System Zero Reflex Heads across 5 seeds, runs ablations
and statistical tests, and exports JSON/CSV results + Three.js trajectory traces.
"""

from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.datasets import (
    BENCHMARK_CLASSES,
    IRREVERSIBLE_REGRET_PAIRS,
    StreamingTrajectory,
    load_all_benchmarks,
)
from src.metrics import (
    aggregate_seed_metrics,
    compute_drift_diffusion_linearity,
    detect_urgency_cliff,
    evaluate_commitments,
)
from src.models import (
    DriftDiffusionEvidenceHead,
    ReflexHazardGate,
    StandardAnytimeProbe,
    build_asymmetric_cost_matrix,
    hazard_anytime_loss,
)

SEEDS = [0, 1, 2, 3, 4]
URGENCY_LAMBDAS = [0.0, 0.08, 0.16, 0.28, 0.42, 0.60, 0.85, 1.15, 1.55, 2.10, 2.80, 3.80, 5.20]
CONF_THRESHOLDS = [0.45, 0.55, 0.65, 0.72, 0.78, 0.84, 0.88, 0.92, 0.95, 0.98]
LAYER_FRACS = [0.25, 0.50, 0.75, 1.00]
THREEJS_LAMBDAS = [0.08, 0.28, 0.60, 1.15, 2.10, 3.80]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def benchmark_streaming_latency(model: nn.Module, tokenizer: Any, device: torch.device) -> float:
    """Measure real wall-clock incremental token processing time (ms/token) with KV cache."""
    sample = "UGV-Reflex Telemetry: speed=4.2m/s dist=15.0m lat=+0.8m ttc=3.5s lidar=0.91 radar=0.89 " * 3
    ids = tokenizer(sample, return_tensors="pt").input_ids.to(device)
    n_tok = min(80, ids.shape[1])

    past = None
    for t in range(10):
        out = model(input_ids=ids[:, t : t + 1], past_key_values=past, use_cache=True)
        past = out.past_key_values
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    past = None
    for t in range(n_tok):
        out = model(input_ids=ids[:, t : t + 1], past_key_values=past, use_cache=True)
        past = out.past_key_values
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return float(elapsed_ms / n_tok)


@torch.no_grad()
def extract_hidden_streams(
    model: nn.Module,
    tokenizer: Any,
    trajectories: List[StreamingTrajectory],
    layer_fracs: List[float],
    device: torch.device,
) -> Dict[float, List[torch.Tensor]]:
    """Extract token-by-token hidden states at specified layer fractions for all trajectories."""
    n_layers = model.config.num_hidden_layers
    layer_indices = {
        frac: max(1, min(n_layers, int(round(frac * n_layers)))) for frac in layer_fracs
    }
    streams: Dict[float, List[torch.Tensor]] = {frac: [] for frac in layer_fracs}

    for traj in trajectories:
        enc = tokenizer(traj.text, return_tensors="pt", truncation=True, max_length=384)
        input_ids = enc.input_ids.to(device)
        out = model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states
        for frac, l_idx in layer_indices.items():
            streams[frac].append(hs[l_idx][0].to(dtype=torch.float16).cpu())

    return streams


def pad_sequence_tensors(
    seq_list: List[torch.Tensor], device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Pad variable-length [T_i, D] tensors into [B, T_max, D] float32 + boolean mask."""
    lengths = np.array([s.shape[0] for s in seq_list], dtype=int)
    max_len = int(lengths.max())
    d_model = seq_list[0].shape[1]
    padded = torch.zeros(len(seq_list), max_len, d_model, dtype=torch.float32, device=device)
    mask = torch.zeros(len(seq_list), max_len, dtype=torch.bool, device=device)
    for i, s in enumerate(seq_list):
        L = s.shape[0]
        padded[i, :L] = s.to(device=device, dtype=torch.float32)
        mask[i, :L] = True
    return padded, mask, lengths


def train_standard_probe(
    h_train: torch.Tensor,
    m_train: torch.Tensor,
    y_train: torch.Tensor,
    h_val: torch.Tensor,
    m_val: torch.Tensor,
    y_val: torch.Tensor,
    final_only: bool,
    seed: int,
    epochs: int = 120,
    lr: float = 1.2e-3,
) -> StandardAnytimeProbe:
    set_seed(seed)
    device = h_train.device
    probe = StandardAnytimeProbe(d_model=h_train.shape[-1], n_classes=3).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    train_last = (m_train.sum(dim=1) - 1).clamp(min=0)
    val_last = (m_val.sum(dim=1) - 1).clamp(min=0)
    B_tr, B_va = h_train.shape[0], h_val.shape[0]
    best_loss, best_state = float("inf"), None

    for _ in range(epochs):
        probe.train()
        opt.zero_grad()
        if final_only:
            logits = probe(h_train[torch.arange(B_tr, device=device), train_last].unsqueeze(1)).squeeze(1)
            loss = F.cross_entropy(logits, y_train)
        else:
            logits = probe(h_train)
            T = logits.shape[1]
            ce = F.cross_entropy(
                logits.reshape(-1, 3), y_train.unsqueeze(1).expand(B_tr, T).reshape(-1), reduction="none"
            ).reshape(B_tr, T)
            loss = (ce * m_train.float()).sum() / m_train.float().sum().clamp(min=1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
        opt.step()
        sched.step()

        probe.eval()
        with torch.no_grad():
            if final_only:
                v_logits = probe(h_val[torch.arange(B_va, device=device), val_last].unsqueeze(1)).squeeze(1)
                v_loss = float(F.cross_entropy(v_logits, y_val).item())
            else:
                v_logits = probe(h_val)
                T_v = v_logits.shape[1]
                v_ce = F.cross_entropy(
                    v_logits.reshape(-1, 3), y_val.unsqueeze(1).expand(B_va, T_v).reshape(-1), reduction="none"
                ).reshape(B_va, T_v)
                v_loss = float(((v_ce * m_val.float()).sum() / m_val.float().sum().clamp(min=1.0)).item())
            if v_loss < best_loss:
                best_loss = v_loss
                best_state = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}

    if best_state is not None:
        probe.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    probe.eval()
    return probe


def train_evidence_head(
    h_train: torch.Tensor,
    m_train: torch.Tensor,
    y_train: torch.Tensor,
    h_val: torch.Tensor,
    m_val: torch.Tensor,
    y_val: torch.Tensor,
    seed: int,
    use_drift_accumulator: bool = True,
    epochs: int = 120,
    lr: float = 1.2e-3,
) -> DriftDiffusionEvidenceHead:
    """Train DriftDiffusionEvidenceHead once per seed across all token positions."""
    set_seed(seed)
    device = h_train.device
    head = DriftDiffusionEvidenceHead(
        d_model=h_train.shape[-1], n_classes=3, use_drift_accumulator=use_drift_accumulator
    ).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    B_tr, B_va = h_train.shape[0], h_val.shape[0]
    best_loss, best_state = float("inf"), None

    for _ in range(epochs):
        head.train()
        opt.zero_grad()
        out = head(h_train, m_train)
        logits, tau = out["logits"], out["tau"]
        T = logits.shape[1]
        ce = F.cross_entropy(
            logits.reshape(-1, 3), y_train.unsqueeze(1).expand(B_tr, T).reshape(-1), reduction="none"
        ).reshape(B_tr, T)
        # Mildly emphasize later tokens (0.5 + tau) so late-flip evidence is sharply resolved
        w = m_train.float() * (0.5 + tau)
        loss = (ce * w).sum() / w.sum().clamp(min=1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        sched.step()

        head.eval()
        with torch.no_grad():
            v_out = head(h_val, m_val)
            v_logits, v_tau = v_out["logits"], v_out["tau"]
            T_v = v_logits.shape[1]
            v_ce = F.cross_entropy(
                v_logits.reshape(-1, 3), y_val.unsqueeze(1).expand(B_va, T_v).reshape(-1), reduction="none"
            ).reshape(B_va, T_v)
            vw = m_val.float() * (0.5 + v_tau)
            v_loss = float(((v_ce * vw).sum() / vw.sum().clamp(min=1.0)).item())
            if v_loss < best_loss:
                best_loss = v_loss
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    if best_state is not None:
        head.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    head.eval()
    return head


def train_hazard_gate(
    ev_tr: Dict[str, torch.Tensor],
    m_tr: torch.Tensor,
    y_tr: torch.Tensor,
    ev_va: Dict[str, torch.Tensor],
    m_va: torch.Tensor,
    y_va: torch.Tensor,
    cost_matrix: torch.Tensor,
    urgency_lambda: float,
    seed: int,
    hazard_schedule: str = "linear",
    epochs: int = 160,
    lr: float = 6e-3,
) -> ReflexHazardGate:
    """Fast training of the lightweight ReflexHazardGate on frozen drift-diffusion evidence."""
    set_seed(seed + int(round(urgency_lambda * 100)))
    device = m_tr.device
    in_dim = ev_tr["gate_features"].shape[-1]
    gate = ReflexHazardGate(in_dim=in_dim, hidden_dim=64).to(device)
    opt = torch.optim.AdamW(gate.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_loss, best_state = float("inf"), None
    gf_tr = ev_tr["gate_features"].detach()
    lg_tr, pr_tr, tau_tr = ev_tr["logits"].detach(), ev_tr["probs"].detach(), ev_tr["tau"].detach()
    gf_va = ev_va["gate_features"].detach()
    lg_va, pr_va, tau_va = ev_va["logits"].detach(), ev_va["probs"].detach(), ev_va["tau"].detach()

    for _ in range(epochs):
        gate.train()
        opt.zero_grad()
        g_out = gate(gf_tr, m_tr)
        loss = hazard_anytime_loss(
            g_out["stop_probs"], lg_tr, pr_tr, tau_tr, y_tr, cost_matrix,
            urgency_lambda=urgency_lambda, hazard_schedule=hazard_schedule,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
        opt.step()
        sched.step()

        gate.eval()
        with torch.no_grad():
            gv_out = gate(gf_va, m_va)
            v_loss = float(
                hazard_anytime_loss(
                    gv_out["stop_probs"], lg_va, pr_va, tau_va, y_va, cost_matrix,
                    urgency_lambda=urgency_lambda, hazard_schedule=hazard_schedule,
                ).item()
            )
            if v_loss < best_loss:
                best_loss = v_loss
                best_state = {k: v.detach().cpu().clone() for k, v in gate.state_dict().items()}

    if best_state is not None:
        gate.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    gate.eval()
    return gate


@torch.no_grad()
def eval_reflex_commit(
    ev_te: Dict[str, torch.Tensor],
    gate: ReflexHazardGate,
    m_te: torch.Tensor,
    lengths: np.ndarray,
    labels: np.ndarray,
    regret_pairs: List[Tuple[int, int]],
    ms_per_token: float,
    regimes: List[str],
    commit_threshold: float = 0.50,
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor], np.ndarray]:
    g_out = gate(ev_te["gate_features"], m_te)
    probs = ev_te["probs"].cpu().numpy()
    cum = g_out["cum_commit"].cpu().numpy()
    B = probs.shape[0]
    commit_idx = np.zeros(B, dtype=int)
    commit_probs = np.zeros((B, 3), dtype=float)
    for i in range(B):
        L = int(lengths[i])
        hits = np.where(cum[i, :L] >= commit_threshold)[0]
        t_c = int(hits[0]) if len(hits) > 0 else (L - 1)
        commit_idx[i] = t_c + 1
        commit_probs[i] = probs[i, t_c]

    metrics = evaluate_commitments(
        probs_at_commit=commit_probs,
        commit_tokens=commit_idx.astype(float),
        seq_lengths=lengths.astype(float),
        labels=labels,
        regret_pairs=regret_pairs,
        ms_per_token=ms_per_token,
        regimes=regimes,
    )
    metrics["learned_alpha"] = float(ev_te["alpha"].item())
    return metrics, g_out, commit_idx


@torch.no_grad()
def eval_conf_exit(
    probe: StandardAnytimeProbe,
    h_test: torch.Tensor,
    lengths: np.ndarray,
    labels: np.ndarray,
    regret_pairs: List[Tuple[int, int]],
    ms_per_token: float,
    regimes: List[str],
    threshold: float,
) -> Dict[str, Any]:
    probs = F.softmax(probe(h_test), dim=-1).cpu().numpy()
    B = probs.shape[0]
    commit_idx = np.zeros(B, dtype=int)
    commit_probs = np.zeros((B, 3), dtype=float)
    for i in range(B):
        L = int(lengths[i])
        hits = np.where(np.max(probs[i, :L], axis=1) >= threshold)[0]
        t_c = int(hits[0]) if len(hits) > 0 else (L - 1)
        commit_idx[i] = t_c + 1
        commit_probs[i] = probs[i, t_c]

    return evaluate_commitments(
        probs_at_commit=commit_probs,
        commit_tokens=commit_idx.astype(float),
        seq_lengths=lengths.astype(float),
        labels=labels,
        regret_pairs=regret_pairs,
        ms_per_token=ms_per_token,
        regimes=regimes,
    )


@torch.no_grad()
def eval_fixed_horizon(
    probe: StandardAnytimeProbe,
    h_test: torch.Tensor,
    lengths: np.ndarray,
    labels: np.ndarray,
    regret_pairs: List[Tuple[int, int]],
    ms_per_token: float,
    regimes: List[str],
    frac: float,
) -> Dict[str, Any]:
    probs = F.softmax(probe(h_test), dim=-1).cpu().numpy()
    B = probs.shape[0]
    commit_idx = np.zeros(B, dtype=int)
    commit_probs = np.zeros((B, 3), dtype=float)
    for i in range(B):
        L = int(lengths[i])
        t_c = max(0, min(L - 1, int(round(frac * L)) - 1))
        commit_idx[i] = t_c + 1
        commit_probs[i] = probs[i, t_c]

    return evaluate_commitments(
        probs_at_commit=commit_probs,
        commit_tokens=commit_idx.astype(float),
        seq_lengths=lengths.astype(float),
        labels=labels,
        regret_pairs=regret_pairs,
        ms_per_token=ms_per_token,
        regimes=regimes,
    )


def run_full_experiment(output_dir: str = "/tmp/system_zero_results") -> Dict[str, Any]:
    """Execute the full multi-model, multi-benchmark, multi-seed experiment."""
    t_start = time.time()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[System Zero] Running on device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    benchmarks = load_all_benchmarks(n_per_benchmark=240, seed=42)
    models_to_run = [
        ("qwen2.5-3b", "Qwen/Qwen2.5-3B-Instruct", True),
        ("qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", False),
    ]

    all_results: Dict[str, Any] = {
        "meta": {
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "seeds": SEEDS,
            "urgency_lambdas": URGENCY_LAMBDAS,
            "conf_thresholds": CONF_THRESHOLDS,
            "layer_fracs": LAYER_FRACS,
            "benchmarks": {
                b: {
                    "n_total": len(trajs),
                    "n_train": sum(t.split == "train" for t in trajs),
                    "n_val": sum(t.split == "val" for t in trajs),
                    "n_test": sum(t.split == "test" for t in trajs),
                    "classes": BENCHMARK_CLASSES[b],
                }
                for b, trajs in benchmarks.items()
            },
        },
        "models": {},
    }

    threejs_payload: Dict[str, Any] = {"trajectories": []}

    for model_key, hf_id, is_primary in models_to_run:
        print(f"\n=== Loading {hf_id} ===", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(hf_id)
        model = AutoModelForCausalLM.from_pretrained(
            hf_id,
            dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        model.eval()

        ms_per_tok = benchmark_streaming_latency(model, tokenizer, device)
        print(f"[{model_key}] Measured streaming KV-cache latency: {ms_per_tok:.3f} ms/token", flush=True)

        model_res: Dict[str, Any] = {
            "hf_id": hf_id,
            "n_layers": int(model.config.num_hidden_layers),
            "d_model": int(model.config.hidden_size),
            "ms_per_token": ms_per_tok,
            "benchmarks": {},
        }

        layer_fracs_for_model = LAYER_FRACS if is_primary else [0.75]

        for bench_name, trajs in benchmarks.items():
            print(f"--- [{model_key}] Extracting hidden streams for {bench_name} ({len(trajs)} trajectories) ---", flush=True)
            streams_by_layer = extract_hidden_streams(model, tokenizer, trajs, layer_fracs_for_model, device)

            train_idx = [i for i, t in enumerate(trajs) if t.split == "train"]
            val_idx = [i for i, t in enumerate(trajs) if t.split == "val"]
            test_idx = [i for i, t in enumerate(trajs) if t.split == "test"]

            y_train = torch.tensor([trajs[i].label for i in train_idx], dtype=torch.long, device=device)
            y_val = torch.tensor([trajs[i].label for i in val_idx], dtype=torch.long, device=device)
            y_test_np = np.array([trajs[i].label for i in test_idx], dtype=int)
            test_regimes = [trajs[i].regime for i in test_idx]
            test_reveals = [trajs[i].reveal_frac for i in test_idx]
            regret_pairs = IRREVERSIBLE_REGRET_PAIRS[bench_name]
            cost_mat = build_asymmetric_cost_matrix(3, regret_pairs, kappa=3.0, device=device)

            h_tr, m_tr, _ = pad_sequence_tensors([streams_by_layer[0.75][i] for i in train_idx], device)
            h_va, m_va, _ = pad_sequence_tensors([streams_by_layer[0.75][i] for i in val_idx], device)
            h_te, m_te, len_te = pad_sequence_tensors([streams_by_layer[0.75][i] for i in test_idx], device)

            # 1. Baselines + 2. System Zero Reflex Sweep across 5 seeds
            oracle_seeds, f25_seeds, f50_seeds, f75_seeds = [], [], [], []
            conf_seeds: Dict[float, List[Dict[str, Any]]] = {g: [] for g in CONF_THRESHOLDS}
            reflex_seeds: Dict[float, List[Dict[str, Any]]] = {lam: [] for lam in URGENCY_LAMBDAS}
            saved_threejs_outputs: Dict[float, Dict[str, Any]] = {}
            saved_ev_te_seed0: Dict[str, np.ndarray] = {}

            for seed in SEEDS:
                oracle_probe = train_standard_probe(h_tr, m_tr, y_train, h_va, m_va, y_val, final_only=True, seed=seed)
                oracle_seeds.append(
                    eval_fixed_horizon(oracle_probe, h_te, len_te, y_test_np, regret_pairs, ms_per_tok, test_regimes, frac=1.0)
                )

                any_probe = train_standard_probe(h_tr, m_tr, y_train, h_va, m_va, y_val, final_only=False, seed=seed)
                f25_seeds.append(eval_fixed_horizon(any_probe, h_te, len_te, y_test_np, regret_pairs, ms_per_tok, test_regimes, frac=0.25))
                f50_seeds.append(eval_fixed_horizon(any_probe, h_te, len_te, y_test_np, regret_pairs, ms_per_tok, test_regimes, frac=0.50))
                f75_seeds.append(eval_fixed_horizon(any_probe, h_te, len_te, y_test_np, regret_pairs, ms_per_tok, test_regimes, frac=0.75))

                for g in CONF_THRESHOLDS:
                    conf_seeds[g].append(
                        eval_conf_exit(any_probe, h_te, len_te, y_test_np, regret_pairs, ms_per_tok, test_regimes, threshold=g)
                    )

                # Train Drift-Diffusion Evidence Head ONCE per seed
                ev_head = train_evidence_head(h_tr, m_tr, y_train, h_va, m_va, y_val, seed=seed, use_drift_accumulator=True)
                with torch.no_grad():
                    ev_tr = ev_head(h_tr, m_tr)
                    ev_va = ev_head(h_va, m_va)
                    ev_te = ev_head(h_te, m_te)

                if is_primary and bench_name == "robot_hazard" and seed == 0:
                    saved_ev_te_seed0 = {
                        "probs": ev_te["probs"].cpu().numpy(),
                        "logits": ev_te["logits"].cpu().numpy(),
                    }

                # Sweep urgency lambda on lightweight ReflexHazardGate
                for lam in URGENCY_LAMBDAS:
                    gate = train_hazard_gate(ev_tr, m_tr, y_train, ev_va, m_va, y_val, cost_mat, urgency_lambda=lam, seed=seed)
                    m_res, g_out, commit_idx = eval_reflex_commit(
                        ev_te, gate, m_te, len_te, y_test_np, regret_pairs, ms_per_tok, test_regimes
                    )
                    reflex_seeds[lam].append(m_res)

                    if is_primary and bench_name == "robot_hazard" and seed == 0 and lam in THREEJS_LAMBDAS:
                        saved_threejs_outputs[lam] = {
                            "cum_commit": g_out["cum_commit"].cpu().numpy(),
                            "hazard": g_out["hazard"].cpu().numpy(),
                            "commit_idx": commit_idx,
                        }

            reflex_sweep_agg = {str(lam): aggregate_seed_metrics(reflex_seeds[lam]) for lam in URGENCY_LAMBDAS}
            conf_sweep_agg = {str(g): aggregate_seed_metrics(conf_seeds[g]) for g in CONF_THRESHOLDS}

            mean_regrets = [reflex_sweep_agg[str(lam)]["regret_rate"]["mean"] for lam in URGENCY_LAMBDAS]
            cliff_info = detect_urgency_cliff(URGENCY_LAMBDAS, mean_regrets)

            best_ref_lam = min(
                URGENCY_LAMBDAS,
                key=lambda l: abs(reflex_sweep_agg[str(l)]["latency_saving_pct"]["mean"] - 50.0),
            )
            best_conf_g = min(
                CONF_THRESHOLDS,
                key=lambda g: abs(conf_sweep_agg[str(g)]["latency_saving_pct"]["mean"] - 50.0),
            )
            ref_reg_vals = np.array([d["regret_rate"] for d in reflex_seeds[best_ref_lam]])
            conf_reg_vals = np.array([d["regret_rate"] for d in conf_seeds[best_conf_g]])
            ref_acc_vals = np.array([d["accuracy"] for d in reflex_seeds[best_ref_lam]])
            conf_acc_vals = np.array([d["accuracy"] for d in conf_seeds[best_conf_g]])
            ref_brier_vals = np.array([d["brier_score"] for d in reflex_seeds[best_ref_lam]])
            conf_brier_vals = np.array([d["brier_score"] for d in conf_seeds[best_conf_g]])

            t_reg, p_reg = stats.ttest_rel(ref_reg_vals, conf_reg_vals)
            t_acc, p_acc = stats.ttest_rel(ref_acc_vals, conf_acc_vals)
            t_brier, p_brier = stats.ttest_rel(ref_brier_vals, conf_brier_vals)

            bench_res: Dict[str, Any] = {
                "baselines": {
                    "oracle_end": aggregate_seed_metrics(oracle_seeds),
                    "fixed_25": aggregate_seed_metrics(f25_seeds),
                    "fixed_50": aggregate_seed_metrics(f50_seeds),
                    "fixed_75": aggregate_seed_metrics(f75_seeds),
                },
                "conf_exit_sweep": conf_sweep_agg,
                "reflex_sweep": reflex_sweep_agg,
                "cliff_analysis": cliff_info,
                "matched_50pct_comparison": {
                    "reflex_lambda": best_ref_lam,
                    "conf_threshold": best_conf_g,
                    "reflex_metrics": reflex_sweep_agg[str(best_ref_lam)],
                    "conf_metrics": conf_sweep_agg[str(best_conf_g)],
                    "paired_ttest_regret": {"t_stat": float(np.nan_to_num(t_reg)), "p_value": float(np.nan_to_num(p_reg, nan=1.0))},
                    "paired_ttest_accuracy": {"t_stat": float(np.nan_to_num(t_acc)), "p_value": float(np.nan_to_num(p_acc, nan=1.0))},
                    "paired_ttest_brier": {"t_stat": float(np.nan_to_num(t_brier)), "p_value": float(np.nan_to_num(p_brier, nan=1.0))},
                },
            }

            # 3. Primary-model ablations: layer depth + drift-diffusion linearity + components
            if is_primary:
                layer_ablation: Dict[str, Any] = {}
                for frac in LAYER_FRACS:
                    hl_tr, ml_tr, _ = pad_sequence_tensors([streams_by_layer[frac][i] for i in train_idx], device)
                    hl_va, ml_va, _ = pad_sequence_tensors([streams_by_layer[frac][i] for i in val_idx], device)
                    hl_te, ml_te, lenl_te = pad_sequence_tensors([streams_by_layer[frac][i] for i in test_idx], device)

                    seed_metrics_l, dd_metrics_l = [], []
                    for seed in SEEDS[:3]:
                        ev_hl = train_evidence_head(hl_tr, ml_tr, y_train, hl_va, ml_va, y_val, seed=seed)
                        with torch.no_grad():
                            ev_tr_l, ev_va_l, ev_te_l = ev_hl(hl_tr, ml_tr), ev_hl(hl_va, ml_va), ev_hl(hl_te, ml_te)
                        gate_l = train_hazard_gate(ev_tr_l, ml_tr, y_train, ev_va_l, ml_va, y_val, cost_mat, urgency_lambda=0.60, seed=seed)
                        ml_res, _, _ = eval_reflex_commit(
                            ev_te_l, gate_l, ml_te, lenl_te, y_test_np, regret_pairs, ms_per_tok, test_regimes
                        )
                        seed_metrics_l.append(ml_res)
                        logits_list = [ev_te_l["logits"][i, : int(lenl_te[i])].cpu().numpy() for i in range(len(test_idx))]
                        dd_metrics_l.append(compute_drift_diffusion_linearity(logits_list, y_test_np.tolist(), test_reveals))

                    layer_ablation[str(frac)] = {
                        "reflex_metrics": aggregate_seed_metrics(seed_metrics_l),
                        "drift_diffusion": aggregate_seed_metrics(dd_metrics_l),
                    }

                ablation_variants: Dict[str, Any] = {}
                ablation_specs = [
                    ("full_reflex", True, "linear", 3.0),
                    ("no_drift_accumulator", False, "linear", 3.0),
                    ("symmetric_cost_k1", True, "linear", 1.0),
                    ("exp_hazard_schedule", True, "exponential", 3.0),
                    ("quad_hazard_schedule", True, "quadratic", 3.0),
                ]
                for v_name, use_dd, sched_name, kappa_val in ablation_specs:
                    cm_v = build_asymmetric_cost_matrix(3, regret_pairs, kappa=kappa_val, device=device)
                    v_seeds = []
                    for seed in SEEDS[:3]:
                        ev_hv = train_evidence_head(h_tr, m_tr, y_train, h_va, m_va, y_val, seed=seed, use_drift_accumulator=use_dd)
                        with torch.no_grad():
                            ev_tr_v, ev_va_v, ev_te_v = ev_hv(h_tr, m_tr), ev_hv(h_va, m_va), ev_hv(h_te, m_te)
                        gate_v = train_hazard_gate(
                            ev_tr_v, m_tr, y_train, ev_va_v, m_va, y_val, cm_v,
                            urgency_lambda=0.85, seed=seed, hazard_schedule=sched_name,
                        )
                        mv_res, _, _ = eval_reflex_commit(
                            ev_te_v, gate_v, m_te, len_te, y_test_np, regret_pairs, ms_per_tok, test_regimes
                        )
                        v_seeds.append(mv_res)
                    ablation_variants[v_name] = aggregate_seed_metrics(v_seeds)

                bench_res["layer_ablation"] = layer_ablation
                bench_res["component_ablations"] = ablation_variants

                # Export curated real test trajectories for Three.js 3D Emergency-Brake Sim
                if bench_name == "robot_hazard" and saved_threejs_outputs:
                    wanted = [
                        ("BRAKE", "late_flip", 3),
                        ("BRAKE", "gradual", 2),
                        ("BRAKE", "early_clear", 1),
                        ("PROCEED", "early_clear", 2),
                        ("PROCEED", "late_flip", 1),
                        ("ABSTAIN", "ambiguous", 2),
                        ("ABSTAIN", "late_flip", 1),
                    ]
                    chosen_local_indices = []
                    for lbl_name, reg_name, count in wanted:
                        hits = [
                            loc_i for loc_i, orig_i in enumerate(test_idx)
                            if trajs[orig_i].label_name == lbl_name and trajs[orig_i].regime == reg_name
                        ]
                        chosen_local_indices.extend(hits[:count])

                    for loc_i in chosen_local_indices:
                        orig_i = test_idx[loc_i]
                        traj = trajs[orig_i]
                        L = int(len_te[loc_i])
                        step_idxs = np.linspace(0, L - 1, 24).round().astype(int)
                        probs_seq = saved_ev_te_seed0["probs"][loc_i, step_idxs].round(4).tolist()
                        lambda_traces = {}
                        for lam in THREEJS_LAMBDAS:
                            sv = saved_threejs_outputs[lam]
                            cum_seq = sv["cum_commit"][loc_i, step_idxs].round(4).tolist()
                            haz_seq = sv["hazard"][loc_i, step_idxs].round(4).tolist()
                            c_tok = int(sv["commit_idx"][loc_i])
                            c_frac = round(c_tok / L, 4)
                            c_probs = saved_ev_te_seed0["probs"][loc_i, min(L - 1, c_tok - 1)].round(4).tolist()
                            c_pred = int(np.argmax(c_probs))
                            lambda_traces[str(lam)] = {
                                "probs": probs_seq,
                                "cum_commit": cum_seq,
                                "hazard": haz_seq,
                                "commit_token": c_tok,
                                "commit_frac": c_frac,
                                "commit_ms": round(c_tok * ms_per_tok, 2),
                                "pred_class": c_pred,
                                "pred_name": BENCHMARK_CLASSES["robot_hazard"][c_pred],
                                "is_regret": (c_pred, traj.label) in set(regret_pairs),
                            }
                        threejs_payload["trajectories"].append({
                            "traj_id": traj.traj_id,
                            "label": traj.label,
                            "label_name": traj.label_name,
                            "regime": traj.regime,
                            "reveal_frac": traj.reveal_frac,
                            "n_tokens": L,
                            "ms_per_token": round(ms_per_tok, 3),
                            "corridor": traj.metadata["corridor"],
                            "obstacle": traj.metadata["obstacle"],
                            "stopping_dist": traj.metadata["stopping_dist"],
                            "frames": traj.metadata["frames"],
                            "text_lines": traj.text.split("\n"),
                            "lambda_traces": lambda_traces,
                        })

            model_res["benchmarks"][bench_name] = bench_res
            print(
                f"[{model_key} | {bench_name}] Oracle Acc={bench_res['baselines']['oracle_end']['accuracy']['mean']*100:.1f}% | "
                f"Reflex@~50%Save (lam={best_ref_lam}): Save={bench_res['matched_50pct_comparison']['reflex_metrics']['latency_saving_pct']['mean']:.1f}%, "
                f"Acc={bench_res['matched_50pct_comparison']['reflex_metrics']['accuracy']['mean']*100:.1f}%, "
                f"Regret={bench_res['matched_50pct_comparison']['reflex_metrics']['regret_rate']['mean']*100:.1f}% vs "
                f"ConfExit(g={best_conf_g}): Save={bench_res['matched_50pct_comparison']['conf_metrics']['latency_saving_pct']['mean']:.1f}%, "
                f"Acc={bench_res['matched_50pct_comparison']['conf_metrics']['accuracy']['mean']*100:.1f}%, "
                f"Regret={bench_res['matched_50pct_comparison']['conf_metrics']['regret_rate']['mean']*100:.1f}% | "
                f"Cliff lam*={cliff_info['cliff_lambda']}",
                flush=True,
            )

        all_results["models"][model_key] = model_res
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    all_results["meta"]["runtime_seconds"] = round(time.time() - t_start, 2)

    with open(out_path / "experiment_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    with open(out_path / "threejs_trajectories.json", "w") as f:
        json.dump(threejs_payload, f, indent=2)

    csv_rows = []
    for m_key, m_data in all_results["models"].items():
        for b_name, b_data in m_data["benchmarks"].items():
            for method_name, m_agg in b_data["baselines"].items():
                csv_rows.append({
                    "model": m_key, "benchmark": b_name, "method": method_name, "param": "",
                    "accuracy_mean": round(m_agg["accuracy"]["mean"], 4),
                    "accuracy_ci95": round(m_agg["accuracy"]["ci95"], 4),
                    "regret_mean": round(m_agg["regret_rate"]["mean"], 4),
                    "regret_ci95": round(m_agg["regret_rate"]["ci95"], 4),
                    "latency_saving_pct": round(m_agg["latency_saving_pct"]["mean"], 2),
                    "commit_ms": round(m_agg["mean_commit_ms"]["mean"], 2),
                    "brier_score": round(m_agg["brier_score"]["mean"], 4),
                    "ece": round(m_agg["ece"]["mean"], 4),
                })
            for g_str, m_agg in b_data["conf_exit_sweep"].items():
                csv_rows.append({
                    "model": m_key, "benchmark": b_name, "method": "conf_exit", "param": g_str,
                    "accuracy_mean": round(m_agg["accuracy"]["mean"], 4),
                    "accuracy_ci95": round(m_agg["accuracy"]["ci95"], 4),
                    "regret_mean": round(m_agg["regret_rate"]["mean"], 4),
                    "regret_ci95": round(m_agg["regret_rate"]["ci95"], 4),
                    "latency_saving_pct": round(m_agg["latency_saving_pct"]["mean"], 2),
                    "commit_ms": round(m_agg["mean_commit_ms"]["mean"], 2),
                    "brier_score": round(m_agg["brier_score"]["mean"], 4),
                    "ece": round(m_agg["ece"]["mean"], 4),
                })
            for l_str, m_agg in b_data["reflex_sweep"].items():
                csv_rows.append({
                    "model": m_key, "benchmark": b_name, "method": "reflex", "param": l_str,
                    "accuracy_mean": round(m_agg["accuracy"]["mean"], 4),
                    "accuracy_ci95": round(m_agg["accuracy"]["ci95"], 4),
                    "regret_mean": round(m_agg["regret_rate"]["mean"], 4),
                    "regret_ci95": round(m_agg["regret_rate"]["ci95"], 4),
                    "latency_saving_pct": round(m_agg["latency_saving_pct"]["mean"], 2),
                    "commit_ms": round(m_agg["mean_commit_ms"]["mean"], 2),
                    "brier_score": round(m_agg["brier_score"]["mean"], 4),
                    "ece": round(m_agg["ece"]["mean"], 4),
                })

    with open(out_path / "pareto_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"\n[System Zero] Completed in {all_results['meta']['runtime_seconds']:.1f}s. Saved to {out_path}", flush=True)
    return all_results
