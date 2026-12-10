"""Generate publication-quality figures (300 DPI PNG + SVG) from real experiment results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Publication-grade styling (Okabe-Ito colorblind-safe palette)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
})

COLORS = {
    "reflex": "#0072B2",      # Strong blue
    "conf": "#E69F00",        # Orange
    "fixed": "#7F7F7F",       # Slate gray
    "oracle": "#009E73",      # Bluish green
    "regret": "#D55E00",      # Vermilion
    "late_flip": "#CC79A7",   # Reddish purple
    "qwen15": "#56B4E9",      # Sky blue
    "proceed": "#009E73",
    "brake": "#D55E00",
    "abstain": "#E69F00",
}

BENCH_LABELS = {
    "robot_hazard": "3D Robot Collision-Hazard",
    "false_premise": "SlackBench False-Premise",
    "intent_resolution": "Ambiguous-to-Resolved Intent",
}


def save_fig(fig: plt.Figure, out_dir: Path, name: str) -> None:
    fig.savefig(out_dir / f"{name}.png", dpi=300)
    fig.savefig(out_dir / f"{name}.svg")
    plt.close(fig)
    print(f"Saved {out_dir / name}.{{png,svg}}")


def make_fig1_pareto(data: dict, out_dir: Path) -> None:
    """Fig 1: Speed-Accuracy Pareto Frontier across all 3 benchmarks (Qwen2.5-3B)."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), sharey=True)
    m3 = data["models"]["qwen2.5-3b"]["benchmarks"]
    lambdas = data["meta"]["urgency_lambdas"]
    gammas = data["meta"]["conf_thresholds"]

    for ax, b_key in zip(axes, ["robot_hazard", "false_premise", "intent_resolution"]):
        bd = m3[b_key]

        # Reflex sweep
        rx_save = [bd["reflex_sweep"][str(l)]["latency_saving_pct"]["mean"] for l in lambdas]
        rx_acc = [bd["reflex_sweep"][str(l)]["accuracy"]["mean"] * 100 for l in lambdas]
        rx_ci = [bd["reflex_sweep"][str(l)]["accuracy"]["ci95"] * 100 for l in lambdas]
        order = np.argsort(rx_save)
        rx_save_s = np.array(rx_save)[order]
        rx_acc_s = np.array(rx_acc)[order]
        rx_ci_s = np.array(rx_ci)[order]

        ax.plot(rx_save_s, rx_acc_s, "-o", color=COLORS["reflex"], lw=2.2, ms=5, label="System Zero Reflex (sweep $\\lambda$)", zorder=4)
        ax.fill_between(rx_save_s, np.clip(rx_acc_s - rx_ci_s, 0, 102), np.clip(rx_acc_s + rx_ci_s, 0, 102), color=COLORS["reflex"], alpha=0.16, zorder=3)

        # Confidence-Threshold Early Exit
        cx_save = [bd["conf_exit_sweep"][str(g)]["latency_saving_pct"]["mean"] for g in gammas]
        cx_acc = [bd["conf_exit_sweep"][str(g)]["accuracy"]["mean"] * 100 for g in gammas]
        c_ord = np.argsort(cx_save)
        ax.plot(np.array(cx_save)[c_ord], np.array(cx_acc)[c_ord], "--s", color=COLORS["conf"], lw=1.8, ms=4.5, label="Confidence-Exit (sweep $\\gamma$)", zorder=3)

        # Fixed-Horizon baselines
        fx_save = [bd["baselines"][k]["latency_saving_pct"]["mean"] for k in ["fixed_75", "fixed_50", "fixed_25"]]
        fx_acc = [bd["baselines"][k]["accuracy"]["mean"] * 100 for k in ["fixed_75", "fixed_50", "fixed_25"]]
        ax.plot(fx_save, fx_acc, ":^", color=COLORS["fixed"], lw=1.6, ms=6.5, label="Fixed-Horizon (75/50/25%)", zorder=2)

        # Oracle-End
        o_acc = bd["baselines"]["oracle_end"]["accuracy"]["mean"] * 100
        ax.scatter([0.0], [o_acc], marker="*", s=180, color=COLORS["oracle"], edgecolor="black", lw=0.7, label="Wait-Until-End Oracle", zorder=5)

        # Annotate sweet-spot operating point
        best_idx = max(
            range(len(lambdas)),
            key=lambda i: rx_save[i] if rx_acc[i] >= 95.0 else -1.0,
        )
        ax.annotate(
            f"$\\lambda$={lambdas[best_idx]}\n({rx_save[best_idx]:.0f}% save, {rx_acc[best_idx]:.1f}%)",
            xy=(rx_save[best_idx], rx_acc[best_idx]),
            xytext=(max(8, rx_save[best_idx] - 32), max(45, rx_acc[best_idx] - 20)),
            fontsize=8,
            fontweight="bold",
            color=COLORS["reflex"],
            arrowprops=dict(arrowstyle="->", color=COLORS["reflex"], lw=1.1),
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=COLORS["reflex"], alpha=0.9),
        )

        ax.set_title(BENCH_LABELS[b_key])
        ax.set_xlabel("Latency Saved (% of token stream)")
        ax.set_xlim(-4, 104)
        ax.set_ylim(28, 105)

    axes[0].set_ylabel("Commitment Accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=4, frameon=False)
    fig.suptitle("Speed–Accuracy Pareto Frontier Across Streaming Benchmarks (Qwen2.5-3B-Instruct, 5 Seeds, 95% CI)", y=1.13, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, out_dir, "fig1_pareto_frontier")


def make_fig2_cliffs(data: dict, out_dir: Path) -> None:
    """Fig 2: Urgency-vs-Regret Cliffs & Accuracy Phase Transition (3B vs 1.5B)."""
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.8), sharex=True)
    lambdas = np.array(data["meta"]["urgency_lambdas"], dtype=float)
    x_plot = np.where(lambdas == 0.0, 0.03, lambdas)  # log-scale friendly anchor for 0

    m3 = data["models"]["qwen2.5-3b"]["benchmarks"]
    m15 = data["models"]["qwen2.5-1.5b"]["benchmarks"]

    for col, b_key in enumerate(["robot_hazard", "false_premise", "intent_resolution"]):
        bd3, bd15 = m3[b_key], m15[b_key]
        cliff_lam = bd3["cliff_analysis"]["cliff_lambda"]

        # Row 0: Accuracy & Latency Saving
        ax_top = axes[0, col]
        acc3 = np.array([bd3["reflex_sweep"][str(l)]["accuracy"]["mean"] * 100 for l in lambdas])
        acc3_ci = np.array([bd3["reflex_sweep"][str(l)]["accuracy"]["ci95"] * 100 for l in lambdas])
        acc15 = np.array([bd15["reflex_sweep"][str(l)]["accuracy"]["mean"] * 100 for l in lambdas])
        save3 = np.array([bd3["reflex_sweep"][str(l)]["latency_saving_pct"]["mean"] for l in lambdas])

        ax_top.plot(x_plot, acc3, "-o", color=COLORS["reflex"], lw=2.1, ms=4.5, label="Qwen2.5-3B Accuracy (%)")
        ax_top.fill_between(x_plot, np.clip(acc3 - acc3_ci, 0, 102), np.clip(acc3 + acc3_ci, 0, 102), color=COLORS["reflex"], alpha=0.15)
        ax_top.plot(x_plot, acc15, "--^", color=COLORS["qwen15"], lw=1.7, ms=4.5, label="Qwen2.5-1.5B Accuracy (%)")
        ax_top.plot(x_plot, save3, ":d", color=COLORS["oracle"], lw=1.6, ms=4, label="3B Latency Saved (%)")
        ax_top.axvline(cliff_lam, color=COLORS["regret"], ls="--", lw=1.4, alpha=0.85)
        ax_top.text(cliff_lam * 1.07, 42, f"Cliff $\\lambda^*={cliff_lam}$", color=COLORS["regret"], fontsize=8.5, fontweight="bold")
        ax_top.set_title(BENCH_LABELS[b_key])
        ax_top.set_ylim(-2, 106)
        ax_top.set_xscale("log")

        # Row 1: Irreversible Regret (Overall + Late-Flip Deceptive Subset)
        ax_bot = axes[1, col]
        reg3 = np.array([bd3["reflex_sweep"][str(l)]["regret_rate"]["mean"] * 100 for l in lambdas])
        reg3_ci = np.array([bd3["reflex_sweep"][str(l)]["regret_rate"]["ci95"] * 100 for l in lambdas])
        lf3 = np.array([bd3["reflex_sweep"][str(l)].get("late_flip_regret_rate", {"mean": 0.0})["mean"] * 100 for l in lambdas])
        reg15 = np.array([bd15["reflex_sweep"][str(l)]["regret_rate"]["mean"] * 100 for l in lambdas])

        ax_bot.plot(x_plot, reg3, "-o", color=COLORS["regret"], lw=2.1, ms=4.5, label="3B Overall Regret (%)")
        ax_bot.fill_between(x_plot, np.clip(reg3 - reg3_ci, 0, 100), np.clip(reg3 + reg3_ci, 0, 100), color=COLORS["regret"], alpha=0.16)
        ax_bot.plot(x_plot, lf3, "-s", color=COLORS["late_flip"], lw=1.9, ms=4.5, label="3B Late-Flip Regret (%)")
        ax_bot.plot(x_plot, reg15, "--^", color=COLORS["conf"], lw=1.5, ms=4, label="1.5B Overall Regret (%)")
        ax_bot.axvline(cliff_lam, color=COLORS["regret"], ls="--", lw=1.4, alpha=0.85)
        ax_bot.set_xlabel("Urgency Weight $\\lambda$ (log scale)")
        ax_bot.set_ylim(-3, 88)
        ax_bot.set_xscale("log")

    axes[0, 0].set_ylabel("Accuracy & Latency Saved (%)")
    axes[1, 0].set_ylabel("Irreversible Regret Rate (%)")

    h1, l1 = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[1, 0].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=3, frameon=False)
    fig.suptitle("System Zero Urgency Cliffs: First-Order Phase Transitions in Commitment Regret (5 Seeds, 95% CI)", y=1.10, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, out_dir, "fig2_urgency_cliffs")


def make_fig3_drift_diffusion(data: dict, threejs: dict, out_dir: Path) -> None:
    """Fig 3: Residual-Stream Drift-Diffusion Linearity by Layer Depth + Real Simplex Traces."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5))
    m3 = data["models"]["qwen2.5-3b"]["benchmarks"]
    fracs = [0.25, 0.50, 0.75, 1.00]
    depth_pct = [25, 50, 75, 100]

    # Left: Drift-Diffusion Linearity R^2 across transformer depth
    ax_l = axes[0]
    bench_colors = {
        "robot_hazard": COLORS["regret"],
        "false_premise": COLORS["reflex"],
        "intent_resolution": COLORS["oracle"],
    }
    for b_key in ["robot_hazard", "false_premise", "intent_resolution"]:
        la = m3[b_key]["layer_ablation"]
        r2_m = [la[str(f)]["drift_diffusion"]["mean_full_r2"]["mean"] for f in fracs]
        r2_ci = [la[str(f)]["drift_diffusion"]["mean_full_r2"]["ci95"] for f in fracs]
        ax_l.errorbar(depth_pct, r2_m, yerr=r2_ci, fmt="-o", lw=2.2, ms=6, capsize=4, color=bench_colors[b_key], label=BENCH_LABELS[b_key])

    ax_l.set_title("A. Linear Drift-Diffusion Evidence Accumulation vs. Depth")
    ax_l.set_xlabel("Qwen2.5-3B Residual Stream Depth (% of 36 Layers)")
    ax_l.set_ylabel("Evidence Margin Linear Drift $R^2$")
    ax_l.set_xticks(depth_pct)
    ax_l.set_ylim(0.1, 0.72)
    ax_l.legend(frameon=True, loc="upper left")

    # Right: Real token-by-token probability trajectory on a deceptive BRAKE late-flip trajectory
    ax_r = axes[1]
    trajs = threejs["trajectories"]
    # Pick rh_108 (BRAKE late_flip)
    sample = next((t for t in trajs if t["traj_id"] == "rh_108"), trajs[0])
    tr_060 = sample["lambda_traces"]["0.6"]
    tr_210 = sample["lambda_traces"]["2.1"]
    probs = np.array(tr_060["probs"])  # [24, 3]
    cum_060 = np.array(tr_060["cum_commit"])
    cum_210 = np.array(tr_210["cum_commit"])
    tau = np.linspace(0, 100, len(probs))

    ax_r.plot(tau, probs[:, 0], "-", color=COLORS["proceed"], lw=2.0, label="$P(\\mathrm{PROCEED})$")
    ax_r.plot(tau, probs[:, 1], "-", color=COLORS["brake"], lw=2.4, label="$P(\\mathrm{BRAKE})$ [True]")
    ax_r.plot(tau, probs[:, 2], "-", color=COLORS["abstain"], lw=1.8, label="$P(\\mathrm{ABSTAIN})$")
    ax_r.plot(tau, cum_060, "--", color=COLORS["reflex"], lw=1.9, label="Cum. Commit $Q_t$ ($\\lambda=0.60$)")
    ax_r.plot(tau, cum_210, ":", color=COLORS["late_flip"], lw=2.0, label="Cum. Commit $Q_t$ ($\\lambda=2.10$, Cliff)")

    c_frac_060 = tr_060["commit_frac"] * 100
    ax_r.axvline(c_frac_060, color=COLORS["reflex"], ls="--", lw=1.3, alpha=0.8)
    ax_r.annotate(
        f"Reflex Brake Commit\n{c_frac_060:.1f}% ({tr_060['commit_ms']/1000:.2f}s)",
        xy=(c_frac_060, 0.50),
        xytext=(c_frac_060 + 8, 0.30),
        fontsize=8.2,
        fontweight="bold",
        color=COLORS["reflex"],
        arrowprops=dict(arrowstyle="->", color=COLORS["reflex"]),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=COLORS["reflex"], alpha=0.9),
    )

    ax_r.set_title(f"B. Real Residual-Stream Trace ({sample['traj_id']}: {sample['label_name']} / {sample['regime']})")
    ax_r.set_xlabel("Stream Progress (% of 384 Tokens)")
    ax_r.set_ylabel("Class Probability / Cumulative Commit $Q_t$")
    ax_r.set_ylim(-0.04, 1.06)
    ax_r.legend(frameon=True, loc="center right", fontsize=8)

    fig.tight_layout()
    save_fig(fig, out_dir, "fig3_drift_diffusion_layers")


def make_fig4_ablations_calibration(data: dict, out_dir: Path) -> None:
    """Fig 4: Component Ablations at Cliff Boundary + Calibration (Brier Score)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5))
    m3 = data["models"]["qwen2.5-3b"]["benchmarks"]

    # Left: Component ablations on robot_hazard at lambda=0.85 (near cliff)
    ax_l = axes[0]
    ab = m3["robot_hazard"]["component_ablations"]
    variants = [
        ("exp_hazard_schedule", "Exp Hazard\n(Convex)"),
        ("quad_hazard_schedule", "Quad Hazard\n(Convex)"),
        ("full_reflex", "Full Reflex\n(Linear, $\\kappa=3$)"),
        ("symmetric_cost_k1", "Symmetric Cost\n($\\kappa=1$)"),
        ("no_drift_accumulator", "No Drift\nAccumulator"),
    ]
    x = np.arange(len(variants))
    w = 0.27
    accs = [ab[k]["accuracy"]["mean"] * 100 for k, _ in variants]
    accs_ci = [ab[k]["accuracy"]["ci95"] * 100 for k, _ in variants]
    regs = [ab[k]["regret_rate"]["mean"] * 100 for k, _ in variants]
    saves = [ab[k]["latency_saving_pct"]["mean"] for k, _ in variants]

    ax_l.bar(x - w, accs, w, yerr=accs_ci, capsize=3, color=COLORS["reflex"], label="Accuracy (%)")
    ax_l.bar(x, saves, w, color=COLORS["oracle"], alpha=0.85, label="Latency Saved (%)")
    ax_l.bar(x + w, regs, w, color=COLORS["regret"], label="Irreversible Regret (%)")
    ax_l.set_xticks(x)
    ax_l.set_xticklabels([lbl for _, lbl in variants], fontsize=8.5)
    ax_l.set_ylabel("Percentage (%)")
    ax_l.set_ylim(0, 112)
    ax_l.set_title("A. Ablations Near Cliff Boundary (Robot Hazard, $\\lambda=0.85$)")
    ax_l.legend(frameon=True, loc="upper left", fontsize=8.2)

    # Right: Calibration (Brier Score) comparison across methods & benchmarks
    ax_r = axes[1]
    benches = ["robot_hazard", "false_premise", "intent_resolution"]
    bx = np.arange(len(benches))
    bw = 0.19

    brier_oracle = [m3[b]["baselines"]["oracle_end"]["brier_score"]["mean"] for b in benches]
    brier_f50 = [m3[b]["baselines"]["fixed_50"]["brier_score"]["mean"] for b in benches]
    brier_f25 = [m3[b]["baselines"]["fixed_25"]["brier_score"]["mean"] for b in benches]
    brier_ref = [m3[b]["matched_50pct_comparison"]["reflex_metrics"]["brier_score"]["mean"] for b in benches]

    ax_r.bar(bx - 1.5 * bw, brier_ref, bw, color=COLORS["reflex"], label="System Zero Reflex (Pre-Cliff)")
    ax_r.bar(bx - 0.5 * bw, brier_oracle, bw, color=COLORS["oracle"], label="Wait-Until-End Oracle")
    ax_r.bar(bx + 0.5 * bw, brier_f50, bw, color=COLORS["conf"], label="Fixed-Horizon 50%")
    ax_r.bar(bx + 1.5 * bw, brier_f25, bw, color=COLORS["regret"], label="Fixed-Horizon 25%")

    ax_r.set_xticks(bx)
    ax_r.set_xticklabels(["Robot Hazard", "False Premise", "Intent Resolution"])
    ax_r.set_ylabel("Multi-Class Brier Score (Lower = Better)")
    ax_r.set_ylim(0, 0.75)
    ax_r.set_title("B. Commitment Calibration (Brier Score) Across Benchmarks")
    ax_r.legend(frameon=True, loc="upper left", fontsize=8.2)

    fig.tight_layout()
    save_fig(fig, out_dir, "fig4_ablations_calibration")


def main() -> None:
    res_dir = Path("results")
    fig_dir = Path("figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads((res_dir / "experiment_results.json").read_text())
    threejs = json.loads((res_dir / "threejs_trajectories.json").read_text())

    make_fig1_pareto(data, fig_dir)
    make_fig2_cliffs(data, fig_dir)
    make_fig3_drift_diffusion(data, threejs, fig_dir)
    make_fig4_ablations_calibration(data, fig_dir)


if __name__ == "__main__":
    main()
