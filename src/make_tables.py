"""Generate LaTeX tables for the paper directly from results/experiment_results.json."""

from __future__ import annotations

import json
from pathlib import Path

BENCH = {
    "robot_hazard": "Robot Hazard",
    "false_premise": "False Premise",
    "intent_resolution": "Intent Resolution",
}


def pm(m: dict, scale: float = 100.0, nd: int = 1) -> str:
    return f"{m['mean']*scale:.{nd}f}$\\pm${m['ci95']*scale:.{nd}f}"


def main_table(data: dict) -> str:
    rows = []
    for mk, mname in [("qwen2.5-3b", "Qwen2.5-3B"), ("qwen2.5-1.5b", "Qwen2.5-1.5B")]:
        md = data["models"][mk]["benchmarks"]
        for bk, bname in BENCH.items():
            bd = md[bk]
            mc = bd["matched_50pct_comparison"]
            entries = [
                ("Oracle (end)", bd["baselines"]["oracle_end"]),
                ("Fixed-50\\%", bd["baselines"]["fixed_50"]),
                (f"Conf-Exit $\\gamma$={mc['conf_threshold']}", mc["conf_metrics"]),
                (f"\\textbf{{Reflex}} $\\lambda$={mc['reflex_lambda']}", mc["reflex_metrics"]),
            ]
            first = True
            for name, m in entries:
                prefix = f"\\multirow{{4}}{{*}}{{{mname}}} & \\multirow{{4}}{{*}}{{{bname}}}" if first else " & "
                first = False
                rows.append(
                    f"{prefix} & {name} & {pm(m['accuracy'])} & {pm(m['regret_rate'])} & "
                    f"{m['latency_saving_pct']['mean']:.1f} & {m['mean_commit_ms']['mean']:.0f} & {m['brier_score']['mean']:.3f} \\\\"
                )
            p = mc["paired_ttest_accuracy"]["p_value"]
            pr = mc["paired_ttest_regret"]["p_value"]
            rows.append(f" & & \\multicolumn{{5}}{{l}}{{\\footnotesize Reflex vs Conf-Exit paired $t$-test: acc $p$={p:.3f}, regret $p$={pr:.3f}}} \\\\")
            rows.append("\\midrule")
    rows[-1] = "\\bottomrule"
    body = "\n".join(rows)
    return (
        "\\begin{table*}[t]\n\\centering\n\\small\n"
        "\\caption{Main results on the 48-stream test split of each benchmark (mean $\\pm$ 95\\% CI over 5 seeds). "
        "Saved = \\% of tokens not read before commitment; ms = mean time-to-commit at measured A10G streaming decode cost. "
        "Conf-Exit and Reflex are the sweep points closest to 50\\% saving.}\n"
        "\\label{tab:main}\n"
        "\\begin{tabular}{llllrrrr}\n\\toprule\n"
        "Model & Benchmark & Method & Acc. (\\%) & Regret (\\%) & Saved (\\%) & ms & Brier \\\\\n\\midrule\n"
        f"{body}\n\\end{{tabular}}\n\\end{{table*}}\n"
    )


def cliff_table(data: dict) -> str:
    rows = []
    lambdas = data["meta"]["urgency_lambdas"]
    for mk, mname in [("qwen2.5-3b", "3B"), ("qwen2.5-1.5b", "1.5B")]:
        md = data["models"][mk]["benchmarks"]
        for bk, bname in BENCH.items():
            bd = md[bk]
            sw = bd["reflex_sweep"]
            safe = [l for l in lambdas if sw[str(l)]["accuracy"]["mean"] >= 0.95]
            best = max(safe, key=lambda l: sw[str(l)]["latency_saving_pct"]["mean"]) if safe else lambdas[0]
            ca = bd["cliff_analysis"]
            last = sw[str(lambdas[-1])]
            lf = last.get("late_flip_regret_rate", {"mean": 0.0})["mean"] * 100
            rows.append(
                f"{mname} & {bname} & {best} & {sw[str(best)]['latency_saving_pct']['mean']:.1f} & "
                f"{sw[str(best)]['accuracy']['mean']*100:.1f} & {ca['cliff_lambda']} & "
                f"{ca['pre_cliff_regret']*100:.1f} & {ca['post_cliff_regret']*100:.1f} & {lf:.1f} \\\\"
            )
    return (
        "\\begin{table}[t]\n\\centering\n\\small\n\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\caption{Urgency cliffs. $\\lambda_{\\text{safe}}$: largest-saving sweep point with $\\ge$95\\% accuracy. "
        "$\\lambda^*$: piecewise-linear breakpoint of mean regret vs.\\ $\\lambda$. Pre/Post: mean regret left/right of $\\lambda^*$. "
        "LF: late-flip regret at $\\lambda$=5.2.}\n\\label{tab:cliff}\n"
        "\\resizebox{\\columnwidth}{!}{%\n\\begin{tabular}{llrrrrrrr}\n\\toprule\n"
        "Model & Task & $\\lambda_{\\text{safe}}$ & Saved & Acc & $\\lambda^*$ & Pre & Post & LF \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n"
    )


def ablation_table(data: dict) -> str:
    md = data["models"]["qwen2.5-3b"]["benchmarks"]
    names = [
        ("full_reflex", "Full Reflex (linear, $\\kappa$=3)"),
        ("no_drift_accumulator", "$-$ drift accumulator"),
        ("symmetric_cost_k1", "Symmetric cost ($\\kappa$=1)"),
        ("exp_hazard_schedule", "Exponential urgency schedule"),
        ("quad_hazard_schedule", "Quadratic urgency schedule"),
    ]
    rows = []
    for key, label in names:
        cells = []
        for bk in BENCH:
            v = md[bk]["component_ablations"][key]
            cells.append(f"{v['accuracy']['mean']*100:.1f} / {v['regret_rate']['mean']*100:.1f} / {v['latency_saving_pct']['mean']:.1f}")
        rows.append(f"{label} & " + " & ".join(cells) + " \\\\")
    layer_rows = []
    for f in ["0.25", "0.5", "0.75", "1.0"]:
        cells = []
        for bk in BENCH:
            la = md[bk]["layer_ablation"][f]
            cells.append(
                f"{la['reflex_metrics']['accuracy']['mean']*100:.1f} / {la['drift_diffusion']['mean_full_r2']['mean']:.2f}"
            )
        layer_rows.append(f"Layer {int(float(f)*100)}\\% depth & " + " & ".join(cells) + " \\\\")
    return (
        "\\begin{table*}[t]\n\\centering\n\\small\n"
        "\\caption{Ablations on Qwen2.5-3B (3 seeds). Top: components at $\\lambda$=0.85, cells are Acc / Regret / Saved (\\%). "
        "Bottom: residual-stream depth at $\\lambda$=0.60, cells are Reflex Acc (\\%) / linear-drift $R^2$ of the evidence margin.}\n"
        "\\label{tab:ablation}\n\\begin{tabular}{lccc}\n\\toprule\n"
        "Variant & Robot Hazard & False Premise & Intent Resolution \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\midrule\n"
        + "\n".join(layer_rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
    )


def main() -> None:
    data = json.loads(Path("results/experiment_results.json").read_text())
    out = Path("paper/tables")
    out.mkdir(parents=True, exist_ok=True)
    (out / "main_results.tex").write_text(main_table(data))
    (out / "cliffs.tex").write_text(cliff_table(data))
    (out / "ablations.tex").write_text(ablation_table(data))
    print("Wrote paper/tables/{main_results,cliffs,ablations}.tex")


if __name__ == "__main__":
    main()
