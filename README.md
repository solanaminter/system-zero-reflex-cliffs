# System Zero: Anytime Streaming Commitment Cliffs & Drift-Diffusion Dynamics in Open Transformers

> **When can a transformer stop listening and act?** We train streaming *Reflex* commitment heads on token-by-token residual streams of open LLMs and find a wide, safe early-commitment regime — **60–72% of the token stream saved at 96.7–100% accuracy and 0% irreversible regret** on robot-hazard and false-premise streams (26% on intent) — that ends in an **abrupt, first-order regret cliff** once the urgency weight crosses λ* ≈ 1.55–2.10.

**[Interactive blog with 3D Emergency-Brake Sim](blog/)** · **[Paper (PDF)](paper/main.pdf)** · **[Raw results](results/)**

![Urgency cliffs](figures/fig2_urgency_cliffs.png)

## Headline results (Qwen2.5-3B-Instruct, NVIDIA A10G, 5 seeds, mean ± 95% CI in `results/`)

| Benchmark (48 test streams each) | Wait-Until-End Oracle | Fixed-50% | Conf-Exit (matched) | **System Zero Reflex (pre-cliff)** | Cliff λ* | Late-flip regret after cliff |
|---|---|---|---|---|---|---|
| 3D Robot Collision-Hazard | 78.3% acc · 0% saved | 81.7% · 50% | 94.6% · 51.1% saved | **96.7% acc · 60.4% saved · 0.0% regret** (λ=0.60) | 2.10 | 15.0% |
| SlackBench False-Premise | 100% · 0% | 100% · 50% | 100% · 72.4% | **100% · 72.4% saved · 0.0% regret** (λ=2.10) | 2.10 | **80.0%** |
| Ambiguous→Resolved Intent | 100% · 0% | 80.8% · 50% (19.2% regret) | 97.1% · 50.4% (2.9% regret) | **100% · 26.1% saved · 0.0% regret** (λ=1.15) | 1.55 | 61.1% |

Measured streaming KV-cache decode cost: **25.3 ms/token** (3B) and **19.3 ms/token** (1.5B) on A10G, so λ=0.60 on robot hazard commits ~5.9 s of a 9.7 s stream early.

### Key findings
1. **Wide safe plateau, then a cliff.** In all 6 model×benchmark cells, accuracy stays ≥96% as λ rises, then drops to chance (≈33%) within one or two sweep steps as the gate collapses to committing on token 1 (Fig. 2). On false-premise and intent, irreversible regret jumps 0% → 20–55% at the same step (late-flip streams: 57–80%). On robot hazard the collapse first lands on the *safe* action (always-BRAKE: 33% accuracy, 0% regret); regret only appears later on 3B (13.3% at λ=2.10) and never on 1.5B.
2. **Accumulated evidence beats last-token probing.** The leaky drift-diffusion accumulator over residual streams gives 96.7% accuracy on robot hazard vs 78.3% for a final-token probe (the robot streams hit the 384-token truncation limit, see Limitations). Removing the accumulator at λ=0.85 drops accuracy 73.6% → 33.3% and raises regret 0% → 22.2%.
3. **Against matched confidence early exit:** Reflex is significantly better on Qwen2.5-1.5B robot hazard (97.9% vs 90.4% acc, 0.0% vs 2.5% regret, paired t-test p=0.009 / 0.004). It is *not* significantly better on 3B robot hazard (p=0.089 acc) and is slower than conf-exit on false-premise (55.5% vs 72.4% saved at the 50% matching point). On intent it avoids conf-exit's 2.9% regret but at a much lower saving (26% vs 50%), so that comparison is not latency-matched.
4. **Evidence becomes more linear with depth.** The linear-drift R² of the evidence margin rises with layer depth on all three tasks (e.g. intent 0.43 → 0.60 from 25% to 75% depth; false-premise 0.39 → 0.55). The R² values are moderate (0.21–0.60), so the streams are only *partly* linear drift-diffusion (Fig. 3).
5. **Convex urgency schedules move the cliff.** At λ=0.85 on robot hazard, exponential/quadratic latency penalties keep 95.8% accuracy at 64.8% saved, while the linear schedule has already started to collapse (73.6%) (Fig. 4).

![Pareto](figures/fig1_pareto_frontier.png)
![Drift diffusion](figures/fig3_drift_diffusion_layers.png)
![Ablations](figures/fig4_ablations_calibration.png)

## Setup
- **Models:** `Qwen/Qwen2.5-3B-Instruct` (36 layers, d=2048; primary, with all ablations) and `Qwen/Qwen2.5-1.5B-Instruct` (28 layers, d=1536; scaling check), bf16, frozen.
- **Benchmarks (720 streams total, 240 each, 144/48/48 train/val/test, procedurally generated in `src/datasets.py`):**
  - *Robot collision-hazard:* 5 Hz UGV telemetry (distance, lateral offset, TTC, lidar/radar confidence) → PROCEED / BRAKE / ABSTAIN, with early-clear, gradual and deceptive late-flip regimes.
  - *SlackBench-style false premise:* multi-turn ops channel → ANSWER / ABSTAIN_FALSE_PREMISE / CLARIFY.
  - *Ambiguous→resolved intent:* operator stream with garden-path reversals → EXECUTE_A / EXECUTE_B / ABSTAIN.
- **Methods:** Wait-Until-End Oracle (final-token probe), Fixed-Horizon truncation (25/50/75%), Confidence-Threshold Early Exit (10 thresholds), and **System Zero Reflex** = drift-diffusion evidence head `z_t = α z_{t−1} + W φ(h_t)` + hazard gate `g_t` trained with the hazard-weighted anytime loss `Σ_t q_t [CE_t + 0.65·E_p[C(y,·)] + λ·φ(τ_t)]`, asymmetric irreversible-regret cost κ=3, 13 urgency values.
- **Metrics:** accuracy, irreversible-regret rate (e.g. PROCEED when BRAKE was needed), tokens/ms to commit, Brier, ECE, linear-drift R², piecewise-linear cliff breakpoint; paired t-tests across 5 seeds.

## Reproduce
```bash
pip install -r requirements.txt
modal run modal_run.py          # ~10 min on A10G; writes results/*.json, results/pareto_summary.csv
python src/make_figures.py      # figures/*.png (300 DPI) + *.svg
python src/make_tables.py       # paper/tables/*.tex from results/
(cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main)
pip install tokenizers huggingface_hub && python src/export_blog_data.py   # blog/src/data/experimentData.json + figures + PDF
(cd blog && npm install && npm run build)   # blog/dist/ (Vercel: root vercel.json builds blog/)
```

## Layout
```
modal_run.py          Modal GPU entrypoint
src/datasets.py       3 streaming benchmarks (720 trajectories)
src/models.py         probes, drift-diffusion evidence head, Reflex hazard gate, anytime loss
src/experiment.py     residual extraction, latency benchmark, training, sweeps, ablations, stats
src/metrics.py        regret, Brier, ECE, drift linearity, cliff detection, CIs
src/make_figures.py   figures from results/
src/make_tables.py    LaTeX tables from results/
src/export_blog_data.py  blog data; maps commit tokens to telemetry time with the Qwen tokenizer
results/              experiment_results.json, threejs_trajectories.json, pareto_summary.csv
figures/              4 figures (PNG + SVG)
paper/                main.tex, references.bib, main.pdf
blog/                 Vite + React + Tailwind + Three.js interactive blog (Vercel-ready)
```

## Limitations (read before citing)
- Benchmarks are **procedurally generated text streams**, not real robot logs or real Slack data. The robot "physics" is simple kinematics in the generator, not a MuJoCo rollout.
- Robot-hazard streams exceed the 384-token cap and are **truncated**, so the final frames are missing. That is why the final-token Oracle only reaches 78.3%; it is not a fair "upper bound" on that task.
- False-premise and intent tasks are easy for both models (100% Oracle accuracy), which limits how much they can separate methods.
- The cliff is partly a property of the loss: once λ exceeds the typical per-token CE scale, committing at token 1 is optimal. We report it as an optimisation phase transition of the trained heads, not as an intrinsic transformer property.
- 48 test streams per benchmark; CIs are across 5 training seeds on a single fixed data split.
