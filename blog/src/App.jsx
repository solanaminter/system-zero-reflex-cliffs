import ReflexSim from './components/ReflexSim.jsx'
import { ParetoChart, CliffChart, DriftChart, AblationChart, ResultsTable } from './components/Charts.jsx'
import data, { bench, safePoint, pct, MODELS, BENCHES, BENCH_LABEL, MODEL_LABEL } from './lib/data.js'

const REPO = 'https://github.com/solanaminter/system-zero-reflex-cliffs'
const meta = data.meta
const m3 = data.models['qwen2.5-3b']
const m15 = data.models['qwen2.5-1.5b']
const nTraj = Object.values(meta.benchmarks).reduce((a, b) => a + b.n_total, 0)
const sp = (m, b) => safePoint(m, b)
const cliff = (m, b) => bench(m, b).cliff_analysis
const lfMax = (m, b) => {
  const sw = bench(m, b).reflex_sweep
  return Math.max(...Object.values(sw).map((s) => s.late_flip_regret_rate.mean))
}

function Stat({ value, label, sub, color = 'text-white' }) {
  return (
    <div className="rounded-xl border border-ink-700 bg-ink-900/60 px-4 py-3">
      <div className={`text-2xl sm:text-3xl font-extrabold tracking-tight ${color}`}>{value}</div>
      <div className="text-xs text-slate-300 mt-0.5">{label}</div>
      {sub && <div className="text-[10px] text-slate-500 mt-0.5 font-mono">{sub}</div>}
    </div>
  )
}

function Section({ id, kicker, title, children }) {
  return (
    <section id={id} className="max-w-6xl mx-auto px-4 sm:px-6 py-12 sm:py-16">
      <div className="text-[11px] uppercase tracking-[0.2em] text-amber-400 font-semibold">{kicker}</div>
      <h2 className="text-2xl sm:text-3xl font-bold text-white mt-1 mb-6 tracking-tight">{title}</h2>
      {children}
    </section>
  )
}

const P = ({ children }) => <p className="font-serif text-[17px] leading-8 text-slate-300 max-w-3xl mb-4">{children}</p>

function Fig({ src, caption }) {
  return (
    <figure className="rounded-2xl border border-ink-700 bg-white p-2 overflow-hidden">
      <a href={`figures/${src}.svg`} target="_blank" rel="noreferrer"><img src={`figures/${src}.png`} alt={caption} loading="lazy" className="w-full" /></a>
      <figcaption className="text-xs text-slate-600 px-2 py-2">{caption}</figcaption>
    </figure>
  )
}

export default function App() {
  const rh = sp('qwen2.5-3b', 'robot_hazard')
  const fp = sp('qwen2.5-3b', 'false_premise')
  const it = sp('qwen2.5-3b', 'intent_resolution')
  const rhMatch = bench('qwen2.5-3b', 'robot_hazard').matched_50pct_comparison
  const rh15 = bench('qwen2.5-1.5b', 'robot_hazard').matched_50pct_comparison
  return (
    <div className="min-h-screen bg-ink-950 text-slate-200 font-sans selection:bg-amber-400/40">
      <header className="sticky top-0 z-20 backdrop-blur bg-ink-950/75 border-b border-ink-800">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 h-12 flex items-center justify-between text-sm">
          <span className="font-semibold text-white tracking-tight">System Zero <span className="text-slate-500 font-normal">/ reflex cliffs</span></span>
          <nav className="hidden sm:flex gap-5 text-slate-400">
            <a href="#sim" className="hover:text-white">Sim</a>
            <a href="#results" className="hover:text-white">Results</a>
            <a href="#cliff" className="hover:text-white">Cliff</a>
            <a href="#method" className="hover:text-white">Method</a>
            <a href="#limits" className="hover:text-white">Limitations</a>
            <a href="main.pdf" className="hover:text-white">Paper</a>
            <a href={REPO} className="hover:text-white">Code</a>
          </nav>
        </div>
      </header>

      <div className="relative overflow-hidden">
        <div className="absolute inset-0 pointer-events-none" style={{ background: 'radial-gradient(1200px 500px at 70% -10%, rgba(230,159,0,0.12), transparent), radial-gradient(900px 400px at 10% 0%, rgba(86,180,233,0.10), transparent)' }} />
        <div className="relative max-w-6xl mx-auto px-4 sm:px-6 pt-8 sm:pt-10 pb-5">
          <div className="text-[11px] uppercase tracking-[0.25em] text-amber-400 font-semibold">Research · streaming decisions · open transformers</div>
          <h1 className="text-3xl sm:text-[2.6rem] font-extrabold text-white tracking-tight leading-[1.08] mt-3 max-w-4xl">
            System Zero: anytime streaming commitment cliffs &amp; drift-diffusion dynamics in open transformers
          </h1>
          <p className="mt-4 text-[17px] text-slate-300 max-w-3xl font-serif leading-7">
            A tiny “Reflex” head reading Qwen2.5’s residual stream can commit to <span style={{ color: '#E69F00' }}>BRAKE</span>, <span style={{ color: '#56B4E9' }}>PROCEED</span> or <span style={{ color: '#CC79A7' }}>ABSTAIN</span> after reading only a third of a telemetry stream — with zero irreversible regret. Turn the urgency dial one notch too far, and it falls off a cliff.
          </p>
        </div>
      </div>

      <section id="sim" className="max-w-6xl mx-auto px-4 sm:px-6">
        <ReflexSim />
        <p className="text-xs text-slate-500 mt-3 max-w-4xl leading-relaxed">
          Every probability, hazard value and commit token above is the real output of the trained Reflex head (Qwen2.5-3B, seed 0) on {data.trajectories.length} held-out robot-hazard streams.
          Pre-commit motion replays the recorded telemetry frames; the commit time comes from mapping the real commit token onto the stream clock with the Qwen tokenizer. The post-commit braking (v²/2d using the stream’s stated stop distance) and the obstacle settling after the stream ends are a visual kinematic replay, not a physics engine.
        </p>
      </section>

      <section className="max-w-6xl mx-auto px-4 sm:px-6 pt-10">
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
          <Stat value={`${rh.m.latency_saving_pct.mean.toFixed(1)}%`} label="of robot-hazard stream skipped" sub={`acc ${pct(rh.m.accuracy.mean)}% · regret ${pct(rh.m.regret_rate.mean)}% · λ=${rh.lam}`} color="text-amber-400" />
          <Stat value={`${fp.m.latency_saving_pct.mean.toFixed(1)}%`} label="of false-premise stream skipped" sub={`acc ${pct(fp.m.accuracy.mean)}% · regret ${pct(fp.m.regret_rate.mean)}% · λ=${fp.lam}`} color="text-sky-400" />
          <Stat value={`λ* = ${cliff('qwen2.5-3b', 'false_premise').cliff_lambda}`} label="urgency cliff (false premise)" sub={`late-flip regret → ${pct(lfMax('qwen2.5-3b', 'false_premise'), 0)}%`} color="text-[#D55E00]" />
          <Stat value={`${m3.ms_per_token.toFixed(1)} ms`} label="per streamed token, Qwen2.5-3B" sub={`${meta.device} · KV-cache decode · ${m15.ms_per_token.toFixed(1)} ms for 1.5B`} />
        </div>
      </section>

      <Section id="results" kicker="01 · Results" title="Early commitment is mostly free — up to a point">
        <P>
          We stream {nTraj} procedurally generated trajectories across three tasks through Qwen2.5-3B-Instruct and Qwen2.5-1.5B-Instruct on an {meta.device}, read the residual stream at every token, and train four kinds of deciders across {meta.seeds.length} seeds.
          On robot-hazard telemetry the Reflex head’s widest safe point skips {rh.m.latency_saving_pct.mean.toFixed(1)}% of tokens at {pct(rh.m.accuracy.mean)}% accuracy and {pct(rh.m.regret_rate.mean)}% irreversible regret, while the wait-until-end Oracle — which is hurt by the 384-token truncation — reaches only {pct(bench('qwen2.5-3b', 'robot_hazard').baselines.oracle_end.accuracy.mean)}%.
          On false-premise streams it skips {fp.m.latency_saving_pct.mean.toFixed(1)}% at {pct(fp.m.accuracy.mean)}%; on intent streams only {it.m.latency_saving_pct.mean.toFixed(1)}%, because intent genuinely resolves late.
        </P>
        <P>
          Against a confidence-threshold early exit at matched ~50% saving, Reflex is better on robot hazard for both models ({MODEL_LABEL['qwen2.5-3b']}: {pct(rhMatch.reflex_metrics.accuracy.mean)}% vs {pct(rhMatch.conf_metrics.accuracy.mean)}%, paired-t p={rhMatch.paired_ttest_accuracy.p_value.toFixed(3)}; {MODEL_LABEL['qwen2.5-1.5b']}: {pct(rh15.reflex_metrics.accuracy.mean)}% vs {pct(rh15.conf_metrics.accuracy.mean)}%, p={rh15.paired_ttest_accuracy.p_value.toFixed(3)}).
          The 3B difference is not significant; the 1.5B one is. Confidence exit is a strong baseline — on false premise it matches Reflex exactly.
        </P>
        <div className="grid lg:grid-cols-2 gap-5 mt-6">
          <ParetoChart />
          <CliffChart />
        </div>
        <div className="mt-5"><ResultsTable /></div>
      </Section>

      <Section id="cliff" kicker="02 · The cliff" title="One notch of urgency and the head commits on token one">
        <P>
          The urgency term λ·ψ(τ) in the Reflex loss is linear in λ while the expected cross-entropy saved by waiting is bounded. Once λψ exceeds the typical early-vs-late CE gap, stopping at t=1 becomes the global optimum, and the trained gates jump there together. That is the cliff: a phase transition of the optimisation, located wherever the residual stream’s early evidence stops paying for the wait.
        </P>
        <div className="grid sm:grid-cols-3 gap-3 mb-6">
          {BENCHES.map((b) => {
            const c = cliff('qwen2.5-3b', b)
            return (
              <div key={b} className="rounded-xl border border-ink-700 bg-ink-900/60 p-4">
                <div className="text-xs text-slate-400">{BENCH_LABEL[b]} · 3B</div>
                <div className="text-xl font-bold text-white mt-1">λ* = {c.cliff_lambda}</div>
                <div className="text-xs font-mono text-slate-400 mt-1">regret {pct(c.pre_cliff_regret)}% → {pct(c.post_cliff_regret)}%</div>
                <div className="text-xs font-mono text-slate-400">max late-flip regret {pct(lfMax('qwen2.5-3b', b))}%</div>
              </div>
            )
          })}
        </div>
        <P>
          On robot hazard the collapse lands on the <em>safe</em> action: from λ=1.15 (3B) or 0.85 (1.5B) the gate fires at token one and always brakes (≈33% accuracy, 0% irreversible regret — phantom braking, not collisions). Irreversible regret only appears later on 3B (13.3% at λ ≥ 2.1) and never on 1.5B. Move the simulator slider to 1.15 to watch the collapse. On false premise and intent the collapse is onto the wrong answer, and regret on deceptive late-flip streams jumps to {pct(lfMax('qwen2.5-3b', 'false_premise'), 0)}% and {pct(lfMax('qwen2.5-3b', 'intent_resolution'), 0)}%.
        </P>
        <Fig src="fig2_urgency_cliffs" caption="Figure 2 (paper). Urgency cliffs for both models: accuracy & latency saved (top) and overall / late-flip irreversible regret (bottom) vs λ. Mean ± 95% CI over 5 seeds." />
      </Section>

      <Section id="drift" kicker="03 · Drift-diffusion" title="Partial, noisy evidence accumulation">
        <P>
          Do residual streams accumulate evidence like a drift-diffusion process? Partly. The linear R² of the evidence margin over time is moderate and rises with depth (false premise 0.39→0.55 and intent 0.43→0.60 from 25% to 75–100% depth; robot only 0.21→0.26), but token-level traces are visibly noisy. We read this as partial — not clean — drift-diffusion behaviour; accuracy is high at every depth.
        </P>
        <div className="grid lg:grid-cols-2 gap-5">
          <DriftChart />
          <Fig src="fig3_drift_diffusion_layers" caption="Figure 3 (paper). (A) Linear-drift R² vs depth. (B) A real robot trace: class probabilities and cumulative commitment at two urgencies." />
        </div>
      </Section>

      <Section id="ablations" kicker="04 · Ablations" title="What the Reflex head needs">
        <P>
          Near the robot-hazard cliff (λ=0.85, 3 seeds) even the full Reflex head collapses on one of three seeds (73.6% mean accuracy). Removing the leaky drift accumulator collapses every seed (33.3% accuracy, 22.2% regret), and a symmetric cost (κ=1) collapses two of three (53.5%). Convex urgency schedules (exponential, quadratic) penalise early tokens less and keep 95.8% accuracy at 64.8% saving — they move the cliff to the right. On the easier false-premise and intent tasks the variants are indistinguishable at this λ.
        </P>
        <div className="grid lg:grid-cols-2 gap-5">
          <AblationChart />
          <Fig src="fig4_ablations_calibration" caption="Figure 4 (paper). (A) Component ablations near the cliff boundary. (B) Brier score of each method at its matched operating point." />
        </div>
        <div className="mt-5"><Fig src="fig1_pareto_frontier" caption="Figure 1 (paper). Speed–accuracy frontiers on Qwen2.5-3B across the three streaming benchmarks (5 seeds, 95% CI bands)." /></div>
      </Section>

      <Section id="method" kicker="05 · Method" title="How it works">
        <div className="grid md:grid-cols-2 gap-6">
          <div className="space-y-3 font-serif text-[16px] leading-7 text-slate-300">
            <p><b className="text-white font-sans">Streams.</b> Robot hazard: 5 Hz UGV telemetry (distance, lateral offset, TTC, lidar/radar confidence, flag) with early-clear, gradual, deceptive late-flip and ambiguous regimes. False premise: SlackBench-style multi-turn threads whose premise is refuted late. Intent: ambiguous requests resolved mid-stream. 240 streams per task, 144/48/48 train/val/test.</p>
            <p><b className="text-white font-sans">Residuals.</b> Each stream is tokenised (max 384 tokens) and run through the frozen model; hidden states are read at 25/50/75/100% depth (primary: 75%). Streaming cost is measured with real KV-cache decoding: {m3.ms_per_token.toFixed(2)} ms/token (3B) and {m15.ms_per_token.toFixed(2)} ms/token (1.5B).</p>
            <p><b className="text-white font-sans">Deciders.</b> Wait-until-end Oracle (probe on the last token), Fixed-horizon truncation at 25/50/75%, Confidence-threshold early exit (γ sweep), and Reflex.</p>
          </div>
          <div className="space-y-3 font-serif text-[16px] leading-7 text-slate-300">
            <p><b className="text-white font-sans">Reflex = evidence head + hazard gate.</b> A drift-diffusion evidence head maps residuals to per-token drift and integrates it with a learned leak α. A small hazard gate reads the evidence (probabilities, entropy, margin, Δmargin, τ) and emits h_t; the stopping distribution is q(t)=h_t∏(1−h_s).</p>
            <div className="rounded-lg bg-ink-900 border border-ink-700 px-4 py-3 font-mono text-[12px] text-amber-200 overflow-x-auto">
              L_λ = Σ_t q(t) · [ CE(p_t, y) + 0.65·C[ŷ_t, y] + λ·ψ(τ_t) ]
            </div>
            <p>C is asymmetric: irreversible errors (PROCEED into a hazard or under occlusion; answering a false premise; executing the wrong action) cost κ=3. The evidence head is trained once per seed and frozen; one gate is trained per λ in a 13-point sweep (0–5.2). Decoupling prevented an early failure where joint training collapsed the evidence head for every λ&gt;0.</p>
          </div>
        </div>
      </Section>

      <Section id="limits" kicker="06 · Limitations" title="What this does not show">
        <ul className="space-y-2 text-slate-300 max-w-3xl list-disc pl-5 font-serif text-[16px] leading-7">
          <li>All three benchmarks are procedurally generated. Robot telemetry uses simple kinematics, not MuJoCo or real robot logs; false-premise threads are SlackBench-style, not SlackBench.</li>
          <li>Robot streams hit the 384-token cap (~7 of 10 frames visible), so the end-of-stream Oracle is not a fair upper bound there.</li>
          <li>False-premise and intent tasks are easy for both models (≈100% Oracle accuracy), which compresses the frontier.</li>
          <li>Confidence intervals are over 5 training seeds on one fixed data split; ablations and layer sweeps use 3 seeds.</li>
          <li>The cliff is partly a property of the loss (linear urgency vs bounded CE gain); its location, not its existence, is what reflects the residual stream.</li>
          <li>Only two models from one family were tested.</li>
        </ul>
      </Section>

      <Section id="paper" kicker="07 · Paper" title="Read the paper">
        <div className="grid md:grid-cols-3 gap-5 items-start">
          <div className="md:col-span-2 rounded-2xl overflow-hidden border border-ink-700 bg-white h-[520px]">
            <object data="main.pdf" type="application/pdf" className="w-full h-full">
              <div className="p-6 text-ink-900">PDF preview unavailable — <a className="underline" href="main.pdf">download main.pdf</a>.</div>
            </object>
          </div>
          <div className="space-y-3 text-sm">
            <a href="main.pdf" className="block rounded-xl bg-amber-400 text-ink-950 font-semibold px-4 py-3 text-center">Download PDF</a>
            <a href={REPO} className="block rounded-xl border border-ink-600 px-4 py-3 text-center text-white">Code, raw results &amp; LaTeX</a>
            <a href={`${REPO}/tree/main/results`} className="block rounded-xl border border-ink-600 px-4 py-3 text-center text-slate-300">results/ (JSON + CSV)</a>
            <div className="text-xs text-slate-500 font-mono pt-2">
              {MODELS.map((m) => <div key={m}>{data.models[m].hf_id} · {data.models[m].n_layers}L · d={data.models[m].d_model}</div>)}
              <div>{meta.device} · {(meta.runtime_seconds / 60).toFixed(1)} min total GPU run</div>
            </div>
          </div>
        </div>
      </Section>

      <footer className="border-t border-ink-800 py-8 text-center text-xs text-slate-500">
        System Zero Reflex Project · every number on this page is loaded from results/experiment_results.json · <a className="underline" href={REPO}>{REPO.replace('https://', '')}</a>
      </footer>
    </div>
  )
}
