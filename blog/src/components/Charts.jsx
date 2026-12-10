import { useMemo, useState } from 'react'
import {
  ResponsiveContainer, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend,
  ScatterChart, Scatter, ZAxis, ReferenceLine, BarChart, Bar, ErrorBar, ComposedChart, Area,
} from 'recharts'
import data, { MODELS, BENCHES, BENCH_LABEL, MODEL_LABEL, BASELINE_LABEL, bench, sortedKeys, safePoint, pct } from '../lib/data.js'

const C = { reflex: '#E69F00', conf: '#56B4E9', oracle: '#f8fafc', fixed: '#94a3b8', regret: '#D55E00', lf: '#CC79A7', acc: '#009E73' }
const axis = { stroke: '#64748b', fontSize: 11, tickLine: false }
const grid = <CartesianGrid stroke="#1c2536" strokeDasharray="3 3" />
const tip = { contentStyle: { background: '#0b0f16', border: '1px solid #2a3548', borderRadius: 8, fontSize: 12 }, labelStyle: { color: '#cbd5e1' } }

function Tabs({ options, value, onChange, labels }) {
  return (
    <div className="inline-flex rounded-lg border border-ink-600 p-0.5 bg-ink-950">
      {options.map((o) => (
        <button key={o} onClick={() => onChange(o)} className={`px-2.5 py-1 text-xs rounded-md transition ${value === o ? 'bg-white text-ink-950 font-semibold' : 'text-slate-400 hover:text-white'}`}>
          {labels ? labels[o] : o}
        </button>
      ))}
    </div>
  )
}

export function Card({ title, subtitle, controls, children }) {
  return (
    <div className="rounded-2xl border border-ink-700 bg-ink-900/70 p-4 sm:p-5">
      <div className="flex flex-wrap items-start justify-between gap-3 mb-3">
        <div>
          <h3 className="text-white font-semibold">{title}</h3>
          {subtitle && <p className="text-xs text-slate-400 mt-0.5 max-w-xl">{subtitle}</p>}
        </div>
        <div className="flex flex-wrap gap-2">{controls}</div>
      </div>
      {children}
    </div>
  )
}

export function ParetoChart() {
  const [m, setM] = useState(MODELS[0])
  const [b, setB] = useState(BENCHES[0])
  const { reflex, conf, base } = useMemo(() => {
    const d = bench(m, b)
    const reflex = sortedKeys(d.reflex_sweep).map((l) => ({ x: +d.reflex_sweep[l].latency_saving_pct.mean.toFixed(2), y: +pct(d.reflex_sweep[l].accuracy.mean), r: +pct(d.reflex_sweep[l].regret_rate.mean), p: `λ=${l}` })).sort((a, c) => a.x - c.x)
    const conf = sortedKeys(d.conf_exit_sweep).map((g) => ({ x: +d.conf_exit_sweep[g].latency_saving_pct.mean.toFixed(2), y: +pct(d.conf_exit_sweep[g].accuracy.mean), r: +pct(d.conf_exit_sweep[g].regret_rate.mean), p: `γ=${g}` })).sort((a, c) => a.x - c.x)
    const base = Object.entries(d.baselines).map(([k, v]) => ({ x: +v.latency_saving_pct.mean.toFixed(2), y: +pct(v.accuracy.mean), r: +pct(v.regret_rate.mean), p: BASELINE_LABEL[k] }))
    return { reflex, conf, base }
  }, [m, b])
  return (
    <Card
      title="Speed–accuracy frontier"
      subtitle="Mean over 5 seeds on the 48-stream test split. Hover a point for its urgency λ / confidence γ and irreversible-regret rate."
      controls={<><Tabs options={MODELS} value={m} onChange={setM} labels={MODEL_LABEL} /><Tabs options={BENCHES} value={b} onChange={setB} labels={BENCH_LABEL} /></>}
    >
      <div className="h-80">
        <ResponsiveContainer>
          <ScatterChart margin={{ top: 10, right: 20, bottom: 20, left: 0 }}>
            {grid}
            <XAxis type="number" dataKey="x" name="Latency saved" unit="%" domain={[0, 100]} {...axis} label={{ value: 'tokens not read before commit (%)', position: 'insideBottom', offset: -10, fill: '#64748b', fontSize: 11 }} />
            <YAxis type="number" dataKey="y" name="Accuracy" unit="%" domain={[0, 100]} {...axis} />
            <ZAxis range={[60, 60]} />
            <Tooltip {...tip} cursor={{ strokeDasharray: '3 3' }} formatter={(v, n) => [v, n]} content={({ payload }) => payload && payload[0] ? (
              <div className="bg-ink-950 border border-ink-600 rounded-lg px-3 py-2 text-xs font-mono">
                <div className="text-white">{payload[0].payload.p}</div>
                <div>saved {payload[0].payload.x.toFixed(1)}% · acc {payload[0].payload.y}% · regret {payload[0].payload.r}%</div>
              </div>) : null} />
            <Legend wrapperStyle={{ fontSize: 12 }} verticalAlign="top" />
            <Scatter name="Reflex (λ sweep)" data={reflex} fill={C.reflex} line={{ stroke: C.reflex, strokeWidth: 2 }} />
            <Scatter name="Confidence exit (γ sweep)" data={conf} fill={C.conf} line={{ stroke: C.conf, strokeWidth: 2, strokeDasharray: '5 4' }} shape="diamond" />
            <Scatter name="Oracle / fixed horizons" data={base} fill={C.fixed} shape="square" />
          </ScatterChart>
        </ResponsiveContainer>
      </div>
    </Card>
  )
}

export function CliffChart() {
  const [m, setM] = useState(MODELS[0])
  const [b, setB] = useState('false_premise')
  const d = bench(m, b)
  const rows = sortedKeys(d.reflex_sweep).map((l) => {
    const s = d.reflex_sweep[l]
    return {
      lam: l,
      regret: +pct(s.regret_rate.mean), regretErr: +pct(s.regret_rate.ci95),
      lf: +pct(s.late_flip_regret_rate.mean),
      acc: +pct(s.accuracy.mean), accErr: +pct(s.accuracy.ci95),
      saved: +s.latency_saving_pct.mean.toFixed(1),
    }
  })
  const cliff = d.cliff_analysis.cliff_lambda
  return (
    <Card
      title="The urgency cliff"
      subtitle={`Irreversible regret (and regret on late-flip streams) vs urgency λ, ±95% CI over 5 seeds. Piecewise-linear breakpoint λ* = ${cliff}.`}
      controls={<><Tabs options={MODELS} value={m} onChange={setM} labels={MODEL_LABEL} /><Tabs options={BENCHES} value={b} onChange={setB} labels={BENCH_LABEL} /></>}
    >
      <div className="h-80">
        <ResponsiveContainer>
          <ComposedChart data={rows} margin={{ top: 10, right: 20, bottom: 20, left: 0 }}>
            {grid}
            <XAxis dataKey="lam" {...axis} label={{ value: 'urgency λ', position: 'insideBottom', offset: -10, fill: '#64748b', fontSize: 11 }} />
            <YAxis unit="%" domain={[0, 100]} {...axis} />
            <Tooltip {...tip} />
            <Legend wrapperStyle={{ fontSize: 12 }} verticalAlign="top" />
            <ReferenceLine x={String(cliff)} stroke="#f8fafc" strokeDasharray="4 4" label={{ value: `λ* = ${cliff}`, fill: '#f8fafc', fontSize: 11, position: 'insideTopRight' }} />
            <Area type="monotone" dataKey="saved" name="latency saved %" fill="#E69F00" fillOpacity={0.08} stroke="#E69F00" strokeOpacity={0.4} />
            <Line type="monotone" dataKey="acc" name="accuracy %" stroke={C.acc} strokeWidth={2} dot={{ r: 3 }}>
              <ErrorBar dataKey="accErr" stroke={C.acc} width={4} />
            </Line>
            <Line type="monotone" dataKey="regret" name="irreversible regret %" stroke={C.regret} strokeWidth={2.5} dot={{ r: 3 }}>
              <ErrorBar dataKey="regretErr" stroke={C.regret} width={4} />
            </Line>
            <Line type="monotone" dataKey="lf" name="late-flip regret %" stroke={C.lf} strokeWidth={2} strokeDasharray="5 3" dot={{ r: 3 }} />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </Card>
  )
}

export function DriftChart() {
  const d = data.models['qwen2.5-3b'].benchmarks
  const fracs = sortedKeys(d.robot_hazard.layer_ablation)
  const rows = fracs.map((f) => {
    const r = { depth: `${Math.round(+f * 100)}%` }
    BENCHES.forEach((b) => {
      const dd = d[b].layer_ablation[f].drift_diffusion
      r[b] = +dd.mean_full_r2.mean.toFixed(3)
      r[b + '_e'] = +dd.mean_full_r2.ci95.toFixed(3)
    })
    return r
  })
  const cols = { robot_hazard: '#E69F00', false_premise: '#56B4E9', intent_resolution: '#CC79A7' }
  return (
    <Card title="Is the evidence a linear drift?" subtitle="R² of a linear fit to the evidence margin z_t[y] − max z_t[c≠y] over normalised time, by residual depth (Qwen2.5-3B, 3 seeds, ±95% CI).">
      <div className="h-72">
        <ResponsiveContainer>
          <LineChart data={rows} margin={{ top: 10, right: 20, bottom: 20, left: 0 }}>
            {grid}
            <XAxis dataKey="depth" {...axis} label={{ value: 'residual depth', position: 'insideBottom', offset: -10, fill: '#64748b', fontSize: 11 }} />
            <YAxis domain={[0, 1]} {...axis} />
            <Tooltip {...tip} />
            <Legend wrapperStyle={{ fontSize: 12 }} verticalAlign="top" />
            {BENCHES.map((b) => (
              <Line key={b} dataKey={b} name={BENCH_LABEL[b]} stroke={cols[b]} strokeWidth={2.5} dot={{ r: 4 }}>
                <ErrorBar dataKey={b + '_e'} stroke={cols[b]} width={4} />
              </Line>
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </Card>
  )
}

const ABL_LABEL = { full_reflex: 'Full Reflex', no_drift_accumulator: '− drift accumulator', symmetric_cost_k1: 'Symmetric cost (κ=1)', exp_hazard_schedule: 'Exponential urgency', quad_hazard_schedule: 'Quadratic urgency' }
export function AblationChart() {
  const [b, setB] = useState('robot_hazard')
  const ab = data.models['qwen2.5-3b'].benchmarks[b].component_ablations
  const rows = Object.entries(ab).map(([k, v]) => ({
    name: ABL_LABEL[k] || k,
    acc: +pct(v.accuracy.mean), accE: +pct(v.accuracy.ci95),
    regret: +pct(v.regret_rate.mean), regretE: +pct(v.regret_rate.ci95),
    saved: +v.latency_saving_pct.mean.toFixed(1),
  }))
  return (
    <Card title="Component ablations" subtitle="Qwen2.5-3B, 3 seeds, fixed λ near the cliff boundary (see paper Table 3). Error bars are 95% CIs — wide where one seed collapses." controls={<Tabs options={BENCHES} value={b} onChange={setB} labels={BENCH_LABEL} />}>
      <div className="h-80">
        <ResponsiveContainer>
          <BarChart data={rows} margin={{ top: 10, right: 10, bottom: 40, left: 0 }}>
            {grid}
            <XAxis dataKey="name" {...axis} interval={0} angle={-15} textAnchor="end" height={50} />
            <YAxis unit="%" domain={[0, 100]} allowDataOverflow {...axis} />
            <Tooltip {...tip} />
            <Legend wrapperStyle={{ fontSize: 12 }} verticalAlign="top" />
            <Bar dataKey="acc" name="accuracy %" fill={C.acc}><ErrorBar dataKey="accE" stroke="#e2e8f0" width={3} /></Bar>
            <Bar dataKey="regret" name="regret %" fill={C.regret}><ErrorBar dataKey="regretE" stroke="#e2e8f0" width={3} /></Bar>
            <Bar dataKey="saved" name="latency saved %" fill={C.reflex} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </Card>
  )
}

export function ResultsTable() {
  const rows = useMemo(() => {
    const out = []
    for (const m of MODELS) for (const b of BENCHES) {
      const d = bench(m, b)
      const push = (method, v, extra = '') => out.push({
        model: MODEL_LABEL[m], bench: BENCH_LABEL[b], method: method + extra,
        acc: v.accuracy.mean * 100, accE: v.accuracy.ci95 * 100,
        regret: v.regret_rate.mean * 100, saved: v.latency_saving_pct.mean,
        ms: v.mean_commit_ms.mean, brier: v.brier_score.mean,
      })
      push('Oracle (end)', d.baselines.oracle_end)
      push('Fixed-50%', d.baselines.fixed_50)
      const mc = d.matched_50pct_comparison
      push('Conf-Exit', mc.conf_metrics, ` γ=${mc.conf_threshold}`)
      push('Reflex', mc.reflex_metrics, ` λ=${mc.reflex_lambda}`)
      const sp = safePoint(m, b)
      push('Reflex safe-max', sp.m, ` λ=${sp.lam}`)
    }
    return out
  }, [])
  const [key, setKey] = useState('saved')
  const [dir, setDir] = useState(-1)
  const [filter, setFilter] = useState('All')
  const cols = [['model', 'Model'], ['bench', 'Benchmark'], ['method', 'Method'], ['acc', 'Acc %'], ['regret', 'Regret %'], ['saved', 'Saved %'], ['ms', 'Commit ms'], ['brier', 'Brier']]
  const shown = rows.filter((r) => filter === 'All' || r.bench === filter).sort((a, b) => (typeof a[key] === 'string' ? a[key].localeCompare(b[key]) : a[key] - b[key]) * dir)
  return (
    <Card title="All results" subtitle="Click a column to sort. ‘Reflex safe-max’ = largest-saving λ with ≥95% accuracy; Conf-Exit/Reflex rows are the sweep points closest to 50% saving." controls={<Tabs options={['All', ...BENCHES.map((b) => BENCH_LABEL[b])]} value={filter} onChange={setFilter} />}>
      <div className="overflow-x-auto">
        <table className="w-full text-xs font-mono">
          <thead>
            <tr className="text-slate-400 border-b border-ink-600">
              {cols.map(([k, l]) => (
                <th key={k} onClick={() => { if (k === key) setDir(-dir); else { setKey(k); setDir(-1) } }} className="text-left py-2 px-2 cursor-pointer select-none hover:text-white whitespace-nowrap">
                  {l}{key === k ? (dir < 0 ? ' ↓' : ' ↑') : ''}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {shown.map((r, i) => (
              <tr key={i} className={`border-b border-ink-800 ${r.method.startsWith('Reflex') ? 'text-amber-200' : 'text-slate-300'}`}>
                <td className="py-1.5 px-2 whitespace-nowrap">{r.model}</td>
                <td className="px-2 whitespace-nowrap">{r.bench}</td>
                <td className="px-2 whitespace-nowrap">{r.method}</td>
                <td className="px-2">{r.acc.toFixed(1)}<span className="text-slate-500">±{r.accE.toFixed(1)}</span></td>
                <td className={`px-2 ${r.regret > 5 ? 'text-danger' : ''}`}>{r.regret.toFixed(1)}</td>
                <td className="px-2">{r.saved.toFixed(1)}</td>
                <td className="px-2">{r.ms.toFixed(0)}</td>
                <td className="px-2">{r.brier.toFixed(3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  )
}
