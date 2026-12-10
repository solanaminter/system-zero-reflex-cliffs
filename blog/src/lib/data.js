import data from '../data/experimentData.json'

export default data
export const MODELS = Object.keys(data.models)
export const BENCHES = ['robot_hazard', 'false_premise', 'intent_resolution']
export const BENCH_LABEL = { robot_hazard: 'Robot Hazard', false_premise: 'False Premise', intent_resolution: 'Intent Resolution' }
export const MODEL_LABEL = { 'qwen2.5-3b': 'Qwen2.5-3B', 'qwen2.5-1.5b': 'Qwen2.5-1.5B' }
export const BASELINE_LABEL = { oracle_end: 'Wait-until-end Oracle', fixed_25: 'Fixed-25%', fixed_50: 'Fixed-50%', fixed_75: 'Fixed-75%' }

export const bench = (m, b) => data.models[m].benchmarks[b]
export const sortedKeys = (o) => Object.keys(o).sort((a, b) => +a - +b)

// Same rule as src/make_tables.py: largest-saving sweep point with >= 95% accuracy.
export function safePoint(m, b) {
  const sw = bench(m, b).reflex_sweep
  const ok = sortedKeys(sw).filter((l) => sw[l].accuracy.mean >= 0.95)
  const lam = ok.length ? ok.reduce((a, l) => (sw[l].latency_saving_pct.mean > sw[a].latency_saving_pct.mean ? l : a)) : sortedKeys(sw)[0]
  return { lam, m: sw[lam] }
}

export const pct = (x, d = 1) => (x * 100).toFixed(d)
