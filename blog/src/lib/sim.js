// Kinematic replay of a real robot-hazard trajectory. Pre-commit motion follows the
// recorded telemetry frames; after the Reflex head commits (time from the real
// commit token), the chosen action is applied with simple braking physics.

export const CLASSES = ['PROCEED', 'BRAKE', 'ABSTAIN']
export const CLASS_COLORS = { PROCEED: '#56B4E9', BRAKE: '#E69F00', ABSTAIN: '#CC79A7' }
export const T_START = -0.4
export const T_END = 5.0
const CAR_HALF = 1.0
const OBS_HALF = 0.45
const LANE_HALF = 1.15
const ABSTAIN_CRAWL = 0.8
const ABSTAIN_DECEL = 2.5

function lerp(a, b, u) {
  return a + (b - a) * u
}

export function telemetryAt(frames, t) {
  const n = frames.length
  const dt = frames[1].t - frames[0].t
  if (t <= frames[0].t) {
    const f = frames[0]
    return { ego_z: f.ego_z + f.v_ego * (t - f.t), obs_z: f.obs_z, obs_x: f.obs_x, v: f.v_ego }
  }
  if (t <= frames[n - 1].t) {
    const i = Math.min(n - 2, Math.floor((t - frames[0].t) / dt))
    const a = frames[i], b = frames[i + 1]
    const u = (t - a.t) / (b.t - a.t)
    return { ego_z: lerp(a.ego_z, b.ego_z, u), obs_z: lerp(a.obs_z, b.obs_z, u), obs_x: lerp(a.obs_x, b.obs_x, u), v: a.v_ego }
  }
  const a = frames[n - 2], b = frames[n - 1]
  // Beyond the recorded stream the obstacle's motion decays (it settles where it is).
  const s = t - b.t
  const tau = 0.4
  const settle = tau * (1 - Math.exp(-s / tau))
  const vz = (b.obs_z - a.obs_z) / dt
  const vx = Math.abs(b.obs_x) < 0.3 ? 0 : (b.obs_x - a.obs_x) / dt
  return { ego_z: b.ego_z + b.v_ego * s, obs_z: b.obs_z + vz * settle, obs_x: b.obs_x + vx * settle, v: b.v_ego }
}

function hits(ego_z, obs_z, obs_x) {
  return Math.abs(obs_x) < LANE_HALF && ego_z + CAR_HALF >= obs_z - OBS_HALF && ego_z - CAR_HALF <= obs_z + OBS_HALF
}

export function simulate(traj, trace, dt = 1 / 120) {
  const frames = traj.frames
  const tc = trace.commit_time
  const action = trace.pred_name
  const decel = (v) => (v * v) / (2 * traj.stopping_dist)
  const states = []
  let ego_z = null, v = null, a_brake = 0, collided = false, collideT = null
  for (let t = T_START; t <= T_END + 1e-9; t += dt) {
    const tel = telemetryAt(frames, t)
    if (t < tc) {
      ego_z = tel.ego_z
      v = tel.v
    } else {
      if (a_brake === 0 && action === 'BRAKE') a_brake = decel(v)
      if (!collided) {
        if (action === 'BRAKE') v = Math.max(0, v - a_brake * dt)
        else if (action === 'ABSTAIN') v = Math.max(ABSTAIN_CRAWL, v - ABSTAIN_DECEL * dt)
        ego_z += v * dt
      }
    }
    if (!collided && hits(ego_z, tel.obs_z, tel.obs_x)) {
      collided = true
      collideT = t
      v = 0
    }
    states.push({ t, ego_z, v, obs_z: tel.obs_z, obs_x: tel.obs_x, committed: t >= tc, collided })
  }
  // Counterfactual: no reflex at all (keep cruising) -> time of first impact, if any.
  let impactT = null
  for (let t = T_START; t <= T_END + 1e-9; t += dt) {
    const tel = telemetryAt(frames, t)
    if (hits(tel.ego_z, tel.obs_z, tel.obs_x)) {
      impactT = t
      break
    }
  }
  const truth = traj.label_name
  let outcome
  if (collided) outcome = 'COLLISION'
  else if (action === truth) outcome = { BRAKE: 'SAFE STOP', ABSTAIN: 'HANDOVER', PROCEED: 'CLEAR PASS' }[action]
  else if (action === 'BRAKE') outcome = truth === 'PROCEED' ? 'PHANTOM BRAKE' : 'OVER-BRAKE'
  else if (action === 'ABSTAIN') outcome = 'NEEDLESS HANDOVER'
  else outcome = 'UNSAFE PROCEED'
  return { states, dt, tc, impactT, collideT, outcome, msBeforeImpact: impactT !== null ? Math.round((impactT - tc) * 1000) : null }
}

export function stateAt(sim, t) {
  const i = Math.max(0, Math.min(sim.states.length - 1, Math.round((t - T_START) / sim.dt)))
  return sim.states[i]
}

// Evidence readout at stream time t (piecewise-constant between the 24 probe samples).
export function evidenceAt(traj, trace, t) {
  const times = traj.sample_time
  let i = 0
  while (i + 1 < times.length && times[i + 1] <= t) i++
  if (t < times[0]) i = 0
  return { probs: trace.probs[i], cum: trace.cum_commit[i], hazard: trace.hazard[i], idx: i, token: traj.sample_tokens[i] }
}

// Barycentric -> 3D simplex point (equilateral triangle in xz, height = commitment mass).
export const SIMPLEX_VERTS = [
  [-1.6, 0, 1.0], // PROCEED
  [1.6, 0, 1.0], // BRAKE
  [0, 0, -1.77], // ABSTAIN
]
export function simplexPoint(p, h) {
  const x = p[0] * SIMPLEX_VERTS[0][0] + p[1] * SIMPLEX_VERTS[1][0] + p[2] * SIMPLEX_VERTS[2][0]
  const z = p[0] * SIMPLEX_VERTS[0][2] + p[1] * SIMPLEX_VERTS[1][2] + p[2] * SIMPLEX_VERTS[2][2]
  return [x, h * 2.4, z]
}
