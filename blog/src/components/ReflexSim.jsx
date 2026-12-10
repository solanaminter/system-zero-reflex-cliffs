import { useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import data from '../data/experimentData.json'
import {
  CLASSES, CLASS_COLORS, T_START, T_END, SIMPLEX_VERTS,
  simulate, stateAt, evidenceAt, simplexPoint, telemetryAt,
} from '../lib/sim.js'

const TRAJS = data.trajectories
const LAMBDAS = Object.keys(TRAJS[0].lambda_traces).sort((a, b) => +a - +b)
const OUTCOME_COLOR = {
  'SAFE STOP': '#009E73', 'CLEAR PASS': '#009E73', HANDOVER: '#009E73',
  'PHANTOM BRAKE': '#F0E442', 'OVER-BRAKE': '#F0E442', 'NEEDLESS HANDOVER': '#F0E442',
  'UNSAFE PROCEED': '#D55E00', COLLISION: '#D55E00',
}

function textSprite(text, color = '#e5e7eb', size = 64, scale = 1) {
  const c = document.createElement('canvas')
  const ctx = c.getContext('2d')
  ctx.font = `600 ${size}px Inter, system-ui, sans-serif`
  const w = Math.ceil(ctx.measureText(text).width) + 24
  c.width = w
  c.height = size + 24
  ctx.font = `600 ${size}px Inter, system-ui, sans-serif`
  ctx.fillStyle = color
  ctx.textBaseline = 'middle'
  ctx.fillText(text, 12, c.height / 2)
  const tex = new THREE.CanvasTexture(c)
  tex.colorSpace = THREE.SRGBColorSpace
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false }))
  s.scale.set((w / c.height) * 0.5 * scale, 0.5 * scale, 1)
  return s
}

function makeRenderer(canvas) {
  const r = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false, powerPreference: 'high-performance' })
  r.setPixelRatio(Math.min(window.devicePixelRatio, 2))
  r.outputColorSpace = THREE.SRGBColorSpace
  r.toneMapping = THREE.ACESFilmicToneMapping
  r.shadowMap.enabled = true
  r.shadowMap.type = THREE.PCFSoftShadowMap
  return r
}

function buildVehicle(ghost = false) {
  const g = new THREE.Group()
  const mat = ghost
    ? new THREE.MeshBasicMaterial({ color: '#94a3b8', wireframe: true, transparent: true, opacity: 0.35 })
    : new THREE.MeshStandardMaterial({ color: '#d1d5db', metalness: 0.6, roughness: 0.35 })
  const body = new THREE.Mesh(new THREE.BoxGeometry(1.25, 0.42, 2.0), mat)
  body.position.y = 0.42
  body.castShadow = !ghost
  g.add(body)
  const cab = new THREE.Mesh(
    new THREE.BoxGeometry(0.95, 0.32, 0.9),
    ghost ? mat : new THREE.MeshStandardMaterial({ color: '#111827', metalness: 0.2, roughness: 0.1 }),
  )
  cab.position.set(0, 0.78, -0.15)
  g.add(cab)
  const lidar = new THREE.Mesh(
    new THREE.CylinderGeometry(0.13, 0.13, 0.14, 20),
    ghost ? mat : new THREE.MeshStandardMaterial({ color: '#22d3ee', emissive: '#0891b2', emissiveIntensity: 1.5 }),
  )
  lidar.position.set(0, 1.0, -0.15)
  g.add(lidar)
  const wheelGeo = new THREE.CylinderGeometry(0.24, 0.24, 0.18, 20)
  wheelGeo.rotateZ(Math.PI / 2)
  const wheelMat = ghost ? mat : new THREE.MeshStandardMaterial({ color: '#0f172a', roughness: 0.9 })
  const wheels = []
  for (const [x, z] of [[-0.68, 0.65], [0.68, 0.65], [-0.68, -0.65], [0.68, -0.65]]) {
    const w = new THREE.Mesh(wheelGeo, wheelMat)
    w.position.set(x, 0.24, z)
    g.add(w)
    wheels.push(w)
  }
  let brakeLights = null, beam = null
  if (!ghost) {
    const blMat = new THREE.MeshStandardMaterial({ color: '#7f1d1d', emissive: '#ef4444', emissiveIntensity: 0.2 })
    brakeLights = blMat
    for (const x of [-0.45, 0.45]) {
      const bl = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.1, 0.04), blMat)
      bl.position.set(x, 0.5, -1.01)
      g.add(bl)
    }
    for (const x of [-0.45, 0.45]) {
      const hl = new THREE.Mesh(
        new THREE.BoxGeometry(0.26, 0.1, 0.04),
        new THREE.MeshStandardMaterial({ color: '#fff', emissive: '#e0f2fe', emissiveIntensity: 2 }),
      )
      hl.position.set(x, 0.5, 1.01)
      g.add(hl)
    }
    // Sensor fan, tinted by the Reflex head's current leading hypothesis.
    const fanGeo = new THREE.CircleGeometry(7, 40, Math.PI / 2 - 0.32, 0.64)
    fanGeo.rotateX(-Math.PI / 2)
    beam = new THREE.Mesh(fanGeo, new THREE.MeshBasicMaterial({ color: '#56B4E9', transparent: true, opacity: 0.12, side: THREE.DoubleSide, depthWrite: false }))
    beam.rotation.y = Math.PI
    beam.position.set(0, 0.05, 1.0)
    g.add(beam)
  }
  return { group: g, wheels, brakeLights, beam }
}

export default function ReflexSim() {
  const roadRef = useRef(null)
  const simplexRef = useRef(null)
  const [trajIdx, setTrajIdx] = useState(0)
  const [lamIdx, setLamIdx] = useState(LAMBDAS.indexOf('0.6'))
  const [playing, setPlaying] = useState(true)
  const [speed, setSpeed] = useState(0.5)
  const [showGhost, setShowGhost] = useState(true)
  const [hud, setHud] = useState(null)

  const traj = TRAJS[trajIdx]
  const lam = LAMBDAS[lamIdx]
  const trace = traj.lambda_traces[lam]
  const sim = useMemo(() => simulate(traj, trace), [traj, trace])

  const live = useRef({})
  live.current.traj = traj
  live.current.trace = trace
  live.current.sim = sim
  live.current.playing = playing
  live.current.speed = speed
  live.current.showGhost = showGhost
  if (live.current.t === undefined) live.current.t = T_START

  // restart replay on scenario change
  useEffect(() => {
    live.current.t = T_START
    live.current.rebuildPath?.()
    live.current.rebuildObstacle?.()
  }, [trajIdx, lamIdx])

  useEffect(() => {
    const L = live.current
    const roadCanvas = roadRef.current
    const simCanvas = simplexRef.current
    const r1 = makeRenderer(roadCanvas)
    const r2 = makeRenderer(simCanvas)

    // ---------- Road / physics scene ----------
    const s1 = new THREE.Scene()
    s1.background = new THREE.Color('#07090d')
    s1.fog = new THREE.Fog('#07090d', 18, 55)
    const cam1 = new THREE.PerspectiveCamera(42, 1, 0.1, 200)
    cam1.position.set(-7.5, 6.2, -6.5)
    const ctl1 = new OrbitControls(cam1, roadCanvas)
    ctl1.enableDamping = true
    ctl1.enableZoom = false
    ctl1.maxPolarAngle = Math.PI * 0.48
    ctl1.minDistance = 4
    ctl1.maxDistance = 40
    s1.add(new THREE.HemisphereLight('#bcd3ff', '#0b0f16', 0.55))
    const sun = new THREE.DirectionalLight('#ffffff', 1.6)
    sun.position.set(-6, 12, 4)
    sun.castShadow = true
    sun.shadow.mapSize.set(2048, 2048)
    Object.assign(sun.shadow.camera, { left: -15, right: 15, top: 15, bottom: -15 })
    s1.add(sun)
    s1.add(sun.target)

    const ground = new THREE.Mesh(new THREE.PlaneGeometry(80, 120), new THREE.MeshStandardMaterial({ color: '#0b0f16', roughness: 1 }))
    ground.rotation.x = -Math.PI / 2
    ground.position.z = 20
    ground.receiveShadow = true
    s1.add(ground)
    const road = new THREE.Mesh(new THREE.PlaneGeometry(2.3, 120), new THREE.MeshStandardMaterial({ color: '#151c28', roughness: 0.85 }))
    road.rotation.x = -Math.PI / 2
    road.position.set(0, 0.005, 20)
    road.receiveShadow = true
    s1.add(road)
    const grid = new THREE.GridHelper(80, 80, '#1c2536', '#121826')
    grid.position.set(0, 0.002, 20)
    s1.add(grid)
    for (const x of [-1.15, 1.15]) {
      const edge = new THREE.Mesh(new THREE.PlaneGeometry(0.05, 120), new THREE.MeshBasicMaterial({ color: '#56B4E9', transparent: true, opacity: 0.55 }))
      edge.rotation.x = -Math.PI / 2
      edge.position.set(x, 0.01, 20)
      s1.add(edge)
    }
    for (let z = -30; z < 80; z += 2) {
      const dash = new THREE.Mesh(new THREE.PlaneGeometry(0.06, 0.9), new THREE.MeshBasicMaterial({ color: '#334155' }))
      dash.rotation.x = -Math.PI / 2
      dash.position.set(0, 0.011, z)
      s1.add(dash)
    }

    const ego = buildVehicle(false)
    s1.add(ego.group)
    const ghost = buildVehicle(true)
    s1.add(ghost.group)

    const obsGroup = new THREE.Group()
    const obsMat = new THREE.MeshStandardMaterial({ color: '#D55E00', emissive: '#D55E00', emissiveIntensity: 0.6, roughness: 0.4 })
    const obsBody = new THREE.Mesh(new THREE.CapsuleGeometry(0.32, 0.9, 6, 16), obsMat)
    obsBody.position.y = 0.78
    obsBody.castShadow = true
    obsGroup.add(obsBody)
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.55, 0.7, 40), new THREE.MeshBasicMaterial({ color: '#D55E00', transparent: true, opacity: 0.5, side: THREE.DoubleSide }))
    ring.rotation.x = -Math.PI / 2
    ring.position.y = 0.02
    obsGroup.add(ring)
    let obsLabel = null
    s1.add(obsGroup)

    // obstacle future path (recorded telemetry)
    let obsPath = null
    L.rebuildObstacle = () => {
      const tr = L.traj
      if (obsLabel) obsGroup.remove(obsLabel)
      obsLabel = textSprite(tr.obstacle.replace(/_/g, ' '), '#fdba74', 48, 0.9)
      obsLabel.position.y = 1.85
      obsGroup.add(obsLabel)
      if (obsPath) s1.remove(obsPath)
      const pts = []
      for (let t = 0; t <= T_END; t += 0.05) {
        const tel = telemetryAt(tr.frames, t)
        pts.push(new THREE.Vector3(tel.obs_x, 0.03, tel.obs_z))
      }
      obsPath = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineDashedMaterial({ color: '#fb923c', dashSize: 0.15, gapSize: 0.1 }))
      obsPath.computeLineDistances()
      s1.add(obsPath)
    }
    L.rebuildObstacle()

    const stopZone = new THREE.Mesh(new THREE.PlaneGeometry(1.4, 1), new THREE.MeshBasicMaterial({ color: '#E69F00', transparent: true, opacity: 0.22, depthWrite: false }))
    stopZone.rotation.x = -Math.PI / 2
    stopZone.position.y = 0.02
    s1.add(stopZone)

    const flash = new THREE.Mesh(new THREE.SphereGeometry(1, 24, 16), new THREE.MeshBasicMaterial({ color: '#D55E00', transparent: true, opacity: 0 }))
    s1.add(flash)

    const trailN = 400
    const trailGeo = new THREE.BufferGeometry()
    trailGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(trailN * 3), 3))
    const trail = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({ color: '#56B4E9', transparent: true, opacity: 0.7 }))
    s1.add(trail)

    // ---------- Evidence simplex scene ----------
    const s2 = new THREE.Scene()
    s2.background = new THREE.Color('#07090d')
    const cam2 = new THREE.PerspectiveCamera(40, 1, 0.1, 100)
    cam2.position.set(5.4, 5.2, 7.6)
    const ctl2 = new OrbitControls(cam2, simCanvas)
    ctl2.enableDamping = true
    ctl2.enableZoom = false
    ctl2.target.set(0, 1.0, 0)
    ctl2.autoRotate = true
    ctl2.autoRotateSpeed = 0.6
    s2.add(new THREE.AmbientLight('#ffffff', 0.7))
    const pl = new THREE.PointLight('#ffffff', 30)
    pl.position.set(3, 6, 4)
    s2.add(pl)

    const V = SIMPLEX_VERTS.map((v) => new THREE.Vector3(...v))
    const H = 2.4
    const baseGeo = new THREE.BufferGeometry().setFromPoints(V)
    baseGeo.setIndex([0, 1, 2])
    baseGeo.computeVertexNormals()
    const colorsBase = new Float32Array(9)
    CLASSES.forEach((c, i) => new THREE.Color(CLASS_COLORS[c]).toArray(colorsBase, i * 3))
    baseGeo.setAttribute('color', new THREE.BufferAttribute(colorsBase, 3))
    s2.add(new THREE.Mesh(baseGeo, new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.16, side: THREE.DoubleSide, depthWrite: false })))
    const edgesMat = new THREE.LineBasicMaterial({ color: '#475569' })
    s2.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(V), edgesMat))
    s2.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(V.map((v) => v.clone().setY(H))), new THREE.LineBasicMaterial({ color: '#1e293b' })))
    V.forEach((v) => s2.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([v, v.clone().setY(H)]), new THREE.LineBasicMaterial({ color: '#1e293b' }))))
    const thrGeo = new THREE.BufferGeometry().setFromPoints(V.map((v) => v.clone().setY(H * 0.5)))
    thrGeo.setIndex([0, 1, 2])
    s2.add(new THREE.Mesh(thrGeo, new THREE.MeshBasicMaterial({ color: '#f8fafc', transparent: true, opacity: 0.06, side: THREE.DoubleSide, depthWrite: false })))
    s2.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(V.map((v) => v.clone().setY(H * 0.5))), new THREE.LineDashedMaterial({ color: '#94a3b8', dashSize: 0.1, gapSize: 0.08 })).translateY(0))
    const thrLabel = textSprite('commit at Σq = 0.5', '#94a3b8', 40, 0.5)
    thrLabel.position.set(-2.0, H * 0.5 + 0.15, 1.15)
    s2.add(thrLabel)
    CLASSES.forEach((c, i) => {
      const m = new THREE.Mesh(new THREE.SphereGeometry(0.11, 24, 16), new THREE.MeshBasicMaterial({ color: CLASS_COLORS[c] }))
      m.position.copy(V[i])
      s2.add(m)
      const lab = textSprite(c, CLASS_COLORS[c], 56, 0.7)
      lab.position.copy(V[i]).multiplyScalar(1.22).setY(-0.25)
      s2.add(lab)
    })
    const axisLab = textSprite('↑ cumulative commitment Σq', '#64748b', 40, 0.55)
    axisLab.position.set(0, H + 0.3, 0)
    s2.add(axisLab)

    let pathLine = null, pathPts = []
    const marker = new THREE.Mesh(new THREE.SphereGeometry(0.13, 24, 16), new THREE.MeshBasicMaterial({ color: '#ffffff' }))
    const halo = new THREE.Mesh(new THREE.SphereGeometry(0.26, 24, 16), new THREE.MeshBasicMaterial({ color: '#ffffff', transparent: true, opacity: 0.2 }))
    marker.add(halo)
    s2.add(marker)
    const dropGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()])
    const drop = new THREE.Line(dropGeo, new THREE.LineDashedMaterial({ color: '#cbd5e1', dashSize: 0.06, gapSize: 0.05 }))
    s2.add(drop)
    const commitStar = new THREE.Mesh(new THREE.OctahedronGeometry(0.2), new THREE.MeshBasicMaterial({ color: '#ffffff' }))
    s2.add(commitStar)

    L.rebuildPath = () => {
      if (pathLine) s2.remove(pathLine)
      const tr = L.trace
      pathPts = tr.probs.map((p, i) => new THREE.Vector3(...simplexPoint(p, tr.cum_commit[i])))
      const curve = new THREE.CatmullRomCurve3(pathPts, false, 'centripetal')
      const geo = new THREE.TubeGeometry(curve, 240, 0.035, 8, false)
      const cols = []
      const pos = geo.attributes.position
      for (let k = 0; k < pos.count; k++) {
        const u = Math.floor(k / 9) / 240
        const i = Math.min(tr.probs.length - 1, Math.round(u * (tr.probs.length - 1)))
        const p = tr.probs[i]
        const c = new THREE.Color(0, 0, 0)
        CLASSES.forEach((cl, j) => c.add(new THREE.Color(CLASS_COLORS[cl]).multiplyScalar(p[j])))
        cols.push(c.r, c.g, c.b)
      }
      geo.setAttribute('color', new THREE.Float32BufferAttribute(cols, 3))
      pathLine = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ vertexColors: true }))
      pathLine.userData.total = geo.index.count
      s2.add(pathLine)
      // commit star: evidence at the real commit token
      const ct = tr.commit_time
      const ev = evidenceAt(L.traj, tr, ct)
      commitStar.position.set(...simplexPoint(ev.probs, Math.max(0.5, ev.cum)))
      commitStar.material.color.set(CLASS_COLORS[tr.pred_name])
    }
    L.rebuildPath()

    // ---------- sizing ----------
    const resize = () => {
      for (const [r, c, cam] of [[r1, roadCanvas, cam1], [r2, simCanvas, cam2]]) {
        const w = c.clientWidth, h = c.clientHeight
        if (!w || !h) continue
        r.setSize(w, h, false)
        cam.aspect = w / h
        cam.updateProjectionMatrix()
      }
    }
    const ro = new ResizeObserver(resize)
    ro.observe(roadCanvas)
    ro.observe(simCanvas)
    resize()

    // ---------- loop ----------
    let raf, last = performance.now(), hudTick = 0
    const camTarget = new THREE.Vector3()
    const loop = (now) => {
      const dtw = Math.min(0.05, (now - last) / 1000)
      last = now
      if (L.playing) {
        L.t += dtw * L.speed
        if (L.t > T_END) L.t = T_START
      }
      const t = L.t
      const sm = L.sim, tr = L.trace, tj = L.traj
      const st = stateAt(sm, t)
      const ev = evidenceAt(tj, tr, t)

      ego.group.position.set(0, 0, st.ego_z)
      ego.wheels.forEach((w) => (w.rotation.x += (st.v * dtw * L.speed) / 0.24))
      const braking = st.committed && tr.pred_name !== 'PROCEED' && st.v > 0.01
      ego.brakeLights.emissiveIntensity = braking ? 4 : st.committed && tr.pred_name !== 'PROCEED' ? 1.5 : 0.2
      const lead = CLASSES[ev.probs.indexOf(Math.max(...ev.probs))]
      ego.beam.material.color.set(st.committed ? CLASS_COLORS[tr.pred_name] : CLASS_COLORS[lead])
      ego.beam.material.opacity = st.committed ? 0.22 : 0.1

      const tel = telemetryAt(tj.frames, t)
      ghost.group.visible = L.showGhost
      ghost.group.position.set(0, 0, Math.min(tel.ego_z, sm.impactT !== null ? telemetryAt(tj.frames, sm.impactT).ego_z : Infinity))

      obsGroup.position.set(st.obs_x, 0, st.obs_z)
      ring.scale.setScalar(1 + 0.15 * Math.sin(now / 180))
      const inLane = Math.abs(st.obs_x) < 1.15
      obsMat.emissiveIntensity = inLane ? 1.2 + 0.6 * Math.sin(now / 90) : 0.4

      if (st.committed && tr.pred_name === 'BRAKE') {
        const atC = stateAt(sm, sm.tc)
        const len = tj.stopping_dist
        stopZone.visible = true
        stopZone.scale.set(1, len, 1)
        stopZone.position.z = atC.ego_z + 1.0 + len / 2
      } else stopZone.visible = false

      if (st.collided) {
        flash.position.set(st.obs_x * 0.5, 0.6, (st.ego_z + st.obs_z) / 2)
        flash.material.opacity = 0.35 + 0.25 * Math.sin(now / 60)
        flash.scale.setScalar(1.2)
      } else flash.material.opacity = 0

      const arr = trailGeo.attributes.position.array
      const i0 = Math.max(0, Math.round((t - T_START) / sm.dt))
      let n = 0
      for (let k = Math.max(0, i0 - trailN * 2); k <= i0 && n < trailN; k += 2) {
        const s = sm.states[Math.min(k, sm.states.length - 1)]
        arr[n * 3] = 0; arr[n * 3 + 1] = 0.04; arr[n * 3 + 2] = s.ego_z
        n++
      }
      trailGeo.setDrawRange(0, n)
      trailGeo.attributes.position.needsUpdate = true

      camTarget.set(0, 0.5, st.ego_z + 3.5)
      const prevTarget = ctl1.target.clone()
      ctl1.target.lerp(camTarget, 0.12)
      cam1.position.add(ctl1.target.clone().sub(prevTarget))
      ctl1.update()
      sun.position.set(-6, 12, st.ego_z + 4)
      sun.target.position.set(0, 0, st.ego_z + 4)

      // simplex
      if (pathLine) {
        const frac = (ev.idx + 1) / tr.probs.length
        pathLine.geometry.setDrawRange(0, Math.floor((pathLine.userData.total * frac) / 3) * 3)
        const p = pathPts[ev.idx]
        marker.position.copy(p)
        const col = new THREE.Color(0, 0, 0)
        CLASSES.forEach((cl, j) => col.add(new THREE.Color(CLASS_COLORS[cl]).multiplyScalar(ev.probs[j])))
        marker.material.color.copy(col)
        halo.material.color.copy(col)
        halo.scale.setScalar(1 + 0.25 * Math.sin(now / 150))
        const dp = dropGeo.attributes.position.array
        dp[0] = p.x; dp[1] = p.y; dp[2] = p.z; dp[3] = p.x; dp[4] = 0; dp[5] = p.z
        dropGeo.attributes.position.needsUpdate = true
        drop.computeLineDistances()
        commitStar.visible = t >= tr.commit_time
        commitStar.rotation.y += dtw * 2
      }
      ctl2.update()

      r1.render(s1, cam1)
      r2.render(s2, cam2)

      if (now - hudTick > 66) {
        hudTick = now
        setHud({ t, st, ev, dist: st.obs_z - st.ego_z, lead })
      }
      raf = requestAnimationFrame(loop)
    }
    raf = requestAnimationFrame(loop)
    return () => {
      cancelAnimationFrame(raf)
      ro.disconnect()
      ctl1.dispose(); ctl2.dispose()
      r1.dispose(); r2.dispose()
    }
  }, [])

  const committed = hud && hud.t >= trace.commit_time
  const outcomeVisible = hud && (sim.collideT !== null ? hud.t >= sim.collideT : hud.t >= Math.max(trace.commit_time, 1.6))
  const groups = CLASSES.map((c) => ({ c, items: TRAJS.map((t, i) => ({ t, i })).filter((x) => x.t.label_name === c) }))

  return (
    <div className="rounded-2xl border border-ink-700 bg-ink-900/80 shadow-2xl shadow-black/50 overflow-hidden">
      <div className="grid lg:grid-cols-5">
        <div className="relative lg:col-span-3 h-[380px] sm:h-[460px] lg:h-[540px] border-b lg:border-b-0 lg:border-r border-ink-700">
          <canvas ref={roadRef} className="w-full h-full block cursor-grab active:cursor-grabbing" />
          <div className="absolute top-3 left-3 font-mono text-[11px] leading-5 bg-black/55 backdrop-blur px-3 py-2 rounded-lg border border-white/10 pointer-events-none">
            <div className="text-slate-400">{traj.traj_id} · {traj.corridor} · {traj.regime.replace('_', '-')}</div>
            {hud && (
              <>
                <div>stream t = <span className="text-white">{hud.t.toFixed(2)} s</span> {hud.t > 1.2 && <span className="text-slate-500">(stream ended at 1.2 s)</span>}</div>
                <div>v = <span className="text-white">{hud.st.v.toFixed(2)} m/s</span> · gap = <span className="text-white">{Math.max(0, hud.dist).toFixed(2)} m</span></div>
                <div>obstacle lat = <span className={Math.abs(hud.st.obs_x) < 1.15 ? 'text-danger' : 'text-white'}>{hud.st.obs_x.toFixed(2)} m</span></div>
              </>
            )}
          </div>
          <div className="absolute top-3 right-3 text-right pointer-events-none">
            {committed ? (
              <div className="px-3 py-2 rounded-lg font-semibold tracking-wide text-sm border" style={{ color: CLASS_COLORS[trace.pred_name], borderColor: CLASS_COLORS[trace.pred_name], background: 'rgba(0,0,0,0.6)' }}>
                REFLEX → {trace.pred_name}
                <div className="font-mono text-[10px] text-slate-300 font-normal">
                  token {trace.commit_token}/{traj.n_tokens} · {trace.commit_ms.toFixed(0)} ms A10G decode
                </div>
                {sim.msBeforeImpact !== null && (
                  <div className="font-mono text-[10px] text-slate-300 font-normal">{(sim.msBeforeImpact / 1000).toFixed(2)} s before no-reflex impact</div>
                )}
              </div>
            ) : (
              <div className="px-3 py-2 rounded-lg text-sm text-slate-300 bg-black/55 border border-white/10">accumulating evidence…</div>
            )}
            {outcomeVisible && (
              <div className="mt-2 px-3 py-1.5 rounded-lg text-xs font-bold tracking-widest inline-block" style={{ background: OUTCOME_COLOR[sim.outcome], color: '#07090d' }}>
                {sim.outcome} · truth {traj.label_name}
              </div>
            )}
          </div>
          <div className="absolute bottom-2 left-3 text-[10px] text-slate-500 pointer-events-none">drag to orbit · right-drag to pan · wireframe = no-reflex counterfactual</div>
        </div>
        <div className="relative lg:col-span-2 h-[340px] sm:h-[400px] lg:h-[540px]">
          <canvas ref={simplexRef} className="w-full h-full block cursor-grab active:cursor-grabbing" />
          <div className="absolute top-3 left-3 text-[11px] text-slate-400 pointer-events-none">
            <div className="uppercase tracking-widest text-slate-300 font-semibold">Evidence simplex × commitment</div>
            <div>real Qwen2.5-3B residual probe readout (seed 0)</div>
          </div>
          {hud && (
            <div className="absolute bottom-3 left-3 right-3 bg-black/55 backdrop-blur rounded-lg border border-white/10 p-2.5 pointer-events-none">
              {CLASSES.map((c, j) => (
                <div key={c} className="flex items-center gap-2 text-[11px] font-mono">
                  <span className="w-16" style={{ color: CLASS_COLORS[c] }}>{c}</span>
                  <div className="flex-1 h-1.5 bg-ink-700 rounded">
                    <div className="h-full rounded" style={{ width: `${hud.ev.probs[j] * 100}%`, background: CLASS_COLORS[c] }} />
                  </div>
                  <span className="w-10 text-right text-slate-300">{(hud.ev.probs[j] * 100).toFixed(0)}%</span>
                </div>
              ))}
              <div className="flex justify-between text-[11px] font-mono mt-1.5 text-slate-400">
                <span>token {hud.ev.token}</span>
                <span>hazard h = {hud.ev.hazard.toFixed(3)}</span>
                <span>Σq = {hud.ev.cum.toFixed(2)}</span>
              </div>
            </div>
          )}
        </div>
      </div>

      <div className="grid md:grid-cols-12 gap-5 p-4 sm:p-5 border-t border-ink-700 bg-ink-900">
        <div className="md:col-span-5">
          <div className="flex items-baseline justify-between">
            <label className="text-xs uppercase tracking-widest text-slate-400 font-semibold">System Zero urgency λ</label>
            <span className="font-mono text-lg text-white">λ = {lam}</span>
          </div>
          <input type="range" min={0} max={LAMBDAS.length - 1} step={1} value={lamIdx} onChange={(e) => setLamIdx(+e.target.value)} className="w-full mt-2 accent-amber-400" aria-label="urgency lambda" />
          <div className="flex justify-between text-[10px] font-mono text-slate-500">
            {LAMBDAS.map((l) => <span key={l}>{l}</span>)}
          </div>
          <p className="text-[11px] text-slate-500 mt-2 leading-relaxed">
            Each λ is a separately trained hazard gate on the frozen evidence head. From λ = 1.15 this seed-0 gate fires on the very first token and always brakes (phantom braking on PROCEED streams); the 5-seed regret breakpoint is λ* = 2.1.
          </p>
        </div>
        <div className="md:col-span-4">
          <div className="text-xs uppercase tracking-widest text-slate-400 font-semibold mb-2">Held-out test trajectory</div>
          <div className="space-y-1.5">
            {groups.map(({ c, items }) => (
              <div key={c} className="flex flex-wrap items-center gap-1.5">
                <span className="text-[10px] w-14 font-semibold" style={{ color: CLASS_COLORS[c] }}>{c}</span>
                {items.map(({ t, i }) => (
                  <button key={t.traj_id} onClick={() => setTrajIdx(i)} className={`text-[10px] font-mono px-1.5 py-0.5 rounded border transition ${i === trajIdx ? 'bg-white text-ink-950 border-white' : 'border-ink-600 text-slate-300 hover:border-slate-400'}`} title={t.regime}>
                    {t.regime.replace('_', '-')}
                  </button>
                ))}
              </div>
            ))}
          </div>
        </div>
        <div className="md:col-span-3">
          <div className="text-xs uppercase tracking-widest text-slate-400 font-semibold mb-2">Replay</div>
          <div className="flex gap-1.5 flex-wrap">
            <button onClick={() => setPlaying((p) => !p)} className="px-3 py-1 rounded bg-amber-400 text-ink-950 text-xs font-bold">{playing ? 'Pause' : 'Play'}</button>
            <button onClick={() => { live.current.t = T_START }} className="px-3 py-1 rounded border border-ink-600 text-xs text-slate-200">Restart</button>
            {[0.25, 0.5, 1].map((s) => (
              <button key={s} onClick={() => setSpeed(s)} className={`px-2 py-1 rounded text-xs font-mono border ${speed === s ? 'border-white text-white' : 'border-ink-600 text-slate-400'}`}>{s}×</button>
            ))}
          </div>
          <input type="range" min={T_START} max={T_END} step={0.01} value={hud ? hud.t : T_START} onChange={(e) => { live.current.t = +e.target.value; setPlaying(false) }} className="w-full mt-3 accent-sky-400" aria-label="time scrubber" />
          <label className="flex items-center gap-2 text-[11px] text-slate-400 mt-1">
            <input type="checkbox" checked={showGhost} onChange={(e) => setShowGhost(e.target.checked)} /> show no-reflex counterfactual
          </label>
        </div>
      </div>
    </div>
  )
}
