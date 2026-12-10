import * as THREE from 'three'
import type { IVisual, VisualDebugInfo } from './IVisual'
import type { VisualParams } from '../mapping/StateMapper'
import type { UserSettings } from '../app/AppConfig'
import {
  createSoftPointMaterial,
  updateSoftPointMaterial,
  type SoftPointMaterial,
} from './SoftPointMaterial'

/**
 * Cloud of particles whose motion is the *parallel* sum of two effects, each
 * driven independently by mapped state. There are no discrete cases or
 * mutually-exclusive states — both can be active at the same time and the
 * StateMapper decides their relative intensity moment by moment.
 *
 *   jitter (continuous): every particle wobbles radially in/out with an
 *     amplitude that tracks params.jitter x user jitter-strength,
 *     at a frequency set by user jitter-speed.
 *
 *   waves (event):       when waveScore crosses a threshold and the mapped
 *     event cooldown has elapsed, a new wave is spawned from the cloud
 *     origin. Wave slots grow on demand so the mapper is not visually
 *     clipped by a tiny fixed pool.
 *
 *     wave → amplitude of particle displacement (how strongly they
 *                    follow the wave)
 *     waveReach    → how far the front reaches (1 = full cloud, 0 = none)
 *     waveSpeed    → how fast the front propagates
 *     event → impulse trigger strength from StateMapper
 *
 *   origin colour (radar look): each spawned wave also tints the particles
 *     near its origin with a second user-chosen accent colour. The reach
 *     of that tint is controlled by originColorReach × wave.maxReach, so
 *       originColorReach = 1 → tint extends to the wave's end
 *       originColorReach = 0 → only the source particle is tinted
 *     The tint fades as the wave ages so each pulse reads like a brief
 *     radar ping.
 *
 * Particles follow their target offset through a damped spring. Position and
 * velocity are integrated per render frame, which gives wave fronts a short,
 * controlled after-motion instead of snapping back to the base cloud.
 */

const MAX_PARTICLES = 8400
const POINT_SIZE = 0.038
const CLOUD_RADIUS = 1.85

/**
 * Largest geometrically meaningful source-to-particle distance — used as the
 * upper bound when waveReach = 1 so the wave actually covers the cloud.
 */
const MAX_SOURCE_REACH = CLOUD_RADIUS * 2.05

// Continuous jitter parameters
const MAX_JITTER_OFFSET = 0.16
const JITTER_STRENGTH_SCALE = 0.22
const JITTER_MIN_HZ = 5
const JITTER_MAX_HZ = 22
const PHASE_SPREAD = 0.42
const EDGE_FADE_INNER_R = 0.60

// Multi-wave parameters
const INITIAL_WAVE_SLOTS = 6
const MAX_WAVE_SLOTS = 30
const WAVE_FRONT_WIDTH = 0.22
const WAVE_FRONT_WIDTH_SQ = WAVE_FRONT_WIDTH * WAVE_FRONT_WIDTH
const BASE_WAVE_SPEED = 1.8
const MAX_WAVE_OFFSET = 0.42
const WAVE_STRENGTH_CAP_SCALE = 2.0
const WAVE_TRIGGER_THRESHOLD = 0.02
/** Minimum mapped hidden-state impulse to spawn a new wave. */
const EVENT_GATE = 0.035
/** Constant spawn cooldown — caps mapped impulses to a comfortable visual pace. */
const WAVE_COOLDOWN_MIN = 0.06
const WAVE_COOLDOWN_MAX = 0.34

const SPRING_RATE = 72
const SPRING_DAMPING = 10.5
const TINT_ATTACK_RATE = 30
const TINT_FADE_RATE = 9

interface Wave {
  cx: number
  cy: number
  cz: number
  /** Expanding wavefront radius (time-evolved). */
  radius: number
  /** Amplitude at the source — particles further away get linearly less. */
  amp: number
  /** Hard cutoff: particles further than this from the source do not move. */
  maxReach: number
  /** Propagation speed (units / s) captured at spawn. */
  speed: number
  /** Reach of the origin colour tint, captured at spawn so the slider can
   *  change mid-flight without affecting already-spawned waves visually. */
  tintRadius: number
  alive: boolean
}

export class ParticleField implements IVisual {
  private readonly _scene: THREE.Scene
  private readonly _geo: THREE.BufferGeometry
  private readonly _mat: SoftPointMaterial
  private readonly _points: THREE.Points
  private readonly _posAttr: THREE.BufferAttribute
  private readonly _colAttr: THREE.BufferAttribute
  private readonly _alphaAttr: THREE.BufferAttribute

  private readonly _pos: Float32Array
  private readonly _col: Float32Array
  private readonly _alpha: Float32Array
  private readonly _base: Float32Array
  private readonly _radial: Float32Array
  private readonly _radiusNorm: Float32Array
  private readonly _offset: Float32Array
  private readonly _vel: Float32Array
  private readonly _originTint: Float32Array
  private readonly _phase: Float32Array
  private readonly _variation: Float32Array
  private readonly _accent = new THREE.Color()
  private readonly _originAccent = new THREE.Color()

  private _activeCount = MAX_PARTICLES

  private _jitterPhase = 0
  private _jitterAmp = 0       // exposed for debug only

  private readonly _waves: Wave[] = []
  private _waveCooldown = 0
  private _waveSerial = 0
  private _liveWaveCount = 0
  private _lastWaveScore = 0
  private _lastWaveOriginX = 0
  private _lastWaveOriginY = 0
  private _lastWaveOriginZ = 0
  private _lastJitterStrength = 0
  private _lastJitterSpeed = 0
  private _lastWaveStrength = 0
  private _lastWaveSpeed = 0
  private _lastWaveReach = 0

  constructor(scene: THREE.Scene) {
    this._scene = scene

    this._pos = new Float32Array(MAX_PARTICLES * 3)
    this._col = new Float32Array(MAX_PARTICLES * 3)
    this._alpha = new Float32Array(MAX_PARTICLES)
    this._base = new Float32Array(MAX_PARTICLES * 3)
    this._radial = new Float32Array(MAX_PARTICLES * 3)
    this._radiusNorm = new Float32Array(MAX_PARTICLES)
    this._offset = new Float32Array(MAX_PARTICLES * 3)
    this._vel = new Float32Array(MAX_PARTICLES * 3)
    this._originTint = new Float32Array(MAX_PARTICLES)
    this._phase = new Float32Array(MAX_PARTICLES)
    this._variation = new Float32Array(MAX_PARTICLES)

    for (let i = 0; i < INITIAL_WAVE_SLOTS; i++) this._waves.push(createWave())

    this._seedCloud()

    this._geo = new THREE.BufferGeometry()
    this._posAttr = new THREE.BufferAttribute(this._pos, 3)
    this._colAttr = new THREE.BufferAttribute(this._col, 3)
    this._alphaAttr = new THREE.BufferAttribute(this._alpha, 1)
    this._geo.setAttribute('position', this._posAttr)
    this._geo.setAttribute('color', this._colAttr)
    this._geo.setAttribute('alpha', this._alphaAttr)

    this._mat = createSoftPointMaterial(POINT_SIZE, 0.9)

    this._points = new THREE.Points(this._geo, this._mat)
    scene.add(this._points)
  }

  update(params: VisualParams, settings: UserSettings, dt: number): void {
    const m = settings.particles
    const safeDt = Math.min(0.05, Math.max(0.0001, dt))
    const drive = clamp01(
      params.activity * 0.62
      + params.change * 0.48
      + params.event * 0.55,
    )

    // ── particle count ───────────────────────────────────────────────────
    this._activeCount = clampInt(
      Math.floor(MAX_PARTICLES * clamp01(m.density)),
      0,
      MAX_PARTICLES,
    )
    this._geo.setDrawRange(0, this._activeCount)
    this._points.scale.setScalar(0.90 + params.spread * 0.18)

    const eventActivity = clamp01(
      drive
      + params.jitter * 0.42
      + params.wave * 0.30,
    )

    // ── Continuous jitter ────────────────────────────────────────────────
    // Jitter speed (slider, not mapped state) drives the oscillation frequency so the
    // user can change "how fast they tremble" independently of "how big".
    // Amplitude is the linear product of user strength and mapped jitter.
    // no extra mystery factors, so moving the slider produces a clearly
    // proportional change in visible motion.
    const jitterDrive = clamp01(params.jitter * drive)
    const jitterSpeedDrive = clamp01(
      (params.motion * 0.70
        + params.event * 0.42
        + params.activity * 0.25)
      * drive,
    )
    this._lastJitterStrength = clamp01(m.jitterStrength) * jitterDrive
    this._lastJitterSpeed = clamp01(m.jitterSpeed) * jitterSpeedDrive
    const jitterHz = JITTER_MIN_HZ + this._lastJitterSpeed * (JITTER_MAX_HZ - JITTER_MIN_HZ)
    this._jitterPhase += safeDt * jitterHz * Math.PI * 2
    this._jitterAmp = MAX_JITTER_OFFSET
      * JITTER_STRENGTH_SCALE
      * this._lastJitterStrength

    // ── Advance / prune active waves ─────────────────────────────────────
    let live = 0
    for (let w = 0; w < this._waves.length; w++) {
      const wave = this._waves[w]
      if (!wave.alive) continue
      wave.radius += wave.speed * safeDt
      if (wave.radius > wave.maxReach + WAVE_FRONT_WIDTH * 3) {
        wave.alive = false
        continue
      }
      live++
    }
    this._liveWaveCount = live

    // ── Maybe trigger a new wave ─────────────────────────────────────────
    if (this._waveCooldown > 0) this._waveCooldown = Math.max(0, this._waveCooldown - safeDt)
    this._lastWaveScore = (params.wave + params.event * 0.65) * eventActivity
    const waveDriveNow = clamp01(
      params.wave * 0.68
      + params.event * 0.42,
    )
    const waveSpeedDriveNow = clamp01(
      params.motion * 0.62
      + params.event * 0.48
      + params.activity * 0.25,
    )
    const userWaveStrength = Math.max(0, Math.min(
      WAVE_STRENGTH_CAP_SCALE,
      m.waveStrength * WAVE_STRENGTH_CAP_SCALE,
    ))
    this._lastWaveStrength = userWaveStrength * waveDriveNow * Math.max(0.30, eventActivity)
    this._lastWaveSpeed = clamp01(m.waveSpeed) * waveSpeedDriveNow
    this._lastWaveReach = clamp01(m.waveReach)
    const waveGate = Math.max(params.event, drive * 0.42)
    if (m.waveStrength > 0.001
        && m.waveReach > 0.001
        && waveGate > EVENT_GATE
        && this._waveCooldown <= 0
        && this._lastWaveScore > WAVE_TRIGGER_THRESHOLD
        && this._activeCount > 0) {
      this._spawnWave(params, m)
    }

    // ── Colours ──────────────────────────────────────────────────────────
    this._accent.setStyle(m.accent)
    this._originAccent.setStyle(m.originAccent)
    const ar = this._accent.r
    const ag = this._accent.g
    const ab = this._accent.b
    const or = this._originAccent.r
    const og = this._originAccent.g
    const ob = this._originAccent.b
    const edgeFadeStrength = clamp01(m.edgeFade)

    // ── Per-particle update ──────────────────────────────────────────────
    const pos = this._pos
    const col = this._col
    const alpha = this._alpha
    const base = this._base
    const radial = this._radial
    const radiusNorm = this._radiusNorm
    const offset = this._offset
    const vel = this._vel
    const originTintState = this._originTint
    const phase = this._phase
    const variation = this._variation
    const jitterPhase = this._jitterPhase
    const jitterAmp = this._jitterAmp
    const attackK = 1 - Math.exp(-TINT_ATTACK_RATE * safeDt)
    const fadeK = 1 - Math.exp(-TINT_FADE_RATE * safeDt)
    const waves = this._waves

    for (let i = 0; i < this._activeCount; i++) {
      const b = i * 3
      const rx = radial[b]
      const ry = radial[b + 1]
      const rz = radial[b + 2]
      const bx = base[b]
      const by = base[b + 1]
      const bz = base[b + 2]

      let tx = 0
      let ty = 0
      let tz = 0
      // Strongest tint contribution from any active wave at this particle.
      let originTintTarget = 0

      // Sum all currently-active waves
      for (let w = 0; w < waves.length; w++) {
        const wave = waves[w]
        if (!wave.alive) continue
        const dx = bx - wave.cx
        const dy = by - wave.cy
        const dz = bz - wave.cz
        const distSq = dx * dx + dy * dy + dz * dz
        const dist = Math.sqrt(distSq)

        // ── displacement (wavefront) ───────────────────────────────────
        const frontDelta = dist - wave.radius
        if (frontDelta < WAVE_FRONT_WIDTH * 3 && frontDelta > -WAVE_FRONT_WIDTH * 3) {
          const front = Math.exp(-(frontDelta * frontDelta) / WAVE_FRONT_WIDTH_SQ)
          // Attenuation: amp shrinks linearly with travel — wave spreads but
          // weakens, no bounce. Reaches 0 exactly at maxReach.
          const atten = Math.max(0, 1 - wave.radius / Math.max(0.001, wave.maxReach))
          const swing = front * wave.amp * atten * variation[i]
          const inv = dist > 0.0001 ? 1 / dist : 0
          tx += dx * inv * swing
          ty += dy * inv * swing
          tz += dz * inv * swing

          if (dist < wave.tintRadius) {
            const localTint = 1 - dist / wave.tintRadius
            const motionTint = clamp01(Math.abs(swing) / Math.max(0.001, wave.amp * 0.28))
            const tint = Math.pow(localTint, 0.45) * Math.pow(motionTint, 0.55)
            if (tint > originTintTarget) originTintTarget = tint
          }
        }
      }

      // Damped spring toward the current wave target: particles drift out,
      // overshoot gently, and settle instead of snapping back.
      vel[b]     += ((tx - offset[b])     * SPRING_RATE - vel[b]     * SPRING_DAMPING) * safeDt
      vel[b + 1] += ((ty - offset[b + 1]) * SPRING_RATE - vel[b + 1] * SPRING_DAMPING) * safeDt
      vel[b + 2] += ((tz - offset[b + 2]) * SPRING_RATE - vel[b + 2] * SPRING_DAMPING) * safeDt
      offset[b]     += vel[b]     * safeDt
      offset[b + 1] += vel[b + 1] * safeDt
      offset[b + 2] += vel[b + 2] * safeDt

      // Apply continuous jitter after the damped wave offset. The spring is
      // deliberately kept for waves only; otherwise high jitter speeds get
      // low-pass-filtered into tiny motion.
      const jitter = jitterAmp > 0.0002
        ? Math.sin(jitterPhase + phase[i]) * jitterAmp * variation[i]
        : 0

      pos[b]     = bx + offset[b]     + rx * jitter
      pos[b + 1] = by + offset[b + 1] + ry * jitter
      pos[b + 2] = bz + offset[b + 2] + rz * jitter

      const offMag = Math.sqrt(
        offset[b] * offset[b]
        + offset[b + 1] * offset[b + 1]
        + offset[b + 2] * offset[b + 2],
      )
      const motionHold = clamp01(offMag / (MAX_WAVE_OFFSET * 0.20))
      const heldTint = Math.min(originTintState[i], motionHold)
      const desiredTint = Math.max(originTintTarget, heldTint)
      originTintState[i] += (desiredTint - originTintState[i])
        * (desiredTint > originTintState[i] ? attackK : fadeK)

      const t = Math.sqrt(clamp01(originTintState[i]))
      const edgeT = clamp01((radiusNorm[i] - EDGE_FADE_INNER_R) / (1 - EDGE_FADE_INNER_R))
      const edgeAlpha = 1 - smootherstep(edgeT) * edgeFadeStrength
      col[b]     = ar + (or - ar) * t
      col[b + 1] = ag + (og - ag) * t
      col[b + 2] = ab + (ob - ab) * t
      alpha[i] = edgeAlpha * (0.76 + t * 0.24)
    }

    updateSoftPointMaterial(this._mat, clamp01(m.opacity * params.opacity))
    this._posAttr.needsUpdate = true
    this._colAttr.needsUpdate = true
    this._alphaAttr.needsUpdate = true
  }

  dispose(): void {
    this._scene.remove(this._points)
    this._geo.dispose()
    this._mat.dispose()
  }

  getDebugInfo(): VisualDebugInfo {
    return {
      metrics: {
        wavesLive: this._liveWaveCount,
        waveOriginX: this._lastWaveOriginX,
        waveOriginY: this._lastWaveOriginY,
        waveOriginZ: this._lastWaveOriginZ,
        jitterStrength: this._lastJitterStrength,
        jitterSpeed: this._lastJitterSpeed,
        waveStrength: this._lastWaveStrength,
        waveSpeed: this._lastWaveSpeed,
        waveReach: this._lastWaveReach,
      },
    }
  }

  /** Read by DebugOverlay so it can show "score X / threshold". */
  getWaveScore(): { score: number, threshold: number } {
    return { score: this._lastWaveScore, threshold: WAVE_TRIGGER_THRESHOLD }
  }

  private _spawnWave(
    params: VisualParams,
    m: UserSettings['particles'],
  ): void {
    if (this._activeCount <= 0) return

    let slot = -1
    for (let w = 0; w < this._waves.length; w++) {
      if (!this._waves[w].alive) { slot = w; break }
    }
    if (slot < 0 && this._waves.length < MAX_WAVE_SLOTS) {
      slot = this._waves.length
      this._waves.push(createWave())
    }
    if (slot < 0) return

    const wave = this._waves[slot]
    const center = this._waveSerial % 4
    const base = center * 3
    const theta = params.eventCenters[base]
    const phi = params.eventCenters[base + 1]
    const centerRadius = CLOUD_RADIUS * 0.62 * params.eventCenters[base + 2]
    const sinPhi = Math.sin(phi)
    wave.cx = Math.cos(theta) * sinPhi * centerRadius
    wave.cy = Math.cos(phi) * centerRadius
    wave.cz = Math.sin(theta) * sinPhi * centerRadius
    this._waveSerial++
    wave.radius = 0
    wave.amp = MAX_WAVE_OFFSET * this._lastWaveStrength
    // Reach is set by the waveReach slider (1 = whole cloud, 0 = local source).
    wave.maxReach = WAVE_FRONT_WIDTH * 1.6 + clamp01(m.waveReach) * MAX_SOURCE_REACH
    this._lastWaveReach = clamp01(m.waveReach)
    // Propagation speed: hidden-state driven, capped by the user slider.
    wave.speed = BASE_WAVE_SPEED * (0.3 + this._lastWaveSpeed * 1.7)
    // Linear reach: 0.5 colours exactly half the wave radius, 1 reaches the edge.
    wave.tintRadius = wave.maxReach * clamp01(m.originColorReach)
    wave.alive = true
    this._lastWaveOriginX = wave.cx
    this._lastWaveOriginY = wave.cy
    this._lastWaveOriginZ = wave.cz

    this._waveCooldown = waveCooldownFromState(params)
  }

  private _seedCloud(): void {
    for (let i = 0; i < MAX_PARTICLES; i++) {
      const b = i * 3
      const radius = Math.cbrt(hash01(i, 0x3d25a1)) * CLOUD_RADIUS
      const z = hash01(i, 0x8a15f3) * 2 - 1
      const theta = hash01(i, 0xf4c2b7) * Math.PI * 2
      const xy = Math.sqrt(Math.max(0, 1 - z * z))
      const dx = Math.cos(theta) * xy
      const dy = z
      const dz = Math.sin(theta) * xy

      this._base[b]     = dx * radius
      this._base[b + 1] = dy * radius
      this._base[b + 2] = dz * radius
      this._radiusNorm[i] = radius / CLOUD_RADIUS

      this._radial[b]     = dx
      this._radial[b + 1] = dy
      this._radial[b + 2] = dz

      this._pos[b]     = this._base[b]
      this._pos[b + 1] = this._base[b + 1]
      this._pos[b + 2] = this._base[b + 2]

      this._phase[i] = (hash01(i, 0x91e3d1) - 0.5) * PHASE_SPREAD
      this._variation[i] = 0.88 + hash01(i, 0xb3f91a) * 0.24
    }
  }
}

function createWave(): Wave {
  return {
    cx: 0, cy: 0, cz: 0,
    radius: 0, amp: 0, maxReach: 0, speed: BASE_WAVE_SPEED,
    tintRadius: 0,
    alive: false,
  }
}

function waveCooldownFromState(params: VisualParams): number {
  const pace = clamp01(
    params.activity * 0.32
    + params.event * 0.46
    + params.motion * 0.22,
  )
  return WAVE_COOLDOWN_MAX + (WAVE_COOLDOWN_MIN - WAVE_COOLDOWN_MAX) * pace
}

function hash01(index: number, salt: number): number {
  let x = (index ^ salt) >>> 0
  x = Math.imul(x ^ (x >>> 16), 0x7feb352d)
  x = Math.imul(x ^ (x >>> 15), 0x846ca68b)
  x = (x ^ (x >>> 16)) >>> 0
  return x / 0xffffffff
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v
}

function clampInt(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v
}

function smootherstep(t: number): number {
  const x = clamp01(t)
  return x * x * x * (x * (x * 6 - 15) + 10)
}
