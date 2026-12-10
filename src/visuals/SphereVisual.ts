import * as THREE from 'three'
import { mergeVertices } from 'three/examples/jsm/utils/BufferGeometryUtils.js'
import type { IVisual, VisualDebugInfo } from './IVisual'
import { EVENT_CENTERS, type VisualParams } from '../mapping/StateMapper'
import type { SphereMaterialMode, UserSettings } from '../app/AppConfig'

/**
 * Sphere whose surface is shaped by two independent effects acting in
 * parallel — there are no discrete "spikes case" vs "wave case". Both run
 * every frame and their per-vertex contributions are added (wave-interference
 * style summation).
 *
 *   spikes : up to MAX_SPIKES individually addressable spikes. Each spike has a base
 *            direction (Fibonacci-distributed for even coverage) and drifts
 *            on the sphere as mapped state controls evolve. Each profile
 *            is rotationally symmetric (function of `angle` only) so the
 *            individual spikes are clean; deformation only appears where
 *            multiple spikes' contributions sum together (interference).
 *            Tips are slightly rounded by combining smoothstep with a low
 *            t^exp factor instead of using a hard pow().
 *
 *   waves  : expanding ring-fronts in a demand-grown pool. A wave has
 *              wave → peak amplitude
 *              waveReach    → 1 = travels full sphere, 0 = local origin
 *              waveSpeed    → angular propagation rate
 *              event → mapped trigger strength
 *            Each wave grows from angle 0 to maxAngle. Its amplitude falls
 *            continuously with travelled distance and reaches zero at maxAngle.
 */

const SPHERE_WIDTH_SEGMENTS = 160
const SPHERE_HEIGHT_SEGMENTS = 96

const BASE_RADIUS = 1.0

// ── Spikes ──────────────────────────────────────────────────────────────
const MAX_SPIKES = 128
const SPIKE_WIDTH_MIN = 0.16
const SPIKE_WIDTH_MAX = 0.32
/** Multiplicative variation of per-spike sharpness around the slider value. */
const SPIKE_SHARP_VAR_LO = 0.85
const SPIKE_SHARP_VAR_HI = 1.15
/** Spike sharpness exponent range driven by the user slider [0..1]. */
const SPIKE_EXP_MIN = 0.55  // slider 0 → very blunt
const SPIKE_EXP_MAX = 8.0   // slider 1 → very sharp
const MAX_SPIKE_OFFSET = 2.2
const SPIKE_RESPONSE_SCALE = 0.24
/** Spike-strength glide-time — short enough to track mapped impulses snappily. */
const SPIKE_SMOOTH_TAU = 0.16
/** How far a spike is allowed to drift tangentially from its Fibonacci base. */
const SPIKE_DRIFT_AMOUNT = 0.55
/** Direction-drift glide-time — large enough that spikes move smoothly. */
const SPIKE_DRIFT_TAU = 0.55

// ── Waves ───────────────────────────────────────────────────────────────
const INITIAL_WAVE_SLOTS = 4
const MAX_WAVE_SLOTS = 18
const WAVE_FRONT_WIDTH = 0.30
const WAVE_FRONT_WIDTH_SQ = WAVE_FRONT_WIDTH * WAVE_FRONT_WIDTH
const BASE_WAVE_ANGULAR_SPEED = 1.55
const MAX_WAVE_OFFSET = 0.18
const WAVE_TRIGGER_THRESHOLD = 0.020
/** Min mapped hidden-state impulse to allow a new wave. */
const EVENT_GATE = 0.035
/** Constant spawn cooldown — caps mapped impulses to a comfortable visual pace. */
const WAVE_COOLDOWN_MIN = 0.08
const WAVE_COOLDOWN_MAX = 0.34
const GEOMETRY_EPS = 1e-5

// ── Alien icosahedral collapse ──────────────────────────────────────────
const COLLAPSE_APOTHEM = 0.68
const COLLAPSE_EDGE_GROOVE = 0.095
const COLLAPSE_FACE_INSET = 0.082
const COLLAPSE_INFLATE_GAIN = 0.26
const COLLAPSE_EDGE_WIDTH = 0.072
const COLLAPSE_INTERIOR_WIDTH = 0.18
const COLLAPSE_TAU = 0.22
const BUBBLE_COUNT = 220
const DEFAULT_IRIDESCENCE_THICKNESS: [number, number] = [100, 400]
const CHROME_IRIDESCENCE_THICKNESS: [number, number] = [180, 760]

const MAX_OFFSET_DOWN = 0.42
const MAX_OFFSET_UP = MAX_SPIKE_OFFSET

interface Wave {
  x: number
  y: number
  z: number
  /** Current angular radius of the front (radians). */
  angle: number
  /** Front stops growing once it crosses this angle. */
  maxAngle: number
  /** Peak amplitude scalar (linear in user waveStrength). */
  amp: number
  /** Angular propagation speed captured at spawn (slider-controlled). */
  speed: number
  /** Dot-product range for the active wave band; avoids per-vertex acos outside it. */
  rangeMinDot: number
  rangeMaxDot: number
  alive: boolean
}

export class SphereVisual implements IVisual {
  private readonly _scene: THREE.Scene
  private readonly _geo: THREE.BufferGeometry
  private readonly _mat: THREE.MeshPhysicalMaterial
  private readonly _refractMat: THREE.ShaderMaterial
  private readonly _mesh: THREE.Mesh
  private readonly _posAttr: THREE.BufferAttribute

  private readonly _baseDir: Float32Array
  private readonly _pos: Float32Array
  private readonly _vertexOffsets: Float32Array
  private readonly _panelDirs: Float32Array
  private readonly _vertexPanelDir: Float32Array
  private readonly _vertexPanelEdge: Float32Array
  private readonly _vertexPanelInterior: Float32Array
  private readonly _vertexPanelInset: Float32Array

  // Spike state — base positions are fixed (Fibonacci), but the live
  // direction _spikeDirs drifts every frame toward a StateMapper-derived target.
  private readonly _spikeBaseDirs: Float32Array   // MAX_SPIKES * 3
  private readonly _spikeTangentU: Float32Array   // MAX_SPIKES * 3
  private readonly _spikeTangentV: Float32Array   // MAX_SPIKES * 3
  private readonly _spikeDirs: Float32Array       // MAX_SPIKES * 3
  private readonly _spikeCosWidths: Float32Array
  private readonly _spikeInvDotRanges: Float32Array
  /** Per-spike multiplicative variation on the slider sharpness — keeps spikes
   *  from looking identical without breaking symmetry of each individual one. */
  private readonly _spikeSharpVar: Float32Array
  private readonly _spikeStrengths: Float32Array
  private readonly _spikeContributorIndices: Uint16Array
  private readonly _spikeVertexCandidates: Uint32Array[]
  private _spikeContributorCount = 0
  private _lastSpikeVertexChecks = 0
  private _lastWaveVertexChecks = 0

  private readonly _waves: Wave[] = []
  private _waveCooldown = 0
  private _waveSerial = 0
  private _liveWaves = 0
  private _lastWaveScore = 0
  private _maxSpikeStrength = 0
  private _activeSpikes = 0
  private _debugSpikeDirX = 0
  private _debugSpikeDirY = 0
  private _debugSpikeDirZ = 1
  private _debugWaveDirX = 0
  private _debugWaveDirY = 1
  private _debugWaveDirZ = 0
  private _facetAmount = 0
  private _facetInflate = 0
  private _currentMaterial: SphereMaterialMode = 'default'
  private _lastDeformSpikeStrength = -1
  private _lastDeformSpikeSharpness = -1

  private readonly _accent = new THREE.Color()
  private readonly _ironBumpMap: THREE.CanvasTexture
  private readonly _ironRoughnessMap: THREE.CanvasTexture
  private readonly _ambient: THREE.AmbientLight
  private readonly _keyLight: THREE.DirectionalLight
  private readonly _rimLight: THREE.DirectionalLight
  private readonly _oilMat: THREE.ShaderMaterial
  private readonly _oilShell: THREE.Mesh
  private readonly _bubbleGeo: THREE.IcosahedronGeometry
  private readonly _bubbleMat: THREE.MeshPhysicalMaterial
  private readonly _bubbleMesh: THREE.InstancedMesh
  private readonly _bubbleBase: Float32Array
  private readonly _bubbleSeed: Float32Array
  private readonly _bubbleMatrix = new THREE.Matrix4()
  private readonly _bubbleScale = new THREE.Vector3()
  private readonly _bubbleQuat = new THREE.Quaternion()
  private readonly _bubblePos = new THREE.Vector3()
  private _usingRefractMaterial = false
  private _materialPhase = 0

  constructor(scene: THREE.Scene) {
    this._scene = scene

    const rawGeo = new THREE.SphereGeometry(
      BASE_RADIUS,
      SPHERE_WIDTH_SEGMENTS,
      SPHERE_HEIGHT_SEGMENTS,
    )
    rawGeo.deleteAttribute('uv')
    rawGeo.deleteAttribute('normal')

    const baseGeo = mergeVertices(rawGeo)
    rawGeo.dispose()
    baseGeo.computeVertexNormals()

    const sourcePos = baseGeo.getAttribute('position') as THREE.BufferAttribute
    const vertexCount = sourcePos.count
    this._baseDir = new Float32Array(vertexCount * 3)
    this._pos = new Float32Array(vertexCount * 3)
    this._vertexOffsets = new Float32Array(vertexCount)
    this._panelDirs = buildAlienIcosahedronPanelDirections()
    this._vertexPanelDir = new Float32Array(vertexCount * 3)
    this._vertexPanelEdge = new Float32Array(vertexCount)
    this._vertexPanelInterior = new Float32Array(vertexCount)
    this._vertexPanelInset = new Float32Array(vertexCount)

    for (let i = 0; i < vertexCount; i++) {
      const b = i * 3
      const x = sourcePos.array[b] as number
      const y = sourcePos.array[b + 1] as number
      const z = sourcePos.array[b + 2] as number
      const invLen = 1 / (Math.sqrt(x * x + y * y + z * z) || 1)
      this._baseDir[b]     = x * invLen
      this._baseDir[b + 1] = y * invLen
      this._baseDir[b + 2] = z * invLen
      this._pos[b]         = this._baseDir[b]     * BASE_RADIUS
      this._pos[b + 1]     = this._baseDir[b + 1] * BASE_RADIUS
      this._pos[b + 2]     = this._baseDir[b + 2] * BASE_RADIUS
    }
    assignVertexPanels(
      this._baseDir,
      this._panelDirs,
      this._vertexPanelDir,
      this._vertexPanelEdge,
      this._vertexPanelInterior,
      this._vertexPanelInset,
    )

    this._posAttr = new THREE.BufferAttribute(this._pos, 3)
    this._posAttr.setUsage(THREE.DynamicDrawUsage)
    baseGeo.setAttribute('position', this._posAttr)
    this._geo = baseGeo

    this._mat = new THREE.MeshPhysicalMaterial({
      color: 0xffffff,
      roughness: 0.34,
      metalness: 0.22,
      transparent: true,
      opacity: 0.95,
      flatShading: false,
      clearcoat: 0.2,
      clearcoatRoughness: 0.28,
      envMapIntensity: 1.8,
    })
    this._refractMat = buildRefractionMaterial()

    this._mesh = new THREE.Mesh(this._geo, this._mat)
    this._oilMat = buildOilFilmMaterial()
    this._oilShell = new THREE.Mesh(this._geo, this._oilMat)
    this._oilShell.visible = false
    this._oilShell.scale.setScalar(1.006)

    this._ironBumpMap = buildIronBumpMap()
    this._ironRoughnessMap = buildIronRoughnessMap()

    this._ambient = new THREE.AmbientLight(0x4d566a, 1.55)
    this._keyLight = new THREE.DirectionalLight(0xffffff, 1.25)
    this._keyLight.position.set(2.8, 3.2, 4.0)
    this._rimLight = new THREE.DirectionalLight(0x8fb1ff, 0.95)
    this._rimLight.position.set(-3.2, -1.2, -2.8)
    this._bubbleGeo = new THREE.IcosahedronGeometry(1, 1)
    this._bubbleMat = new THREE.MeshPhysicalMaterial({
      color: 0xe7fbff,
      roughness: 0.004,
      metalness: 0,
      transmission: 0.88,
      thickness: 0.026,
      ior: 1.03,
      transparent: true,
      opacity: 0.34,
      depthWrite: false,
      clearcoat: 1,
      clearcoatRoughness: 0.004,
      envMapIntensity: 3.2,
    })
    this._bubbleBase = new Float32Array(BUBBLE_COUNT * 3)
    this._bubbleSeed = new Float32Array(BUBBLE_COUNT)
    for (let i = 0; i < BUBBLE_COUNT; i++) {
      const b = i * 3
      const r = Math.cbrt(hash01(i, 0x3b7a91)) * 0.68
      const z = hash01(i, 0xc91ab3) * 2 - 1
      const theta = hash01(i, 0x8ae231) * Math.PI * 2
      const xy = Math.sqrt(Math.max(0, 1 - z * z))
      this._bubbleBase[b] = Math.cos(theta) * xy * r
      this._bubbleBase[b + 1] = z * r
      this._bubbleBase[b + 2] = Math.sin(theta) * xy * r
      this._bubbleSeed[i] = hash01(i, 0xefd731)
    }
    this._bubbleMesh = new THREE.InstancedMesh(this._bubbleGeo, this._bubbleMat, BUBBLE_COUNT)
    this._bubbleMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage)
    this._bubbleMesh.visible = false
    this._bubbleMesh.renderOrder = 30
    this._bubbleMat.depthTest = false

    scene.add(this._ambient)
    scene.add(this._keyLight)
    scene.add(this._rimLight)
    scene.add(this._mesh)
    this._mesh.add(this._oilShell)
    this._mesh.add(this._bubbleMesh)

    // ── Initialise spike pool ────────────────────────────────────────────
    this._spikeBaseDirs = new Float32Array(MAX_SPIKES * 3)
    this._spikeTangentU = new Float32Array(MAX_SPIKES * 3)
    this._spikeTangentV = new Float32Array(MAX_SPIKES * 3)
    this._spikeDirs     = new Float32Array(MAX_SPIKES * 3)
    this._spikeCosWidths = new Float32Array(MAX_SPIKES)
    this._spikeInvDotRanges = new Float32Array(MAX_SPIKES)
    this._spikeSharpVar = new Float32Array(MAX_SPIKES)
    this._spikeStrengths = new Float32Array(MAX_SPIKES)
    this._spikeContributorIndices = new Uint16Array(MAX_SPIKES)
    this._spikeVertexCandidates = new Array<Uint32Array>(MAX_SPIKES)
    for (let i = 0; i < MAX_SPIKES; i++) {
      const dir = fibonacciDirection(spreadIndex(i, MAX_SPIKES), MAX_SPIKES)
      const b = i * 3
      this._spikeBaseDirs[b]     = dir.x
      this._spikeBaseDirs[b + 1] = dir.y
      this._spikeBaseDirs[b + 2] = dir.z
      this._spikeDirs[b]         = dir.x
      this._spikeDirs[b + 1]     = dir.y
      this._spikeDirs[b + 2]     = dir.z
      // Stable tangent basis at the base direction so drift offsets are
      // well-defined regardless of the mapped state's current activation.
      const t = tangentBasis(dir.x, dir.y, dir.z)
      this._spikeTangentU[b]     = t.u.x
      this._spikeTangentU[b + 1] = t.u.y
      this._spikeTangentU[b + 2] = t.u.z
      this._spikeTangentV[b]     = t.v.x
      this._spikeTangentV[b + 1] = t.v.y
      this._spikeTangentV[b + 2] = t.v.z
      // Per-spike width and a small sharpness variation so the spikes don't
      // look identical. Symmetry is preserved per-spike (profile is a
      // function of angle only); variation just changes their proportions.
      const spikeWidth = SPIKE_WIDTH_MIN
        + (SPIKE_WIDTH_MAX - SPIKE_WIDTH_MIN) * hash01(i, 0x37bf)
      this._spikeCosWidths[i] = Math.cos(spikeWidth)
      this._spikeInvDotRanges[i] = 1 / (1 - this._spikeCosWidths[i])
      this._spikeVertexCandidates[i] = buildSpikeVertexCandidates(
        this._baseDir,
        dir,
        spikeWidth,
      )
      this._spikeSharpVar[i] = SPIKE_SHARP_VAR_LO
        + (SPIKE_SHARP_VAR_HI - SPIKE_SHARP_VAR_LO) * hash01(i, 0x9af7)
    }

    // ── Initialise wave pool ─────────────────────────────────────────────
    for (let i = 0; i < INITIAL_WAVE_SLOTS; i++) this._waves.push(createSphereWave())
  }

  update(params: VisualParams, settings: UserSettings, dt: number): void {
    const m = settings.sphere
    const safeDt = Math.min(0.05, Math.max(0.0001, dt))

    const rotationDrive = clamp01(
      params.activity * 0.65 + params.change * 0.38 + params.event * 0.42,
    )
    this._mesh.rotation.y += safeDt * rotationDrive * (0.05 + params.motion * 0.22)
    this._mesh.rotation.x += safeDt * rotationDrive * (0.02 + params.motion * 0.08)

    const facetsDirty = this._updateFacets(params, m.collapse, safeDt)

    this._applyMaterial(m, params, safeDt)

    const spikesDirty = this._updateSpikes(params, m.spikeDensity, safeDt)
    const wavesDirty = this._updateWaves(params, m, safeDt)
    const deformationSettingsDirty =
      Math.abs(m.spikeStrength - this._lastDeformSpikeStrength) > GEOMETRY_EPS
      || Math.abs(m.spikeSharpness - this._lastDeformSpikeSharpness) > GEOMETRY_EPS
    const geometryDirty =
      facetsDirty
      || wavesDirty
      || deformationSettingsDirty
      || (spikesDirty && m.spikeStrength > GEOMETRY_EPS)

    if (geometryDirty) {
      this._deform(m.spikeStrength, m.spikeSharpness)
      this._posAttr.needsUpdate = true
      this._geo.computeVertexNormals()
      this._lastDeformSpikeStrength = m.spikeStrength
      this._lastDeformSpikeSharpness = m.spikeSharpness
    }
  }

  dispose(): void {
    this._scene.remove(this._mesh)
    this._scene.remove(this._ambient)
    this._scene.remove(this._keyLight)
    this._scene.remove(this._rimLight)
    this._mesh.remove(this._oilShell)
    this._mesh.remove(this._bubbleMesh)
    this._geo.dispose()
    this._mat.dispose()
    this._refractMat.dispose()
    this._ironBumpMap.dispose()
    this._ironRoughnessMap.dispose()
    this._oilMat.dispose()
    this._bubbleGeo.dispose()
    this._bubbleMat.dispose()
  }

  getDebugInfo(): VisualDebugInfo {
    return {
      metrics: {
        activeSpikes: this._activeSpikes,
        maxSpike: this._maxSpikeStrength,
        spikeDirX: this._debugSpikeDirX,
        spikeDirY: this._debugSpikeDirY,
        spikeDirZ: this._debugSpikeDirZ,
        wavesLive: this._liveWaves,
        waveDirX: this._debugWaveDirX,
        waveDirY: this._debugWaveDirY,
        waveDirZ: this._debugWaveDirZ,
        spikeVertexChecks: this._lastSpikeVertexChecks,
        waveVertexChecks: this._lastWaveVertexChecks,
      },
    }
  }

  /** Read by DebugOverlay for the wave-score / threshold line. */
  getWaveScore(): { score: number, threshold: number } {
    return { score: this._lastWaveScore, threshold: WAVE_TRIGGER_THRESHOLD }
  }

  // ── private ─────────────────────────────────────────────────────────────

  /**
   * Drive each spike's strength and drift from abstract StateMapper controls.
   */
  private _updateSpikes(
    params: VisualParams,
    userSpikeDensity: number,
    dt: number,
  ): boolean {
    const prevActiveSpikes = this._activeSpikes
    this._activeSpikes = clampInt(
      Math.round(MAX_SPIKES * clamp01(userSpikeDensity)),
      0,
      MAX_SPIKES,
    )
    const hadContributors = this._spikeContributorCount > 0
    let geometryDirty = false
    this._spikeContributorCount = 0
    const heldGate = clamp01(
      params.activity
      + params.spike * 0.55
      + params.dominance * 0.18,
    )
    const burst = 0.35 + params.spike * 1.55
    const strengthK = 1 - Math.exp(-dt / SPIKE_SMOOTH_TAU)
    const driftK = 1 - Math.exp(-dt / SPIKE_DRIFT_TAU)
    const ec = params.eventCenters

    let maxStrength = 0
    for (let i = 0; i < this._activeSpikes; i++) {
      const b = i * 3

      // ── strength ─────────────────────────────────────────────────────
      const center = (i + Math.floor(hash01(i, 0x51c9) * EVENT_CENTERS)) % EVENT_CENTERS
      const cb = center * 3
      const stateWave = Math.abs(Math.sin(
        ec[cb] * (0.55 + hash01(i, 0x41d2) * 0.9)
        + ec[cb + 1] * (0.8 + hash01(i, 0x7a93))
        + i * 0.37,
      ))
      const raw = ec[cb + 2] * (0.52 + stateWave * 0.72) + params.dominance * 0.22
      const target = clamp01(raw * burst * heldGate) * SPIKE_RESPONSE_SCALE
      const prevStrength = this._spikeStrengths[i]
      const nextStrength = prevStrength + (target - prevStrength) * strengthK
      this._spikeStrengths[i] = nextStrength
      if (
        Math.abs(nextStrength - prevStrength) > GEOMETRY_EPS
        && Math.max(nextStrength, prevStrength) > 0.001
      ) {
        geometryDirty = true
      }
      if (this._spikeStrengths[i] > maxStrength) maxStrength = this._spikeStrengths[i]

      // ── direction drift ──────────────────────────────────────────────
      const offU = Math.sin(ec[cb] + i * 0.19) * SPIKE_DRIFT_AMOUNT * ec[cb + 2]
      const offV = Math.cos(ec[cb + 1] + i * 0.23) * SPIKE_DRIFT_AMOUNT * ec[cb + 2]
      const baseX = this._spikeBaseDirs[b]
      const baseY = this._spikeBaseDirs[b + 1]
      const baseZ = this._spikeBaseDirs[b + 2]
      const targetX = baseX + this._spikeTangentU[b]     * offU + this._spikeTangentV[b]     * offV
      const targetY = baseY + this._spikeTangentU[b + 1] * offU + this._spikeTangentV[b + 1] * offV
      const targetZ = baseZ + this._spikeTangentU[b + 2] * offU + this._spikeTangentV[b + 2] * offV
      const tLen = Math.sqrt(targetX * targetX + targetY * targetY + targetZ * targetZ) || 1
      const tX = targetX / tLen
      const tY = targetY / tLen
      const tZ = targetZ / tLen

      const prevX = this._spikeDirs[b]
      const prevY = this._spikeDirs[b + 1]
      const prevZ = this._spikeDirs[b + 2]
      let dX = prevX + (tX - prevX) * driftK
      let dY = prevY + (tY - prevY) * driftK
      let dZ = prevZ + (tZ - prevZ) * driftK
      const dLen = Math.sqrt(dX * dX + dY * dY + dZ * dZ) || 1
      dX /= dLen
      dY /= dLen
      dZ /= dLen
      this._spikeDirs[b]     = dX
      this._spikeDirs[b + 1] = dY
      this._spikeDirs[b + 2] = dZ
      if (
        nextStrength > 0.001
        && (
          Math.abs(dX - prevX) > GEOMETRY_EPS
          || Math.abs(dY - prevY) > GEOMETRY_EPS
          || Math.abs(dZ - prevZ) > GEOMETRY_EPS
        )
      ) {
        geometryDirty = true
      }
      if (nextStrength > 0.001) {
        this._spikeContributorIndices[this._spikeContributorCount++] = i
      }
    }
    if (prevActiveSpikes !== this._activeSpikes
        && (hadContributors || this._spikeContributorCount > 0)) {
      geometryDirty = true
    }
    this._maxSpikeStrength = maxStrength
    if (this._activeSpikes > 0) {
      this._debugSpikeDirX = this._spikeDirs[0]
      this._debugSpikeDirY = this._spikeDirs[1]
      this._debugSpikeDirZ = this._spikeDirs[2]
    } else {
      this._debugSpikeDirX = 0
      this._debugSpikeDirY = 0
      this._debugSpikeDirZ = 1
    }
    return geometryDirty
  }

  private _updateWaves(
    params: VisualParams,
    m: UserSettings['sphere'],
    dt: number,
  ): boolean {
    // Advance active waves — the amplitude is linearly attenuated DURING
    // travel by _deform (it falls off as wave.angle approaches maxAngle),
    // so we just kill the wave once it reaches maxAngle. No extra fadeout
    // phase needed — the wave has already attenuated to zero by then.
    let live = 0
    let geometryDirty = false
    for (let w = 0; w < this._waves.length; w++) {
      const wave = this._waves[w]
      if (!wave.alive) continue
      geometryDirty = true
      wave.angle += wave.speed * dt
      if (wave.angle >= wave.maxAngle) {
        wave.alive = false
        continue
      }
      updateWaveRange(wave)
      live++
    }
    this._liveWaves = live

    if (this._waveCooldown > 0) this._waveCooldown = Math.max(0, this._waveCooldown - dt)

    // Score & potential trigger — mapped state decides, sliders only gate.
    const activity = params.activity
    this._lastWaveScore = (params.wave + params.event * 0.7) * activity

    const waveAllowed = m.waveStrength > 0.001 && m.waveReach > 0.001
    if (waveAllowed
        && params.event > EVENT_GATE
        && this._waveCooldown <= 0
        && this._lastWaveScore > WAVE_TRIGGER_THRESHOLD) {
      geometryDirty = this._spawnWave(params, m, this._lastWaveScore) || geometryDirty
    }
    return geometryDirty
  }

  private _updateFacets(params: VisualParams, userCollapse: number, dt: number): boolean {
    const rawCollapse = params.deformation * 0.82
      + params.dominance * 0.46
      + params.wave * 0.34
      + params.activity * 0.26
    const target = clamp01(rawCollapse * 1.22) * clamp01(userCollapse)
    const k = 1 - Math.exp(-dt / COLLAPSE_TAU)
    const prevAmount = this._facetAmount
    const prevInflate = this._facetInflate
    this._facetAmount += (target - this._facetAmount) * k
    this._facetInflate += (params.pulse * this._facetAmount * 1.35 - this._facetInflate) * k
    return (
      Math.abs(this._facetAmount - prevAmount) > GEOMETRY_EPS
      || Math.abs(this._facetInflate - prevInflate) > GEOMETRY_EPS
    )
  }

  private _applyMaterial(m: UserSettings['sphere'], params: VisualParams, dt: number): void {
    const materialChanged = m.material !== this._currentMaterial
    this._currentMaterial = m.material
    const reflection = m.material === 'default'
      ? clamp01(m.reflection)
      : fixedMaterialReflection(m.material)
    const opacity = m.material === 'default'
      ? clamp01(m.opacity)
      : fixedMaterialOpacity(m.material)
    const effectiveOpacity = opacity * params.opacity
    const facetA = this._facetAmount
    this._materialPhase += dt

    if (materialChanged) this._mat.needsUpdate = true

    this._accent.setStyle(m.accent)
    const transmissive = m.material === 'glass' || m.material === 'water'
    this._mat.transparent = true
    this._mat.flatShading = false
    this._mat.side = transmissive ? THREE.DoubleSide : THREE.FrontSide
    this._mat.depthWrite = !transmissive
    this._mat.transmission = 0
    this._mat.thickness = 0
    this._mat.ior = 1.45
    this._mat.dispersion = 0
    this._mat.attenuationDistance = Infinity
    this._mat.attenuationColor.setRGB(1, 1, 1)
    this._mat.envMapIntensity = 1.2 + reflection * 2.8
    this._mat.clearcoat = 0.18 + reflection * 0.32
    this._mat.clearcoatRoughness = 0.28 - reflection * 0.20
    this._mat.iridescence = 0
    this._mat.iridescenceIOR = 1.3
    this._mat.iridescenceThicknessRange = DEFAULT_IRIDESCENCE_THICKNESS
    this._mat.bumpMap = null
    this._mat.bumpScale = 0
    this._mat.roughnessMap = null
    this._mat.normalMap = null
    this._oilShell.visible = false
    this._oilMat.uniforms.uIntensity.value = 0
    this._oilMat.uniforms.uTime.value = this._materialPhase

    if (transmissive) {
      if (!this._usingRefractMaterial) {
        this._mesh.material = this._refractMat
        this._usingRefractMaterial = true
      }
      const env = this._scene.userData.refractionEnvTexture as THREE.Texture | undefined
      this._refractMat.uniforms.uEnv.value = env ?? this._scene.environment
      this._refractMat.uniforms.uTime.value = this._materialPhase
      this._refractMat.uniforms.uWater.value = m.material === 'water' ? 1 : 0
      this._refractMat.uniforms.uIOR.value = m.material === 'water' ? 1.333 : 1.52
      this._refractMat.uniforms.uReflect.value = m.material === 'water'
        ? 0.035 + reflection * 0.065
        : 0.045 + reflection * 0.085
      this._refractMat.uniforms.uDistortion.value = m.material === 'water'
        ? 0.34 + params.wave * 0.22
        : 0.18 + facetA * 0.07
      this._refractMat.uniforms.uOpacity.value = m.material === 'water'
        ? 0.62 + effectiveOpacity * 0.26
        : 0.58 + effectiveOpacity * 0.30
      this._refractMat.uniforms.uChromatic.value = m.material === 'water' ? 0.006 : 0.016
      const tint = this._refractMat.uniforms.uTint.value as THREE.Color
      tint.copy(this._accent)
      this._updateWaterBubbles(m.material, params, effectiveOpacity)
      return
    }

    if (this._usingRefractMaterial) {
      this._mesh.material = this._mat
      this._usingRefractMaterial = false
    }

    switch (m.material) {
      case 'iron':
        this._mat.color.copy(this._accent)
        this._mat.emissive.setRGB(0.006, 0.007, 0.008)
        this._mat.metalness = 1.0
        this._mat.roughness = clamp01(0.42 - reflection * 0.22 + facetA * 0.12)
        this._mat.bumpMap = this._ironBumpMap
        this._mat.bumpScale = 0.032 + (1 - reflection) * 0.024
        this._mat.roughnessMap = this._ironRoughnessMap
        this._mat.opacity = effectiveOpacity
        this._mat.clearcoat = 0.08 + reflection * 0.30
        this._mat.clearcoatRoughness = clamp01(0.36 - reflection * 0.18)
        this._mat.envMapIntensity = 1.8 + reflection * 2.2
        break
      case 'glass':
      case 'water':
        break
      case 'chrome':
        this._mat.color.copy(this._accent)
        this._mat.emissive.setRGB(0.004, 0.004, 0.006)
        this._mat.metalness = 1.0
        this._mat.roughness = clamp01(0.08 - reflection * 0.055 + facetA * 0.05)
        this._mat.opacity = effectiveOpacity
        this._mat.clearcoat = 1.0
        this._mat.clearcoatRoughness = clamp01(0.08 - reflection * 0.06)
        this._mat.iridescence = 0.42 + reflection * 0.42
        this._mat.iridescenceIOR = 1.72
        this._mat.iridescenceThicknessRange = CHROME_IRIDESCENCE_THICKNESS
        this._mat.envMapIntensity = 3.1 + reflection * 3.4
        this._oilShell.visible = true
        this._oilMat.uniforms.uIntensity.value = 0.45 + reflection * 0.45
        break
      case 'default':
        this._mat.color.copy(this._accent)
        this._mat.emissive.copy(this._accent).multiplyScalar(0.018)
        this._mat.metalness = 0.08 + reflection * 0.58
        this._mat.roughness = clamp01(0.18 + (1 - reflection) * 0.52 + facetA * 0.08)
        this._mat.opacity = effectiveOpacity
        break
    }
    this._updateWaterBubbles(m.material, params, effectiveOpacity)
  }

  private _updateWaterBubbles(
    material: SphereMaterialMode,
    params: VisualParams,
    opacity: number,
  ): void {
    const active = material === 'water'
    this._bubbleMesh.visible = active
    if (!active) return

    const scaleBase = 0.0048
    const flow = 0.004 + params.activity * 0.010 + params.event * 0.010
    this._bubbleMat.opacity = 0.16 + opacity * 0.18
    this._bubbleMat.envMapIntensity = 2.4 + params.activity * 1.6
    for (let i = 0; i < BUBBLE_COUNT; i++) {
      const b = i * 3
      const seed = this._bubbleSeed[i]
      const wobble = this._materialPhase * (0.36 + seed * 0.34)
      const phase = seed * Math.PI * 2
      const sx = Math.sin(phase + params.stateMean * Math.PI * 2)
      const sy = Math.cos(phase * 1.7 + params.dominance * Math.PI)
      const sz = Math.sin(phase * 2.3 + params.distribution * Math.PI)
      this._bubblePos.set(
        this._bubbleBase[b] + Math.sin(wobble * 2.1 + seed * 11.0) * 0.004 + sx * flow,
        this._bubbleBase[b + 1] + Math.sin(wobble + seed * 9.0) * 0.006 + sy * flow * 0.72,
        this._bubbleBase[b + 2] + Math.cos(wobble * 1.7 + seed * 13.0) * 0.004 + sz * flow,
      )
      const s = scaleBase * (0.55 + seed * 1.25)
      this._bubbleScale.set(s, s, s)
      this._bubbleMatrix.compose(this._bubblePos, this._bubbleQuat, this._bubbleScale)
      this._bubbleMesh.setMatrixAt(i, this._bubbleMatrix)
    }
    this._bubbleMesh.instanceMatrix.needsUpdate = true
  }

  private _spawnWave(
    params: VisualParams,
    m: UserSettings['sphere'],
    score: number,
  ): boolean {
    let slot = -1
    for (let w = 0; w < this._waves.length; w++) {
      if (!this._waves[w].alive) { slot = w; break }
    }
    if (slot < 0 && this._waves.length < MAX_WAVE_SLOTS) {
      slot = this._waves.length
      this._waves.push(createSphereWave())
    }
    if (slot < 0) return false

    const dir = sphereWaveDirection(params, this._waveSerial)
    this._debugWaveDirX = dir.x
    this._debugWaveDirY = dir.y
    this._debugWaveDirZ = dir.z
    const wave = this._waves[slot]
    wave.x = dir.x
    wave.y = dir.y
    wave.z = dir.z
    wave.angle = 0
    // waveReach: 1 = full sphere (pi), 0 = local origin.
    wave.maxAngle = Math.max(0.001, clamp01(m.waveReach) * Math.PI)
    // Linear in user waveStrength so slider→0 truly silences the wave.
    wave.amp = MAX_WAVE_OFFSET * clamp01(m.waveStrength) * clamp01(0.30 + score * 12)
    // waveSpeed: 0.30× to 2.0× the base angular speed.
    wave.speed = BASE_WAVE_ANGULAR_SPEED * (0.30 + clamp01(m.waveSpeed) * 1.7)
    updateWaveRange(wave)
    wave.alive = true

    this._waveCooldown = waveCooldownFromState(params)
    this._waveSerial++
    return true
  }

  /**
   * Sum spike + wave displacement at each vertex (wave-interference style),
   * then write the deformed position.
   */
  private _deform(userSpikeStrength: number, userSpikeSharpness: number): void {
    const baseDir = this._baseDir
    const panelDir = this._vertexPanelDir
    const panelEdge = this._vertexPanelEdge
    const panelInterior = this._vertexPanelInterior
    const panelInset = this._vertexPanelInset
    const pos = this._pos
    const offsets = this._vertexOffsets
    const vertexCount = pos.length / 3
    const maxSpikeOffset = MAX_SPIKE_OFFSET * userSpikeStrength
    const facetA = this._facetAmount

    // Slider-driven spike-tip sharpness: 0 → very blunt, 1 → very sharp.
    // Each individual spike's profile remains rotationally symmetric.
    const baseSharpness = SPIKE_EXP_MIN
      + clamp01(userSpikeSharpness) * (SPIKE_EXP_MAX - SPIKE_EXP_MIN)

    // Initialise each vertex with the faceting contribution. Spike and wave
    // passes add to this buffer in the same contributor order as before.
    for (let i = 0; i < vertexCount; i++) {
      const b = i * 3
      const bdx = baseDir[b]
      const bdy = baseDir[b + 1]
      const bdz = baseDir[b + 2]
      let offset = 0
      if (facetA > 0.001) {
        const faceDot = Math.max(
          COLLAPSE_APOTHEM,
          bdx * panelDir[b] + bdy * panelDir[b + 1] + bdz * panelDir[b + 2],
        )
        const icoRadius = COLLAPSE_APOTHEM / faceDot
        offset = (icoRadius - BASE_RADIUS) * facetA
          + this._facetInflate * COLLAPSE_INFLATE_GAIN
          - panelEdge[i] * COLLAPSE_EDGE_GROOVE * facetA
          - panelInterior[i] * panelInset[i] * COLLAPSE_FACE_INSET * facetA
      }
      offsets[i] = offset
    }

    this._lastSpikeVertexChecks = 0
    if (maxSpikeOffset > GEOMETRY_EPS && this._spikeContributorCount > 0) {
      for (let c = 0; c < this._spikeContributorCount; c++) {
        const spike = this._spikeContributorIndices[c]
        const strength = this._spikeStrengths[spike]
        if (strength <= 0.001) continue
        const spikeBase = spike * 3
        const sx = this._spikeDirs[spikeBase]
        const sy = this._spikeDirs[spikeBase + 1]
        const sz = this._spikeDirs[spikeBase + 2]
        const candidates = this._spikeVertexCandidates[spike]
        const exponent = baseSharpness * this._spikeSharpVar[spike]
        const cosWidth = this._spikeCosWidths[spike]
        const inverseDotRange = this._spikeInvDotRanges[spike]

        for (let candidate = 0; candidate < candidates.length; candidate++) {
          const vertex = candidates[candidate]
          const base = vertex * 3
          this._lastSpikeVertexChecks++
          const rawDot = baseDir[base] * sx + baseDir[base + 1] * sy + baseDir[base + 2] * sz
          if (rawDot <= cosWidth) continue
          const dot = rawDot > 1 ? 1 : rawDot
          const t = 1 - Math.sqrt(Math.max(0, (1 - dot) * inverseDotRange))
          const profile = Math.pow(smoothstep(t), exponent)
          offsets[vertex] += profile * strength * maxSpikeOffset
        }
      }
    }

    this._lastWaveVertexChecks = 0
    for (let w = 0; w < this._waves.length; w++) {
      const wave = this._waves[w]
      if (!wave.alive) continue
      for (let i = 0; i < vertexCount; i++) {
        const b = i * 3
        this._lastWaveVertexChecks++
        const dot = clampSigned(
          baseDir[b] * wave.x + baseDir[b + 1] * wave.y + baseDir[b + 2] * wave.z,
        )
        if (dot < wave.rangeMinDot || dot > wave.rangeMaxDot) continue
        const angle = Math.acos(dot)
        const frontDelta = angle - wave.angle
        if (frontDelta > WAVE_FRONT_WIDTH * 3 || frontDelta < -WAVE_FRONT_WIDTH * 3) continue
        const band = Math.exp(-(frontDelta * frontDelta) / WAVE_FRONT_WIDTH_SQ)
        const denom = Math.max(0.0001, wave.maxAngle)
        const travelled = clamp01(wave.angle / denom)
        // Continuous attenuation: amplitude is full at the origin and falls
        // linearly to zero as the front approaches maxAngle. A short
        // smoothstep attack avoids a pop at frame 0; after that the
        // amplitude is just (1 - travelled). When travelled hits 1 the wave
        // is naturally zero and gets removed in _updateWaves.
        const attack = smoothstep(travelled / 0.05)
        const fade = attack * (1 - travelled)
        const phase = frontDelta / WAVE_FRONT_WIDTH
        const ripple = Math.cos(phase * Math.PI * 1.7)
                     + 0.40 * Math.cos(phase * Math.PI * 3.0 + 0.4)
        const trail = frontDelta < 0
          ? Math.exp(frontDelta * 5.5) * Math.cos(phase * Math.PI * 2.3) * 0.10
          : 0
        offsets[i] += (band * ripple * 0.55 + trail) * wave.amp * fade
      }
    }

    for (let i = 0; i < vertexCount; i++) {
      const b = i * 3
      const offset = offsets[i]
      const clamped = offset < -MAX_OFFSET_DOWN
        ? -MAX_OFFSET_DOWN
        : offset > MAX_OFFSET_UP
          ? MAX_OFFSET_UP
          : offset
      const radius = BASE_RADIUS + clamped
      pos[b]     = baseDir[b] * radius
      pos[b + 1] = baseDir[b + 1] * radius
      pos[b + 2] = baseDir[b + 2] * radius
    }
  }
}

interface Vec3 { x: number, y: number, z: number }
interface TangentPair { u: Vec3, v: Vec3 }

function smoothstep(t: number): number {
  const x = clamp01(t)
  return x * x * (3 - 2 * x)
}

function fibonacciDirection(index: number, count: number): Vec3 {
  const golden = Math.PI * (3 - Math.sqrt(5))
  const y = 1 - (index / Math.max(1, count - 1)) * 2
  const r = Math.sqrt(Math.max(0, 1 - y * y))
  const theta = index * golden
  return {
    x: Math.cos(theta) * r,
    y,
    z: Math.sin(theta) * r,
  }
}

function buildSpikeVertexCandidates(
  baseDirections: Float32Array,
  spikeDirection: Vec3,
  spikeWidth: number,
): Uint32Array {
  const maxDriftAngle = Math.atan(Math.SQRT2 * SPIKE_DRIFT_AMOUNT)
  const minimumDot = Math.cos(maxDriftAngle + spikeWidth) - 1e-6
  const vertices: number[] = []
  const vertexCount = baseDirections.length / 3
  for (let vertex = 0; vertex < vertexCount; vertex++) {
    const base = vertex * 3
    const dot = baseDirections[base] * spikeDirection.x
      + baseDirections[base + 1] * spikeDirection.y
      + baseDirections[base + 2] * spikeDirection.z
    if (dot >= minimumDot) vertices.push(vertex)
  }
  return Uint32Array.from(vertices)
}

function spreadIndex(index: number, count: number): number {
  const bits = Math.ceil(Math.log2(Math.max(2, count)))
  let x = index
  let out = 0
  for (let b = 0; b < bits; b++) {
    out = (out << 1) | (x & 1)
    x >>= 1
  }
  return out % count
}

/** Pick two orthonormal tangents to the given unit vector. */
function tangentBasis(x: number, y: number, z: number): TangentPair {
  // Pick a helper that isn't parallel to (x, y, z).
  const ax = Math.abs(y) < 0.92 ? 0 : 1
  const ay = Math.abs(y) < 0.92 ? 1 : 0
  const az = 0
  // u = normalize(cross(helper, n))
  let ux = ay * z - az * y
  let uy = az * x - ax * z
  let uz = ax * y - ay * x
  const uLen = Math.sqrt(ux * ux + uy * uy + uz * uz) || 1
  ux /= uLen; uy /= uLen; uz /= uLen
  // v = cross(n, u)  — already unit length since both are unit and orthogonal
  const vx = y * uz - z * uy
  const vy = z * ux - x * uz
  const vz = x * uy - y * ux
  return { u: { x: ux, y: uy, z: uz }, v: { x: vx, y: vy, z: vz } }
}

function buildAlienIcosahedronPanelDirections(): Float32Array {
  const phi = (1 + Math.sqrt(5)) * 0.5
  const vertices: Vec3[] = [
    { x: -1, y:  phi, z: 0 }, { x:  1, y:  phi, z: 0 },
    { x: -1, y: -phi, z: 0 }, { x:  1, y: -phi, z: 0 },
    { x: 0, y: -1, z:  phi }, { x: 0, y:  1, z:  phi },
    { x: 0, y: -1, z: -phi }, { x: 0, y:  1, z: -phi },
    { x:  phi, y: 0, z: -1 }, { x:  phi, y: 0, z:  1 },
    { x: -phi, y: 0, z: -1 }, { x: -phi, y: 0, z:  1 },
  ].map(normalizeVec3)

  let edgeSq = Infinity
  for (let i = 0; i < vertices.length; i++) {
    for (let j = i + 1; j < vertices.length; j++) {
      edgeSq = Math.min(edgeSq, distSq(vertices[i], vertices[j]))
    }
  }

  const centers: Vec3[] = []
  const eps = edgeSq * 0.08
  for (let i = 0; i < vertices.length; i++) {
    for (let j = i + 1; j < vertices.length; j++) {
      if (Math.abs(distSq(vertices[i], vertices[j]) - edgeSq) > eps) continue
      for (let k = j + 1; k < vertices.length; k++) {
        if (Math.abs(distSq(vertices[i], vertices[k]) - edgeSq) > eps) continue
        if (Math.abs(distSq(vertices[j], vertices[k]) - edgeSq) > eps) continue
        centers.push(normalizeVec3({
          x: vertices[i].x + vertices[j].x + vertices[k].x,
          y: vertices[i].y + vertices[j].y + vertices[k].y,
          z: vertices[i].z + vertices[j].z + vertices[k].z,
        }))
      }
    }
  }

  const dirs = new Float32Array(centers.length * 3)
  for (let i = 0; i < centers.length; i++) {
    const b = i * 3
    dirs[b] = centers[i].x
    dirs[b + 1] = centers[i].y
    dirs[b + 2] = centers[i].z
  }
  return dirs
}

function assignVertexPanels(
  baseDir: Float32Array,
  panelDirs: Float32Array,
  vertexPanelDir: Float32Array,
  vertexPanelEdge: Float32Array,
  vertexPanelInterior: Float32Array,
  vertexPanelInset: Float32Array,
): void {
  const vertexCount = baseDir.length / 3
  const panelCount = panelDirs.length / 3
  for (let i = 0; i < vertexCount; i++) {
    const b = i * 3
    const x = baseDir[b]
    const y = baseDir[b + 1]
    const z = baseDir[b + 2]
    let best = -Infinity
    let second = -Infinity
    let bestIndex = 0
    for (let f = 0; f < panelCount; f++) {
      const fb = f * 3
      const dot = x * panelDirs[fb] + y * panelDirs[fb + 1] + z * panelDirs[fb + 2]
      if (dot > best) {
        second = best
        best = dot
        bestIndex = f
      } else if (dot > second) {
        second = dot
      }
    }
    const bestBase = bestIndex * 3
    vertexPanelDir[b] = panelDirs[bestBase]
    vertexPanelDir[b + 1] = panelDirs[bestBase + 1]
    vertexPanelDir[b + 2] = panelDirs[bestBase + 2]
    const gap = Math.max(0, best - second)
    vertexPanelEdge[i] = 1 - smoothstep(gap / COLLAPSE_EDGE_WIDTH)
    vertexPanelInterior[i] = smoothstep(gap / COLLAPSE_INTERIOR_WIDTH)
    vertexPanelInset[i] = 0.58 + hash01(bestIndex, 0x31c0ab) * 0.84
  }
}

function buildRefractionMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: false,
    depthWrite: true,
    depthTest: true,
    side: THREE.FrontSide,
    uniforms: {
      uEnv: { value: null },
      uTint: { value: new THREE.Color(0.96, 0.99, 1.0) },
      uIOR: { value: 1.52 },
      uReflect: { value: 0.06 },
      uDistortion: { value: 0.2 },
      uOpacity: { value: 0.82 },
      uChromatic: { value: 0.012 },
      uWater: { value: 0 },
      uTime: { value: 0 },
    },
    vertexShader: `
      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;
      varying vec3 vLocalPos;
      void main() {
        vLocalPos = position;
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vWorldPos = worldPos.xyz;
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: `
      uniform sampler2D uEnv;
      uniform vec3 uTint;
      uniform float uIOR;
      uniform float uReflect;
      uniform float uDistortion;
      uniform float uOpacity;
      uniform float uChromatic;
      uniform float uWater;
      uniform float uTime;
      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;
      varying vec3 vLocalPos;

      const float PI = 3.141592653589793;

      vec2 equirectUv(vec3 dir) {
        dir = normalize(dir);
        return vec2(atan(dir.z, dir.x) / (2.0 * PI) + 0.5,
                    asin(clamp(dir.y, -1.0, 1.0)) / PI + 0.5);
      }

      vec3 envSample(vec3 dir) {
        return texture2D(uEnv, equirectUv(dir)).rgb;
      }

      vec3 lensDir(vec3 I, vec3 N, float iorOffset, float water) {
        float ior = max(1.01, uIOR + iorOffset);
        vec3 local = normalize(vLocalPos);
        vec3 T = refract(I, N, 1.0 / ior);
        if (length(T) < 0.001) T = I;

        vec3 ripple = vec3(
          cos(local.z * 10.0 - local.y * 7.0 + uTime * 0.55),
          sin(local.x * 12.0 + local.z * 6.0 - uTime * 0.65),
          cos(local.y * 11.0 - local.x * 5.0 + uTime * 0.50)
        );
        vec3 intuitiveBend = normalize(I - N * (0.18 + uDistortion * 0.18)
          + ripple * water * (0.020 + uDistortion * 0.030));
        vec3 physicalHint = normalize(T - N * (0.045 + (ior - 1.0) * 0.05));
        return normalize(mix(physicalHint, intuitiveBend, 0.48));
      }

      void main() {
        vec3 V = normalize(cameraPosition - vWorldPos);
        vec3 I = -V;
        vec3 N = normalize(vWorldNormal);
        if (dot(N, V) < 0.0) N = -N;

        float water = step(0.5, uWater);
        vec3 local = normalize(vLocalPos);
        vec3 ripple = vec3(
          sin(local.y * 17.0 + local.z * 9.0 + uTime * 0.9),
          cos(local.z * 13.0 + local.x * 8.0 - uTime * 0.7),
          sin(local.x * 15.0 - local.y * 6.0 + uTime * 0.6)
        );
        vec3 glassWarp = local * (0.025 + uDistortion * 0.035);
        vec3 waterWarp = ripple * (0.035 + uDistortion * 0.070);
        N = normalize(N + mix(glassWarp, waterWarp, water));

        vec3 Rg = lensDir(I, N, 0.0, water);
        vec3 Rr = lensDir(I, N, uChromatic, water);
        vec3 Rb = lensDir(I, N, -uChromatic, water);

        vec3 refrCol;
        refrCol.r = envSample(Rr).r;
        refrCol.g = envSample(Rg).g;
        refrCol.b = envSample(Rb).b;
        refrCol *= uTint;

        float facing = clamp(dot(V, N), 0.0, 1.0);
        float fresnel = pow(1.0 - facing, 4.0);
        vec3 col = refrCol;

        float absorption = 1.0 - clamp(uOpacity, 0.0, 1.0);
        col = mix(col, uTint * col, 0.16 + absorption * 0.10);
        float refrLum = dot(refrCol, vec3(0.2126, 0.7152, 0.0722));
        float focusGlow = smoothstep(0.72, 1.18, refrLum) * pow(facing, 3.0);
        col += refrCol * focusGlow * (0.18 + water * 0.10);
        float rimSpec = smoothstep(0.018, 0.92, fresnel) * uReflect * (0.46 + water * 0.14);
        col += mix(uTint, vec3(1.0), 0.28) * rimSpec;
        float rimGlow = fresnel * (0.11 + water * 0.08);
        col += uTint * rimGlow;
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  })
}

function buildOilFilmMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    depthTest: true,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uIntensity: { value: 0 },
      uTime: { value: 0 },
    },
    vertexShader: `
      varying vec3 vWorldNormal;
      varying vec3 vViewDir;
      void main() {
        vec3 displaced = position * 1.006;
        vec4 worldPos = modelMatrix * vec4(displaced, 1.0);
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        vViewDir = normalize(cameraPosition - worldPos.xyz);
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: `
      uniform float uIntensity;
      uniform float uTime;
      varying vec3 vWorldNormal;
      varying vec3 vViewDir;
      void main() {
        float fresnel = pow(1.0 - abs(dot(normalize(vWorldNormal), normalize(vViewDir))), 1.25);
        float bands = fresnel * 9.0 + sin(vWorldNormal.y * 6.0 + uTime * 0.35) * 0.55;
        vec3 oil = 0.52 + 0.48 * cos(vec3(0.0, 2.1, 4.2) + bands + uTime * 0.22);
        oil = mix(oil, oil.bgr, smoothstep(0.35, 0.95, fresnel));
        float alpha = uIntensity * fresnel * (0.30 + fresnel * 0.58);
        gl_FragColor = vec4(oil * alpha, alpha);
      }
    `,
  })
}

function buildIronBumpMap(): THREE.CanvasTexture {
  const size = 512
  const canvas = document.createElement('canvas')
  canvas.width = size
  canvas.height = size
  const ctx = canvas.getContext('2d')!
  const image = ctx.createImageData(size, size)
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const n = metalNoise(x, y)
      const scratch = Math.sin(x * 0.19 + Math.sin(y * 0.037) * 8.0) * 0.5 + 0.5
      const grain = 0.42 + n * 0.40 + scratch * 0.18
      const v = Math.max(0, Math.min(255, Math.floor(grain * 255)))
      const i = (y * size + x) * 4
      image.data[i] = v
      image.data[i + 1] = v
      image.data[i + 2] = v
      image.data[i + 3] = 255
    }
  }
  ctx.putImageData(image, 0, 0)
  return configureSurfaceTexture(new THREE.CanvasTexture(canvas))
}

function buildIronRoughnessMap(): THREE.CanvasTexture {
  const size = 512
  const canvas = document.createElement('canvas')
  canvas.width = size
  canvas.height = size
  const ctx = canvas.getContext('2d')!
  const image = ctx.createImageData(size, size)
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const n = metalNoise(x + 97, y - 43)
      const brushed = Math.abs(Math.sin((x + y * 0.12) * 0.045))
      const rough = 0.42 + n * 0.30 + brushed * 0.20
      const v = Math.max(0, Math.min(255, Math.floor(rough * 255)))
      const i = (y * size + x) * 4
      image.data[i] = v
      image.data[i + 1] = v
      image.data[i + 2] = v
      image.data[i + 3] = 255
    }
  }
  ctx.putImageData(image, 0, 0)
  return configureSurfaceTexture(new THREE.CanvasTexture(canvas))
}

function configureSurfaceTexture(texture: THREE.CanvasTexture): THREE.CanvasTexture {
  texture.wrapS = THREE.RepeatWrapping
  texture.wrapT = THREE.RepeatWrapping
  texture.repeat.set(2.2, 1.4)
  texture.anisotropy = 8
  return texture
}

function metalNoise(x: number, y: number): number {
  const xi = Math.floor(x)
  const yi = Math.floor(y)
  let acc = 0
  let amp = 0.52
  let scale = 1
  for (let o = 0; o < 5; o++) {
    const sx = Math.floor(xi / scale)
    const sy = Math.floor(yi / scale)
    acc += (hash01(sx * 73856093 ^ sy * 19349663, 0x6d2b79 + o) - 0.5) * amp
    amp *= 0.56
    scale *= 2
  }
  return clamp01(0.5 + acc)
}

function normalizeVec3(v: Vec3): Vec3 {
  const inv = 1 / (Math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z) || 1)
  return { x: v.x * inv, y: v.y * inv, z: v.z * inv }
}

function distSq(a: Vec3, b: Vec3): number {
  const dx = a.x - b.x
  const dy = a.y - b.y
  const dz = a.z - b.z
  return dx * dx + dy * dy + dz * dz
}

function hash01(index: number, salt: number): number {
  let x = (index ^ salt) >>> 0
  x = Math.imul(x ^ (x >>> 16), 0x7feb352d)
  x = Math.imul(x ^ (x >>> 15), 0x846ca68b)
  x = (x ^ (x >>> 16)) >>> 0
  return x / 0xffffffff
}

function sphereWaveDirection(params: VisualParams, serial: number): Vec3 {
  const ec = params.eventCenters
  const center = serial % EVENT_CENTERS
  const b = center * 3
  const theta = ec[b]
    + serial * 0.61803398875 * Math.PI * 2
    + params.stateMean * 0.73
    + params.dominance * 0.41
  const phi = clamp01(ec[b + 1] / Math.PI)
  const z = clampSigned(Math.cos(phi * Math.PI + params.distribution * 0.37))
  const xy = Math.sqrt(Math.max(0, 1 - z * z))
  return {
    x: Math.cos(theta) * xy,
    y: z,
    z: Math.sin(theta) * xy,
  }
}

function createSphereWave(): Wave {
  return {
    x: 0, y: 1, z: 0,
    angle: 0, maxAngle: 0.001,
    amp: 0, speed: BASE_WAVE_ANGULAR_SPEED,
    rangeMinDot: 1,
    rangeMaxDot: 1,
    alive: false,
  }
}

function updateWaveRange(wave: Wave): void {
  const minAngle = Math.max(0, wave.angle - WAVE_FRONT_WIDTH * 3)
  const maxAngle = Math.min(Math.PI, wave.angle + WAVE_FRONT_WIDTH * 3)
  wave.rangeMinDot = Math.cos(maxAngle)
  wave.rangeMaxDot = Math.cos(minAngle)
}

function waveCooldownFromState(params: VisualParams): number {
  const pace = clamp01(
    params.activity * 0.36
    + params.event * 0.44
    + params.motion * 0.20,
  )
  return WAVE_COOLDOWN_MAX + (WAVE_COOLDOWN_MIN - WAVE_COOLDOWN_MAX) * pace
}

function clampSigned(v: number): number {
  return v < -1 ? -1 : v > 1 ? 1 : v
}

function fixedMaterialReflection(material: SphereMaterialMode): number {
  switch (material) {
    case 'iron': return 0.54
    case 'glass': return 0.78
    case 'water': return 0.64
    case 'chrome': return 0.92
    case 'default': return 0.55
  }
}

function fixedMaterialOpacity(material: SphereMaterialMode): number {
  switch (material) {
    case 'glass': return 0.90
    case 'water': return 0.86
    default: return 1
  }
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v
}

function clampInt(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v
}
