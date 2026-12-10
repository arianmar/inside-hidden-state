import { AppConfig } from '../app/AppConfig'
import type { HiddenStateVector } from '../types/core'
import { clamp } from '../utils/math'

export const EVENT_CENTERS = 4

export interface VisualParams {
  activity: number
  change: number
  event: number
  pulse: number
  motion: number
  spread: number
  deformation: number
  wave: number
  spike: number
  dent: number
  jitter: number
  opacity: number
  dominance: number
  distribution: number
  stateMean: number
  /** Four hidden-state-derived positions: [theta, phi, strength] x 4. */
  readonly eventCenters: Float32Array
}

export interface AudioParams {
  amplitude: number
  fundamentalFreq: number
  filterCutoff: number
  resonance: number
  noiseAmount: number
  pulseAmount: number
  pulseRate: number
  reverbAmount: number
  wobbleAmount: number
  subAmount: number
}

export interface MappedState {
  visual: VisualParams
  audio: AudioParams
}

export interface StateDebugSnapshot {
  magnitude: number
  mean: number
  deviation: number
  change: number
  event: number
  activity: number
  stability: number
  dominance: number
  distribution: number
  projectionStrength: number
}

interface Aggregates {
  magnitude: number
  meanSigned: number
  deviation: number
  change: number
  positiveMass: number
  negativeMass: number
  dominance: number
  distribution: number
  projectionStrength: number
}

type ScalarVisualParams = Omit<VisualParams, 'eventCenters'>

const TAU_FAST = 0.08
const TAU_MEDIUM = 0.18
const TAU_SLOW = 0.38
const TAU_CENTER = 0.32
const GOLDEN_ANGLE = 2.399963229728653

const ZERO_VISUAL: ScalarVisualParams = {
  activity: 0,
  change: 0,
  event: 0,
  pulse: 0,
  motion: 0,
  spread: 0,
  deformation: 0,
  wave: 0,
  spike: 0,
  dent: 0,
  jitter: 0,
  opacity: 1,
  dominance: 0,
  distribution: 0,
  stateMean: 0.5,
}

const ZERO_AUDIO: AudioParams = {
  amplitude: 0,
  fundamentalFreq: 82,
  filterCutoff: 900,
  resonance: 0,
  noiseAmount: 0,
  pulseAmount: 0,
  pulseRate: 0.25,
  reverbAmount: 0.08,
  wobbleAmount: 0,
  subAmount: 0,
}

/**
 * Reduces the recurrent state to stable audiovisual controls. This class has
 * no access to camera data or UI settings: every target value below is a
 * deterministic function of the current and previous hidden state.
 */
export class StateMapper {
  private readonly previousHidden = new Float32Array(AppConfig.hiddenSize)
  private readonly eventCenters = new Float32Array(EVENT_CENTERS * 3)
  private visual: ScalarVisualParams = { ...ZERO_VISUAL }
  private audio: AudioParams = { ...ZERO_AUDIO }
  private previousChange = 0
  private lastAggregates: Aggregates = zeroAggregates()

  constructor() {
    this.seedEventCenters()
  }

  map(hidden: HiddenStateVector, dt: number): MappedState {
    if (hidden.length !== AppConfig.hiddenSize) {
      throw new Error(`StateMapper expected ${AppConfig.hiddenSize} values; received ${hidden.length}`)
    }

    const safeDt = clamp(dt, 1 / 240, 0.1)
    const aggregates = buildAggregates(hidden, this.previousHidden, safeDt)
    const changeRise = Math.max(0, aggregates.change - this.previousChange)
    const event = clamp(aggregates.change * 0.48 + changeRise * 1.35, 0, 1)
    const stateMean = clamp(aggregates.meanSigned * 0.5 + 0.5, 0, 1)

    const targetVisual: ScalarVisualParams = {
      activity: clamp(aggregates.magnitude * 2.35 + aggregates.change * 0.52, 0, 1),
      change: aggregates.change,
      event,
      pulse: clamp(
        Math.abs(aggregates.meanSigned) * 1.45
        + aggregates.projectionStrength * 0.62,
        0,
        1,
      ),
      motion: clamp(aggregates.magnitude * 1.25 + aggregates.change * 0.72, 0, 1),
      spread: clamp(aggregates.deviation * 2.0 + aggregates.distribution * 0.28, 0, 1),
      deformation: clamp(
        aggregates.deviation * 2.15
        + aggregates.projectionStrength * 0.38
        + event * 0.20,
        0,
        1,
      ),
      wave: clamp(
        aggregates.change * 0.58
        + aggregates.projectionStrength * 0.48
        + aggregates.deviation * 0.55,
        0,
        1,
      ),
      spike: clamp(
        aggregates.positiveMass * 3.0
        + aggregates.dominance * 0.25
        + event * 0.30,
        0,
        1,
      ),
      dent: clamp(
        aggregates.negativeMass * 3.0
        + aggregates.distribution * 0.18
        + event * 0.30,
        0,
        1,
      ),
      jitter: clamp(
        aggregates.change * 0.52
        + aggregates.deviation * 1.15
        + event * 0.25,
        0,
        1,
      ),
      opacity: clamp(1 - aggregates.change * 0.16, 0.78, 1),
      dominance: aggregates.dominance,
      distribution: aggregates.distribution,
      stateMean,
    }

    const targetAudio: AudioParams = {
      amplitude: targetVisual.activity,
      fundamentalFreq: 48 + stateMean * 112 + aggregates.magnitude * 170,
      filterCutoff: 220 + clamp(
        stateMean * 0.42
        + aggregates.projectionStrength * 0.36
        + aggregates.deviation * 0.62,
        0,
        1,
      ) * 9000,
      resonance: clamp(aggregates.dominance * 0.72 + aggregates.change * 0.38, 0, 1),
      noiseAmount: clamp(aggregates.deviation * 1.8 + aggregates.change * 0.34, 0, 1),
      pulseAmount: event,
      pulseRate: 0.25 + event * 2.1 + aggregates.dominance * 0.55,
      reverbAmount: clamp(0.08 + aggregates.distribution * 0.62, 0, 1),
      wobbleAmount: clamp(
        aggregates.projectionStrength * 0.70 + aggregates.change * 0.36,
        0,
        1,
      ),
      subAmount: clamp(
        aggregates.negativeMass * 3.2 + aggregates.dominance * 0.24,
        0,
        1,
      ),
    }

    smoothVisual(this.visual, targetVisual, safeDt)
    smoothAudio(this.audio, targetAudio, safeDt)
    this.updateEventCenters(hidden, aggregates, safeDt)

    this.previousHidden.set(hidden)
    this.previousChange = aggregates.change
    this.lastAggregates = aggregates
    return this.getCurrent()
  }

  getCurrent(): MappedState {
    return {
      visual: { ...this.visual, eventCenters: this.eventCenters },
      audio: { ...this.audio },
    }
  }

  getDebug(): StateDebugSnapshot {
    return {
      magnitude: this.lastAggregates.magnitude,
      mean: this.visual.stateMean,
      deviation: this.lastAggregates.deviation,
      change: this.lastAggregates.change,
      event: this.visual.event,
      activity: this.visual.activity,
      stability: 1 - this.lastAggregates.change,
      dominance: this.lastAggregates.dominance,
      distribution: this.lastAggregates.distribution,
      projectionStrength: this.lastAggregates.projectionStrength,
    }
  }

  reset(): void {
    this.previousHidden.fill(0)
    this.seedEventCenters()
    Object.assign(this.visual, ZERO_VISUAL)
    Object.assign(this.audio, ZERO_AUDIO)
    this.previousChange = 0
    this.lastAggregates = zeroAggregates()
  }

  private seedEventCenters(): void {
    for (let group = 0; group < EVENT_CENTERS; group++) {
      const base = group * 3
      this.eventCenters[base] = group / EVENT_CENTERS * Math.PI * 2
      this.eventCenters[base + 1] = Math.PI * 0.5
      this.eventCenters[base + 2] = 0
    }
  }

  private updateEventCenters(
    hidden: HiddenStateVector,
    aggregates: Aggregates,
    dt: number,
  ): void {
    const groupSize = Math.floor(hidden.length / EVENT_CENTERS)
    for (let group = 0; group < EVENT_CENTERS; group++) {
      const index = group * groupSize
      const theta = ((hidden[index] ?? 0) + 1) * Math.PI
      const phi = ((hidden[index + 1] ?? 0) + 1) * Math.PI * 0.5
      const strength = clamp(
        Math.abs(hidden[index + 2] ?? 0) * 2.0
        + aggregates.change * 0.45
        + aggregates.dominance * 0.18,
        0,
        1,
      )
      const base = group * 3
      this.eventCenters[base] = smoothAngle(
        this.eventCenters[base],
        theta,
        dt,
        TAU_CENTER,
      )
      this.eventCenters[base + 1] = expSmooth(
        this.eventCenters[base + 1],
        phi,
        dt,
        TAU_CENTER,
      )
      this.eventCenters[base + 2] = expSmooth(
        this.eventCenters[base + 2],
        strength,
        dt,
        TAU_FAST,
      )
    }
  }
}

function buildAggregates(
  hidden: HiddenStateVector,
  previous: Float32Array,
  dt: number,
): Aggregates {
  const n = hidden.length
  let sum = 0
  let sumSquares = 0
  let sumAbs = 0
  let positiveSum = 0
  let negativeSum = 0
  let differenceSum = 0
  let maxAbs = 0
  let activeDimensions = 0
  let projectionX = 0
  let projectionY = 0

  for (let i = 0; i < n; i++) {
    const value = hidden[i]
    const absValue = Math.abs(value)
    sum += value
    sumSquares += value * value
    sumAbs += absValue
    if (value >= 0) positiveSum += value
    else negativeSum -= value
    differenceSum += Math.abs(value - previous[i])
    maxAbs = Math.max(maxAbs, absValue)
    if (absValue > 0.035) activeDimensions++

    const phase = (i + 1) * GOLDEN_ANGLE
    projectionX += value * Math.cos(phase)
    projectionY += value * Math.sin(phase)
  }

  const meanSigned = sum / n
  const meanSquare = sumSquares / n
  const magnitude = clamp(Math.sqrt(meanSquare), 0, 1)
  const deviation = clamp(Math.sqrt(Math.max(0, meanSquare - meanSigned * meanSigned)), 0, 1)
  const deltaPerSecond = differenceSum / n / dt
  const change = clamp(1 - Math.exp(-deltaPerSecond * 0.62), 0, 1)
  const projectionScale = 1 / Math.sqrt(n)

  return {
    magnitude,
    meanSigned,
    deviation,
    change,
    positiveMass: clamp(positiveSum / n, 0, 1),
    negativeMass: clamp(negativeSum / n, 0, 1),
    dominance: sumAbs > 1e-8 ? clamp(maxAbs / sumAbs * 4, 0, 1) : 0,
    distribution: clamp(activeDimensions / Math.max(1, n * 0.65), 0, 1),
    projectionStrength: clamp(Math.hypot(projectionX, projectionY) * projectionScale * 1.8, 0, 1),
  }
}

function smoothVisual(
  current: ScalarVisualParams,
  target: ScalarVisualParams,
  dt: number,
): void {
  current.activity = expSmooth(current.activity, target.activity, dt, TAU_MEDIUM)
  current.change = expSmooth(current.change, target.change, dt, TAU_FAST)
  current.event = expSmooth(current.event, target.event, dt, TAU_FAST)
  current.pulse = expSmooth(current.pulse, target.pulse, dt, TAU_MEDIUM)
  current.motion = expSmooth(current.motion, target.motion, dt, TAU_MEDIUM)
  current.spread = expSmooth(current.spread, target.spread, dt, TAU_MEDIUM)
  current.deformation = expSmooth(current.deformation, target.deformation, dt, TAU_MEDIUM)
  current.wave = expSmooth(current.wave, target.wave, dt, TAU_MEDIUM)
  current.spike = expSmooth(current.spike, target.spike, dt, TAU_FAST)
  current.dent = expSmooth(current.dent, target.dent, dt, TAU_FAST)
  current.jitter = expSmooth(current.jitter, target.jitter, dt, TAU_FAST)
  current.opacity = expSmooth(current.opacity, target.opacity, dt, TAU_SLOW)
  current.dominance = expSmooth(current.dominance, target.dominance, dt, TAU_MEDIUM)
  current.distribution = expSmooth(current.distribution, target.distribution, dt, TAU_MEDIUM)
  current.stateMean = expSmooth(current.stateMean, target.stateMean, dt, TAU_MEDIUM)
}

function smoothAudio(current: AudioParams, target: AudioParams, dt: number): void {
  current.amplitude = expSmooth(current.amplitude, target.amplitude, dt, TAU_MEDIUM)
  current.fundamentalFreq = expSmooth(current.fundamentalFreq, target.fundamentalFreq, dt, TAU_SLOW)
  current.filterCutoff = expSmooth(current.filterCutoff, target.filterCutoff, dt, TAU_SLOW)
  current.resonance = expSmooth(current.resonance, target.resonance, dt, TAU_MEDIUM)
  current.noiseAmount = expSmooth(current.noiseAmount, target.noiseAmount, dt, TAU_MEDIUM)
  current.pulseAmount = expSmooth(current.pulseAmount, target.pulseAmount, dt, TAU_FAST)
  current.pulseRate = expSmooth(current.pulseRate, target.pulseRate, dt, TAU_MEDIUM)
  current.reverbAmount = expSmooth(current.reverbAmount, target.reverbAmount, dt, TAU_SLOW)
  current.wobbleAmount = expSmooth(current.wobbleAmount, target.wobbleAmount, dt, TAU_MEDIUM)
  current.subAmount = expSmooth(current.subAmount, target.subAmount, dt, TAU_SLOW)
}

function smoothAngle(current: number, target: number, dt: number, tau: number): number {
  const fullTurn = Math.PI * 2
  let delta = (target - current) % fullTurn
  if (delta > Math.PI) delta -= fullTurn
  if (delta < -Math.PI) delta += fullTurn
  return (current + delta * smoothingFactor(dt, tau) + fullTurn) % fullTurn
}

function expSmooth(current: number, target: number, dt: number, tau: number): number {
  return current + (target - current) * smoothingFactor(dt, tau)
}

function smoothingFactor(dt: number, tau: number): number {
  return 1 - Math.exp(-dt / tau)
}

function zeroAggregates(): Aggregates {
  return {
    magnitude: 0,
    meanSigned: 0,
    deviation: 0,
    change: 0,
    positiveMass: 0,
    negativeMass: 0,
    dominance: 0,
    distribution: 0,
    projectionStrength: 0,
  }
}
