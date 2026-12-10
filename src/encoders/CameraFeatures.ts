import { clamp } from '../utils/math'

export const CAMERA_FEATURE_SAMPLE_STEP = 2

const MOTION_REFERENCE_DT = 1 / 30
const RGB_DISTANCE_MAX = Math.sqrt(3 * 255 * 255)
const MOTION_NOISE_FLOOR = 2 / 255
const MOTION_FULL_RESPONSE = 24 / 255
const HUE_BIN_COUNT = 6

export interface CameraFrameMetrics {
  luminance: number
  contrast: number
  saturation: number
  colorfulness: number
  hueRed: number
  hueYellow: number
  hueGreen: number
  hueCyan: number
  hueBlue: number
  hueMagenta: number
  hueDiversity: number
  motionEnergy: number
  motionCoverage: number
  motionCenterX: number
  motionCenterY: number
  motionDirectionX: number
  motionDirectionY: number
}

export interface LandmarkLike {
  readonly x: number
  readonly y: number
  readonly z?: number
}

export interface HandPoseMetrics {
  centerX: number
  centerY: number
  scale: number
  thumbExtension: number
  indexExtension: number
  middleExtension: number
  ringExtension: number
  pinkyExtension: number
  pinchDistance: number
  palmRollSin: number
  palmRollCos: number
  palmNormalZ: number
}

/** Stateful, allocation-free analysis of colour distribution and frame motion. */
export class CameraFrameAnalyzer {
  private readonly width: number
  private readonly height: number
  private readonly step: number
  private readonly sampleColumns: number
  private readonly sampleRows: number
  private readonly previousRgb: Uint8Array
  private readonly currentLuminance: Float32Array
  private readonly hueBins = new Float64Array(HUE_BIN_COUNT)
  private hasPreviousFrame = false

  constructor(width: number, height: number, step = CAMERA_FEATURE_SAMPLE_STEP) {
    this.width = width
    this.height = height
    this.step = step
    this.sampleColumns = Math.ceil(width / step)
    this.sampleRows = Math.ceil(height / step)
    this.previousRgb = new Uint8Array(this.sampleColumns * this.sampleRows * 3)
    this.currentLuminance = new Float32Array(this.sampleColumns * this.sampleRows)
  }

  reset(): void {
    this.previousRgb.fill(0)
    this.currentLuminance.fill(0)
    this.hasPreviousFrame = false
  }

  analyze(data: Uint8ClampedArray, frameDt = MOTION_REFERENCE_DT): CameraFrameMetrics {
    const expectedLength = this.width * this.height * 4
    if (data.length !== expectedLength) {
      throw new Error(`Camera frame has ${data.length} values; expected ${expectedLength}`)
    }

    const timeScale = MOTION_REFERENCE_DT / clamp(frameDt, 1 / 120, 0.2)
    this.hueBins.fill(0)
    let sampleIndex = 0
    let sampleCount = 0
    let luminanceSum = 0
    let luminanceSqSum = 0
    let saturationSum = 0
    let chromaSum = 0
    let motionSqSum = 0
    let motionCoverageSum = 0
    let motionWeightSum = 0
    let motionXSum = 0
    let motionYSum = 0
    let flowXX = 0
    let flowXY = 0
    let flowYY = 0
    let flowXT = 0
    let flowYT = 0

    for (let sampleY = 0; sampleY < this.sampleRows; sampleY++) {
      const y = sampleY * this.step
      for (let sampleX = 0; sampleX < this.sampleColumns; sampleX++) {
        const x = sampleX * this.step
        const pixel = (y * this.width + x) * 4
        const r8 = data[pixel]
        const g8 = data[pixel + 1]
        const b8 = data[pixel + 2]
        const r = r8 / 255
        const g = g8 / 255
        const b = b8 / 255
        const luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
        const maxChannel = Math.max(r, g, b)
        const minChannel = Math.min(r, g, b)
        const chroma = maxChannel - minChannel
        const saturation = maxChannel > 0 ? chroma / maxChannel : 0

        luminanceSum += luminance
        luminanceSqSum += luminance * luminance
        saturationSum += saturation
        chromaSum += chroma
        addHueContribution(this.hueBins, r, g, b, maxChannel, chroma)
        this.currentLuminance[sampleIndex] = luminance

        sampleIndex++
        sampleCount++
      }
    }

    sampleIndex = 0
    for (let sampleY = 0; sampleY < this.sampleRows; sampleY++) {
      const y = sampleY * this.step
      const ny = 1 - (y / Math.max(1, this.height - 1)) * 2
      for (let sampleX = 0; sampleX < this.sampleColumns; sampleX++) {
        const x = sampleX * this.step
        const pixel = (y * this.width + x) * 4
        const r8 = data[pixel]
        const g8 = data[pixel + 1]
        const b8 = data[pixel + 2]

        const previousBase = sampleIndex * 3
        if (this.hasPreviousFrame) {
          const dr = r8 - this.previousRgb[previousBase]
          const dg = g8 - this.previousRgb[previousBase + 1]
          const db = b8 - this.previousRgb[previousBase + 2]
          const difference = clamp(
            Math.sqrt(dr * dr + dg * dg + db * db) / RGB_DISTANCE_MAX * timeScale,
            0,
            1,
          )
          const motionWeight = smoothRange(difference, MOTION_NOISE_FLOOR, MOTION_FULL_RESPONSE)
          const nx = (x / Math.max(1, this.width - 1)) * 2 - 1
          motionSqSum += difference * difference
          motionCoverageSum += motionWeight
          motionWeightSum += difference
          motionXSum += difference * nx
          motionYSum += difference * ny

          if (
            sampleX > 0
            && sampleX < this.sampleColumns - 1
            && sampleY > 0
            && sampleY < this.sampleRows - 1
            && motionWeight > 0
          ) {
            const gradientX = (
              this.currentLuminance[sampleIndex + 1]
              - this.currentLuminance[sampleIndex - 1]
            ) * 0.5
            const gradientY = (
              this.currentLuminance[sampleIndex + this.sampleColumns]
              - this.currentLuminance[sampleIndex - this.sampleColumns]
            ) * 0.5
            const previousLuminance = (
              0.2126 * this.previousRgb[previousBase]
              + 0.7152 * this.previousRgb[previousBase + 1]
              + 0.0722 * this.previousRgb[previousBase + 2]
            ) / 255
            const gradientT = this.currentLuminance[sampleIndex] - previousLuminance
            flowXX += gradientX * gradientX * motionWeight
            flowXY += gradientX * gradientY * motionWeight
            flowYY += gradientY * gradientY * motionWeight
            flowXT += gradientX * gradientT * motionWeight
            flowYT += gradientY * gradientT * motionWeight
          }
        }

        this.previousRgb[previousBase] = r8
        this.previousRgb[previousBase + 1] = g8
        this.previousRgb[previousBase + 2] = b8
        sampleIndex++
      }
    }

    const invCount = 1 / Math.max(1, sampleCount)
    const luminance = luminanceSum * invCount
    const variance = Math.max(0, luminanceSqSum * invCount - luminance * luminance)
    const motionRms = Math.sqrt(motionSqSum * invCount)
    const motionEnergy = this.hasPreviousFrame ? 1 - Math.exp(-motionRms * 5) : 0
    const motionCoverage = this.hasPreviousFrame ? motionCoverageSum * invCount : 0
    let motionCenterX = 0
    let motionCenterY = 0
    let motionDirectionX = 0
    let motionDirectionY = 0

    if (motionEnergy > 0.01 && motionWeightSum > 1e-6) {
      motionCenterX = clamp(motionXSum / motionWeightSum, -1, 1)
      motionCenterY = clamp(motionYSum / motionWeightSum, -1, 1)
    }

    if (this.hasPreviousFrame && motionEnergy > 0.01) {
      const trace = flowXX + flowYY
      const regularization = trace * 0.001 + 1e-6
      const a = flowXX + regularization
      const c = flowYY + regularization
      const determinant = a * c - flowXY * flowXY
      if (determinant > 1e-12) {
        const flowX = (-flowXT * c + flowXY * flowYT) / determinant
        const flowY = (flowXY * flowXT - a * flowYT) / determinant
        const response = clamp(motionEnergy * 4, 0, 1)
        motionDirectionX = Math.tanh(flowX * timeScale * 1.5) * response
        motionDirectionY = -Math.tanh(flowY * timeScale * 1.5) * response
      }
    }

    const normalizedHues = normalizeHueBins(this.hueBins, chromaSum)
    this.hasPreviousFrame = true

    return {
      luminance,
      contrast: clamp(Math.sqrt(variance) * 2, 0, 1),
      saturation: saturationSum * invCount,
      colorfulness: chromaSum * invCount,
      hueRed: normalizedHues[0],
      hueYellow: normalizedHues[1],
      hueGreen: normalizedHues[2],
      hueCyan: normalizedHues[3],
      hueBlue: normalizedHues[4],
      hueMagenta: normalizedHues[5],
      hueDiversity: normalizedHueDiversity(normalizedHues),
      motionEnergy,
      motionCoverage,
      motionCenterX,
      motionCenterY,
      motionDirectionX,
      motionDirectionY,
    }
  }
}

export function extractHandPose(
  imageLandmarks: readonly LandmarkLike[],
  worldLandmarks: readonly LandmarkLike[],
): HandPoseMetrics {
  if (imageLandmarks.length !== 21 || worldLandmarks.length !== 21) {
    throw new Error(
      `Hand pose requires 21 image and 21 world landmarks; received ${imageLandmarks.length} and ${worldLandmarks.length}`,
    )
  }

  let centerX = 0
  let centerY = 0
  for (const landmark of imageLandmarks) {
    centerX += landmark.x
    centerY += landmark.y
  }
  centerX = centerX / imageLandmarks.length * 2 - 1
  centerY = 1 - centerY / imageLandmarks.length * 2

  const palmLength = distance2d(imageLandmarks[0], imageLandmarks[9])
  const palmWidth = distance2d(imageLandmarks[5], imageLandmarks[17])

  const worldPalmLength = distance3d(worldLandmarks[0], worldLandmarks[9])
  const worldPalmWidth = distance3d(worldLandmarks[5], worldLandmarks[17])
  const palmReference = (worldPalmLength + worldPalmWidth) * 0.5
  const tipDistance = distance3d(worldLandmarks[4], worldLandmarks[8])
  const pinchDistance = tipDistance / (tipDistance + palmReference + Number.EPSILON)

  const rollX = imageLandmarks[9].x - imageLandmarks[0].x
  const rollY = imageLandmarks[0].y - imageLandmarks[9].y
  const inverseRollLength = 1 / Math.max(Math.hypot(rollX, rollY), Number.EPSILON)

  const palmNormalZ = normalizedCrossZ(
    worldLandmarks[0],
    worldLandmarks[5],
    worldLandmarks[17],
  )

  return {
    centerX: clamp(centerX, -1, 1),
    centerY: clamp(centerY, -1, 1),
    scale: clamp((palmLength + palmWidth) * 2.2, 0, 1),
    thumbExtension: average(
      jointStraightness(worldLandmarks[1], worldLandmarks[2], worldLandmarks[3]),
      jointStraightness(worldLandmarks[2], worldLandmarks[3], worldLandmarks[4]),
    ),
    indexExtension: fingerExtension(worldLandmarks, 5, 6, 7, 8),
    middleExtension: fingerExtension(worldLandmarks, 9, 10, 11, 12),
    ringExtension: fingerExtension(worldLandmarks, 13, 14, 15, 16),
    pinkyExtension: fingerExtension(worldLandmarks, 17, 18, 19, 20),
    pinchDistance,
    palmRollSin: rollY * inverseRollLength,
    palmRollCos: rollX * inverseRollLength,
    palmNormalZ,
  }
}

function addHueContribution(
  bins: Float64Array,
  r: number,
  g: number,
  b: number,
  maxChannel: number,
  chroma: number,
): void {
  if (chroma <= 1e-6) return
  let hueSector: number
  if (maxChannel === r) hueSector = ((g - b) / chroma + 6) % 6
  else if (maxChannel === g) hueSector = (b - r) / chroma + 2
  else hueSector = (r - g) / chroma + 4

  const lower = Math.floor(hueSector) % HUE_BIN_COUNT
  const fraction = hueSector - Math.floor(hueSector)
  bins[lower] += chroma * (1 - fraction)
  bins[(lower + 1) % HUE_BIN_COUNT] += chroma * fraction
}

function normalizeHueBins(bins: Float64Array, chromaSum: number): Float64Array {
  if (chromaSum <= 1e-6) {
    bins.fill(0)
    return bins
  }
  const inv = 1 / chromaSum
  for (let i = 0; i < bins.length; i++) bins[i] *= inv
  return bins
}

function normalizedHueDiversity(bins: Float64Array): number {
  let entropy = 0
  for (const value of bins) {
    if (value > 1e-8) entropy -= value * Math.log(value)
  }
  return clamp(entropy / Math.log(HUE_BIN_COUNT), 0, 1)
}

function fingerExtension(
  landmarks: readonly LandmarkLike[],
  mcp: number,
  pip: number,
  dip: number,
  tip: number,
): number {
  return average(
    jointStraightness(landmarks[mcp], landmarks[pip], landmarks[dip]),
    jointStraightness(landmarks[pip], landmarks[dip], landmarks[tip]),
  )
}

function jointStraightness(a: LandmarkLike, b: LandmarkLike, c: LandmarkLike): number {
  const abx = a.x - b.x
  const aby = a.y - b.y
  const abz = (a.z ?? 0) - (b.z ?? 0)
  const cbx = c.x - b.x
  const cby = c.y - b.y
  const cbz = (c.z ?? 0) - (b.z ?? 0)
  const denom = Math.hypot(abx, aby, abz) * Math.hypot(cbx, cby, cbz)
  if (denom <= 1e-8) return 0
  const cosine = clamp((abx * cbx + aby * cby + abz * cbz) / denom, -1, 1)
  return (1 - cosine) * 0.5
}

function distance2d(a: LandmarkLike, b: LandmarkLike): number {
  return Math.hypot(a.x - b.x, a.y - b.y)
}

function distance3d(a: LandmarkLike, b: LandmarkLike): number {
  return Math.hypot(
    a.x - b.x,
    a.y - b.y,
    (a.z ?? 0) - (b.z ?? 0),
  )
}

function normalizedCrossZ(
  origin: LandmarkLike,
  first: LandmarkLike,
  second: LandmarkLike,
): number {
  const ax = first.x - origin.x
  const ay = first.y - origin.y
  const az = (first.z ?? 0) - (origin.z ?? 0)
  const bx = second.x - origin.x
  const by = second.y - origin.y
  const bz = (second.z ?? 0) - (origin.z ?? 0)
  const crossX = ay * bz - az * by
  const crossY = az * bx - ax * bz
  const crossZ = ax * by - ay * bx
  const length = Math.hypot(crossX, crossY, crossZ)
  return clamp(crossZ / Math.max(length, Number.EPSILON), -1, 1)
}

function average(a: number, b: number): number {
  return (a + b) * 0.5
}

function smoothRange(value: number, edge0: number, edge1: number): number {
  const t = clamp((value - edge0) / (edge1 - edge0), 0, 1)
  return t * t * (3 - 2 * t)
}
