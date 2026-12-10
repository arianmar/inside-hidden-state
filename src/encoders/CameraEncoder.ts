import type {
  HandLandmarker,
  HandLandmarkerResult,
} from '@mediapipe/tasks-vision'
import type { IEncoder, EncoderType } from './EncoderBase'
import type { FeatureVector } from '../types/core'
import type { CameraFrame, CameraInput } from '../inputs/CameraInput'
import {
  CAMERA_ANALYSIS_HEIGHT,
  CAMERA_ANALYSIS_WIDTH,
} from '../inputs/CameraInput'
import {
  CAMERA_FEATURE_SIZE,
  CAMERA_FEATURES,
  CAMERA_HAND_FEATURE_SIZE,
  CAMERA_HAND_FEATURE_START,
} from '../fusion/FeatureLayout'
import { clamp } from '../utils/math'
import { Logger } from '../utils/Logger'
import {
  CameraFrameAnalyzer,
  extractHandPose,
} from './CameraFeatures'

const HAND_ANALYSIS_INTERVAL_MS = 1000 / 15
const HAND_SMOOTH_TAU_SECONDS = 0.10
const HAND_MODEL_PATH = appAssetPath('models/hand_landmarker.task')
const MEDIAPIPE_WASM_PATH = appAssetPath('mediapipe-wasm')
const HAND_LANDMARK_COUNT = 21
const HAND_LANDMARK_COMPONENTS = 3

export type HandTrackerStatus = 'idle' | 'loading' | 'ready' | 'error'

/** Read-only view of the exact camera frame and MediaPipe result used by the encoder. */
export interface CameraDebugSnapshot {
  readonly active: boolean
  readonly frame: CameraFrame | null
  readonly handTrackerStatus: HandTrackerStatus
  readonly handLandmarks: Float32Array
  readonly handLandmarkCount: number
  readonly handDetectionFrameSequence: number
  readonly cameraAnalysisCpuMs: number
  readonly handInferenceCpuMs: number
}

export class CameraEncoder implements IEncoder {
  readonly type: EncoderType = 'camera'
  readonly outputSize = CAMERA_FEATURE_SIZE

  private readonly input: CameraInput
  private readonly out = new Float32Array(CAMERA_FEATURE_SIZE)
  private readonly analyzer = new CameraFrameAnalyzer(
    CAMERA_ANALYSIS_WIDTH,
    CAMERA_ANALYSIS_HEIGHT,
  )
  private readonly handCurrent = new Float32Array(CAMERA_HAND_FEATURE_SIZE)
  private readonly handTarget = new Float32Array(CAMERA_HAND_FEATURE_SIZE)
  private previousDetectedCenterX = 0
  private previousDetectedCenterY = 0
  private previousDetectionTimestampMs = 0
  private lastDetectionTimestampMs = -Infinity
  private lastFrameSequence = 0
  private lastFrameTimestampMs = 0
  private inputWasActive = false
  private _hasFreshInput = false
  private handLandmarker: HandLandmarker | null = null
  private handInit: Promise<void> | null = null
  private handTrackerStatus: HandTrackerStatus = 'idle'
  private readonly debugLandmarks = new Float32Array(
    HAND_LANDMARK_COUNT * HAND_LANDMARK_COMPONENTS,
  )
  private readonly debugSnapshot: {
    active: boolean
    frame: CameraFrame | null
    handTrackerStatus: HandTrackerStatus
    handLandmarks: Float32Array
    handLandmarkCount: number
    handDetectionFrameSequence: number
    cameraAnalysisCpuMs: number
    handInferenceCpuMs: number
  } = {
    active: false,
    frame: null,
    handTrackerStatus: 'idle',
    handLandmarks: this.debugLandmarks,
    handLandmarkCount: 0,
    handDetectionFrameSequence: 0,
    cameraAnalysisCpuMs: 0,
    handInferenceCpuMs: 0,
  }
  private disposed = false

  constructor(input: CameraInput) {
    this.input = input
  }

  isActive(): boolean {
    return this.input.isActive()
  }

  get hasFreshInput(): boolean {
    return this._hasFreshInput
  }

  getDebugSnapshot(): CameraDebugSnapshot {
    this.debugSnapshot.active = this.input.isActive()
    this.debugSnapshot.handTrackerStatus = this.handTrackerStatus
    return this.debugSnapshot
  }

  encode(): FeatureVector {
    this._hasFreshInput = false
    if (!this.input.isActive()) {
      if (this.inputWasActive) this.resetFrameState()
      this.inputWasActive = false
      this.debugSnapshot.active = false
      this.clearOutput()
      return this.out
    }
    if (!this.inputWasActive) {
      this.resetFrameState()
      this.inputWasActive = true
    }
    this.ensureHandLandmarker()

    const frame = this.input.getLatestFrame()
    if (!frame || frame.sequence === this.lastFrameSequence) return this.out

    const frameDt = this.lastFrameTimestampMs > 0
      ? clamp((frame.timestampMs - this.lastFrameTimestampMs) / 1000, 1 / 120, 0.2)
      : 1 / 30
    this.lastFrameTimestampMs = frame.timestampMs
    this.lastFrameSequence = frame.sequence
    this._hasFreshInput = true

    const analysisStart = performance.now()
    const image = this.analyzer.analyze(frame.image.data, frameDt)
    this.debugSnapshot.cameraAnalysisCpuMs = performance.now() - analysisStart
    this.debugSnapshot.frame = frame
    this.writeImageFeatures(image)
    this.updateHandTarget(frame.timestampMs, frame.sequence)
    this.smoothAndWriteHandFeatures(frameDt)
    return this.out
  }

  reset(): void {
    this.resetFrameState()
    this.clearOutput()
    this.inputWasActive = this.input.isActive()
  }

  dispose(): void {
    this.disposed = true
    this.handLandmarker?.close()
    this.handLandmarker = null
    void this.handInit?.then(() => {
      if (this.disposed) {
        this.handLandmarker?.close()
        this.handLandmarker = null
      }
    })
  }

  private async initializeHandLandmarker(): Promise<void> {
    const { FilesetResolver, HandLandmarker } = await import('@mediapipe/tasks-vision')
    const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_PATH)
    const handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: HAND_MODEL_PATH,
        delegate: 'CPU',
      },
      runningMode: 'VIDEO',
      numHands: 1,
      minHandDetectionConfidence: 0.5,
      minHandPresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    })
    if (this.disposed) {
      handLandmarker.close()
      return
    }
    this.handLandmarker = handLandmarker
    this.handTrackerStatus = 'ready'
    Logger.info('local hand landmark model ready')
  }

  private ensureHandLandmarker(): void {
    if (this.handLandmarker || this.handInit || this.disposed) return
    this.handTrackerStatus = 'loading'
    this.handInit = this.initializeHandLandmarker().catch(error => {
      this.handTrackerStatus = 'error'
      Logger.error('local hand landmark model failed to initialise', error)
    })
  }

  private writeImageFeatures(image: ReturnType<CameraFrameAnalyzer['analyze']>): void {
    this.out[CAMERA_FEATURES.luminance] = image.luminance
    this.out[CAMERA_FEATURES.contrast] = image.contrast
    this.out[CAMERA_FEATURES.saturation] = image.saturation
    this.out[CAMERA_FEATURES.colorfulness] = image.colorfulness
    this.out[CAMERA_FEATURES.hueRed] = image.hueRed
    this.out[CAMERA_FEATURES.hueYellow] = image.hueYellow
    this.out[CAMERA_FEATURES.hueGreen] = image.hueGreen
    this.out[CAMERA_FEATURES.hueCyan] = image.hueCyan
    this.out[CAMERA_FEATURES.hueBlue] = image.hueBlue
    this.out[CAMERA_FEATURES.hueMagenta] = image.hueMagenta
    this.out[CAMERA_FEATURES.hueDiversity] = image.hueDiversity
    this.out[CAMERA_FEATURES.motionEnergy] = image.motionEnergy
    this.out[CAMERA_FEATURES.motionCoverage] = image.motionCoverage
    this.out[CAMERA_FEATURES.motionCenterX] = image.motionCenterX
    this.out[CAMERA_FEATURES.motionCenterY] = image.motionCenterY
    this.out[CAMERA_FEATURES.motionDirectionX] = image.motionDirectionX
    this.out[CAMERA_FEATURES.motionDirectionY] = image.motionDirectionY
  }

  private updateHandTarget(timestampMs: number, frameSequence: number): void {
    const canvas = this.input.getAnalysisCanvas()
    if (!canvas || !this.handLandmarker) return
    if (timestampMs - this.lastDetectionTimestampMs < HAND_ANALYSIS_INTERVAL_MS) return

    this.lastDetectionTimestampMs = timestampMs
    const inferenceStart = performance.now()
    const result = this.handLandmarker.detectForVideo(canvas, timestampMs)
    this.debugSnapshot.handInferenceCpuMs = performance.now() - inferenceStart
    this.setHandTarget(result, timestampMs, frameSequence)
  }

  private setHandTarget(
    result: HandLandmarkerResult,
    timestampMs: number,
    frameSequence: number,
  ): void {
    const landmarks = result.landmarks[0]
    const worldLandmarks = result.worldLandmarks[0]
    this.debugSnapshot.handDetectionFrameSequence = frameSequence
    if (!landmarks) {
      this.debugLandmarks.fill(0)
      this.debugSnapshot.handLandmarkCount = 0
      this.handTarget.fill(0)
      this.previousDetectionTimestampMs = 0
      return
    }
    if (!worldLandmarks) {
      throw new Error('MediaPipe returned image landmarks without world landmarks')
    }

    const landmarkCount = Math.min(HAND_LANDMARK_COUNT, landmarks.length)
    for (let i = 0; i < landmarkCount; i++) {
      const base = i * HAND_LANDMARK_COMPONENTS
      const landmark = landmarks[i]
      this.debugLandmarks[base] = landmark.x
      this.debugLandmarks[base + 1] = landmark.y
      this.debugLandmarks[base + 2] = landmark.z ?? 0
    }
    this.debugSnapshot.handLandmarkCount = landmarkCount

    const next = extractHandPose(landmarks, worldLandmarks)
    let velocityX = 0
    let velocityY = 0
    if (this.previousDetectionTimestampMs > 0) {
      const dt = clamp((timestampMs - this.previousDetectionTimestampMs) / 1000, 1 / 60, 0.25)
      velocityX = Math.tanh(
        (next.centerX - this.previousDetectedCenterX) / dt * 0.35,
      )
      velocityY = Math.tanh(
        (next.centerY - this.previousDetectedCenterY) / dt * 0.35,
      )
    }
    this.previousDetectedCenterX = next.centerX
    this.previousDetectedCenterY = next.centerY
    this.previousDetectionTimestampMs = timestampMs
    this.setHandTargetFeature(CAMERA_FEATURES.handPresence, 1)
    this.setHandTargetFeature(CAMERA_FEATURES.handCenterX, next.centerX)
    this.setHandTargetFeature(CAMERA_FEATURES.handCenterY, next.centerY)
    this.setHandTargetFeature(CAMERA_FEATURES.handScale, next.scale)
    this.setHandTargetFeature(CAMERA_FEATURES.handVelocityX, velocityX)
    this.setHandTargetFeature(CAMERA_FEATURES.handVelocityY, velocityY)
    this.setHandTargetFeature(CAMERA_FEATURES.thumbExtension, next.thumbExtension)
    this.setHandTargetFeature(CAMERA_FEATURES.indexExtension, next.indexExtension)
    this.setHandTargetFeature(CAMERA_FEATURES.middleExtension, next.middleExtension)
    this.setHandTargetFeature(CAMERA_FEATURES.ringExtension, next.ringExtension)
    this.setHandTargetFeature(CAMERA_FEATURES.pinkyExtension, next.pinkyExtension)
    this.setHandTargetFeature(CAMERA_FEATURES.pinchDistance, next.pinchDistance)
    this.setHandTargetFeature(CAMERA_FEATURES.palmRollSin, next.palmRollSin)
    this.setHandTargetFeature(CAMERA_FEATURES.palmRollCos, next.palmRollCos)
    this.setHandTargetFeature(CAMERA_FEATURES.palmNormalZ, next.palmNormalZ)
  }

  private smoothAndWriteHandFeatures(dt: number): void {
    const k = 1 - Math.exp(-dt / HAND_SMOOTH_TAU_SECONDS)
    for (let i = 0; i < this.handCurrent.length; i++) {
      this.handCurrent[i] += (this.handTarget[i] - this.handCurrent[i]) * k
    }
    this.out.set(this.handCurrent, CAMERA_HAND_FEATURE_START)
  }

  private setHandTargetFeature(featureIndex: number, value: number): void {
    this.handTarget[featureIndex - CAMERA_HAND_FEATURE_START] = value
  }

  private clearOutput(): void {
    this.out.fill(0)
    this.handCurrent.fill(0)
    this.handTarget.fill(0)
    this.previousDetectionTimestampMs = 0
    this._hasFreshInput = false
    this.debugSnapshot.frame = null
    this.debugLandmarks.fill(0)
    this.debugSnapshot.handLandmarkCount = 0
    this.debugSnapshot.handDetectionFrameSequence = 0
    this.debugSnapshot.cameraAnalysisCpuMs = 0
    this.debugSnapshot.handInferenceCpuMs = 0
  }

  private resetFrameState(): void {
    this.analyzer.reset()
    this.lastFrameSequence = 0
    this.lastFrameTimestampMs = 0
    this.lastDetectionTimestampMs = -Infinity
    this.previousDetectedCenterX = 0
    this.previousDetectedCenterY = 0
    this.previousDetectionTimestampMs = 0
  }
}

function appAssetPath(path: string): string {
  const base = import.meta.env.BASE_URL || '/'
  const normalizedBase = base.endsWith('/') ? base : `${base}/`
  return `${normalizedBase}${path.replace(/^\//, '')}`
}
