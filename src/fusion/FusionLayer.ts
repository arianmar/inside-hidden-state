import type { IEncoder } from '../encoders/EncoderBase'
import type { FeatureVector } from '../types/core'
import { clamp } from '../utils/math'
import {
  CAMERA_FEATURE_SIZE,
  CAMERA_FEATURE_START,
  FUSION_OUTPUT_SIZE,
} from './FeatureLayout'

export interface EncoderActivitySnapshot {
  readonly cameraActive: boolean
  readonly cameraFrameFresh: boolean
}

export interface EncoderInputSnapshot {
  readonly camera: Float32Array
}

/**
 * Builds the fixed GRU input from the currently configured encoders.
 * The present camera-only layout occupies indices 0..31. Keeping this layer
 * preserves a single composition boundary for future input sources.
 */
export class FusionLayer {
  private readonly camera: IEncoder
  private readonly _out = new Float32Array(FUSION_OUTPUT_SIZE)
  private readonly _inputCamera = new Float32Array(CAMERA_FEATURE_SIZE)
  private _activity: EncoderActivitySnapshot = {
    cameraActive: false,
    cameraFrameFresh: false,
  }

  constructor(camera: IEncoder) {
    this.camera = camera
    this.assertLayout()
  }

  /** Produce the GRU input vector. Zero-allocation: internal buffers are reused. */
  fuse(): FeatureVector {
    const cameraVec = this.camera.encode()
    this.writeInputBlock(
      cameraVec,
      CAMERA_FEATURE_SIZE,
      CAMERA_FEATURE_START,
      this._inputCamera,
    )

    this._activity = {
      cameraActive: this.camera.isActive(),
      cameraFrameFresh: this.camera.hasFreshInput,
    }
    return this._out
  }

  reset(): void {
    this.camera.reset?.()
    this._out.fill(0)
    this._inputCamera.fill(0)
    this._activity = { cameraActive: false, cameraFrameFresh: false }
  }

  getActivity(): EncoderActivitySnapshot {
    return this._activity
  }

  getInput(): EncoderInputSnapshot {
    return { camera: this._inputCamera }
  }

  dispose(): void {
    this.camera.dispose?.()
  }

  private writeInputBlock(
    vec: FeatureVector,
    size: number,
    offset: number,
    inputCopy: Float32Array,
  ): number {
    for (let i = 0; i < size; i++) {
      const value = clamp(vec[i] ?? 0, -1, 1)
      this._out[offset + i] = value
      inputCopy[i] = value
    }
    return offset + size
  }

  private assertLayout(): void {
    if (this.camera.type !== 'camera' || this.camera.outputSize !== CAMERA_FEATURE_SIZE) {
      throw new Error(`FusionLayer expects a camera(${CAMERA_FEATURE_SIZE}) encoder`)
    }
  }
}
