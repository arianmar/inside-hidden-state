import { AppConfig } from './AppConfig'
import type { InputManager } from '../inputs/InputManager'
import type { HiddenStateVector } from '../types/core'
import { CameraEncoder, type CameraDebugSnapshot } from '../encoders/CameraEncoder'
import { FusionLayer } from '../fusion/FusionLayer'
import type {
  EncoderActivitySnapshot,
  EncoderInputSnapshot,
} from '../fusion/FusionLayer'
import { FUSION_OUTPUT_SIZE } from '../fusion/FeatureLayout'
import { GRU } from '../rnn/GRU'
import { StateMapper } from '../mapping/StateMapper'
import type { MappedState, StateDebugSnapshot } from '../mapping/StateMapper'

const TICK_EPSILON_SECONDS = 1e-9

export interface PipelineFrame {
  readonly hiddenState: HiddenStateVector
  readonly mapped: MappedState
  readonly inputActivity: EncoderActivitySnapshot
  readonly encoderInput: EncoderInputSnapshot
  readonly cameraDebug: CameraDebugSnapshot
  /** Number of fixed recurrent steps completed during this render frame. */
  readonly stateUpdateCount: number
  /** CPU duration of this complete Pipeline.step() call. */
  readonly pipelineCpuMs: number
}

/**
 * Fixed-step camera-to-state pipeline. Rendering may run at any frame rate;
 * recurrent time always advances in exact 1 / AppConfig.pipelineHz steps.
 */
export class Pipeline {
  private readonly cameraEncoder: CameraEncoder
  private readonly fusionLayer: FusionLayer
  private readonly gru = new GRU(FUSION_OUTPUT_SIZE)
  private readonly stateMapper = new StateMapper()
  private lastMapped: MappedState = this.stateMapper.getCurrent()
  private tickAccumulator = 0

  constructor(inputs: InputManager) {
    this.cameraEncoder = new CameraEncoder(inputs.camera)
    this.fusionLayer = new FusionLayer(this.cameraEncoder)
  }

  step(dt: number): PipelineFrame {
    const pipelineStart = performance.now()
    const tickDt = 1 / AppConfig.pipelineHz
    this.tickAccumulator += Math.min(0.1, Math.max(0, dt))
    let stateUpdateCount = 0

    while (this.tickAccumulator >= tickDt - TICK_EPSILON_SECONDS) {
      const gruInput = this.fusionLayer.fuse()
      const hiddenState = this.gru.update(gruInput)
      this.lastMapped = this.stateMapper.map(hiddenState, tickDt)
      this.tickAccumulator = Math.max(0, this.tickAccumulator - tickDt)
      stateUpdateCount++
    }

    const pipelineCpuMs = performance.now() - pipelineStart
    return {
      hiddenState: this.gru.hiddenState,
      mapped: this.lastMapped,
      inputActivity: this.fusionLayer.getActivity(),
      encoderInput: this.fusionLayer.getInput(),
      cameraDebug: this.cameraEncoder.getDebugSnapshot(),
      stateUpdateCount,
      pipelineCpuMs,
    }
  }

  resetState(): void {
    this.fusionLayer.reset()
    this.gru.reset()
    this.stateMapper.reset()
    this.lastMapped = this.stateMapper.getCurrent()
    this.tickAccumulator = 0
  }

  dispose(): void {
    this.fusionLayer.dispose()
  }

  getDebug(): StateDebugSnapshot {
    return this.stateMapper.getDebug()
  }
}
