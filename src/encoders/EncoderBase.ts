import type { FeatureVector } from '../types/core'

/** Which physical input source the encoder wraps. */
export type EncoderType = 'camera'

/**
 * Contract that every encoder must fulfil.
 *
 * Encoders are the only layer that knows about raw input signals.
 * They expose a uniform interface to FusionLayer so that FusionLayer
 * does not need to import anything from `inputs/`.
 */
export interface IEncoder {
  readonly type: EncoderType
  /** Number of elements in the returned FeatureVector. */
  readonly outputSize: number
  /**
   * True only when encode() processed a newly decoded source frame.
   */
  readonly hasFreshInput: boolean
  /**
   * Returns the latest encoded input as a FeatureVector.
   * If the encoder is not active, returns a zero vector of `outputSize`.
   */
  encode(): FeatureVector
  /** True when the underlying input source is active and providing data. */
  isActive(): boolean
  /** Clear cached output/debug state without changing device permissions. */
  reset?(): void
  /** Release model/runtime resources owned by the encoder. */
  dispose?(): void
}
