/**
 * Shared primitive type aliases.
 *
 * Rule: import these types instead of bare Float32Array wherever the semantic
 * meaning matters. This keeps GRU, encoders, fusion, and mapping decoupled —
 * none of them needs to import from the others just to agree on vector types.
 */

/**
 * Output of a single encoder or a fused combination of multiple encoders.
 * Length is determined by the encoder's `outputSize`.
 */
export type FeatureVector = Float32Array

/**
 * The GRU hidden state vector.
 * Length is always `AppConfig.hiddenSize` (32), enforced by GRU and StateMapper.
 */
export type HiddenStateVector = Float32Array
