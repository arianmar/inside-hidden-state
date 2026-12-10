/** Seedable PRNG and weight-initialisation helpers. */

export type PRNG = () => number

/**
 * Mulberry32 — fast, seedable PRNG producing values in [0, 1).
 * Same seed always produces the same sequence, making weight
 * initialisation fully reproducible.
 */
export function makePRNG(seed: number): PRNG {
  let s = seed >>> 0
  return (): number => {
    s = (s + 0x6D2B79F5) >>> 0
    let t = Math.imul(s ^ (s >>> 15), 1 | s)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 0x100000000
  }
}

/**
 * Xavier / Glorot uniform initialisation.
 * Fills a new Float32Array with values drawn from U(−limit, +limit)
 * where limit = sqrt(6 / (fanIn + fanOut)).
 * Keeps activations in a reasonable range at t = 0.
 */
export function xavierUniform(
  size:   number,
  fanIn:  number,
  fanOut: number,
  rng:    PRNG,
): Float32Array {
  const limit = Math.sqrt(6 / (fanIn + fanOut))
  const w = new Float32Array(size)
  for (let i = 0; i < size; i++) {
    w[i] = (rng() * 2 - 1) * limit
  }
  return w
}
