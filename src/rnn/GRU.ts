import type { FeatureVector, HiddenStateVector } from '../types/core'
import { makePRNG, xavierUniform } from '../utils/random'
import { AppConfig } from '../app/AppConfig'

/** Change to get a different but still fully reproducible system. */
export const GRU_DEFAULT_SEED = 42
/** Positive carry-gate bias gives the untrained cell a deliberate memory scale. */
export const GRU_UPDATE_GATE_BIAS = 2.0

/**
 * Single-layer GRU cell.
 *
 * Weights are randomly initialised once in the constructor (Xavier uniform)
 * and never modified — the installation is a fixed dynamical system, not a
 * trained model.  Same seed + same input sequence → same hidden state sequence.
 *
 * Weight layout (row-major Float32Array):
 *   Wz, Wr, Wh  [hiddenSize × inputSize]   input-to-hidden
 *   Uz, Ur, Uh  [hiddenSize × hiddenSize]  hidden-to-hidden
 *   bz, br, bh  [hiddenSize]               biases (bz starts positive for memory)
 */
export class GRU {
  private readonly inputSize:  number
  private readonly hiddenSize: number

  private readonly Wz: Float32Array
  private readonly Wr: Float32Array
  private readonly Wh: Float32Array
  private readonly Uz: Float32Array
  private readonly Ur: Float32Array
  private readonly Uh: Float32Array
  private readonly bz: Float32Array
  private readonly br: Float32Array
  private readonly bh: Float32Array

  private readonly _h:    HiddenStateVector // current hidden state
  private readonly _hNew: Float32Array      // scratch: next h before copy
  private readonly _z:    Float32Array      // scratch: update gate
  private readonly _r:    Float32Array      // scratch: reset gate
  private readonly _n:    Float32Array      // scratch: candidate state
  private readonly _tmp:  Float32Array      // scratch: r ⊙ h

  constructor(
    inputSize:  number,
    hiddenSize: number = AppConfig.hiddenSize,
    seed:       number = GRU_DEFAULT_SEED,
  ) {
    this.inputSize  = inputSize
    this.hiddenSize = hiddenSize

    const IH  = inputSize  * hiddenSize
    const HH  = hiddenSize * hiddenSize

    const rng = makePRNG(seed)
    this.Wz = xavierUniform(IH, inputSize, hiddenSize, rng)
    this.Wr = xavierUniform(IH, inputSize, hiddenSize, rng)
    this.Wh = xavierUniform(IH, inputSize, hiddenSize, rng)
    this.Uz = xavierUniform(HH, hiddenSize, hiddenSize, rng)
    this.Ur = xavierUniform(HH, hiddenSize, hiddenSize, rng)
    this.Uh = xavierUniform(HH, hiddenSize, hiddenSize, rng)

    this.bz = new Float32Array(hiddenSize)
    this.bz.fill(GRU_UPDATE_GATE_BIAS)
    this.br = new Float32Array(hiddenSize)
    this.bh = new Float32Array(hiddenSize)

    this._h    = new Float32Array(hiddenSize)
    this._hNew = new Float32Array(hiddenSize)
    this._z    = new Float32Array(hiddenSize)
    this._r    = new Float32Array(hiddenSize)
    this._n    = new Float32Array(hiddenSize)
    this._tmp  = new Float32Array(hiddenSize)

  }

  /**
   * Advance one time step.
   * Reads the current internal hidden state, computes h', stores it,
   * and returns a reference to the updated hidden state.
   *
   * The returned reference always points to the same internal buffer —
   * copy it (Float32Array.slice / .set) if you need a snapshot.
   */
  update(input: FeatureVector): HiddenStateVector {
    if (input.length !== this.inputSize) {
      throw new Error(`GRU input has length ${input.length}; expected ${this.inputSize}`)
    }
    this.runForward(input, this._h, this._hNew)
    this._h.set(this._hNew)
    return this._h
  }

  /** Reset the hidden state to all zeros. */
  reset(): void {
    this._h.fill(0)
  }

  /** Current hidden state. Read-only — do not modify externally. */
  get hiddenState(): HiddenStateVector {
    return this._h
  }

  // ─── GRU equations ────────────────────────────────────────────────────

  private runForward(
    x:   FeatureVector,
    h:   HiddenStateVector,
    out: Float32Array,
  ): void {
    const H = this.hiddenSize
    const I = this.inputSize

    // z = sigmoid(Wz·x + Uz·h + bz)
    // Update gate — how much of the old state to carry forward.
    matvecInto   (this.Wz, x, H, I, this._z)
    matvecAddInto(this.Uz, h, H, H, this._z)
    for (let i = 0; i < H; i++) this._z[i] = sigmoid(this._z[i] + this.bz[i])

    // r = sigmoid(Wr·x + Ur·h + br)
    // Reset gate — how much past state shapes the candidate.
    matvecInto   (this.Wr, x, H, I, this._r)
    matvecAddInto(this.Ur, h, H, H, this._r)
    for (let i = 0; i < H; i++) this._r[i] = sigmoid(this._r[i] + this.br[i])

    // n = tanh(Wh·x + Uh·(r ⊙ h) + bh)   candidate hidden state
    for (let i = 0; i < H; i++) this._tmp[i] = this._r[i] * h[i]
    matvecInto   (this.Wh, x,        H, I, this._n)
    matvecAddInto(this.Uh, this._tmp, H, H, this._n)
    for (let i = 0; i < H; i++) this._n[i] = Math.tanh(this._n[i] + this.bh[i])

    // h' = (1 - z) ⊙ n + z ⊙ h
    for (let i = 0; i < H; i++) {
      out[i] = (1 - this._z[i]) * this._n[i] + this._z[i] * h[i]
    }
  }
}

// ─── Module-level helpers (no allocations, called in hot loop) ─────────────

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x))
}

/** W[rows×cols] · v → out   (overwrites out) */
function matvecInto(
  W: Float32Array, v: Float32Array,
  rows: number, cols: number,
  out: Float32Array,
): void {
  for (let i = 0; i < rows; i++) {
    let s = 0
    const base = i * cols
    for (let j = 0; j < cols; j++) s += W[base + j] * v[j]
    out[i] = s
  }
}

/** out[i] += (W · v)[i]   (accumulates — called after matvecInto for the same gate) */
function matvecAddInto(
  W: Float32Array, v: Float32Array,
  rows: number, cols: number,
  out: Float32Array,
): void {
  for (let i = 0; i < rows; i++) {
    let s = 0
    const base = i * cols
    for (let j = 0; j < cols; j++) s += W[base + j] * v[j]
    out[i] += s
  }
}
