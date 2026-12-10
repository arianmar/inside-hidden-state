import { describe, expect, it } from 'vitest'
import { GRU } from '../src/rnn/GRU'
import { FUSION_OUTPUT_SIZE } from '../src/fusion/FeatureLayout'

describe('GRU', () => {
  it('is reproducible for the same seed and input sequence', () => {
    const first = new GRU(4, 6, 123)
    const second = new GRU(4, 6, 123)
    const sequence = [
      new Float32Array([1, 0, 0.5, -0.25]),
      new Float32Array([0, 0.7, -0.2, 0.1]),
      new Float32Array(4),
    ]

    for (const input of sequence) {
      expect(Array.from(first.update(input))).toEqual(Array.from(second.update(input)))
    }
  })

  it('retains a decaying trace after an input impulse', () => {
    const gru = new GRU(FUSION_OUTPUT_SIZE)
    const impulse = new Float32Array(FUSION_OUTPUT_SIZE)
    impulse[4] = 1
    impulse[11] = 0.8
    const initialMagnitude = rms(gru.update(impulse))

    const zero = new Float32Array(FUSION_OUTPUT_SIZE)
    for (let tick = 0; tick < 30; tick++) gru.update(zero)
    const rememberedMagnitude = rms(gru.hiddenState)

    expect(initialMagnitude).toBeGreaterThan(0.01)
    expect(rememberedMagnitude).toBeGreaterThan(0.001)
    expect(rememberedMagnitude).toBeLessThan(initialMagnitude)
  })

  it('resets state and rejects a wrong input size', () => {
    const gru = new GRU(3, 5)
    gru.update(new Float32Array([1, 0, 0]))
    gru.reset()
    expect(Array.from(gru.hiddenState)).toEqual([0, 0, 0, 0, 0])
    expect(() => gru.update(new Float32Array(2))).toThrow(/expected 3/)
  })
})

function rms(values: Float32Array): number {
  let sumSquares = 0
  for (const value of values) sumSquares += value * value
  return Math.sqrt(sumSquares / values.length)
}
