import { describe, expect, it } from 'vitest'
import { StateMapper } from '../src/mapping/StateMapper'

describe('StateMapper', () => {
  it('maps the zero hidden state to a quiet neutral output', () => {
    const mapper = new StateMapper()
    const mapped = mapper.map(new Float32Array(32), 1 / 30)

    expect(mapped.visual.activity).toBe(0)
    expect(mapped.visual.deformation).toBe(0)
    expect(mapped.audio.amplitude).toBe(0)
  })

  it('is deterministic and keeps normalized controls in range', () => {
    const first = new StateMapper()
    const second = new StateMapper()
    const hidden = new Float32Array(32)
    for (let i = 0; i < hidden.length; i++) hidden[i] = Math.sin(i * 0.73) * 0.42

    let mappedA = first.getCurrent()
    let mappedB = second.getCurrent()
    for (let tick = 0; tick < 60; tick++) {
      mappedA = first.map(hidden, 1 / 30)
      mappedB = second.map(hidden, 1 / 30)
    }

    expect(mappedA.visual).toEqual(mappedB.visual)
    expect(mappedA.audio).toEqual(mappedB.audio)
    for (const [key, value] of Object.entries(mappedA.visual)) {
      if (key === 'eventCenters') continue
      expect(Number.isFinite(value), key).toBe(true)
      expect(value, key).toBeGreaterThanOrEqual(0)
      expect(value, key).toBeLessThanOrEqual(1)
    }
    for (const value of Object.values(mappedA.audio)) expect(Number.isFinite(value)).toBe(true)
    expect(mappedA.visual.activity).toBeGreaterThan(0)
    expect(mappedA.audio.amplitude).toBeGreaterThan(0)
  })
})
