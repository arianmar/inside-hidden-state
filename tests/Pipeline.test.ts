import { describe, expect, it } from 'vitest'
import { Pipeline } from '../src/app/Pipeline'
import type { CameraInput } from '../src/inputs/CameraInput'
import type { InputManager } from '../src/inputs/InputManager'

describe('Pipeline timing', () => {
  it.each([60, 120, 144])(
    'produces exactly 30 recurrent ticks during one second at %i render Hz',
    renderHz => {
      const pipeline = new Pipeline(inactiveInputManager())
      let ticks = 0
      for (let frame = 0; frame < renderHz; frame++) {
        ticks += pipeline.step(1 / renderHz).stateUpdateCount
      }

      expect(ticks).toBe(30)
      pipeline.dispose()
    },
  )

  it('limits catch-up work after a long render interruption', () => {
    const pipeline = new Pipeline(inactiveInputManager())
    expect(pipeline.step(1).stateUpdateCount).toBe(3)
    pipeline.dispose()
  })
})

function inactiveInputManager(): InputManager {
  const camera = {
    isActive: () => false,
  } as CameraInput
  return { camera } as InputManager
}
