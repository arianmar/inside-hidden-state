import { afterEach, describe, expect, it, vi } from 'vitest'
import { InputManager } from '../src/inputs/InputManager'
import { Store } from '../src/state/Store'
import { Logger } from '../src/utils/Logger'

afterEach(() => {
  vi.restoreAllMocks()
})

describe('camera activation', () => {
  it.each(['resolves', 'rejects'] as const)(
    'keeps the newer activation when an older request %s',
    async outcome => {
      const { store, inputs, activate, deactivate, active } = setup()
      const first = pendingActivation()
      const second = pendingActivation()
      activate.mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise)

      store.updateSettings({ cameraEnabled: true })
      store.updateSettings({ cameraEnabled: false })
      store.updateSettings({ cameraEnabled: true })
      expect(activate).toHaveBeenCalledTimes(2)

      if (outcome === 'rejects') first.reject(new Error('old request denied'))
      else first.resolve()
      await first.promise.catch(() => {})
      await Promise.resolve()

      expect(store.get().settings.cameraEnabled).toBe(true)
      expect(deactivate).toHaveBeenCalledTimes(1)

      active.mockReturnValue(true)
      second.resolve()
      await second.promise
      expect(Logger.info).toHaveBeenCalledWith('camera input activated')
      inputs.dispose()
    },
  )

  it('switches the camera off when the current request fails', async () => {
    const { store, inputs, activate, deactivate } = setup()
    const request = pendingActivation()
    activate.mockReturnValueOnce(request.promise)

    store.updateSettings({ cameraEnabled: true })
    request.reject(new Error('camera denied'))
    await request.promise.catch(() => {})

    expect(store.get().settings.cameraEnabled).toBe(false)
    expect(deactivate).toHaveBeenCalledTimes(1)
    expect(Logger.error).toHaveBeenCalledTimes(1)
    inputs.dispose()
  })

  it('ignores a pending request once the manager is disposed', async () => {
    const { store, inputs, activate, deactivate } = setup()
    const request = pendingActivation()
    activate.mockReturnValueOnce(request.promise)

    store.updateSettings({ cameraEnabled: true })
    inputs.dispose()
    request.resolve()
    await request.promise

    expect(store.get().settings.cameraEnabled).toBe(true)
    expect(deactivate).toHaveBeenCalledTimes(1)
    expect(Logger.warn).not.toHaveBeenCalled()
  })
})

function pendingActivation() {
  let resolve!: () => void
  let reject!: (error: Error) => void
  const promise = new Promise<void>((complete, fail) => {
    resolve = complete
    reject = fail
  })
  return { promise, resolve, reject }
}

function setup() {
  const store = new Store()
  const inputs = new InputManager(store)
  const activate = vi.spyOn(inputs.camera, 'activate')
  const deactivate = vi.spyOn(inputs.camera, 'deactivate')
  const active = vi.spyOn(inputs.camera, 'isActive').mockReturnValue(false)
  vi.spyOn(Logger, 'info').mockImplementation(() => {})
  vi.spyOn(Logger, 'warn').mockImplementation(() => {})
  vi.spyOn(Logger, 'error').mockImplementation(() => {})
  return { store, inputs, activate, deactivate, active }
}
