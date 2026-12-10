import type { Store } from '../state/Store'
import { CameraInput } from './CameraInput'
import { Logger } from '../utils/Logger'

/** Owns the camera source and keeps its lifecycle synchronized with settings. */
export class InputManager {
  readonly camera: CameraInput

  private readonly store: Store
  private readonly _unsub: () => void
  private _prevCamera = false
  private cameraRequestId = 0

  constructor(store: Store) {
    this.store = store
    this.camera = new CameraInput(this.handleCameraEnded)
    this._unsub = store.subscribe(() => this.syncWithSettings())
    this.syncWithSettings()
  }

  dispose(): void {
    this._unsub()
    this.cameraRequestId++
    this.camera.deactivate()
  }

  private syncWithSettings(): void {
    const { cameraEnabled } = this.store.get().settings
    if (cameraEnabled === this._prevCamera) return

    this._prevCamera = cameraEnabled
    // Both turning off and restarting supersede pending activation results.
    const requestId = ++this.cameraRequestId
    if (!cameraEnabled) {
      this.camera.deactivate()
      return
    }

    this.camera.activate()
      .then(() => {
        if (requestId !== this.cameraRequestId) return
        if (this.camera.isActive()) {
          Logger.info('camera input activated')
          return
        }
        this.disableUnavailableCamera('camera unavailable')
      })
      .catch(error => {
        if (requestId !== this.cameraRequestId) return
        Logger.error('camera activation failed', error)
        this.disableUnavailableCamera('camera permission denied or unavailable')
      })
  }

  private disableUnavailableCamera(message: string): void {
    this.store.updateSettings({ cameraEnabled: false })
    Logger.warn(message)
  }

  private handleCameraEnded = (): void => {
    if (!this.store.get().settings.cameraEnabled) return
    this.disableUnavailableCamera('camera stream ended')
  }
}
