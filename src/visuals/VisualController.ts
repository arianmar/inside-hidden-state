import * as THREE from 'three'
import type { VisualParams } from '../mapping/StateMapper'
import type { UserSettings, VisualizationMode } from '../app/AppConfig'
import type { IVisual, VisualDebugInfo } from './IVisual'
import { ParticleField }  from './ParticleField'
import { SphereVisual }   from './SphereVisual'
import { SurfaceVisual }  from './SurfaceVisual'

/**
 * Owns the currently active visual mode and routes per-frame updates to it.
 *
 * Mode switching is detected by comparing settings.visualizationMode each
 * frame. The old visual is always disposed before the new one is created.
 *
 * Deliberately decoupled from Store — settings are passed in via update()
 * so the caller (App) controls when settings are read.
 */
export class VisualController {
  private readonly _scene:  THREE.Scene
  private _active:          IVisual | null              = null
  private _currentMode:     VisualizationMode | undefined = undefined
  private _latestParams:    VisualParams | null = null

  constructor(scene: THREE.Scene) {
    this._scene = scene
  }

  ensureMode(mode: VisualizationMode): void {
    if (mode !== this._currentMode) this._activate(mode)
  }

  /** Store the latest valid StateMapper output. This does not tick the visual. */
  updateMappedState(params: VisualParams): void {
    this._latestParams = params
  }

  /**
   * Advance the active visual's own simulation once per render frame, using
   * the latest StateMapper output without creating a new hidden state.
   */
  updateSimulation(settings: UserSettings, dt: number): boolean {
    this.ensureMode(settings.visualizationMode)
    if (!this._active || !this._latestParams) return false
    this._active.update(this._latestParams, settings, dt)
    return true
  }

  dispose(): void {
    this._active?.dispose()
    this._active = null
  }

  reset(): void {
    if (!this._currentMode) return
    this._activate(this._currentMode)
  }

  getDebugInfo(): VisualDebugInfo {
    return this._active?.getDebugInfo?.() ?? {}
  }

  // ── private ──────────────────────────────────────────────────────────────

  private _activate(mode: VisualizationMode): void {
    this._active?.dispose()
    this._currentMode = mode

    switch (mode) {
      case 'particles':
        this._active = new ParticleField(this._scene)
        break
      case 'sphere':
        this._active = new SphereVisual(this._scene)
        break
      case 'surface':
        this._active = new SurfaceVisual(this._scene)
        break
    }
  }
}
