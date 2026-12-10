import type { VisualParams } from '../mapping/StateMapper'
import type { UserSettings } from '../app/AppConfig'

export interface VisualDebugInfo {
  metrics?: Record<string, number | string>
}

/** Contract all visual modes must satisfy. */
export interface IVisual {
  update(params: VisualParams, settings: UserSettings, dt: number): void
  dispose(): void
  getDebugInfo?(): VisualDebugInfo
}
