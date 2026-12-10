import { DEFAULT_USER_SETTINGS } from '../app/AppConfig'
import type { UserSettings } from '../app/AppConfig'

export interface AppState {
  /** User-configurable settings, updated at runtime via Store.updateSettings(). */
  settings: UserSettings
}

export function createInitialState(): AppState {
  return {
    settings: { ...DEFAULT_USER_SETTINGS },
  }
}
