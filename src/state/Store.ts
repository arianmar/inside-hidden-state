import type { AppState } from './AppState'
import { createInitialState } from './AppState'
import type { UserSettings } from '../app/AppConfig'

type Listener = (state: AppState) => void

export class Store {
  private state: AppState = createInitialState()
  private readonly listeners: Set<Listener> = new Set()

  get(): AppState {
    return this.state
  }

  set(partial: Partial<AppState>): void {
    this.state = { ...this.state, ...partial }
    this.notify()
  }

  /** Convenience method for nested settings updates (avoids manual spread at call sites). */
  updateSettings(partial: Partial<UserSettings>): void {
    this.set({ settings: { ...this.state.settings, ...partial } })
  }

  subscribe(listener: Listener): () => void {
    this.listeners.add(listener)
    return () => this.listeners.delete(listener)
  }

  private notify(): void {
    this.listeners.forEach(l => l(this.state))
  }
}
