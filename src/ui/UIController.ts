import '../styles/ui.css'
import type { Store } from '../state/Store'
import { VISUALIZATION_MODES } from '../app/AppConfig'
import type {
  BackgroundMode,
  UserSettings,
  VisualizationMode,
  ParticleSettings,
  SphereMaterialMode,
  SphereSettings,
  SurfaceSettings,
} from '../app/AppConfig'

// ─── HTML templates ────────────────────────────────────────────────────────

const GEAR_ICON = `
  <svg width="17" height="17" viewBox="0 0 24 24" fill="none"
       stroke="currentColor" stroke-width="1.8"
       stroke-linecap="round" stroke-linejoin="round"
       aria-hidden="true">
    <circle cx="12" cy="12" r="3"/>
    <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06
             a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09
             A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06
             a2 2 0 0 1-2.83-2.83l.06-.06A1.65 1.65 0 0 0 4.68 15
             a1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09
             A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06
             a2 2 0 0 1 2.83-2.83l.06.06A1.65 1.65 0 0 0 9 4.68
             a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09
             a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06
             a2 2 0 0 1 2.83 2.83l-.06.06A1.65 1.65 0 0 0 19.4 9
             a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09
             a1.65 1.65 0 0 0-1.51 1z"/>
  </svg>`

// ─── Slider definitions per mode ───────────────────────────────────────────

interface SliderDef<K> {
  /** Property key on the mode-specific settings sub-object */
  key: K
  /** Display label */
  label: string
}

type NumericParticleKey = Exclude<keyof ParticleSettings, 'accent' | 'originAccent'>
type NumericSphereKey   = Exclude<keyof SphereSettings, 'accent' | 'material'>
type NumericSurfaceKey  = Exclude<keyof SurfaceSettings, 'accent'>

const PARTICLE_SLIDERS: SliderDef<NumericParticleKey>[] = [
  { key: 'density',          label: 'density'            },
  { key: 'jitterStrength',   label: 'jitter strength cap'},
  { key: 'jitterSpeed',      label: 'jitter speed cap'   },
  { key: 'waveStrength',     label: 'wave strength cap'  },
  { key: 'waveReach',        label: 'wave reach'         },
  { key: 'waveSpeed',        label: 'wave speed cap'     },
  { key: 'originColorReach', label: 'origin colour reach'},
  { key: 'edgeFade',         label: 'edge fade'          },
  { key: 'opacity',          label: 'opacity'            },
]

const SPHERE_SLIDERS: SliderDef<NumericSphereKey>[] = [
  { key: 'collapse',       label: 'collapse'        },
  { key: 'spikeDensity',   label: 'spike density'   },
  { key: 'spikeStrength',  label: 'spike strength'  },
  { key: 'spikeSharpness', label: 'spike sharpness' },
  { key: 'waveStrength',   label: 'wave strength'   },
  { key: 'waveReach',      label: 'wave reach'      },
  { key: 'waveSpeed',      label: 'wave speed'      },
]

const SURFACE_SLIDERS: SliderDef<NumericSurfaceKey>[] = [
  { key: 'density',           label: 'point density'      },
  { key: 'area',              label: 'area size'          },
  { key: 'height',            label: 'height'             },
  { key: 'neighborInfluence', label: 'neighbour influence'},
  { key: 'edgeFade',          label: 'edge fade'          },
  { key: 'opacity',           label: 'opacity'            },
]

/** Per-mode list of colour-picker keys (defaults to single 'accent'). */
const MODE_COLORS: Record<VisualizationMode, { key: string, label: string }[]> = {
  particles: [
    { key: 'accent',       label: 'accent'        },
    { key: 'originAccent', label: 'origin accent' },
  ],
  sphere:   [{ key: 'accent', label: 'accent' }],
  surface:  [{ key: 'accent', label: 'accent' }],
}

const BACKGROUND_OPTIONS: { value: BackgroundMode; label: string }[] = [
  { value: 'default', label: 'default' },
  { value: 'sky',     label: 'sky'     },
  { value: 'sunset',  label: 'sunset'  },
  { value: 'desert',  label: 'desert'  },
  { value: 'woodland', label: 'woodland' },
  { value: 'meadow',  label: 'meadow'  },
]

const SPHERE_MATERIAL_OPTIONS: { value: SphereMaterialMode; label: string }[] = [
  { value: 'default', label: 'default' },
  { value: 'iron',    label: 'iron'    },
  { value: 'glass',   label: 'glass'   },
  { value: 'water',   label: 'water'   },
  { value: 'chrome',  label: 'chrome'  },
]

// ─── Refs ──────────────────────────────────────────────────────────────────

interface ModePanelRefs {
  panel: HTMLElement
  /** key → input + value-label pair */
  sliders: Map<string, { input: HTMLInputElement; val: HTMLElement }>
  /** colour-picker key (e.g. 'accent', 'originAccent') → input + display label */
  colors: Map<string, { input: HTMLInputElement; val: HTMLElement }>
}

interface PanelRefs {
  panel: HTMLElement
  closeBtn: HTMLButtonElement
  camera: HTMLInputElement
  modeButtons: Map<VisualizationMode, HTMLButtonElement>
  backgroundButtons: Map<BackgroundMode, HTMLButtonElement>
  backgroundColorRow: HTMLElement
  backgroundColor: HTMLInputElement
  backgroundColorVal: HTMLElement
  materialSection: HTMLElement
  materialButtons: Map<SphereMaterialMode, HTMLButtonElement>
  materialControls: HTMLElement
  materialReflection: HTMLInputElement
  materialReflectionVal: HTMLElement
  materialOpacity: HTMLInputElement
  materialOpacityVal: HTMLElement

  audioEnabled: HTMLInputElement
  audioReactivity: HTMLInputElement
  audioReactivityVal: HTMLElement

  modePanels: Record<VisualizationMode, ModePanelRefs>

  showFPS: HTMLInputElement
  showMappedState: HTMLInputElement
  showHiddenState: HTMLInputElement
  showInputActivity: HTMLInputElement
  showGruInputHistory: HTMLInputElement
  showCameraAnalysis: HTMLInputElement
  resetHiddenState: HTMLButtonElement
}

/** Optional callbacks the host application can wire up. */
export interface UIControllerHandlers {
  onResetHiddenState?: () => void
  onAudioToggle?: (enabled: boolean) => void
}

// ─── Controller ────────────────────────────────────────────────────────────

export class UIController {
  private readonly store: Store
  private readonly handlers: UIControllerHandlers
  private root: HTMLElement | null = null
  private refs: PanelRefs | null = null
  private unsubscribe: (() => void) | null = null
  private lastSettings: UserSettings | null = null

  constructor(store: Store, handlers: UIControllerHandlers = {}) {
    this.store = store
    this.handlers = handlers
  }

  init(): void {
    if (this.root) return
    this.root = document.createElement('div')
    this.root.className = 'ui-root'

    const gearBtn = this.buildGearButton()
    const refs    = this.buildPanel()
    this.refs = refs

    this.root.appendChild(gearBtn)
    this.root.appendChild(refs.panel)
    document.body.appendChild(this.root)

    this.bindEvents()
    this.syncFromStore()
    this.unsubscribe = this.store.subscribe(() => this.syncFromStore())
  }

  dispose(): void {
    this.unsubscribe?.()
    this.root?.remove()
    this.root = null
    this.refs = null
    this.lastSettings = null
  }

  // ── DOM construction ────────────────────────────────────────────────────

  private buildGearButton(): HTMLButtonElement {
    const btn = document.createElement('button')
    btn.className = 'ui-gear-btn'
    btn.setAttribute('aria-label', 'Open settings')
    btn.innerHTML = GEAR_ICON
    btn.addEventListener('click', () => this.openPanel())
    return btn
  }

  private buildPanel(): PanelRefs {
    const panel = document.createElement('aside')
    panel.className = 'ui-panel'
    panel.setAttribute('role', 'dialog')
    panel.setAttribute('aria-modal', 'false')
    panel.setAttribute('aria-label', 'Settings')

    panel.innerHTML = `
      <div class="ui-panel__header">
        <span class="ui-panel__title">settings</span>
        <button class="ui-panel__close" aria-label="Close settings">&#x2715;</button>
      </div>
      <div class="ui-panel__body">

        <section class="ui-section">
          <div class="ui-section__label">inputs</div>
          <label class="ui-toggle">
            <span class="ui-toggle__label">camera</span>
            <input id="ui-camera" class="ui-toggle__input" type="checkbox">
            <span class="ui-toggle__track"></span>
          </label>
        </section>

        <section class="ui-section">
          <div class="ui-section__label">background</div>
          <div class="ui-option-grid ui-option-grid--two">
            <button class="ui-option-btn" data-background="default">default</button>
            <button class="ui-option-btn" data-background="sky">sky</button>
            <button class="ui-option-btn" data-background="sunset">sunset</button>
            <button class="ui-option-btn" data-background="desert">desert</button>
            <button class="ui-option-btn" data-background="woodland">woodland</button>
            <button class="ui-option-btn" data-background="meadow">meadow</button>
          </div>
          <div class="ui-color-row ui-background-color-row">
            <span class="ui-color-label">background</span>
            <input id="ui-background-color" class="ui-color-input" type="color">
            <span class="ui-color-value" id="ui-background-color-val"></span>
          </div>
        </section>

        <section class="ui-section">
          <div class="ui-section__label">mode</div>
          <div class="ui-mode-grid">
            ${VISUALIZATION_MODES.map(mode =>
              `<button class="ui-mode-btn" data-mode="${mode}">${mode}</button>`
            ).join('')}
          </div>
        </section>

        <section class="ui-section ui-material-section">
          <div class="ui-section__label">materials</div>
          <div class="ui-option-grid ui-option-grid--two">
            <button class="ui-option-btn" data-material="default">default</button>
            <button class="ui-option-btn" data-material="iron">iron</button>
            <button class="ui-option-btn" data-material="glass">glass</button>
            <button class="ui-option-btn" data-material="water">water</button>
            <button class="ui-option-btn" data-material="chrome">chrome</button>
          </div>
          <div class="ui-material-controls">
            <div class="ui-slider-row">
              <div class="ui-slider-header">
                <span class="ui-slider-name">reflection</span>
                <span class="ui-slider-value" id="ui-material-reflection-val"></span>
              </div>
              <input id="ui-material-reflection" class="ui-range"
                     type="range" min="0" max="1" step="0.01">
            </div>
            <div class="ui-slider-row">
              <div class="ui-slider-header">
                <span class="ui-slider-name">opacity</span>
                <span class="ui-slider-value" id="ui-material-opacity-val"></span>
              </div>
              <input id="ui-material-opacity" class="ui-range"
                     type="range" min="0" max="1" step="0.01">
            </div>
          </div>
        </section>

        <section class="ui-section">
          <div class="ui-section__label">audio</div>
          <label class="ui-toggle ui-toggle--audio-enabled">
            <span class="ui-toggle__label">audio output</span>
            <input id="ui-audio-enabled" class="ui-toggle__input" type="checkbox">
            <span class="ui-toggle__track"></span>
          </label>
          <div class="ui-slider-row">
            <div class="ui-slider-header">
              <span class="ui-slider-name">audio reactivity</span>
              <span class="ui-slider-value" id="ui-audio-reactivity-val"></span>
            </div>
            <input id="ui-audio-reactivity" class="ui-range"
                   type="range" min="0" max="1" step="0.01">
          </div>
        </section>

        <div id="ui-mode-panels"></div>

        <section class="ui-section ui-section--last">
          <div class="ui-section__label">debug</div>
          <label class="ui-toggle">
            <span class="ui-toggle__label">fps</span>
            <input id="ui-show-fps" class="ui-toggle__input" type="checkbox">
            <span class="ui-toggle__track"></span>
          </label>
          <label class="ui-toggle">
            <span class="ui-toggle__label">mapped state</span>
            <input id="ui-show-mapped-state" class="ui-toggle__input" type="checkbox">
            <span class="ui-toggle__track"></span>
          </label>
          <label class="ui-toggle">
            <span class="ui-toggle__label">hidden state</span>
            <input id="ui-show-hidden-state" class="ui-toggle__input" type="checkbox">
            <span class="ui-toggle__track"></span>
          </label>
          <label class="ui-toggle">
            <span class="ui-toggle__label">input activity</span>
            <input id="ui-show-input-activity" class="ui-toggle__input" type="checkbox">
            <span class="ui-toggle__track"></span>
          </label>
          <label class="ui-toggle">
            <span class="ui-toggle__label">gru input history</span>
            <input id="ui-show-gru-input-history" class="ui-toggle__input" type="checkbox">
            <span class="ui-toggle__track"></span>
          </label>
          <label class="ui-toggle">
            <span class="ui-toggle__label">camera + hand tracking</span>
            <input id="ui-show-camera-analysis" class="ui-toggle__input" type="checkbox">
            <span class="ui-toggle__track"></span>
          </label>
          <button id="ui-reset-hidden-state" class="ui-action-btn" type="button">
            reset hidden state
          </button>
        </section>

      </div>`

    const q = <T extends HTMLElement>(sel: string): T =>
      panel.querySelector<T>(sel) as T

    const modeButtons = new Map<VisualizationMode, HTMLButtonElement>(
      VISUALIZATION_MODES.map(mode => [mode, q<HTMLButtonElement>(`[data-mode="${mode}"]`)])
    )
    const backgroundButtons = new Map<BackgroundMode, HTMLButtonElement>(
      BACKGROUND_OPTIONS.map(o => [
        o.value,
        q<HTMLButtonElement>(`[data-background="${o.value}"]`),
      ])
    )
    const materialButtons = new Map<SphereMaterialMode, HTMLButtonElement>(
      SPHERE_MATERIAL_OPTIONS.map(o => [
        o.value,
        q<HTMLButtonElement>(`[data-material="${o.value}"]`),
      ])
    )

    const modePanelsHost = q<HTMLDivElement>('#ui-mode-panels')

    const modePanels: Record<VisualizationMode, ModePanelRefs> = {
      particles: this.buildModePanel('particles', PARTICLE_SLIDERS as SliderDef<string>[]),
      sphere:    this.buildModePanel('sphere',    SPHERE_SLIDERS   as SliderDef<string>[]),
      surface:   this.buildModePanel('surface',   SURFACE_SLIDERS  as SliderDef<string>[]),
    }
    for (const mode of VISUALIZATION_MODES) modePanelsHost.appendChild(modePanels[mode].panel)

    return {
      panel,
      closeBtn:           q<HTMLButtonElement>('.ui-panel__close'),
      camera:             q<HTMLInputElement>('#ui-camera'),
      modeButtons,
      backgroundButtons,
      backgroundColorRow: q<HTMLElement>('.ui-background-color-row'),
      backgroundColor:    q<HTMLInputElement>('#ui-background-color'),
      backgroundColorVal: q('#ui-background-color-val'),
      materialSection:    q<HTMLElement>('.ui-material-section'),
      materialButtons,
      materialControls:   q<HTMLElement>('.ui-material-controls'),
      materialReflection: q<HTMLInputElement>('#ui-material-reflection'),
      materialReflectionVal: q('#ui-material-reflection-val'),
      materialOpacity: q<HTMLInputElement>('#ui-material-opacity'),
      materialOpacityVal: q('#ui-material-opacity-val'),
      audioEnabled:       q<HTMLInputElement>('#ui-audio-enabled'),
      audioReactivity:    q<HTMLInputElement>('#ui-audio-reactivity'),
      audioReactivityVal: q('#ui-audio-reactivity-val'),
      modePanels,
      showFPS:            q<HTMLInputElement>('#ui-show-fps'),
      showMappedState:    q<HTMLInputElement>('#ui-show-mapped-state'),
      showHiddenState:    q<HTMLInputElement>('#ui-show-hidden-state'),
      showInputActivity:  q<HTMLInputElement>('#ui-show-input-activity'),
      showGruInputHistory: q<HTMLInputElement>('#ui-show-gru-input-history'),
      showCameraAnalysis: q<HTMLInputElement>('#ui-show-camera-analysis'),
      resetHiddenState:   q<HTMLButtonElement>('#ui-reset-hidden-state'),
    }
  }

  /** Build a section containing all sliders + every colour picker for one mode. */
  private buildModePanel(mode: VisualizationMode, defs: SliderDef<string>[]): ModePanelRefs {
    const section = document.createElement('section')
    section.className = 'ui-section ui-mode-section'
    section.dataset.mode = mode

    const sliderRows = defs.map(d => `
      <div class="ui-slider-row">
        <div class="ui-slider-header">
          <span class="ui-slider-name">${d.label}</span>
          <span class="ui-slider-value" data-key="${d.key}-val"></span>
        </div>
        <input class="ui-range" type="range" min="0" max="1" step="0.01"
               data-key="${d.key}">
      </div>
    `).join('')

    const colorDefs = MODE_COLORS[mode]
    const colorRows = colorDefs.map(c => `
      <div class="ui-color-row">
        <span class="ui-color-label">${c.label}</span>
        <input class="ui-color-input" type="color" data-key="${c.key}">
        <span class="ui-color-value" data-key="${c.key}-val"></span>
      </div>
    `).join('')

    section.innerHTML = `
      <div class="ui-section__label">${mode} parameters</div>
      ${sliderRows}
      ${colorRows}
    `

    const sliders = new Map<string, { input: HTMLInputElement; val: HTMLElement }>()
    for (const d of defs) {
      const input = section.querySelector<HTMLInputElement>(`input[data-key="${d.key}"]`)!
      const val   = section.querySelector<HTMLElement>(`[data-key="${d.key}-val"]`)!
      sliders.set(d.key, { input, val })
    }
    const colors = new Map<string, { input: HTMLInputElement; val: HTMLElement }>()
    for (const c of colorDefs) {
      const input = section.querySelector<HTMLInputElement>(`input[data-key="${c.key}"]`)!
      const val   = section.querySelector<HTMLElement>(`[data-key="${c.key}-val"]`)!
      colors.set(c.key, { input, val })
    }

    return { panel: section, sliders, colors }
  }

  // ── event binding ──────────────────────────────────────────────────────

  private bindEvents(): void {
    const r = this.refs!

    r.closeBtn.addEventListener('click', () => this.closePanel())
    r.camera.addEventListener('change', () =>
      this.store.updateSettings({ cameraEnabled: r.camera.checked }))

    r.modeButtons.forEach((btn, mode) =>
      btn.addEventListener('click', () =>
        this.store.updateSettings({ visualizationMode: mode })))
    r.backgroundButtons.forEach((btn, background) =>
      btn.addEventListener('click', () =>
        this.store.updateSettings({ background })))
    r.backgroundColor.addEventListener('input', () => {
      r.backgroundColorVal.textContent = r.backgroundColor.value
      this.store.updateSettings({ backgroundColor: r.backgroundColor.value })
    })
    r.materialButtons.forEach((btn, material) =>
      btn.addEventListener('click', () =>
        this.updateModeSetting('sphere', 'material', material)))
    r.materialReflection.addEventListener('input', () => {
      const v = parseFloat(r.materialReflection.value)
      r.materialReflectionVal.textContent = fmt(v)
      this.updateModeSetting('sphere', 'reflection', v)
    })
    r.materialOpacity.addEventListener('input', () => {
      const v = parseFloat(r.materialOpacity.value)
      r.materialOpacityVal.textContent = fmt(v)
      this.updateModeSetting('sphere', 'opacity', v)
    })

    r.audioEnabled.addEventListener('change', () => {
      this.store.updateSettings({ audioEnabled: r.audioEnabled.checked })
      this.handlers.onAudioToggle?.(r.audioEnabled.checked)
    })
    r.audioReactivity.addEventListener('input', () => {
      const v = parseFloat(r.audioReactivity.value)
      r.audioReactivityVal.textContent = fmt(v)
      this.store.updateSettings({ audioReactivity: v })
    })

    // Bind mode-panel sliders + accent pickers
    for (const mode of VISUALIZATION_MODES) {
      const mp = r.modePanels[mode]
      mp.sliders.forEach(({ input, val }, key) => {
        input.addEventListener('input', () => {
          const v = parseFloat(input.value)
          val.textContent = fmt(v)
          this.updateModeSetting(mode, key, v)
        })
      })
      mp.colors.forEach(({ input, val }, key) => {
        input.addEventListener('input', () => {
          val.textContent = input.value
          this.updateModeSetting(mode, key, input.value)
        })
      })
    }

    r.showFPS.addEventListener('change', () =>
      this.store.updateSettings({ showFPS: r.showFPS.checked }))
    r.showMappedState.addEventListener('change', () =>
      this.store.updateSettings({ showMappedState: r.showMappedState.checked }))
    r.showHiddenState.addEventListener('change', () =>
      this.store.updateSettings({ showHiddenState: r.showHiddenState.checked }))
    r.showInputActivity.addEventListener('change', () =>
      this.store.updateSettings({ showInputActivity: r.showInputActivity.checked }))
    r.showGruInputHistory.addEventListener('change', () =>
      this.store.updateSettings({ showGruInputHistory: r.showGruInputHistory.checked }))
    r.showCameraAnalysis.addEventListener('change', () =>
      this.store.updateSettings({ showCameraAnalysis: r.showCameraAnalysis.checked }))

    r.resetHiddenState.addEventListener('click', () => {
      this.handlers.onResetHiddenState?.()
    })
  }

  // ── store updates: nested setter for mode panels ───────────────────────

  private updateModeSetting(mode: VisualizationMode, key: string, value: number | string | boolean): void {
    const current = this.store.get().settings[mode]
    const next = { ...current, [key]: value }
    this.store.updateSettings({ [mode]: next } as Partial<UserSettings>)
  }

  // ── panel open / close ─────────────────────────────────────────────────

  private openPanel():  void { this.refs?.panel.classList.add('ui-panel--open')    }
  private closePanel(): void { this.refs?.panel.classList.remove('ui-panel--open') }

  // ── sync DOM ← store ──────────────────────────────────────────────────

  private syncFromStore(): void {
    const { settings } = this.store.get()
    if (settings === this.lastSettings || !this.refs) return
    this.lastSettings = settings

    const r = this.refs

    r.camera.checked = settings.cameraEnabled

    r.modeButtons.forEach((btn, mode) =>
      btn.classList.toggle('ui-mode-btn--active',
                           settings.visualizationMode === mode))
    r.backgroundButtons.forEach((btn, background) =>
      btn.classList.toggle('ui-option-btn--active',
                           settings.background === background))
    const colorBackground = settings.background === 'default'
    r.backgroundColorRow.hidden = !colorBackground
    r.backgroundColor.value = settings.backgroundColor
    r.backgroundColorVal.textContent = settings.backgroundColor
    r.materialSection.classList.toggle(
      'ui-material-section--active',
      settings.visualizationMode === 'sphere',
    )
    r.materialButtons.forEach((btn, material) =>
      btn.classList.toggle('ui-option-btn--active',
                           settings.sphere.material === material))
    const showMaterialControls =
      settings.visualizationMode === 'sphere' && settings.sphere.material === 'default'
    r.materialControls.hidden = !showMaterialControls
    setSlider(r.materialReflection, r.materialReflectionVal, settings.sphere.reflection)
    setSlider(r.materialOpacity, r.materialOpacityVal, settings.sphere.opacity)

    r.audioEnabled.checked = settings.audioEnabled
    setSlider(r.audioReactivity, r.audioReactivityVal, settings.audioReactivity)

    // Sync each mode panel and toggle visibility based on active mode.
    for (const mode of VISUALIZATION_MODES) {
      const mp     = r.modePanels[mode]
      const sub    = settings[mode] as unknown as Record<string, number | string | boolean>
      const active = settings.visualizationMode === mode
      mp.panel.classList.toggle('ui-mode-section--active', active)

      mp.sliders.forEach(({ input, val }, key) => {
        const v = sub[key] as number
        setSlider(input, val, v)
      })
      mp.colors.forEach(({ input, val }, key) => {
        const c = sub[key] as string
        input.value = c
        val.textContent = c
      })
    }

    r.showFPS.checked       = settings.showFPS
    r.showMappedState.checked = settings.showMappedState
    r.showHiddenState.checked = settings.showHiddenState
    r.showInputActivity.checked = settings.showInputActivity
    r.showGruInputHistory.checked = settings.showGruInputHistory
    r.showCameraAnalysis.checked = settings.showCameraAnalysis
  }
}

// ─── Module-level helpers ─────────────────────────────────────────────────

function fmt(v: number): string {
  return v.toFixed(2)
}

function setSlider(input: HTMLInputElement, label: HTMLElement, value: number): void {
  input.value       = String(value)
  label.textContent = fmt(value)
}
