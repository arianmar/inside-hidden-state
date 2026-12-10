import { Renderer }         from '../rendering/Renderer'
import { SceneManager }     from '../rendering/SceneManager'
import { Store }            from '../state/Store'
import { UIController }     from '../ui/UIController'
import { Logger }           from '../utils/Logger'
import { AppConfig }        from './AppConfig'
import { InputManager }     from '../inputs/InputManager'
import { Pipeline }         from './Pipeline'
import { VisualController } from '../visuals/VisualController'
import { AudioEngine }      from '../audio/AudioEngine'
import { DebugOverlay }     from '../ui/DebugOverlay'
import type { VisualizationMode } from './AppConfig'
import {
  createRuntimePerformanceSnapshot,
  type RuntimePerformanceSnapshot,
} from './RuntimePerformance'

export class App {
  private readonly store:        Store
  private readonly renderer:     Renderer
  private readonly sceneManager: SceneManager
  private readonly ui:           UIController
  private readonly inputManager: InputManager
  private readonly pipeline:     Pipeline
  private readonly visuals:      VisualController
  private readonly audio:        AudioEngine
  private readonly debug:        DebugOverlay

  private animationId = 0
  private lastTime    = 0
  private lastViewMode: VisualizationMode | null = null
  private running = false
  private readonly runtimePerformance: RuntimePerformanceSnapshot =
    createRuntimePerformanceSnapshot()

  constructor() {
    this.store        = new Store()
    this.renderer     = new Renderer()
    this.sceneManager = new SceneManager()

    this.inputManager = new InputManager(this.store)
    this.pipeline     = new Pipeline(this.inputManager)
    this.visuals      = new VisualController(this.sceneManager.scene)
    this.audio        = new AudioEngine()
    this.debug        = new DebugOverlay()

    this.sceneManager.setupEnvironment(this.renderer.three)
    this.ui = new UIController(this.store, {
      onResetHiddenState: () => {
        this.pipeline.resetState()
        this.visuals.reset()
        this.debug.reset()
        Logger.info('hidden state reset')
      },
      onAudioToggle: enabled => {
        if (enabled) void this.audio.start()
        else this.audio.stop()
      },
    })

    this.sceneManager.setupOrbitControls(this.renderer.canvas)
    Logger.info(`${AppConfig.title} — ready`)
  }

  start(): void {
    if (this.running) return
    this.running = true
    this.ui.init()

    // Audio requires a user gesture — start on the first interaction.
    const tryStartAudio = (): void => {
      if (this.store.get().settings.audioEnabled) void this.audio.start()
    }
    document.addEventListener('click',      tryStartAudio, { once: true })
    document.addEventListener('touchstart', tryStartAudio, { once: true })

    this.lastTime = performance.now()
    this.loop(this.lastTime)
    Logger.info('loop started')
  }

  stop(): void {
    if (!this.running) return
    this.running = false
    cancelAnimationFrame(this.animationId)
  }

  private loop = (time: number): void => {
    if (!this.running) return
    this.animationId = requestAnimationFrame(this.loop)
    const dt = (time - this.lastTime) / 1000
    this.lastTime = time

    const { settings } = this.store.get()
    if (settings.visualizationMode !== this.lastViewMode) {
      this.lastViewMode = settings.visualizationMode
      this.sceneManager.setModeView(settings.visualizationMode)
    }
    this.sceneManager.updateBackground(settings.background, settings.backgroundColor)
    const frame = this.pipeline.step(dt)
    this.runtimePerformance.pipelineCpuMs = frame.pipelineCpuMs

    this.visuals.ensureMode(settings.visualizationMode)
    this.visuals.updateMappedState(frame.mapped.visual)
    const visualStart = performance.now()
    const visualUpdated = this.visuals.updateSimulation(settings, dt)
    this.runtimePerformance.visualSimulationCpuMs = performance.now() - visualStart
    if (settings.audioEnabled) this.audio.update(frame.mapped.audio, settings.audioReactivity)
    if (!settings.audioEnabled) this.audio.stop()
    const visualDebug = this.visuals.getDebugInfo()
    this.debug.setVisible(
      settings.showMappedState,
      settings.showFPS,
      settings.showHiddenState,
      settings.showInputActivity,
      settings.showGruInputHistory,
      settings.showCameraAnalysis,
    )
    this.debug.update(
      this.pipeline.getDebug(),
      frame.hiddenState,
      frame.mapped.visual,
      frame.inputActivity,
      frame.encoderInput,
      frame.cameraDebug,
      frame.stateUpdateCount,
      visualUpdated,
      this.runtimePerformance,
      settings,
      dt,
      visualDebug,
    )

    this.sceneManager.updateControls(dt)
    const renderPerformance = this.renderer.render(
      this.sceneManager.scene,
      this.sceneManager.camera,
    )
    this.runtimePerformance.renderSubmitCpuMs = renderPerformance.renderSubmitCpuMs
    this.runtimePerformance.drawCalls = renderPerformance.drawCalls
    this.runtimePerformance.triangles = renderPerformance.triangles
    this.runtimePerformance.points = renderPerformance.points
    this.runtimePerformance.lines = renderPerformance.lines
  }

  dispose(): void {
    this.stop()
    this.pipeline.dispose()
    this.inputManager.dispose()
    this.audio.dispose()
    this.visuals.dispose()
    this.debug.dispose()
    this.ui.dispose()
    this.renderer.dispose()
    this.sceneManager.dispose()
  }
}
