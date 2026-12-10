import type { StateDebugSnapshot, VisualParams } from '../mapping/StateMapper'
import type {
  EncoderActivitySnapshot,
  EncoderInputSnapshot,
} from '../fusion/FusionLayer'
import type { HiddenStateVector } from '../types/core'
import type { UserSettings } from '../app/AppConfig'
import { AppConfig } from '../app/AppConfig'
import type { VisualDebugInfo } from '../visuals/IVisual'
import type { CameraDebugSnapshot } from '../encoders/CameraEncoder'
import type { RuntimePerformanceSnapshot } from '../app/RuntimePerformance'
import {
  CAMERA_FEATURES,
  CAMERA_FEATURE_NAMES,
  CAMERA_FEATURE_SIZE,
  CAMERA_FEATURE_START,
  FUSION_OUTPUT_SIZE,
} from '../fusion/FeatureLayout'

const GRU_GRAPH_WIDTH = 212
const GRU_GRAPH_HEIGHT = 96
const ACTIVITY_PULSE_SECONDS = 0.18
const VECTOR_COLUMN_WIDTH = 8
const VECTOR_ROW_HEIGHT = 9
const VECTOR_OVERSCAN_COLUMNS = 64
const INPUT_HISTORY_CAPACITY = AppConfig.pipelineHz * 120
const CAMERA_DEBUG_WIDTH = 320
const CAMERA_DEBUG_HEIGHT = 240

const HAND_CHAINS: ReadonlyArray<{
  indices: readonly number[]
  color: string
  label: string
}> = [
  { indices: [0, 1, 2, 3, 4], color: '#ffb24a', label: 'thumb' },
  { indices: [0, 5, 6, 7, 8], color: '#5ee6ff', label: 'index' },
  { indices: [0, 9, 10, 11, 12], color: '#79f28b', label: 'middle' },
  { indices: [0, 13, 14, 15, 16], color: '#d994ff', label: 'ring' },
  { indices: [0, 17, 18, 19, 20], color: '#ff7895', label: 'pinky' },
]
const PALM_CHAIN = [5, 9, 13, 17, 5] as const
const HUE_COLORS = ['#ff4c4c', '#ffe25b', '#57df74', '#57e4e4', '#5b83ff', '#d96cff'] as const

interface GruInputHistoryItem {
  vector: Float32Array
  cameraNonZero: boolean
}

interface GruInputHistoryReader {
  readonly length: number
  get(index: number): GruInputHistoryItem | undefined
}

class FixedInputHistory implements GruInputHistoryReader {
  private readonly items = new Array<GruInputHistoryItem | undefined>(INPUT_HISTORY_CAPACITY)
  private start = 0
  private _length = 0

  get length(): number {
    return this._length
  }

  push(item: GruInputHistoryItem): void {
    if (this._length < INPUT_HISTORY_CAPACITY) {
      this.items[(this.start + this._length) % INPUT_HISTORY_CAPACITY] = item
      this._length++
      return
    }
    this.items[this.start] = item
    this.start = (this.start + 1) % INPUT_HISTORY_CAPACITY
  }

  get(index: number): GruInputHistoryItem | undefined {
    if (index < 0 || index >= this._length) return undefined
    return this.items[(this.start + index) % INPUT_HISTORY_CAPACITY]
  }

  clear(): void {
    this.items.fill(undefined)
    this.start = 0
    this._length = 0
  }
}

interface TimelineRenderState {
  version: number
  renderLeft: number
  renderRight: number
  cssHeight: number
  dpr: number
  start: number
  size: number
}

interface DebugSection {
  root: HTMLElement
  body: HTMLElement
}

export class DebugOverlay {
  private readonly _box: HTMLDivElement
  private readonly _activity: HTMLDivElement
  private readonly _fpsSection: DebugSection
  private readonly _cameraAnalysisSection: DebugSection
  private readonly _cameraVizSection: DebugSection
  private readonly _outputSection: DebugSection
  private readonly _hiddenSection: DebugSection
  private readonly _gruSection: DebugSection
  private readonly _gru: HTMLCanvasElement
  private readonly _ctx: CanvasRenderingContext2D
  private readonly _cameraCanvas: HTMLCanvasElement
  private readonly _cameraCtx: CanvasRenderingContext2D
  private readonly _cameraSourceCanvas: HTMLCanvasElement
  private readonly _cameraSourceCtx: CanvasRenderingContext2D
  private readonly _cameraReadout: HTMLDivElement

  private _showFPS = false
  private _showMappedState = false
  private _showHiddenState = false
  private _showInputActivity = false
  private _showGruInputHistory = false
  private _showCameraAnalysis = false
  private _fps = 0
  private _tickWindow = 0
  private _gruTicksInWindow = 0
  private _visualTicksInWindow = 0
  private _gruTicksPerSecond = 0
  private _visualTicksPerSecond = 0
  private _dpr = 0
  private _cameraActivityPulse = 0
  private _inputHistoryVersion = 0
  private _renderedCameraVersion = -1
  private _renderedCameraFrameSequence = -1
  private _renderedHandDetectionSequence = -1
  private _renderedCameraReadoutKey = ''
  private _renderedCameraEmptyLabel = 'camera off'
  private readonly _inputHistory = new FixedInputHistory()
  private readonly _timelineRafs = new WeakMap<HTMLDivElement, number>()
  private readonly _timelineRenderStates = new WeakMap<HTMLDivElement, TimelineRenderState>()

  constructor() {
    this._box = document.createElement('div')
    this._box.className = 'debug-overlay'

    this._activity = document.createElement('div')
    this._activity.className = 'debug-activity'

    this._fpsSection = buildSection('timing')
    this._cameraAnalysisSection = buildSection(
      'camera + hand tracking | gru input values',
      'debug-section--camera-analysis',
    )
    this._cameraVizSection = buildSection('gru input history', 'debug-section--input')
    this._outputSection = buildSection('mapped state')
    this._hiddenSection = buildSection('hidden state')
    this._gruSection = buildSection('hidden graph', 'debug-section--graph')

    this._gru = document.createElement('canvas')
    this._gru.className = 'debug-hidden-canvas'
    const ctx = this._gru.getContext('2d')
    if (!ctx) throw new Error('Unable to create GRU debug canvas')
    this._ctx = ctx
    this._resizeGRUCanvas()
    this._gruSection.body.appendChild(this._gru)

    this._cameraCanvas = document.createElement('canvas')
    this._cameraCanvas.className = 'debug-camera-canvas'
    this._cameraCanvas.width = CAMERA_DEBUG_WIDTH
    this._cameraCanvas.height = CAMERA_DEBUG_HEIGHT
    const cameraCtx = this._cameraCanvas.getContext('2d')
    if (!cameraCtx) throw new Error('Unable to create camera debug canvas')
    this._cameraCtx = cameraCtx
    this._cameraSourceCanvas = document.createElement('canvas')
    this._cameraSourceCanvas.width = CAMERA_DEBUG_WIDTH
    this._cameraSourceCanvas.height = CAMERA_DEBUG_HEIGHT
    const cameraSourceCtx = this._cameraSourceCanvas.getContext('2d')
    if (!cameraSourceCtx) throw new Error('Unable to create camera source canvas')
    this._cameraSourceCtx = cameraSourceCtx
    this._cameraReadout = document.createElement('div')
    this._cameraReadout.className = 'debug-camera-readout'
    this._cameraAnalysisSection.body.appendChild(this._cameraCanvas)
    this._cameraAnalysisSection.body.appendChild(this._cameraReadout)
    this._drawCameraEmpty('camera off')

    this._box.appendChild(this._activity)
    this._box.appendChild(this._fpsSection.root)
    this._box.appendChild(this._cameraAnalysisSection.root)
    this._box.appendChild(this._cameraVizSection.root)
    this._box.appendChild(this._outputSection.root)
    this._box.appendChild(this._hiddenSection.root)
    this._box.appendChild(this._gruSection.root)
    document.body.appendChild(this._box)
  }

  setVisible(
    showMappedState: boolean,
    showFPS: boolean,
    showHiddenState: boolean,
    showInputActivity: boolean,
    showGruInputHistory: boolean,
    showCameraAnalysis: boolean,
  ): void {
    this._showMappedState = showMappedState
    this._showFPS = showFPS
    this._showHiddenState = showHiddenState
    this._showInputActivity = showInputActivity
    this._showGruInputHistory = showGruInputHistory
    this._showCameraAnalysis = showCameraAnalysis

    const visible =
      showMappedState
      || showFPS
      || showHiddenState
      || showInputActivity
      || showGruInputHistory
      || showCameraAnalysis
    this._box.style.display = visible ? 'flex' : 'none'
    this._box.classList.toggle('debug-overlay--camera', showCameraAnalysis)
    this._activity.style.display = showInputActivity ? 'flex' : 'none'
    this._fpsSection.root.style.display = showFPS ? 'block' : 'none'
    this._cameraAnalysisSection.root.style.display = showCameraAnalysis ? 'block' : 'none'
    this._cameraVizSection.root.style.display = showGruInputHistory ? 'block' : 'none'
    this._outputSection.root.style.display = showMappedState ? 'block' : 'none'
    this._hiddenSection.root.style.display = showHiddenState ? 'block' : 'none'
    this._gruSection.root.style.display = showHiddenState ? 'block' : 'none'
  }

  update(
    snap: StateDebugSnapshot,
    hidden: HiddenStateVector,
    visual: VisualParams,
    activity: EncoderActivitySnapshot,
    input: EncoderInputSnapshot,
    cameraDebug: CameraDebugSnapshot,
    stateUpdateCount: number,
    visualUpdated: boolean,
    performanceSnapshot: RuntimePerformanceSnapshot,
    settings: UserSettings,
    dt: number,
    visualDebug: VisualDebugInfo,
  ): void {
    this._updateTiming(stateUpdateCount, visualUpdated, dt)
    if (this._showFPS) {
      const instant = dt > 0 ? 1 / dt : 0
      this._fps += (instant - this._fps) * 0.08
      this._fpsSection.body.textContent = [
        `render ${Math.round(this._fps).toString().padStart(3, ' ')} fps`,
        `gru    ${this._gruTicksPerSecond.toFixed(1).padStart(5, ' ')} tps`,
        `visual ${this._visualTicksPerSecond.toFixed(1).padStart(5, ' ')} tps`,
        '',
        'last cpu duration',
        `pipeline       ${fmtMs(performanceSnapshot.pipelineCpuMs)}`,
        `camera frame   ${fmtMs(cameraDebug.cameraAnalysisCpuMs)}`,
        `hand inference ${fmtMs(cameraDebug.handInferenceCpuMs)}`,
        `visual sim     ${fmtMs(performanceSnapshot.visualSimulationCpuMs)}`,
        `render submit  ${fmtMs(performanceSnapshot.renderSubmitCpuMs)}`,
        '',
        `webgl calls    ${formatCount(performanceSnapshot.drawCalls)}`,
        `triangles      ${formatCount(performanceSnapshot.triangles)}`,
        `points         ${formatCount(performanceSnapshot.points)}`,
        `lines          ${formatCount(performanceSnapshot.lines)}`,
      ].join('\n')
    }

    if (this._showInputActivity) this._renderInputActivity(activity, dt)
    if (this._showCameraAnalysis) this._renderCameraAnalysis(cameraDebug, input.camera)
    if (this._showGruInputHistory) {
      this._recordInputVisuals(input, stateUpdateCount)
    }

    if (this._showGruInputHistory) this._renderCameraInputViz()

    if (this._showMappedState) {
      this._outputSection.body.textContent =
        modeOutputLines(snap, visual, settings, visualDebug).join('\n')
    }

    if (this._showHiddenState) {
      const stats = hiddenStats(hidden)
      this._hiddenSection.body.textContent = [
        `mean      ${fmtSigned(stats.mean)}`,
        `max |h|   ${fmt(stats.maxAbs)}`,
      ].join('\n')
      this._drawGRU(hidden)
    }
  }

  dispose(): void {
    this._box.remove()
  }

  reset(): void {
    this._cameraActivityPulse = 0
    this._inputHistoryVersion++
    this._renderedCameraVersion = -1
    this._renderedCameraFrameSequence = -1
    this._renderedHandDetectionSequence = -1
    this._renderedCameraReadoutKey = ''
    this._renderedCameraEmptyLabel = 'waiting for camera frame'
    this._inputHistory.clear()
    this._tickWindow = 0
    this._gruTicksInWindow = 0
    this._visualTicksInWindow = 0
    this._gruTicksPerSecond = 0
    this._visualTicksPerSecond = 0
    this._activity.innerHTML = ''
    this._cameraVizSection.body.replaceChildren()
    this._drawCameraEmpty('waiting for camera frame')
    this._cameraReadout.textContent = ''
  }

  private _updateTiming(
    stateUpdateCount: number,
    visualUpdated: boolean,
    dt: number,
  ): void {
    const safeDt = Math.min(0.25, Math.max(0, dt))
    this._tickWindow += safeDt
    this._gruTicksInWindow += stateUpdateCount
    if (visualUpdated) this._visualTicksInWindow++
    if (this._tickWindow < 0.5) return
    this._gruTicksPerSecond = this._gruTicksInWindow / this._tickWindow
    this._visualTicksPerSecond = this._visualTicksInWindow / this._tickWindow
    this._tickWindow = 0
    this._gruTicksInWindow = 0
    this._visualTicksInWindow = 0
  }

  private _renderCameraAnalysis(
    camera: CameraDebugSnapshot,
    features: Float32Array,
  ): void {
    const frame = camera.frame
    if (!frame) {
      const label = camera.active ? 'waiting for camera frame' : 'camera off'
      if (this._renderedCameraFrameSequence !== -1 || label !== this._renderedCameraEmptyLabel) {
        this._drawCameraEmpty(label)
        this._renderedCameraFrameSequence = -1
        this._renderedHandDetectionSequence = -1
        this._renderedCameraEmptyLabel = label
      }
    } else if (
      frame.sequence !== this._renderedCameraFrameSequence
      || camera.handDetectionFrameSequence !== this._renderedHandDetectionSequence
    ) {
      this._cameraSourceCtx.putImageData(frame.image, 0, 0)
      this._cameraCtx.save()
      this._cameraCtx.setTransform(-1, 0, 0, 1, CAMERA_DEBUG_WIDTH, 0)
      this._cameraCtx.drawImage(this._cameraSourceCanvas, 0, 0)
      this._cameraCtx.restore()
      drawCameraFeatureOverlay(this._cameraCtx, camera, features)
      this._renderedCameraFrameSequence = frame.sequence
      this._renderedHandDetectionSequence = camera.handDetectionFrameSequence
      this._renderedCameraEmptyLabel = ''
    }

    const readoutKey = [
      camera.active ? 1 : 0,
      frame?.sequence ?? 0,
      camera.handTrackerStatus,
      camera.handLandmarkCount,
      camera.handDetectionFrameSequence,
    ].join('|')
    if (readoutKey !== this._renderedCameraReadoutKey) {
      this._cameraReadout.textContent = cameraAnalysisLines(camera, features).join('\n')
      this._renderedCameraReadoutKey = readoutKey
    }
  }

  private _drawCameraEmpty(label: string): void {
    const ctx = this._cameraCtx
    ctx.clearRect(0, 0, CAMERA_DEBUG_WIDTH, CAMERA_DEBUG_HEIGHT)
    ctx.fillStyle = '#08090b'
    ctx.fillRect(0, 0, CAMERA_DEBUG_WIDTH, CAMERA_DEBUG_HEIGHT)
    ctx.fillStyle = 'rgba(255,255,255,0.46)'
    ctx.font = '12px ui-monospace, SFMono-Regular, Menlo, monospace'
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.fillText(label, CAMERA_DEBUG_WIDTH * 0.5, CAMERA_DEBUG_HEIGHT * 0.5)
  }

  private _renderInputActivity(activity: EncoderActivitySnapshot, dt: number): void {
    this._cameraActivityPulse = activity.cameraFrameFresh
      ? ACTIVITY_PULSE_SECONDS
      : Math.max(0, this._cameraActivityPulse - dt)
    this._activity.innerHTML = activityDot(
      activity.cameraActive ? 'camera frame' : 'camera off',
      '#19d66b',
      this._cameraActivityPulse > 0,
    )
  }

  private _recordInputVisuals(
    input: EncoderInputSnapshot,
    stateUpdateCount: number,
  ): void {
    for (let step = 0; step < stateUpdateCount; step++) {
      const vector = new Float32Array(FUSION_OUTPUT_SIZE)
      vector.set(input.camera, CAMERA_FEATURE_START)
      this._inputHistory.push({
        vector,
        cameraNonZero: hasVectorEnergy(input.camera),
      })
      this._inputHistoryVersion++
    }
  }

  private _renderCameraInputViz(): void {
    if (this._renderedCameraVersion === this._inputHistoryVersion) return
    this._renderVectorInputViz(
      this._cameraVizSection,
      'debug-input-strip--camera',
      CAMERA_FEATURE_START,
      CAMERA_FEATURE_SIZE,
      CAMERA_FEATURE_NAMES,
      [25, 214, 107],
      item => item.cameraNonZero,
      'no gru input yet',
      () => { this._renderedCameraVersion = -1 },
    )
    this._renderedCameraVersion = this._inputHistoryVersion
  }

  private _renderVectorInputViz(
    section: DebugSection,
    stripClass: string,
    start: number,
    size: number,
    names: readonly string[],
    color: readonly [number, number, number],
    activeForItem: (item: GruInputHistoryItem) => boolean,
    emptyText: string,
    onScroll: () => void,
  ): void {
    const strip = this._ensureVectorStrip(section, stripClass, names, size)
    if (this._inputHistory.length === 0) {
      const empty = document.createElement('span')
      empty.className = 'debug-viz-empty'
      empty.textContent = emptyText
      strip.replaceChildren(empty)
      section.body.querySelector('.debug-jump-live')?.remove()
      this._timelineRenderStates.delete(strip)
      return
    }

    const shouldFollowLive = strip.dataset.followLive !== '0'
    let virtual = strip.querySelector<HTMLDivElement>('.debug-vector-virtual')
    if (!virtual) {
      virtual = document.createElement('div')
      virtual.className = 'debug-vector-virtual'
      strip.replaceChildren(virtual)
    }
    let canvas = virtual.querySelector<HTMLCanvasElement>('canvas.debug-vector-canvas')
    if (!canvas) {
      canvas = document.createElement('canvas')
      canvas.className = 'debug-vector-canvas'
      virtual.appendChild(canvas)
    }
    const wrapper = strip.parentElement as HTMLDivElement | null
    const jumpButton = ensureJumpButton(wrapper ?? strip)

    const availableWidth = Math.max(1, strip.clientWidth)
    const sampleCount = this._inputHistory.length
    const scrollWidth = Math.max(
      availableWidth,
      sampleCount * VECTOR_COLUMN_WIDTH,
    )
    const cssHeight = size * VECTOR_ROW_HEIGHT
    virtual.style.width = `${scrollWidth}px`
    virtual.style.height = `${cssHeight}px`
    if (shouldFollowLive) {
      strip.dataset.autoScroll = '1'
      strip.scrollLeft = maxTimelineScroll(sampleCount, availableWidth)
      strip.dataset.autoScroll = '0'
    } else {
      clampTimelineScroll(strip, sampleCount)
    }

    const ctx = canvas.getContext('2d')
    if (!ctx) return
    const draw = (): void => {
      const currentWidth = Math.max(1, strip.clientWidth)
      const currentSampleCount = this._inputHistory.length
      const currentScrollLeft = clampTimelineScroll(strip, currentSampleCount)
      const first = clampIndex(
        Math.floor(currentScrollLeft / VECTOR_COLUMN_WIDTH) - VECTOR_OVERSCAN_COLUMNS,
        currentSampleCount,
      )
      const end = clampIndex(
        Math.ceil((currentScrollLeft + currentWidth) / VECTOR_COLUMN_WIDTH) + VECTOR_OVERSCAN_COLUMNS,
        currentSampleCount,
      )
      const renderLeft = first * VECTOR_COLUMN_WIDTH
      const renderRight = Math.max(
        currentScrollLeft + currentWidth,
        end * VECTOR_COLUMN_WIDTH,
      )
      const renderWidth = Math.max(currentWidth, Math.ceil(renderRight - renderLeft))
      const dpr = Math.max(1, window.devicePixelRatio || 1)
      const cached = this._timelineRenderStates.get(strip)
      const viewportCovered =
        cached
        && cached.version === this._inputHistoryVersion
        && cached.start === start
        && cached.size === size
        && cached.cssHeight === cssHeight
        && cached.dpr === dpr
        && cached.renderLeft <= currentScrollLeft
        && cached.renderRight >= currentScrollLeft + currentWidth
      if (viewportCovered) {
        updateJumpButton(jumpButton, strip, currentSampleCount)
        return
      }

      canvas.style.left = `${renderLeft}px`
      canvas.style.width = `${renderWidth}px`
      canvas.style.height = `${cssHeight}px`
      canvas.width = Math.max(1, Math.round(renderWidth * dpr))
      canvas.height = Math.max(1, Math.round(cssHeight * dpr))
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      drawVectorTimeline(
        ctx,
        this._inputHistory,
        renderLeft,
        renderWidth,
        cssHeight,
        start,
        size,
        color,
        activeForItem,
      )
      this._timelineRenderStates.set(strip, {
        version: this._inputHistoryVersion,
        renderLeft,
        renderRight: renderLeft + renderWidth,
        cssHeight,
        dpr,
        start,
        size,
      })
      updateJumpButton(jumpButton, strip, currentSampleCount)
    }

    strip.onscroll = () => {
      clampTimelineScroll(strip, this._inputHistory.length)
      if (strip.dataset.autoScroll !== '1') {
        strip.dataset.followLive = timelineAtEnd(strip, this._inputHistory.length) ? '1' : '0'
      }
      onScroll()
      this._scheduleTimelineDraw(strip, draw)
    }
    jumpButton.onclick = () => {
      strip.dataset.followLive = '1'
      strip.dataset.autoScroll = '1'
      strip.scrollLeft = maxTimelineScroll(this._inputHistory.length, Math.max(1, strip.clientWidth))
      strip.dataset.autoScroll = '0'
      draw()
    }
    draw()
  }

  private _scheduleTimelineDraw(strip: HTMLDivElement, draw: () => void): void {
    const pending = this._timelineRafs.get(strip)
    if (pending !== undefined) return
    const raf = requestAnimationFrame(() => {
      this._timelineRafs.delete(strip)
      draw()
    })
    this._timelineRafs.set(strip, raf)
  }

  private _ensureVectorStrip(
    section: DebugSection,
    extraClass: string,
    names: readonly string[],
    size: number,
  ): HTMLDivElement {
    let wrapper = section.body.querySelector<HTMLDivElement>('.debug-vector-wrap')
    let labels = section.body.querySelector<HTMLDivElement>('.debug-vector-labels')
    let strip = section.body.querySelector<HTMLDivElement>('.debug-input-strip')
    if (!wrapper || !labels || !strip) {
      wrapper = document.createElement('div')
      wrapper.className = 'debug-vector-wrap'
      labels = document.createElement('div')
      labels.className = 'debug-vector-labels'
      strip = document.createElement('div')
      wrapper.appendChild(labels)
      wrapper.appendChild(strip)
      section.body.replaceChildren(wrapper)
    }

    labels.style.height = `${size * VECTOR_ROW_HEIGHT}px`
    if (labels.dataset.names !== names.join('|')) {
      labels.dataset.names = names.join('|')
      const fragment = document.createDocumentFragment()
      for (let row = 0; row < size; row++) {
        const label = document.createElement('span')
        label.className = 'debug-vector-label'
        label.textContent = shortName(names[row] ?? String(row))
        fragment.appendChild(label)
      }
      labels.replaceChildren(fragment)
    }

    strip.style.position = 'relative'
    strip.className = `debug-input-strip ${extraClass}`
    return strip
  }

  private _drawGRU(hidden: HiddenStateVector): void {
    this._resizeGRUCanvas()
    const ctx = this._ctx
    const w = GRU_GRAPH_WIDTH
    const h = GRU_GRAPH_HEIGHT
    ctx.clearRect(0, 0, w, h)

    const graphX = 12
    const graphY = 7
    const graphW = w - 16
    const graphH = h - 22
    const midY = graphY + graphH * 0.5

    ctx.strokeStyle = 'rgba(255,255,255,0.13)'
    ctx.lineWidth = 1
    ctx.beginPath()
    ctx.moveTo(graphX, midY)
    ctx.lineTo(graphX + graphW, midY)
    ctx.stroke()

    const barGap = 1
    const barW = graphW / hidden.length - barGap
    ctx.beginPath()
    for (let i = 0; i < hidden.length; i++) {
      const v = Math.max(-1, Math.min(1, hidden[i]))
      const mag = Math.min(1, Math.abs(v) * 2.8)
      const x = graphX + i * (barW + barGap)
      const barH = mag * (graphH * 0.48)
      const lineY = midY - v * (graphH * 0.48)

      ctx.fillStyle = v >= 0
        ? `rgba(168,196,255,${0.20 + mag * 0.66})`
        : `rgba(255,118,96,${0.18 + mag * 0.58})`
      if (v >= 0) ctx.fillRect(x, midY - barH, barW, barH)
      else ctx.fillRect(x, midY, barW, barH)

      if (i === 0) ctx.moveTo(x + barW * 0.5, lineY)
      else ctx.lineTo(x + barW * 0.5, lineY)
    }
    ctx.strokeStyle = 'rgba(255,255,255,0.62)'
    ctx.lineWidth = 1
    ctx.stroke()

    ctx.fillStyle = 'rgba(255,255,255,0.22)'
    ctx.fillText('0', graphX - 1, h - 4)
    ctx.fillText('31', graphX + graphW - 13, h - 4)
  }

  private _resizeGRUCanvas(): void {
    const dpr = Math.max(1, window.devicePixelRatio || 1)
    const width = Math.round(GRU_GRAPH_WIDTH * dpr)
    const height = Math.round(GRU_GRAPH_HEIGHT * dpr)
    if (dpr === this._dpr && this._gru.width === width && this._gru.height === height) return
    this._dpr = dpr
    this._gru.width = width
    this._gru.height = height
    this._ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  }
}

function drawCameraFeatureOverlay(
  ctx: CanvasRenderingContext2D,
  camera: CameraDebugSnapshot,
  features: Float32Array,
): void {
  const width = CAMERA_DEBUG_WIDTH
  const height = CAMERA_DEBUG_HEIGHT
  const landmarks = camera.handLandmarks
  const landmarkCount = camera.handLandmarkCount

  ctx.save()
  ctx.lineCap = 'round'
  ctx.lineJoin = 'round'
  ctx.shadowColor = 'rgba(0,0,0,0.85)'
  ctx.shadowBlur = 3

  if (landmarkCount >= 21) {
    let minX = 1
    let minY = 1
    let maxX = 0
    let maxY = 0
    for (let i = 0; i < landmarkCount; i++) {
      const base = i * 3
      minX = Math.min(minX, landmarks[base])
      minY = Math.min(minY, landmarks[base + 1])
      maxX = Math.max(maxX, landmarks[base])
      maxY = Math.max(maxY, landmarks[base + 1])
    }

    ctx.strokeStyle = 'rgba(255,255,255,0.62)'
    ctx.lineWidth = 1
    ctx.setLineDash([5, 4])
    ctx.strokeRect(
      (1 - maxX) * width,
      minY * height,
      Math.max(1, (maxX - minX) * width),
      Math.max(1, (maxY - minY) * height),
    )
    ctx.setLineDash([])

    drawLandmarkChain(ctx, landmarks, PALM_CHAIN, 'rgba(255,255,255,0.72)')
    for (const chain of HAND_CHAINS) {
      drawLandmarkChain(ctx, landmarks, chain.indices, chain.color)
      const tip = chain.indices[chain.indices.length - 1]
      const tipBase = tip * 3
      drawOverlayLabel(
        ctx,
        chain.label,
        cameraPreviewX(landmarks[tipBase]) + 4,
        landmarks[tipBase + 1] * height - 5,
        chain.color,
      )
    }

    const thumbTipBase = 4 * 3
    const indexTipBase = 8 * 3
    const thumbTipX = cameraPreviewX(landmarks[thumbTipBase])
    const thumbTipY = landmarks[thumbTipBase + 1] * height
    const indexTipX = cameraPreviewX(landmarks[indexTipBase])
    const indexTipY = landmarks[indexTipBase + 1] * height
    ctx.strokeStyle = '#ffe66f'
    ctx.lineWidth = 2
    ctx.beginPath()
    ctx.moveTo(thumbTipX, thumbTipY)
    ctx.lineTo(indexTipX, indexTipY)
    ctx.stroke()
    drawOverlayLabel(
      ctx,
      `pinch ${fmt(features[CAMERA_FEATURES.pinchDistance] ?? 0)}`,
      (thumbTipX + indexTipX) * 0.5 + 4,
      (thumbTipY + indexTipY) * 0.5 - 4,
      '#ffe66f',
    )

    const wristX = cameraPreviewX(landmarks[0])
    const wristY = landmarks[1] * height
    const rollSin = features[CAMERA_FEATURES.palmRollSin] ?? 0
    const rollCos = features[CAMERA_FEATURES.palmRollCos] ?? 0
    drawArrow(
      ctx,
      wristX,
      wristY,
      wristX - rollCos * 34,
      wristY - rollSin * 34,
      '#9ee6ff',
    )
    drawOverlayLabel(
      ctx,
      `normal z ${fmtSigned(features[CAMERA_FEATURES.palmNormalZ] ?? 0)}`,
      wristX + 5,
      wristY + 14,
      '#9ee6ff',
    )

    for (let i = 0; i < landmarkCount; i++) {
      const base = i * 3
      const z = landmarks[base + 2]
      const radius = clampNumber(2.3 - z * 7, 1.6, 4.3)
      ctx.beginPath()
      ctx.arc(cameraPreviewX(landmarks[base]), landmarks[base + 1] * height, radius, 0, Math.PI * 2)
      ctx.fillStyle = i === 0 ? '#ffffff' : 'rgba(255,255,255,0.86)'
      ctx.fill()
    }
  }

  const motionEnergy = features[CAMERA_FEATURES.motionEnergy] ?? 0
  if (motionEnergy > 0.01) {
    const x = signedFeatureX(features[CAMERA_FEATURES.motionCenterX] ?? 0)
    const y = signedFeatureY(features[CAMERA_FEATURES.motionCenterY] ?? 0)
    drawCross(ctx, x, y, '#ffcf5a', 6)
    drawArrow(
      ctx,
      x,
      y,
      x - (features[CAMERA_FEATURES.motionDirectionX] ?? 0) * 42,
      y - (features[CAMERA_FEATURES.motionDirectionY] ?? 0) * 42,
      '#ffcf5a',
    )
    drawOverlayLabel(ctx, 'motion', x + 7, y - 7, '#ffcf5a')
  }

  const handPresence = features[CAMERA_FEATURES.handPresence] ?? 0
  if (handPresence > 0.01) {
    const x = signedFeatureX(features[CAMERA_FEATURES.handCenterX] ?? 0)
    const y = signedFeatureY(features[CAMERA_FEATURES.handCenterY] ?? 0)
    drawCross(ctx, x, y, '#61f5db', 7)
    drawArrow(
      ctx,
      x,
      y,
      x - (features[CAMERA_FEATURES.handVelocityX] ?? 0) * 38,
      y - (features[CAMERA_FEATURES.handVelocityY] ?? 0) * 38,
      '#61f5db',
    )
  }

  drawHueDistribution(ctx, features)
  drawOverlayLabel(
    ctx,
    `${camera.handTrackerStatus} | ${landmarkCount} landmarks`,
    7,
    14,
    landmarkCount > 0 ? '#61f5db' : 'rgba(255,255,255,0.72)',
  )
  ctx.restore()
}

function drawLandmarkChain(
  ctx: CanvasRenderingContext2D,
  landmarks: Float32Array,
  indices: readonly number[],
  color: string,
): void {
  ctx.beginPath()
  for (let i = 0; i < indices.length; i++) {
    const base = indices[i] * 3
    const x = cameraPreviewX(landmarks[base])
    const y = landmarks[base + 1] * CAMERA_DEBUG_HEIGHT
    if (i === 0) ctx.moveTo(x, y)
    else ctx.lineTo(x, y)
  }
  ctx.strokeStyle = color
  ctx.lineWidth = 2
  ctx.stroke()
}

function drawCross(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  color: string,
  radius: number,
): void {
  ctx.strokeStyle = color
  ctx.lineWidth = 1.5
  ctx.beginPath()
  ctx.moveTo(x - radius, y)
  ctx.lineTo(x + radius, y)
  ctx.moveTo(x, y - radius)
  ctx.lineTo(x, y + radius)
  ctx.stroke()
}

function drawArrow(
  ctx: CanvasRenderingContext2D,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  color: string,
): void {
  const dx = x1 - x0
  const dy = y1 - y0
  const length = Math.hypot(dx, dy)
  if (length < 2) return
  const angle = Math.atan2(dy, dx)
  ctx.strokeStyle = color
  ctx.fillStyle = color
  ctx.lineWidth = 1.5
  ctx.beginPath()
  ctx.moveTo(x0, y0)
  ctx.lineTo(x1, y1)
  ctx.stroke()
  ctx.beginPath()
  ctx.moveTo(x1, y1)
  ctx.lineTo(x1 - Math.cos(angle - 0.55) * 6, y1 - Math.sin(angle - 0.55) * 6)
  ctx.lineTo(x1 - Math.cos(angle + 0.55) * 6, y1 - Math.sin(angle + 0.55) * 6)
  ctx.closePath()
  ctx.fill()
}

function drawHueDistribution(ctx: CanvasRenderingContext2D, features: Float32Array): void {
  const startX = 7
  const baseline = CAMERA_DEBUG_HEIGHT - 7
  const barWidth = 12
  const gap = 3
  for (let i = 0; i < HUE_COLORS.length; i++) {
    const value = clampNumber(features[CAMERA_FEATURES.hueRed + i] ?? 0, 0, 1)
    const height = 3 + value * 17
    ctx.fillStyle = 'rgba(0,0,0,0.48)'
    ctx.fillRect(startX + i * (barWidth + gap) - 1, baseline - 19, barWidth + 2, 21)
    ctx.fillStyle = HUE_COLORS[i]
    ctx.fillRect(startX + i * (barWidth + gap), baseline - height, barWidth, height)
  }
}

function drawOverlayLabel(
  ctx: CanvasRenderingContext2D,
  label: string,
  x: number,
  y: number,
  color: string,
): void {
  ctx.font = '9px ui-monospace, SFMono-Regular, Menlo, monospace'
  ctx.textAlign = 'left'
  ctx.textBaseline = 'alphabetic'
  ctx.fillStyle = 'rgba(0,0,0,0.74)'
  ctx.fillText(label, x + 1, y + 1)
  ctx.fillStyle = color
  ctx.fillText(label, x, y)
}

function cameraAnalysisLines(
  camera: CameraDebugSnapshot,
  values: Float32Array,
): string[] {
  const frameSequence = camera.frame?.sequence ?? 0
  const detectionLag = camera.handDetectionFrameSequence > 0
    ? Math.max(0, frameSequence - camera.handDetectionFrameSequence)
    : 0
  return [
    `ANALYSIS FRAME  320x240  #${frameSequence}  mirrored preview`,
    `HAND TRACKER    ${camera.handTrackerStatus.padEnd(7, ' ')}  raw landmarks ${camera.handLandmarkCount.toString().padStart(2, ' ')}  lag ${detectionLag}f`,
    '',
    'GRU INPUT VALUES  camera block 0-31',
    '',
    'APPEARANCE  0-10',
    `luminance       ${fmt(values[CAMERA_FEATURES.luminance] ?? 0)}   contrast        ${fmt(values[CAMERA_FEATURES.contrast] ?? 0)}`,
    `saturation      ${fmt(values[CAMERA_FEATURES.saturation] ?? 0)}   colorfulness    ${fmt(values[CAMERA_FEATURES.colorfulness] ?? 0)}`,
    `hue red         ${fmt(values[CAMERA_FEATURES.hueRed] ?? 0)}   hue yellow      ${fmt(values[CAMERA_FEATURES.hueYellow] ?? 0)}`,
    `hue green       ${fmt(values[CAMERA_FEATURES.hueGreen] ?? 0)}   hue cyan        ${fmt(values[CAMERA_FEATURES.hueCyan] ?? 0)}`,
    `hue blue        ${fmt(values[CAMERA_FEATURES.hueBlue] ?? 0)}   hue magenta     ${fmt(values[CAMERA_FEATURES.hueMagenta] ?? 0)}`,
    `hue diversity   ${fmt(values[CAMERA_FEATURES.hueDiversity] ?? 0)}`,
    '',
    'MOTION  11-16',
    `energy          ${fmt(values[CAMERA_FEATURES.motionEnergy] ?? 0)}   coverage        ${fmt(values[CAMERA_FEATURES.motionCoverage] ?? 0)}`,
    `center x/y      ${fmtSigned(values[CAMERA_FEATURES.motionCenterX] ?? 0)}  ${fmtSigned(values[CAMERA_FEATURES.motionCenterY] ?? 0)}`,
    `direction x/y   ${fmtSigned(values[CAMERA_FEATURES.motionDirectionX] ?? 0)}  ${fmtSigned(values[CAMERA_FEATURES.motionDirectionY] ?? 0)}`,
    '',
    'HAND  17-31  smoothed',
    `presence        ${fmt(values[CAMERA_FEATURES.handPresence] ?? 0)}   scale           ${fmt(values[CAMERA_FEATURES.handScale] ?? 0)}`,
    `center x/y      ${fmtSigned(values[CAMERA_FEATURES.handCenterX] ?? 0)}  ${fmtSigned(values[CAMERA_FEATURES.handCenterY] ?? 0)}`,
    `velocity x/y    ${fmtSigned(values[CAMERA_FEATURES.handVelocityX] ?? 0)}  ${fmtSigned(values[CAMERA_FEATURES.handVelocityY] ?? 0)}`,
    `thumb           ${fmt(values[CAMERA_FEATURES.thumbExtension] ?? 0)}   index           ${fmt(values[CAMERA_FEATURES.indexExtension] ?? 0)}`,
    `middle          ${fmt(values[CAMERA_FEATURES.middleExtension] ?? 0)}   ring            ${fmt(values[CAMERA_FEATURES.ringExtension] ?? 0)}`,
    `pinky           ${fmt(values[CAMERA_FEATURES.pinkyExtension] ?? 0)}`,
    `pinch distance  ${fmt(values[CAMERA_FEATURES.pinchDistance] ?? 0)}   normal z        ${fmtSigned(values[CAMERA_FEATURES.palmNormalZ] ?? 0)}`,
    `roll sin/cos    ${fmtSigned(values[CAMERA_FEATURES.palmRollSin] ?? 0)}  ${fmtSigned(values[CAMERA_FEATURES.palmRollCos] ?? 0)}`,
  ]
}

function signedFeatureX(value: number): number {
  return (0.5 - clampSigned(value) * 0.5) * CAMERA_DEBUG_WIDTH
}

function cameraPreviewX(value: number): number {
  return (1 - clampNumber(value, 0, 1)) * CAMERA_DEBUG_WIDTH
}

function signedFeatureY(value: number): number {
  return (0.5 - clampSigned(value) * 0.5) * CAMERA_DEBUG_HEIGHT
}

function clampNumber(value: number, min: number, max: number): number {
  return value < min ? min : value > max ? max : value
}

function buildSection(label: string, extraClass = ''): DebugSection {
  const root = document.createElement('section')
  root.className = extraClass ? `debug-section ${extraClass}` : 'debug-section'
  root.style.display = 'none'
  const title = document.createElement('div')
  title.className = 'debug-section__label'
  title.textContent = label
  const body = document.createElement('div')
  body.className = 'debug-section__body'
  root.appendChild(title)
  root.appendChild(body)
  return { root, body }
}

function drawVectorTimeline(
  ctx: CanvasRenderingContext2D,
  history: GruInputHistoryReader,
  renderLeft: number,
  width: number,
  height: number,
  start: number,
  size: number,
  color: readonly [number, number, number],
  activeForItem: (item: GruInputHistoryItem) => boolean,
): void {
  ctx.clearRect(0, 0, width, height)
  ctx.fillStyle = 'rgba(255,255,255,0.025)'
  ctx.fillRect(0, 0, width, height)

  ctx.strokeStyle = 'rgba(255,255,255,0.055)'
  ctx.lineWidth = 1
  for (let row = 1; row < size; row++) {
    const y = row * VECTOR_ROW_HEIGHT + 0.5
    ctx.beginPath()
    ctx.moveTo(0, y)
    ctx.lineTo(width, y)
    ctx.stroke()
  }

  const first = clampIndex(
    Math.floor(renderLeft / VECTOR_COLUMN_WIDTH),
    history.length,
  )
  const end = clampIndex(
    Math.ceil((renderLeft + width) / VECTOR_COLUMN_WIDTH),
    history.length,
  )

  for (let index = first; index < end; index++) {
    const item = history.get(index)
    if (!item) continue
    const x = Math.floor(index * VECTOR_COLUMN_WIDTH - renderLeft)
    const itemActive = activeForItem(item)
    for (let row = 0; row < size; row++) {
      const value = clampSigned(item.vector[start + row] ?? 0)
      const mag = Math.abs(value)
      const alpha = mag > 0.001
        ? (itemActive ? 0.12 + mag * 0.78 : 0.08 + mag * 0.30)
        : 0.035
      const [r, g, b] = value < 0 ? [255, 88, 105] : color
      ctx.fillStyle = `rgba(${r},${g},${b},${alpha})`
      ctx.fillRect(
        x,
        row * VECTOR_ROW_HEIGHT + 1,
        Math.max(1, VECTOR_COLUMN_WIDTH - 1),
        VECTOR_ROW_HEIGHT - 2,
      )
    }
  }

}

function hasVectorEnergy(values: Float32Array): boolean {
  for (let i = 0; i < values.length; i++) {
    if (Math.abs(values[i] ?? 0) > 0.0001) return true
  }
  return false
}

function maxTimelineScroll(sampleCount: number, viewportWidth: number): number {
  return Math.max(0, sampleCount * VECTOR_COLUMN_WIDTH - viewportWidth)
}

function clampTimelineScroll(el: HTMLElement, sampleCount: number): number {
  const max = maxTimelineScroll(sampleCount, Math.max(1, el.clientWidth))
  const next = Math.max(0, Math.min(max, el.scrollLeft))
  if (Math.abs(el.scrollLeft - next) > 0.5) el.scrollLeft = next
  return next
}

function timelineAtEnd(el: HTMLElement, sampleCount: number): boolean {
  const max = maxTimelineScroll(sampleCount, Math.max(1, el.clientWidth))
  return el.scrollLeft >= max - 2
}

function ensureJumpButton(container: HTMLElement): HTMLButtonElement {
  let button = container.querySelector<HTMLButtonElement>('.debug-jump-live')
  if (!button) {
    button = document.createElement('button')
    button.className = 'debug-jump-live'
    button.type = 'button'
    button.setAttribute('aria-label', 'jump to live')
    button.textContent = '>'
    container.appendChild(button)
  }
  button.classList.remove('debug-jump-live--available')
  return button
}

function updateJumpButton(button: HTMLButtonElement, strip: HTMLElement, sampleCount: number): void {
  const canScroll = maxTimelineScroll(sampleCount, Math.max(1, strip.clientWidth)) > 0
  const browsingHistory = strip.dataset.followLive === '0'
  button.classList.toggle('debug-jump-live--available', canScroll && browsingHistory)
}

function clampSigned(v: number): number {
  return Math.max(-1, Math.min(1, v))
}

function clampIndex(index: number, length: number): number {
  return Math.max(0, Math.min(length, index))
}

function modeOutputLines(
  snap: StateDebugSnapshot,
  visual: VisualParams,
  settings: UserSettings,
  visualDebug: VisualDebugInfo,
): string[] {
  const metrics = visualDebug.metrics ?? {}
  switch (settings.visualizationMode) {
    case 'particles':
      return [
        `waves live      ${metric(metrics, 'wavesLive')}`,
        `origin          ${xyz(metrics, 'waveOriginX', 'waveOriginY', 'waveOriginZ')}`,
        `jitter str      ${metric(metrics, 'jitterStrength')}`,
        `jitter speed    ${metric(metrics, 'jitterSpeed')}`,
        `wave str        ${metric(metrics, 'waveStrength')}`,
        `wave speed      ${metric(metrics, 'waveSpeed')}`,
        `wave reach      ${metric(metrics, 'waveReach')}`,
        `activity        ${fmt(visual.activity)}`,
        `change          ${fmt(visual.change)}`,
      ]
    case 'sphere':
      return [
        `activity        ${fmt(visual.activity)}`,
        `deformation     ${fmt(visual.deformation)}`,
        `spike           ${fmt(visual.spike)}`,
        `spikes live     ${metric(metrics, 'activeSpikes')}`,
        `spike checks    ${metric(metrics, 'spikeVertexChecks')}`,
        `spike dir 0     ${xyz(metrics, 'spikeDirX', 'spikeDirY', 'spikeDirZ')}`,
        `dent            ${fmt(visual.dent)}`,
        `wave            ${fmt(visual.wave)}`,
        `wave checks     ${metric(metrics, 'waveVertexChecks')}`,
        `wave dir        ${xyz(metrics, 'waveDirX', 'waveDirY', 'waveDirZ')}`,
        `change          ${fmt(snap.change)}`,
      ]
    case 'surface':
      return [
        `deformation     ${fmt(visual.deformation)}`,
        `activity        ${fmt(visual.activity)}`,
        `wave            ${fmt(visual.wave)}`,
        `peak            ${fmt(visual.spike)}`,
        `trough          ${fmt(visual.dent)}`,
        `origin 0        ${eventCenter(visual, 0)}`,
        `active points   ${metric(metrics, 'activePoints')}`,
        `backend         ${metric(metrics, 'deformationBackend')}`,
      ]
  }
}

function activityDot(label: string, color: string, active: boolean): string {
  const opacity = active ? '1' : '0.28'
  const fill = active ? color : 'rgba(255,255,255,0.08)'
  return `
    <span class="debug-activity__item" style="opacity:${opacity}">
      <span class="debug-activity__dot" style="background:${fill};border-color:${color};box-shadow:0 0 ${active ? 9 : 0}px ${color};"></span>
      <span>${label}</span>
    </span>`
}

function hiddenStats(hidden: HiddenStateVector): { mean: number; maxAbs: number } {
  let sum = 0
  let maxAbs = 0
  for (let i = 0; i < hidden.length; i++) {
    const v = hidden[i]
    sum += v
    maxAbs = Math.max(maxAbs, Math.abs(v))
  }
  return { mean: sum / hidden.length, maxAbs }
}

function eventCenter(visual: VisualParams, index: number): string {
  const b = index * 3
  return `${fmt(visual.eventCenters[b])} ${fmt(visual.eventCenters[b + 1])} ${fmt(visual.eventCenters[b + 2])}`
}

function metric(metrics: Record<string, number | string>, key: string): string {
  const v = metrics[key]
  return typeof v === 'number' ? fmt(v) : String(v ?? 'n/a')
}

function xyz(
  metrics: Record<string, number | string>,
  xKey: string,
  yKey: string,
  zKey: string,
): string {
  const x = metrics[xKey]
  const y = metrics[yKey]
  const z = metrics[zKey]
  if (typeof x !== 'number' || typeof y !== 'number' || typeof z !== 'number') return 'n/a'
  return `${fmtSigned(x)} ${fmtSigned(y)} ${fmtSigned(z)}`
}

function shortName(name: string): string {
  switch (name) {
    case 'motionEnergy': return 'motion'
    default:
      return name
        .replace('Normalized', 'Norm')
        .replace('Detected', 'Detect')
        .replace('Confidence', 'Conf')
        .replace('Strength', 'Str')
        .replace('Difference', 'Diff')
        .replace('Brightness', 'Bright')
        .replace('Movement', 'Move')
  }
}

function fmt(v: number): string {
  return v.toFixed(3).padStart(6, ' ')
}

function fmtMs(value: number): string {
  return `${value.toFixed(2).padStart(6, ' ')} ms`
}

function formatCount(value: number): string {
  return Math.round(value).toLocaleString('en-US').padStart(10, ' ')
}

function fmtSigned(v: number): string {
  return `${v >= 0 ? '+' : '-'}${Math.abs(v).toFixed(3)}`.padStart(7, ' ')
}
