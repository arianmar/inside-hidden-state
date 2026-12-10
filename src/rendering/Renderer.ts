import * as THREE from 'three'
import { Logger } from '../utils/Logger'
import type { RenderPerformanceSnapshot } from '../app/RuntimePerformance'

export class Renderer {
  private readonly renderer: THREE.WebGLRenderer
  private readonly performanceSnapshot: RenderPerformanceSnapshot = {
    renderSubmitCpuMs: 0,
    drawCalls: 0,
    triangles: 0,
    points: 0,
    lines: 0,
  }

  constructor() {
    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: 'high-performance',
    })
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    this.renderer.setSize(window.innerWidth, window.innerHeight)
    this.renderer.setClearColor(0x000000, 1)
    this.renderer.domElement.className = 'render-canvas'
    this.renderer.outputColorSpace = THREE.SRGBColorSpace
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping
    this.renderer.toneMappingExposure = 1.08
    document.body.appendChild(this.renderer.domElement)
    window.addEventListener('resize', this.onResize)
    Logger.info('Renderer initialized')
  }

  get canvas(): HTMLCanvasElement {
    return this.renderer.domElement
  }

  get three(): THREE.WebGLRenderer {
    return this.renderer
  }

  render(scene: THREE.Scene, camera: THREE.Camera): RenderPerformanceSnapshot {
    const start = performance.now()
    this.renderer.render(scene, camera)
    this.performanceSnapshot.renderSubmitCpuMs = performance.now() - start
    const renderInfo = this.renderer.info.render
    this.performanceSnapshot.drawCalls = renderInfo.calls
    this.performanceSnapshot.triangles = renderInfo.triangles
    this.performanceSnapshot.points = renderInfo.points
    this.performanceSnapshot.lines = renderInfo.lines
    return this.performanceSnapshot
  }

  private onResize = (): void => {
    this.renderer.setSize(window.innerWidth, window.innerHeight)
  }

  dispose(): void {
    window.removeEventListener('resize', this.onResize)
    this.renderer.dispose()
    this.renderer.domElement.remove()
  }
}
