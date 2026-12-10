import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { HDRLoader } from 'three/examples/jsm/loaders/HDRLoader.js'
import { Sky } from 'three/examples/jsm/objects/Sky.js'
import { AppConfig } from '../app/AppConfig'
import type { BackgroundMode, VisualizationMode } from '../app/AppConfig'
import { Logger } from '../utils/Logger'

type SkyVariant = 'day' | 'sunset'
type HdriBackgroundMode = 'desert' | 'woodland' | 'meadow'

const ORBIT_ROTATE_SPEED = 0.18
const ORBIT_MOMENTUM_SPEED = 0.24
const ORBIT_VELOCITY_BLEND = 0.28
const ORBIT_POINTER_DEAD_PX = 0.65
const ORBIT_RELEASE_MIN_VELOCITY = 145
const ORBIT_RELEASE_MIN_DRAG = 10
const ENVIRONMENT_WIDTH = 2048
const ENVIRONMENT_HEIGHT = 1024

const HDRI_BACKGROUNDS: Record<HdriBackgroundMode, { url: string; exposure: number }> = {
  desert: {
    url: appAssetPath('backgrounds/goegap_4k.hdr'),
    exposure: 1.55,
  },
  woodland: {
    url: appAssetPath('backgrounds/epping_forest_02_4k.hdr'),
    exposure: 1.25,
  },
  meadow: {
    url: appAssetPath('backgrounds/meadow_2_4k.hdr'),
    exposure: 1.38,
  },
}

export class SceneManager {
  readonly scene: THREE.Scene
  readonly camera: THREE.PerspectiveCamera
  private _controls: OrbitControls | null = null
  private _orbitCanvas: HTMLCanvasElement | null = null
  private readonly _orbitVelocity = new THREE.Vector2()
  private _orbitDragging = false
  private _orbitPointerId = -1
  private _orbitLastX = 0
  private _orbitLastY = 0
  private _orbitLastTime = 0
  private _orbitDragDistance = 0
  private readonly _sky: Sky
  private readonly _cloudGroup: THREE.Group
  private readonly _cloudTexture: THREE.CanvasTexture
  private readonly _sunsetSky: Sky
  private readonly _sunsetCloudGroup: THREE.Group
  private readonly _sunsetCloudTexture: THREE.CanvasTexture
  private _solidEnvironment: THREE.CubeTexture | null = null
  private _skyEnvironment: THREE.Texture | null = null
  private _sunsetEnvironment: THREE.Texture | null = null
  private _solidRefraction: THREE.Texture | null = null
  private readonly _hdriLoader = new HDRLoader()
  private _hdriTexture: THREE.Texture | null = null
  private readonly _hdriLoading = new Set<HdriBackgroundMode>()
  private _currentBackground: BackgroundMode = 'default'
  private _currentBackgroundColor = '#000000'
  private _solidEnvironmentKey = ''
  private _currentViewMode: VisualizationMode | null = null
  private _disposed = false

  constructor() {
    this.scene = new THREE.Scene()
    this.scene.background = new THREE.Color(0x000000)

    const { fov, near, far, z } = AppConfig.camera
    this.camera = new THREE.PerspectiveCamera(fov, window.innerWidth / window.innerHeight, near, far)
    this.camera.position.set(0, 0, z)

    this._sky = buildSky('day')
    this._sky.visible = false
    this.scene.add(this._sky)

    this._cloudTexture = buildCloudTexture('day')
    this._cloudGroup = buildCloudLayer(this._cloudTexture, 'day')
    this._cloudGroup.visible = false
    this.scene.add(this._cloudGroup)

    this._sunsetSky = buildSky('sunset')
    this._sunsetSky.visible = false
    this.scene.add(this._sunsetSky)

    this._sunsetCloudTexture = buildCloudTexture('sunset')
    this._sunsetCloudGroup = buildCloudLayer(this._sunsetCloudTexture, 'sunset')
    this._sunsetCloudGroup.visible = false
    this.scene.add(this._sunsetCloudGroup)

    window.addEventListener('resize', this.onResize)
  }

  setupEnvironment(renderer: THREE.WebGLRenderer): void {
    renderer.transmissionResolutionScale = 0.42
    const initialColor = new THREE.Color(0x000000)
    this._solidEnvironment = buildSolidEnvironment(initialColor)
    this._skyEnvironment = buildSkyEnvironment()
    this._sunsetEnvironment = buildSunsetEnvironment()
    this._solidRefraction = buildSolidRefractionTexture(initialColor)
    this.applyBackground('default', '#000000')
  }

  setupOrbitControls(canvas: HTMLCanvasElement): void {
    this._orbitCanvas = canvas
    this._controls = new OrbitControls(this.camera, canvas)
    this._controls.enableDamping  = true
    this._controls.dampingFactor  = 0.06
    this._controls.rotateSpeed    = ORBIT_ROTATE_SPEED
    this._controls.minDistance    = 1.5
    this._controls.maxDistance    = 12
    this._controls.autoRotate     = false
    canvas.addEventListener('pointerdown', this.onOrbitPointerDown, { capture: true })
    canvas.addEventListener('pointermove', this.onOrbitPointerMove)
    canvas.addEventListener('pointerup', this.onOrbitPointerUp)
    canvas.addEventListener('pointercancel', this.onOrbitPointerUp)
    canvas.addEventListener('lostpointercapture', this.onOrbitPointerUp)
  }

  updateControls(dt = 1 / 60): void {
    if (!this._controls) return
    const safeDt = Math.min(0.05, Math.max(0.001, dt))
    if (!this._orbitDragging && this._orbitVelocity.lengthSq() > ORBIT_RELEASE_MIN_VELOCITY ** 2) {
      const height = Math.max(1, this._orbitCanvas?.clientHeight ?? window.innerHeight)
      const scale = ((Math.PI * 2) / height) * ORBIT_MOMENTUM_SPEED
      this._controls.rotateLeft(this._orbitVelocity.x * safeDt * scale)
      this._controls.rotateUp(this._orbitVelocity.y * safeDt * scale)
    }
    this._controls.update(safeDt)
  }

  setModeView(mode: VisualizationMode): void {
    if (mode === this._currentViewMode) return
    this._currentViewMode = mode
    this.camera.position.set(0, 0, AppConfig.camera.z)
    this._controls?.target.set(0, 0, 0)
    this.camera.lookAt(0, 0, 0)
    this._controls?.update()
  }

  updateBackground(mode: BackgroundMode, backgroundColor: string): void {
    const color = normalizeHexColor(backgroundColor)
    if (mode === this._currentBackground
        && (mode === 'sky' || mode === 'sunset' || isHdriBackground(mode)
          || color === this._currentBackgroundColor)) {
      return
    }
    this.applyBackground(mode, color)
  }

  private applyBackground(mode: BackgroundMode, backgroundColor: string): void {
    this._currentBackground = mode
    this._currentBackgroundColor = backgroundColor
    const bgColor = new THREE.Color(backgroundColor)
    this.scene.background = bgColor
    this.scene.environment = this._solidEnvironment
    this.scene.userData.refractionEnvTexture = this._solidRefraction
    this._hdriTexture?.dispose()
    this._hdriTexture = null
    this.scene.environmentIntensity = 1.0
    this._sky.visible = false
    this._cloudGroup.visible = false
    this._sunsetSky.visible = false
    this._sunsetCloudGroup.visible = false

    if (mode === 'default') {
      this.refreshSolidEnvironment(bgColor)
      this.scene.environment = this._solidEnvironment
      this.scene.userData.refractionEnvTexture = this._solidRefraction
      this.scene.environmentIntensity = 1.0
    } else if (mode === 'sky') {
      this.scene.environment = this._skyEnvironment
      this.scene.userData.refractionEnvTexture = this._skyEnvironment
      this.scene.environmentIntensity = 1.35
      this._sky.visible = true
      this._cloudGroup.visible = true
    } else if (mode === 'sunset') {
      this.scene.environment = this._sunsetEnvironment
      this.scene.userData.refractionEnvTexture = this._sunsetEnvironment
      this.scene.environmentIntensity = 1.22
      this._sunsetSky.visible = true
      this._sunsetCloudGroup.visible = true
    } else if (isHdriBackground(mode)) {
      this.ensureHdriLoaded(mode)
    }
  }

  private ensureHdriLoaded(mode: HdriBackgroundMode): void {
    if (this._disposed || this._hdriLoading.has(mode)) return
    this._hdriLoading.add(mode)
    this._hdriLoader.load(
      HDRI_BACKGROUNDS[mode].url,
      texture => {
        this._hdriLoading.delete(mode)
        if (this._disposed || this._currentBackground !== mode) {
          texture.dispose()
          return
        }
        texture.mapping = THREE.EquirectangularReflectionMapping
        texture.colorSpace = THREE.LinearSRGBColorSpace
        texture.name = `polyhaven-${mode}`
        texture.needsUpdate = true
        this._hdriTexture = texture
        this.scene.background = texture
        this.scene.environment = texture
        this.scene.userData.refractionEnvTexture = texture
        this.scene.environmentIntensity = HDRI_BACKGROUNDS[mode].exposure
      },
      undefined,
      error => {
        this._hdriLoading.delete(mode)
        Logger.error(`local HDR background failed to load: ${mode}`, error)
      },
    )
  }

  private refreshSolidEnvironment(color: THREE.Color): void {
    const key = color.getHexString()
    if (key === this._solidEnvironmentKey && this._solidEnvironment && this._solidRefraction) return
    this._solidEnvironmentKey = key
    this._solidEnvironment?.dispose()
    this._solidRefraction?.dispose()
    this._solidEnvironment = buildSolidEnvironment(color)
    this._solidRefraction = buildSolidRefractionTexture(color)
  }

  private onOrbitPointerDown = (ev: PointerEvent): void => {
    if (ev.pointerType === 'mouse' && ev.button !== 0) return
    this._orbitDragging = true
    this._orbitPointerId = ev.pointerId
    this._orbitLastX = ev.clientX
    this._orbitLastY = ev.clientY
    this._orbitLastTime = performance.now()
    this._orbitDragDistance = 0
    this._orbitVelocity.set(0, 0)
    try {
      this._orbitCanvas?.setPointerCapture(ev.pointerId)
    } catch {
      // Pointer capture is best-effort; OrbitControls still receives the drag.
    }
  }

  private onOrbitPointerMove = (ev: PointerEvent): void => {
    if (!this._orbitDragging || ev.pointerId !== this._orbitPointerId) return
    const now = performance.now()
    const dt = Math.max(0.008, (now - this._orbitLastTime) / 1000)
    const dx = ev.clientX - this._orbitLastX
    const dy = ev.clientY - this._orbitLastY
    const dist = Math.hypot(dx, dy)
    this._orbitDragDistance += dist
    if (dist < ORBIT_POINTER_DEAD_PX) {
      this._orbitVelocity.multiplyScalar(0.72)
      this._orbitLastTime = now
      return
    }
    const blend = ORBIT_VELOCITY_BLEND
    this._orbitVelocity.x = this._orbitVelocity.x * (1 - blend) + (dx / dt) * blend
    this._orbitVelocity.y = this._orbitVelocity.y * (1 - blend) + (dy / dt) * blend
    this._orbitLastX = ev.clientX
    this._orbitLastY = ev.clientY
    this._orbitLastTime = now
  }

  private onOrbitPointerUp = (ev: PointerEvent): void => {
    if (ev.pointerId !== this._orbitPointerId) return
    if (
      this._orbitDragDistance < ORBIT_RELEASE_MIN_DRAG
      || this._orbitVelocity.length() < ORBIT_RELEASE_MIN_VELOCITY
    ) {
      this._orbitVelocity.set(0, 0)
    }
    this._orbitDragging = false
    this._orbitPointerId = -1
    try {
      this._orbitCanvas?.releasePointerCapture(ev.pointerId)
    } catch {
      // Already released by the browser.
    }
  }

  private onResize = (): void => {
    this.camera.aspect = window.innerWidth / window.innerHeight
    this.camera.updateProjectionMatrix()
  }

  dispose(): void {
    this._disposed = true
    window.removeEventListener('resize', this.onResize)
    if (this._orbitCanvas) {
      this._orbitCanvas.removeEventListener('pointerdown', this.onOrbitPointerDown, { capture: true })
      this._orbitCanvas.removeEventListener('pointermove', this.onOrbitPointerMove)
      this._orbitCanvas.removeEventListener('pointerup', this.onOrbitPointerUp)
      this._orbitCanvas.removeEventListener('pointercancel', this.onOrbitPointerUp)
      this._orbitCanvas.removeEventListener('lostpointercapture', this.onOrbitPointerUp)
    }
    this._controls?.dispose()
    this.scene.remove(this._sky)
    this.scene.remove(this._cloudGroup)
    this.scene.remove(this._sunsetSky)
    this.scene.remove(this._sunsetCloudGroup)
    this._sky.geometry.dispose()
    this._sky.material.dispose()
    this._cloudTexture.dispose()
    this._sunsetSky.geometry.dispose()
    this._sunsetSky.material.dispose()
    this._sunsetCloudTexture.dispose()
    for (const child of this._cloudGroup.children) {
      const sprite = child as THREE.Sprite
      sprite.material.dispose()
    }
    for (const child of this._sunsetCloudGroup.children) {
      const sprite = child as THREE.Sprite
      sprite.material.dispose()
    }
    this._solidEnvironment?.dispose()
    this._skyEnvironment?.dispose()
    this._sunsetEnvironment?.dispose()
    this._solidRefraction?.dispose()
    this._hdriTexture?.dispose()
    this._hdriTexture = null
  }
}

function appAssetPath(path: string): string {
  const base = import.meta.env.BASE_URL || '/'
  const normalizedBase = base.endsWith('/') ? base : `${base}/`
  return `${normalizedBase}${path.replace(/^\//, '')}`
}

function buildSky(variant: SkyVariant): Sky {
  const sky = new Sky()
  sky.scale.setScalar(450000)
  const uniforms = sky.material.uniforms
  const sunset = variant === 'sunset'
  uniforms.turbidity.value = sunset ? 12.5 : 7.5
  uniforms.rayleigh.value = sunset ? 1.25 : 2.2
  uniforms.mieCoefficient.value = sunset ? 0.012 : 0.0038
  uniforms.mieDirectionalG.value = sunset ? 0.83 : 0.72
  const sun = new THREE.Vector3()
  const phi = THREE.MathUtils.degToRad(sunset ? 89 : 82)
  const theta = THREE.MathUtils.degToRad(sunset ? 118 : 142)
  sun.setFromSphericalCoords(1, phi, theta)
  uniforms.sunPosition.value.copy(sun)
  return sky
}

function buildCloudLayer(texture: THREE.CanvasTexture, variant: SkyVariant): THREE.Group {
  const group = new THREE.Group()
  const sunset = variant === 'sunset'
  const positions = [
    [-15, -34, 32, 12, 4.0, 0.04],
    [ 19, -30, 30, 15, 4.5, 0.05],
    [-31,  -8, 35, 13, 3.8, 0.04],
    [ 35,  -2, 33, 16, 4.2, 0.045],
    [-11,  27, 29, 11, 3.5, 0.035],
    [ 22,  29, 31, 14, 4.1, 0.04],
    [-36,  22, 24, 17, 3.7, 0.03],
  ] as const

  for (let i = 0; i < positions.length; i++) {
    const [x, y, z, sx, sy, opacity] = positions[i]
    const mat = new THREE.SpriteMaterial({
      map: texture,
      color: sunset ? 0xffb47a : 0xffffff,
      transparent: true,
      opacity: sunset ? opacity * 1.5 : opacity,
      depthWrite: false,
      depthTest: false,
    })
    const sprite = new THREE.Sprite(mat)
    sprite.position.set(x, y, z)
    sprite.scale.set(sx, sy, 1)
    group.add(sprite)
  }
  return group
}

function buildCloudTexture(variant: SkyVariant): THREE.CanvasTexture {
  const sunset = variant === 'sunset'
  const canvas = document.createElement('canvas')
  canvas.width = 512
  canvas.height = 256
  const ctx = canvas.getContext('2d')!
  ctx.clearRect(0, 0, canvas.width, canvas.height)
  for (let i = 0; i < 18; i++) {
    const x = 120 + hash01(i, 0x41d2) * 280
    const y = 95 + (hash01(i, 0x91af) - 0.5) * 56
    const rx = 42 + hash01(i, 0x77b1) * 70
    const ry = 18 + hash01(i, 0x22c9) * 32
    const g = ctx.createRadialGradient(x, y, 0, x, y, rx)
    if (sunset) {
      g.addColorStop(0, 'rgba(255,202,150,0.62)')
      g.addColorStop(0.48, 'rgba(182,94,126,0.26)')
      g.addColorStop(1, 'rgba(43,31,72,0)')
    } else {
      g.addColorStop(0, 'rgba(255,255,255,0.58)')
      g.addColorStop(0.46, 'rgba(255,255,255,0.24)')
      g.addColorStop(1, 'rgba(255,255,255,0)')
    }
    ctx.save()
    ctx.scale(1, ry / rx)
    ctx.fillStyle = g
    ctx.beginPath()
    ctx.arc(x, y * (rx / ry), rx, 0, Math.PI * 2)
    ctx.fill()
    ctx.restore()
  }
  const texture = new THREE.CanvasTexture(canvas)
  texture.colorSpace = THREE.SRGBColorSpace
  texture.minFilter = THREE.LinearFilter
  texture.magFilter = THREE.LinearFilter
  return texture
}

function buildSolidEnvironment(color: THREE.Color): THREE.CubeTexture {
  return finishCubeTexture(new THREE.CubeTexture(makeCubeCanvases((ctx, size) => {
    ctx.fillStyle = colorStyle(color)
    ctx.fillRect(0, 0, size, size)
    const g = ctx.createRadialGradient(size * 0.35, size * 0.25, 0, size * 0.35, size * 0.25, size * 0.72)
    g.addColorStop(0, 'rgba(255,255,255,0.16)')
    g.addColorStop(1, 'rgba(255,255,255,0)')
    ctx.fillStyle = g
    ctx.fillRect(0, 0, size, size)
  })))
}

function buildSolidRefractionTexture(color: THREE.Color): THREE.Texture {
  const canvas = document.createElement('canvas')
  canvas.width = 1024
  canvas.height = 512
  const ctx = canvas.getContext('2d')!
  const g = ctx.createLinearGradient(0, 0, canvas.width, canvas.height)
  const bright = color.clone().lerp(new THREE.Color(0xffffff), 0.08)
  const dim = color.clone().multiplyScalar(0.68)
  g.addColorStop(0, colorStyle(bright))
  g.addColorStop(0.45, colorStyle(color))
  g.addColorStop(1, colorStyle(dim))
  ctx.fillStyle = g
  ctx.fillRect(0, 0, canvas.width, canvas.height)
  const glow = ctx.createRadialGradient(canvas.width * 0.33, canvas.height * 0.25, 0, canvas.width * 0.33, canvas.height * 0.25, canvas.width * 0.36)
  glow.addColorStop(0, 'rgba(255,255,255,0.16)')
  glow.addColorStop(1, 'rgba(255,255,255,0)')
  ctx.fillStyle = glow
  ctx.fillRect(0, 0, canvas.width, canvas.height)
  return finishEquirectTexture(new THREE.CanvasTexture(canvas))
}

function buildSkyEnvironment(): THREE.Texture {
  const canvas = document.createElement('canvas')
  canvas.width = ENVIRONMENT_WIDTH
  canvas.height = ENVIRONMENT_HEIGHT
  const ctx = canvas.getContext('2d')!
  const g = ctx.createLinearGradient(0, 0, 0, canvas.height)
  g.addColorStop(0.00, '#2d7fd3')
  g.addColorStop(0.38, '#75bdf3')
  g.addColorStop(0.62, '#d9f2ff')
  g.addColorStop(1.00, '#f8fbff')
  ctx.fillStyle = g
  ctx.fillRect(0, 0, canvas.width, canvas.height)

  const horizon = ctx.createLinearGradient(0, canvas.height * 0.44, 0, canvas.height)
  horizon.addColorStop(0.00, 'rgba(255,255,255,0)')
  horizon.addColorStop(0.32, 'rgba(255,249,220,0.32)')
  horizon.addColorStop(1.00, 'rgba(255,255,255,0)')
  ctx.fillStyle = horizon
  ctx.fillRect(0, 0, canvas.width, canvas.height)

  const sunX = canvas.width * 0.28
  const sunY = canvas.height * 0.45
  const sunGlow = ctx.createRadialGradient(sunX, sunY, 0, sunX, sunY, canvas.width * 0.18)
  sunGlow.addColorStop(0.00, 'rgba(255,255,242,1.00)')
  sunGlow.addColorStop(0.06, 'rgba(255,248,210,0.72)')
  sunGlow.addColorStop(0.34, 'rgba(255,242,196,0.25)')
  sunGlow.addColorStop(1.00, 'rgba(255,242,196,0)')
  ctx.fillStyle = sunGlow
  ctx.fillRect(0, 0, canvas.width, canvas.height)

  const clouds = [
    [0.18, 0.42, 0.10],
    [0.34, 0.35, 0.13],
    [0.52, 0.44, 0.11],
    [0.70, 0.32, 0.15],
    [0.84, 0.48, 0.10],
  ] as const
  for (let c = 0; c < clouds.length; c++) {
    const [cxN, cyN, scale] = clouds[c]
    for (let i = 0; i < 11; i++) {
      const cx = canvas.width * (cxN + (hash01(i + c * 31, 0x67d1) - 0.5) * scale)
      const cy = canvas.height * (cyN + (hash01(i + c * 37, 0x9e43) - 0.5) * scale * 0.32)
      const rx = canvas.width * scale * (0.16 + hash01(i + c * 19, 0x72aa) * 0.20)
      const ry = rx * (0.28 + hash01(i + c * 23, 0x31d7) * 0.17)
      const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, rx)
      grad.addColorStop(0.00, 'rgba(255,255,255,0.72)')
      grad.addColorStop(0.46, 'rgba(255,255,255,0.28)')
      grad.addColorStop(1.00, 'rgba(255,255,255,0)')
      ctx.save()
      ctx.translate(cx, cy)
      ctx.scale(1, ry / rx)
      ctx.fillStyle = grad
      ctx.beginPath()
      ctx.arc(0, 0, rx, 0, Math.PI * 2)
      ctx.fill()
      ctx.restore()
    }
  }

  const texture = new THREE.CanvasTexture(canvas)
  return finishEquirectTexture(texture)
}

function buildSunsetEnvironment(): THREE.Texture {
  const canvas = document.createElement('canvas')
  canvas.width = ENVIRONMENT_WIDTH
  canvas.height = ENVIRONMENT_HEIGHT
  const ctx = canvas.getContext('2d')!
  const g = ctx.createLinearGradient(0, 0, 0, canvas.height)
  g.addColorStop(0.00, '#141d48')
  g.addColorStop(0.30, '#344b88')
  g.addColorStop(0.56, '#a15a75')
  g.addColorStop(0.73, '#e08b55')
  g.addColorStop(1.00, '#1a132a')
  ctx.fillStyle = g
  ctx.fillRect(0, 0, canvas.width, canvas.height)

  const horizon = ctx.createLinearGradient(0, canvas.height * 0.48, 0, canvas.height * 0.86)
  horizon.addColorStop(0.00, 'rgba(255,184,99,0)')
  horizon.addColorStop(0.34, 'rgba(255,188,95,0.52)')
  horizon.addColorStop(1.00, 'rgba(63,34,72,0)')
  ctx.fillStyle = horizon
  ctx.fillRect(0, 0, canvas.width, canvas.height)

  const sunX = canvas.width * 0.32
  const sunY = canvas.height * 0.63
  const sunGlow = ctx.createRadialGradient(sunX, sunY, 0, sunX, sunY, canvas.width * 0.22)
  sunGlow.addColorStop(0.00, 'rgba(255,211,126,0.92)')
  sunGlow.addColorStop(0.16, 'rgba(255,153,82,0.45)')
  sunGlow.addColorStop(0.62, 'rgba(177,74,104,0.16)')
  sunGlow.addColorStop(1.00, 'rgba(32,26,68,0)')
  ctx.fillStyle = sunGlow
  ctx.fillRect(0, 0, canvas.width, canvas.height)

  const clouds = [
    [0.14, 0.44, 0.16],
    [0.36, 0.38, 0.18],
    [0.56, 0.48, 0.14],
    [0.76, 0.36, 0.17],
    [0.90, 0.54, 0.12],
  ] as const
  for (let c = 0; c < clouds.length; c++) {
    const [cxN, cyN, scale] = clouds[c]
    for (let i = 0; i < 13; i++) {
      const cx = canvas.width * (cxN + (hash01(i + c * 41, 0x86b3) - 0.5) * scale)
      const cy = canvas.height * (cyN + (hash01(i + c * 47, 0x1c4f) - 0.5) * scale * 0.26)
      const rx = canvas.width * scale * (0.13 + hash01(i + c * 29, 0xb28a) * 0.20)
      const ry = rx * (0.20 + hash01(i + c * 31, 0x64a9) * 0.13)
      const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, rx)
      grad.addColorStop(0.00, 'rgba(255,196,130,0.46)')
      grad.addColorStop(0.35, 'rgba(154,74,111,0.27)')
      grad.addColorStop(0.72, 'rgba(32,28,74,0.18)')
      grad.addColorStop(1.00, 'rgba(16,18,48,0)')
      ctx.save()
      ctx.translate(cx, cy)
      ctx.scale(1, ry / rx)
      ctx.fillStyle = grad
      ctx.beginPath()
      ctx.arc(0, 0, rx, 0, Math.PI * 2)
      ctx.fill()
      ctx.restore()
    }
  }

  const texture = new THREE.CanvasTexture(canvas)
  return finishEquirectTexture(texture)
}

function finishEquirectTexture(texture: THREE.Texture): THREE.Texture {
  texture.mapping = THREE.EquirectangularReflectionMapping
  texture.colorSpace = THREE.SRGBColorSpace
  texture.wrapS = THREE.RepeatWrapping
  texture.wrapT = THREE.ClampToEdgeWrapping
  texture.minFilter = THREE.LinearMipmapLinearFilter
  texture.magFilter = THREE.LinearFilter
  texture.generateMipmaps = true
  texture.anisotropy = 8
  texture.needsUpdate = true
  return texture
}

function finishCubeTexture(cube: THREE.CubeTexture): THREE.CubeTexture {
  cube.colorSpace = THREE.SRGBColorSpace
  cube.needsUpdate = true
  return cube
}

function makeCubeCanvases(
  paint: (ctx: CanvasRenderingContext2D, size: number, face: number) => void,
): HTMLCanvasElement[] {
  const size = 1024
  const canvases: HTMLCanvasElement[] = []
  for (let face = 0; face < 6; face++) {
    const canvas = document.createElement('canvas')
    canvas.width = size
    canvas.height = size
    const ctx = canvas.getContext('2d')!
    paint(ctx, size, face)
    canvases.push(canvas)
  }
  return canvases
}

function normalizeHexColor(value: string): string {
  return /^#[0-9a-f]{6}$/i.test(value) ? value : '#000000'
}

function isHdriBackground(mode: BackgroundMode): mode is HdriBackgroundMode {
  return mode === 'desert' || mode === 'woodland' || mode === 'meadow'
}

function colorStyle(color: THREE.Color): string {
  return `#${color.getHexString()}`
}

function hash01(index: number, salt: number): number {
  let x = (index ^ salt) >>> 0
  x = Math.imul(x ^ (x >>> 16), 0x7feb352d)
  x = Math.imul(x ^ (x >>> 15), 0x846ca68b)
  x = (x ^ (x >>> 16)) >>> 0
  return x / 0xffffffff
}
