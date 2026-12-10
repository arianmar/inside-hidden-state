import * as THREE from 'three'
import type { IVisual, VisualDebugInfo } from './IVisual'
import type { VisualParams } from '../mapping/StateMapper'
import type { UserSettings } from '../app/AppConfig'
import { getRoundPointTexture } from './roundPointTexture'
import { makePRNG } from '../utils/random'

const N_POINTS = 32_400
const POINT_SIZE = 0.028

type SurfaceMaterial = THREE.ShaderMaterial & {
  uniforms: {
    uMap: { value: THREE.Texture }
    uColor: { value: THREE.Color }
    uOpacity: { value: number }
    uPointSize: { value: number }
    uPixelScale: { value: number }
    uTime: { value: number }
    uExtent: { value: number }
    uWave: { value: number }
    uDeformation: { value: number }
    uHeightK: { value: number }
    uNeighborInfluence: { value: number }
    uPeak: { value: number }
    uTrough: { value: number }
    uRing: { value: number }
    uEdgeFade: { value: number }
    uEventCenters: { value: THREE.Vector3[] }
  }
}

/** GPU-evaluated point surface driven by the latest mapped recurrent state. */
export class SurfaceVisual implements IVisual {
  private readonly scene: THREE.Scene
  private readonly geometry: THREE.BufferGeometry
  private readonly material: SurfaceMaterial
  private readonly points: THREE.Points
  private readonly accent = new THREE.Color()
  private readonly projectedEventCenters = [
    new THREE.Vector3(),
    new THREE.Vector3(),
    new THREE.Vector3(),
    new THREE.Vector3(),
  ]
  private activeCount = N_POINTS
  private time = 0

  constructor(scene: THREE.Scene) {
    this.scene = scene
    const rng = makePRNG(0x51f15e)
    const positions = new Float32Array(N_POINTS * 3)
    const radii = new Float32Array(N_POINTS)
    const jitter = new Float32Array(N_POINTS)

    const golden = Math.PI * (3 - Math.sqrt(5))
    const order = new Uint32Array(N_POINTS)
    for (let i = 0; i < N_POINTS; i++) order[i] = i
    for (let i = N_POINTS - 1; i > 0; i--) {
      const j = (rng() * (i + 1)) | 0
      const previous = order[i]
      order[i] = order[j]
      order[j] = previous
    }

    for (let i = 0; i < N_POINTS; i++) {
      const target = order[i]
      const radius = Math.sqrt((i + 0.5) / N_POINTS)
      const theta = i * golden
      const base = target * 3
      positions[base] = radius * Math.cos(theta)
      positions[base + 1] = radius * Math.sin(theta)
      radii[target] = radius
      jitter[target] = rng()
    }

    this.geometry = new THREE.BufferGeometry()
    this.geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3))
    this.geometry.setAttribute('aRadius', new THREE.BufferAttribute(radii, 1))
    this.geometry.setAttribute('aJitter', new THREE.BufferAttribute(jitter, 1))
    this.geometry.setDrawRange(0, this.activeCount)

    this.material = createSurfaceMaterial(this.projectedEventCenters)
    this.points = new THREE.Points(this.geometry, this.material)
    this.points.frustumCulled = false
    scene.add(this.points)
  }

  update(params: VisualParams, settings: UserSettings, dt: number): void {
    const mode = settings.surface
    const safeDt = Math.min(0.05, Math.max(0.0001, dt))
    this.activeCount = Math.max(
      0,
      Math.min(N_POINTS, Math.floor(N_POINTS * clamp01(mode.density))),
    )
    this.geometry.setDrawRange(0, this.activeCount)

    this.time += safeDt * (0.05 + params.motion * 1.6)
    const extent = (1.6 + mode.area * 3.4) * (1 + params.spread * 0.45)
    updateProjectedEventCenters(this.projectedEventCenters, params.eventCenters, extent)
    this.accent.setStyle(mode.accent)

    const uniforms = this.material.uniforms
    uniforms.uColor.value.copy(this.accent)
    uniforms.uOpacity.value = clamp01(params.opacity * mode.opacity)
    uniforms.uPixelScale.value = pointScale()
    uniforms.uTime.value = this.time
    uniforms.uExtent.value = extent
    uniforms.uWave.value = params.wave
    uniforms.uDeformation.value = params.deformation
    uniforms.uHeightK.value = 1 + mode.height * 3.4
    uniforms.uNeighborInfluence.value = mode.neighborInfluence
    uniforms.uPeak.value = params.spike
    uniforms.uTrough.value = params.dent
    uniforms.uRing.value = params.wave
    uniforms.uEdgeFade.value = clamp01(mode.edgeFade)
  }

  getDebugInfo(): VisualDebugInfo {
    return {
      metrics: {
        activePoints: this.activeCount,
        deformationBackend: 'gpu vertex shader',
      },
    }
  }

  dispose(): void {
    this.scene.remove(this.points)
    this.geometry.dispose()
    this.material.dispose()
  }
}

function createSurfaceMaterial(eventCenters: THREE.Vector3[]): SurfaceMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uMap: { value: getRoundPointTexture() },
      uColor: { value: new THREE.Color(1, 1, 1) },
      uOpacity: { value: 1 },
      uPointSize: { value: POINT_SIZE },
      uPixelScale: { value: pointScale() },
      uTime: { value: 0 },
      uExtent: { value: 2.5 },
      uWave: { value: 0 },
      uDeformation: { value: 0 },
      uHeightK: { value: 1 },
      uNeighborInfluence: { value: 0.5 },
      uPeak: { value: 0 },
      uTrough: { value: 0 },
      uRing: { value: 0 },
      uEdgeFade: { value: 0.75 },
      uEventCenters: { value: eventCenters },
    },
    transparent: true,
    depthWrite: false,
    depthTest: true,
    blending: THREE.NormalBlending,
    toneMapped: false,
    vertexShader: `
      attribute float aRadius;
      attribute float aJitter;

      uniform float uPointSize;
      uniform float uPixelScale;
      uniform float uTime;
      uniform float uExtent;
      uniform float uWave;
      uniform float uDeformation;
      uniform float uHeightK;
      uniform float uNeighborInfluence;
      uniform float uPeak;
      uniform float uTrough;
      uniform float uRing;
      uniform float uEdgeFade;
      uniform vec3 uEventCenters[4];

      varying float vAlpha;

      float quintic(float value) {
        return value * value * value * (value * (value * 6.0 - 15.0) + 10.0);
      }

      void main() {
        float wx = position.x * uExtent;
        float wy = position.y * uExtent;
        float t = uTime;
        float inverseInfluence = 1.0 - uNeighborInfluence;

        float octave1 = sin(wx * 0.7 + t * 0.55) * cos(wy * 0.7 - t * 0.45);
        float octave2 = sin((wx + wy) * 1.6 - t * 0.55) * cos(wx * 1.4 + t * 0.40);
        float octave3 = sin(wx * 3.2 + t * 0.85 + aJitter * 6.28)
          * cos(wy * 3.5 - t * 0.65 + aJitter * 4.71);

        vec2 point = vec2(wx, wy);
        vec2 delta0 = point - uEventCenters[0].xy;
        vec2 delta1 = point - uEventCenters[1].xy;
        vec2 delta2 = point - uEventCenters[2].xy;
        vec2 delta3 = point - uEventCenters[3].xy;
        float distance0 = dot(delta0, delta0);
        float distance1 = dot(delta1, delta1);
        float distance2 = dot(delta2, delta2);
        float distance3 = dot(delta3, delta3);
        float inverseGaussianWidth = 1.0 / (0.85 * 0.85);
        float gaussian0 = exp(-distance0 * inverseGaussianWidth);
        float gaussian1 = exp(-distance1 * inverseGaussianWidth);
        float gaussian2 = exp(-distance2 * inverseGaussianWidth);
        float gaussian3 = exp(-distance3 * inverseGaussianWidth);

        float peakField = gaussian0 * uEventCenters[0].z + gaussian2 * uEventCenters[2].z;
        float troughField = gaussian1 * uEventCenters[1].z + gaussian3 * uEventCenters[3].z;
        float ringField =
            sin(sqrt(distance0) * 4.5 - t * 1.4) * gaussian0 * uEventCenters[0].z
          + sin(sqrt(distance1) * 4.5 - t * 1.4) * gaussian1 * uEventCenters[1].z
          + sin(sqrt(distance2) * 4.5 - t * 1.4) * gaussian2 * uEventCenters[2].z
          + sin(sqrt(distance3) * 4.5 - t * 1.4) * gaussian3 * uEventCenters[3].z;

        float octaveHeight = (
            octave1
          + octave2 * inverseInfluence * 0.85
          + octave3 * inverseInfluence * inverseInfluence * 0.85
        ) * uWave * uHeightK * uDeformation;
        float peakWeight = (1.0 - uNeighborInfluence * 0.6) * uPeak * 1.10;
        float troughWeight = (1.0 - uNeighborInfluence * 0.6) * uTrough * 1.10;
        float ringWeight = (1.0 - uNeighborInfluence * 0.4) * uRing;
        float height = octaveHeight
          + peakField * peakWeight * 1.6
          - troughField * troughWeight * 1.4
          + ringField * ringWeight * 0.9;

        vec4 modelViewPosition = modelViewMatrix * vec4(wx, wy, clamp(height, -2.0, 2.0), 1.0);
        gl_PointSize = min(72.0, uPointSize * uPixelScale / max(0.1, -modelViewPosition.z));
        gl_Position = projectionMatrix * modelViewPosition;

        float rim = clamp((aRadius - 0.70) / 0.30, 0.0, 1.0);
        vAlpha = 1.0 - quintic(rim) * uEdgeFade;
      }
    `,
    fragmentShader: `
      uniform sampler2D uMap;
      uniform vec3 uColor;
      uniform float uOpacity;
      varying float vAlpha;

      void main() {
        vec4 sprite = texture2D(uMap, gl_PointCoord);
        float alpha = sprite.a * vAlpha * uOpacity;
        if (alpha < 0.01) discard;
        gl_FragColor = vec4(uColor * sprite.rgb, alpha);
      }
    `,
  }) as SurfaceMaterial
}

function updateProjectedEventCenters(
  projected: THREE.Vector3[],
  eventCenters: Float32Array,
  extent: number,
): void {
  for (let index = 0; index < projected.length; index++) {
    const base = index * 3
    const theta = eventCenters[base]
    const phi = eventCenters[base + 1]
    const radius = Math.sin(phi) * extent
    projected[index].set(
      Math.cos(theta) * radius,
      Math.sin(theta) * radius,
      eventCenters[base + 2],
    )
  }
}

function pointScale(): number {
  return window.innerHeight * Math.min(window.devicePixelRatio || 1, 2) * 0.5
}

function clamp01(value: number): number {
  return value < 0 ? 0 : value > 1 ? 1 : value
}
