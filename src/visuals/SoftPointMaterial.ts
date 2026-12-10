import * as THREE from 'three'
import { getRoundPointTexture } from './roundPointTexture'

export const SOFT_POINT_DEFAULT_MAX_PIXEL_SIZE = 72

export type SoftPointMaterial = THREE.ShaderMaterial & {
  uniforms: {
    uMap: { value: THREE.Texture }
    uOpacity: { value: number }
    uPointSize: { value: number }
    uPixelScale: { value: number }
    uMaxPointSize: { value: number }
  }
}

export function createSoftPointMaterial(
  pointSize: number,
  opacity: number,
  maxPointSize = SOFT_POINT_DEFAULT_MAX_PIXEL_SIZE,
): SoftPointMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uMap: { value: getRoundPointTexture() },
      uOpacity: { value: opacity },
      uPointSize: { value: pointSize },
      uPixelScale: { value: pointScale() },
      uMaxPointSize: { value: maxPointSize },
    },
    transparent: true,
    depthWrite: false,
    depthTest: true,
    blending: THREE.NormalBlending,
    toneMapped: false,
    vertexShader: `
      attribute vec3 color;
      attribute float alpha;
      uniform float uPointSize;
      uniform float uPixelScale;
      uniform float uMaxPointSize;
      varying vec3 vColor;
      varying float vAlpha;

      void main() {
        vColor = color;
        vAlpha = alpha;
        vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
        gl_PointSize = min(uMaxPointSize, uPointSize * uPixelScale / max(0.1, -mvPosition.z));
        gl_Position = projectionMatrix * mvPosition;
      }
    `,
    fragmentShader: `
      uniform sampler2D uMap;
      uniform float uOpacity;
      varying vec3 vColor;
      varying float vAlpha;

      void main() {
        vec4 sprite = texture2D(uMap, gl_PointCoord);
        float alpha = sprite.a * vAlpha * uOpacity;
        if (alpha < 0.01) discard;
        gl_FragColor = vec4(vColor * sprite.rgb, alpha);
      }
    `,
  }) as SoftPointMaterial
}

export function updateSoftPointMaterial(
  material: SoftPointMaterial,
  opacity: number,
  pointSize?: number,
  maxPointSize = SOFT_POINT_DEFAULT_MAX_PIXEL_SIZE,
): void {
  material.uniforms.uOpacity.value = opacity
  material.uniforms.uPixelScale.value = pointScale()
  material.uniforms.uMaxPointSize.value = maxPointSize
  if (pointSize !== undefined) material.uniforms.uPointSize.value = pointSize
}

function pointScale(): number {
  return window.innerHeight * Math.min(window.devicePixelRatio || 1, 2) * 0.5
}
