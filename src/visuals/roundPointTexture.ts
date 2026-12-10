import * as THREE from 'three'

let cached: THREE.Texture | null = null

/**
 * Soft round sprite used by the particle field and surface
 * to render dots as circular soft glows instead of hard squares.
 *
 * Generated once via Canvas2D and shared. The radial gradient fades alpha and
 * RGB to zero at the rim so normal alpha blending still gives a soft falloff.
 */
export function getRoundPointTexture(): THREE.Texture {
  if (cached) return cached
  const size = 64
  const c = document.createElement('canvas')
  c.width = c.height = size
  const ctx = c.getContext('2d')!
  const cx = size * 0.5
  const cy = size * 0.5
  const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, cx)
  grad.addColorStop(0.00, 'rgba(255,255,255,1.00)')
  grad.addColorStop(0.40, 'rgba(255,255,255,0.65)')
  grad.addColorStop(0.75, 'rgba(255,255,255,0.18)')
  grad.addColorStop(1.00, 'rgba(255,255,255,0.00)')
  ctx.fillStyle = grad
  ctx.fillRect(0, 0, size, size)

  const tex = new THREE.CanvasTexture(c)
  tex.minFilter   = THREE.LinearFilter
  tex.magFilter   = THREE.LinearFilter
  tex.wrapS       = THREE.ClampToEdgeWrapping
  tex.wrapT       = THREE.ClampToEdgeWrapping
  tex.needsUpdate = true
  cached = tex
  return tex
}
