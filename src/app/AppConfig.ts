/** Available visual rendering modes. */
export const VISUALIZATION_MODES = ['sphere', 'particles', 'surface'] as const
export type VisualizationMode = typeof VISUALIZATION_MODES[number]
export type BackgroundMode = 'default' | 'sky' | 'sunset' | 'desert' | 'woodland' | 'meadow'
export type SphereMaterialMode = 'default' | 'iron' | 'glass' | 'water' | 'chrome'

// ─── Mode-specific parameter sub-objects ─────────────────────────────────────
// Each visual reads only its own sub-object and uses these knobs to scale the
// (mode-agnostic) values that come out of StateMapper. The StateMapper itself
// is not changed by these settings.

export interface ParticleSettings {
  /** Particle count multiplier [0,1] */
  density: number
  /** Amplitude of the collective radial jitter (how big each particle wobble is) [0,1] */
  jitterStrength: number
  /** Jitter oscillation rate (how fast they jitter) [0,1] */
  jitterSpeed: number
  /** Wave amplitude — how strongly particles follow the wave [0,1] */
  waveStrength: number
  /** Wave reach (1 = full cloud, 0 = only source) [0,1] */
  waveReach: number
  /** Wave propagation speed [0,1] */
  waveSpeed: number
  /** Hex color of regular particles, e.g. '#ffffff' */
  accent: string
  /** Hex color marking wave impulse origins (default = accent) */
  originAccent: string
  /** How far the origin-colour tinting spreads (1 = full wave reach, 0 = only the origin) [0,1] */
  originColorReach: number
  /** Darkens particles near the outer cloud edge [0,1] */
  edgeFade: number
  /** Final opacity [0,1] */
  opacity: number
}

export interface SphereSettings {
  /** Material preset used by the sphere renderer */
  material: SphereMaterialMode
  /** Hidden-state-driven morph strength toward an alien icosahedral form [0,1] */
  collapse: number
  /** Number of active spikes on the sphere [0,1] */
  spikeDensity: number
  /** Spike amplitude — at 1.0 a spike grows by ~1 base radius [0,1] */
  spikeStrength: number
  /** Spike tip sharpness — 0 = fully rounded / blunt, 1 = razor-sharp [0,1] */
  spikeSharpness: number
  /** Wave amplitude — independent from spike strength [0,1] */
  waveStrength: number
  /** Wave reach [0,1]: 1 = full sphere, 0 = local origin */
  waveReach: number
  /** Wave propagation speed [0,1] */
  waveSpeed: number
  /** Material reflectivity / metalness [0,1] */
  reflection: number
  /** Final opacity [0,1] */
  opacity: number
  accent: string
}

export interface SurfaceSettings {
  /** Point density on the surface [0,1] (drives setDrawRange of shuffled points) */
  density: number
  /** Half-extent of the sampled area [0,1] */
  area: number
  /** Z-displacement (height) amplitude [0,1] */
  height: number
  /** Neighbour-influence smoothing — high = soft, low = sharp local peaks [0,1] */
  neighborInfluence: number
  /** Edge vignette strength — 1 = strong fade-to-black at rim [0,1] */
  edgeFade: number
  accent: string
  /** Final opacity [0,1] */
  opacity: number
}

/** All user-configurable settings, mutable at runtime via the Store. */
export interface UserSettings {
  // --- inputs ---
  cameraEnabled: boolean
  // --- output ---
  audioEnabled: boolean

  // --- visualization mode ---
  visualizationMode: VisualizationMode
  background: BackgroundMode
  /** Used by the default background. */
  backgroundColor: string

  // --- output scaling ---
  audioReactivity: number

  // --- per-mode visual parameters ---
  particles: ParticleSettings
  sphere:    SphereSettings
  surface:   SurfaceSettings

  // --- debug overlays ---
  showFPS: boolean
  showMappedState: boolean
  showHiddenState: boolean
  showInputActivity: boolean
  showGruInputHistory: boolean
  showCameraAnalysis: boolean
}

export const DEFAULT_USER_SETTINGS: Readonly<UserSettings> = {
  cameraEnabled: false,
  audioEnabled: true,

  visualizationMode: 'sphere',
  background: 'default',
  backgroundColor: '#000000',

  audioReactivity:     0.5,

  particles: {
    density:          0.50,
    jitterStrength:   0.50,
    jitterSpeed:      0.50,
    waveStrength:     0.50,
    waveReach:        0.65,
    waveSpeed:        0.50,
    accent:           '#ffffff',
    originAccent:     '#ff1f1f',
    originColorReach: 0.50,
    edgeFade:         0.50,
    opacity:          1.00,
  },
  sphere: {
    material:        'default',
    collapse:        0.50,
    spikeDensity:    0.45,
    spikeStrength:  0.50,
    spikeSharpness: 1.00,
    waveStrength:   0.55,
    waveReach:      0.75,
    waveSpeed:      0.55,
    reflection:     0.00,
    opacity:        1.00,
    accent:         '#ffffff',
  },
  surface: {
    density:           1.00,
    area:              0.55,
    height:            0.75,
    neighborInfluence: 0.55,
    edgeFade:          0.75,
    accent:            '#ffffff',
    opacity:           1.00,
  },
  showFPS: false,
  showMappedState: false,
  showHiddenState: false,
  showInputActivity: false,
  showGruInputHistory: false,
  showCameraAnalysis: false,
}

/** Static runtime constants — not user-configurable. */
export const AppConfig = {
  title: 'inside the hidden state',
  hiddenSize: 32,
  /** Fixed recurrent-state cadence, independent of render and camera FPS. */
  pipelineHz: 30,
  camera: {
    fov: 60,
    near: 0.01,
    far: 1000,
    z: 5,
  },
} as const
