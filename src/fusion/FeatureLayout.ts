/**
 * Camera-only GRU input layout.
 *
 * Appearance describes the current image, motion describes change between real
 * camera frames, and hand pose describes continuous MediaPipe landmark geometry.
 */
export const CAMERA_FEATURES = {
  luminance: 0,
  contrast: 1,
  saturation: 2,
  colorfulness: 3,
  hueRed: 4,
  hueYellow: 5,
  hueGreen: 6,
  hueCyan: 7,
  hueBlue: 8,
  hueMagenta: 9,
  hueDiversity: 10,

  motionEnergy: 11,
  motionCoverage: 12,
  motionCenterX: 13,
  motionCenterY: 14,
  motionDirectionX: 15,
  motionDirectionY: 16,

  handPresence: 17,
  handCenterX: 18,
  handCenterY: 19,
  handScale: 20,
  handVelocityX: 21,
  handVelocityY: 22,
  thumbExtension: 23,
  indexExtension: 24,
  middleExtension: 25,
  ringExtension: 26,
  pinkyExtension: 27,
  pinchDistance: 28,
  palmRollSin: 29,
  palmRollCos: 30,
  palmNormalZ: 31,
} as const

export const CAMERA_FEATURE_NAMES = Object.keys(CAMERA_FEATURES) as Array<
  keyof typeof CAMERA_FEATURES
>

export const CAMERA_FEATURE_SIZE = CAMERA_FEATURE_NAMES.length
export const CAMERA_FEATURE_START = 0
export const CAMERA_HAND_FEATURE_START = CAMERA_FEATURES.handPresence
export const CAMERA_HAND_FEATURE_SIZE = CAMERA_FEATURE_SIZE - CAMERA_HAND_FEATURE_START
export const FUSION_OUTPUT_SIZE = CAMERA_FEATURE_SIZE
