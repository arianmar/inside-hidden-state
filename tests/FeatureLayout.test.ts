import { describe, expect, it } from 'vitest'
import {
  CAMERA_FEATURES,
  CAMERA_FEATURE_SIZE,
  CAMERA_HAND_FEATURE_SIZE,
  CAMERA_HAND_FEATURE_START,
  FUSION_OUTPUT_SIZE,
} from '../src/fusion/FeatureLayout'

describe('camera feature layout', () => {
  it('defines one contiguous 32-value camera block with a 15-value hand section', () => {
    expect(Object.values(CAMERA_FEATURES)).toEqual(
      Array.from({ length: 32 }, (_, index) => index),
    )
    expect(CAMERA_FEATURE_SIZE).toBe(32)
    expect(CAMERA_HAND_FEATURE_START).toBe(CAMERA_FEATURES.handPresence)
    expect(CAMERA_HAND_FEATURE_SIZE).toBe(15)
    expect(FUSION_OUTPUT_SIZE).toBe(CAMERA_FEATURE_SIZE)
  })
})
