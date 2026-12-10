import { describe, expect, it } from 'vitest'
import {
  CameraFrameAnalyzer,
  type CameraFrameMetrics,
} from '../src/encoders/CameraFeatures'
import { CAMERA_FEATURES, CAMERA_FEATURE_SIZE } from '../src/fusion/FeatureLayout'
import { StateMapper } from '../src/mapping/StateMapper'
import { GRU } from '../src/rnn/GRU'

describe('camera-to-state pipeline', () => {
  it('maps static red and green images to different recurrent and visual states', () => {
    const width = 16
    const height = 12
    const red = new CameraFrameAnalyzer(width, height, 1)
      .analyze(solidFrame(width, height, 255, 0, 0))
    const green = new CameraFrameAnalyzer(width, height, 1)
      .analyze(solidFrame(width, height, 0, 255, 0))

    const redGru = new GRU(CAMERA_FEATURE_SIZE)
    const greenGru = new GRU(CAMERA_FEATURE_SIZE)
    const redMapper = new StateMapper()
    const greenMapper = new StateMapper()
    const redInput = featureVector(red)
    const greenInput = featureVector(green)

    let redVisual = redMapper.getCurrent().visual
    let greenVisual = greenMapper.getCurrent().visual
    for (let tick = 0; tick < 60; tick++) {
      redVisual = redMapper.map(redGru.update(redInput), 1 / 30).visual
      greenVisual = greenMapper.map(greenGru.update(greenInput), 1 / 30).visual
    }

    expect(rmsDifference(redGru.hiddenState, greenGru.hiddenState)).toBeGreaterThan(0.05)
    expect(Math.abs(redVisual.deformation - greenVisual.deformation)).toBeGreaterThan(0.005)
  })
})

function featureVector(metrics: CameraFrameMetrics): Float32Array {
  const out = new Float32Array(CAMERA_FEATURE_SIZE)
  out[CAMERA_FEATURES.luminance] = metrics.luminance
  out[CAMERA_FEATURES.contrast] = metrics.contrast
  out[CAMERA_FEATURES.saturation] = metrics.saturation
  out[CAMERA_FEATURES.colorfulness] = metrics.colorfulness
  out[CAMERA_FEATURES.hueRed] = metrics.hueRed
  out[CAMERA_FEATURES.hueYellow] = metrics.hueYellow
  out[CAMERA_FEATURES.hueGreen] = metrics.hueGreen
  out[CAMERA_FEATURES.hueCyan] = metrics.hueCyan
  out[CAMERA_FEATURES.hueBlue] = metrics.hueBlue
  out[CAMERA_FEATURES.hueMagenta] = metrics.hueMagenta
  out[CAMERA_FEATURES.hueDiversity] = metrics.hueDiversity
  out[CAMERA_FEATURES.motionEnergy] = metrics.motionEnergy
  out[CAMERA_FEATURES.motionCoverage] = metrics.motionCoverage
  out[CAMERA_FEATURES.motionCenterX] = metrics.motionCenterX
  out[CAMERA_FEATURES.motionCenterY] = metrics.motionCenterY
  out[CAMERA_FEATURES.motionDirectionX] = metrics.motionDirectionX
  out[CAMERA_FEATURES.motionDirectionY] = metrics.motionDirectionY
  return out
}

function solidFrame(
  width: number,
  height: number,
  red: number,
  green: number,
  blue: number,
): Uint8ClampedArray {
  const data = new Uint8ClampedArray(width * height * 4)
  for (let pixel = 0; pixel < width * height; pixel++) {
    const index = pixel * 4
    data[index] = red
    data[index + 1] = green
    data[index + 2] = blue
    data[index + 3] = 255
  }
  return data
}

function rmsDifference(a: Float32Array, b: Float32Array): number {
  let sumSquares = 0
  for (let i = 0; i < a.length; i++) {
    const difference = a[i] - b[i]
    sumSquares += difference * difference
  }
  return Math.sqrt(sumSquares / a.length)
}
