import { describe, expect, it } from 'vitest'
import {
  CameraFrameAnalyzer,
  extractHandPose,
  type LandmarkLike,
} from '../src/encoders/CameraFeatures'

describe('CameraFrameAnalyzer', () => {
  it('separates red and green appearance without requiring motion', () => {
    const width = 16
    const height = 12
    const redAnalyzer = new CameraFrameAnalyzer(width, height, 1)
    const greenAnalyzer = new CameraFrameAnalyzer(width, height, 1)

    const red = redAnalyzer.analyze(solidFrame(width, height, 255, 0, 0))
    const green = greenAnalyzer.analyze(solidFrame(width, height, 0, 255, 0))

    expect(red.hueRed).toBeCloseTo(1, 6)
    expect(red.hueGreen).toBeCloseTo(0, 6)
    expect(green.hueGreen).toBeCloseTo(1, 6)
    expect(green.hueRed).toBeCloseTo(0, 6)
    expect(red.motionEnergy).toBe(0)
    expect(green.motionEnergy).toBe(0)
  })

  it('reports high hue diversity for a balanced six-colour frame', () => {
    const colors = [
      [255, 0, 0],
      [255, 255, 0],
      [0, 255, 0],
      [0, 255, 255],
      [0, 0, 255],
      [255, 0, 255],
    ] as const
    const width = 60
    const height = 12
    const data = new Uint8ClampedArray(width * height * 4)
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const color = colors[Math.floor(x / 10)]
        writePixel(data, width, x, y, color[0], color[1], color[2])
      }
    }

    const metrics = new CameraFrameAnalyzer(width, height, 1).analyze(data)
    expect(metrics.hueDiversity).toBeGreaterThan(0.99)
  })

  it('keeps a static second frame motionless', () => {
    const width = 32
    const height = 24
    const analyzer = new CameraFrameAnalyzer(width, height, 2)
    const frame = patternedFrame(width, height, 0, 0)
    analyzer.analyze(frame)
    const second = analyzer.analyze(frame)

    expect(second.motionEnergy).toBe(0)
    expect(second.motionCoverage).toBe(0)
    expect(second.motionDirectionX).toBe(0)
    expect(second.motionDirectionY).toBe(0)
  })

  it('normalizes motion strength across camera frame intervals', () => {
    const width = 64
    const height = 48
    const fastCamera = new CameraFrameAnalyzer(width, height, 2)
    const slowCamera = new CameraFrameAnalyzer(width, height, 2)
    fastCamera.analyze(patternedFrame(width, height, 0, 0), 1 / 30)
    slowCamera.analyze(patternedFrame(width, height, 0, 0), 1 / 15)

    const onePixelAt30Hz = fastCamera.analyze(
      patternedFrame(width, height, 1, 0),
      1 / 30,
    )
    const twoPixelsAt15Hz = slowCamera.analyze(
      patternedFrame(width, height, 2, 0),
      1 / 15,
    )

    expect(twoPixelsAt15Hz.motionEnergy).toBeCloseTo(onePixelAt30Hz.motionEnergy, 1)
    expect(twoPixelsAt15Hz.motionDirectionX).toBeCloseTo(
      onePixelAt30Hz.motionDirectionX,
      1,
    )
  })

  it.each([
    { label: 'right', shiftX: 2, shiftY: 0, axis: 'x', sign: 1 },
    { label: 'left', shiftX: -2, shiftY: 0, axis: 'x', sign: -1 },
    { label: 'down', shiftX: 0, shiftY: 2, axis: 'y', sign: -1 },
    { label: 'up', shiftX: 0, shiftY: -2, axis: 'y', sign: 1 },
  ] as const)('distinguishes $label image motion with optical flow', ({
    shiftX,
    shiftY,
    axis,
    sign,
  }) => {
    const width = 64
    const height = 48
    const analyzer = new CameraFrameAnalyzer(width, height, 2)
    analyzer.analyze(patternedFrame(width, height, 0, 0))
    const moved = analyzer.analyze(patternedFrame(width, height, shiftX, shiftY))

    expect(moved.motionEnergy).toBeGreaterThan(0.02)
    expect(moved.motionCoverage).toBeGreaterThan(0.02)
    const primary = axis === 'x' ? moved.motionDirectionX : moved.motionDirectionY
    const secondary = axis === 'x' ? moved.motionDirectionY : moved.motionDirectionX
    expect(primary * sign).toBeGreaterThan(0.05)
    expect(Math.abs(secondary)).toBeLessThan(0.25)
  })
})

describe('extractHandPose', () => {
  it('turns 21 landmark geometry into continuous finger extensions', () => {
    const straight = handLandmarks(false)
    const bent = handLandmarks(true)

    const straightPose = extractHandPose(straight, straight)
    const bentPose = extractHandPose(bent, bent)

    expect(straightPose.indexExtension).toBeGreaterThan(0.95)
    expect(bentPose.indexExtension).toBeLessThan(straightPose.indexExtension - 0.2)
    expect(straightPose.scale).toBeGreaterThan(0)
    expect(straightPose.centerX).toBeGreaterThanOrEqual(-1)
    expect(straightPose.centerX).toBeLessThanOrEqual(1)
  })

  it('measures pinch distance independently of world-landmark scale', () => {
    const image = handLandmarks(false)
    const openWorld = handLandmarks(false)
    const closedWorld = cloneLandmarks(openWorld)
    closedWorld[4] = { ...closedWorld[8] }
    const scaledWorld = openWorld.map(landmark => ({
      x: landmark.x * 3,
      y: landmark.y * 3,
      z: (landmark.z ?? 0) * 3,
    }))

    const open = extractHandPose(image, openWorld)
    const closed = extractHandPose(image, closedWorld)
    const scaled = extractHandPose(image, scaledWorld)

    expect(closed.pinchDistance).toBe(0)
    expect(open.pinchDistance).toBeGreaterThan(0.2)
    expect(scaled.pinchDistance).toBeCloseTo(open.pinchDistance, 12)
  })

  it('separates screen-space palm roll from signed 3D palm orientation', () => {
    const uprightImage = handLandmarks(false)
    const rightFacingImage = cloneLandmarks(uprightImage)
    rightFacingImage[9] = { x: 0.8, y: 0.9, z: 0 }

    const frontWorld = handLandmarks(false)
    frontWorld[0] = { x: 0, y: 0, z: 0 }
    frontWorld[5] = { x: 1, y: 0, z: 0 }
    frontWorld[17] = { x: 0, y: 1, z: 0 }
    const reversedWorld = cloneLandmarks(frontWorld)
    reversedWorld[17] = { x: 0, y: -1, z: 0 }

    const upright = extractHandPose(uprightImage, frontWorld)
    const rightFacing = extractHandPose(rightFacingImage, frontWorld)
    const reversed = extractHandPose(uprightImage, reversedWorld)

    expect(upright.palmRollSin).toBeCloseTo(1, 12)
    expect(upright.palmRollCos).toBeCloseTo(0, 12)
    expect(rightFacing.palmRollSin).toBeCloseTo(0, 12)
    expect(rightFacing.palmRollCos).toBeCloseTo(1, 12)
    expect(upright.palmNormalZ).toBeCloseTo(1, 12)
    expect(reversed.palmNormalZ).toBeCloseTo(-1, 12)
  })
})

function solidFrame(
  width: number,
  height: number,
  red: number,
  green: number,
  blue: number,
): Uint8ClampedArray {
  const data = new Uint8ClampedArray(width * height * 4)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) writePixel(data, width, x, y, red, green, blue)
  }
  return data
}

function patternedFrame(
  width: number,
  height: number,
  shiftX: number,
  shiftY: number,
): Uint8ClampedArray {
  const data = new Uint8ClampedArray(width * height * 4)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const sourceX = x - shiftX
      const sourceY = y - shiftY
      const base = 128
        + 52 * Math.sin(sourceX * 0.23)
        + 38 * Math.cos(sourceY * 0.19)
        + 28 * Math.sin((sourceX + sourceY) * 0.13)
      const red = clampByte(base + 24 * Math.sin(sourceY * 0.11))
      const green = clampByte(base * 0.82 + 31 * Math.cos(sourceX * 0.09))
      const blue = clampByte(base * 0.68 + 35 * Math.sin((sourceX - sourceY) * 0.07))
      writePixel(data, width, x, y, red, green, blue)
    }
  }
  return data
}

function handLandmarks(bendIndex: boolean): LandmarkLike[] {
  const points = Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.7, z: 0 }))
  points[0] = { x: 0.5, y: 0.9, z: 0 }
  setFinger(points, 1, 0.36, [0.76, 0.66, 0.56, 0.46])
  setFinger(points, 5, 0.40, [0.62, 0.47, 0.32, 0.17])
  setFinger(points, 9, 0.50, [0.60, 0.43, 0.26, 0.09])
  setFinger(points, 13, 0.60, [0.62, 0.47, 0.32, 0.17])
  setFinger(points, 17, 0.70, [0.66, 0.53, 0.40, 0.27])
  if (bendIndex) {
    points[7] = { x: 0.49, y: 0.50, z: -0.01 }
    points[8] = { x: 0.55, y: 0.60, z: -0.02 }
  }
  return points
}

function setFinger(
  points: LandmarkLike[],
  start: number,
  x: number,
  ys: readonly [number, number, number, number],
): void {
  for (let i = 0; i < 4; i++) points[start + i] = { x, y: ys[i], z: -i * 0.01 }
}

function cloneLandmarks(landmarks: readonly LandmarkLike[]): LandmarkLike[] {
  return landmarks.map(landmark => ({ ...landmark }))
}

function writePixel(
  data: Uint8ClampedArray,
  width: number,
  x: number,
  y: number,
  red: number,
  green: number,
  blue: number,
): void {
  const index = (y * width + x) * 4
  data[index] = red
  data[index + 1] = green
  data[index + 2] = blue
  data[index + 3] = 255
}

function clampByte(value: number): number {
  return Math.max(0, Math.min(255, Math.round(value)))
}
