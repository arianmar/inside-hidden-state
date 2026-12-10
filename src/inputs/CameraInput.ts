/** Camera resolution used by local motion, colour, and hand analysis. */
export const CAMERA_ANALYSIS_WIDTH = 320
export const CAMERA_ANALYSIS_HEIGHT = 240

export interface CameraFrame {
  readonly image: ImageData
  readonly sequence: number
  readonly timestampMs: number
}

/**
 * Owns the browser camera stream and captures each decoded video frame exactly
 * once. Consumers read the latest immutable frame packet; they never pull the
 * same HTMLVideoElement frame through the canvas repeatedly.
 */
export class CameraInput {
  private readonly _onEnded: (() => void) | undefined
  private _stream: MediaStream | null = null
  private _videoTrack: MediaStreamTrack | null = null
  private _video: HTMLVideoElement | null = null
  private _canvas: HTMLCanvasElement | null = null
  private _ctx: CanvasRenderingContext2D | null = null
  private _latestFrame: CameraFrame | null = null
  private _frameCallbackId: number | null = null
  private _activationVersion = 0
  private _sequence = 0
  private _active = false

  constructor(onEnded?: () => void) {
    this._onEnded = onEnded
  }

  async activate(): Promise<void> {
    if (this._active) return
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('MediaDevices.getUserMedia is unavailable')
    }

    const version = ++this._activationVersion
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 640 },
        height: { ideal: 480 },
        frameRate: { ideal: 30 },
        facingMode: 'user',
      },
      audio: false,
    })

    if (version !== this._activationVersion) {
      stopStream(stream)
      return
    }

    const video = document.createElement('video')
    video.srcObject = stream
    video.muted = true
    video.playsInline = true
    try {
      await video.play()

      if (version !== this._activationVersion) {
        video.srcObject = null
        stopStream(stream)
        return
      }

      const canvas = document.createElement('canvas')
      canvas.width = CAMERA_ANALYSIS_WIDTH
      canvas.height = CAMERA_ANALYSIS_HEIGHT
      const ctx = canvas.getContext('2d', { willReadFrequently: true })
      if (!ctx) throw new Error('Unable to create camera analysis canvas')

      this._stream = stream
      this._videoTrack = stream.getVideoTracks()[0] ?? null
      this._video = video
      this._canvas = canvas
      this._ctx = ctx
      this._active = true
      this._videoTrack?.addEventListener('ended', this.handleTrackEnded)
      this.queueVideoFrame()
    } catch (error) {
      video.srcObject = null
      stopStream(stream)
      throw error
    }
  }

  deactivate(): void {
    this._activationVersion++
    if (this._video && this._frameCallbackId !== null) {
      this._video.cancelVideoFrameCallback(this._frameCallbackId)
    }
    this._frameCallbackId = null
    this._videoTrack?.removeEventListener('ended', this.handleTrackEnded)
    if (this._video) this._video.srcObject = null
    if (this._stream) stopStream(this._stream)
    this._stream = null
    this._videoTrack = null
    this._video = null
    this._canvas = null
    this._ctx = null
    this._latestFrame = null
    this._sequence = 0
    this._active = false
  }

  isActive(): boolean {
    return this._active
  }

  getLatestFrame(): CameraFrame | null {
    return this._latestFrame
  }

  getAnalysisCanvas(): HTMLCanvasElement | null {
    return this._canvas
  }

  private queueVideoFrame(): void {
    if (!this._active || !this._video) return
    this._frameCallbackId = this._video.requestVideoFrameCallback(this.captureVideoFrame)
  }

  private captureVideoFrame = (timestampMs: number): void => {
    const video = this._video
    const canvas = this._canvas
    const ctx = this._ctx
    if (!this._active || !video || !canvas || !ctx) return

    const sourceWidth = video.videoWidth
    const sourceHeight = video.videoHeight
    if (sourceWidth > 0 && sourceHeight > 0) {
      const targetAspect = CAMERA_ANALYSIS_WIDTH / CAMERA_ANALYSIS_HEIGHT
      const sourceAspect = sourceWidth / sourceHeight
      let sx = 0
      let sy = 0
      let sw = sourceWidth
      let sh = sourceHeight

      if (sourceAspect > targetAspect) {
        sw = sourceHeight * targetAspect
        sx = (sourceWidth - sw) * 0.5
      } else if (sourceAspect < targetAspect) {
        sh = sourceWidth / targetAspect
        sy = (sourceHeight - sh) * 0.5
      }

      ctx.drawImage(
        video,
        sx,
        sy,
        sw,
        sh,
        0,
        0,
        CAMERA_ANALYSIS_WIDTH,
        CAMERA_ANALYSIS_HEIGHT,
      )
      this._latestFrame = {
        image: ctx.getImageData(0, 0, CAMERA_ANALYSIS_WIDTH, CAMERA_ANALYSIS_HEIGHT),
        sequence: ++this._sequence,
        timestampMs,
      }
    }

    this.queueVideoFrame()
  }

  private handleTrackEnded = (): void => {
    if (!this._active) return
    this.deactivate()
    this._onEnded?.()
  }
}

function stopStream(stream: MediaStream): void {
  stream.getTracks().forEach(track => track.stop())
}
