import type { AudioParams } from '../mapping/StateMapper'
import { Logger } from '../utils/Logger'
import { makePRNG } from '../utils/random'

/**
 * Reactive audio synthesis driven exclusively by AudioParams from StateMapper.
 *
 * Produces a dark, atmospheric drone using only synthetic Web Audio nodes —
 * no samples, no music loops. Three layers:
 *
 *   Drone   — a low sine and triangle oscillator form the tonal foundation.
 *   Noise   — filtered low noise adds hull vibration / air pressure texture.
 *   Pulse   — a sub-harmonic transient that rises with hidden-state impulses.
 *
 * Signal path:
 *
 *   droneOsc1 ─┐
 *   droneOsc2 ─┴─ droneGain ─┐
 *   noiseSource ─ noiseFilter ─ noiseGain ─┤
 *   pulseOsc ──────────────── pulseGain ──┤
 *                                          ↓
 *                                        mixBus
 *                                          │
 *                                        drive
 *                                       ┌──┴──┐
 *                                    dryGain  convolver
 *                                       │       │
 *                                       │    wetGain
 *                                       └──┬──┘
 *                                      masterGain
 *                                          │
 *                                   low shelf + limiter
 *                                          │
 *                                      destination
 *
 * Autoplay policy: AudioContext is created inside start(), which must be called
 * from a user-gesture handler. update() is a no-op until start() has resolved.
 */
export class AudioEngine {
  private _ctx:         AudioContext | null = null
  private _started      = false
  private _startPromise: Promise<void> | null = null
  private _enabledRequested = false

  // Drone layer (a sine fundamental and a triangle partial)
  private _droneOsc1:   OscillatorNode       | null = null
  private _droneOsc2:   OscillatorNode       | null = null
  /** Resonant low-pass filter sitting after the two drone sines. Its cutoff
   *  and Q sweep with mapped state controls. */
  private _droneFilter: BiquadFilterNode     | null = null
  private _droneGain:   GainNode             | null = null
  /** Sub-bass sine that occasionally surfaces under the drone. */
  private _subOsc:      OscillatorNode       | null = null
  private _subGain:     GainNode             | null = null

  // Noise layer (looping white-noise buffer through resonant bandpass)
  private _noiseSource: AudioBufferSourceNode | null = null
  private _noiseFilter: BiquadFilterNode      | null = null
  private _noiseGain:   GainNode              | null = null

  // Pulse layer (sub-harmonic sine, amplitude tracks mapped pulse amount)
  private _pulseOsc:    OscillatorNode       | null = null
  private _pulseGain:   GainNode             | null = null

  // Routing
  private _mixBus:      GainNode             | null = null
  private _drive:       WaveShaperNode       | null = null
  private _convolver:   ConvolverNode        | null = null
  private _dryGain:     GainNode             | null = null
  private _wetGain:     GainNode             | null = null
  private _masterGain:  GainNode             | null = null
  private _subShelf:    BiquadFilterNode     | null = null
  private _compressor:  DynamicsCompressorNode | null = null

  // Hidden-state-driven pulsation LFO (modulates drone gain + pitch).
  private _pulsePhase    = 0
  private _lastUpdateTime = 0

  // ── public API ────────────────────────────────────────────────────────────

  /**
   * Create AudioContext and start synthesis.
   * MUST be called from a browser-approved user-gesture handler.
   * Subsequent calls are no-ops. Failures are logged and swallowed silently.
   */
  async start(): Promise<void> {
    this._enabledRequested = true
    if (this._ctx && this._started) {
      if (this._ctx.state === 'suspended') await this._ctx.resume()
      return
    }
    if (this._startPromise) return this._startPromise

    this._startPromise = this._startGraph()
    try {
      await this._startPromise
    } catch (error) {
      Logger.error('audio engine could not start', error)
      if (this._ctx && this._ctx.state !== 'closed') void this._ctx.close()
      this._ctx = null
      this._started = false
    } finally {
      this._startPromise = null
    }
  }

  /**
   * Apply AudioParams for the current frame. Zero-allocation hot path.
   * No-op until start() resolves successfully.
   */
  update(params: AudioParams, reactivity: number): void {
    if (!this._ctx || !this._started) return

    // Re-resume if the browser suspended the context (e.g. tab hidden then refocused).
    if (this._ctx.state === 'suspended') {
      void this._ctx.resume()
      return
    }

    const t   = this._ctx.currentTime
    const amp = params.amplitude * clamp01(reactivity)

    // ── pulsation LFO ──────────────────────────────────────────────────────
    // Rate and depth are StateMapper controls, so the drone breathes in
    // response to the GRU without receiving the raw hidden vector.
    const dt = this._lastUpdateTime > 0 ? Math.min(0.1, t - this._lastUpdateTime) : 0.016
    this._lastUpdateTime = t
    const stateMag = clamp01(
      params.wobbleAmount * 0.58
      + params.resonance * 0.27
      + params.pulseAmount * 0.24,
    )
    const pulseRate = params.pulseRate
    const pulseDepth = clamp01(params.pulseAmount * 0.72 + stateMag * 0.42)
      * clamp01(amp * 2.5)
    this._pulsePhase += dt * pulseRate * Math.PI * 2
    if (this._pulsePhase > Math.PI * 2) this._pulsePhase -= Math.PI * 2
    const lfo = Math.sin(this._pulsePhase)
    // Gain mod is asymmetric (mainly dipping below the carrier amp) so the
    // pulse swells without overshooting into distortion at the peaks.
    const gainMod  = 1 - pulseDepth * 0.55 * (1 - lfo) * 0.5
    const pitchWobble = 1 + lfo * pulseDepth * 0.045 * (0.6 + params.wobbleAmount)

    // ── drone ──────────────────────────────────────────────────────────────
    // Single effective drone — both oscillators run at the same frequency,
    // modulated by the pulsation LFO. Gain has no floor, so when amp → 0 the
    // drone is genuinely silent.
    const engineBase = params.fundamentalFreq * 0.45
    const engineHarmonic = engineBase * (1.48 + params.wobbleAmount * 0.22)
    this._droneOsc1?.frequency.setTargetAtTime(engineBase * pitchWobble, t, 0.14)
    this._droneOsc2?.frequency.setTargetAtTime(engineHarmonic * (1 - pulseDepth * 0.018), t, 0.14)
    this._droneGain?.gain.setTargetAtTime(
      amp * (0.62 + params.resonance * 0.38) * gainMod,
      t,
      0.08,
    )

    // ── drone filter (alien wobble / sci-fi resonance) ─────────────────────
    // The cutoff and resonance are abstract controls from StateMapper.
    const filterQ = 1.2 + params.resonance * params.resonance * 18
    this._droneFilter?.frequency.setTargetAtTime(params.filterCutoff, t, 0.30)
    this._droneFilter?.Q.setTargetAtTime(filterQ, t, 0.40)

    // ── sub-bass (occasional alien rumble) ──────────────────────────────────
    // 38 Hz sine that fades in only when the mapped state asks for rumble.
    const subPresence = clamp01(params.subAmount * 0.76 + params.resonance * 0.30)
    this._subGain?.gain.setTargetAtTime(subPresence * amp * 0.72, t, 0.20)
    // Slight pitch drift on the sub keeps it from sounding mechanical.
    this._subOsc?.frequency.setTargetAtTime(
      Math.max(18, engineBase * 0.5) * (1 + params.wobbleAmount * 0.04), t, 0.50)

    // ── noise ──────────────────────────────────────────────────────────────
    // The same mapped cutoff positions the noise band above the drone.
    const noiseCenter = 90 + params.filterCutoff * 0.22
    this._noiseFilter?.frequency.setTargetAtTime(noiseCenter, t, 0.18)
    this._noiseFilter?.Q.setTargetAtTime(2.5 + params.resonance * 7.5, t, 0.20)
    this._noiseGain?.gain.setTargetAtTime(
      params.noiseAmount * amp * 0.22, t, 0.10)

    // ── pulse / transient ──────────────────────────────────────────────────
    // Transient highlighter on hidden-state changes. Squaring pulseAmount is the gain
    // shape so small changes stay quiet, bursts pop. Fast attack (τ=0.018 s).
    const pulsePop = params.pulseAmount * params.pulseAmount
    this._pulseOsc?.frequency.setTargetAtTime(
      28 + params.fundamentalFreq * 0.035, t, 0.15)
    this._pulseGain?.gain.setTargetAtTime(
      pulsePop * amp * 0.82, t, 0.018)

    // ── reverb dry/wet ─────────────────────────────────────────────────────
    const wet = 0.10 + params.reverbAmount * 0.55
    this._wetGain?.gain.setTargetAtTime(wet,             t, 0.25)
    this._dryGain?.gain.setTargetAtTime(1 - wet * 0.25,  t, 0.25)
    this._subShelf?.gain.setTargetAtTime(5 + subPresence * 7, t, 0.18)

    // ── master ─────────────────────────────────────────────────────────────
    // Master uses amp² so the response is non-linear: small residual amp
    // (e.g. 0.05 from a slowly-decaying hidden state) yields master ≈ 0.003,
    // effectively silent. Active state still reaches a healthy level
    // (amp = 0.6 → master ≈ 0.40). Faster decay τ = 0.05 s further accelerates
    // the fade, so when the GRU goes quiet the audio actually goes silent
    // within a fraction of a second, not just "quieter".
    const ampSq = amp * amp
    this._masterGain?.gain.setTargetAtTime(
      Math.min(0.86, amp * 0.34 + ampSq * 0.76), t, 0.06)
  }

  /** Suspend audio output without releasing resources. Resumes on next start(). */
  stop(): void {
    this._enabledRequested = false
    if (this._ctx?.state === 'running') void this._ctx.suspend()
  }

  /** Release all Web Audio resources. Irreversible — create a new instance to restart. */
  dispose(): void {
    this._enabledRequested = false
    if (!this._ctx) return
    try { this._droneOsc1?.stop()   } catch { /* already stopped */ }
    try { this._droneOsc2?.stop()   } catch { /* already stopped */ }
    try { this._pulseOsc?.stop()    } catch { /* already stopped */ }
    try { this._subOsc?.stop()      } catch { /* already stopped */ }
    try { this._noiseSource?.stop() } catch { /* already stopped */ }
    void this._ctx.close()

    this._ctx         = null
    this._started     = false
    this._droneOsc1   = null
    this._droneOsc2   = null
    this._droneFilter = null
    this._pulseOsc    = null
    this._subOsc      = null
    this._subGain     = null
    this._noiseSource = null
    this._droneGain   = null
    this._noiseFilter = null
    this._noiseGain   = null
    this._pulseGain   = null
    this._mixBus      = null
    this._drive       = null
    this._convolver   = null
    this._dryGain     = null
    this._wetGain     = null
    this._masterGain  = null
    this._subShelf    = null
    this._compressor  = null
  }

  // ── private ──────────────────────────────────────────────────────────────

  private async _startGraph(): Promise<void> {
    const context = new AudioContext()
    this._ctx = context
    if (context.state === 'suspended') await context.resume()
    this._buildGraph()
    this._started = true
    this._lastUpdateTime = 0
    if (!this._enabledRequested) await context.suspend()
    Logger.info('audio engine started')
  }

  private _buildGraph(): void {
    const ctx  = this._ctx!
    const dest = ctx.destination
    const noiseRng = makePRNG(0xa0d10)

    // ── white-noise buffer (2 s, looping) ───────────────────────────────────
    const noiseLen    = ctx.sampleRate * 2
    const noiseBuf    = ctx.createBuffer(1, noiseLen, ctx.sampleRate)
    const noiseData   = noiseBuf.getChannelData(0)
    for (let i = 0; i < noiseLen; i++) noiseData[i] = noiseRng() * 2 - 1

    this._noiseSource        = ctx.createBufferSource()
    this._noiseSource.buffer = noiseBuf
    this._noiseSource.loop   = true

    // ── reverb impulse response (1.5 s exponential-decay noise) ─────────────
    // Synthetic IR — no external file required.
    const irLen = Math.floor(ctx.sampleRate * 1.5)
    const irBuf = ctx.createBuffer(2, irLen, ctx.sampleRate)
    for (let ch = 0; ch < 2; ch++) {
      const d = irBuf.getChannelData(ch)
      for (let i = 0; i < irLen; i++) {
        // Exponential amplitude decay: τ ≈ 0.4 s (reaches 1/e² ≈ 0.14 at 0.8 s)
        d[i] = (noiseRng() * 2 - 1) * Math.exp(-2.5 * i / ctx.sampleRate)
      }
    }
    this._convolver        = ctx.createConvolver()
    this._convolver.buffer = irBuf

    // ── oscillators ─────────────────────────────────────────────────────────
    this._droneOsc1                  = ctx.createOscillator()
    this._droneOsc1.type             = 'sine'
    this._droneOsc1.frequency.value  = 28

    this._droneOsc2                  = ctx.createOscillator()
    this._droneOsc2.type             = 'triangle'
    this._droneOsc2.frequency.value  = 42.2

    this._pulseOsc                   = ctx.createOscillator()
    this._pulseOsc.type              = 'sine'
    this._pulseOsc.frequency.value   = 32

    // Sub-bass oscillator — kicks in only when the mapped state says so.
    this._subOsc                     = ctx.createOscillator()
    this._subOsc.type                = 'sine'
    this._subOsc.frequency.value     = 22

    // Drone filter: resonant low-pass between the drone sines and droneGain.
    // Default low Q so it's basically transparent until the GRU drives Q up
    // for an alien resonant burst.
    this._droneFilter                = ctx.createBiquadFilter()
    this._droneFilter.type           = 'lowpass'
    this._droneFilter.frequency.value = 120
    this._droneFilter.Q.value        = 4.0

    // ── noise filter (resonant bandpass for timbral texture) ────────────────
    this._noiseFilter                = ctx.createBiquadFilter()
    this._noiseFilter.type           = 'bandpass'
    this._noiseFilter.frequency.value = 90
    this._noiseFilter.Q.value        = 6.0

    this._drive = ctx.createWaveShaper()
    this._drive.curve = makeDriveCurve(1.65)
    this._drive.oversample = '4x'

    this._subShelf = ctx.createBiquadFilter()
    this._subShelf.type = 'lowshelf'
    this._subShelf.frequency.value = 78
    this._subShelf.gain.value = 6

    this._compressor = ctx.createDynamicsCompressor()
    this._compressor.threshold.value = -24
    this._compressor.knee.value = 18
    this._compressor.ratio.value = 4.2
    this._compressor.attack.value = 0.012
    this._compressor.release.value = 0.32

    // ── gain nodes (all start silent except drone minimum) ───────────────────
    this._droneGain  = ctx.createGain();  this._droneGain.gain.value  = 0
    this._subGain    = ctx.createGain();  this._subGain.gain.value    = 0
    this._noiseGain  = ctx.createGain();  this._noiseGain.gain.value  = 0
    this._pulseGain  = ctx.createGain();  this._pulseGain.gain.value  = 0
    this._mixBus     = ctx.createGain();  this._mixBus.gain.value     = 1.0
    this._dryGain    = ctx.createGain();  this._dryGain.gain.value    = 1.0
    this._wetGain    = ctx.createGain();  this._wetGain.gain.value    = 0.05
    this._masterGain = ctx.createGain();  this._masterGain.gain.value = 0  // silent until first update

    // ── connections ──────────────────────────────────────────────────────────
    this._droneOsc1.connect(this._droneFilter)
    this._droneOsc2.connect(this._droneFilter)
    this._droneFilter.connect(this._droneGain)
    this._droneGain.connect(this._mixBus)

    this._subOsc.connect(this._subGain)
    this._subGain.connect(this._mixBus)

    this._noiseSource.connect(this._noiseFilter)
    this._noiseFilter.connect(this._noiseGain)
    this._noiseGain.connect(this._mixBus)

    this._pulseOsc.connect(this._pulseGain)
    this._pulseGain.connect(this._mixBus)

    this._mixBus.connect(this._drive)

    // Dry path: mixBus → drive → dryGain → masterGain
    this._drive.connect(this._dryGain)
    this._dryGain.connect(this._masterGain)

    // Wet path: mixBus → drive → convolver → wetGain → masterGain
    this._drive.connect(this._convolver)
    this._convolver.connect(this._wetGain)
    this._wetGain.connect(this._masterGain)

    this._masterGain.connect(this._subShelf)
    this._subShelf.connect(this._compressor)
    this._compressor.connect(dest)

    // ── start all sources ────────────────────────────────────────────────────
    this._droneOsc1.start()
    this._droneOsc2.start()
    this._pulseOsc.start()
    this._subOsc.start()
    this._noiseSource.start()
  }
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v
}

function makeDriveCurve(amount: number): Float32Array<ArrayBuffer> {
  const samples = 2048
  const curve = new Float32Array(new ArrayBuffer(samples * Float32Array.BYTES_PER_ELEMENT))
  const k = amount * 16
  for (let i = 0; i < samples; i++) {
    const x = (i / (samples - 1)) * 2 - 1
    curve[i] = ((1 + k) * x) / (1 + k * Math.abs(x))
  }
  return curve
}
