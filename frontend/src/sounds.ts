/**
 * The sounds of a piece being put down. They are computed here rather than loaded, so there
 * are no audio files to fetch or license.
 */
export type Sound = 'move' | 'capture'

/** One way the wood vibrates: pitch in Hz, time to fade in seconds, loudness. */
type Mode = readonly [pitch: number, fade: number, gain: number]

// Wood rings at unrelated pitches and damps the high ones first; evenly spaced or long
// ringing pitches sound like a bell or a beep instead. Ringing between about 400 and 1500 Hz
// makes the piece sound hollow, so those modes are short.
/** A piece landing: the low thud of the board, then the body of the piece. */
const LANDING: readonly Mode[] = [
  [130, 0.025, 0.35],
  [225, 0.019, 0.9],
  [345, 0.013, 1],
  [560, 0.006, 0.7],
  [930, 0.003, 0.5],
  [1500, 0.002, 0.3],
]
/** Two pieces touching: hard and dry, without the board. */
const CLACK: readonly Mode[] = [
  [480, 0.006, 0.8],
  [810, 0.004, 1],
  [1350, 0.003, 0.6],
  [2200, 0.002, 0.3],
]

interface Knock {
  /** Seconds from the start. */
  at: number
  modes: readonly Mode[]
  gain: number
}

const DURATION_S = 0.25
/** A piece does not touch the board in an instant; a sudden start would click. */
const ATTACK_S = 0.0008
const NOISE_FADE_S = 0.004
const NOISE_CUTOFF_HZ = 1200
const NOISE_GAIN = 0.9
// The quiet second landing is the piece settling on its base.
const KNOCKS: Record<Sound, Knock[]> = {
  move: [
    { at: 0, modes: LANDING, gain: 1 },
    { at: 0.038, modes: LANDING, gain: 0.16 },
  ],
  capture: [
    { at: 0, modes: CLACK, gain: 0.6 },
    { at: 0.055, modes: LANDING, gain: 1 },
    { at: 0.098, modes: LANDING, gain: 0.18 },
  ],
}
const PEAK: Record<Sound, number> = { move: 0.6, capture: 0.75 }
/** Each knock is pitched up or down by at most this share, so that no two are identical. */
const PITCH_VARIATION = 0.04

/** The waveform: every mode of every knock, and the dull noise of the contact. */
export function waveform(sound: Sound, sampleRate: number): Float32Array<ArrayBuffer> {
  const wave = new Float32Array(Math.round(DURATION_S * sampleRate))
  const smoothing = 1 - Math.exp((-2 * Math.PI * NOISE_CUTOFF_HZ) / sampleRate)
  for (const { at, modes, gain } of KNOCKS[sound]) {
    const start = Math.round(at * sampleRate)
    let noise = 0
    for (let i = start; i < wave.length; i++) {
      const t = (i - start) / sampleRate
      noise += smoothing * (2 * Math.random() - 1 - noise)
      let value = NOISE_GAIN * noise * Math.exp(-t / NOISE_FADE_S)
      for (const [pitch, fade, loudness] of modes) {
        value += loudness * Math.sin(2 * Math.PI * pitch * t) * Math.exp(-t / fade)
      }
      wave[i] = (wave[i] ?? 0) + gain * (1 - Math.exp(-t / ATTACK_S)) * value
    }
  }
  const loudest = wave.reduce((max, x) => Math.max(max, Math.abs(x)), 0)
  return wave.map((x) => (x / loudest) * PEAK[sound])
}

// Kept in the browser, not with the account: it depends on the device and the room.
const STORAGE_KEY = 'zeitnot.sounds'

export const soundsOn = () => localStorage.getItem(STORAGE_KEY) !== 'off'
export const setSoundsOn = (on: boolean) => localStorage.setItem(STORAGE_KEY, on ? 'on' : 'off')

let context: AudioContext | null = null
const buffers: Partial<Record<Sound, AudioBuffer>> = {}

export function playSound(sound: Sound) {
  if (!soundsOn() || typeof AudioContext === 'undefined') return
  context ??= new AudioContext()
  // Browsers may pause audio until the user has clicked something.
  if (context.state === 'suspended') void context.resume().catch(() => {})
  let buffer = buffers[sound]
  if (!buffer) {
    const wave = waveform(sound, context.sampleRate)
    buffer = context.createBuffer(1, wave.length, context.sampleRate)
    buffer.copyToChannel(wave, 0)
    buffers[sound] = buffer
  }
  const source = context.createBufferSource()
  source.buffer = buffer
  source.playbackRate.value = 1 + PITCH_VARIATION * (2 * Math.random() - 1)
  source.connect(context.destination)
  source.start()
}
