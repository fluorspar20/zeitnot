import { cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import { setSoundsOn, waveform } from './sounds'
import { Board } from './trainer/Board'

const START = 'rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2'
const AFTER_NC6 = 'r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3'
const AFTER_NXE5 = 'r1bqkbnr/pppp1ppp/2n5/4N3/4P3/8/PPPP1PPP/RNBQKB1R b KQkq - 0 3'
const EN_PASSANT = '4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2'
const AFTER_EN_PASSANT = '4k3/8/3P4/8/8/8/8/4K3 b - - 0 2'

/** Which sounds started, told apart by loudness. */
let played: string[]

beforeEach(() => {
  played = []
  localStorage.clear()
  vi.stubGlobal(
    'AudioContext',
    class {
      state = 'running'
      sampleRate = 8000
      createBuffer = () => {
        const buffer = { kind: '' }
        return Object.assign(buffer, {
          copyToChannel: (wave: Float32Array) => {
            buffer.kind = Math.max(...wave.map(Math.abs)) > 0.65 ? 'capture' : 'move'
          },
        })
      }
      createBufferSource = () => {
        const source = {
          buffer: null as { kind: string } | null,
          playbackRate: { value: 1 },
          connect: () => {},
          start: () => played.push(source.buffer?.kind ?? 'nothing'),
        }
        return source
      }
    },
  )
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

function show(...fens: string[]) {
  const board = (fen: string) => (
    <Board fen={fen} side="w" lastMove={null} arrows={[]} canMove={false} onMove={() => {}} />
  )
  const [first = START, ...rest] = fens
  const { rerender } = render(board(first))
  for (const fen of rest) rerender(board(fen))
}

test('a move and a capture sound different; the first position is silent', () => {
  show(START)
  expect(played).toEqual([])
  show(START, AFTER_NC6, AFTER_NXE5)
  expect(played).toEqual(['move', 'capture'])
})

test('en passant is a capture', () => {
  show(EN_PASSANT, AFTER_EN_PASSANT)
  expect(played).toEqual(['capture'])
})

test('going back, jumping and redrawing are silent', () => {
  show(AFTER_NC6, START, START, AFTER_NXE5)
  expect(played).toEqual([])
})

test('sounds can be switched off', () => {
  setSoundsOn(false)
  show(START, AFTER_NC6)
  expect(played).toEqual([])
})

test('the waveforms are short, not clipped, and fade out', () => {
  for (const sound of ['move', 'capture'] as const) {
    const wave = waveform(sound, 48_000)
    expect(wave.length).toBeLessThan(0.3 * 48_000)
    expect(Math.max(...wave.map(Math.abs))).toBeLessThanOrEqual(0.76)
    expect(Math.max(...wave.slice(-480).map(Math.abs))).toBeLessThan(0.01)
  }
})
