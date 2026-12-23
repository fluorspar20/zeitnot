import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import type { AnalysisResult, AttemptResult, ServedPosition } from '../api'
import { Analysis } from './Analysis'
import { SETTLE_MS, formatScore, gameOver } from './useAnalysis'

const POSITION: ServedPosition = {
  serving_id: 7,
  prev_fen: 'rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2',
  fen: 'rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2',
  opp_prev_uci: 'g1f3', move_number: 2, side: 'b', tc_class: 'blitz', target_rating: 1800,
  strictness: 'median', budget_s: 8, grace_s: 0.5, continue_after_budget: true,
}
const RESULT = {
  attempt_id: 1, verdict: 'acceptable', move_uci: 'g8f6', move_san: 'Nf6', is_best: false,
  lines: [
    { uci: 'b8c6', san: 'Nc6', cp: -20, mate: null, win_pct: 48, acceptable: true },
    { uci: 'g8f6', san: 'Nf6', cp: -30, mate: null, win_pct: 47, acceptable: true },
  ],
} as unknown as AttemptResult

const LAST_LEVEL = 1
let sent: { fen: string; level: number; signal: AbortSignal }[]
let respond: ((r: AnalysisResult | 'offline') => void)[]
const onNext = vi.fn()
const onBack = vi.fn()

beforeEach(() => {
  vi.useFakeTimers()
  sent = []
  respond = []
  vi.stubGlobal('fetch', (_: string, init: RequestInit) => {
    const { fen, level } = JSON.parse(init.body as string) as { fen: string; level: number }
    sent.push({ fen, level, signal: init.signal as AbortSignal })
    return new Promise((resolve, reject) => {
      respond.push((r) =>
        r === 'offline'
          ? reject(new TypeError('network'))
          : resolve(new Response(JSON.stringify(r))),
      )
    })
  })
  render(<Analysis position={POSITION} result={RESULT} onBack={onBack} onNext={onNext} />)
})
afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

const wait = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms))
const button = (name: string | RegExp) => screen.getByRole<HTMLButtonElement>('button', { name })
const bar = () => screen.getByRole('meter')
const barText = () => bar().getAttribute('aria-valuetext')
const played = () =>
  [...screen.getByRole('group', { name: 'Moves played' }).querySelectorAll('button')].map(
    (b) => b.textContent,
  )

function move(from: string, to: string) {
  for (const square of [from, to]) {
    fireEvent.click(document.querySelector(`[data-square="${square}"]`) as Element)
  }
}
async function reply(cp: number, pct: number, level: number) {
  const next = respond.shift()
  if (!next) throw new Error('nothing was asked')
  next({
    level, final: level === LAST_LEVEL, depth: 10 + level,
    lines: [
      { uci: 'h2h3', san: 'h3', cp, mate: null, white_win_pct: pct, continuation: ['h6'] },
    ],
  })
  await wait(0)
}

test('the start shows the graded evaluation, turned to White, without asking the engine', async () => {
  await wait(1000)
  expect(barText()).toBe('+0.2, White 52%')
  expect(sent).toEqual([])
})

test('a move is evaluated in levels, and the bar follows', async () => {
  move('g8', 'f6')
  expect(barText()).toBe('+0.2, White 52%') // the earlier value, marked as such
  expect(bar().className).toContain('stale')
  await wait(SETTLE_MS)
  expect(sent[0]).toMatchObject({ level: 0 })
  expect(sent[0]?.fen).toContain('5n2')
  await reply(130, 62, 0)
  expect(barText()).toBe('+1.3, White 62%')
  expect(bar().className).not.toContain('stale')
  await wait(0)
  expect(sent[1]).toMatchObject({ level: 1 })
  await reply(90, 58, 1)
  expect(barText()).toBe('+0.9, White 58%')
  await wait(5000)
  expect(sent).toHaveLength(2)
})

test('both sides can move, undo keeps the line, and another move replaces it', async () => {
  move('g8', 'f6')
  move('f3', 'e5')
  expect(played()).toEqual(['Nf6', 'Nxe5'])
  fireEvent.keyDown(window, { key: 'ArrowLeft' })
  expect(played()).toEqual(['Nf6', 'Nxe5'])
  fireEvent.click(button('Redo'))
  expect(button('Redo').disabled).toBe(true)
  fireEvent.click(button('Undo'))
  move('b1', 'c3')
  expect(played()).toEqual(['Nf6', 'Nc3'])
  fireEvent.click(button('Reset'))
  expect(barText()).toBe('+0.2, White 52%')
  fireEvent.keyDown(window, { key: 'End' })
  expect(button('Nc3').getAttribute('aria-current')).toBe('step')
})

test('leaving a position drops its request, and known positions are not asked again', async () => {
  move('g8', 'f6')
  await wait(SETTLE_MS)
  await reply(130, 62, 0)
  await wait(0)
  const unfinished = sent[1]
  expect(unfinished?.signal.aborted).toBe(false)
  fireEvent.click(button('Undo'))
  expect(unfinished?.signal.aborted).toBe(true)
  respond = []
  fireEvent.click(button('Redo'))
  expect(barText()).toBe('+1.3, White 62%') // at once
  await wait(0)
  expect(sent[2]).toMatchObject({ level: 1 }) // carries on where it stopped
})

test('stepping quickly asks only about the last position', async () => {
  move('g8', 'f6')
  move('f3', 'e5')
  await wait(SETTLE_MS)
  expect(sent).toHaveLength(1)
  expect(sent[0]?.fen).toContain('4N3')
})

test('comparing jumps to the position after each move', () => {
  fireEvent.click(button('After your move (Nf6)'))
  expect(played()).toEqual(['Nf6'])
  fireEvent.click(button('After the best move (Nc6)'))
  expect(played()).toEqual(['Nc6'])
})

test('an engine failure can be retried', async () => {
  move('g8', 'f6')
  await wait(SETTLE_MS)
  respond.shift()?.('offline')
  await wait(0)
  expect(screen.getByRole('alert').textContent).toContain('Cannot reach')
  await wait(5000)
  expect(sent).toHaveLength(1)
  fireEvent.click(button('Try again'))
  await wait(SETTLE_MS)
  await reply(130, 62, 0)
  expect(barText()).toBe('+1.3, White 62%')
})

test('scores and finished games', () => {
  expect([130, -40, -4, 0, 1520].map((cp) => formatScore(cp, null))).toEqual([
    '+1.3', '-0.4', '0.0', '0.0', '+15.2',
  ])
  expect([formatScore(null, 4), formatScore(null, -2)]).toEqual(['M4', '-M2'])
  const mated = 'rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3'
  expect(gameOver(mated)?.evaluation).toEqual({ text: '0-1', whiteWinPct: 0 })
  expect(gameOver('7k/5Q2/8/8/8/8/8/K7 b - - 0 1')?.reason).toBe('Stalemate')
  expect(gameOver(POSITION.fen)).toBeNull()
})
