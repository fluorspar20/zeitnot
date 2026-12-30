import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import type { GameReview, MoveReview, ReviewMove } from '../api'
import { ReviewPage } from './ReviewPage'

const START = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'
const AFTER_E4 = 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1'
const AFTER_E5 = 'rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2'
const END = 'rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2'

const judged = (changes: Partial<MoveReview>): MoveReview => ({
  category: 'quiet', critical: false, typical_s: 10, weak: false, verdict: null,
  best_win_pct: 55, played_win_pct: 55, loss_win_pct: 0,
  lines: [{ uci: 'b1c3', san: 'Nc3', cp: 40, mate: null, win_pct: 55, acceptable: true }],
  can_practice: true, mistake_id: null,
  ...changes,
})
const move = (ply: number, uci: string, san: string, fen: string, think_s: number): ReviewMove => ({
  ply, uci, san, fen, think_s, clock_s: 500, review: null,
})
const TIMES: GameReview = {
  game: {
    id: 5, url: 'https://www.chess.com/game/live/1', played_at: '2026-12-01T03:46:38Z',
    base_s: 600, increment_s: 0, tc_class: 'rapid', rated: true, side: 'w', rating: 1010,
    opponent: 'Ben', opponent_rating: 1020, outcome: 'loss', ending: 'timeout', moves: 2,
    clock_left_s: 500, longest_think_s: 45, longest_think_move: 1, status: 'pending',
    weak_moves: null,
  },
  rating: 1500, long_think_factor: 3, low_clock_s: 20,
  moves: [
    move(1, 'e2e4', 'e4', START, 45), move(2, 'e7e5', 'e5', AFTER_E4, 2),
    move(3, 'g1f3', 'Nf3', AFTER_E5, 4),
  ],
  end_fen: END, summary: null,
}
const DONE: GameReview = {
  ...TIMES,
  game: { ...TIMES.game, status: 'done', weak_moves: 1 },
  moves: TIMES.moves.map((m) =>
    m.ply === 1
      ? { ...m, review: judged({ verdict: 'long-think' }) }
      : m.ply === 3
        ? {
            ...m,
            review: judged({
              category: 'only-move', critical: true, weak: true, verdict: 'rushed',
              loss_win_pct: 21.4, typical_s: 14,
            }),
          }
        : m,
  ),
  summary: {
    think_s: 49, critical: 1, critical_good: 0, critical_think_s: 4, rushed: 1, rushed_loss: 21.4,
    long_thinks: 1, long_extra_s: 35, low_clock_moves: 0, low_clock_loss: 0,
  },
}

let state: GameReview
let asked: number
let changes: string[]
beforeEach(() => {
  vi.useFakeTimers()
  asked = 0
  changes = []
  state = DONE
  vi.stubGlobal('fetch', async (path: string, init: RequestInit) => {
    if (init.method !== 'GET') {
      changes.push(`${init.method} ${path} ${init.body ?? ''}`)
      return init.method === 'POST'
        ? new Response('{"id": 9}')
        : new Response(null, { status: 204 })
    }
    asked++
    return new Response(JSON.stringify(state))
  })
})
afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.unstubAllGlobals()
})
const wait = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms))
const open = async () => {
  render(<ReviewPage gameId={5} onBack={() => {}} />)
  await wait(0)
}
const timeline = () => within(screen.getByRole('region'))
const columns = () => timeline().getAllByRole('button').map((b) => b.getAttribute('aria-label'))

test('the timeline shows only the user’s moves, with what stood out', async () => {
  await open()
  expect(columns()).toEqual([
    'Move 1, e4: 0:45 · typical 0:10.0 · long think',
    'Move 2, Nf3: 0:04.0 · typical 0:14.0 · critical position · lost 21 points · rushed',
  ])
  const findings = [...document.querySelectorAll('.findings li')].map((x) => x.textContent)
  expect(findings).toEqual([
    '1 critical position: you found a good move in 0, using 8% of your thinking time on them.',
    '1 rushed mistake: 21 points of winning chance lost.',
    '1 long think in calm positions: 0:35 more than typical.',
  ])
})

test('picking a move explains it, and the keys step through both sides', async () => {
  await open()
  fireEvent.click(timeline().getByRole('button', { name: /Nf3/ }))
  expect(screen.getByRole('heading', { name: /2\. Nf3 Rushed/ })).toBeTruthy()
  expect(screen.getByText(/your move lost 21 points/)).toBeTruthy()
  fireEvent.keyDown(window, { key: 'ArrowLeft' })
  expect(screen.getByRole('heading', { name: '1… e5' })).toBeTruthy()
  expect(screen.getByText(/Your opponent thought for 0:02.0/)).toBeTruthy()
  fireEvent.keyDown(window, { key: 'End' })
  expect(screen.getByText('End of the game')).toBeTruthy()
})

test('times are shown first, and the rest follows when the engine is done', async () => {
  state = TIMES
  await open()
  expect(columns()).toEqual(['Move 1, e4: 0:45', 'Move 2, Nf3: 0:04.0'])
  expect(screen.getByText(/not analysed this game yet/)).toBeTruthy()
  state = DONE
  await wait(2000)
  expect(screen.getByText('Moments worth a look')).toBeTruthy()
  await wait(20_000)
  expect(asked).toBe(2)
})

test('the analysis starts at the position shown and returns to it', async () => {
  await open()
  fireEvent.click(timeline().getByRole('button', { name: /Nf3/ }))
  fireEvent.click(screen.getByRole('button', { name: 'Analyze' }))
  expect(screen.getByRole('button', { name: 'After your move (Nf3)' })).toBeTruthy()
  expect(screen.getByRole('meter').getAttribute('aria-valuetext')).toBe('+0.4, White 55%')
  fireEvent.keyDown(window, { key: 'ArrowLeft' }) // belongs to the analysis now
  fireEvent.click(screen.getByRole('button', { name: 'Back to the review' }))
  expect(screen.getByRole('heading', { name: /2\. Nf3/ })).toBeTruthy()
})

test('a position can be put into my mistakes and taken out again', async () => {
  await open()
  fireEvent.click(timeline().getByRole('button', { name: /Nf3/ }))
  fireEvent.click(screen.getByRole('button', { name: 'Add to my mistakes' }))
  await wait(0)
  fireEvent.click(screen.getByRole('button', { name: 'Remove from my mistakes' }))
  await wait(0)
  expect(screen.getByRole('button', { name: 'Add to my mistakes' })).toBeTruthy()
  expect(changes).toEqual(['POST /api/mistakes {"game_id":5,"ply":3}', 'DELETE /api/mistakes/9 '])
})
