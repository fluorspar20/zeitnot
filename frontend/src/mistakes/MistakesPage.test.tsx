import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import type { MistakeQueue, MistakeResult, ServedPosition } from '../api'
import { ANIMATION_MS, INTRO_HOLD_MS } from '../trainer/useTrainer'
import { MistakesPage } from './MistakesPage'

const QUEUE: MistakeQueue = {
  due: 1, new: 1, new_waiting: 30, total: 40, next_due_at: '2026-12-31T08:00:00Z',
  min_loss: 10, new_per_day: 10,
}
const DONE: MistakeQueue = { ...QUEUE, due: 0, new: 0 }
const POSITION: ServedPosition = {
  serving_id: 7,
  prev_fen: 'rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2',
  fen: 'rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2',
  opp_prev_uci: 'g1f3', move_number: 2, side: 'b', tc_class: 'rapid', target_rating: 1800,
  strictness: 'median', budget_s: 13, grace_s: 0.5, continue_after_budget: true,
}
const RESULT: MistakeResult = {
  attempt_id: 7, verdict: 'best', move_uci: 'b8c6', move_san: 'Nc6', played_win_pct: 48,
  loss_win_pct: 0, acceptable: true, is_best: true, graded_by: 'lines', time_ms: 5000,
  tc_class: 'rapid', target_rating: 1800, within_budget: true,
  budgets: { rapid: { budget_s: 13, within: true, solve_rate: 0.5, sparse: false } },
  category: 'only-move', phase: 'opening',
  lines: [{ uci: 'b8c6', san: 'Nc6', cp: -20, mate: null, win_pct: 48, acceptable: true }],
  mistake_id: 3, next_in_days: 6,
  game: {
    url: 'https://www.chess.com/game/live/1', opponent: 'Ben', played_at: '2026-12-01T03:46:38Z',
    move_uci: 'f7f6', move_san: 'f6', think_s: 2.4, loss_win_pct: 21.4,
  },
  queue: { ...QUEUE, due: 0 },
}

let queue: MistakeQueue
let result: MistakeResult
let sent: { method: string; path: string; body: unknown }[]
beforeEach(() => {
  vi.useFakeTimers()
  queue = QUEUE
  result = RESULT
  sent = []
  vi.stubGlobal('fetch', async (path: string, init: RequestInit) => {
    const method = init.method ?? 'GET'
    sent.push({ method, path, body: init.body ? JSON.parse(init.body as string) : null })
    if (method === 'DELETE') return new Response(null, { status: 204 })
    const body =
      path === '/api/mistakes' ? queue : path === '/api/mistakes/next' ? POSITION : result
    return new Response(JSON.stringify(body))
  })
})
afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.unstubAllGlobals()
})
const wait = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms))
const click = async (name: string) => {
  fireEvent.click(screen.getByRole('button', { name }))
  await wait(0)
}
const asked = () => sent.filter((r) => r.path === '/api/mistakes/next').map((r) => r.body)
async function open() {
  render(<MistakesPage onBack={() => {}} />)
  await wait(0)
}
async function solve(start: string) {
  await click(start)
  await wait(INTRO_HOLD_MS)
  await wait(ANIMATION_MS)
  await click('Give up and show the answer')
}

test('a position is solved on the clock, then compared with the game', async () => {
  await open()
  expect(screen.getByRole('heading', { name: '2 to practice now' })).toBeTruthy()
  await solve('Start')
  expect(sent.at(-1)).toMatchObject({ path: '/api/mistakes/reviews', body: { serving_id: 7 } })
  const text = document.querySelector('.result')?.textContent
  expect(text).toContain('You played f6 after 0:02.4, giving up 21 points of winning chance.')
  expect(text).toContain('again in 6 days')
  expect(text).toContain('Averages for this kind of position')
  await click('Next position')
  expect(asked()).toEqual([{ extra: false }, { extra: false }])
})

test('when nothing is left the overview returns, and offers more', async () => {
  result = { ...RESULT, queue: DONE }
  await open()
  await solve('Start')
  queue = DONE
  await click('Finish')
  expect(screen.getByRole('heading', { name: 'Done for today' })).toBeTruthy()
  await solve('Practice more new ones')
  await click('Next position') // more are waiting, so practice goes on
  expect(asked()).toEqual([{ extra: false }, { extra: true }, { extra: true }])
})

test('a position can be removed for good', async () => {
  await open()
  await solve('Start')
  await click('Remove it')
  expect(sent.at(-1)).toMatchObject({ method: 'DELETE', path: '/api/mistakes/3' })
  expect(screen.getByText(/will not be shown again/)).toBeTruthy()
})

test('without any mistakes the page says where they come from', async () => {
  queue = { ...DONE, new_waiting: 0, total: 0, next_due_at: null }
  await open()
  expect(screen.getByText(/Import your games/)).toBeTruthy()
  expect(screen.queryByRole('button', { name: 'Start' })).toBeNull()
})
