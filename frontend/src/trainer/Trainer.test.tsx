import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import type { AttemptResult, ServedPosition, Settings } from '../api'
import { App } from '../App'
import { ANIMATION_MS, INTRO_HOLD_MS } from './useTrainer'

const SETTINGS: Settings = {
  rating: 1500, target_offset: 300, target_rating: 1800, default_class: 'blitz',
  strictness: 'median', category_mix: { quiet: 1 }, continue_after_budget: true,
  limits: {
    rating_min: 400, rating_max: 3500, target_offset_max: 1000, target_min: 400, target_max: 3000,
    classes: ['blitz', 'rapid'], categories: ['quiet'],
  },
}
const POSITION: ServedPosition = {
  serving_id: 7,
  prev_fen: 'rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2',
  fen: 'rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2',
  opp_prev_uci: 'g1f3', move_number: 2, side: 'b', tc_class: 'blitz', target_rating: 1800,
  strictness: 'median', budget_s: 8, grace_s: 0.5, continue_after_budget: true,
}
const RESULT: AttemptResult = {
  attempt_id: 1, verdict: 'acceptable', move_uci: 'g8f6', move_san: 'Nf6', played_win_pct: 47,
  loss_win_pct: 1, acceptable: true, is_best: false, graded_by: 'lines', time_ms: 5000,
  tc_class: 'blitz', target_rating: 1800, within_budget: true,
  budgets: {
    blitz: { budget_s: 8, within: true, solve_rate: 0.6, sparse: false },
    rapid: { budget_s: 19, within: true, solve_rate: 0.7, sparse: true },
  },
  category: 'quiet', phase: 'opening',
  lines: [
    { uci: 'b8c6', san: 'Nc6', cp: -20, mate: null, win_pct: 48, acceptable: true },
    { uci: 'g8f6', san: 'Nf6', cp: -30, mate: null, win_pct: 47, acceptable: true },
  ],
  human_moves: [
    { uci: 'g8f6', san: 'Nf6', share: 0.41, acceptable: true },
    { uci: 'f7f6', san: 'f6', share: 0.004, acceptable: false },
    { uci: 'h7h6', san: 'h6', share: 0.08, acceptable: null },
  ],
  source_url: 'https://lichess.org/abcdefgh#3', source_rating: 1790, source_tc_class: 'blitz',
}

type Reply = { status?: number; body: unknown } | 'offline'
let replies: { settings: Reply; next: Reply; attempts: Reply[] }
let sent: { path: string; body: unknown }[]

beforeEach(() => {
  vi.useFakeTimers()
  sent = []
  replies = { settings: { body: SETTINGS }, next: { body: POSITION }, attempts: [{ body: RESULT }] }
  vi.stubGlobal('fetch', async (path: string, init: RequestInit) => {
    sent.push({ path, body: init.body ? JSON.parse(init.body as string) : null })
    const reply =
      path === '/api/settings'
        ? replies.settings
        : path === '/api/positions/next'
          ? replies.next
          : (replies.attempts.shift() ?? 'offline')
    if (reply === 'offline') throw new TypeError('network')
    return new Response(JSON.stringify(reply.body), { status: reply.status ?? 200 })
  })
})
afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

const wait = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms))
const button = (name: string | RegExp) => screen.getByRole<HTMLButtonElement>('button', { name })
const attempts = () => sent.filter((r) => r.path === '/api/attempts').map((r) => r.body)

function clickSquare(square: string) {
  const el = document.querySelector(`[data-square="${square}"]`)
  if (!el) throw new Error(`no square ${square}`)
  fireEvent.click(el)
}
async function open() {
  render(<App />)
  await wait(0)
}
async function startThinking() {
  await open()
  fireEvent.click(button('Start'))
  await wait(0)
  await wait(INTRO_HOLD_MS)
  await wait(ANIMATION_MS)
}

test('the clock starts after the opponent’s move, and the move is sent with its time', async () => {
  await startThinking()
  expect(screen.getByText('Black to move')).toBeTruthy()
  await wait(5000)
  clickSquare('g8')
  clickSquare('f6')
  await wait(0)
  expect(sent[1]).toEqual({ path: '/api/positions/next', body: { tc_class: 'blitz' } })
  const [a] = attempts() as { serving_id: number; move_uci: string; time_ms: number }[]
  expect(a).toMatchObject({ serving_id: 7, move_uci: 'g8f6' })
  expect(a?.time_ms).toBeGreaterThanOrEqual(5000)
  expect(a?.time_ms).toBeLessThan(5050)
  expect(screen.getByText('Good move, in time')).toBeTruthy()
  expect(screen.getByText(/^Quiet:/)).toBeTruthy()
})

test('the result shows what target-rated players play', async () => {
  await startThinking()
  clickSquare('g8')
  clickSquare('f6')
  await wait(0)
  const table = screen.getByText('What 1800s play here').nextElementSibling
  const rows = [...(table?.querySelectorAll('tbody tr') ?? [])]
  expect(rows.map((r) => [...r.children].map((c) => c.textContent))).toEqual([
    ['Nf6', '41%', 'good'],
    ['f6', '<1%', 'not good'],
    ['h6', '8%', ''],
  ])
  expect(rows[0]?.className).toBe('current')
})

test('no moves are accepted before the clock starts', async () => {
  await open()
  fireEvent.click(button('Start'))
  await wait(INTRO_HOLD_MS)
  clickSquare('g8')
  clickSquare('f6')
  await wait(0)
  expect(attempts()).toEqual([])
})

test('illegal moves are ignored', async () => {
  await startThinking()
  clickSquare('g8')
  clickSquare('g5')
  clickSquare('e4') // the opponent's pawn
  clickSquare('d5')
  await wait(0)
  expect(attempts()).toEqual([])
})

test('play continues after the budget when the settings allow it', async () => {
  await startThinking()
  await wait(20_000)
  expect(attempts()).toEqual([])
  expect(screen.getByRole('timer').className).toContain('over')
  clickSquare('g8')
  clickSquare('f6')
  await wait(0)
  expect(attempts()).toMatchObject([{ move_uci: 'g8f6' }])
})

test('otherwise the attempt ends without a move after budget plus grace', async () => {
  replies.next = { body: { ...POSITION, continue_after_budget: false } }
  await startThinking()
  await wait(8400)
  expect(attempts()).toEqual([])
  await wait(200)
  expect(attempts()).toMatchObject([{ move_uci: null }])
  await wait(20_000)
  expect(attempts()).toHaveLength(1)
})

test('giving up sends no move', async () => {
  await startThinking()
  fireEvent.click(button(/Give up/))
  await wait(0)
  expect(attempts()).toMatchObject([{ move_uci: null }])
})

test('a failed submission can be resent unchanged', async () => {
  replies.attempts = ['offline', { body: RESULT }]
  await startThinking()
  await wait(3000)
  clickSquare('g8')
  clickSquare('f6')
  await wait(0)
  expect(screen.getByRole('alert').textContent).toContain('Cannot reach')
  await wait(60_000)
  fireEvent.click(button('Try again'))
  await wait(0)
  const [first, second] = attempts()
  expect(second).toEqual(first)
  expect(screen.getByText('Good move, in time')).toBeTruthy()
})

test('promotion asks for the piece', async () => {
  replies.next = {
    body: {
      ...POSITION, side: 'w', opp_prev_uci: 'g7h7',
      prev_fen: '8/P5k1/8/8/8/8/8/K7 b - - 0 1', fen: '8/P6k/8/8/8/8/8/K7 w - - 1 2',
    },
  }
  await startThinking()
  clickSquare('a7')
  clickSquare('a8')
  await wait(0)
  expect(attempts()).toEqual([])
  fireEvent.click(button('Knight'))
  await wait(0)
  expect(attempts()).toMatchObject([{ move_uci: 'a7a8n' }])
})

test('the time control can be changed between positions only', async () => {
  await open()
  fireEvent.click(screen.getByLabelText('Rapid'))
  fireEvent.click(button('Start'))
  await wait(0)
  expect(sent[1]?.body).toEqual({ tc_class: 'rapid' })
  expect(screen.getByRole<HTMLFieldSetElement>('group').disabled).toBe(true)
})

test('API messages are shown', async () => {
  replies.next = { status: 404, body: { detail: 'No unseen positions left' } }
  await open()
  fireEvent.click(button('Start'))
  await wait(0)
  expect(screen.getByRole('alert').textContent).toBe('No unseen positions left')
})

test('the analysis opens only after an attempt, and leads back or on', async () => {
  await startThinking()
  expect(screen.queryByRole('button', { name: 'Analyze' })).toBeNull()
  clickSquare('g8')
  clickSquare('f6')
  await wait(0)
  fireEvent.click(button('Analyze'))
  expect(screen.getByRole('meter')).toBeTruthy()
  fireEvent.click(button('Back to result'))
  expect(screen.getByText('Good move, in time')).toBeTruthy()
  fireEvent.click(button('Analyze'))
  fireEvent.click(button('Next position'))
  await wait(0)
  expect(screen.queryByRole('meter')).toBeNull()
  expect(attempts()).toHaveLength(1)
})
