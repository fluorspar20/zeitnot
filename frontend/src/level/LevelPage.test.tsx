import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import type { AttemptResult, Level, ServedPosition, Settings } from '../api'
import { App } from '../App'
import { ANIMATION_MS, INTRO_HOLD_MS } from '../trainer/useTrainer'

const SETTINGS: Settings = {
  rating: 1500, target_offset: 300, target_rating: 1800, default_class: 'blitz',
  strictness: 'median', category_mix: { quiet: 1 }, continue_after_budget: true,
  limits: {
    rating_min: 400, rating_max: 3500, target_offset_max: 1000, target_min: 400, target_max: 3000,
    classes: ['blitz', 'rapid'], categories: ['quiet'],
  },
}
const LEVEL: Level = {
  entered_rating: 1500,
  accuracy: { rating: 1284, low: 861, high: 1712, attempts: 43 },
  pace: {
    blitz: { attempts: 4, needed: 30, ratio: null, low: null, high: null },
    rapid: { attempts: 39, needed: 30, ratio: 1.32, low: 0.94, high: null },
  },
  placement: { size: 25, done: 23, completed: 0 },
}
const POSITION: ServedPosition = {
  serving_id: 7,
  prev_fen: 'rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2',
  fen: 'rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2',
  opp_prev_uci: 'g1f3', move_number: 2, side: 'b', tc_class: 'blitz', target_rating: 1284,
  strictness: 'median', budget_s: 8, grace_s: 0.5, continue_after_budget: true,
}
const RESULT: AttemptResult = {
  attempt_id: 1, verdict: 'no-move', move_uci: null, move_san: null, played_win_pct: null,
  loss_win_pct: null, acceptable: false, is_best: false, graded_by: null, time_ms: 5000,
  tc_class: 'blitz', target_rating: 1284, within_budget: false, budgets: {},
  category: 'quiet', phase: 'opening',
  lines: [{ uci: 'b8c6', san: 'Nc6', cp: -20, mate: null, win_pct: 48, acceptable: true }],
  human_moves: [], source_url: 'https://lichess.org/a#3', source_rating: 1300,
  source_tc_class: 'blitz',
}

let level: Level
let puts: unknown[]
beforeEach(() => {
  vi.useFakeTimers()
  level = LEVEL
  puts = []
  vi.stubGlobal('fetch', async (path: string, init: RequestInit) => {
    if (init.method === 'PUT') {
      const body = JSON.parse(init.body as string) as Settings
      puts.push(body)
      return Response.json({ ...SETTINGS, ...body, target_rating: body.rating + 300 })
    }
    if (path === '/api/level') return Response.json(level)
    if (path === '/api/placement/next') return Response.json(POSITION)
    if (path === '/api/attempts') {
      const done = (level.placement.done + 1) % level.placement.size
      level = { ...level, placement: { size: 25, done, completed: done === 0 ? 1 : 0 } }
      return Response.json({ ...RESULT, attempt_id: done })
    }
    return Response.json(SETTINGS)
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
const text = () => document.querySelector('main')?.textContent
async function open() {
  render(<App />)
  await wait(0)
  await click('My level')
}

test('rating and pace are shown with their uncertainty', async () => {
  await open()
  expect(screen.getByRole('heading', { name: 'Accuracy rating: 1280' })).toBeTruthy()
  expect(text()).toContain('Most likely between 860 and 1710, from 43 positions')
  const rows = [...document.querySelectorAll('tbody tr')].map((r) =>
    [...r.children].map((c) => c.textContent),
  )
  expect(rows).toEqual([
    ['Blitz', 'after 26 more positions', ''],
    ['Rapid', '1.3×', '0.9× or more'],
  ])
})

test('the measured rating is used for training only on request', async () => {
  await open()
  expect(text()).toContain('1500 (target 1800)')
  expect(puts).toEqual([])
  await click('Use 1280 for my training')
  expect(puts).toEqual([
    {
      rating: 1280, target_offset: 300, default_class: 'blitz', strictness: 'median',
      category_mix: { quiet: 1 }, continue_after_budget: true,
    },
  ])
  expect(text()).toContain('1280 (target 1580)')
  expect(screen.queryByRole('button', { name: /for my training/ })).toBeNull()
})

test('a session continues where it stopped and ends with the new level', async () => {
  await open()
  expect(text()).toContain('You have done 23 of 25')
  await click('Continue the session')
  for (const progress of ['Placement: 24 of 25 done.', 'The session is complete.']) {
    await wait(INTRO_HOLD_MS)
    await wait(ANIMATION_MS)
    await click('Give up and show the answer')
    expect(screen.getByText(progress)).toBeTruthy()
    if (progress.startsWith('Placement')) await click('Next position')
  }
  level = { ...level, accuracy: { rating: 1351, low: 1100, high: 1600, attempts: 45 } }
  await click('See my level')
  expect(screen.getByRole('heading', { name: 'Accuracy rating: 1350' })).toBeTruthy()
  expect(screen.getByRole('button', { name: 'Do another session' })).toBeTruthy()
})

test('without attempts nothing is claimed', async () => {
  level = { ...LEVEL, accuracy: null, placement: { size: 25, done: 0, completed: 0 } }
  await open()
  expect(screen.getByRole('heading', { name: /not measured yet/ })).toBeTruthy()
  expect(screen.queryByRole('button', { name: /for my training/ })).toBeNull()
  expect(screen.getByRole('button', { name: 'Start' })).toBeTruthy()
})
