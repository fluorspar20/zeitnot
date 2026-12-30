import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import type { DrillPosition, DrillResult, DrillStats } from '../api'
import { ANIMATION_MS, INTRO_HOLD_MS } from '../trainer/useTrainer'
import { DrillPage } from './DrillPage'

const STATS: DrillStats = {
  critical: { correct: 0, shown: 0 }, calm: { correct: 0, shown: 0 }, recent: 100, show_s: 5,
  rating: 1500, critical_min_error: 0.4, calm_max_error: 0.25,
}
const POSITION: DrillPosition = {
  drill_id: 4,
  prev_fen: 'rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2',
  fen: 'rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2',
  opp_prev_uci: 'g1f3', move_number: 2, side: 'b', tc_class: 'blitz', show_s: 5,
}
const RESULT: DrillResult = {
  drill_id: 4, correct: true, critical: true, error_rate: 0.62, rating: 1500, category: 'only-move',
  lines: [
    { uci: 'b8c6', san: 'Nc6', cp: -20, mate: null, win_pct: 48, acceptable: true },
    { uci: 'f7f6', san: 'f6', cp: -150, mate: null, win_pct: 36, acceptable: false },
  ],
  stats: { ...STATS, critical: { correct: 3, shown: 4 }, calm: { correct: 1, shown: 2 } },
}

let answers: unknown[]
let offline: boolean
beforeEach(() => {
  vi.useFakeTimers()
  answers = []
  offline = false
  vi.stubGlobal('fetch', async (path: string, init: RequestInit) => {
    if (path === '/api/criticality/answers') {
      answers.push(JSON.parse(init.body as string))
      if (offline) throw new TypeError('network')
    }
    const body =
      path === '/api/criticality' ? STATS : path === '/api/criticality/next' ? POSITION : RESULT
    return new Response(JSON.stringify(body))
  })
})
afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.unstubAllGlobals()
})
const wait = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms))
const button = (name: RegExp | string) => screen.getByRole<HTMLButtonElement>('button', { name })
const pieces = () => document.querySelectorAll('[data-piece]').length
async function look() {
  render(<DrillPage onBack={() => {}} />)
  await wait(0)
  fireEvent.click(button('Start'))
  await wait(0)
  expect(button(/Slow down/).disabled).toBe(true) // the opponent has not moved yet
  await wait(INTRO_HOLD_MS)
  await wait(ANIMATION_MS)
}

test('the board is hidden after a few seconds, and the answer explains', async () => {
  await look()
  await wait(4900)
  expect(pieces()).toBe(32)
  await wait(200)
  expect(pieces()).toBe(0)
  await wait(900)
  fireEvent.click(button(/Slow down/))
  await wait(0)
  expect(answers).toEqual([{ drill_id: 4, critical: true, time_ms: 6000 }])
  expect(pieces()).toBe(32)
  const text = document.querySelector('.result')?.textContent
  expect(text).toContain('Right: slow down here')
  expect(text).toContain('About 62% of players rated 1500 do not find a good move')
  expect(text).toContain('Good moves: Nc6')
  expect(text).toContain('3 of 4 (75%)')
})

test('the arrow keys answer, once', async () => {
  await look()
  fireEvent.keyDown(window, { key: 'ArrowLeft' })
  fireEvent.keyDown(window, { key: 'ArrowRight' })
  await wait(0)
  expect(answers).toEqual([{ drill_id: 4, critical: false, time_ms: 0 }])
})

test('an answer that could not be sent is kept', async () => {
  await look()
  offline = true
  fireEvent.click(button(/Move fast/))
  await wait(0)
  expect(screen.getByRole('alert')).toBeTruthy()
  offline = false
  fireEvent.click(button('Try again'))
  await wait(0)
  expect(answers).toHaveLength(2)
  expect(answers[1]).toEqual(answers[0])
  expect(document.querySelector('.result')).toBeTruthy()
})
