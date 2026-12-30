import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import type { ImportState, ImportedGame, MyGames } from '../api'
import { GamesPage, POLL_MS } from './GamesPage'
import { clockText } from './text'

const GAME: ImportedGame = {
  id: 1, url: 'https://www.chess.com/game/live/1', played_at: '2026-12-01T03:46:38Z',
  base_s: 180, increment_s: 2, tc_class: 'blitz', rated: true, side: 'w', rating: 1010,
  opponent: 'Ben', opponent_rating: 1020, outcome: 'loss', ending: 'timeout', moves: 31,
  clock_left_s: 0.4, longest_think_s: 42.2, longest_think_move: 17, status: 'pending',
  weak_moves: null,
}
const JOB: ImportState = {
  username: 'anna', status: 'done', message: null, checked: 3, added: 1, skipped: {},
}
const EMPTY: MyGames = {
  accounts: [], last_import: null, max_games: 100, total: 0, pending: 0, engine_available: true,
  games: [],
}
const WAITING: MyGames = {
  ...EMPTY, accounts: [{ id: 4, site: 'chess.com', username: 'anna' }], last_import: JOB,
  total: 1, pending: 1, games: [GAME],
}

let state: MyGames | 'offline'
let sent: string[]
beforeEach(() => {
  vi.useFakeTimers()
  state = EMPTY
  sent = []
  vi.stubGlobal('fetch', async (path: string, init: RequestInit) => {
    sent.push(`${init.method} ${path}${init.body ? ` ${init.body as string}` : ''}`)
    if (state === 'offline') throw new TypeError('network')
    if (init.method === 'DELETE') return new Response(null, { status: 204 })
    return new Response(JSON.stringify(init.method === 'POST' ? JOB : state))
  })
})
afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.unstubAllGlobals()
})
const wait = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms))
const open = async () => {
  render(<GamesPage onBack={() => {}} onReview={() => {}} />)
  await wait(0)
}
const button = (name: string) => screen.getByRole<HTMLButtonElement>('button', { name })
const cells = () => [...document.querySelectorAll('tbody td')].slice(1).map((c) => c.textContent)

test('a username starts an import, and progress is followed until all is done', async () => {
  await open()
  expect(button('Import games').disabled).toBe(true)
  fireEvent.change(screen.getByLabelText('Chess.com username'), { target: { value: ' Anna ' } })
  state = {
    ...EMPTY,
    last_import: { ...JOB, status: 'running', added: 0, skipped: { time_control: 2 } },
  }
  fireEvent.click(button('Import games'))
  await wait(0)
  expect(sent[1]).toBe('POST /api/games/import {"username":"Anna"}')
  expect(button('Importing…').disabled).toBe(true)
  expect(screen.getByRole('status').textContent).toContain('2 not blitz or rapid')

  state = WAITING
  await wait(POLL_MS)
  expect(cells()).toEqual([
    '3+2 Blitz', 'Ben (1020)', 'Lost on time', '0:00.4', '0:42 (move 17)', 'waiting', 'Review',
  ])
  state = { ...WAITING, pending: 0, games: [{ ...GAME, status: 'done', weak_moves: 4 }] }
  await wait(POLL_MS)
  expect(cells().at(-2)).toBe('4 of 31')
  const asked = sent.length
  await wait(10 * POLL_MS)
  expect(sent).toHaveLength(asked)
})

test('polling survives a failed request', async () => {
  state = WAITING
  await open()
  state = 'offline'
  await wait(POLL_MS)
  expect(screen.getByRole('alert').textContent).toContain('Cannot reach')
  expect(cells()).toHaveLength(7)
  await wait(POLL_MS)
  state = { ...WAITING, pending: 0 }
  await wait(2 * POLL_MS)
  expect(screen.queryByRole('alert')).toBeNull()
})

test('a failed import says why', async () => {
  state = { ...EMPTY, last_import: { ...JOB, status: 'failed', message: 'No such player' } }
  await open()
  expect(screen.getByRole('alert').textContent).toContain('No such player')
})

test('removing a player asks first', async () => {
  state = { ...WAITING, pending: 0 }
  await open()
  const confirm = vi.fn(() => false)
  vi.stubGlobal('confirm', confirm)
  fireEvent.click(button('Remove'))
  await wait(0)
  expect(sent.some((s) => s.startsWith('DELETE'))).toBe(false)
  confirm.mockReturnValue(true)
  state = EMPTY
  fireEvent.click(button('Remove'))
  await wait(0)
  expect(sent).toContain('DELETE /api/accounts/4')
  expect(document.querySelector('table')).toBeNull()
})

test('clock texts', () => {
  expect([0.4, 7.25, 19.97, 42.2, 59.97, 65, 600].map(clockText)).toEqual([
    '0:00.4', '0:07.3', '0:20', '0:42', '1:00', '1:05', '10:00',
  ])
})
