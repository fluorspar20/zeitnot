import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import type { Settings } from '../api'
import { App } from '../App'
import { soundsOn } from '../sounds'

const SETTINGS: Settings = {
  rating: 1500, target_offset: 300, target_rating: 1800, default_class: 'blitz',
  strictness: 'median', category_mix: { quiet: 1, tactical: 1 }, continue_after_budget: true,
  limits: {
    rating_min: 400, rating_max: 3500, target_offset_max: 1000, target_min: 400, target_max: 3000,
    classes: ['blitz', 'rapid'], categories: ['quiet', 'tactical'],
  },
}

let puts: unknown[]
let fail: string | null

beforeEach(async () => {
  puts = []
  fail = null
  localStorage.clear()
  vi.stubGlobal('fetch', async (_: string, init: RequestInit) => {
    if (init.method !== 'PUT') return Response.json(SETTINGS)
    if (fail) return Response.json({ detail: fail }, { status: 422 })
    const body = JSON.parse(init.body as string) as Settings
    puts.push(body)
    return Response.json({
      ...SETTINGS, ...body, target_rating: body.rating + body.target_offset,
    })
  })
  render(<App />)
  fireEvent.click(await screen.findByRole('button', { name: 'Settings' }))
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

const type = (label: string, value: string) =>
  fireEvent.change(screen.getByLabelText(new RegExp(`^${label}`)), { target: { value } })
const save = () => screen.getByRole<HTMLButtonElement>('button', { name: 'Save' })

test('saves every setting and applies it in the Trainer', async () => {
  type('Your rating', '2200')
  type('Aim higher by', '200')
  expect(screen.getByText('Target: 2400')).toBeTruthy()
  fireEvent.click(screen.getByLabelText('Rapid'))
  fireEvent.click(screen.getByLabelText('Strict'))
  fireEvent.click(screen.getByLabelText(/keep thinking/))
  type('Tactical', '3')
  expect(screen.getByText('75%')).toBeTruthy()
  fireEvent.click(save())
  await screen.findByText(/Target 2400/)
  expect(puts).toEqual([
    {
      rating: 2200, target_offset: 200, default_class: 'rapid', strictness: 'strict',
      category_mix: { quiet: 1, tactical: 3 }, continue_after_budget: false,
    },
  ])
  expect(screen.getByLabelText<HTMLInputElement>('Rapid').checked).toBe(true)
})

test.each(['', '399', '3501', '1500.5'])('rating %j cannot be saved', (value) => {
  type('Your rating', value)
  expect(screen.getByText(/Enter a rating from 400 to 3500/)).toBeTruthy()
  expect(save().disabled).toBe(true)
})

test('an empty mix cannot be saved', () => {
  type('Quiet', '0')
  type('Tactical', '0')
  expect(screen.getByText('Choose at least one type.')).toBeTruthy()
  expect(save().disabled).toBe(true)
})

test('explains when the target is capped', () => {
  type('Your rating', '2900')
  expect(screen.getByText('Target: 3000')).toBeTruthy()
  expect(screen.getByText(/limited to 400–3000/)).toBeTruthy()
})

test('sounds are on until switched off and saved', async () => {
  const box = screen.getByLabelText<HTMLInputElement>(/Play a sound/)
  expect(box.checked).toBe(true)
  fireEvent.click(box)
  expect(soundsOn()).toBe(true)
  fireEvent.click(save())
  await screen.findByText(/Target 1800/)
  expect(soundsOn()).toBe(false)
})

test('cancel changes nothing', async () => {
  type('Your rating', '2200')
  fireEvent.click(screen.getByLabelText(/Play a sound/))
  fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
  await screen.findByText(/Target 1800/)
  expect(puts).toEqual([])
  expect(soundsOn()).toBe(true)
})

test('a refused save keeps the form and shows why', async () => {
  fail = 'rating must be between 400 and 3500'
  type('Your rating', '2200')
  fireEvent.click(save())
  await waitFor(() => expect(screen.getByRole('alert').textContent).toBe(fail))
  expect(screen.getByLabelText<HTMLInputElement>('Your rating').value).toBe('2200')
})
