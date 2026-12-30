import type { ImportedGame, MoveReview } from '../api'

/** "4:05", or "0:07.3" when there is under 20 seconds and tenths matter. */
export function clockText(seconds: number): string {
  // Round first: 59.97 s must become 1:00, not 0:60.
  const s = seconds < 20 ? Math.round(seconds * 10) / 10 : Math.round(seconds)
  const rest = s % 60
  const text = s < 20 ? rest.toFixed(1) : String(rest)
  return `${Math.floor(s / 60)}:${rest < 10 ? '0' : ''}${text}`
}

export const timeControl = (g: ImportedGame) =>
  `${g.base_s % 60 === 0 ? g.base_s / 60 : (g.base_s / 60).toFixed(1)}+${g.increment_s}`

const ENDINGS: Record<string, string> = {
  timeout: 'on time',
  resigned: 'by resignation',
  checkmated: 'by checkmate',
  abandoned: 'abandoned',
  agreed: 'by agreement',
  repetition: 'by repetition',
  stalemate: 'by stalemate',
  insufficient: 'not enough material',
  '50move': 'fifty-move rule',
  timevsinsufficient: 'time ran out, not enough material',
}
export const endingText = (g: ImportedGame) => ENDINGS[g.ending] ?? g.ending

export const OUTCOMES = {
  win: ['Won', 'good'],
  loss: ['Lost', 'bad'],
  draw: ['Drew', ''],
} as const

/** What stood out about a move: symbol, name and which of the two chart colors it gets. */
export interface Mark {
  symbol: string
  name: string
  tone: 'points' | 'clock'
}
export function markOf(r: MoveReview | null): Mark | null {
  if (r?.verdict === 'rushed') return { symbol: '!', name: 'Rushed', tone: 'points' }
  if (r?.verdict === 'time-trouble') return { symbol: '×', name: 'Time trouble', tone: 'points' }
  if (r?.verdict === 'long-think') return { symbol: '…', name: 'Long think', tone: 'clock' }
  return null
}
