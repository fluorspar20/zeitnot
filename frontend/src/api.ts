/** Client for the backend API. The types mirror backend/src/zeitnot/api/schemas.py. */

export interface Settings {
  rating: number
  target_offset: number
  target_rating: number
  default_class: string
  strictness: 'median' | 'strict'
  category_mix: Record<string, number>
  continue_after_budget: boolean
  limits: {
    rating_min: number
    rating_max: number
    target_offset_max: number
    target_min: number
    target_max: number
    classes: string[]
    categories: string[]
  }
}

/** What the user can change. */
export type SettingsInput = Omit<Settings, 'target_rating' | 'limits'>

export interface ServedPosition {
  serving_id: number
  fen: string
  prev_fen: string
  opp_prev_uci: string
  move_number: number
  side: 'w' | 'b'
  tc_class: string
  target_rating: number
  strictness: 'median' | 'strict'
  budget_s: number
  grace_s: number
  continue_after_budget: boolean
}

export interface Answer {
  serving_id: number
  move_uci: string | null
  time_ms: number
}

export interface Line {
  uci: string
  san: string
  cp: number | null
  mate: number | null
  win_pct: number
  acceptable: boolean
}

export interface HumanMove {
  uci: string
  san: string
  share: number
  acceptable: boolean | null
}

export interface ClassBudget {
  budget_s: number
  within: boolean
  solve_rate: number
  sparse: boolean
}

/** What is shown after an answer, wherever the position came from. */
export interface Result {
  attempt_id: number
  verdict: 'best' | 'acceptable' | 'inaccurate' | 'no-move'
  move_uci: string | null
  move_san: string | null
  played_win_pct: number | null
  loss_win_pct: number | null
  acceptable: boolean
  is_best: boolean
  graded_by: 'lines' | 'engine' | null
  time_ms: number
  tc_class: string
  target_rating: number
  within_budget: boolean
  budgets: Record<string, ClassBudget>
  category: string
  phase: string
  lines: Line[]
}

export interface AttemptResult extends Result {
  human_moves: HumanMove[]
  source_url: string
  source_rating: number
  source_tc_class: string
}

/** Scores from White's point of view. */
export interface AnalysisLine {
  uci: string
  san: string
  cp: number | null
  mate: number | null
  white_win_pct: number
  continuation: string[]
}

export interface AnalysisResult {
  level: number
  final: boolean
  depth: number
  lines: AnalysisLine[]
}

export interface ImportState {
  username: string
  status: 'running' | 'done' | 'failed'
  message: string | null
  checked: number
  added: number
  skipped: Record<string, number>
}

export interface ImportedGame {
  id: number
  url: string
  played_at: string
  base_s: number
  increment_s: number
  tc_class: string
  rated: boolean
  side: 'w' | 'b'
  rating: number
  opponent: string
  opponent_rating: number
  outcome: 'win' | 'loss' | 'draw'
  ending: string
  moves: number
  clock_left_s: number
  longest_think_s: number
  longest_think_move: number
  status: 'pending' | 'done' | 'failed'
  weak_moves: number | null
}

export interface MyGames {
  accounts: { id: number; site: string; username: string }[]
  last_import: ImportState | null
  max_games: number
  total: number
  pending: number
  engine_available: boolean
  games: ImportedGame[]
}

export interface MoveReview {
  category: string
  critical: boolean
  typical_s: number
  weak: boolean
  verdict: 'time-trouble' | 'rushed' | 'long-think' | null
  best_win_pct: number
  played_win_pct: number
  loss_win_pct: number
  lines: Line[]
  can_practice: boolean
  mistake_id: number | null
}

export interface ReviewMove {
  ply: number
  uci: string
  san: string
  fen: string
  think_s: number
  clock_s: number
  review: MoveReview | null
}

export interface GameReview {
  game: ImportedGame
  rating: number
  long_think_factor: number
  low_clock_s: number
  moves: ReviewMove[]
  end_fen: string
  summary: {
    think_s: number
    critical: number
    critical_good: number
    critical_think_s: number
    rushed: number
    rushed_loss: number
    long_thinks: number
    long_extra_s: number
    low_clock_moves: number
    low_clock_loss: number
  } | null
}

export interface MistakeQueue {
  due: number
  new: number
  new_waiting: number
  total: number
  next_due_at: string | null
  min_loss: number
  new_per_day: number
}

export interface MistakeResult extends Result {
  mistake_id: number
  next_in_days: number
  game: {
    url: string
    opponent: string
    played_at: string
    move_uci: string
    move_san: string
    think_s: number
    loss_win_pct: number
  }
  queue: MistakeQueue
}

export interface DrillPosition {
  drill_id: number
  fen: string
  prev_fen: string
  opp_prev_uci: string
  move_number: number
  side: 'w' | 'b'
  tc_class: string
  show_s: number
}

export interface DrillAnswer {
  drill_id: number
  critical: boolean
  time_ms: number
}

export interface HitRate {
  correct: number
  shown: number
}

export interface DrillStats {
  critical: HitRate
  calm: HitRate
  recent: number
  show_s: number
  rating: number
  critical_min_error: number
  calm_max_error: number
}

export interface DrillResult {
  drill_id: number
  correct: boolean
  critical: boolean
  error_rate: number
  rating: number
  category: string
  lines: Line[]
  stats: DrillStats
}

/** Measured from attempts; the true rating lies in low..high about 4 times out of 5. */
export interface MeasuredRating {
  rating: number
  low: number
  high: number
  attempts: number
}

/** Time needed for a good move, relative to players at the user's rating. */
export interface MeasuredPace {
  attempts: number
  needed: number
  ratio: number | null
  low: number | null
  high: number | null
}

export interface Level {
  entered_rating: number
  accuracy: MeasuredRating | null
  pace: Record<string, MeasuredPace>
  placement: { size: number; done: number; completed: number }
}

const UNREACHABLE = 'Cannot reach the Zeitnot API. Is scripts/serve_api.py running?'

async function request<T>(
  method: string,
  path: string,
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  let response: Response
  try {
    response = await fetch(`/api${path}`, {
      method,
      ...(signal && { signal }),
      ...(body !== undefined && {
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      }),
    })
  } catch {
    throw new Error(UNREACHABLE)
  }
  if (response.status === 204) return undefined as T
  if (response.ok) return (await response.json()) as T
  // API errors carry a readable `detail`; the dev proxy answers with a bare 5xx when the
  // API is down.
  const error = (await response.json().catch(() => null)) as { detail?: unknown } | null
  if (typeof error?.detail === 'string') throw new Error(error.detail)
  throw new Error(response.status >= 500 ? UNREACHABLE : `Request failed (${response.status})`)
}

export const getSettings = () => request<Settings>('GET', '/settings')
export const saveSettings = (settings: SettingsInput) =>
  request<Settings>('PUT', '/settings', settings)
export const nextPosition = (tcClass: string) =>
  request<ServedPosition>('POST', '/positions/next', { tc_class: tcClass })
export const submitAttempt = (answer: Answer) =>
  request<AttemptResult>('POST', '/attempts', answer)
export const analyse = (fen: string, level: number, signal: AbortSignal) =>
  request<AnalysisResult>('POST', '/analysis', { fen, level }, signal)
export const getGames = () => request<MyGames>('GET', '/games')
export const importGames = (username: string) =>
  request<ImportState>('POST', '/games/import', { username })
export const getReview = (id: number) => request<GameReview>('GET', `/games/${id}/review`)
export const removeAccount = (id: number) => request<undefined>('DELETE', `/accounts/${id}`)
export const getMistakes = () => request<MistakeQueue>('GET', '/mistakes')
export const nextMistake = (extra: boolean) =>
  request<ServedPosition>('POST', '/mistakes/next', { extra })
export const submitMistake = (a: Answer) =>
  request<MistakeResult>('POST', '/mistakes/reviews', a)
export const addMistake = (gameId: number, ply: number) =>
  request<{ id: number }>('POST', '/mistakes', { game_id: gameId, ply })
export const removeMistake = (id: number) =>
  request<undefined>('DELETE', `/mistakes/${id}`)
export const getLevel = () => request<Level>('GET', '/level')
export const nextPlacement = () => request<ServedPosition>('POST', '/placement/next')
export const getDrillStats = () => request<DrillStats>('GET', '/criticality')
export const nextDrill = () => request<DrillPosition>('POST', '/criticality/next')
export const answerDrill = (a: DrillAnswer) =>
  request<DrillResult>('POST', '/criticality/answers', a)
