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

export interface AttemptResult {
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
