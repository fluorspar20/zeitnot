import { useCallback, useEffect, useRef, useState } from 'react'
import type { Answer, Result, ServedPosition } from '../api'

/** The position before the opponent's move is shown this long, then the move is animated. */
export const INTRO_HOLD_MS = 700
export const ANIMATION_MS = 300

export type TrainerState<R extends Result = Result> =
  | { phase: 'idle' }
  | { phase: 'loading' }
  | { phase: 'intro'; position: ServedPosition; opponentMoved: boolean }
  | { phase: 'thinking'; position: ServedPosition; startedAt: number }
  | { phase: 'submitting'; position: ServedPosition; answer: Answer }
  | { phase: 'result'; position: ServedPosition; result: R }
  | { phase: 'error'; message: string; unsent?: { position: ServedPosition; answer: Answer } }

const messageOf = (e: unknown) => (e instanceof Error ? e.message : String(e))

/**
 * One attempt after another: load -> replay the opponent's move -> think -> submit -> result.
 *
 * The clock starts only when the opponent's move has finished moving, and is read from
 * performance.now(), which is monotonic and unaffected by rendering delays.
 *
 * `submit` must be the same function on every render.
 */
export function useTrainer<R extends Result>(submit: (answer: Answer) => Promise<R>) {
  const [state, setState] = useState<TrainerState<R>>({ phase: 'idle' })
  // A move and the end of the budget can both arrive before the next render; only the
  // first one counts.
  const answered = useRef(false)

  const next = useCallback(async (load: () => Promise<ServedPosition>) => {
    setState({ phase: 'loading' })
    try {
      const position = await load()
      answered.current = false
      setState({ phase: 'intro', position, opponentMoved: false })
    } catch (e) {
      setState({ phase: 'error', message: messageOf(e) })
    }
  }, [])

  const send = useCallback(async (position: ServedPosition, answer: Answer) => {
    setState({ phase: 'submitting', position, answer })
    try {
      setState({ phase: 'result', position, result: await submit(answer) })
    } catch (e) {
      // Keep the answer: resending it is safe, the server stores one attempt per serving.
      setState({ phase: 'error', message: messageOf(e), unsent: { position, answer } })
    }
  }, [submit])

  /** Answer with a move, or with null for "no move". */
  const answer = useCallback(
    (moveUci: string | null) => {
      if (state.phase !== 'thinking' || answered.current) return
      answered.current = true
      const { position, startedAt } = state
      void send(position, {
        serving_id: position.serving_id,
        move_uci: moveUci,
        time_ms: Math.round(performance.now() - startedAt),
      })
    },
    [state, send],
  )

  const resend = useCallback(() => {
    if (state.phase === 'error' && state.unsent) {
      void send(state.unsent.position, state.unsent.answer)
    }
  }, [state, send])

  useEffect(() => {
    if (state.phase !== 'intro') return
    const { position, opponentMoved } = state
    const timer = opponentMoved
      ? setTimeout(
          () => setState({ phase: 'thinking', position, startedAt: performance.now() }),
          ANIMATION_MS,
        )
      : setTimeout(
          () => setState({ phase: 'intro', position, opponentMoved: true }),
          INTRO_HOLD_MS,
        )
    return () => clearTimeout(timer)
  }, [state])

  useEffect(() => {
    if (state.phase !== 'thinking' || state.position.continue_after_budget) return
    const { budget_s, grace_s } = state.position
    const end = state.startedAt + (budget_s + grace_s) * 1000
    const timer = setTimeout(() => answer(null), end - performance.now())
    return () => clearTimeout(timer)
  }, [state, answer])

  return { state, next, answer, resend }
}

export type TrainerControls<R extends Result> = ReturnType<typeof useTrainer<R>>
