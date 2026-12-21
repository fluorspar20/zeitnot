import { Chess } from 'chess.js'
import { useEffect, useState } from 'react'
import type { Arrow } from 'react-chessboard'
import { type AttemptResult, type Settings, getSettings } from '../api'
import { Board } from './Board'
import { BudgetTimer } from './BudgetTimer'
import { ResultPanel, className } from './ResultPanel'
import { type TrainerState, useTrainer } from './useTrainer'

const BEST_ARROW = '#2e8b57'
const PLAYED_ARROW = '#d9822b'
const MISTAKE_ARROW = '#c0392b'

function resultArrows(r: AttemptResult): Arrow[] {
  const arrow = (uci: string, color: string) => ({
    startSquare: uci.slice(0, 2),
    endSquare: uci.slice(2, 4),
    color,
  })
  const best = r.lines[0]
  const arrows = best ? [arrow(best.uci, BEST_ARROW)] : []
  if (r.move_uci && !r.is_best) {
    arrows.push(arrow(r.move_uci, r.acceptable ? PLAYED_ARROW : MISTAKE_ARROW))
  }
  return arrows
}

/** The position to draw: before the opponent's move, the task itself, or after your move. */
function shownFen(state: TrainerState): string | null {
  switch (state.phase) {
    case 'intro':
      return state.opponentMoved ? state.position.fen : state.position.prev_fen
    case 'thinking':
    case 'result':
      return state.position.fen
    case 'submitting': {
      const board = new Chess(state.position.fen)
      if (state.answer.move_uci) board.move(state.answer.move_uci)
      return board.fen()
    }
    case 'error':
      return state.unsent?.position.fen ?? null
    default:
      return null
  }
}

export function Trainer() {
  const [settings, setSettings] = useState<Settings | null>(null)
  const [settingsError, setSettingsError] = useState<string | null>(null)
  const [chosenClass, setChosenClass] = useState<string | null>(null)
  const { state, next, answer, resend } = useTrainer()

  useEffect(() => {
    let stale = false
    getSettings().then(
      (s) => !stale && setSettings(s),
      (e: unknown) => !stale && setSettingsError(e instanceof Error ? e.message : String(e)),
    )
    return () => {
      stale = true
    }
  }, [])

  if (settingsError) return <p className="error">{settingsError}</p>
  if (!settings) return <p className="note">Loading…</p>

  const tcClass = chosenClass ?? settings.default_class
  const position =
    'position' in state ? state.position : state.phase === 'error' ? state.unsent?.position : null
  const fen = shownFen(state)
  const between = state.phase === 'idle' || state.phase === 'result' || state.phase === 'error'
  const opponentMoved = state.phase !== 'intro' || state.opponentMoved
  const finalMs =
    state.phase === 'result'
      ? state.result.time_ms
      : state.phase === 'submitting'
        ? state.answer.time_ms
        : state.phase === 'error'
          ? (state.unsent?.answer.time_ms ?? null)
          : null

  return (
    <main>
      <header>
        <h1>Zeitnot</h1>
        <fieldset disabled={!between}>
          <legend>Time control</legend>
          {settings.limits.classes.map((c) => (
            <label key={c}>
              <input
                type="radio"
                name="tc-class"
                checked={c === tcClass}
                onChange={() => setChosenClass(c)}
              />
              {className(c)}
            </label>
          ))}
        </fieldset>
        <span className="note" title="All ratings follow the Lichess scale">
          Target {settings.target_rating} (Lichess rating)
        </span>
      </header>

      <div className="layout">
        <div className="play">
          {position && fen ? (
            <>
              <BudgetTimer
                budgetS={position.budget_s}
                startedAt={state.phase === 'thinking' ? state.startedAt : null}
                finalMs={finalMs}
              />
              {/* A new key per position: the board starts fresh instead of animating every piece. */}
              <Board
                key={position.serving_id}
                fen={fen}
                side={position.side}
                lastMove={opponentMoved ? position.opp_prev_uci : null}
                arrows={state.phase === 'result' ? resultArrows(state.result) : []}
                canMove={state.phase === 'thinking'}
                onMove={answer}
              />
            </>
          ) : (
            <div className="board empty" />
          )}
        </div>

        <aside>
          {state.phase === 'idle' && (
            <>
              <p>
                You get a position from a real game and a time budget: how long a{' '}
                {settings.target_rating}-rated player needs to find a good move there. Your
                opponent’s last move is played first, then the clock starts.
              </p>
              <button type="button" className="primary" onClick={() => void next(tcClass)}>
                Start
              </button>
            </>
          )}
          {state.phase === 'loading' && <p className="note">Loading…</p>}
          {position && (state.phase === 'intro' || state.phase === 'thinking') && (
            <>
              <h2>{position.side === 'w' ? 'White' : 'Black'} to move</h2>
              <p className="note">
                {className(position.tc_class)} game, move {position.move_number}
              </p>
              <button
                type="button"
                className="quiet"
                disabled={state.phase !== 'thinking'}
                onClick={() => answer(null)}
              >
                Give up and show the answer
              </button>
            </>
          )}
          {state.phase === 'submitting' && <p className="note">Checking your move…</p>}
          {state.phase === 'result' && (
            <ResultPanel result={state.result} onNext={() => void next(tcClass)} />
          )}
          {state.phase === 'error' && (
            <>
              <p className="error" role="alert">
                {state.message}
              </p>
              <button
                type="button"
                className="primary"
                onClick={() => (state.unsent ? resend() : void next(tcClass))}
              >
                Try again
              </button>
              {state.unsent && (
                <button type="button" className="quiet" onClick={() => void next(tcClass)}>
                  Skip this position
                </button>
              )}
            </>
          )}
        </aside>
      </div>
    </main>
  )
}
