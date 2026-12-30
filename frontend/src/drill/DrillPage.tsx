import { useCallback, useEffect, useRef, useState } from 'react'
import { Analysis } from '../analysis/Analysis'
import {
  type DrillAnswer,
  type DrillPosition,
  type DrillResult,
  type DrillStats,
  answerDrill,
  getDrillStats,
  nextDrill,
} from '../api'
import { categoryLabel } from '../labels'
import { Board } from '../trainer/Board'
import { ANIMATION_MS, INTRO_HOLD_MS } from '../trainer/useTrainer'

type State =
  | { phase: 'idle' }
  | { phase: 'loading' }
  | { phase: 'intro'; position: DrillPosition; opponentMoved: boolean }
  | { phase: 'deciding'; position: DrillPosition; startedAt: number; hidden: boolean }
  | { phase: 'submitting'; position: DrillPosition }
  | { phase: 'result'; position: DrillPosition; result: DrillResult }
  | { phase: 'error'; message: string; unsent?: { position: DrillPosition; answer: DrillAnswer } }

const messageOf = (e: unknown) => (e instanceof Error ? e.message : String(e))
const percent = (x: number) => `${Math.round(100 * x)}%`

function HitRates({ stats }: { stats: DrillStats }) {
  const rows = [
    ['Slow down', stats.critical],
    ['Move fast', stats.calm],
  ] as const
  if (rows.every(([, r]) => r.shown === 0)) return null
  return (
    <>
      <h3>Your latest answers</h3>
      <table>
        <thead>
          <tr>
            <th>Right answer</th>
            <th>You got</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, r]) => (
            <tr key={name}>
              <td>{name}</td>
              <td>
                {r.shown === 0 ? 'none yet' : `${r.correct} of ${r.shown} (${percent(r.correct / r.shown)})`}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  )
}

export function DrillPage({ onBack }: { onBack: () => void }) {
  const [state, setState] = useState<State>({ phase: 'idle' })
  const [stats, setStats] = useState<DrillStats | null>(null)
  const [analysed, setAnalysed] = useState(false)
  // Two key presses can arrive before the next render; only the first one counts.
  const answered = useRef(false)

  useEffect(() => {
    let stale = false
    getDrillStats().then(
      (s) => !stale && setStats(s),
      (e: unknown) => !stale && setState({ phase: 'error', message: messageOf(e) }),
    )
    return () => {
      stale = true
    }
  }, [])

  const next = async () => {
    setAnalysed(false)
    setState({ phase: 'loading' })
    try {
      const position = await nextDrill()
      answered.current = false
      setState({ phase: 'intro', position, opponentMoved: false })
    } catch (e) {
      setState({ phase: 'error', message: messageOf(e) })
    }
  }

  const send = useCallback(async (position: DrillPosition, answer: DrillAnswer) => {
    setState({ phase: 'submitting', position })
    try {
      const result = await answerDrill(answer)
      setStats(result.stats)
      setState({ phase: 'result', position, result })
    } catch (e) {
      setState({ phase: 'error', message: messageOf(e), unsent: { position, answer } })
    }
  }, [])

  const decide = useCallback(
    (critical: boolean) => {
      if (state.phase !== 'deciding' || answered.current) return
      answered.current = true
      const { position, startedAt } = state
      const time_ms = Math.round(performance.now() - startedAt)
      void send(position, { drill_id: position.drill_id, critical, time_ms })
    },
    [state, send],
  )

  useEffect(() => {
    let timer: ReturnType<typeof setTimeout> | undefined
    if (state.phase === 'intro') {
      const { position, opponentMoved } = state
      timer = opponentMoved
        ? setTimeout(
            () =>
              setState({ phase: 'deciding', position, startedAt: performance.now(), hidden: false }),
            ANIMATION_MS,
          )
        : setTimeout(() => setState({ ...state, opponentMoved: true }), INTRO_HOLD_MS)
    } else if (state.phase === 'deciding' && !state.hidden) {
      const end = state.startedAt + state.position.show_s * 1000
      timer = setTimeout(() => setState({ ...state, hidden: true }), end - performance.now())
    }
    return () => clearTimeout(timer)
  }, [state])

  useEffect(() => {
    if (state.phase !== 'deciding') return
    const onKey = (e: KeyboardEvent) => {
      if (e.repeat || e.altKey || e.ctrlKey || e.metaKey) return
      if (e.key === 'ArrowLeft') decide(false)
      else if (e.key === 'ArrowRight') decide(true)
      else return
      e.preventDefault()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [state.phase, decide])

  const position =
    'position' in state ? state.position : state.phase === 'error' ? state.unsent?.position : null
  // Hidden once the time to look is up, and while the answer is on its way.
  const visible =
    state.phase === 'intro' || state.phase === 'result' || (state.phase === 'deciding' && !state.hidden)
  const opponentMoved = state.phase !== 'intro' || state.opponentMoved
  const result = state.phase === 'result' ? state.result : null
  const best = result?.lines[0]

  return (
    <main className="drill">
      <header>
        <h1>Think or move?</h1>
        <button type="button" className="quiet push" onClick={onBack}>
          Back to the Trainer
        </button>
      </header>
      <div className="layout">
        {analysed && result && position ? (
          <Analysis
            root={{
              fen: position.fen,
              side: position.side,
              moveNumber: position.move_number,
              lastMove: position.opp_prev_uci,
              lines: result.lines,
            }}
            bottom={position.side}
            played={null}
            backLabel="Back to the answer"
            onBack={() => setAnalysed(false)}
            nextLabel="Next position"
            onNext={() => void next()}
          />
        ) : (
          <>
            <div className="play">
              {position && visible ? (
                <Board
                  key={position.drill_id}
                  fen={opponentMoved ? position.fen : position.prev_fen}
                  side={position.side}
                  lastMove={opponentMoved ? position.opp_prev_uci : null}
                  arrows={
                    best
                      ? [
                          {
                            startSquare: best.uci.slice(0, 2),
                            endSquare: best.uci.slice(2, 4),
                            color: '#2e8b57',
                          },
                        ]
                      : []
                  }
                  canMove={false}
                  onMove={() => {}}
                />
              ) : (
                <div className="board empty" />
              )}
            </div>

            <aside>
              {state.phase === 'idle' && (
                <>
                  <p>
                    You see a position from a real game for {stats?.show_s ?? 'a few'} seconds. Does
                    it deserve time, or would you play a sensible move quickly? You do not have to
                    find the move.
                  </p>
                  <button
                    type="button"
                    className="primary"
                    disabled={!stats}
                    onClick={() => void next()}
                  >
                    Start
                  </button>
                  {stats && (
                    <>
                      <p className="note">
                        <strong>Slow down:</strong> only one or two moves are good, and at least{' '}
                        {percent(stats.critical_min_error)} of players at your rating (
                        {stats.rating}, Lichess scale) miss them. <strong>Move fast:</strong> a calm
                        position in which at most {percent(stats.calm_max_error)} go wrong. Unclear
                        cases are left out. Both come up equally often here; in real games most
                        positions are calm.
                      </p>
                      <HitRates stats={stats} />
                    </>
                  )}
                </>
              )}
              {(state.phase === 'loading' || state.phase === 'submitting') && (
                <p className="note">Loading…</p>
              )}
              {(state.phase === 'intro' || state.phase === 'deciding') && (
                <>
                  <h2>{state.position.side === 'w' ? 'White' : 'Black'} to move</h2>
                  <p>Does this position deserve time?</p>
                  <div className="actions">
                    <button
                      type="button"
                      disabled={state.phase !== 'deciding'}
                      onClick={() => decide(false)}
                    >
                      ← Move fast
                    </button>
                    <button
                      type="button"
                      disabled={state.phase !== 'deciding'}
                      onClick={() => decide(true)}
                    >
                      Slow down →
                    </button>
                  </div>
                  <p className="note">
                    {state.phase === 'deciding' && state.hidden
                      ? 'Time to look is up. What was your impression?'
                      : 'The arrow keys work too.'}
                  </p>
                </>
              )}
              {result && (
                <section className="result" aria-live="polite">
                  <h2 className={result.correct ? 'good' : 'bad'}>
                    {result.correct ? 'Right' : 'Wrong'}:{' '}
                    {result.critical ? 'slow down here' : 'move fast here'}
                  </h2>
                  <p>
                    About {percent(result.error_rate)} of players rated {result.rating} do not find
                    a good move in this position.
                  </p>
                  <p>{categoryLabel(result.category).join(': ')}.</p>
                  {best && (
                    <p>
                      {result.critical ? 'Good moves' : 'Good moves include'}:{' '}
                      <strong>
                        {result.lines
                          .filter((l) => l.acceptable)
                          .map((l) => l.san)
                          .join(', ')}
                      </strong>
                    </p>
                  )}
                  <div className="actions">
                    <button
                      type="button"
                      className="primary"
                      autoFocus
                      onClick={() => void next()}
                    >
                      Next position
                    </button>
                    <button type="button" onClick={() => setAnalysed(true)}>
                      Analyze
                    </button>
                  </div>
                  <HitRates stats={result.stats} />
                </section>
              )}
              {state.phase === 'error' && (
                <>
                  <p className="error" role="alert">
                    {state.message}
                  </p>
                  <button
                    type="button"
                    className="primary"
                    onClick={() =>
                      void (state.unsent
                        ? send(state.unsent.position, state.unsent.answer)
                        : next())
                    }
                  >
                    Try again
                  </button>
                </>
              )}
            </aside>
          </>
        )}
      </div>
    </main>
  )
}
