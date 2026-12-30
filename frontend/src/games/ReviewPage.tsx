import { useCallback, useEffect, useState } from 'react'
import type { Arrow } from 'react-chessboard'
import { Analysis } from '../analysis/Analysis'
import { formatScore } from '../analysis/useAnalysis'
import { type GameReview, type ReviewMove, addMistake, getReview, removeMistake } from '../api'
import { categoryLabel, className } from '../labels'
import { Board } from '../trainer/Board'
import { Timeline } from './Timeline'
import { OUTCOMES, clockText, endingText, markOf, timeControl } from './text'

const POLL_MS = 2000
const BEST_ARROW = '#2e8b57'
const PLAYED_ARROW = '#d9822b'

const label = (m: ReviewMove) => `${Math.ceil(m.ply / 2)}${m.ply % 2 ? '.' : '…'} ${m.san}`
const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`

const arrow = (uci: string, color: string): Arrow => ({
  startSquare: uci.slice(0, 2),
  endSquare: uci.slice(2, 4),
  color,
})

const withMistake = (d: GameReview, ply: number, id: number | null): GameReview => ({
  ...d,
  moves: d.moves.map((m) =>
    m.ply === ply && m.review ? { ...m, review: { ...m.review, mistake_id: id } } : m,
  ),
})

function SummaryText({ r }: { r: GameReview }) {
  const s = r.summary
  if (!s) {
    return (
      <p className="note" role="status">
        {r.game.status === 'failed'
          ? 'The engine could not analyse this game, so only the times are shown.'
          : 'The engine has not analysed this game yet. The times are already here; the rest follows.'}
      </p>
    )
  }
  const share = s.think_s > 0 ? Math.round((100 * s.critical_think_s) / s.think_s) : 0
  return (
    <ul className="findings">
      <li>
        {s.critical === 0
          ? 'No critical positions in this game.'
          : `${plural(s.critical, 'critical position')}: you found a good move in ${s.critical_good}, using ${share}% of your thinking time on them.`}
      </li>
      <li>
        {s.rushed === 0
          ? 'You rushed none of them.'
          : `${plural(s.rushed, 'rushed mistake')}: ${s.rushed_loss.toFixed(0)} points of winning chance lost.`}
      </li>
      <li>
        {s.long_thinks === 0
          ? 'No long thinks in calm positions.'
          : `${plural(s.long_thinks, 'long think')} in calm positions: ${clockText(s.long_extra_s)} more than typical.`}
      </li>
      {s.low_clock_moves > 0 && (
        <li>
          {plural(s.low_clock_moves, 'move')} with under {r.low_clock_s} seconds left:{' '}
          {s.low_clock_loss.toFixed(0)} points lost to weak ones.
        </li>
      )}
    </ul>
  )
}

function MoveDetails({ m, mine }: { m: ReviewMove; mine: boolean }) {
  const r = m.review
  const mark = markOf(r)
  const best = r?.lines[0]
  return (
    <>
      <h2>
        {label(m)} {mark && <span className={`mark ${mark.tone}`}>{mark.name}</span>}
      </h2>
      <p>
        {mine ? 'You' : 'Your opponent'} thought for {clockText(m.think_s)}
        {r && `; typical is ${clockText(r.typical_s)}`}. Clock after the move: {clockText(m.clock_s)}.
      </p>
      {r && best && (
        <p>
          {r.critical ? 'Critical: ' : ''}
          {r.category === 'forced'
            ? 'the only legal move.'
            : r.category === 'recapture'
              ? 'an obvious recapture.'
              : `${categoryLabel(r.category).join(': ')}.`}{' '}
          {best.uci === m.uci ? (
            'You played the best move.'
          ) : (
            <>
              Best was <strong>{best.san}</strong> ({formatScore(best.cp, best.mate)} for you);{' '}
              {r.weak
                ? `your move lost ${r.loss_win_pct.toFixed(0)} points of winning chance.`
                : 'your move was good too.'}
            </>
          )}
        </p>
      )}
    </>
  )
}

export function ReviewPage({ gameId, onBack }: { gameId: number; onBack: () => void }) {
  const [data, setData] = useState<GameReview | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [looks, setLooks] = useState(0)
  const [index, setIndex] = useState(0) // of the move about to be played; the last is the end
  const [analysing, setAnalysing] = useState(false)

  const more = data === null || data.game.status === 'pending'
  useEffect(() => {
    if (!more) return
    let stale = false
    const load = async () => {
      try {
        const r = await getReview(gameId)
        if (stale) return
        setData(r)
        setError(null)
      } catch (e) {
        if (!stale) setError(e instanceof Error ? e.message : String(e))
      }
      if (!stale) setLooks((n) => n + 1)
    }
    const timer = setTimeout(() => void load(), looks === 0 ? 0 : POLL_MS)
    return () => {
      stale = true
      clearTimeout(timer)
    }
  }, [gameId, looks, more])

  const toggle = async (m: ReviewMove) => {
    const id = m.review?.mistake_id ?? null
    try {
      const now = id === null ? (await addMistake(gameId, m.ply)).id : null
      if (id !== null) await removeMistake(id)
      setData((d) => d && withMistake(d, m.ply, now))
      setError(null)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  const last = data?.moves.length ?? 0
  const go = useCallback((to: number) => setIndex(Math.max(0, Math.min(last, to))), [last])
  useEffect(() => {
    if (analysing) return // the analysis board has its own keys
    const onKey = (e: KeyboardEvent) => {
      if (e.altKey || e.ctrlKey || e.metaKey) return
      if (e.key === 'ArrowLeft') go(index - 1)
      else if (e.key === 'ArrowRight') go(index + 1)
      else if (e.key === 'Home') go(0)
      else if (e.key === 'End') go(last)
      else return
      e.preventDefault()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [analysing, go, index, last])

  if (!data) {
    return (
      <main>
        {error ? (
          <p className="error" role="alert">
            {error}
          </p>
        ) : (
          <p className="note">Loading…</p>
        )}
        <button type="button" className="quiet" onClick={onBack}>
          Back to my games
        </button>
      </main>
    )
  }

  const { game, moves } = data
  const isMine = (m: ReviewMove) => (m.ply % 2 === 1) === (game.side === 'w')
  const mine = moves.filter(isMine)
  const current = moves[index]
  const fen = current?.fen ?? data.end_fen
  const lastMove = moves[index - 1]?.uci ?? null
  const best = current?.review?.lines[0]
  const arrows: Arrow[] = []
  if (best) arrows.push(arrow(best.uci, BEST_ARROW))
  if (current && current.uci !== best?.uci) arrows.push(arrow(current.uci, PLAYED_ARROW))
  const moments = mine.filter((m) => m.review && (m.review.verdict || m.review.weak))
  const [outcome, tone] = OUTCOMES[game.outcome]

  return (
    <main className="review">
      <header>
        <h1>Time Review</h1>
        <span>
          <span className={tone}>{outcome}</span> {endingText(game)} against {game.opponent},{' '}
          {timeControl(game)} {className(game.tc_class)}{' '}
          <a href={game.url} target="_blank" rel="noreferrer">
            on Chess.com
          </a>
        </span>
        <button type="button" className="quiet push" onClick={onBack}>
          Back to my games
        </button>
      </header>

      {!analysing && (
        <Timeline
          moves={mine}
          selected={current?.ply ?? 0}
          onSelect={(ply) => setIndex(ply - 1)}
        />
      )}

      <div className="layout">
        {analysing ? (
          <Analysis
            root={{
              fen,
              side: index % 2 === 0 ? 'w' : 'b',
              moveNumber: Math.floor(index / 2) + 1,
              lastMove,
              lines: current?.review?.lines ?? [],
            }}
            bottom={game.side}
            played={
              current ? { uci: current.uci, san: current.san, by: isMine(current) ? 'you' : 'opponent' } : null
            }
            backLabel="Back to the review"
            onBack={() => setAnalysing(false)}
          />
        ) : (
          <>
            <div className="play">
              <Board
                fen={fen}
                side={game.side}
                lastMove={lastMove}
                arrows={arrows}
                canMove={false}
                onMove={() => {}}
              />
            </div>
            <aside>
              <div className="actions">
                <button type="button" disabled={index === 0} onClick={() => go(index - 1)}>
                  Previous
                </button>
                <button type="button" disabled={index === last} onClick={() => go(index + 1)}>
                  Next
                </button>
                <button type="button" onClick={() => setAnalysing(true)}>
                  Analyze
                </button>
              </div>
              {current ? (
                <MoveDetails m={current} mine={isMine(current)} />
              ) : (
                <h2>End of the game</h2>
              )}
              {current?.review?.can_practice && (
                <button
                  type="button"
                  key={current.ply}
                  className="quiet"
                  onClick={() => void toggle(current)}
                >
                  {current.review.mistake_id === null
                    ? 'Add to my mistakes'
                    : 'Remove from my mistakes'}
                </button>
              )}
              {best && (
                <p className="note">
                  Green arrow: the best move. Orange: the move played, if it was another.
                </p>
              )}

              <h3>This game</h3>
              <SummaryText r={data} />

              {moments.length > 0 && (
                <>
                  <h3>Moments worth a look</h3>
                  <table>
                    <thead>
                      <tr>
                        <th>Move</th>
                        <th></th>
                        <th>Time</th>
                        <th>Typical</th>
                        <th>Lost</th>
                      </tr>
                    </thead>
                    <tbody>
                      {moments.map((m) => (
                        <tr key={m.ply} className={m === current ? 'current' : ''}>
                          <td>
                            <button type="button" className="move" onClick={() => setIndex(m.ply - 1)}>
                              {label(m)}
                            </button>
                          </td>
                          <td>{markOf(m.review)?.name ?? 'Weak move'}</td>
                          <td>{clockText(m.think_s)}</td>
                          <td>{clockText(m.review?.typical_s ?? 0)}</td>
                          <td>{m.review?.weak ? m.review.loss_win_pct.toFixed(0) : ''}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </>
              )}
              <details className="note">
                <summary>How this is judged</summary>
                <p>
                  <strong>Critical:</strong> the game is still open and only one or two moves are
                  good. <strong>Typical time:</strong> half of the players at your rating (
                  {data.rating}, Lichess scale) find a good move in this kind of position by then. It
                  is an average, not made for the exact position.
                </p>
                <p>
                  <strong>Rushed:</strong> a weak move in a critical position, faster than typical.{' '}
                  <strong>Long think:</strong> over {data.long_think_factor} times the typical time
                  when nothing critical was at stake. <strong>Time trouble:</strong> a weak move with
                  under {data.low_clock_s} seconds left. This is hindsight: during a game nobody
                  tells you that a position is calm.
                </p>
              </details>
            </aside>
          </>
        )}
      </div>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
    </main>
  )
}
