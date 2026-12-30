import { useEffect } from 'react'
import type { Line } from '../api'
import { Board } from '../trainer/Board'
import { EvalBar } from './EvalBar'
import { formatScore, useAnalysis } from './useAnalysis'

const BEST_ARROW = '#2e8b57'

/** The position the analysis starts from. */
export interface Root {
  fen: string
  /** To move. */
  side: 'w' | 'b'
  moveNumber: number
  lastMove: string | null
  /** Stored engine lines, best first, from the mover's point of view; may be empty. */
  lines: Line[]
}

interface Props {
  root: Root
  /** The side at the bottom of the board. */
  bottom: 'w' | 'b'
  /** The move played here, to compare with the best one. */
  played: { uci: string; san: string; by: 'you' | 'opponent' } | null
  backLabel: string
  onBack: () => void
  nextLabel?: string
  onNext?: () => void
}

/** Play moves for both sides from a position and see the engine's evaluation. */
export function Analysis({ root, bottom, played, backLabel, onBack, nextLabel, onNext }: Props) {
  const a = useAnalysis(root.fen, root.side, root.lines)
  const { step, goTo } = a

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      // The arrow keys also switch the time-control buttons; leave those alone.
      if (e.target instanceof HTMLInputElement || e.altKey || e.ctrlKey || e.metaKey) return
      if (e.key === 'ArrowLeft') step(-1)
      else if (e.key === 'ArrowRight') step(1)
      else if (e.key === 'Home') goTo(0)
      else if (e.key === 'End') goTo(Infinity)
      else return
      e.preventDefault()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [step, goTo])

  const best = a.lines[0]
  const lastMove = a.steps[a.ply - 1]?.uci ?? root.lastMove
  const engineBest = root.lines[0]
  // Half-moves before the first one of the line: decides move numbers and dots.
  const offset = 2 * (root.moveNumber - 1) + (root.side === 'b' ? 1 : 0)
  const number = (i: number) => {
    const ply = offset + i
    const n = Math.floor(ply / 2) + 1
    return ply % 2 === 0 ? `${n}. ` : i === 0 ? `${n}… ` : ''
  }

  return (
    <>
      <div className="play">
        <div className="eval-status">
          <span className="note">
            {a.over
              ? a.over.reason
              : a.thinking
                ? 'Engine is thinking…'
                : a.depth > 0
                  ? `Engine depth ${a.depth}`
                  : ''}
          </span>
          <strong className={a.current ? '' : 'stale'}>{a.evaluation.text}</strong>
        </div>
        <div className="board-with-bar">
          <Board
            fen={a.fen}
            side={bottom}
            lastMove={lastMove}
            arrows={
              best
                ? [
                    {
                      startSquare: best.uci.slice(0, 2),
                      endSquare: best.uci.slice(2, 4),
                      color: BEST_ARROW,
                    },
                  ]
                : []
            }
            canMove={!a.over}
            onMove={a.move}
          />
          <EvalBar evaluation={a.evaluation} bottom={bottom} current={a.current} />
        </div>
      </div>

      <aside>
        <h2>Analysis</h2>
        <p className="note">
          Play moves for both sides. Nothing here changes your result. Scores are from White’s
          point of view.
        </p>

        <div className="actions">
          <button type="button" disabled={a.ply === 0} onClick={() => goTo(0)}>
            Reset
          </button>
          <button type="button" disabled={a.ply === 0} onClick={() => step(-1)}>
            Undo
          </button>
          <button type="button" disabled={a.ply === a.steps.length} onClick={() => step(1)}>
            Redo
          </button>
        </div>
        <p className="note">Or use the arrow keys, Home and End.</p>

        <div className="moves" aria-label="Moves played" role="group">
          {a.steps.length === 0 && <span className="note">No moves yet.</span>}
          {a.steps.map((s, i) => (
            <span key={i}>
              {number(i)}
              <button
                type="button"
                className="move"
                aria-current={i === a.ply - 1 ? 'step' : undefined}
                onClick={() => goTo(i + 1)}
              >
                {s.san}
              </button>
            </span>
          ))}
        </div>

        <h3>Engine’s moves</h3>
        {a.error ? (
          <p className="error" role="alert">
            {a.error}{' '}
            <button type="button" onClick={a.retry}>
              Try again
            </button>
          </p>
        ) : a.over ? (
          <p className="note">{a.over.reason}.</p>
        ) : a.lines.length === 0 ? (
          <p className="note">Thinking…</p>
        ) : (
          <ul className="engine-lines">
            {a.lines.map((l) => (
              <li key={l.uci}>
                <span className="score">{formatScore(l.cp, l.mate)}</span>
                <button type="button" className="move" onClick={() => a.move(l.uci)}>
                  {l.san}
                </button>
                <span className="note">{l.continuation.join(' ')}</span>
              </li>
            ))}
          </ul>
        )}

        {(played || engineBest) && <h3>Compare</h3>}
        <div className="actions">
          {played && played.uci !== engineBest?.uci && (
            <button type="button" onClick={() => a.startWith(played.uci)}>
              After {played.by === 'you' ? 'your' : 'the opponent’s'} move ({played.san})
            </button>
          )}
          {engineBest && (
            <button type="button" onClick={() => a.startWith(engineBest.uci)}>
              After the best move ({engineBest.san})
            </button>
          )}
        </div>

        <div className="actions end">
          {onNext && (
            <button type="button" className="primary" onClick={onNext}>
              {nextLabel}
            </button>
          )}
          <button type="button" className="quiet" onClick={onBack}>
            {backLabel}
          </button>
        </div>
      </aside>
    </>
  )
}
