import { useState } from 'react'
import type { ReviewMove } from '../api'
import { clockText, markOf } from './text'

interface Props {
  /** The user's moves. */
  moves: ReviewMove[]
  selected: number
  onSelect: (ply: number) => void
}

const moveNumber = (m: ReviewMove) => Math.ceil(m.ply / 2)

export function describe(m: ReviewMove): string {
  const parts = [`Move ${moveNumber(m)}, ${m.san}: ${clockText(m.think_s)}`]
  if (m.review) {
    parts.push(`typical ${clockText(m.review.typical_s)}`)
    if (m.review.critical) parts.push('critical position')
    if (m.review.weak) parts.push(`lost ${m.review.loss_win_pct.toFixed(0)} points`)
    const mark = markOf(m.review)
    if (mark) parts.push(mark.name.toLowerCase())
  }
  return parts.join(' · ')
}

/**
 * Thinking time per move, with the winning chance below on the same moves. Every column is
 * a button, so the chart can be read and used with the keyboard as well.
 */
export function Timeline({ moves, selected, onSelect }: Props) {
  const [hovered, setHovered] = useState<ReviewMove | null>(null)
  const max = Math.max(1, ...moves.map((m) => m.think_s))
  const shown = hovered ?? moves.find((m) => m.ply === selected)
  const analysed = moves.some((m) => m.review)
  // One stop for the Tab key; the arrow keys step through the game from there.
  const tabStop = moves.some((m) => m.ply === selected) ? selected : moves[0]?.ply
  const height = (s: number) => `${Math.min(100, (100 * s) / max)}%`
  const points = moves.flatMap((m, i) =>
    m.review ? [`${i + 0.5},${100 - m.review.played_win_pct}`] : [],
  )

  return (
    <section className="timeline" aria-label="Your thinking time, move by move">
      <div className="timeline-head">
        <h2>Thinking time per move</h2>
        <span className="note">longest {clockText(max)}</span>
      </div>
      <div className="columns" onMouseLeave={() => setHovered(null)}>
        {moves.map((m) => {
          const mark = markOf(m.review)
          return (
            <button
              key={m.ply}
              type="button"
              tabIndex={m.ply === tabStop ? 0 : -1}
              className="column"
              aria-label={describe(m)}
              aria-current={m.ply === selected ? 'step' : undefined}
              onMouseEnter={() => setHovered(m)}
              onClick={() => onSelect(m.ply)}
            >
              <span className="column-mark">{mark?.symbol}</span>
              <span className="column-plot">
                <span
                  className={`column-bar ${mark?.tone ?? ''}`}
                  style={{ height: height(m.think_s) }}
                />
                {m.review && (
                  <span
                    className="column-typical"
                    style={{ bottom: height(m.review.typical_s) }}
                  />
                )}
              </span>
              <span className={m.review?.critical ? 'column-critical' : 'column-calm'} />
            </button>
          )
        })}
      </div>
      <p className="timeline-readout">{shown ? describe(shown) : 'Pick a move to see it.'}</p>
      {analysed && (
        <>
          <ul className="legend note">
            <li>
              <i className="key bar points" /> ! rushed, × time trouble
            </li>
            <li>
              <i className="key bar clock" /> … long think in a calm position
            </li>
            <li>
              <i className="key typical" /> typical time
            </li>
            <li>
              <i className="key critical" /> critical position
            </li>
          </ul>
          <h2>Your winning chance after each move</h2>
          <div className="chance">
            <svg viewBox={`0 0 ${moves.length} 100`} preserveAspectRatio="none" aria-hidden="true">
              <line x1="0" x2={moves.length} y1="50" y2="50" className="chance-mid" />
              <polyline points={points.join(' ')} className="chance-line" />
            </svg>
            <span className="note chance-top">100%</span>
            <span className="note chance-bottom">0%</span>
          </div>
        </>
      )}
    </section>
  )
}
