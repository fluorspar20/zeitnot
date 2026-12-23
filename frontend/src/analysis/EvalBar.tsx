import type { Evaluation } from './useAnalysis'

interface Props {
  evaluation: Evaluation
  /** The side at the bottom of the board; its share of the bar grows from there. */
  bottom: 'w' | 'b'
  /** False while the value still belongs to an earlier position. */
  current: boolean
}

export function EvalBar({ evaluation, bottom, current }: Props) {
  const pct = evaluation.whiteWinPct
  return (
    <div
      className={`eval-bar${bottom === 'b' ? ' flipped' : ''}${current ? '' : ' stale'}`}
      role="meter"
      aria-label="White’s winning chances"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(pct)}
      aria-valuetext={`${evaluation.text}, White ${Math.round(pct)}%`}
    >
      <div className="eval-white" style={{ height: `${pct}%` }} />
    </div>
  )
}
