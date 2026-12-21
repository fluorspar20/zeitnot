import { useEffect, useState } from 'react'

interface Props {
  budgetS: number
  /** performance.now() when the clock started; null before that. */
  startedAt: number | null
  /** Final time once answered; freezes the display. */
  finalMs: number | null
}

export function BudgetTimer({ budgetS, startedAt, finalMs }: Props) {
  const [now, setNow] = useState(0)
  const running = startedAt !== null && finalMs === null

  useEffect(() => {
    if (!running) return
    let frame = requestAnimationFrame(function tick() {
      setNow(performance.now())
      frame = requestAnimationFrame(tick)
    })
    return () => cancelAnimationFrame(frame)
  }, [running])

  const elapsedS = (finalMs ?? (startedAt === null ? 0 : Math.max(0, now - startedAt))) / 1000
  const left = budgetS - elapsedS
  const share = Math.max(0, left / budgetS)
  const level = left < 0 ? 'over' : share < 0.25 ? 'low' : 'ok'
  return (
    <div className={`timer ${level}`} role="timer" aria-label="Time budget">
      <div className="timer-track">
        <div className="timer-fill" style={{ transform: `scaleX(${share})` }} />
      </div>
      <span className="timer-text">
        {left >= 0 ? `${left.toFixed(1)} s` : `+${(-left).toFixed(1)} s`}
      </span>
    </div>
  )
}
