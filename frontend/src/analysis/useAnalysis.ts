import { Chess } from 'chess.js'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { type AnalysisLine, type AnalysisResult, type Line, analyse } from '../api'

/** Wait this long before asking the engine, so that stepping quickly does not start searches. */
export const SETTLE_MS = 80

export interface Step {
  uci: string
  san: string
  fen: string
}

/** What the evaluation bar shows; everything from White's point of view. */
export interface Evaluation {
  text: string
  whiteWinPct: number
}

/** "+1.3", "-0.4", "M4" (mate in 4 for the side the score belongs to) or "-M4". */
export function formatScore(cp: number | null, mate: number | null): string {
  if (mate !== null) return `${mate < 0 ? '-' : ''}M${Math.abs(mate)}`
  const tenths = Math.round((cp ?? 0) / 10)
  return `${tenths > 0 ? '+' : ''}${((tenths || 0) / 10).toFixed(1)}`
}

/** The result of a finished game, or null. Repetition is ignored: lines here are only tried out. */
export function gameOver(fen: string): { evaluation: Evaluation; reason: string } | null {
  const board = new Chess(fen)
  if (board.isCheckmate()) {
    const whiteWon = board.turn() === 'b'
    return {
      evaluation: { text: whiteWon ? '1-0' : '0-1', whiteWinPct: whiteWon ? 100 : 0 },
      reason: 'Checkmate',
    }
  }
  const reason = board.isStalemate()
    ? 'Stalemate'
    : board.isInsufficientMaterial()
      ? 'Draw: not enough material to win'
      : board.isDrawByFiftyMoves()
        ? 'Draw by the fifty-move rule'
        : null
  return reason ? { evaluation: { text: '½-½', whiteWinPct: 50 }, reason } : null
}

/**
 * The stored lines the attempt was graded with, turned to White's point of view. They are
 * used for the starting position as they are, so the bar cannot contradict the result.
 */
function gradedLines(lines: Line[], side: 'w' | 'b'): AnalysisResult {
  const sign = side === 'w' ? 1 : -1
  return {
    level: 0,
    final: true,
    depth: 0,
    lines: lines.slice(0, 3).map((l) => ({
      uci: l.uci,
      san: l.san,
      cp: l.cp === null ? null : sign * l.cp,
      mate: l.mate === null ? null : sign * l.mate,
      white_win_pct: side === 'w' ? l.win_pct : 100 - l.win_pct,
      continuation: [],
    })),
  }
}

const evaluationOf = (line: AnalysisLine): Evaluation => ({
  text: formatScore(line.cp, line.mate),
  whiteWinPct: line.white_win_pct,
})

function play(fen: string, uci: string): Step {
  const board = new Chess(fen)
  const move = board.move(uci)
  return { uci: move.lan, san: move.san, fen: board.fen() }
}

/** One line of moves from the starting position, a place in it, and the engine's view of it. */
export function useAnalysis(rootFen: string, side: 'w' | 'b', rootLines: Line[]) {
  const [line, setLine] = useState<{ steps: Step[]; ply: number }>({ steps: [], ply: 0 })
  // Without stored lines the engine is asked about the starting position like any other.
  const [results, setResults] = useState<Record<string, AnalysisResult>>(() =>
    rootLines.length > 0 ? { [rootFen]: gradedLines(rootLines, side) } : {},
  )
  const [failure, setFailure] = useState<{ fen: string; message: string } | null>(null)

  const { steps, ply } = line
  const fen = steps[ply - 1]?.fen ?? rootFen
  const over = useMemo(() => gameOver(fen), [fen])
  const result = results[fen]
  const error = failure?.fen === fen ? failure.message : null

  /** Play a move here. The next move of the line is simply stepped to; another replaces the rest. */
  const move = useCallback(
    (uci: string) =>
      setLine(({ steps, ply }) => {
        if (steps[ply]?.uci === uci) return { steps, ply: ply + 1 }
        const from = steps[ply - 1]?.fen ?? rootFen
        return { steps: [...steps.slice(0, ply), play(from, uci)], ply: ply + 1 }
      }),
    [rootFen],
  )
  const goTo = useCallback(
    (to: number) =>
      setLine(({ steps }) => ({ steps, ply: Math.max(0, Math.min(steps.length, to)) })),
    [],
  )
  const step = useCallback(
    (by: number) =>
      setLine(({ steps, ply }) => ({
        steps,
        ply: Math.max(0, Math.min(steps.length, ply + by)),
      })),
    [],
  )
  /** Show the position after one move from the start. */
  const startWith = useCallback(
    (uci: string) => setLine({ steps: [play(rootFen, uci)], ply: 1 }),
    [rootFen],
  )

  // One level per run: storing its result runs the effect again for the next one. Leaving
  // the position aborts the request, and the server drops the search at the next request.
  useEffect(() => {
    if (over || error || result?.final) return
    const controller = new AbortController()
    const ask = async () => {
      try {
        const next = await analyse(fen, result ? result.level + 1 : 0, controller.signal)
        if (!controller.signal.aborted) setResults((all) => ({ ...all, [fen]: next }))
      } catch (e) {
        if (controller.signal.aborted) return
        setFailure({ fen, message: e instanceof Error ? e.message : String(e) })
      }
    }
    const timer = setTimeout(() => void ask(), result ? 0 : SETTLE_MS)
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [fen, over, error, result])

  // Until the first result arrives, keep showing the nearest earlier evaluation.
  let evaluation = over?.evaluation ?? null
  const current = evaluation !== null || result !== undefined
  for (let i = ply; evaluation === null && i >= 0; i--) {
    const best = results[steps[i - 1]?.fen ?? rootFen]?.lines[0]
    if (best) evaluation = evaluationOf(best)
  }

  return {
    fen,
    steps,
    ply,
    over,
    lines: over ? [] : (result?.lines ?? []),
    depth: result?.depth ?? 0,
    thinking: !over && !error && !result?.final,
    evaluation: evaluation ?? { text: '', whiteWinPct: 50 },
    current,
    error,
    retry: () => setFailure(null),
    move,
    goTo,
    step,
    startWith,
  }
}
