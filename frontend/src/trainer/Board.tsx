import { Chess, type Square } from 'chess.js'
import { type CSSProperties, useEffect, useMemo, useRef, useState } from 'react'
import { type Arrow, Chessboard } from 'react-chessboard'
import { playSound } from '../sounds'
import { ANIMATION_MS } from './useTrainer'

interface Props {
  fen: string
  side: 'w' | 'b'
  /** The last move, in UCI: its squares are marked. */
  lastMove: string | null
  arrows: Arrow[]
  canMove: boolean
  onMove: (uci: string) => void
}

const PROMOTIONS = [
  ['q', 'Queen'],
  ['r', 'Rook'],
  ['b', 'Bishop'],
  ['n', 'Knight'],
] as const

const LAST_MOVE: CSSProperties = { backgroundColor: 'rgba(255, 214, 64, 0.45)' }
const SELECTED: CSSProperties = { backgroundColor: 'rgba(60, 130, 220, 0.5)' }
const TARGET: CSSProperties = {
  backgroundImage: 'radial-gradient(circle, rgba(20, 60, 110, 0.45) 22%, transparent 24%)',
}

/** Pieces and side to move; the rest of a FEN may be written differently by the server. */
const placement = (fen: string) => fen.split(' ', 2).join(' ')

/** The board: drag a piece, or click it and then its destination. Only legal moves pass. */
export function Board({ fen, side, lastMove, arrows, canMove, onMove }: Props) {
  const legal = useMemo(() => new Chess(fen).moves({ verbose: true }), [fen])
  const [selected, setSelected] = useState<string | null>(null)
  const [promotion, setPromotion] = useState<{ from: string; to: string } | null>(null)
  // The position can change under an open selection (undo in the analysis): drop it then.
  const [shownFen, setShownFen] = useState(fen)
  if (fen !== shownFen) {
    setShownFen(fen)
    setSelected(null)
    setPromotion(null)
  }
  const from = canMove ? selected : null

  // A sound whenever the new position is one move on from the last one, whoever played it.
  // Going back and jumping elsewhere stay silent.
  const previousMoves = useRef(legal)
  useEffect(() => {
    const move = previousMoves.current.find((m) => placement(m.after) === placement(fen))
    previousMoves.current = legal
    if (move) playSound(move.captured ? 'capture' : 'move')
  }, [fen, legal])

  function tryMove(source: string, target: string): boolean {
    const move = legal.find((m) => m.from === source && m.to === target)
    if (!canMove || !move) return false
    setSelected(null)
    if (move.promotion) setPromotion({ from: source, to: target })
    else onMove(source + target)
    return true
  }

  function click(square: string) {
    if (!canMove || (from && tryMove(from, square))) return
    const movable = legal.some((m) => m.from === (square as Square))
    setSelected(movable && square !== from ? square : null)
  }

  const styles: Record<string, CSSProperties> = {}
  if (lastMove) {
    styles[lastMove.slice(0, 2)] = LAST_MOVE
    styles[lastMove.slice(2, 4)] = LAST_MOVE
  }
  if (from) {
    styles[from] = SELECTED
    for (const m of legal) if (m.from === from) styles[m.to] = { ...styles[m.to], ...TARGET }
  }

  return (
    <div className="board">
      <Chessboard
        options={{
          position: fen,
          boardOrientation: side === 'w' ? 'white' : 'black',
          animationDurationInMs: ANIMATION_MS,
          allowDrawingArrows: false,
          arrows,
          squareStyles: styles,
          allowDragging: canMove,
          canDragPiece: ({ square }) => legal.some((m) => m.from === square),
          onPieceDrag: ({ square }) => setSelected(square),
          onPieceDrop: ({ sourceSquare, targetSquare }) =>
            targetSquare !== null && tryMove(sourceSquare, targetSquare),
          onSquareClick: ({ square }) => click(square),
        }}
      />
      {promotion && canMove && (
        <div className="promotion" role="dialog" aria-label="Promote to">
          {PROMOTIONS.map(([piece, name]) => (
            <button
              key={piece}
              type="button"
              autoFocus={piece === 'q'}
              onClick={() => onMove(promotion.from + promotion.to + piece)}
            >
              {name}
            </button>
          ))}
          <button type="button" className="quiet" onClick={() => setPromotion(null)}>
            Cancel
          </button>
        </div>
      )}
    </div>
  )
}
