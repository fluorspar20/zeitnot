import { useEffect, useState } from 'react'
import {
  type MistakeQueue,
  type MistakeResult,
  getMistakes,
  nextMistake,
  removeMistake,
  submitMistake,
} from '../api'
import { clockText } from '../games/text'
import { Session } from '../trainer/Session'
import { useTrainer } from '../trainer/useTrainer'

const messageOf = (e: unknown) => (e instanceof Error ? e.message : String(e))
const when = (iso: string) =>
  new Date(iso).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
const inDays = (n: number) => (n === 1 ? 'tomorrow' : `in ${n} days`)

/** What happened in the game, and when the position comes back. */
function MistakeDetails({ result: r }: { result: MistakeResult }) {
  const [removed, setRemoved] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const remove = async () => {
    try {
      await removeMistake(r.mistake_id)
      setRemoved(true)
    } catch (e) {
      setError(messageOf(e))
    }
  }
  const { game } = r
  return (
    <>
      <h3>In your game</h3>
      <p>
        You {game.move_uci === r.move_uci ? 'also ' : ''}played <strong>{game.move_san}</strong>{' '}
        after {clockText(game.think_s)}
        {r.lines.some((l) => l.uci === game.move_uci && l.acceptable)
          ? '.'
          : `, giving up ${game.loss_win_pct.toFixed(0)} points of winning chance.`}
      </p>
      <p className="note">
        Against {game.opponent}, {new Date(game.played_at).toLocaleDateString()} (
        <a href={game.url} target="_blank" rel="noreferrer">
          view on Chess.com
        </a>
        )
      </p>
      {removed ? (
        <p role="status">Removed. It will not be shown again.</p>
      ) : (
        <p>
          You will see this position again {inDays(r.next_in_days)}.{' '}
          <button type="button" className="move" onClick={() => void remove()}>
            Remove it
          </button>
        </p>
      )}
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
    </>
  )
}

function Overview({ queue: q, onStart }: { queue: MistakeQueue; onStart: (extra: boolean) => void }) {
  if (q.total === 0) {
    return (
      <p>
        Nothing here yet. Import your games under My games: moves that cost at least {q.min_loss}{' '}
        points of winning chance are collected once a game has been analysed.
      </p>
    )
  }
  const ready = q.due + q.new
  return (
    <>
      <h2>{ready > 0 ? `${ready} to practice now` : 'Done for today'}</h2>
      <p>
        {ready > 0 && `${q.due} to repeat and ${q.new} new. `}
        {q.total} {q.total === 1 ? 'position' : 'positions'} in all, {q.new_waiting} of them not
        shown yet.
      </p>
      {ready === 0 && q.next_due_at && <p>The next one is due {when(q.next_due_at)}.</p>}
      {ready > 0 ? (
        <button type="button" className="primary" onClick={() => onStart(false)}>
          Start
        </button>
      ) : (
        q.new_waiting > 0 && (
          <button type="button" onClick={() => onStart(true)}>
            Practice more new ones
          </button>
        )
      )}
      <p className="note">
        Positions from your own games in which your move cost at least {q.min_loss} points of
        winning chance. Solve one in time and it returns after 1 day, then 6, then ever later. A
        slow solution makes the gaps grow more slowly, a wrong one starts over. At most{' '}
        {q.new_per_day} new ones a day.
      </p>
    </>
  )
}

function Practice({ queue, onFinish }: { queue: MistakeQueue; onFinish: () => void }) {
  const trainer = useTrainer(submitMistake)
  const [extra, setExtra] = useState(false)
  const start = (more: boolean) => {
    setExtra(more)
    void trainer.next(() => nextMistake(more))
  }
  // After an answer the result knows what is left; before that, and after an error, try.
  const left = trainer.state.phase === 'result' ? trainer.state.result.queue : null
  const done = left !== null && left.due + (extra ? left.new_waiting : left.new) === 0
  return (
    <Session
      trainer={trainer}
      budgetNote="Averages for this kind of position, not estimated for this very one."
      details={(r) => <MistakeDetails key={r.attempt_id} result={r} />}
      nextLabel={done ? 'Finish' : 'Next position'}
      onNext={done ? onFinish : () => start(extra)}
      idle={<Overview queue={queue} onStart={start} />}
    />
  )
}

export function MistakesPage({ onBack }: { onBack: () => void }) {
  const [queue, setQueue] = useState<MistakeQueue | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [round, setRound] = useState(0)

  useEffect(() => {
    let stale = false
    getMistakes().then(
      (q) => !stale && setQueue(q),
      (e: unknown) => !stale && setError(messageOf(e)),
    )
    return () => {
      stale = true
    }
  }, [round])

  const finish = () => {
    setQueue(null)
    setRound((n) => n + 1)
  }
  return (
    <main>
      <header>
        <h1>My mistakes</h1>
        <button type="button" className="quiet push" onClick={onBack}>
          Back to the Trainer
        </button>
      </header>
      {error ? (
        <p className="error" role="alert">
          {error}
        </p>
      ) : queue ? (
        <Practice key={round} queue={queue} onFinish={finish} />
      ) : (
        <p className="note">Loading…</p>
      )}
    </main>
  )
}
