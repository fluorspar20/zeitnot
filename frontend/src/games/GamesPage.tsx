import { type FormEvent, useCallback, useEffect, useState } from 'react'
import {
  type ImportedGame,
  type ImportState,
  type MyGames,
  getGames,
  importGames,
  removeAccount,
} from '../api'
import { className } from '../labels'

/** How often to look for progress while something is running. */
export const POLL_MS = 2000

const messageOf = (e: unknown) => (e instanceof Error ? e.message : String(e))

/** "4:05", or "0:07.3" when there is under 20 seconds and tenths matter. */
export function clockText(seconds: number): string {
  // Round first: 59.97 s must become 1:00, not 0:60.
  const s = seconds < 20 ? Math.round(seconds * 10) / 10 : Math.round(seconds)
  const rest = s % 60
  const text = s < 20 ? rest.toFixed(1) : String(rest)
  return `${Math.floor(s / 60)}:${rest < 10 ? '0' : ''}${text}`
}

export const timeControl = (g: ImportedGame) =>
  `${g.base_s % 60 === 0 ? g.base_s / 60 : (g.base_s / 60).toFixed(1)}+${g.increment_s}`

const ENDINGS: Record<string, string> = {
  timeout: 'on time',
  resigned: 'by resignation',
  checkmated: 'by checkmate',
  abandoned: 'abandoned',
  agreed: 'by agreement',
  repetition: 'by repetition',
  stalemate: 'by stalemate',
  insufficient: 'not enough material',
  '50move': 'fifty-move rule',
  timevsinsufficient: 'time ran out, not enough material',
}
const OUTCOMES = { win: ['Won', 'good'], loss: ['Lost', 'bad'], draw: ['Drew', ''] } as const

const SKIPPED: Record<string, string> = {
  time_control: 'not blitz or rapid',
  variant: 'variants',
  too_short: 'too short',
  no_clocks: 'without clock times',
  unreadable: 'unreadable',
}

function ImportSummary({ job }: { job: ImportState }) {
  const skipped = Object.entries(job.skipped)
    .map(([reason, n]) => `${n} ${SKIPPED[reason] ?? reason}`)
    .join(', ')
  if (job.status === 'failed') {
    return (
      <p className="error" role="alert">
        Import of {job.username}: {job.message}
      </p>
    )
  }
  return (
    <p className="note" role="status">
      {job.status === 'running'
        ? `Fetching games of ${job.username}… ${job.added} new so far.`
        : `Last import: ${job.added} new ${job.added === 1 ? 'game' : 'games'} of ${job.username}.`}
      {skipped && ` Left out: ${skipped}.`}
    </p>
  )
}

function analysisText(g: ImportedGame, engine: boolean): string {
  if (g.status === 'failed') return 'failed'
  if (g.weak_moves === null) return engine ? 'waiting' : 'no engine'
  return `${g.weak_moves} of ${g.moves}`
}

export function GamesPage({ onBack }: { onBack: () => void }) {
  const [data, setData] = useState<MyGames | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [username, setUsername] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [looks, setLooks] = useState(0) // answers so far, failed ones included

  const running = data?.last_import?.status === 'running'
  const working = running || (data !== null && data.engine_available && data.pending > 0)

  const refresh = useCallback(async () => {
    try {
      setData(await getGames())
      setError(null)
    } catch (e) {
      setError(messageOf(e))
    } finally {
      setLooks((n) => n + 1)
    }
  }, [])

  // Every answer counts up `looks`, which schedules the next one while there is work. A
  // failed one does so too, so polling goes on once the API is back.
  const more = data === null || working
  useEffect(() => {
    if (!more) return
    const timer = setTimeout(() => void refresh(), looks === 0 ? 0 : POLL_MS)
    return () => clearTimeout(timer)
  }, [looks, more, refresh])

  async function act(action: () => Promise<unknown>) {
    setBusy(true)
    try {
      await action()
      await refresh()
    } catch (e) {
      setError(messageOf(e))
    } finally {
      setBusy(false)
    }
  }

  const name = username ?? data?.accounts[0]?.username ?? ''
  function submit(e: FormEvent) {
    e.preventDefault()
    void act(() => importGames(name.trim()))
  }

  return (
    <main>
      <header>
        <h1>My games</h1>
        <button type="button" className="quiet push" onClick={onBack}>
          Back to the Trainer
        </button>
      </header>

      <form className="fields" onSubmit={submit}>
        <label>
          Chess.com username
          <input
            type="text"
            value={name}
            maxLength={30}
            autoComplete="off"
            spellCheck={false}
            onChange={(e) => setUsername(e.target.value)}
          />
        </label>
        <button type="submit" className="primary" disabled={busy || running || !name.trim()}>
          {running ? 'Importing…' : 'Import games'}
        </button>
      </form>
      <p className="note">
        Fetches your newest {data?.max_games ?? ''} finished blitz and rapid games. New games can
        take up to a day to appear. Zeitnot is not affiliated with Chess.com.
      </p>

      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {data?.last_import && <ImportSummary job={data.last_import} />}
      {data && data.pending > 0 && (
        <p className="note" role="status">
          {data.engine_available
            ? `Engine analysis: ${data.total - data.pending} of ${data.total} games done. It goes on while you train.`
            : 'Stockfish is not installed, so the moves cannot be checked.'}
        </p>
      )}
      {data?.accounts.map((a) => (
        <p key={a.id} className="note">
          Games of <strong>{a.username}</strong>{' '}
          <button
            type="button"
            className="quiet"
            disabled={busy || running}
            onClick={() => {
              if (window.confirm(`Remove ${a.username} and all imported games of this player?`)) {
                void act(() => removeAccount(a.id))
              }
            }}
          >
            Remove
          </button>
        </p>
      ))}

      {data && data.games.length > 0 && (
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>Date</th>
                <th>Time control</th>
                <th>Opponent</th>
                <th>Result</th>
                <th>Clock left</th>
                <th>Longest think</th>
                <th title="Moves that cost more than 5 points of winning chance">Weak moves</th>
              </tr>
            </thead>
            <tbody>
              {data.games.map((g) => {
                const [outcome, tone] = OUTCOMES[g.outcome]
                return (
                  <tr key={g.id}>
                    <td>
                      <a href={g.url} target="_blank" rel="noreferrer">
                        {new Date(g.played_at).toLocaleDateString()}
                      </a>
                    </td>
                    <td>
                      {timeControl(g)} {className(g.tc_class)}
                    </td>
                    <td>
                      {g.opponent} ({g.opponent_rating})
                    </td>
                    <td>
                      <span className={tone}>{outcome}</span> {ENDINGS[g.ending] ?? g.ending}
                    </td>
                    <td>{clockText(g.clock_left_s)}</td>
                    <td>
                      {clockText(g.longest_think_s)} (move {g.longest_think_move})
                    </td>
                    <td>{analysisText(g, data.engine_available)}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
      {data && data.games.length > 0 && (
        <p className="note">
          Ratings here are Chess.com’s. A weak move costs more than 5 points of winning chance, the
          same rule as in the Trainer.
          {data.total > data.games.length && ` Showing the newest ${data.games.length} games.`}
        </p>
      )}
    </main>
  )
}
