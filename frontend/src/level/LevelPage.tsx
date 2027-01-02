import { useEffect, useState } from 'react'
import {
  type Answer,
  type AttemptResult,
  type Level,
  type MeasuredPace,
  type Settings,
  getLevel,
  nextPlacement,
  saveSettings,
  submitAttempt,
} from '../api'
import { className } from '../labels'
import { AttemptDetails } from '../trainer/AttemptDetails'
import { Session } from '../trainer/Session'
import { useTrainer } from '../trainer/useTrainer'

const messageOf = (e: unknown) => (e instanceof Error ? e.message : String(e))
/** Single points would suggest a precision that is not there. */
const toTen = (rating: number) => Math.round(rating / 10) * 10
const times = (x: number) => `${x.toFixed(1)}×`

type PlacementResult = AttemptResult & { level: Level }

/** If the second request fails, resending the answer is safe: it is stored only once. */
async function submit(answer: Answer): Promise<PlacementResult> {
  const result = await submitAttempt(answer)
  return { ...result, level: await getLevel() }
}

function paceText(p: MeasuredPace): string {
  if (p.attempts < p.needed) return `after ${p.needed - p.attempts} more positions`
  if (p.ratio === null) return 'not clear yet: too few good moves'
  return times(p.ratio)
}

const paceRange = (p: MeasuredPace) =>
  p.ratio === null || p.low === null
    ? ''
    : p.high === null
      ? `${times(p.low)} or more`
      : `${times(p.low)} to ${times(p.high)}`

interface Props {
  settings: Settings
  onSettings: (settings: Settings) => void
  onBack: () => void
}

function Overview({
  level, settings, onSettings, onStart,
}: { level: Level; onStart: () => void } & Omit<Props, 'onBack'>) {
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const { accuracy, placement } = level
  const measured = accuracy && toTen(accuracy.rating)

  const adopt = async (rating: number) => {
    setSaving(true)
    setError(null)
    try {
      onSettings(
        await saveSettings({
          rating,
          target_offset: settings.target_offset,
          default_class: settings.default_class,
          strictness: settings.strictness,
          category_mix: settings.category_mix,
          continue_after_budget: settings.continue_after_budget,
        }),
      )
    } catch (e) {
      setError(messageOf(e))
    }
    setSaving(false)
  }

  return (
    <>
      <h2>Accuracy rating: {measured ?? 'not measured yet'}</h2>
      {accuracy && (
        <p>
          Most likely between {toTen(accuracy.low)} and {toTen(accuracy.high)}, from{' '}
          {accuracy.attempts} {accuracy.attempts === 1 ? 'position' : 'positions'}.
        </p>
      )}
      <p className="note">
        How often you find good moves, compared with players of every rating in the same positions.
        Lichess scale; how long you take does not count here.
      </p>
      <p>
        Your training uses the rating in your settings: <strong>{settings.rating}</strong> (target{' '}
        {settings.target_rating}).
      </p>
      {measured !== null && measured !== settings.rating && (
        <div className="actions">
          <button type="button" disabled={saving} onClick={() => void adopt(measured)}>
            Use {measured} for my training
          </button>
        </div>
      )}
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}

      <h3>Pace</h3>
      <table>
        <thead>
          <tr>
            <th>Time control</th>
            <th>Your pace</th>
            <th>Likely range</th>
          </tr>
        </thead>
        <tbody>
          {Object.entries(level.pace).map(([tc, p]) => (
            <tr key={tc}>
              <td>{className(tc)}</td>
              <td>{paceText(p)}</td>
              <td>{paceRange(p)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="note">
        The time you need to find a good move, compared with players rated {settings.rating} in
        their games: 1.0× is the same, 1.3× is 30% longer. Here you see each position for the first
        time, so somewhat above 1.0× is normal.
      </p>

      <h3>Placement session</h3>
      <p>
        {placement.size} positions chosen to tell rating levels apart. They measure your level as
        well as about four times as many ordinary ones.
        {placement.done > 0 && ` You have done ${placement.done} of ${placement.size}.`}
      </p>
      <button type="button" className="primary" onClick={onStart}>
        {placement.done > 0
          ? 'Continue the session'
          : placement.completed > 0
            ? 'Do another session'
            : 'Start'}
      </button>
    </>
  )
}

function Placement({
  level, settings, onSettings, onFinish,
}: { level: Level; onFinish: () => void } & Omit<Props, 'onBack'>) {
  const trainer = useTrainer(submit)
  const { state } = trainer
  const start = () => void trainer.next(nextPlacement)
  const now = state.phase === 'result' ? state.result.level.placement : null
  const finished = now !== null && now.done === 0
  return (
    <Session
      trainer={trainer}
      budgetNote="Estimated for this position from real games."
      details={(r) => (
        <>
          <p>
            {finished
              ? 'The session is complete.'
              : `Placement: ${r.level.placement.done} of ${r.level.placement.size} done.`}
          </p>
          <AttemptDetails result={r} />
        </>
      )}
      nextLabel={finished ? 'See my level' : 'Next position'}
      onNext={finished ? onFinish : start}
      idle={
        <Overview level={level} settings={settings} onSettings={onSettings} onStart={start} />
      }
    />
  )
}

/** Ratings measured from the user's attempts, and a session to measure them quickly. */
export function LevelPage({ settings, onSettings, onBack }: Props) {
  const [level, setLevel] = useState<Level | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [round, setRound] = useState(0)

  // The pace is relative to the rating in the settings, so a new one changes it.
  useEffect(() => {
    let stale = false
    getLevel().then(
      (l) => !stale && setLevel(l),
      (e: unknown) => !stale && setError(messageOf(e)),
    )
    return () => {
      stale = true
    }
  }, [round, settings.rating])

  const finish = () => {
    setLevel(null)
    setRound((n) => n + 1)
  }
  return (
    <main>
      <header>
        <h1>My level</h1>
        <button type="button" className="quiet push" onClick={onBack}>
          Back to the Trainer
        </button>
      </header>
      {error ? (
        <p className="error" role="alert">
          {error}
        </p>
      ) : level ? (
        <Placement
          key={round}
          level={level}
          settings={settings}
          onSettings={onSettings}
          onFinish={finish}
        />
      ) : (
        <p className="note">Loading…</p>
      )}
    </main>
  )
}
