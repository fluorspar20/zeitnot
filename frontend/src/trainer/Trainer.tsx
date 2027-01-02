import { useState } from 'react'
import { type Settings, nextPosition, submitAttempt } from '../api'
import { className } from '../labels'
import { AttemptDetails } from './AttemptDetails'
import { Session } from './Session'
import { useTrainer } from './useTrainer'

interface Props {
  settings: Settings
  onOpenSettings: () => void
  onOpenGames: () => void
  onOpenMistakes: () => void
  onOpenDrill: () => void
  onOpenLevel: () => void
}

export function Trainer({
  settings, onOpenSettings, onOpenGames, onOpenMistakes, onOpenDrill, onOpenLevel,
}: Props) {
  const [chosenClass, setChosenClass] = useState<string | null>(null)
  const trainer = useTrainer(submitAttempt)
  const { phase } = trainer.state

  const tcClass = chosenClass ?? settings.default_class
  const between = phase === 'idle' || phase === 'result' || phase === 'error'
  const next = () => void trainer.next(() => nextPosition(tcClass))

  return (
    <main>
      <header>
        <h1>Zeitnot</h1>
        <fieldset disabled={!between}>
          <legend>Time control</legend>
          {settings.limits.classes.map((c) => (
            <label key={c}>
              <input
                type="radio"
                name="tc-class"
                checked={c === tcClass}
                onChange={() => setChosenClass(c)}
              />
              {className(c)}
            </label>
          ))}
        </fieldset>
        <span className="note" title="All ratings follow the Lichess scale">
          Target {settings.target_rating} (Lichess rating)
        </span>
        <button type="button" className="quiet push" disabled={!between} onClick={onOpenDrill}>
          Think or move?
        </button>
        <button type="button" className="quiet" disabled={!between} onClick={onOpenGames}>
          My games
        </button>
        <button type="button" className="quiet" disabled={!between} onClick={onOpenMistakes}>
          My mistakes
        </button>
        <button type="button" className="quiet" disabled={!between} onClick={onOpenLevel}>
          My level
        </button>
        <button type="button" className="quiet" disabled={!between} onClick={onOpenSettings}>
          Settings
        </button>
      </header>

      <Session
        trainer={trainer}
        budgetNote="Estimated for this position from real games."
        details={(r) => <AttemptDetails result={r} />}
        onNext={next}
        idle={
          <>
            <p>
              You get a position from a real game and a time budget: how long a{' '}
              {settings.target_rating}-rated player needs to find a good move there. Your
              opponent’s last move is played first, then the clock starts.
            </p>
            <p className="note">
              The target is your rating ({settings.rating}) plus {settings.target_offset}. Change
              both in Settings.
            </p>
            <button type="button" className="primary" onClick={next}>
              Start
            </button>
          </>
        }
      />
    </main>
  )
}
