import { type FormEvent, useState } from 'react'
import { type Settings, type SettingsInput, saveSettings } from '../api'
import { categoryLabel, className } from '../labels'
import { setSoundsOn, soundsOn } from '../sounds'

const MAX_WEIGHT = 3

interface Props {
  settings: Settings
  onSaved: (settings: Settings) => void
  onCancel: () => void
}

/** Whole number inside [min, max], or null. An empty field is not zero. */
function parse(text: string, min: number, max: number): number | null {
  const n = Number(text)
  return text.trim() !== '' && Number.isInteger(n) && n >= min && n <= max ? n : null
}

export function SettingsPage({ settings, onSaved, onCancel }: Props) {
  const { limits } = settings
  // Numbers stay text while they are edited, so a half-typed value is not "corrected".
  const [ratingText, setRatingText] = useState(String(settings.rating))
  const [offsetText, setOffsetText] = useState(String(settings.target_offset))
  const [form, setForm] = useState<Omit<SettingsInput, 'rating' | 'target_offset'>>({
    default_class: settings.default_class,
    strictness: settings.strictness,
    category_mix: settings.category_mix,
    continue_after_budget: settings.continue_after_budget,
  })
  const [sounds, setSounds] = useState(soundsOn)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const change = (part: Partial<typeof form>) => setForm({ ...form, ...part })
  const rating = parse(ratingText, limits.rating_min, limits.rating_max)
  const offset = parse(offsetText, 0, limits.target_offset_max)
  const sum = rating === null || offset === null ? null : rating + offset
  const target = sum && Math.min(limits.target_max, Math.max(limits.target_min, sum))
  const weight = (c: string) => form.category_mix[c] ?? 0
  const total = limits.categories.reduce((acc, c) => acc + weight(c), 0)

  async function save(event: FormEvent) {
    event.preventDefault()
    if (rating === null || offset === null || total === 0) return
    setSaving(true)
    setError(null)
    try {
      const saved = await saveSettings({ ...form, rating, target_offset: offset })
      setSoundsOn(sounds)
      onSaved(saved)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
      setSaving(false)
    }
  }

  return (
    <main className="settings">
      <header>
        <h1>Settings</h1>
      </header>
      <form noValidate onSubmit={(e) => void save(e)}>
        <section>
          <h2>Rating and target</h2>
          <div className="fields">
            <label>
              Your rating
              <input
                type="number"
                required
                min={limits.rating_min}
                max={limits.rating_max}
                value={ratingText}
                onChange={(e) => setRatingText(e.target.value)}
              />
            </label>
            <label>
              Aim higher by
              <input
                type="number"
                required
                min={0}
                max={limits.target_offset_max}
                value={offsetText}
                onChange={(e) => setOffsetText(e.target.value)}
              />
            </label>
            <strong>Target: {target ?? '–'}</strong>
          </div>
          {rating === null && (
            <p className="error">
              Enter a rating from {limits.rating_min} to {limits.rating_max}.
            </p>
          )}
          {offset === null && (
            <p className="error">Enter a number from 0 to {limits.target_offset_max}.</p>
          )}
          {target !== sum && (
            <p className="note">
              Targets are limited to {limits.target_min}–{limits.target_max}, the range covered by
              the data.
            </p>
          )}
          <p className="note">
            Use your Lichess rating. Chess.com ratings are on a different scale, often lower for the
            same strength. No Lichess rating? Leave it at 1500 and adjust if the budgets feel wrong.
          </p>
        </section>

        <section>
          <h2>Time control</h2>
          <fieldset>
            <legend>Time control when the Trainer opens</legend>
            {limits.classes.map((c) => (
              <label key={c}>
                <input
                  type="radio"
                  name="class"
                  checked={form.default_class === c}
                  onChange={() => change({ default_class: c })}
                />
                {className(c)}
              </label>
            ))}
          </fieldset>
          <p className="note">Used when the Trainer opens; you can switch between positions.</p>
        </section>

        <section>
          <h2>Time budget</h2>
          <fieldset>
            <legend>Budget strictness</legend>
            <label>
              <input
                type="radio"
                name="strictness"
                checked={form.strictness === 'median'}
                onChange={() => change({ strictness: 'median' })}
              />
              Normal
            </label>
            <label>
              <input
                type="radio"
                name="strictness"
                checked={form.strictness === 'strict'}
                onChange={() => change({ strictness: 'strict' })}
              />
              Strict
            </label>
          </fieldset>
          <p className="note">
            Normal is the time by which about half of players at your target would find a good move;
            strict, the time by which the fastest 30% would.
          </p>
          <label>
            <input
              type="checkbox"
              checked={form.continue_after_budget}
              onChange={(e) => change({ continue_after_budget: e.target.checked })}
            />
            Let me keep thinking after the budget runs out
          </label>
        </section>

        <section>
          <h2>Types of positions</h2>
          <p className="note">How often each type comes up. The type stays hidden until you move.</p>
          <div className="mix">
            {limits.categories.map((c) => {
              const [name, description] = categoryLabel(c)
              return (
                <div key={c} style={{ display: 'contents' }}>
                  <label htmlFor={`mix-${c}`}>
                    {name}
                    <small>{description}</small>
                  </label>
                  <input
                    id={`mix-${c}`}
                    type="range"
                    min={0}
                    max={Math.max(MAX_WEIGHT, weight(c))}
                    step={0.5}
                    value={weight(c)}
                    onChange={(e) =>
                      change({ category_mix: { ...form.category_mix, [c]: Number(e.target.value) } })
                    }
                  />
                  <output htmlFor={`mix-${c}`}>
                    {total ? Math.round((100 * weight(c)) / total) : 0}%
                  </output>
                </div>
              )
            })}
          </div>
          {total === 0 && <p className="error">Choose at least one type.</p>}
        </section>

        <section>
          <h2>Sound</h2>
          <label>
            <input
              type="checkbox"
              checked={sounds}
              onChange={(e) => setSounds(e.target.checked)}
            />
            Play a sound for moves and captures
          </label>
          <p className="note">Saved in this browser only.</p>
        </section>

        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        <div className="actions">
          <button
            type="submit"
            className="primary"
            disabled={saving || rating === null || offset === null || total === 0}
          >
            Save
          </button>
          <button type="button" className="quiet" onClick={onCancel}>
            Cancel
          </button>
        </div>
      </form>
    </main>
  )
}
