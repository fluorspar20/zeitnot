import { useEffect, useState } from 'react'
import { type Settings, getSettings } from './api'
import { DrillPage } from './drill/DrillPage'
import { ReviewPage } from './games/ReviewPage'
import { GamesPage } from './games/GamesPage'
import { LevelPage } from './level/LevelPage'
import { MistakesPage } from './mistakes/MistakesPage'
import { SettingsPage } from './settings/SettingsPage'
import { Trainer } from './trainer/Trainer'

export function App() {
  const [settings, setSettings] = useState<Settings | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [page, setPage] = useState<
    'trainer' | 'settings' | 'games' | 'mistakes' | 'drill' | 'level'
  >('trainer')
  const [reviewed, setReviewed] = useState<number | null>(null)

  useEffect(() => {
    let stale = false
    getSettings().then(
      (s) => !stale && setSettings(s),
      (e: unknown) => !stale && setError(e instanceof Error ? e.message : String(e)),
    )
    return () => {
      stale = true
    }
  }, [])

  if (error) return <main className="error">{error}</main>
  if (!settings) return <main className="note">Loading…</main>
  if (page === 'settings') {
    return (
      <SettingsPage
        settings={settings}
        onSaved={(s) => {
          setSettings(s)
          setPage('trainer')
        }}
        onCancel={() => setPage('trainer')}
      />
    )
  }
  if (page === 'games') {
    return reviewed === null ? (
      <GamesPage onBack={() => setPage('trainer')} onReview={setReviewed} />
    ) : (
      <ReviewPage key={reviewed} gameId={reviewed} onBack={() => setReviewed(null)} />
    )
  }
  if (page === 'drill') return <DrillPage onBack={() => setPage('trainer')} />
  if (page === 'level') {
    return (
      <LevelPage
        settings={settings}
        onSettings={setSettings}
        onBack={() => setPage('trainer')}
      />
    )
  }
  if (page === 'mistakes') return <MistakesPage onBack={() => setPage('trainer')} />
  return (
    <Trainer
      settings={settings}
      onOpenSettings={() => setPage('settings')}
      onOpenGames={() => setPage('games')}
      onOpenMistakes={() => setPage('mistakes')}
      onOpenDrill={() => setPage('drill')}
      onOpenLevel={() => setPage('level')}
    />
  )
}
