import { useEffect, useState } from 'react'
import { type Settings, getSettings } from './api'
import { GamesPage } from './games/GamesPage'
import { SettingsPage } from './settings/SettingsPage'
import { Trainer } from './trainer/Trainer'

export function App() {
  const [settings, setSettings] = useState<Settings | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [page, setPage] = useState<'trainer' | 'settings' | 'games'>('trainer')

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
  if (page === 'games') return <GamesPage onBack={() => setPage('trainer')} />
  return (
    <Trainer
      settings={settings}
      onOpenSettings={() => setPage('settings')}
      onOpenGames={() => setPage('games')}
    />
  )
}
