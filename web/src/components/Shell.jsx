import { useEffect, useState } from 'react'


const ico = (d) => function Icon({ className = 'h-5 w-5' }) {
  return (
    <svg viewBox="0 0 24 24" className={className} fill="none" stroke="currentColor"
         strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {d}
    </svg>
  )
}

const HomeIcon = ico(<><path d="M3 10.5 12 3l9 7.5" /><path d="M5.5 9.5V20h13V9.5" /></>)
const PredictIcon = ico(<><path d="M12 4v16" /><path d="M4 12h16" /></>)
const ResultsIcon = ico(<><rect x="3" y="5" width="18" height="14" rx="2" /><path d="M7 10h4M7 14h8" /></>)
const CubeIcon = ico(<><path d="M12 3 20 7.5v9L12 21 4 16.5v-9z" /><path d="M12 12 20 7.5M12 12v9M12 12 4 7.5" /></>)
const ChartIcon = ico(<><path d="M4 19V5" /><path d="M4 19h16" /><path d="M8 16v-5M12 16V8M16 16v-3" /></>)
const BulbIcon = ico(<><path d="M9 18h6" /><path d="M10 21h4" /><path d="M12 3a6 6 0 0 0-3.5 10.9V15h7v-1.1A6 6 0 0 0 12 3z" /></>)
const ClockIcon = ico(<><circle cx="12" cy="12" r="9" /><path d="M12 7v5l3 2" /></>)
const SunIcon = ico(<><circle cx="12" cy="12" r="4" /><path d="M12 2v2M12 20v2M2 12h2M20 12h2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M19.1 4.9l-1.4 1.4M6.3 17.7l-1.4 1.4" /></>)
const MoonIcon = ico(<path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z" />)

const NAV = [
  { id: 'home', label: 'Home', icon: HomeIcon },
  { id: 'predict', label: 'Predict', icon: PredictIcon },
  { id: 'results', label: 'Results', icon: ResultsIcon },
  { id: 'structure', label: '3D view', icon: CubeIcon },
  { id: 'performance', label: 'Performance', icon: ChartIcon },
  { id: 'explain', label: 'Explainability', icon: BulbIcon },
  { id: 'history', label: 'History', icon: ClockIcon },
]

export function Shell({ page, onNavigate, children }) {
  const [dark, setDark] = useState(() => document.documentElement.classList.contains('dark'))
  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark)
    localStorage.setItem('samyoga-theme', dark ? 'dark' : 'light')
  }, [dark])

  return (
    <div className="flex min-h-full">
      <nav
        aria-label="Sections"
        className="group fixed inset-y-0 left-0 z-30 flex w-16 flex-col gap-1 overflow-hidden border-r
                   border-surface-line/70 bg-white/90 py-4 backdrop-blur transition-[width] duration-300
                   hover:w-56 hover:shadow-2xl dark:border-night-line dark:bg-night-card/95"
      >
        <button
          onClick={() => onNavigate('home')}
          className="mb-4 flex shrink-0 items-center gap-3 px-[1.15rem] text-left"
          aria-label="Samyoga home"
        >
          <Mark />
          <span className="whitespace-nowrap font-display text-lg opacity-0 transition-opacity duration-200 group-hover:opacity-100">
            Sam<span className="text-brand dark:text-brand-light">yoga</span>
          </span>
        </button>
        {NAV.map(({ id, label, icon: Icon }) => {
          const active = page === id
          return (
            <button
              key={id}
              onClick={() => onNavigate(id)}
              aria-current={active ? 'page' : undefined}
              className={`relative mx-2 flex shrink-0 items-center gap-3 rounded-full px-3 py-2.5 text-sm
                          transition-colors ${active
                            ? 'bg-brand text-white dark:bg-brand-light dark:text-brand-onDark'
                            : 'text-ink-soft hover:bg-surface-c dark:text-night-mute dark:hover:bg-night-input'}`}
            >
              <Icon className="h-5 w-5 shrink-0" />
              <span className="whitespace-nowrap opacity-0 transition-opacity duration-200 group-hover:opacity-100">
                {label}
              </span>
            </button>
          )
        })}
      </nav>

      <div className="flex min-w-0 flex-1 flex-col pl-16">
        <header className="sticky top-0 z-20 flex h-16 items-center justify-end gap-3 border-b
                           border-surface-line/70 bg-surface/80 px-6 backdrop-blur
                           dark:border-night-line dark:bg-night/80">
          <button
            onClick={() => setDark((d) => !d)}
            className="btn-ghost !px-3 !py-2"
            aria-label={dark ? 'Switch to light theme' : 'Switch to dark theme'}
          >
            {dark ? <SunIcon className="h-4 w-4" /> : <MoonIcon className="h-4 w-4" />}
            <span className="hidden sm:inline">{dark ? 'Light' : 'Dark'}</span>
          </button>
          <button onClick={() => onNavigate('predict')} className="btn-primary">
            <PredictIcon className="h-4 w-4" /> New prediction
          </button>
        </header>
        <main className="flex-1">{children}</main>
      </div>
    </div>
  )
}

function Mark() {
  return (
    <svg viewBox="0 0 24 24" className="h-7 w-7 shrink-0 text-brand dark:text-brand-light" aria-hidden="true">
      <path d="M4 17c3-6 6-9 8-9s3 1.4 3 3-1.2 3-3 3-3-1.4-3-3 1-4 3-6"
            fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
      <circle cx="17.5" cy="7.5" r="2.5" fill="currentColor" />
    </svg>
  )
}

