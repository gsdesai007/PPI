export function Section({ title, kicker, children, aside, className = '' }) {
  return (
    <section className={`mx-auto w-full max-w-6xl px-6 py-12 ${className}`}>
      {(title || kicker) && (
        <header className="mb-6 flex flex-wrap items-end justify-between gap-4">
          <div>
            {kicker && (
              <p className="mb-1 text-xs font-semibold uppercase tracking-[.14em] text-brand dark:text-brand-light">
                {kicker}
              </p>
            )}
            {title && <h2 className="text-2xl sm:text-3xl">{title}</h2>}
          </div>
          {aside}
        </header>
      )}
      {children}
    </section>
  )
}

export function Stat({ label, value, note, loading, tone = 'default' }) {
  const tones = {
    default: 'text-ink dark:text-night-text',
    brand: 'text-brand dark:text-brand-light',
  }
  return (
    <div className="card animate-rise">
      <p className="text-sm text-ink-soft dark:text-night-mute">{label}</p>
      {loading ? (
        <div className="skel mt-2 h-9 w-24" />
      ) : (
        <p className={`mt-1 font-display text-3xl ${tones[tone]}`}>{value}</p>
      )}
      {note && <p className="mt-2 text-xs leading-relaxed text-ink-mute dark:text-night-mute">{note}</p>}
    </div>
  )
}

export function ErrorNote({ error, what = 'this section' }) {
  if (!error) return null
  return (
    <div className="card border-bad/30 bg-bad/5 dark:bg-bad/10" role="alert">
      <p className="font-semibold text-bad">Could not load {what}</p>
      <p className="mt-1 text-sm text-ink-soft dark:text-night-mute">{error}</p>
      <p className="mt-2 text-xs text-ink-mute dark:text-night-mute">
        The API serves this from the project&apos;s result files. If it is missing, the matching
        script under <code className="font-mono">src/</code> has not been run yet.
      </p>
    </div>
  )
}

export function Rows({ n = 4 }) {
  return (
    <div className="space-y-2">
      {Array.from({ length: n }, (_, i) => <div key={i} className="skel h-10 w-full" />)}
    </div>
  )
}
