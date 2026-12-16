import { useMemo, useState } from 'react'
import { api, fmt } from '../lib/api.js'
import { useFetch } from '../lib/useFetch.js'
import { ErrorNote, Rows, Section } from '../components/bits.jsx'

export default function History({ onOpen, onNavigate }) {
  const [reload, setReload] = useState(0)
  const [query, setQuery] = useState('')
  const [picked, setPicked] = useState([])
  const hist = useFetch(() => api.history(50), [reload])

  const items = useMemo(() => {
    const all = hist.data?.items ?? []
    const q = query.trim().toLowerCase()
    return q ? all.filter((h) => h.name?.toLowerCase().includes(q)) : all
  }, [hist.data, query])

  function toggle(i) {
    setPicked((p) => (p.includes(i) ? p.filter((x) => x !== i) : [...p, i].slice(-2)))
  }

  async function clearAll() {
    await fetch('/api/history', { method: 'DELETE' })
    setPicked([]); setReload((r) => r + 1)
  }

  const [a, b] = picked.map((i) => items[i])

  return (
    <Section
      kicker="History"
      title="Every prediction you have run"
      aside={
        <div className="flex gap-2">
          <input
            value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search…"
            aria-label="Search predictions"
            className="rounded-full border border-surface-line bg-white px-4 py-2 text-sm
                       dark:border-night-line dark:bg-night-input"
          />
          <button className="btn-ghost" onClick={clearAll} disabled={!items.length}>Clear all</button>
        </div>
      }
    >
      <ErrorNote error={hist.error} what="the history" />

      {hist.loading ? <Rows n={5} /> : !items.length ? (
        <div className="card text-center">
          <p className="text-ink-soft dark:text-night-mute">
            {query ? 'Nothing matches that search.' : 'No predictions saved yet.'}
          </p>
          <button className="btn-primary mt-5" onClick={() => onNavigate('predict')}>Run one</button>
        </div>
      ) : (
        <>
          <div className="card overflow-hidden !p-0">
            <table className="w-full text-sm">
              <thead className="border-b border-surface-line/70 text-left text-xs uppercase tracking-wide
                                text-ink-mute dark:border-night-line dark:text-night-mute">
                <tr>
                  <th className="px-5 py-3 font-medium">Compare</th>
                  <th className="px-5 py-3 font-medium">Name</th>
                  <th className="px-5 py-3 text-right font-medium">Residues</th>
                  <th className="px-5 py-3 text-right font-medium">Sites found</th>
                  <th className="px-5 py-3 text-right font-medium">Cut-off</th>
                  <th className="px-5 py-3 font-medium">When</th>
                  <th className="px-5 py-3" />
                </tr>
              </thead>
              <tbody>
                {items.map((h, i) => (
                  <tr key={i} className="border-b border-surface-line/40 last:border-0 dark:border-night-line/60">
                    <td className="px-5 py-2.5">
                      <input type="checkbox" checked={picked.includes(i)} onChange={() => toggle(i)}
                             aria-label={`Compare ${h.name}`} className="accent-brand dark:accent-brand-light" />
                    </td>
                    <td className="px-5 py-2.5 font-medium">{h.name}</td>
                    <td className="px-5 py-2.5 text-right tabular-nums">{fmt.int(h.length)}</td>
                    <td className="px-5 py-2.5 text-right tabular-nums">{fmt.int(h.n_predicted)}</td>
                    <td className="px-5 py-2.5 text-right tabular-nums">{Number(h.threshold).toFixed(2)}</td>
                    <td className="px-5 py-2.5 text-ink-mute dark:text-night-mute">
                      {new Date(h.created).toLocaleString()}
                    </td>
                    <td className="px-5 py-2.5 text-right">
                      <button
                        className="text-sm font-semibold text-brand hover:underline dark:text-brand-light"
                        onClick={() => { onOpen(h); onNavigate('results') }}
                      >
                        Open
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-3 text-xs text-ink-mute dark:text-night-mute">
            Saved to <span className="font-mono">results/prediction_history.json</span> on this machine, last
            50 kept. It survives a restart, and it is not committed to git.
          </p>

          {a && b && (
            <div className="card mt-8">
              <h3 className="text-lg">Side by side</h3>
              <div className="mt-4 grid gap-6 sm:grid-cols-2">
                {[a, b].map((h, k) => (
                  <div key={k}>
                    <p className="font-semibold">{h.name}</p>
                    <dl className="mt-2 space-y-1.5 text-sm">
                      <Row k="Residues" v={fmt.int(h.length)} />
                      <Row k="Sites found" v={`${fmt.int(h.n_predicted)} (${fmt.pct(h.n_predicted / h.length, 0)})`} />
                      <Row k="Strongest score" v={fmt.dec(h.max_probability)} />
                      <Row k="Average score" v={fmt.dec(h.mean_probability)} />
                      <Row k="Cut-off" v={Number(h.threshold).toFixed(2)} />
                      <Row k="Model" v={<span className="font-mono text-xs">{h.model}</span>} />
                    </dl>
                  </div>
                ))}
              </div>
              {a.threshold !== b.threshold && (
                <p className="mt-4 text-xs text-warn">
                  These two used different cut-offs, so the site counts are not directly comparable.
                </p>
              )}
            </div>
          )}
        </>
      )}
    </Section>
  )
}

function Row({ k, v }) {
  return (
    <div className="flex justify-between gap-4">
      <dt className="text-ink-soft dark:text-night-mute">{k}</dt>
      <dd className="font-medium tabular-nums">{v}</dd>
    </div>
  )
}
