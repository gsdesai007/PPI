import { useMemo, useState } from 'react'
import { Bar, BarChart, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { fmt } from '../lib/api.js'
import { useFetch } from '../lib/useFetch.js'
import { ErrorNote, Rows, Section } from '../components/bits.jsx'

const TEAL = '#0D9488'

export default function Explain({ result, onNavigate }) {
  const global = useFetch(() => fetch('/api/explain/global').then((r) => r.json()), [])
  const [residues, setResidues] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const [sel, setSel] = useState(null)

  const sequence = result?.sequence
  const g = global.data

  async function explain() {
    if (!sequence) return
    setBusy(true); setError(null)
    try {
      const r = await fetch('/api/explain/residues', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sequence, threshold: result.threshold }),
      })
      if (!r.ok) throw new Error((await r.json()).detail)
      const data = await r.json()
      setResidues(data)
      setSel(data.probabilities.indexOf(Math.max(...data.probabilities)))
    } catch (e) { setError(e.message) } finally { setBusy(false) }
  }

  const waterfall = useMemo(() => {
    if (!residues || sel == null) return null
    return residues.families.map((f, k) => ({ family: f, value: residues.contributions[sel][k] }))
      .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
  }, [residues, sel])

  return (
    <Section kicker="Explainability" title="Why the model scored a residue the way it did">
      <ErrorNote error={global.error} what="the SHAP summary" />

      <div className="grid gap-6 lg:grid-cols-2">
        <div className="card">
          <h3 className="text-lg">What the model leans on overall</h3>
          <p className="mt-2 text-sm leading-relaxed text-ink-soft dark:text-night-mute">
            Share of total absolute SHAP contribution across {fmt.int(g?.sequence_model?.n_residues)} residues,
            for the sequence-only model the app runs.
          </p>
          {global.loading ? <Rows n={4} /> : g?.sequence_model && (
            <FamilyBars families={g.sequence_model.families} share={g.sequence_model.share} />
          )}
        </div>

        <div className="card">
          <h3 className="text-lg">The fused model, with structure</h3>
          <p className="mt-2 text-sm leading-relaxed text-ink-soft dark:text-night-mute">
            The research model also sees solvent accessibility and secondary structure. Accessibility
            is the strongest single interpretable feature it has.
          </p>
          {global.loading ? <Rows n={4} /> : g?.fused_model && (
            <FamilyBars families={g.fused_model.families} share={g.fused_model.share} compact />
          )}
        </div>
      </div>

      <div className="mt-8 card">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h3 className="text-lg">Per-residue explanation</h3>
            <p className="mt-1 text-sm text-ink-soft dark:text-night-mute">
              {sequence
                ? `For ${result.name ?? 'your sequence'} — ${fmt.int(sequence.length)} residues.`
                : 'Score a sequence first, then come back here.'}
            </p>
          </div>
          {sequence ? (
            <button className="btn-primary" onClick={explain} disabled={busy}>
              {busy ? 'Working…' : residues ? 'Recompute' : 'Explain this prediction'}
            </button>
          ) : (
            <button className="btn-ghost" onClick={() => onNavigate('predict')}>Go to prediction</button>
          )}
        </div>

        <ErrorNote error={error} what="the explanation" />

        {residues && (
          <div className="mt-6 grid gap-6 lg:grid-cols-[1fr_22rem]">
            <div>
              <label htmlFor="rsel" className="text-sm font-semibold">Residue</label>
              <select id="rsel" value={sel ?? 0} onChange={(e) => setSel(Number(e.target.value))}
                      className="mt-2 w-full rounded-xl2 border border-surface-line bg-white px-4 py-2 text-sm
                                 dark:border-night-line dark:bg-night-input">
                {residues.probabilities.map((p, i) => (
                  <option key={i} value={i}>
                    {residues.sequence[i]}{i + 1} — score {p.toFixed(3)}
                    {p >= residues.threshold ? ' (predicted binding)' : ''}
                  </option>
                ))}
              </select>

              <div className="mt-5 h-[260px] w-full text-ink-mute dark:text-night-mute">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={waterfall} layout="vertical" margin={{ left: 8, right: 24, top: 8, bottom: 8 }}>
                    <XAxis type="number" stroke="currentColor" fontSize={12} tickLine={false} />
                    <YAxis type="category" dataKey="family" width={150} stroke="currentColor"
                           fontSize={12} tickLine={false} axisLine={false} />
                    <Tooltip
                      content={({ active, payload }) => active && payload?.length ? (
                        <div className="rounded-lg border border-surface-line bg-white px-3 py-2 text-xs
                                        dark:border-night-line dark:bg-night-card">
                          {payload[0].payload.family}: {payload[0].value.toFixed(3)} log-odds
                        </div>
                      ) : null}
                    />
                    <Bar dataKey="value" radius={3}>
                      {waterfall.map((w, i) => (
                        <Cell key={i} fill={TEAL} fillOpacity={w.value >= 0 ? 0.95 : 0.4} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <p className="mt-2 text-xs leading-relaxed text-ink-mute dark:text-night-mute">
                Solid bars pushed the score up, faded bars pushed it down. Values are log-odds and add up
                exactly: starting point {fmt.dec(residues.bias_logodds)} plus these equals the model&apos;s
                output. This is XGBoost&apos;s own tree SHAP, so there is no sampling error.
              </p>
            </div>

            <div className="space-y-4">
              <div className="card !bg-surface-c dark:!bg-night-input">
                <p className="text-sm text-ink-soft dark:text-night-mute">Residue</p>
                <p className="font-display text-2xl">{residues.sequence[sel]}{sel + 1}</p>
                <p className="mt-2 text-sm">
                  Score <span className="font-mono">{residues.probabilities[sel].toFixed(4)}</span> —{' '}
                  {residues.probabilities[sel] >= residues.threshold ? 'predicted binding' : 'not predicted binding'}
                </p>
              </div>
              <p className="text-xs leading-relaxed text-ink-mute dark:text-night-mute">
                The ESM-2 block usually dominates, which is honest but not very interpretable: it is the
                language model&apos;s own description of the residue in its context. The composition and
                position blocks are the parts you can describe in words.
              </p>
            </div>
          </div>
        )}
      </div>
    </Section>
  )
}

function FamilyBars({ families, share, compact }) {
  const data = families.map((f, i) => ({ family: f, share: share[i] }))
    .sort((a, b) => b.share - a.share)
  return (
    <div className={`mt-4 w-full text-ink-mute dark:text-night-mute`} style={{ height: compact ? 260 : 220 }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} layout="vertical" margin={{ left: 8, right: 36, top: 4, bottom: 4 }}>
          <XAxis type="number" domain={[0, 'dataMax']} hide />
          <YAxis type="category" dataKey="family" width={compact ? 180 : 150} stroke="currentColor"
                 fontSize={11} tickLine={false} axisLine={false} />
          <Tooltip
            content={({ active, payload }) => active && payload?.length ? (
              <div className="rounded-lg border border-surface-line bg-white px-3 py-2 text-xs
                              dark:border-night-line dark:bg-night-card">
                {payload[0].payload.family}: {fmt.pct(payload[0].value)}
              </div>
            ) : null}
          />
          <Bar dataKey="share" fill={TEAL} radius={3} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}
