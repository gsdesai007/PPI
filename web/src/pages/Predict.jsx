import { useEffect, useMemo, useRef, useState } from 'react'
import { api, fmt } from '../lib/api.js'
import { useFetch } from '../lib/useFetch.js'
import { ErrorNote, Rows, Section } from '../components/bits.jsx'

const AA = 'ACDEFGHIKLMNPQRSTVWY'
const EXAMPLE = `>1f60_B  ubiquitin-conjugating enzyme, a benchmark test chain
PAAKSIVTLDVKPWDDETNLEEMVANVKAIEMEGLTWGAHQFIPIGFGIKKLQINCVVEDDKVSLDDLQQSIEEDEDHVQSTDIAAMQKL`

const STAGES = [
  'Reading the sequence',
  'Embedding with ESM-2 (this is the slow part)',
  'Scoring every residue with XGBoost',
  'Collecting the predicted sites',
]

export default function Predict({ seed, onResult, onNavigate }) {
  const [text, setText] = useState('')
  const [threshold, setThreshold] = useState(null)
  const [busy, setBusy] = useState(false)
  const [stage, setStage] = useState(0)
  const [error, setError] = useState(null)
  const [query, setQuery] = useState('')
  const timer = useRef()

  const overview = useFetch(() => api.overview(), [])
  const bench = useFetch(() => api.benchmarks({ q: query, limit: 25 }), [query])

  const defaultThr = overview.data?.models?.find((m) => m.split === 'protein' && m.kind === 'sequence')?.threshold
  useEffect(() => { if (threshold === null && defaultThr) setThreshold(defaultThr) }, [defaultThr, threshold])
  useEffect(() => { if (seed === 'example') setText(EXAMPLE); else if (seed) setText(seed) }, [seed])
  useEffect(() => () => clearInterval(timer.current), [])

  const clean = useMemo(() => {
    const body = text.startsWith('>') ? text.split('\n').slice(1).join('') : text
    return body.replace(/\s+/g, '').toUpperCase()
  }, [text])
  const bad = useMemo(() => [...new Set([...clean].filter((c) => !AA.includes(c)))], [clean])
  const tooShort = clean.length > 0 && clean.length < 20
  const tooLong = clean.length > 1500
  const ready = clean.length >= 20 && !bad.length && !tooLong && !busy

  async function run() {
    setBusy(true); setError(null); setStage(0)
    timer.current = setInterval(() => setStage((s) => Math.min(s + 1, STAGES.length - 1)), 1200)
    try {
      const r = await api.predict({ sequence: text, threshold })
      onResult(r)
      onNavigate('results')
    } catch (e) {
      setError(e.message)
    } finally {
      clearInterval(timer.current); setBusy(false)
    }
  }

  return (
    <Section kicker="Step one" title="Score a protein chain">
      <div className="grid gap-6 lg:grid-cols-[1.4fr_1fr]">
        <div className="space-y-4">
          <div className="card !p-0 overflow-hidden">
            <div className="flex items-center justify-between gap-3 border-b border-surface-line/70 px-5 py-3 dark:border-night-line">
              <span className="text-sm font-semibold">Sequence</span>
              <div className="flex gap-2">
                <button className="btn-ghost !px-3 !py-1.5 text-xs" onClick={() => setText(EXAMPLE)}>Use example</button>
                <button className="btn-ghost !px-3 !py-1.5 text-xs" onClick={() => setText('')} disabled={!text}>Clear</button>
              </div>
            </div>
            <label htmlFor="seq" className="sr-only">Protein sequence in FASTA format</label>
            <textarea
              id="seq" value={text} onChange={(e) => setText(e.target.value)} rows={12} spellCheck={false}
              placeholder={'>my protein\nMKTAYIAKQRQISFVKSHFSRQ…'}
              className="w-full resize-y bg-transparent p-5 font-mono text-sm leading-6 outline-none
                         placeholder:text-ink-mute dark:placeholder:text-night-mute"
            />
            <div className="flex flex-wrap items-center gap-x-5 gap-y-2 border-t border-surface-line/70 px-5 py-3 text-xs dark:border-night-line">
              <span className="tabular-nums text-ink-soft dark:text-night-mute">{fmt.int(clean.length)} residues</span>
              {bad.length > 0 && (
                <span className="font-medium text-bad">
                  not an amino acid: {bad.join(' ')}
                </span>
              )}
              {tooShort && <span className="text-warn">at least 20 residues needed</span>}
              {tooLong && <span className="text-bad">over the 1,500-residue limit for the demo</span>}
              {clean.length >= 20 && !bad.length && !tooLong && (
                <span className="text-ok">looks like a valid chain</span>
              )}
            </div>
          </div>

          <div className="card">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <label htmlFor="thr" className="text-sm font-semibold">Decision cut-off</label>
              <span className="font-mono text-sm tabular-nums">{Number(threshold ?? 0.23).toFixed(2)}</span>
            </div>
            <input
              id="thr" type="range" min="0.05" max="0.6" step="0.01"
              value={threshold ?? 0.23} onChange={(e) => setThreshold(Number(e.target.value))}
              className="mt-3 w-full accent-brand dark:accent-brand-light"
            />
            <p className="mt-2 text-xs leading-relaxed text-ink-mute dark:text-night-mute">
              A residue is called binding when its score passes this. Lower finds more real sites and
              more false ones; higher is stricter. {defaultThr != null && (
                <>The default {Number(defaultThr).toFixed(2)} was chosen on training proteins only —
                never on the test set.</>
              )}
            </p>
          </div>

          <ErrorNote error={error} what="the prediction" />

          <div className="flex items-center gap-4">
            <button className="btn-primary" onClick={run} disabled={!ready}>
              {busy ? 'Scoring…' : 'Run prediction'}
            </button>
            {busy && (
              <span className="text-sm text-ink-soft dark:text-night-mute" aria-live="polite">
                {STAGES[stage]}…
              </span>
            )}
          </div>
          {busy && (
            <p className="text-xs text-ink-mute dark:text-night-mute">
              The first run of a session loads ESM-2 and takes about 45 seconds. Later ones are quick.
            </p>
          )}
        </div>

        <div>
          <h3 className="mb-3 text-lg">Or pick a benchmark protein</h3>
          <input
            value={query} onChange={(e) => setQuery(e.target.value)}
            placeholder="Search by id or dataset…" aria-label="Search benchmark proteins"
            className="w-full rounded-full border border-surface-line bg-white px-4 py-2 text-sm outline-none
                       focus:border-brand-accent dark:border-night-line dark:bg-night-input"
          />
          <ErrorNote error={bench.error} what="the benchmark list" />
          {bench.loading ? <Rows n={6} /> : (
            <div className="mt-3 max-h-[26rem] overflow-y-auto rounded-xl2 border border-surface-line/70 dark:border-night-line">
              {bench.data?.items?.map((p) => (
                <button
                  key={p.protein_id}
                  onClick={() => onNavigate('results', { benchmark: p.protein_id })}
                  className="flex w-full items-center justify-between gap-3 border-b border-surface-line/40
                             px-4 py-2.5 text-left text-sm last:border-0 hover:bg-surface-c
                             dark:border-night-line/60 dark:hover:bg-night-input"
                >
                  <span className="font-mono">{p.protein_id}</span>
                  <span className="text-xs text-ink-mute dark:text-night-mute">
                    {p.dataset} · {p.length} aa · {p.split}
                  </span>
                </button>
              ))}
            </div>
          )}
          <p className="mt-3 text-xs leading-relaxed text-ink-mute dark:text-night-mute">
            Benchmark proteins open instantly with their stored predictions and their experimental
            labels, so you can see where the model was right and where it was not. The 70 test
            chains are the honest ones — the rest were used in training.
          </p>
        </div>
      </div>
    </Section>
  )
}
