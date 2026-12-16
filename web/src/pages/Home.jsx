import { useState } from 'react'
import { api, fmt } from '../lib/api.js'
import { useFetch } from '../lib/useFetch.js'
import { Ribbon } from '../components/Ribbon.jsx'
import { ErrorNote, Rows, Section, Stat } from '../components/bits.jsx'

export default function Home({ onNavigate, onSeed }) {
  const overview = useFetch(() => api.overview(), [])
  const showcase = useFetch(() => fetch('/api/showcase').then((r) => r.json()), [])
  const bench = useFetch(() => api.benchmarks({ limit: 8, split: 'test' }), [])
  const hist = useFetch(() => api.history(4), [])
  const [seq, setSeq] = useState('')

  const o = overview.data
  const strict = o?.models?.find((m) => m.split === 'protein' && m.kind === 'fused')
  const paper = o?.models?.find((m) => m.split === 'paper' && m.kind === 'fused')

  const start = () => { onSeed?.(seq); onNavigate('predict') }

  return (
    <div className="pb-20">
      {/* ------------------------------------------------------------------ hero */}
      <section className="relative overflow-hidden">
        <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(60%_60%_at_80%_10%,theme(colors.brand.light/.22),transparent)]" />
        <div className="relative mx-auto grid w-full max-w-6xl items-center gap-10 px-6 pb-4 pt-14 lg:grid-cols-[1fr_1fr] lg:pt-20">
          <div className="animate-rise">
            <span className="chip mb-5">
              <span className="h-1.5 w-1.5 rounded-full bg-brand-accent" />
              Protein–protein interface prediction
            </span>
            <h1 className="max-w-[16ch] text-balance text-4xl leading-[1.08] sm:text-5xl lg:text-[3.4rem]">
              Find where a protein binds,
              <span className="block text-brand dark:text-brand-light">from its sequence alone.</span>
            </h1>
            <p className="mt-5 max-w-xl text-pretty text-lg leading-relaxed text-ink-soft dark:text-night-mute">
              Samyoga reads a chain with a protein language model and scores every residue for how
              likely it is to sit on an interface — no structure required.
            </p>

            <div className="mt-7 rounded-xl2 border border-surface-line/70 bg-white/80 p-2 shadow-sm backdrop-blur dark:border-night-line dark:bg-night-card/80">
              <label htmlFor="hero-seq" className="sr-only">Protein sequence</label>
              <textarea
                id="hero-seq"
                value={seq}
                onChange={(e) => setSeq(e.target.value)}
                rows={3}
                spellCheck={false}
                placeholder="Paste a FASTA sequence, or just the amino acids…"
                className="w-full resize-none bg-transparent p-3 font-mono text-sm outline-none
                           placeholder:text-ink-mute dark:placeholder:text-night-mute"
              />
              <div className="flex flex-wrap items-center justify-between gap-3 px-3 pb-2">
                <span className="text-xs text-ink-mute dark:text-night-mute">
                  {seq.replace(/[^A-Za-z]/g, '').length || 0} letters
                </span>
                <div className="flex gap-2">
                  <button className="btn-ghost" onClick={() => { onSeed?.('example'); onNavigate('predict') }}>
                    Try an example
                  </button>
                  <button className="btn-primary" onClick={start}>Start a prediction</button>
                </div>
              </div>
            </div>
          </div>

          <div className="animate-rise text-ink-soft dark:text-night-mute">
            {showcase.error
              ? <ErrorNote error={showcase.error} what="the example protein" />
              : <Ribbon data={showcase.data} className="h-[400px]" />}
          </div>
        </div>
      </section>

      {/* ------------------------------------------------------------- how it works */}
      <Section kicker="How it works" title="Four steps, about a second a protein">
        {overview.loading ? <Rows n={2} /> : (
          <ol className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {(o?.pipeline ?? []).slice(0, 4).map((s, i) => (
              <li key={s.step} className="card animate-rise" style={{ animationDelay: `${i * 60}ms` }}>
                <span className="font-mono text-xs text-brand dark:text-brand-light">0{i + 1}</span>
                <h3 className="mt-1 text-lg">{s.step}</h3>
                <p className="mt-1.5 text-sm leading-relaxed text-ink-soft dark:text-night-mute">{s.detail}</p>
              </li>
            ))}
          </ol>
        )}
      </Section>

      {/* ----------------------------------------------------------------- numbers */}
      <Section
        kicker="Where it stands"
        title="Measured against the published benchmark"
        aside={
          <button className="btn-ghost" onClick={() => onNavigate('performance')}>
            See all metrics
          </button>
        }
      >
        <ErrorNote error={overview.error} what="the model metrics" />
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <Stat
            loading={overview.loading}
            label="MCC, unseen proteins"
            value={fmt.dec(strict?.metrics?.mcc)}
            tone="brand"
            note={`Published best: ${fmt.dec(o?.paper?.mcc)}. Measured on ${fmt.int(o?.benchmark?.test_proteins)} proteins held back whole.`}
          />
          <Stat
            loading={overview.loading}
            label="MCC, paper's protocol"
            value={fmt.dec(paper?.metrics?.mcc)}
            note="The same model under the random residue split the paper used. That split inflates every score, so both are shown."
          />
          <Stat
            loading={overview.loading}
            label="Benchmark proteins"
            value={fmt.int(o?.benchmark?.proteins)}
            note={`${fmt.int(o?.benchmark?.train_proteins)} for training, ${fmt.int(o?.benchmark?.test_proteins)} held out. ${fmt.int(o?.benchmark?.residues)} residues in all.`}
          />
          <Stat
            loading={overview.loading}
            label="Residues that bind"
            value={fmt.pct(o?.benchmark?.positive_rate)}
            note="Only about one residue in seven sits on an interface, which is why accuracy alone is a poor measure here."
          />
        </div>
      </Section>

      {/* ------------------------------------------------------------ recent + data */}
      <Section className="grid gap-10 lg:grid-cols-2">
        <div>
          <h2 className="mb-4 text-2xl">Recent predictions</h2>
          {hist.loading ? <Rows n={3} /> : hist.data?.items?.length ? (
            <ul className="space-y-3">
              {hist.data.items.map((h, i) => (
                <li key={i}>
                  <button
                    onClick={() => onNavigate('history')}
                    className="card flex w-full items-center justify-between gap-4 text-left transition hover:border-brand-accent/60"
                  >
                    <span className="min-w-0">
                      <span className="block truncate font-medium">{h.name}</span>
                      <span className="block text-xs text-ink-mute dark:text-night-mute">
                        {fmt.int(h.length)} residues · {new Date(h.created).toLocaleString()}
                      </span>
                    </span>
                    <span className="chip shrink-0">{h.n_predicted} sites</span>
                  </button>
                </li>
              ))}
            </ul>
          ) : (
            <div className="card text-center">
              <p className="text-ink-soft dark:text-night-mute">No predictions yet.</p>
              <button className="btn-primary mt-4" onClick={() => onNavigate('predict')}>
                Make the first one
              </button>
            </div>
          )}
        </div>

        <div>
          <h2 className="mb-4 text-2xl">Held-out test proteins</h2>
          <ErrorNote error={bench.error} what="the benchmark list" />
          {bench.loading ? <Rows n={5} /> : (
            <div className="card overflow-hidden !p-0">
              <table className="w-full text-sm">
                <thead className="border-b border-surface-line/70 text-left text-xs uppercase tracking-wide
                                  text-ink-mute dark:border-night-line dark:text-night-mute">
                  <tr>
                    <th className="px-5 py-3 font-medium">Protein</th>
                    <th className="px-5 py-3 font-medium">Dataset</th>
                    <th className="px-5 py-3 text-right font-medium">Residues</th>
                    <th className="px-5 py-3 text-right font-medium">Binding</th>
                  </tr>
                </thead>
                <tbody>
                  {bench.data?.items?.map((p) => (
                    <tr key={p.protein_id} className="border-b border-surface-line/40 last:border-0 dark:border-night-line/60">
                      <td className="px-5 py-2.5 font-mono">{p.protein_id}</td>
                      <td className="px-5 py-2.5 text-ink-soft dark:text-night-mute">{p.dataset}</td>
                      <td className="px-5 py-2.5 text-right tabular-nums">{fmt.int(p.length)}</td>
                      <td className="px-5 py-2.5 text-right tabular-nums">{fmt.pct(p.pos_rate, 0)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <div className="px-5 py-3">
                <button className="text-sm font-semibold text-brand hover:underline dark:text-brand-light"
                        onClick={() => onNavigate('predict')}>
                  Browse all {fmt.int(o?.benchmark?.proteins)} benchmark proteins →
                </button>
              </div>
            </div>
          )}
        </div>
      </Section>

      {/* -------------------------------------------------------------------- data */}
      <Section kicker="The data" title="Where the labels come from">
        <div className="grid gap-4 lg:grid-cols-3">
          <div className="card lg:col-span-2">
            <h3 className="text-lg">{o?.benchmark?.source ?? 'DeepPPISP benchmark'}</h3>
            <p className="mt-2 text-sm leading-relaxed text-ink-soft dark:text-night-mute">
              Interface residues are taken from solved structures of protein complexes: a residue counts
              as binding if it becomes buried when its partner docks. The three datasets are kept separate
              so results can be compared with published work.
            </p>
            <div className="mt-4 flex flex-wrap gap-2">
              {Object.entries(o?.benchmark?.datasets ?? {}).map(([k, v]) => (
                <span key={k} className="chip">{k}: {v} chains</span>
              ))}
            </div>
          </div>
          {o?.merged_corpus && (
            <div className="card">
              <h3 className="text-lg">Wider corpus</h3>
              <p className="mt-2 text-sm leading-relaxed text-ink-soft dark:text-night-mute">
                {fmt.int(o.merged_corpus.unique_sequences)} unique chains and{' '}
                {fmt.int(o.merged_corpus.residues)} labelled residues merged from{' '}
                {o.merged_corpus.sources.join(', ')} — used for independent testing, not for the
                headline numbers above.
              </p>
            </div>
          )}
        </div>
      </Section>

      <footer className="mx-auto w-full max-w-6xl border-t border-surface-line/70 px-6 py-10
                         text-sm text-ink-mute dark:border-night-line dark:text-night-mute">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <p>
            <span className="font-display text-base text-ink dark:text-night-text">
              Sam<span className="text-brand dark:text-brand-light">yoga</span>
            </span>
            {' '}— residue-level protein–protein interface prediction.
          </p>
          <p className="max-w-md text-xs leading-relaxed">
            Benchmark: {o?.benchmark?.source}. Compared against {o?.paper?.citation}.
          </p>
        </div>
      </footer>
    </div>
  )
}
