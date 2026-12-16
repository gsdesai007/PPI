import { useState } from 'react'
import {
  Area, AreaChart, CartesianGrid, Line, LineChart, ReferenceDot, ResponsiveContainer,
  Tooltip, XAxis, YAxis,
} from 'recharts'
import { fmt } from '../lib/api.js'
import { useFetch } from '../lib/useFetch.js'
import { ErrorNote, Rows, Section, Stat } from '../components/bits.jsx'

const TEAL = '#0D9488'
const RUST = '#9C573A'
const TABS = [
  { id: 'roc', label: 'ROC curve' },
  { id: 'pr', label: 'Precision–recall' },
  { id: 'confusion', label: 'Confusion matrix' },
  { id: 'threshold', label: 'Cut-off' },
]

export default function Performance() {
  const [split, setSplit] = useState('protein')
  const [tab, setTab] = useState('roc')
  const [thr, setThr] = useState(null)

  const perf = useFetch(
    () => fetch(`/api/performance?split=${split}${thr != null ? `&threshold=${thr}` : ''}`)
      .then((r) => (r.ok ? r.json() : r.json().then((j) => Promise.reject(new Error(j.detail))))),
    [split, thr],
  )
  const d = perf.data
  const axis = { stroke: 'currentColor', fontSize: 12, tickLine: false }
  const grid = <CartesianGrid strokeDasharray="3 3" className="stroke-surface-line/60 dark:stroke-night-line" />

  return (
    <Section
      kicker="Model performance"
      title="How well it actually does"
      aside={
        <div className="flex rounded-full border border-surface-line p-1 dark:border-night-line">
          {['protein', 'paper'].map((s) => (
            <button key={s} onClick={() => { setSplit(s); setThr(null) }}
                    className={`rounded-full px-4 py-1.5 text-xs font-semibold transition-colors ${
                      split === s ? 'bg-brand text-white dark:bg-brand-light dark:text-brand-onDark'
                                  : 'text-ink-soft dark:text-night-mute'}`}>
              {s === 'protein' ? 'Unseen proteins' : "Paper's split"}
            </button>
          ))}
        </div>
      }
    >
      <ErrorNote error={perf.error} what="the performance data" />

      {d && (
        <p className="mb-6 max-w-3xl rounded-xl2 border border-surface-line/70 bg-surface-c px-5 py-3 text-sm
                      leading-relaxed text-ink-soft dark:border-night-line dark:bg-night-input dark:text-night-mute">
          <strong className="text-ink dark:text-night-text">{d.split_info.name}.</strong>{' '}
          {d.split_info.description}
        </p>
      )}

      <div className="mb-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat loading={perf.loading} label="MCC" value={fmt.dec(d?.headline?.metrics?.mcc)} tone="brand"
              note={`Published best: ${fmt.dec(d?.paper?.mcc)}. Zero means no better than chance.`} />
        <Stat loading={perf.loading} label="F1" value={fmt.dec(d?.headline?.metrics?.f1)}
              note={`Published best: ${fmt.dec(d?.paper?.f1)}.`} />
        <Stat loading={perf.loading} label="PR-AUC" value={fmt.dec(d?.pr_auc)}
              note={`A model guessing at random would score ${fmt.dec(d?.positive_rate)}, the binding rate.`} />
        <Stat loading={perf.loading} label="Accuracy" value={fmt.dec(d?.headline?.metrics?.accuracy)}
              note={`Predicting "nothing binds" scores ${fmt.dec(d?.all_negative?.accuracy)} here, which is why accuracy is not the headline.`} />
      </div>

      <div className="card !p-0">
        <div className="flex flex-wrap gap-1 border-b border-surface-line/70 p-2 dark:border-night-line">
          {TABS.map((t) => (
            <button key={t.id} onClick={() => setTab(t.id)}
                    className={`rounded-full px-4 py-2 text-sm font-medium transition-colors ${
                      tab === t.id ? 'bg-surface-c text-ink dark:bg-night-input dark:text-night-text'
                                   : 'text-ink-soft hover:bg-surface-c/60 dark:text-night-mute dark:hover:bg-night-input/60'}`}>
              {t.label}
            </button>
          ))}
        </div>

        <div className="p-6">
          {perf.loading || !d ? <Rows n={6} /> : (
            <>
              {tab === 'roc' && (
                <Chart caption={`Area under the curve: ${fmt.dec(d.roc_auc)}. The diagonal is random guessing. This measures ranking only — it does not depend on where the cut-off sits.`}>
                  <LineChart data={d.roc} margin={{ top: 8, right: 16, bottom: 24, left: 8 }}>
                    {grid}
                    <XAxis dataKey="fpr" type="number" domain={[0, 1]} {...axis}
                           label={{ value: 'False positive rate', position: 'insideBottom', offset: -12, fontSize: 12 }} />
                    <YAxis domain={[0, 1]} {...axis}
                           label={{ value: 'True positive rate', angle: -90, position: 'insideLeft', fontSize: 12 }} />
                    <Tooltip content={<Tip />} />
                    <Line type="monotone" dataKey="tpr" stroke={TEAL} strokeWidth={2.4} dot={false} />
                  </LineChart>
                </Chart>
              )}

              {tab === 'pr' && (
                <Chart caption={`Area under the curve: ${fmt.dec(d.pr_auc)}. A random model would sit flat at ${fmt.dec(d.positive_rate)}, the fraction of residues that bind. This is the honest curve for rare classes.`}>
                  <AreaChart data={d.pr} margin={{ top: 8, right: 16, bottom: 24, left: 8 }}>
                    {grid}
                    <XAxis dataKey="recall" type="number" domain={[0, 1]} {...axis}
                           label={{ value: 'Recall', position: 'insideBottom', offset: -12, fontSize: 12 }} />
                    <YAxis domain={[0, 1]} {...axis}
                           label={{ value: 'Precision', angle: -90, position: 'insideLeft', fontSize: 12 }} />
                    <Tooltip content={<Tip />} />
                    <Area type="monotone" dataKey="precision" stroke={TEAL} fill={TEAL} fillOpacity={0.14} strokeWidth={2.4} />
                  </AreaChart>
                </Chart>
              )}

              {tab === 'confusion' && <Confusion d={d} thr={thr ?? d.threshold} onThr={setThr} />}

              {tab === 'threshold' && (
                <>
                  <Chart caption="Precision and recall pull against each other: raising the cut-off finds fewer sites but is right more often. MCC balances both, and its peak is where the cut-off was set — on training data, never here.">
                    <LineChart data={d.threshold_sweep} margin={{ top: 8, right: 16, bottom: 24, left: 8 }}>
                      {grid}
                      <XAxis dataKey="threshold" type="number" domain={['dataMin', 'dataMax']} {...axis}
                             label={{ value: 'Cut-off', position: 'insideBottom', offset: -12, fontSize: 12 }} />
                      <YAxis domain={[0, 1]} {...axis} />
                      <Tooltip content={<Tip />} />
                      <Line type="monotone" dataKey="precision" stroke={TEAL} strokeWidth={2.2} dot={false} />
                      <Line type="monotone" dataKey="recall" stroke={RUST} strokeWidth={2.2} dot={false} />
                    </LineChart>
                  </Chart>
                  <div className="mt-2 flex gap-5 text-xs text-ink-mute dark:text-night-mute">
                    <Legend colour={TEAL}>precision</Legend>
                    <Legend colour={RUST}>recall</Legend>
                  </div>
                  <Chart className="mt-8" caption={`MCC peaks near ${fmt.dec(bestThr(d.threshold_sweep), 2)}. The model ships with ${fmt.dec(d.model_threshold, 2)}, chosen on training proteins.`}>
                    <LineChart data={d.threshold_sweep} margin={{ top: 8, right: 16, bottom: 24, left: 8 }}>
                      {grid}
                      <XAxis dataKey="threshold" type="number" domain={['dataMin', 'dataMax']} {...axis}
                             label={{ value: 'Cut-off', position: 'insideBottom', offset: -12, fontSize: 12 }} />
                      <YAxis {...axis} />
                      <Tooltip content={<Tip />} />
                      <Line type="monotone" dataKey="mcc" stroke={TEAL} strokeWidth={2.4} dot={false} />
                      {d.model_threshold != null && (
                        <ReferenceDot x={d.model_threshold} y={mccAt(d.threshold_sweep, d.model_threshold)}
                                      r={5} fill={RUST} stroke="none" />
                      )}
                    </LineChart>
                  </Chart>
                </>
              )}
            </>
          )}
        </div>
      </div>

      {d && (
        <div className="mt-8 grid gap-4 lg:grid-cols-2">
          <div className="card">
            <h3 className="text-lg">Against the published work</h3>
            <table className="mt-4 w-full text-sm">
              <thead className="text-left text-xs uppercase tracking-wide text-ink-mute dark:text-night-mute">
                <tr><th className="pb-2 font-medium">Model</th><th className="pb-2 text-right font-medium">Accuracy</th>
                  <th className="pb-2 text-right font-medium">MCC</th><th className="pb-2 text-right font-medium">F1</th></tr>
              </thead>
              <tbody>
                <Cmp name={d.paper.citation} m={d.paper} />
                <Cmp name="Samyoga, fused (with structure)" m={d.headline?.metrics} strong />
                <Cmp name="Samyoga, sequence only" m={d.sequence_model?.metrics} />
                <Cmp name='"Nothing binds"' m={d.all_negative} />
              </tbody>
            </table>
            <p className="mt-3 text-xs leading-relaxed text-ink-mute dark:text-night-mute">
              The published figures come from the random residue split. Comparing them with the
              protein-level column is comparing two different exams — switch the toggle above to
              compare like with like.
            </p>
          </div>
          <div className="card">
            <h3 className="text-lg">What these numbers rest on</h3>
            <ul className="mt-3 space-y-2 text-sm leading-relaxed text-ink-soft dark:text-night-mute">
              <li>· {fmt.int(d.n_residues)} test residues, {fmt.pct(d.positive_rate)} of them binding.</li>
              <li>· The cut-off was chosen on training data only, never on this test set.</li>
              <li>· Model: <span className="font-mono">{d.model}</span>, {fmt.int(d.headline?.n_features)} features.</li>
              <li>· {d.headline?.averaged_over_seeds ? 'Averaged over three seeds.' : 'Single trained model.'}</li>
            </ul>
          </div>
        </div>
      )}
    </Section>
  )
}

function bestThr(sweep) { return sweep.reduce((a, b) => (b.mcc > a.mcc ? b : a), sweep[0]).threshold }
function mccAt(sweep, t) {
  return sweep.reduce((a, b) => (Math.abs(b.threshold - t) < Math.abs(a.threshold - t) ? b : a), sweep[0]).mcc
}

function Chart({ children, caption, className = '' }) {
  return (
    <figure className={className}>
      <div className="h-[340px] w-full text-ink-mute dark:text-night-mute">
        <ResponsiveContainer width="100%" height="100%">{children}</ResponsiveContainer>
      </div>
      {caption && <figcaption className="mt-3 max-w-3xl text-sm leading-relaxed text-ink-soft dark:text-night-mute">{caption}</figcaption>}
    </figure>
  )
}

function Tip({ active, payload, label }) {
  if (!active || !payload?.length) return null
  return (
    <div className="rounded-lg border border-surface-line bg-white px-3 py-2 text-xs shadow-lg
                    dark:border-night-line dark:bg-night-card">
      <p className="font-mono text-ink-mute dark:text-night-mute">{Number(label).toFixed(3)}</p>
      {payload.map((p) => (
        <p key={p.dataKey} style={{ color: p.color }} className="font-medium capitalize">
          {p.dataKey}: {Number(p.value).toFixed(3)}
        </p>
      ))}
    </div>
  )
}

function Legend({ colour, children }) {
  return <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full" style={{ background: colour }} />{children}</span>
}

function Cmp({ name, m, strong }) {
  if (!m) return null
  return (
    <tr className="border-t border-surface-line/50 dark:border-night-line/60">
      <td className={`py-2 pr-3 ${strong ? 'font-semibold' : ''}`}>{name}</td>
      <td className="py-2 text-right tabular-nums">{fmt.dec(m.accuracy)}</td>
      <td className={`py-2 text-right tabular-nums ${strong ? 'font-semibold text-brand dark:text-brand-light' : ''}`}>{fmt.dec(m.mcc)}</td>
      <td className="py-2 text-right tabular-nums">{fmt.dec(m.f1)}</td>
    </tr>
  )
}

function Confusion({ d, thr, onThr }) {
  const c = d.confusion
  const cells = [
    { k: 'tp', label: 'Found a real site', v: c.tp, good: true },
    { k: 'fp', label: 'False alarm', v: c.fp, good: false },
    { k: 'fn', label: 'Missed a real site', v: c.fn, good: false },
    { k: 'tn', label: 'Correctly left alone', v: c.tn, good: true },
  ]
  const max = Math.max(...cells.map((x) => x.v))
  return (
    <div className="grid gap-6 lg:grid-cols-[22rem_1fr]">
      <div>
        <div className="grid grid-cols-2 gap-2">
          {cells.map((x) => (
            <div key={x.k} className="rounded-xl2 border border-surface-line/70 p-4 dark:border-night-line"
                 style={{ background: `${x.good ? 'rgba(13,148,136,' : 'rgba(156,87,58,'}${0.06 + (x.v / max) * 0.22})` }}>
              <p className="font-display text-2xl tabular-nums">{fmt.int(x.v)}</p>
              <p className="mt-1 text-xs leading-snug text-ink-soft dark:text-night-mute">{x.label}</p>
            </div>
          ))}
        </div>
        <label htmlFor="cthr" className="mt-5 flex items-baseline justify-between text-sm font-semibold">
          Cut-off <span className="font-mono tabular-nums">{Number(thr).toFixed(2)}</span>
        </label>
        <input id="cthr" type="range" min="0.03" max="0.8" step="0.01" value={thr}
               onChange={(e) => onThr(Number(e.target.value))}
               className="mt-2 w-full accent-brand dark:accent-brand-light" />
        <button className="mt-2 text-xs font-semibold text-brand hover:underline dark:text-brand-light"
                onClick={() => onThr(null)}>
          Back to the model&apos;s own cut-off ({fmt.dec(d.model_threshold, 2)})
        </button>
      </div>
      <div className="text-sm leading-relaxed text-ink-soft dark:text-night-mute">
        <p>
          Move the cut-off and watch the trade. At <span className="font-mono">{Number(thr).toFixed(2)}</span> the
          model finds <strong className="text-ink dark:text-night-text">{fmt.int(c.tp)}</strong> of{' '}
          {fmt.int(c.tp + c.fn)} real binding residues ({fmt.pct(c.recall)} recall), and{' '}
          {fmt.pct(c.precision)} of what it flags is genuine.
        </p>
        <p className="mt-3">
          Accuracy here is {fmt.dec(c.accuracy)} — but a model that flagged nothing at all would score{' '}
          {fmt.dec(d.all_negative.accuracy)}, because only {fmt.pct(d.positive_rate)} of residues bind. MCC,
          at {fmt.dec(c.mcc)}, is the number that actually distinguishes the two.
        </p>
        <p className="mt-3 text-xs">
          Changing the slider changes only what you are looking at. The shipped model keeps the cut-off
          that was chosen on training proteins.
        </p>
      </div>
    </div>
  )
}
