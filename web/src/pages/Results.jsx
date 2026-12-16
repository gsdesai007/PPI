import { useMemo, useState } from 'react'
import { fmt } from '../lib/api.js'
import { ResidueMap } from '../components/ResidueMap.jsx'
import { Section, Stat } from '../components/bits.jsx'

export default function Results({ result, onNavigate }) {
  const [sel, setSel] = useState(null)

  if (!result) {
    return (
      <Section>
        <div className="card text-center">
          <h2 className="text-2xl">Nothing scored yet</h2>
          <p className="mt-2 text-ink-soft dark:text-night-mute">Run a prediction, or open a benchmark protein.</p>
          <button className="btn-primary mt-6" onClick={() => onNavigate('predict')}>Go to prediction</button>
        </div>
      </Section>
    )
  }

  const { sequence, probabilities, labels, threshold } = result
  const name = result.name ?? result.protein_id
  const nPred = result.n_predicted ?? probabilities.filter((p) => p >= threshold).length
  const top = useMemo(
    () => probabilities.map((p, i) => ({ i, p, aa: sequence[i], truth: labels?.[i] === 1 }))
      .sort((a, b) => b.p - a.p).slice(0, 8),
    [probabilities, sequence, labels],
  )
  const agreement = useMemo(() => {
    if (!labels) return null
    let tp = 0, fp = 0, fn = 0
    probabilities.forEach((p, i) => {
      const hit = p >= threshold, real = labels[i] === 1
      if (hit && real) tp++; else if (hit) fp++; else if (real) fn++
    })
    return { tp, fp, fn }
  }, [probabilities, labels, threshold])

  function download(kind) {
    const rows = ['position,residue,probability,predicted' + (labels ? ',experimental' : '')]
    probabilities.forEach((p, i) => rows.push(
      `${i + 1},${sequence[i]},${p},${p >= threshold ? 1 : 0}` + (labels ? `,${labels[i]}` : ''),
    ))
    const blob = kind === 'csv'
      ? new Blob([rows.join('\n')], { type: 'text/csv' })
      : new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = `${name}-samyoga.${kind}`
    a.click()
    URL.revokeObjectURL(a.href)
  }

  return (
    <Section
      kicker="Prediction"
      title={name}
      aside={
        <div className="flex gap-2">
          <button className="btn-ghost" onClick={() => download('csv')}>Export CSV</button>
          <button className="btn-ghost" onClick={() => download('json')}>Export JSON</button>
          {result.stored && (
            <button className="btn-ghost" onClick={() => onNavigate('structure', { benchmark: name })}>
              View in 3D
            </button>
          )}
        </div>
      }
    >
      <div className="mb-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="Residues" value={fmt.int(sequence.length)} />
        <Stat label="Predicted binding" value={fmt.int(nPred)} tone="brand"
              note={`${fmt.pct(nPred / sequence.length, 0)} of the chain, at cut-off ${threshold.toFixed(2)}`} />
        <Stat label="Strongest score" value={fmt.dec(Math.max(...probabilities))}
              note="A score is the model's probability that the residue sits on an interface." />
        {agreement ? (
          <Stat label="Agreement with experiment" value={`${agreement.tp} of ${agreement.tp + agreement.fn}`}
                note={`${agreement.fp} predicted sites were not confirmed. These labels exist because this is a benchmark chain.`} />
        ) : (
          <Stat label="Model" value="Sequence only"
                note="A pasted chain has no structure, so accessibility features cannot be used." />
        )}
      </div>

      {result.model_note && (
        <p className="mb-6 rounded-xl2 border border-surface-line/70 bg-surface-c px-5 py-3 text-sm
                      text-ink-soft dark:border-night-line dark:bg-night-input dark:text-night-mute">
          {result.model_note}
        </p>
      )}

      <div className="grid gap-6 lg:grid-cols-[1fr_20rem]">
        <div className="card">
          <h3 className="mb-4 text-lg">Residue map</h3>
          <ResidueMap sequence={sequence} probabilities={probabilities} labels={labels}
                      threshold={threshold} selected={sel} onSelect={setSel} />
        </div>

        <div className="space-y-4">
          <div className="card">
            <h3 className="text-lg">{sel == null ? 'Pick a residue' : `${sequence[sel]}${sel + 1}`}</h3>
            {sel == null ? (
              <p className="mt-2 text-sm text-ink-soft dark:text-night-mute">
                Click any tile in the map to see its score.
              </p>
            ) : (
              <dl className="mt-3 space-y-2 text-sm">
                <Row k="Score" v={fmt.dec(probabilities[sel], 4)} />
                <Row k="Call" v={probabilities[sel] >= threshold ? 'binding' : 'not binding'} />
                <Row k="Rank in chain" v={`#${probabilities.filter((p) => p > probabilities[sel]).length + 1} of ${sequence.length}`} />
                {labels && <Row k="Experiment" v={labels[sel] === 1 ? 'confirmed binding' : 'not an interface residue'} />}
              </dl>
            )}
          </div>

          <div className="card">
            <h3 className="mb-3 text-lg">Strongest sites</h3>
            <ul className="space-y-1.5">
              {top.map((t) => (
                <li key={t.i}>
                  <button onClick={() => setSel(t.i)}
                          className="flex w-full items-center justify-between gap-2 rounded-lg px-2 py-1.5
                                     text-sm hover:bg-surface-c dark:hover:bg-night-input">
                    <span className="font-mono">{t.aa}{t.i + 1}</span>
                    <span className="flex items-center gap-2">
                      {t.truth && <span className="text-xs" style={{ color: '#9C573A' }}>confirmed</span>}
                      <span className="tabular-nums">{t.p.toFixed(3)}</span>
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          </div>

          <button className="btn-ghost w-full" onClick={() => onNavigate('explain', { sequence })}>
            Why these residues?
          </button>
        </div>
      </div>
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
