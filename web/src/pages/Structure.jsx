import { useEffect, useRef, useState } from 'react'
import { useFetch } from '../lib/useFetch.js'
import { ErrorNote, Rows, Section } from '../components/bits.jsx'

const MODES = [
  { id: 'prediction', label: 'Colour by prediction' },
  { id: 'experiment', label: 'Colour by experiment' },
  { id: 'both', label: 'Agreement' },
]

/** Loads 3Dmol once, from the copy served with the app (web/public/3Dmol-min.js). */
function use3Dmol() {
  const [ready, setReady] = useState(() => typeof window !== 'undefined' && !!window.$3Dmol)
  useEffect(() => {
    if (window.$3Dmol) return setReady(true)
    const existing = document.querySelector('script[data-3dmol]')
    const s = existing ?? Object.assign(document.createElement('script'), {
      src: '/3Dmol-min.js', async: true,
    })
    s.dataset.dmol = '1'
    const done = () => setReady(!!window.$3Dmol)
    s.addEventListener('load', done)
    if (!existing) document.head.appendChild(s)
    return () => s.removeEventListener('load', done)
  }, [])
  return ready
}

export default function Structure({ benchmark, onNavigate }) {
  const list = useFetch(() => fetch('/api/structures').then((r) => r.json()), [])
  const [pid, setPid] = useState(benchmark ?? null)
  const [mode, setMode] = useState('prediction')
  const [style, setStyle] = useState('cartoon')
  const ready = use3Dmol()
  const box = useRef(null)
  const viewer = useRef(null)

  useEffect(() => {
    if (!pid && list.data?.available?.length) setPid(benchmark ?? list.data.available[0])
  }, [list.data, benchmark, pid])

  const data = useFetch(
    () => (pid ? fetch(`/api/structure/${pid}`).then((r) => {
      if (!r.ok) return r.json().then((j) => Promise.reject(new Error(j.detail)))
      return r.json()
    }) : Promise.resolve(null)),
    [pid],
  )

  useEffect(() => {
    if (!ready || !data.data || !box.current) return
    const { pdb, probabilities, labels, threshold } = data.data
    const v = viewer.current ?? window.$3Dmol.createViewer(box.current, { backgroundAlpha: 0 })
    viewer.current = v
    v.clear()
    v.addModel(pdb, 'pdb')

    // src/structure_assets.py renumbers the stored chain 1..n in sequence order, so residue
    // i of the prediction is residue i+1 of the structure. No other mapping is needed.
    const colourFor = (idx) => {
      const p = probabilities[idx] ?? 0
      const hit = p >= threshold
      const real = labels?.[idx] === 1
      if (mode === 'experiment') return real ? '#9C573A' : '#C9D2D0'
      if (mode === 'both') {
        if (hit && real) return '#0D9488'
        if (hit) return '#F0A678'
        if (real) return '#9C573A'
        return '#C9D2D0'
      }
      if (!hit) return '#C9D2D0'
      const t = Math.min(1, (p - threshold) / Math.max(1e-6, 1 - threshold))
      return `rgb(${Math.round(160 - 147 * t)},${Math.round(210 - 62 * t)},${Math.round(205 - 69 * t)})`
    }

    const base = style === 'surface' ? { cartoon: { color: '#C9D2D0' } } : { cartoon: { color: '#C9D2D0' } }
    v.setStyle({}, base)
    const byColour = {}
    probabilities.forEach((_, i) => {
      ;(byColour[colourFor(i)] ??= []).push(i + 1)
    })
    Object.entries(byColour).forEach(([colour, resis]) => {
      v.setStyle({ resi: resis }, { cartoon: { color: colour } })
      if (style === 'surface') {
        v.addSurface(window.$3Dmol.SurfaceType.VDW, { opacity: 0.78, color: colour }, { resi: resis })
      }
    })
    v.zoomTo()
    v.render()
    const onResize = () => { v.resize(); v.render() }
    window.addEventListener('resize', onResize)
    return () => window.removeEventListener('resize', onResize)
  }, [ready, data.data, mode, style])

  return (
    <Section
      kicker="3D view"
      title="Where the predicted sites sit on the structure"
      aside={
        <select
          value={pid ?? ''} onChange={(e) => setPid(e.target.value)} aria-label="Benchmark protein"
          className="rounded-full border border-surface-line bg-white px-4 py-2 text-sm
                     dark:border-night-line dark:bg-night-input"
        >
          {(list.data?.available ?? []).map((p) => <option key={p} value={p}>{p}</option>)}
        </select>
      }
    >
      <p className="mb-5 max-w-3xl text-sm leading-relaxed text-ink-soft dark:text-night-mute">
        {list.data?.note ?? 'Loading…'}
      </p>

      <ErrorNote error={list.error || data.error} what="the structure" />

      <div className="grid gap-4 lg:grid-cols-[1fr_16rem]">
        <div className="card !p-0">
          <div className="flex flex-wrap items-center gap-2 border-b border-surface-line/70 px-4 py-3 dark:border-night-line">
            {MODES.map((m) => (
              <button key={m.id} onClick={() => setMode(m.id)}
                      className={`rounded-full px-3 py-1.5 text-xs font-medium transition-colors ${
                        mode === m.id ? 'bg-brand text-white dark:bg-brand-light dark:text-brand-onDark'
                                      : 'bg-surface-c text-ink-soft dark:bg-night-input dark:text-night-mute'}`}>
                {m.label}
              </button>
            ))}
            <span className="mx-1 h-4 w-px bg-surface-line dark:bg-night-line" />
            {['cartoon', 'surface'].map((s) => (
              <button key={s} onClick={() => setStyle(s)}
                      className={`rounded-full px-3 py-1.5 text-xs font-medium capitalize transition-colors ${
                        style === s ? 'bg-brand text-white dark:bg-brand-light dark:text-brand-onDark'
                                    : 'bg-surface-c text-ink-soft dark:bg-night-input dark:text-night-mute'}`}>
                {s}
              </button>
            ))}
          </div>
          <div className="relative h-[520px] w-full">
            {(!ready || data.loading) && (
              <div className="absolute inset-0 grid place-items-center text-sm text-ink-mute dark:text-night-mute">
                Loading the viewer…
              </div>
            )}
            <div ref={box} className="h-full w-full" />
          </div>
        </div>

        <div className="space-y-4">
          {data.loading ? <Rows n={3} /> : data.data && (
            <>
              <div className="card">
                <h3 className="text-lg">{data.data.protein_id}</h3>
                <dl className="mt-3 space-y-2 text-sm">
                  <Row k="PDB entry" v={data.data.pdb_id ?? '—'} />
                  <Row k="Residues" v={data.data.length} />
                  <Row k="Chain" v={data.data.chains ?? '—'} />
                  <Row k="Confirmed binding" v={data.data.labels?.filter(Boolean).length ?? '—'} />
                  <Row k="Predicted binding" v={data.data.probabilities?.filter((p) => p >= data.data.threshold).length} />
                </dl>
              </div>
              <div className="card text-xs leading-relaxed text-ink-soft dark:text-night-mute">
                <p className="mb-2 font-semibold text-ink dark:text-night-text">Reading the colours</p>
                {mode === 'both' ? (
                  <ul className="space-y-1.5">
                    <Key colour="#0D9488">predicted and confirmed</Key>
                    <Key colour="#F0A678">predicted, not confirmed</Key>
                    <Key colour="#9C573A">confirmed, missed by the model</Key>
                  </ul>
                ) : mode === 'experiment' ? (
                  <ul className="space-y-1.5"><Key colour="#9C573A">confirmed binding residue</Key></ul>
                ) : (
                  <ul className="space-y-1.5"><Key colour="#0D9488">predicted binding, stronger means darker</Key></ul>
                )}
                <p className="mt-3">Drag to rotate, scroll to zoom.</p>
              </div>
            </>
          )}
          <button className="btn-ghost w-full" onClick={() => onNavigate('predict')}>Score your own sequence</button>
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

function Key({ colour, children }) {
  return (
    <li className="flex items-center gap-2">
      <span className="h-3 w-3 shrink-0 rounded-full" style={{ background: colour }} />
      {children}
    </li>
  )
}
