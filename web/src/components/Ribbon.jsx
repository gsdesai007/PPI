import { useEffect, useRef, useState } from 'react'

/** The hero visual: a real held-out test protein drawn as a coiled chain.
 *  Each bead is one residue; its fill is the model's predicted probability and a ring marks
 *  the residues experiments actually found on the interface. The data is real — these are the
 *  stored predictions for a protein that was never in training — so nothing here is decoration
 *  pretending to be a result. */
export function Ribbon({ data, className = '' }) {
  const [t, setT] = useState(0)
  const raf = useRef()

  useEffect(() => {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return
    let start
    const tick = (now) => {
      start ??= now
      setT((now - start) / 1000)
      raf.current = requestAnimationFrame(tick)
    }
    raf.current = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf.current)
  }, [])

  if (!data) return <div className={`skel ${className}`} />

  const { probabilities = [], labels = [], threshold = 0.23 } = data
  const n = probabilities.length
  const W = 420, H = 300, turns = 3.25
  const beads = probabilities.map((p, i) => {
    const u = n > 1 ? i / (n - 1) : 0
    const angle = u * Math.PI * 2 * turns + t * 0.35
    const radius = 34 + u * 96
    const squash = 0.46                       // a flat ellipse reads as a coil seen side-on
    return {
      i, p,
      x: W / 2 + Math.cos(angle) * radius,
      y: H / 2 + Math.sin(angle) * radius * squash + (u - 0.5) * 42,
      z: Math.sin(angle),                     // depth, for size and opacity
      truth: labels[i] === 1,
    }
  })
  const path = beads.map((b, i) => `${i ? 'L' : 'M'}${b.x.toFixed(1)} ${b.y.toFixed(1)}`).join(' ')
  const ordered = [...beads].sort((a, b) => a.z - b.z)   // draw far beads first

  return (
    <figure className={className}>
      <svg viewBox={`0 0 ${W} ${H}`} className="h-full w-full" role="img"
           aria-label={`Predicted binding residues along the chain of ${data.protein_id}`}>
        <path d={path} fill="none" stroke="currentColor" strokeWidth="1.1"
              className="text-surface-line dark:text-night-line" strokeLinecap="round" />
        {ordered.map((b) => {
          const depth = (b.z + 1) / 2
          const hot = b.p >= threshold
          return (
            <g key={b.i} opacity={0.45 + depth * 0.55}>
              {b.truth && (
                <circle cx={b.x} cy={b.y} r={4.6 + depth * 1.6} fill="none"
                        stroke="#9C573A" strokeWidth="1.5" />
              )}
              <circle
                cx={b.x} cy={b.y} r={2 + depth * 1.5 + (hot ? 1.4 : 0)}
                fill={hot ? '#0D9488' : 'currentColor'}
                className={hot ? '' : 'text-surface-line dark:text-night-line'}
              />
            </g>
          )
        })}
      </svg>
      <figcaption className="mt-3 flex flex-wrap items-center justify-center gap-x-5 gap-y-2 text-xs text-ink-mute dark:text-night-mute">
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full" style={{ background: '#0D9488' }} />
          predicted binding
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full border-2" style={{ borderColor: '#9C573A' }} />
          confirmed by experiment
        </span>
        <span className="font-mono">{data.protein_id}</span>
        <span>{data.length} residues, never seen in training</span>
      </figcaption>
    </figure>
  )
}
