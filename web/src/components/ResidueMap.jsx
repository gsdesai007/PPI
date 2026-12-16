import { useState } from 'react'

/** The sequence as a grid of residue tiles. Fill is the model's probability; a rust underline
 *  marks residues experiments confirmed, where that is known. Click a tile to select it. */
export function ResidueMap({ sequence, probabilities, labels, threshold, selected, onSelect, perRow = 30 }) {
  const [hover, setHover] = useState(null)
  const rows = []
  for (let i = 0; i < sequence.length; i += perRow) rows.push(i)

  return (
    <div className="space-y-1.5 overflow-x-auto">
      {rows.map((start) => (
        <div key={start} className="flex items-center gap-2">
          <span className="w-12 shrink-0 text-right font-mono text-[11px] tabular-nums text-ink-mute dark:text-night-mute">
            {start + 1}
          </span>
          <div className="flex gap-[2px]">
            {sequence.slice(start, start + perRow).split('').map((aa, j) => {
              const i = start + j
              const p = probabilities[i] ?? 0
              const hot = p >= threshold
              const truth = labels?.[i] === 1
              const isSel = selected === i
              return (
                <button
                  key={i}
                  onClick={() => onSelect?.(isSel ? null : i)}
                  onMouseEnter={() => setHover(i)}
                  onMouseLeave={() => setHover(null)}
                  title={`${aa}${i + 1} — ${p.toFixed(3)}${truth ? ' — confirmed binding' : ''}`}
                  aria-label={`Residue ${aa} at position ${i + 1}, score ${p.toFixed(3)}`}
                  className={`relative h-7 w-[18px] shrink-0 rounded-[3px] font-mono text-[11px] leading-7
                              transition-transform ${isSel ? 'scale-125 z-10 ring-2 ring-brand dark:ring-brand-light' : ''}
                              ${hover === i ? 'brightness-110' : ''}`}
                  style={{
                    background: hot
                      ? `rgba(13,148,136,${0.25 + Math.min(p, 1) * 0.75})`
                      : `rgba(110,121,119,${0.08 + p * 0.35})`,
                    color: hot && p > 0.55 ? '#fff' : undefined,
                    boxShadow: truth ? 'inset 0 -3px 0 0 #9C573A' : undefined,
                  }}
                >
                  {aa}
                </button>
              )
            })}
          </div>
        </div>
      ))}
      <div className="flex flex-wrap items-center gap-x-5 gap-y-2 pt-2 text-xs text-ink-mute dark:text-night-mute">
        <span className="inline-flex items-center gap-1.5">
          <span className="h-3 w-3 rounded-[3px]" style={{ background: 'rgba(13,148,136,.85)' }} />
          predicted binding (score ≥ {threshold.toFixed(2)})
        </span>
        {labels && (
          <span className="inline-flex items-center gap-1.5">
            <span className="h-3 w-3 rounded-[3px] bg-surface-ch dark:bg-night-input"
                  style={{ boxShadow: 'inset 0 -3px 0 0 #9C573A' }} />
            confirmed by experiment
          </span>
        )}
        <span>darker means a higher score</span>
      </div>
    </div>
  )
}
