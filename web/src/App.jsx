import { useCallback, useEffect, useState } from 'react'
import { Shell } from './components/Shell.jsx'
import Home from './pages/Home.jsx'
import Predict from './pages/Predict.jsx'
import Results from './pages/Results.jsx'
import Structure from './pages/Structure.jsx'
import Performance from './pages/Performance.jsx'
import Explain from './pages/Explain.jsx'
import History from './pages/History.jsx'

export default function App() {
  const [page, setPage] = useState('home')
  const [seed, setSeed] = useState('')
  const [result, setResult] = useState(null)
  const [benchmark, setBenchmark] = useState(null)
  const [loadingBenchmark, setLoadingBenchmark] = useState(false)

  const navigate = useCallback((to, opts = {}) => {
    if (opts.benchmark) setBenchmark(opts.benchmark)
    if (opts.sequence) setSeed(opts.sequence)
    setPage(to)
    window.scrollTo({ top: 0, behavior: 'instant' })
  }, [])

  // Opening a benchmark protein fetches its stored predictions, which is instant —
  // nothing is re-scored, and the experimental labels come with it.
  useEffect(() => {
    if (!benchmark || page !== 'results') return
    let alive = true
    setLoadingBenchmark(true)
    fetch(`/api/benchmark/${benchmark}`)
      .then((r) => (r.ok ? r.json() : r.json().then((j) => Promise.reject(new Error(j.detail)))))
      .then((d) => alive && setResult({ ...d, name: d.protein_id }))
      .catch((e) => alive && setResult({ error: e.message }))
      .finally(() => alive && setLoadingBenchmark(false))
    return () => { alive = false }
  }, [benchmark, page])

  const pages = {
    home: <Home onNavigate={navigate} onSeed={setSeed} />,
    predict: <Predict seed={seed} onResult={setResult} onNavigate={navigate} />,
    results: loadingBenchmark
      ? <Loading what="the stored predictions" />
      : <Results result={result?.error ? null : result} onNavigate={navigate} />,
    structure: <Structure benchmark={benchmark} onNavigate={navigate} />,
    performance: <Performance />,
    explain: <Explain result={result?.error ? null : result} onNavigate={navigate} />,
    history: <History onOpen={setResult} onNavigate={navigate} />,
  }

  return <Shell page={page} onNavigate={navigate}>{pages[page] ?? pages.home}</Shell>
}

function Loading({ what }) {
  return (
    <div className="mx-auto w-full max-w-6xl px-6 py-20">
      <div className="skel h-8 w-64" />
      <div className="skel mt-4 h-48 w-full" />
      <p className="mt-4 text-sm text-ink-mute dark:text-night-mute">Loading {what}…</p>
    </div>
  )
}
