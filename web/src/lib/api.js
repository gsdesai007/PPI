const BASE = import.meta.env.DEV ? '' : ''

async function req(path, options) {
  const res = await fetch(BASE + path, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  })
  if (!res.ok) {
    let detail = res.statusText
    try { detail = (await res.json()).detail ?? detail } catch { /* keep statusText */ }
    throw new Error(detail)
  }
  return res.json()
}

export const api = {
  overview: () => req('/api/overview'),
  benchmarks: (params = {}) => req('/api/benchmarks?' + new URLSearchParams(params)),
  history: (limit = 10) => req(`/api/history?limit=${limit}`),
  predict: (body) => req('/api/predict', { method: 'POST', body: JSON.stringify(body) }),
}

export const fmt = {
  int: (n) => (n == null ? '—' : n.toLocaleString('en-US')),
  dec: (n, d = 3) => (n == null ? '—' : Number(n).toFixed(d)),
  pct: (n, d = 1) => (n == null ? '—' : (Number(n) * 100).toFixed(d) + '%'),
}
