import { useEffect, useMemo, useRef, useState } from 'react'
import Editor from '@monaco-editor/react'

const API_URL = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/$/, '')

function formatMetric(value, unit, digits = 2) {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return '—'
  }
  return `${Number(value).toFixed(digits)} ${unit}`
}

function App() {
  const fileInputRef = useRef(null)
  const previewUrlRef = useRef(null)
  const [file, setFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState('')
  const [prompt, setPrompt] = useState('')
  const [metersPerPixel, setMetersPerPixel] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [code, setCode] = useState('// Generated C++ will appear here.')
  const [physics, setPhysics] = useState(null)
  const [copyStatus, setCopyStatus] = useState('')

  useEffect(() => {
    if (!file) {
      if (previewUrlRef.current) {
        URL.revokeObjectURL(previewUrlRef.current)
        previewUrlRef.current = null
      }
      setPreviewUrl('')
      return undefined
    }

    const objectUrl = URL.createObjectURL(file)
    previewUrlRef.current = objectUrl
    setPreviewUrl(objectUrl)

    return () => {
      URL.revokeObjectURL(objectUrl)
      if (previewUrlRef.current === objectUrl) {
        previewUrlRef.current = null
      }
    }
  }, [file])

  useEffect(() => () => {
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current)
    }
  }, [])

  const physicsWarnings = useMemo(() => physics?.warnings ?? [], [physics])

  const handleFile = (selectedFile) => {
    if (!selectedFile) {
      return
    }
    setError('')
    setFile(selectedFile)
  }

  const handleBrowse = () => {
    fileInputRef.current?.click()
  }

  const handleDrop = (event) => {
    event.preventDefault()
    const dropped = event.dataTransfer.files?.[0]
    if (dropped) {
      handleFile(dropped)
    }
  }

  const handleSubmit = async (event) => {
    event.preventDefault()
    setError('')
    setCopyStatus('')

    if (!file) {
      setError('Please upload a .mp4 video first.')
      return
    }
    if (!prompt.trim()) {
      setError('Please enter a prompt.')
      return
    }

    const payload = new FormData()
    payload.append('file', file)
    payload.append('prompt', prompt.trim())
    if (metersPerPixel.trim()) {
      payload.append('meters_per_pixel', metersPerPixel.trim())
    }

    setLoading(true)
    try {
      const response = await fetch(`${API_URL}/process-video`, {
        method: 'POST',
        body: payload,
      })
      const data = await response.json().catch(() => null)
      if (!response.ok) {
        throw new Error(data?.detail || 'Request failed.')
      }
      setCode(data.code || '')
      setPhysics(data.physics || null)
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : 'Unexpected error.')
    } finally {
      setLoading(false)
    }
  }

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code)
      setCopyStatus('Copied to clipboard.')
    } catch {
      setCopyStatus('Copy failed.')
    }
  }

  const handleDownload = () => {
    const blob = new Blob([code], { type: 'text/x-c++src;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = 'kineti_code_simulation.cpp'
    anchor.click()
    URL.revokeObjectURL(url)
  }

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100">
      <div className="mx-auto flex min-h-screen w-full max-w-7xl flex-col gap-6 p-4 md:p-6">
        <header className="rounded-3xl border border-slate-800 bg-slate-900/80 p-6 shadow-2xl shadow-cyan-950/20">
          <p className="text-sm uppercase tracking-[0.3em] text-cyan-300">Kineti-Code</p>
          <h1 className="mt-2 text-3xl font-semibold text-white">
            Video to physics metrics to C++17 simulation
          </h1>
          <p className="mt-3 max-w-3xl text-sm leading-6 text-slate-300">
            Upload a short physics video, describe the simulation you want, and get back
            an OpenCV/YOLO-derived physics estimate plus generated C++17 code.
          </p>
        </header>

        <div className="grid flex-1 gap-6 lg:grid-cols-[1.05fr_1.25fr]">
          <section className="flex flex-col gap-6 rounded-3xl border border-slate-800 bg-slate-900/80 p-6 shadow-xl shadow-black/20">
            <form className="flex flex-col gap-5" onSubmit={handleSubmit}>
              <div
                className="group flex min-h-56 cursor-pointer flex-col items-center justify-center rounded-3xl border-2 border-dashed border-slate-700 bg-slate-950/80 p-6 text-center transition hover:border-cyan-400 hover:bg-slate-900"
                onClick={handleBrowse}
                onDragOver={(event) => event.preventDefault()}
                onDrop={handleDrop}
              >
                <input
                  ref={fileInputRef}
                  accept="video/mp4"
                  className="hidden"
                  type="file"
                  onChange={(event) => handleFile(event.target.files?.[0] || null)}
                />
                {previewUrl ? (
                  <video
                    className="mb-4 max-h-64 w-full rounded-2xl border border-slate-800 object-contain"
                    controls
                    src={previewUrl}
                  />
                ) : (
                  <div className="max-w-sm">
                    <p className="text-lg font-medium text-white">Drop a video here</p>
                    <p className="mt-2 text-sm text-slate-400">
                      Or click to browse for a .mp4 file
                    </p>
                  </div>
                )}
                <p className="mt-4 text-xs uppercase tracking-[0.25em] text-slate-500">
                  {file ? file.name : 'No file selected'}
                </p>
              </div>

              <label className="flex flex-col gap-2">
                <span className="text-sm font-medium text-slate-200">Prompt</span>
                <textarea
                  className="min-h-36 rounded-2xl border border-slate-700 bg-slate-950 px-4 py-3 text-sm text-slate-100 outline-none transition placeholder:text-slate-500 focus:border-cyan-400"
                  placeholder="Example: Simulate a bouncing projectile with realistic gravity and restitution."
                  value={prompt}
                  onChange={(event) => setPrompt(event.target.value)}
                />
              </label>

              <label className="flex flex-col gap-2">
                <span className="text-sm font-medium text-slate-200">
                  Meters per pixel <span className="text-slate-500">(optional)</span>
                </span>
                <input
                  className="rounded-2xl border border-slate-700 bg-slate-950 px-4 py-3 text-sm text-slate-100 outline-none transition placeholder:text-slate-500 focus:border-cyan-400"
                  inputMode="decimal"
                  placeholder="e.g. 0.015"
                  value={metersPerPixel}
                  onChange={(event) => setMetersPerPixel(event.target.value)}
                />
              </label>

              {error ? (
                <div className="rounded-2xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
                  {error}
                </div>
              ) : null}

              <button
                className="inline-flex items-center justify-center rounded-2xl bg-cyan-500 px-5 py-3 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-60"
                disabled={loading}
                type="submit"
              >
                {loading ? 'Processing...' : 'Generate simulation'}
              </button>
            </form>

            <div className="grid gap-3 md:grid-cols-3">
              <MetricCard
                label="Initial velocity"
                value={formatMetric(physics?.initial_velocity, 'm/s')}
              />
              <MetricCard
                label="Launch angle"
                value={formatMetric(physics?.launch_angle, '°')}
              />
              <MetricCard
                label="Estimated gravity"
                value={formatMetric(physics?.estimated_gravity, 'm/s²')}
              />
            </div>

            <div className="rounded-2xl border border-slate-800 bg-slate-950/70 p-4">
              <div className="flex items-center justify-between gap-4">
                <h2 className="text-sm font-semibold uppercase tracking-[0.2em] text-cyan-300">
                  Physics details
                </h2>
                {physics?.scale_source ? (
                  <span className="rounded-full bg-slate-800 px-3 py-1 text-xs text-slate-200">
                    {physics.scale_source}
                  </span>
                ) : null}
              </div>
              <div className="mt-4 grid gap-3 text-sm text-slate-300 sm:grid-cols-2">
                <DetailRow label="Meters / pixel" value={physics?.meters_per_pixel ?? '—'} />
                <DetailRow label="Bounces" value={physics?.num_bounces ?? '—'} />
                <DetailRow label="Restitution" value={physics?.restitution ?? '—'} />
                <DetailRow label="Fit R²" value={physics?.fit_r2 ?? '—'} />
              </div>
              {physicsWarnings.length > 0 ? (
                <ul className="mt-4 list-disc space-y-1 pl-5 text-sm text-amber-200">
                  {physicsWarnings.map((warning) => (
                    <li key={warning}>{warning}</li>
                  ))}
                </ul>
              ) : null}
            </div>
          </section>

          <section className="flex min-h-[700px] flex-col rounded-3xl border border-slate-800 bg-slate-900/80 p-4 shadow-xl shadow-black/20">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3 px-2 pt-2">
              <div>
                <h2 className="text-xl font-semibold text-white">Generated C++17</h2>
                <p className="text-sm text-slate-400">Editable preview of the response code.</p>
              </div>
              <div className="flex flex-wrap gap-2">
                <button
                  className="rounded-xl border border-slate-700 bg-slate-950 px-4 py-2 text-sm font-medium text-slate-100 transition hover:border-cyan-400 hover:text-cyan-300"
                  type="button"
                  onClick={handleCopy}
                >
                  Copy
                </button>
                <button
                  className="rounded-xl border border-slate-700 bg-slate-950 px-4 py-2 text-sm font-medium text-slate-100 transition hover:border-cyan-400 hover:text-cyan-300"
                  type="button"
                  onClick={handleDownload}
                >
                  Download .cpp
                </button>
              </div>
            </div>

            <div className="mb-3 min-h-6 px-2 text-sm text-cyan-300">{copyStatus}</div>

            <div className="min-h-[560px] flex-1 overflow-hidden rounded-2xl border border-slate-800">
              <Editor
                height="100%"
                language="cpp"
                theme="vs-dark"
                value={code}
                options={{
                  minimap: { enabled: false },
                  fontSize: 14,
                  wordWrap: 'on',
                  scrollBeyondLastLine: false,
                }}
                onChange={(value) => setCode(value || '')}
              />
            </div>
          </section>
        </div>
      </div>
    </main>
  )
}

function MetricCard({ label, value }) {
  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-950/70 p-4">
      <p className="text-xs uppercase tracking-[0.2em] text-slate-500">{label}</p>
      <p className="mt-2 text-lg font-semibold text-white">{value}</p>
    </div>
  )
}

function DetailRow({ label, value }) {
  return (
    <div className="flex items-center justify-between gap-3 rounded-xl bg-slate-900 px-3 py-2">
      <span className="text-slate-400">{label}</span>
      <span className="font-medium text-slate-100">
        {typeof value === 'number' ? value.toFixed(4) : String(value)}
      </span>
    </div>
  )
}

export default App
