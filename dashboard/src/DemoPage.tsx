import { useEffect, useRef, useState } from 'react'
import { api, isClaim, type Recordings, type Run, type Scenario } from './api'
import { Alarm } from './components/Alarm'
import { Pipeline } from './components/Pipeline'
import { Verdict } from './components/Verdict'

const REPLAY_MS = 1100
const POLL_MS = 350

export function DemoPage() {
  const [scenarios, setScenarios] = useState<Scenario[]>([])
  const [recordings, setRecordings] = useState<Recordings | null>(null)
  const [live, setLive] = useState(false)
  const [useLive, setUseLive] = useState(false)
  const [id, setId] = useState('')
  const [lieAt, setLieAt] = useState<string | null>(null)
  const [lieText, setLieText] = useState('')
  const [run, setRun] = useState<Run | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const timer = useRef(0)
  const result = useRef<HTMLDivElement>(null)
  const started = run?.run_id

  useEffect(() => {
    api.recordings().then(
      (r) => {
        setRecordings(r)
        setScenarios((s) => (s.length ? s : r.scenarios))
        setId((i) => i || r.scenarios[0].id)
      },
      () => undefined,
    )
    api.scenarios().then(
      (r) => {
        setScenarios(r.scenarios)
        setLive(r.live)
        setUseLive(r.live)
        setId((i) => i || r.scenarios[0].id)
      },
      () => undefined,
    )
    return () => clearTimeout(timer.current)
  }, [])

  useEffect(() => {
    if (started) result.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }, [started])

  const scenario = scenarios.find((s) => s.id === id)
  if (!scenario)
    return (
      <p className="empty-page">
        Loading the demo. If this stays, start the server with start_demo.bat.
      </p>
    )

  const reset = () => {
    clearTimeout(timer.current)
    setRun(null)
    setBusy(false)
    setError('')
  }
  const pickScenario = (s: Scenario) => {
    reset()
    setId(s.id)
    setLieText(lieAt ? s.lies[lieAt] : '')
  }
  const pickLie = (step: string | null) => {
    reset()
    setLieAt(step)
    setLieText(step ? scenario.lies[step] : '')
  }

  const replay = () => {
    const saved = recordings?.runs.find((r) => r.scenario_id === id && r.lie_at === lieAt)?.run
    if (!saved) return setError('This one was not recorded. Switch to a live run.')
    setBusy(true)
    const total = saved.nodes.length
    const show = (n: number) => {
      const nodes = saved.nodes.slice(0, n)
      const seen = new Set(nodes.map((x) => x.id))
      setRun({
        ...saved,
        nodes,
        alerts: saved.alerts.filter((a) => seen.has(a.triggered_at_step)),
        demo: { ...saved.demo!, done: n === total },
      })
      if (n === total) return setBusy(false)
      const wait = isClaim(saved.nodes[n]) ? REPLAY_MS : REPLAY_MS / 4
      timer.current = window.setTimeout(() => show(n + 1), wait)
    }
    show(1)
  }

  const runLive = async () => {
    setBusy(true)
    const { run_id } = await api.start(id, lieAt ? { step_id: lieAt, text: lieText } : null)
    const poll = async () => {
      const r = await api.run(run_id)
      setRun(r)
      if (r.demo?.error) throw new Error(r.demo.error)
      if (r.demo?.done) return setBusy(false)
      timer.current = window.setTimeout(() => poll().catch(fail), POLL_MS)
    }
    await poll()
  }
  const fail = (e: Error) => {
    setBusy(false)
    setError(`The run stopped: ${e.message}`)
  }
  const go = () => {
    reset()
    if (useLive) runLive().catch(fail)
    else replay()
  }

  const steps = scenario.plan.length + 1
  const done = Boolean(run?.demo?.done)
  return (
    <main>
      <section className="setup">
        <div className="scenarios" role="radiogroup" aria-label="Choose an assistant">
          {scenarios.map((s) => (
            <button
              key={s.id}
              role="radio"
              aria-checked={s.id === id}
              disabled={busy}
              onClick={() => pickScenario(s)}
            >
              <b>{s.title}</b>
              <span>{s.who}</span>
            </button>
          ))}
        </div>
        <p className="question">{scenario.question}</p>
        <div className="controls">
          <label>
            Plant a lie
            <select
              value={lieAt ?? ''}
              disabled={busy}
              onChange={(e) => pickLie(e.target.value || null)}
            >
              <option value="">No lie</option>
              {Object.keys(scenario.lies).map((step, i) => (
                <option key={step} value={step}>
                  At step {i + 1}
                </option>
              ))}
            </select>
          </label>
          {lieAt && (
            <label className="lie">
              What the step will claim
              <input
                value={lieText}
                disabled={busy || !useLive}
                onChange={(e) => setLieText(e.target.value)}
              />
            </label>
          )}
          {live && recordings && (
            <label>
              Run
              <select
                value={useLive ? 'live' : 'saved'}
                disabled={busy}
                onChange={(e) => {
                  reset()
                  setUseLive(e.target.value === 'live')
                  if (lieAt) setLieText(scenario.lies[lieAt])
                }}
              >
                <option value="live">Live</option>
                <option value="saved">Recorded</option>
              </select>
            </label>
          )}
          <button className="go" onClick={go} disabled={busy || (lieAt !== null && !lieText.trim())}>
            {busy ? 'Running' : 'Ask the agent'}
          </button>
        </div>
        {error && <p className="error" role="alert">{error}</p>}
        {!live && <p className="note">Showing recorded runs: no language model is loaded.</p>}
        {run && !run.calibrated && (
          <p className="error">The alarm line is not calibrated. Run: python -m scripts.calibrate</p>
        )}
      </section>
      {run ? (
        <>
          <div ref={result}>
            <Verdict run={run} done={done} />
          </div>
          <Pipeline run={run} expected={steps} />
          <div className="below">
            <Alarm run={run} expected={steps} />
            <Legend />
          </div>
        </>
      ) : (
        <Legend />
      )}
    </main>
  )
}

function Legend() {
  return (
    <section className="legend">
      <h3>How to read this</h3>
      <ul>
        <li>
          <i className="swatch clean" /> Clear water: the step is backed by its documents.
        </li>
        <li>
          <i className="swatch own" /> Solid dye: the step claimed something that nothing it read supports.
        </li>
        <li>
          <i className="swatch carried" /> Striped dye: the step was careful, but trusted an earlier
          step that was wrong.
        </li>
        <li>
          <i className="swatch pipe-key" /> A thicker pipe means the next step relied on it more.
        </li>
      </ul>
    </section>
  )
}
