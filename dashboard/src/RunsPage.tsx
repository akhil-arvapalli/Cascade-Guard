import { useEffect, useState } from 'react'
import { api, isClaim, type Run, type RunRow } from './api'
import { Alarm } from './components/Alarm'
import { Pipeline } from './components/Pipeline'
import { Verdict } from './components/Verdict'

export function RunsPage({ runId }: { runId: string }) {
  const [rows, setRows] = useState<RunRow[] | null>(null)
  const [run, setRun] = useState<Run | null>(null)
  const [error, setError] = useState('')
  useEffect(() => {
    const load = runId ? api.run(runId).then(setRun) : api.runs().then((r) => setRows(r.runs))
    load.catch((e: Error) => setError(e.message))
  }, [runId])

  if (error) return <p className="empty-page">Could not load runs: {error}</p>
  if (runId) {
    if (!run) return <p className="empty-page">Loading</p>
    const claims = run.nodes.filter(isClaim).length
    return (
      <main>
        <p>
          <a href="#/runs">Back to all runs</a>
        </p>
        <h2>{run.demo?.scenario.question ?? `Run ${run.run_id}`}</h2>
        <Verdict run={run} done={run.run_record?.status !== 'running'} />
        <Pipeline run={run} expected={claims} />
        <div className="below">
          <Alarm run={run} expected={claims} />
        </div>
      </main>
    )
  }
  if (!rows) return <p className="empty-page">Loading</p>
  if (!rows.length)
    return (
      <p className="empty-page">
        No runs yet. Try the <a href="#/">demo</a>, or send steps from your own agent with the API.
      </p>
    )
  return (
    <main>
      <h2>Runs since the server started</h2>
      <table>
        <thead>
          <tr>
            <th>Started</th>
            <th>Pipeline</th>
            <th className="num">Steps</th>
            <th className="num">Highest risk</th>
            <th>Result</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.run_id}>
              <td>{new Date(r.started_at * 1000).toLocaleTimeString()}</td>
              <td>{r.pipeline_template_id}</td>
              <td className="num">{r.step_count}</td>
              <td className="num">{r.max_chrs.toFixed(2)}</td>
              <td>{r.alerted ? <b className="bad-text">Alarm</b> : r.status}</td>
              <td>
                <a href={`#/runs/${r.run_id}`}>Open</a>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </main>
  )
}
