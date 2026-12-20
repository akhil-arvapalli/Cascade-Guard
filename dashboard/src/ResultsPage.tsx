import { useEffect, useState } from 'react'
import { api } from './api'

interface Rate {
  value: number
  n: number
  ci95: [number, number]
}

const pct = (x: number) => `${(100 * x).toFixed(0)}%`

function Bar({ rate, ours }: { rate: Rate; ours?: boolean }) {
  const [lo, hi] = rate.ci95
  return (
    <div className="hbar">
      <div className="track">
        <span className={ours ? 'fill ours' : 'fill'} style={{ width: pct(rate.value) }} />
        <span className="range" style={{ left: pct(lo), width: pct(hi - lo) }} />
      </div>
      <b>{pct(rate.value)}</b>
    </div>
  )
}

export function ResultsPage() {
  const [data, setData] = useState<any>(null)
  const [error, setError] = useState('')
  useEffect(() => {
    api.results().then(setData, (e: Error) => setError(e.message))
  }, [])
  if (error) return <p className="empty-page">{error}</p>
  if (!data) return <p className="empty-page">Loading</p>
  const c = data.counts
  const groups = [
    ['Other ways to check', data.detectors.baselines],
    ['Our method', data.detectors.ours],
    ['Our method with one part changed', data.detectors.ablations],
  ]
  const [ownLast, cascadeLast] = data.detectors.final_step
  return (
    <main className="results">
      <h2>How well does it work?</h2>
      <p className="lead">
        A real agent answered new questions that need two to four facts. In {c.test_planted} runs we
        swapped one step's answer for a wrong one and let the agent carry on. In {c.test_clean} runs
        every step was right. In {c.test_natural} runs the agent went wrong by itself. All alarm
        lines were set on other questions, so that at most {pct(data.target_far)} of good runs
        should raise one.
      </p>

      <h3>Runs that raised an alarm</h3>
      <table>
        <thead>
          <tr>
            <th>Method</th>
            <th>Planted errors caught</th>
            <th>The agent's own errors caught</th>
            <th className="num">False alarms</th>
            <th className="num">AUROC</th>
          </tr>
        </thead>
        {groups.map(([title, rows]) => (
          <tbody key={title}>
            <tr>
              <th colSpan={5}>{title}</th>
            </tr>
            {rows.map((d: any) => (
              <tr key={d.name}>
                <td>{d.name}</td>
                <td>
                  <Bar rate={d.detection} ours={title === 'Our method'} />
                </td>
                <td>
                  <Bar rate={d.natural_detection} ours={title === 'Our method'} />
                </td>
                <td className="num">{pct(d.false_alarms.value)}</td>
                <td className="num">{d.auroc.toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        ))}
      </table>
      <p className="note">
        The thin line shows the 95% confidence interval. AUROC, on planted errors, is the chance that
        a bad run scores higher than a good one: 0.5 is guessing, 1 is perfect.
      </p>

      <h3>Does inherited risk matter?</h3>
      <p className="lead">
        Looking only at the last step of each run: its own risk tells good runs from bad ones with
        AUROC {ownLast.auroc.toFixed(2)}. Adding what it inherited raises that to{' '}
        {cascadeLast.auroc.toFixed(2)}.
      </p>

      <h3>Naming the step where the mistake started</h3>
      <table>
        <thead>
          <tr>
            <th>Method</th>
            <th>Right step, planted errors</th>
            <th>Right step, the agent's own errors</th>
          </tr>
        </thead>
        <tbody>
          {Object.keys(data.localization_planted.top1).map((name) => (
            <tr key={name}>
              <td>{name}</td>
              <td>
                <Bar rate={data.localization_planted.top1[name]} ours={name.startsWith('Cascade')} />
              </td>
              <td>
                <Bar rate={data.localization_natural.top1[name]} ours={name.startsWith('Cascade')} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="note">
        Scoring one step takes {data.latency_ms_per_claim_step.p50} ms (median) on the test laptop.
      </p>
    </main>
  )
}
