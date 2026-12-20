import { isClaim, percent, stepNames, type Run } from '../api'

const FLAGGED = 0.5

export function Verdict({ run, done }: { run: Run; done: boolean }) {
  const last = run.nodes.filter(isClaim).at(-1)
  const names = stepNames(run.nodes)
  const alert = run.alerts[0]
  const origin = alert?.root_causes[0]
  const own = last?.H ?? 0
  return (
    <div className="verdicts">
      <section className={`verdict ${done ? (own > FLAGGED ? 'bad' : 'ok') : ''}`}>
        <h3>Ordinary check</h3>
        <p className="how">Compares the final answer with what that last step was given.</p>
        <p className="call">
          {!done
            ? 'Waits for the final answer'
            : own > FLAGGED
              ? `Flags it: ${percent(own)} risk`
              : `Looks fine: ${percent(own)} risk`}
        </p>
      </section>
      <section className={`verdict ${alert ? 'bad' : done ? 'ok' : ''}`}>
        <h3>CascadeGuard</h3>
        <p className="how">Watches every step and the risk passed between them.</p>
        <p className="call" aria-live="polite">
          {alert && origin
            ? `Alarm at ${names[alert.triggered_at_step].toLowerCase()}. The mistake started at ${names[
                origin.step_id
              ].toLowerCase()}.`
            : done
              ? 'No alarm'
              : 'Watching'}
        </p>
      </section>
    </div>
  )
}
