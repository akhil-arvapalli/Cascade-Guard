import { isClaim, stepNames, type Run, type StepNode } from '../api'

/** What the detector watches after each step, against the alarm line. */
export function Alarm({ run, expected }: { run: Run; expected: number }) {
  const claims = run.nodes.filter(isClaim)
  const names = stepNames(run.nodes)
  const n = Math.max(expected, claims.length, 1)
  const limit = run.control_limit
  const peak = run.statistic === 'peak'
  const level = (c: StepNode) => (peak ? c.chrs : c.s_n)
  const top = Math.max(limit * 1.6, ...claims.map(level)) * 1.08
  const [w, h, left, base] = [420, 210, 8, 178]
  const y = (v: number) => base - (v / top) * (base - 14)
  const slot = (w - left) / n
  return (
    <figure className="alarm">
      <figcaption>
        <h3>Alarm level</h3>
        <p>
          {peak
            ? 'Risk of each step: its own plus what it carried in. Above the line, the alarm goes off.'
            : 'Adds up unusual risk, step by step. Above the line, the alarm goes off.'}
        </p>
      </figcaption>
      <svg viewBox={`0 0 ${w} ${h}`} role="img" aria-label="Alarm level after each step">
        {claims.map((c, i) => (
          <g key={c.id}>
            <rect
              className={level(c) > limit ? 'bar over' : 'bar'}
              x={left + i * slot + slot * 0.2}
              width={slot * 0.6}
              y={Math.min(y(level(c)), base - 2)}
              height={Math.max(base - y(level(c)), 2)}
              rx={3}
            />
            <text x={left + (i + 0.5) * slot} y={base + 18} textAnchor="middle">
              {names[c.id].replace('Final answer', 'Final')}
            </text>
          </g>
        ))}
        <line className="limit" x1={left} x2={w} y1={y(limit)} y2={y(limit)} />
        <text className="limit-label" x={w} y={y(limit) - 6} textAnchor="end">
          Alarm line
        </text>
        <line className="axis" x1={left} x2={w} y1={base} y2={base} />
      </svg>
    </figure>
  )
}
