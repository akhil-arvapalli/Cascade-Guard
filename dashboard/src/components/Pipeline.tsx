import { useLayoutEffect, useRef, useState } from 'react'
import { isClaim, percent, stepNames, type Run, type StepNode } from '../api'
import { Alarm } from './Alarm'

const CARD_H = 150
const STEP_Y = 162

/** Risk as dye: how much of this step's water is coloured, and where the dye came from. */
function Tube({ node }: { node: StepNode }) {
  const own = node.H ?? 0
  const scale = Math.max(1, node.h_cascade)
  return (
    <div
      className="tube"
      role="img"
      aria-label={`own risk ${percent(own)}, carried in ${percent(node.inherited)}`}
    >
      <span className="dye own" style={{ height: `${(100 * own) / scale}%` }} />
      <span className="dye carried" style={{ height: `${(100 * node.inherited) / scale}%` }} />
    </div>
  )
}

export function Pipeline({ run, expected }: { run: Run; expected: number }) {
  const box = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(1100)
  const [open, setOpen] = useState<string | null>(null)
  useLayoutEffect(() => {
    const el = box.current!
    const watch = new ResizeObserver(() => setWidth(el.clientWidth))
    watch.observe(el)
    return () => watch.disconnect()
  }, [])

  const claims = run.nodes.filter(isClaim)
  const names = stepNames(run.nodes)
  const count = Math.max(expected, claims.length, 2)
  const narrow = width < 820
  const cardW = narrow ? width - 56 : Math.min(430, width * 0.4)
  const stepX = narrow ? 0 : (width - cardW) / (count - 1)
  const at = (i: number) => ({ x: (narrow ? 56 : 0) + i * stepX, y: i * STEP_Y })
  const index = Object.fromEntries(claims.map((n, i) => [n.id, i]))
  const origin = run.alerts[0]?.root_causes[0]?.step_id
  const planted = run.demo?.planted

  const pipes = claims.flatMap((node, j) =>
    Object.entries(node.alpha)
      .filter(([pred, a]) => pred in index && a >= 0.02)
      .map(([pred, a]) => {
        const i = index[pred]
        const from = at(i)
        const to = at(j)
        const y = to.y + 34 + 22 * i
        // Out of the source, down, then into the left side of the target.
        const x = narrow ? 44 - 12 * i : from.x + 30 + 26 * (j - i - 1)
        const d = narrow
          ? `M ${from.x} ${from.y + 70} H ${x} V ${y} H ${to.x}`
          : `M ${x} ${from.y + CARD_H} V ${y} H ${to.x}`
        const dye = Math.min(1, run.nodes.find((n) => n.id === pred)!.h_cascade)
        return { key: `${pred}-${node.id}`, d, a, dye }
      }),
  )

  // The steps descend to the right, which leaves room for the chart above step 3.
  const chartW = narrow || count < 3 ? 0 : width - stepX - cardW - 40

  return (
    <div className="pipeline" ref={box} data-chart={chartW >= 300} style={{ height: (count - 1) * STEP_Y + CARD_H }}>
      <svg width={width} height={(count - 1) * STEP_Y + CARD_H} aria-hidden="true">
        {pipes.map((p) => (
          <path
            key={p.key}
            className="pipe"
            d={p.d}
            pathLength={1}
            style={{
              strokeWidth: 4 + 14 * p.a,
              stroke: `color-mix(in oklab, var(--dye) ${100 * p.dye}%, var(--water))`,
            }}
          />
        ))}
      </svg>
      {Array.from({ length: count }, (_, i) => {
        const node = claims[i]
        const { x, y } = at(i)
        const place = { left: x, top: y, width: cardW, height: CARD_H }
        if (!node) {
          const waiting = i === claims.length && !run.demo?.done
          return (
            <div key={i} className={`vessel empty ${waiting ? 'waiting' : ''}`} style={place}>
              {waiting ? 'The agent is working on this step' : ''}
            </div>
          )
        }
        const search = run.nodes.find(
          (n) => n.kind === 'retrieve' && node.predecessors.includes(n.id),
        )
        const isPlanted = planted?.step_id === node.id
        return (
          <button
            key={node.id}
            className={`vessel ${origin === node.id ? 'origin' : ''} ${open === node.id ? 'open' : ''}`}
            style={place}
            aria-expanded={open === node.id}
            onClick={() => setOpen(open === node.id ? null : node.id)}
          >
            <span className="vessel-text">
              <span className="vessel-title">
                <b>{names[node.id]}</b>
                {origin === node.id && <span className="tag origin-tag">Mistake starts here</span>}
                {isPlanted && origin !== node.id && <span className="tag">You planted a lie</span>}
              </span>
              <span className="ask">{search?.tool_invocation?.query ?? 'Puts the steps together'}</span>
              <span className="said">{node.output}</span>
            </span>
            <Tube node={node} />
          </button>
        )
      })}
      {chartW >= 300 && (
        <div className="corner" style={{ width: Math.min(chartW, 470) }}>
          <Alarm run={run} expected={count} />
        </div>
      )}
      {open && (
        <StepDetail
          node={run.nodes.find((n) => n.id === open)!}
          names={names}
          original={planted?.step_id === open ? planted.original : null}
          close={() => setOpen(null)}
        />
      )}
    </div>
  )
}

function StepDetail(props: {
  node: StepNode
  names: Record<string, string>
  original: string | null
  close: () => void
}) {
  const { node, names } = props
  const relied = Object.entries(node.alpha).filter(([p, a]) => p in names && a >= 0.02)
  return (
    <aside className="detail" aria-label={`Details of ${names[node.id]}`}>
      <header>
        <h3>{names[node.id]}</h3>
        <button className="plain" onClick={props.close}>
          Close
        </button>
      </header>
      <p>{node.output}</p>
      {props.original && (
        <p className="note">Before you planted the lie, the agent said: {props.original}</p>
      )}
      <dl>
        <dt>Own risk: {percent(node.H ?? 0)}</dt>
        <dd>
          {percent(node.unsupported ?? 0)} of this statement is not backed by anything the step was
          given.
          {node.disagreement !== null &&
            ` So the model was asked the same question again, and ${percent(
              node.disagreement,
            )} of its new answers did not back the statement.`}
        </dd>
        <dt>Carried in: {percent(node.inherited)}</dt>
        <dd>
          {node.inherited >= 0.01 ? 'Risk passed on by earlier steps' : 'Nothing risky was passed on'}
          {relied.length > 0 &&
            ` (it relied ${relied.map(([p, a]) => `${percent(a)} on ${names[p]}`).join(', ')})`}
          .
        </dd>
        {node.se !== null && (
          <>
            <dt>Semantic entropy: {percent(node.se)}</dt>
            <dd>How spread out the model's answers are.</dd>
          </>
        )}
      </dl>
      {node.retrieved_docs.length > 0 && (
        <>
          <h4>Documents it read</h4>
          {node.retrieved_docs.map((d) => (
            <p key={d.doc_id} className="doc">
              <b>{d.doc_id}.</b> {d.content}
            </p>
          ))}
        </>
      )}
      <p className="note">Scored in {Math.round(node.elapsed_ms)} ms.</p>
    </aside>
  )
}
