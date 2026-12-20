export interface StepNode {
  id: string
  kind: string
  output: string
  retrieved_docs: { doc_id: string; content: string }[]
  predecessors: string[]
  tool_invocation: { query?: string } | null
  H: number | null
  unsupported: number | null
  disagreement: number | null
  h_cascade: number
  inherited: number
  chrs: number
  se: number | null
  s_n: number
  above_limit: boolean
  alpha: Record<string, number>
  elapsed_ms: number
}

export interface Alert {
  triggered_at_step: string
  s_n_value: number
  root_causes: { step_id: string; share: number }[]
}

export interface Scenario {
  id: string
  title: string
  who: string
  question: string
  plan: string[]
  lies: Record<string, string>
}

export interface Run {
  run_id: string
  run_record: { pipeline_template_id: string; started_at: number; status: string } | null
  demo: {
    scenario: Scenario
    planted: { step_id: string; original: string } | null
    done: boolean
    error?: string
  } | null
  nodes: StepNode[]
  alerts: Alert[]
  control_limit: number
  statistic: 'peak' | 'cusum'
  calibrated: boolean
  analyze_ms: number
}

export interface RunRow {
  run_id: string
  pipeline_template_id: string
  started_at: number
  status: string
  step_count: number
  alerted: boolean
  max_chrs: number
}

export interface Recordings {
  scenarios: Scenario[]
  runs: { scenario_id: string; lie_at: string | null; run: Run }[]
}

async function call<T>(path: string, body?: unknown): Promise<T> {
  const res = await fetch(path, {
    method: body === undefined ? 'GET' : 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  })
  if (!res.ok) {
    const detail = await res.json().then((j) => j.detail, () => res.statusText)
    throw new Error(String(detail))
  }
  return res.json()
}

export const api = {
  scenarios: () => call<{ live: boolean; scenarios: Scenario[] }>('/v1/demo/scenarios'),
  start: (scenario_id: string, lie: { step_id: string; text: string } | null) =>
    call<{ run_id: string }>('/v1/demo/start', { scenario_id, lie }),
  run: (id: string) => call<Run>(`/v1/runs/${id}`),
  runs: () => call<{ runs: RunRow[] }>('/v1/runs'),
  results: () => call<any>('/v1/eval/summary'),
  recordings: () => call<Recordings>(`${import.meta.env.BASE_URL}recordings.json`),
}

/** Steps that state a fact. Plans and searches are shown as labels, not as steps. */
export const isClaim = (n: StepNode) => !['plan', 'retrieve'].includes(n.kind)

/** What each claim step is called on screen. */
export function stepNames(nodes: StepNode[]): Record<string, string> {
  const names: Record<string, string> = {}
  let i = 0
  for (const n of nodes.filter(isClaim)) {
    names[n.id] = n.kind === 'synthesize' ? 'Final answer' : `Step ${++i}`
  }
  return names
}

export const percent = (x: number) => `${Math.round(100 * Math.min(1, Math.max(0, x)))}%`
