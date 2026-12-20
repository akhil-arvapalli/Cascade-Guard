import { useEffect, useState } from 'react'
import { DemoPage } from './DemoPage'
import { ResultsPage } from './ResultsPage'
import { RunsPage } from './RunsPage'

const PAGES = [
  ['', 'Demo'],
  ['runs', 'Runs'],
  ['results', 'Results'],
] as const

export default function App() {
  const [hash, setHash] = useState(location.hash)
  useEffect(() => {
    const update = () => setHash(location.hash)
    addEventListener('hashchange', update)
    return () => removeEventListener('hashchange', update)
  }, [])
  const [page, arg = ''] = hash.replace(/^#\/?/, '').split('/')
  return (
    <>
      <header className="top">
        <h1>CascadeGuard</h1>
        <p>Finds the step where an AI agent went wrong</p>
        <nav>
          {PAGES.map(([path, label]) => (
            <a key={path} href={`#/${path}`} aria-current={page === path ? 'page' : undefined}>
              {label}
            </a>
          ))}
        </nav>
      </header>
      {page === 'runs' ? <RunsPage key={arg} runId={arg} /> : page === 'results' ? <ResultsPage /> : <DemoPage />}
    </>
  )
}
