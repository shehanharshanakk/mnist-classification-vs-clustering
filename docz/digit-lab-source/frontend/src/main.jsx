import React, {useEffect, useRef, useState} from 'react'
import {createRoot} from 'react-dom/client'
import DrawingStudio from './DrawingStudio'
import {ClusteringStudio, ClusteringResults} from './Clustering'
import {PredictionStudio, Results} from './Results'
import {LiveComparison, PerformanceComparison} from './ClusterComparison'
import SupervisedPerformance from './SupervisedPerformance'
import FeatureExplorer from './FeatureExplorer'
import Icon from './Icon'
import './style.css'

const modes = {mock: 'MOCK MODE', real: 'Real inference', preprocess_only: 'Preview only'}

async function api(route, payload, signal) {
  let response
  try {
    response = await fetch(route, payload ? {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload), signal,
    } : {cache: 'no-store'})
  } catch {
    throw new Error('Cannot reach FastAPI. Check that the local server is running.')
  }
  const body = await response.json().catch(() => null)
  if (!response.ok || !body) {
    throw new Error(typeof body?.detail === 'string' ? body.detail : 'The local API could not process the request.')
  }
  return body
}

function App() {
  const canvas = useRef(null)
  const revision = useRef(0)
  const fileSelection = useRef(0)
  const pending = useRef(false)
  const [strokes, setStrokes] = useState([])
  const [width, setWidth] = useState(24)
  const [upload, setUpload] = useState(null)
  const [drawing, setDrawing] = useState(false)
  const [padKey, setPadKey] = useState(0)
  const [health, setHealth] = useState(null)
  const [selected, setSelected] = useState('')
  const [connection, setConnection] = useState('Connecting')
  const [result, setResult] = useState(null)
  const [preview, setPreview] = useState(null)
  const [learningMode, setLearningMode] = useState('supervised')
  const [detailed, setDetailed] = useState(false)
  const [clusterModels, setClusterModels] = useState(null)
  const [clusterModelError, setClusterModelError] = useState('')
  const [clusterSelection, setClusterSelection] = useState('')
  const [clusterResult, setClusterResult] = useState(null)
  const [clusterError, setClusterError] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState('')
  const models = health?.models ?? []
  const model = models.includes(selected) ? selected : models[0] ?? ''
  const supervised = learningMode === 'supervised'
  const clusterModel = clusterModels?.find(item => item.name === clusterSelection) ?? clusterModels?.[0]

  const comparison = clusterResult?.results ? clusterResult : null
  const activeCluster = comparison
    ? comparison.results.find(row => row.model === clusterModel?.name)
    : clusterResult

  async function refreshClusterModels() {
    setClusterModelError('')
    try {
      setClusterModels((await api('/clustering/models')).models)
    } catch (failure) {
      setClusterModels([])
      setClusterModelError(failure.message)
    }
  }

  function openClustering() {
    setLearningMode('clustering')
    refreshClusterModels()
  }

  async function checkHealth() {
    try {
      setHealth(await api('/health'))
      setConnection('Backend online')
    } catch {
      setHealth(null)
      setConnection('Backend offline')
    }
  }

  useEffect(() => {
    checkHealth()
    const timer = window.setInterval(checkHealth, 15000)
    return () => window.clearInterval(timer)
  }, [])

  function invalidate() {
    revision.current++
    setResult(null)
    setClusterResult(null)
    setPreview(null)
    setError('')
    setClusterError('')
  }

  useEffect(() => {
    if (drawing || (!upload && !strokes.length)) return
    const current = revision.current
    const original = upload?.image ?? canvas.current.toDataURL('image/png')
    const controller = new AbortController()
    setPreview({original, pending: true})
    const timer = window.setTimeout(async () => {
      try {
        const normalized = await api('/preprocess', {image: original}, controller.signal)
        if (!controller.signal.aborted && revision.current === current) {
          setPreview({original, normalized: normalized.preview})
        }
      } catch {
        if (!controller.signal.aborted && revision.current === current) {
          setPreview({original, unavailable: true})
        }
      }
    }, 180)
    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [drawing, strokes, upload])

  function clear() {
    invalidate()
    setDrawing(false)
    setPadKey(key => key + 1)
    setStrokes([])
    setUpload(null)
  }

  function undo() {
    if (drawing || (!upload && !strokes.length)) return
    invalidate()
    if (upload) setUpload(null)
    else setStrokes(previous => previous.slice(0, -1))
  }

  function selectFile(event) {
    const file = event.target.files?.[0]
    event.target.value = ''
    if (!file) return
    const selection = ++fileSelection.current
    if (file.type !== 'image/png' || file.size > 4 * 1024 * 1024) {
      setError('Choose a PNG image up to 4 MiB.')
      return
    }
    const current = revision.current
    const reader = new FileReader()
    reader.onload = () => {
      if (current !== revision.current || selection !== fileSelection.current) return
      invalidate()
      setDrawing(false)
      setUpload({name: file.name, image: reader.result})
    }
    reader.onerror = () => {
      if (current === revision.current && selection === fileSelection.current) setError('Could not read the selected PNG.')
    }
    reader.readAsDataURL(file)
  }

  async function predict(compare = false) {
    if (pending.current || drawing || (!supervised && !clusterModel)) return
    const reportError = supervised ? setError : setClusterError
    if (!upload && !strokes.length) {
      reportError('Draw one digit or upload a PNG to begin.')
      return
    }
    const current = revision.current
    const image = upload?.image ?? canvas.current.toDataURL('image/png')
    if (supervised) setResult(null)
    else setClusterResult(null)
    pending.current = true
    setLoading(compare ? 'Comparing models…' : supervised ? 'Predicting digit…' : 'Assigning cluster…')
    reportError('')
    try {
      const payload = supervised ? {image, ...(!compare && model ? {model} : {})} : {image, model: clusterModel.name}
      const output = !supervised && compare
        ? await api('/cluster/compare', {image})
        : await api(supervised ? '/predict' : '/cluster', payload)
      setConnection('Backend online')
      if (revision.current === current) {
        if (!supervised) setClusterResult({...output, original: image})
        else if (output.errors.length && !output.predictions.length) {
          throw new Error(output.errors.map(item => item.message).join(' '))
        } else setResult({...output, compare, original: image})
      }
    } catch (failure) {
      if (revision.current === current) reportError(failure.message)
      checkHealth()
    } finally {
      pending.current = false
      setLoading('')
    }
  }

  useEffect(() => {
    function shortcut(event) {
      if (event.defaultPrevented || event.isComposing || event.target.closest?.('input, textarea, select, [contenteditable]') || event.altKey || event.repeat) return
      const key = event.key.toLowerCase()
      if (key === 'z' && (event.ctrlKey || event.metaKey) && !event.shiftKey) {
        event.preventDefault()
        undo()
      } else if (!event.ctrlKey && !event.metaKey && (key === 'escape' || (key === 'enter' && !event.target.closest?.('a, button, summary')))) {
        event.preventDefault()
        if (key === 'escape') clear()
        else predict()
      }
    }
    window.addEventListener('keydown', shortcut)
    return () => window.removeEventListener('keydown', shortcut)
  })

  const mode = result?.mode ?? health?.mode
  return <>
    <header className="topbar">
      <div className="shell topbar-inner">
        <div className="brand"><span className="brand-mark"><Icon name="pen" /></span>
          <h1>Handwritten Digit Lab</h1>
        </div>
        <div className="status-group">
          {mode && <span className="mode-label"><Icon name="bolt" />{modes[mode]}</span>}
          <button className="status" onClick={checkHealth} title="Refresh backend status">
            <span className={'status-dot ' + (connection === 'Backend online' ? 'online' : '')} />{connection}
          </button>
          <span className="classifier-count"><Icon name="layers" />{models.length} {models.length === 1 ? 'classifier' : 'classifiers'}</span>
        </div>
      </div>
    </header>
    <div className="shell studio-layout">
      <nav onClick={event => {
        const hash = event.target.closest('a')?.hash
        if (hash === '#research') document.querySelector(hash).open = true
        if (hash) requestAnimationFrame(() => document.querySelector(hash)?.scrollIntoView())
      }} className="studio-nav" aria-label="Studio sections">
        {supervised ? <>
        <a href="#drawing-title" aria-label="Drawing Studio" title="Drawing Studio"><Icon name="pen" /></a>
        <a href={result?.compare ? "#results" : "#research"} aria-label="Model Comparison" title="Model Comparison"><Icon name="chart" /></a>
        <a href="#preprocessing" onClick={() => setDetailed(true)} aria-label="Preprocessing" title="Preprocessing"><Icon name="image" /></a>
        <a href={result ? "#model-information" : "#research"} onClick={() => setDetailed(true)} aria-label="Model Information" title="Model Information"><Icon name="book" /></a>
        </> : <>
          <a href="#drawing-title" aria-label="Drawing Studio" title="Drawing Studio"><Icon name="pen" /></a>
          <a href="#clustering" aria-label="Unsupervised Clustering" title="Unsupervised Clustering"><Icon name="layers" /></a>
          <a href={activeCluster ? "#clustering-analysis" : "#research"} onClick={() => setDetailed(true)} aria-label="Clustering Analysis" title="Clustering Analysis"><Icon name="chart" /></a>
        </>}
      </nav>
      <main className="studio-main">
      <div className="workspace">
        <div>
          <DrawingStudio {...{canvas, padKey, strokes, width, upload, drawing, setWidth, selectFile, clear, undo}}
            onStart={() => { invalidate(); setDrawing(true) }}
            onStroke={stroke => { setDrawing(false); setStrokes(previous => [...previous, stroke]) }} />
        </div>
        <div className="prediction-column">
          <fieldset className="learning-selector">
            <legend className="sr-only">Learning mode</legend>
            <label><input type="radio" name="learning" checked={supervised} onChange={() => setLearningMode('supervised')} /><span>Supervised Classification</span></label>
            <label><input type="radio" name="learning" checked={!supervised} onChange={openClustering} /><span>Unsupervised Clustering</span></label>
          </fieldset>
          <fieldset className="learning-selector view-selector">
            <legend className="sr-only">Result detail</legend>
            {['Simple', 'Detailed'].map((label,i) => <label key={label}>
              <input type="radio" name="detail" checked={detailed === Boolean(i)} onChange={() => setDetailed(Boolean(i))} />
              <span>{label}</span>
            </label>)}
          </fieldset>
          {supervised ? <>
            <PredictionStudio detailed={detailed} {...{models, model, mode, result, preview, error, loading, drawing, predict}}
              onSelect={value => { setSelected(value); if (!result?.compare) setResult(null); setError('') }} />
            <p className="learning-note"><strong>Supervised Learning · Classification</strong> · Models trained on labeled MNIST images predict digit classes from 0 to 9.</p>
          </> : <ClusteringStudio detailed={detailed} api={api} image={clusterResult?.original} models={clusterModels} model={clusterModel} result={activeCluster}
            error={clusterError || clusterModelError || error} loading={loading} drawing={drawing}
            preview={preview} onSelect={name => { setClusterSelection(name); if (!comparison) setClusterResult(null); setClusterError('') }}
            comparison={comparison} onCompare={() => predict(true)} onAssign={() => predict()} onRefresh={refreshClusterModels} />}
        </div>
      </div>
      {supervised && result && <Results {...{result, model, detailed}} onSelect={name => { setSelected(name); setDetailed(true) }} />}
      {!supervised && comparison && <LiveComparison comparison={comparison} selected={clusterModel?.name} onSelect={setClusterSelection} />}
      {!supervised && detailed && activeCluster && <ClusteringResults model={clusterModel} result={activeCluster} />}
      {detailed && <FeatureExplorer model={supervised ? model : clusterModel?.name} image={preview?.pending ? null : preview?.original} api={api} />}
      <details key={learningMode} id="research" className="panel research">
        <summary>{supervised ? 'Supervised' : 'Clustering'} performance · Research comparisons</summary>
        {supervised ? <SupervisedPerformance /> : <PerformanceComparison models={clusterModels ?? []} />}
      </details>
      </main>
    </div>
  </>
}

createRoot(document.getElementById('root')).render(<App />)


