import React, {useEffect, useState} from 'react'
import './FeatureExplorer.css'

function ImageStages({image, data}) {
  const s = data.stages
  const [left, top, right, bottom] = s.box
  return <>
    <div className="trace-images">
      <figure><img src={image} alt="Original handwriting" /><figcaption>Original · {s.size.join(' × ')}</figcaption></figure>
      <figure>
        <svg viewBox={'0 0 ' + s.size.join(' ')} aria-label="Detected ink with tight bounding box" role="img">
          <image href={s.mask} width={s.size[0]} height={s.size[1]} />
          <rect x={left} y={top} width={right-left} height={bottom-top} fill="none" stroke="#ff846b" strokeWidth="2" vectorEffect="non-scaling-stroke" />
        </svg>
        <figcaption>Ink · {right-left} × {bottom-top}</figcaption>
      </figure>
      <figure><img src={s.crop} alt="Cropped grayscale ink" /><figcaption>Crop · {s.crop_size.join(' × ')}</figcaption></figure>
      <figure><img src={s.resized} alt="Resampled ink" /><figcaption>Resize · {s.resized_size.join(' × ')}</figcaption></figure>
      <figure><img src={s.normalized} alt="Centered and normalized pixels" /><figcaption>{data.members ? 'CNN input · 28 × 28 × 1' : 'Centered · 28 × 28'}</figcaption></figure>
    </div>
    <p>The box encloses ink at intensity 16 or higher. The crop keeps a one-pixel margin where possible. Lanczos resizing fits the longer side to 20 pixels. Placement starts at column {s.offset[0]}, row {s.offset[1]}. Division by 255 maps intensities to [0, 1] without changing the image geometry.</p>
  </>
}

function Hog({data}) {
  const {cell, bins, block} = data.settings
  const peak = Math.max(...data.histograms.flat(2)) || 1
  return <div className="trace-hog">
    <figure><img src={data.deskewed} alt="Deskewed image" /><figcaption>Deskew · 28 × 28</figcaption></figure>
    <figure>
      <svg viewBox="0 0 28 28" role="img" aria-label="Unsigned gradient orientations per cell">
        {data.histograms.map((row, y) => row.map((hist, x) =>
          <g key={x} transform={'translate(' + (x + .5)*cell + ' ' + (y + .5)*cell + ')'}>
            {hist.map((weight, i) => weight > 0 && <line key={i} x1={-cell*.44} x2={cell*.44}
              transform={'rotate(' + i*180/bins + ')'} stroke="#65f6e8" strokeWidth=".26" opacity={Math.sqrt(weight/peak)}>
              <title>Cell {x}, {y} · {i*180/bins}° · {weight}</title>
            </line>)}
          </g>))}
      </svg>
      <figcaption>Gradient orientations</figcaption>
    </figure>
    <p>Image moments correct slant and recenter the ink. Each {cell} × {cell} cell votes into {bins} unsigned gradient directions. Brighter lines show stronger votes on a square-root scale. Overlapping {block} × {block} cell blocks are normalized and concatenated into {data.hog.length} values.</p>
  </div>
}

function Vector({label, values, columns, description}) {
  const [index, setIndex] = useState(0)
  const peak = Math.max(...values.map(Math.abs)) || 1
  const rows = Math.ceil(values.length / columns)
  return <div className="trace-vector">
    <h4>{label} · {values.length} values</h4>
    <p>{description}</p>
    <svg viewBox={'0 0 ' + columns + ' ' + rows} role="img" aria-label={label + ' heatmap'} onPointerMove={event => {
      const value = event.target.dataset.index
      if (value !== undefined) setIndex(Number(value))
    }}>
      {values.map((value, i) => <rect key={i} data-index={i} x={i%columns} y={Math.floor(i/columns)} width=".94" height=".94"
        fill={value < 0 ? '#ec5847' : '#008b84'} fillOpacity={Math.abs(value)/peak}
        stroke={index === i ? '#162844' : 'none'} strokeWidth=".14" />)}
    </svg>
    <label>Index {index} <input type="range" min="0" max={values.length-1} value={index} aria-label={label + ' index'} onChange={e => setIndex(Number(e.target.value))} />
      <output>{values[index]}</output>
    </label>
    {values.length <= 32 && <ol start="0">{values.map((v,i) => <li key={i} title={String(v)}>{v.toFixed(5)}</li>)}</ol>}
  </div>
}

function layerLabel(layer) {
  const size = layer.kernel_size ?? layer.pool_size
  return [layer.type, size?.join('×'), layer.filters ?? layer.units, layer.activation].filter(Boolean).join(' ')
}

function Network({members}) {
  const [index, setIndex] = useState(0)
  return <div>
    <label>Inspect CNN <select value={index} onChange={e => setIndex(Number(e.target.value))}>
      {members.map((m,i) => <option value={i} key={m.name}>{m.name}</option>)}
    </select></label>
    <ol className="trace-flow">{members[index].layers.map((layer,i) => <li key={i}>{layerLabel(layer)}</li>)}</ol>
    <p>All {members.length} networks receive the same 28 × 28 × 1 tensor. Inference skips random augmentation and dropout. The ensemble averages the ten softmax outputs across networks and selects the highest mean.</p>
  </div>
}

function Trace({image, data}) {
  return <>
    <ImageStages image={image} data={data} />
    {data.hog && <Hog data={data} />}
    {data.members && <Network members={data.members} />}
    <h4>Model input · {data.shape.join(' × ')} · {data.dtype}</h4>
    <p>Read each heatmap from left to right, then down. Teal indicates positive values, coral negative and white zero. Intensity is relative to each vector’s largest absolute value. Hover or use the index slider to inspect exact values.</p>
    <div className="trace-vectors">
      <Vector label="Normalized pixels" values={data.pixels} columns={56} description={data.members ? 'Flattened here for inspection only. The network preserves the spatial layout.' : 'Row-major order, starting at the top left. Each chart row contains two image rows.'} />
      {data.hog && <Vector label="HOG" values={data.hog} columns={36} description="Each chart row contains one normalized block." />}
      {data.pca && <Vector label="PCA" values={data.pca} columns={data.pca.length === 154 ? 22 : 10} description={'Subtract the fitted mean and project ' + (data.hog?.length ?? 784) + ' values onto ' + data.pca.length + ' saved components.'} />}
      {data.scale != null && <Vector label="Scaled PCA" values={data.features} columns={10} description={'Divide each projected value by the saved global scale ' + data.scale + '.'} />}
      {data.encoder && <Vector label="Latent features" values={data.features} columns={8} description={'784 → ' + data.encoder.join(' ReLU → ') + ' linear. The final layer preserves negative values.'} />}
    </div>
  </>
}

export default function FeatureExplorer({model, image, api}) {
  const [open, setOpen] = useState(false)
  const [response, setResponse] = useState(null)
  useEffect(() => {
    if (!open || !model || !image) return
    const controller = new AbortController()
    const {signal} = controller
    api('/features', {model, image}, signal).then(data => {
      if (!signal.aborted) setResponse({model, image, data})
    }).catch(error => {
      if (!signal.aborted) setResponse({model, image, error: error.message})
    })
    return () => controller.abort()
  }, [open, model, image, api])
  const current = response?.model === model && response?.image === image ? response : null
  return <details className="panel feature-explorer" onToggle={event => setOpen(event.currentTarget.open)}>
    <summary>Preprocessing &amp; feature explorer · {model || 'Select a model'}</summary>
    {open && (!image || !model ? <p>Draw a digit or upload a PNG and select a loaded model.</p> :
      !current ? <p role="status">Reading model inputs…</p> :
      current.error ? <p role="alert">{current.error}</p> :
      <Trace key={model} image={image} data={current.data} />)}
  </details>
}
