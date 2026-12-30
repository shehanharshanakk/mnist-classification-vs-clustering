import React from 'react'
import {Gallery, ClusterSummary} from './Gallery'
import Icon from './Icon'

const metrics = {ARI: 0.8367, NMI: 0.8474, Homogeneity: 0.8470, Completeness: 0.8479, 'V-measure': 0.8474}
const distanceFormat = new Intl.NumberFormat(undefined, {minimumFractionDigits: 4, maximumFractionDigits: 4})
const percent = new Intl.NumberFormat(undefined, {style: 'percent', maximumFractionDigits: 1})
const flat = ['28×28 grayscale', 'Flatten (784 pixels)']
const centroid = ['Nearest centroid', 'Cluster ID']
const descriptions = {
  'k-Means': {
    steps: ['28×28 grayscale', 'Deskew/center', 'HOG (1,296)', 'PCA (100)', ...centroid],
    text: 'Cluster numbers are arbitrary identifiers. They do not represent digit labels.'
  },
  GMM: {
    steps: [...flat, 'PCA (50)', 'Gaussian mixture', 'Component membership'],
    text: 'GMM estimates membership in Gaussian components using their fitted means, covariances, and weights. k-Means assigns the nearest centroid.',
    link: 'View membership probabilities'
  },
  'Mini-Batch k-Means': {
    steps: [...flat, 'PCA (154 components, 95% variance retained)', ...centroid],
    text: 'During fitting, Mini-Batch k-Means updates centroids from small batches. Conventional k-Means uses the full fit set for each update. Inference assigns the nearest fitted centroid.'
  },
  'k-Means (Autoencoder AE-32)': {
    steps: [...flat, '256 ReLU units', '64 ReLU units', '32 linear latent features', ...centroid],
    text: 'The trained encoder compresses 784 pixels into 32 learned features. k-Means assigns the closest fitted centroid in that feature space.'
  },
  'Agglomerative Clustering (Ward)': {
    steps: [...flat, 'PCA (50)', 'Nearest fitted sample', 'Approximate cluster'],
    text: 'Ward clustering has no native prediction for new inputs. We approximate the association using the nearest fitted image in PCA space.',
    action: 'Find nearest sample', link: 'View nearest reference'
  },
  DBSCAN: {
    steps: [...flat, 'PCA (50)', 'Nearest fitted core', 'Compare distance with epsilon'],
    text: 'DBSCAN has no native prediction. We approximate the association using the nearest fitted core within its epsilon radius.',
    action: 'Find nearest core', link: 'View nearest core and threshold'
  }
}

export function ClusteringStudio({api, image, detailed, models, model, result, error, loading, drawing, preview, onSelect, onAssign, comparison, onCompare, onRefresh}) {
  const normalized = result?.preview ?? preview?.normalized
  const gmm = model?.name === 'GMM'
  const modelName = model?.name ?? 'k-Means'
  const info = descriptions[modelName] ?? descriptions['k-Means']
  return <section id="clustering" className="panel studio prediction-studio clustering-panel" aria-labelledby="clustering-title">
    <div className="studio-heading"><h2 id="clustering-title"><Icon name="layers" />Unsupervised Clustering</h2></div>
    <div className="preview-row studio-preview">
      <div className="preview-pixels">{normalized ? <img src={normalized} alt="Normalized 28 by 28 clustering input" /> : <span>28 × 28</span>}</div>
      <div><strong>MNIST input preview</strong><p>28 × 28 grayscale</p></div>
    </div>
    <label className="field">Clustering model
      <select value={model?.name ?? ''} disabled={!model || Boolean(loading)} onChange={event => onSelect(event.target.value)}>
        {!model && <option value="">{models === null ? 'Loading models…' : 'No clustering model loaded'}</option>}
        {models?.map(item => <option key={item.name} value={item.name}>{item.name} ({item.n_clusters} {item.n_clusters === 1 ? 'cluster' : 'clusters'})</option>)}
      </select>
    </label>
    <div className="prediction-actions">
      <button className="button primary" disabled={!model || Boolean(loading || drawing)} onClick={onAssign}>
        <Icon name="play" />{info.action ?? 'Assign Cluster'} <kbd>Enter</kbd>
      </button>
      {model && <button className="button compare" disabled={Boolean(loading || drawing)} onClick={onCompare}>
        <Icon name="layers" />Compare All
      </button>}
      {!model && models !== null && <button className="button" onClick={onRefresh}>Refresh models</button>}
    </div>
    {loading && <p role="status">{loading}</p>}
    {error && <p className="error-message" role="alert">{error}</p>}
    {result && <div className="prediction-output" aria-live="polite">
      <span className="output-label">{model.association ? 'Approximate reference association' : gmm ? 'Assigned component' : 'Assigned cluster'}</span>
      <strong className="cluster-assignment">{result.noise_like ? 'Noise-like · no nearby core' : (gmm ? 'Component ' : 'Cluster ') + result.cluster}</strong>
      <ClusterSummary model={model} result={result} />
      {detailed && <small>{info.text}</small>}
    </div>}
    {result && result.cluster != null && model.fit_subset &&
      <Gallery key={model.name} {...{api, image, result, detailed}} />}
    {detailed && <details className="model-pipeline">
      <summary>{modelName} preprocessing pipeline</summary>
      <ol aria-label={modelName + ' preprocessing steps'}>
        {info.steps.map((step, index) => <li key={step}>{index > 0 && <span aria-hidden="true">→</span>}<b>{step}</b></li>)}
      </ol>
    </details>}
    {comparison ? <a href="#cluster-comparison" className="result-link">View comparison · {comparison.results.length} results</a> : detailed && result && <a href="#clustering-analysis" className="result-link">{info.link ?? 'View centroid distances'}</a>}
  </section>
}

function ClusterBars({values, format = value => value.toLocaleString(), assigned, kind, group = 'Cluster'}) {
  const maximum = Math.max(1, ...values)
  return <div className="distribution">
    {values.map((value, index) => <div key={index} className={'distribution-row cluster-bar ' + (index === assigned ? 'selected' : '')}>
      <strong>{group} {index}</strong>
      <meter min="0" max={maximum} value={value} aria-label={group + ' ' + index + ' ' + kind} />
      <span>{format(value)}{index === assigned && <span className="sr-only"> · assigned {group.toLowerCase()}</span>}</span>
    </div>)}
  </div>
}

function ClusterInterpretation({result, model, gmm}) {
  const summary = result?.fit_composition ?? result?.labeled_evaluation
  const dataset = model?.association ? 'fit-subset' : model?.held_out ? 'held-out' : 'validation'
  const total = summary?.fit_total ?? summary?.validation_total
  const count = summary?.count_per_dominant_digit
  return <article className="panel detail-card interpretation-card" aria-labelledby="cluster-interpretation">
    <h3 id="cluster-interpretation"><Icon name="book" />Cluster Interpretation (Labeled Evaluation)</h3>
    {!result ? <p>Assign a cluster to see its labeled evaluation breakdown.</p> :
      !summary ? <p>Labeled evaluation counts are unavailable for this model.</p> :
      total === 0 ? <p>No labeled {dataset} images were assigned to this group.</p> :
      <>
        <p><strong>{summary.dominant_digits.length > 1 ? 'Tied most frequent digits' : 'Most frequent digit'} · {summary.dominant_digits.join(', ')}</strong></p>
        <p>{count.toLocaleString()} of {total.toLocaleString()} labeled {dataset} images assigned to {gmm ? 'Component' : 'Cluster'} {result.cluster}
          {' '}({percent.format(count / total)}){summary.dominant_digits.length > 1 ? ' per tied digit' : ''}.</p>
      </>}
    <p className="muted">The model was fitted on unlabeled features. Digit associations were calculated afterward using labeled {dataset} data. The percentage describes the labeled images assigned to that group.</p>
    {summary?.digit_counts && <ClusterBars values={summary.digit_counts} group="Digit" kind={dataset + ' image count'} />}
  </article>
}

function EvaluationMetrics({title, description, values}) {
  const labels = {noise_fraction: 'Noise fraction', purity: 'Purity', silhouette: 'Silhouette', davies_bouldin: 'Davies–Bouldin', calinski_harabasz: 'Calinski–Harabasz'}
  return <article className="panel detail-card agreement-card">
    <h3><Icon name="target" />{title}</h3>
    <p className="muted">{description}</p>
    <dl className="cluster-metrics">
      {Object.entries(values).filter(([key]) => !['sample_count', 'n_clusters'].includes(key)).map(([key, value]) =>
        <div key={key}><dt>{labels[key] ?? key}</dt><dd>{value == null ? 'N/A' : value.toFixed(4)}</dd></div>)}
    </dl>
  </article>
}

function DensityResults({model, result}) {
  const core = result?.nearest_core
  const noise = model.noise_count
  const total = model.cluster_sizes.reduce((sum, count) => sum + count, noise)
  return <>
    <article className="panel detail-card">
      <h3><Icon name="chart" />Nearest fitted core</h3>
      {core ? <>
        <img width="112" height="112" style={{imageRendering: 'pixelated'}} src={core.image} alt="Nearest DBSCAN core sample" />
        <p>Euclidean distance {distanceFormat.format(core.euclidean_distance)} {result.noise_like ? '>' : '≤'} ε {distanceFormat.format(result.epsilon)}</p>
        <p>{result.noise_like ? 'Outside the radius. No associated cluster.' : 'Within the radius of a core in cluster ' + core.cluster + '.'}</p>
      </> : <p>Draw a digit to compare its PCA distance with ε = {distanceFormat.format(model.epsilon)}.</p>}
      <p className="muted">DBSCAN connects dense neighborhoods. A core has at least {model.min_samples} samples within ε, including itself. Nearby border points join the cluster. Samples beyond every core radius are noise.</p>
    </article>
    <article className="panel detail-card">
      <h3><Icon name="layers" />Fit-subset sizes</h3>
      <ClusterBars values={model.cluster_sizes} kind="fit count" />
      <p>Noise · {noise.toLocaleString()} of {total.toLocaleString()} ({(100 * noise / total).toFixed(2)}%)</p>
      <p className="muted">{model.core_count.toLocaleString()} core samples. Noise is excluded from the cluster count.</p>
    </article>
    <article className="panel detail-card">
      <h3><Icon name="book" />Fit-subset digit composition</h3>
      <p className="muted">Digit labels were used after fitting. Counts describe the fitted groups.</p>
      {Object.entries(model.digit_counts).map(([id, counts]) =>
        <details key={id} open={id === String(result?.noise_like ? -1 : result?.cluster ?? 0)}>
          <summary>{id === '-1' ? 'Noise' : 'Cluster ' + id}</summary>
          <ClusterBars values={counts} group="Digit" kind="fit count" />
        </details>)}
    </article>
    <EvaluationMetrics title="Fit-subset metrics" values={model.fit_subset}
      description="ARI, NMI and purity include noise as a separate group. Only one cluster remains after excluding noise." />
  </>
}

export function ClusteringResults({model, result}) {
  const gmm = model?.name === 'GMM'
  const ward = model?.association === 'nearest_fit_sample'
  return <section id="clustering-analysis" className="details" aria-labelledby="clustering-analysis-title">
    <div className="section-heading"><h2 id="clustering-analysis-title">Clustering analysis</h2></div>
    <div className="results-grid clustering-results">
      {model?.name === 'DBSCAN' ? <DensityResults model={model} result={result} /> : <>
      <ClusterInterpretation result={result} model={model} gmm={gmm} />
      {gmm ?
        <article className="panel detail-card distribution-card">
          <h3><Icon name="chart" />Component membership probabilities</h3>
          <p className="muted">These probabilities describe membership in the fitted Gaussian components. Digit associations are reported separately from labeled evaluation data.</p>
          {result?.probabilities ? <ClusterBars values={result.probabilities} assigned={result.cluster} kind="membership probability" group="Component" format={value => percent.format(value)} />
            : <p className="muted">Assign a component to see membership probabilities.</p>}
        </article>
      : <>
      {ward ? <article className="panel detail-card">
        <h3><Icon name="chart" />Nearest MNIST reference</h3>
        {result?.nearest_reference ? <>
          <img width="112" height="112" style={{imageRendering: 'pixelated'}} src={result.nearest_reference.image} alt="Nearest fitted MNIST sample" />
          <p>Euclidean distance in PCA space · {distanceFormat.format(result.nearest_reference.euclidean_distance)}</p>
        </> : <p>Draw a digit and find its nearest sample.</p>}
        <p className="muted">Each image starts in its own group. Ward linkage repeatedly merges the pair with the smallest increase in within-group squared error until ten clusters remain.</p>
      </article> : <article className="panel detail-card distribution-card">
        <h3><Icon name="chart" />Centroid distances</h3>
        <p className="muted">Euclidean distance in {model?.name === 'k-Means (Autoencoder AE-32)' ? 'the 32-dimensional encoder space' : 'PCA space'}. Lower distance means more similar.</p>
        {result ? <ClusterBars values={result.distances} assigned={result.cluster} kind="distance" format={value => distanceFormat.format(value)} />
          : <p className="muted">Assign a cluster to see distances for this input.</p>}
      </article>}
      <article className="panel detail-card">
        <h3><Icon name="layers" />{model?.fit_subset ? 'Fit-subset cluster sizes' : 'Training cluster sizes'}</h3>
        {model ? <ClusterBars values={model.cluster_sizes} kind="training image count" />
          : <p className="muted">Cluster sizes are available when the fitted model is loaded.</p>}
      </article>
      </>}
      {model?.fit_subset ? <>
        <EvaluationMetrics title="Fit-subset metrics" description={ward ? '10,000 fitted images. Silhouette uses a 5,000-image sample. No held-out predictions.' : 'Scores supplied by the fit-subset export.'} values={model.fit_subset} />
        {model.held_out && <EvaluationMetrics title="Held-out evaluation" description={'Calculated from ' + model.held_out.sample_count.toLocaleString() + ' exported held-out assignments and digit labels.'} values={model.held_out} />}
      </> : <EvaluationMetrics title="Offline validation" description="Measured against 1,000 labeled MNIST validation images. Labels were used only for evaluation. These metrics summarize the validation set." values={metrics} />}
      </>}
    </div>
  </section>
}

