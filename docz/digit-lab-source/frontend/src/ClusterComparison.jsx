import React, {useState} from 'react'
import Icon from './Icon'

const features = {
  'k-Means': 'HOG → PCA · 100',
  GMM: 'Pixels → PCA · 50',
  'Mini-Batch k-Means': 'Pixels → PCA · 154',
  'k-Means (Autoencoder AE-32)': 'Autoencoder · 32',
  'Agglomerative Clustering (Ward)': 'Pixels → PCA · 50',
  DBSCAN: 'Pixels → PCA · 50'
}

const columns = {
  ARI: 'ARI', NMI: 'NMI', purity: 'Purity', silhouette: 'Silhouette',
  davies_bouldin: 'Davies–Bouldin', calinski_harabasz: 'Calinski–Harabasz',
  n_clusters: 'Clusters', noise_fraction: 'Noise'
}

function format(key, value) {
  if (value == null) return 'N/A'
  if (key === 'n_clusters') return String(value)
  if (key === 'noise_fraction' || key === 'purity') return (100 * value).toFixed(2) + '%'
  return value.toFixed(4)
}

function evidence(row) {
  if (row.nearest_core) return 'Core distance ' + row.nearest_core.euclidean_distance.toFixed(4) +
    (row.noise_like ? ' > ' : ' ≤ ') + 'ε ' + row.epsilon.toFixed(4)
  if (row.nearest_reference) return 'Reference distance ' + row.nearest_reference.euclidean_distance.toFixed(4)
  if (row.probabilities) return 'Component membership ' + (100 * row.probabilities[row.cluster]).toFixed(2) + '%'
  return 'Centroid distance ' + row.distances[row.cluster].toFixed(4)
}

export function LiveComparison({comparison, selected, onSelect}) {
  return <section className="details panel detail-card cluster-report" id="cluster-comparison">
    <h3><Icon name="layers" />Same drawing · individual results</h3>
    <p>Each model numbers its own groups. Matching IDs imply neither agreement nor a digit prediction. Select a model to inspect its details below.</p>
    {comparison.errors.map(error => <p role="alert" key={error.model}>{error.model} · {error.message}</p>)}
    <div className="table-wrap"><table aria-label="Live clustering comparison">
      <thead><tr><th>Model</th><th>Method</th><th>Result</th><th>Model-specific measure</th></tr></thead>
      <tbody>{comparison.results.map(row => <tr key={row.model} className={selected === row.model ? 'current' : ''}>
        <th scope="row"><button aria-pressed={selected === row.model} onClick={() => onSelect(row.model)}>{row.model}</button></th>
        <td>{row.native_prediction ? 'Native' : 'Approximate · nearest ' + (row.nearest_core ? 'core' : 'sample')}</td>
        <td className="table-digit">{row.noise_like ? 'Noise-like' : (row.probabilities ? 'Component ' : 'Cluster ') + row.cluster}</td>
        <td>{evidence(row)}</td>
      </tr>)}</tbody>
    </table></div>
  </section>
}

function Evaluation({models, held = false}) {
  const [metric, setMetric] = useState('ARI')
  const rows = models.map(model => ({
    name: model.name,
    scores: held ? model.held_out ?? {} : {...model.fit_subset, n_clusters: model.n_clusters}
  }))
  const values = rows.map(row => row.scores[metric]).filter(v => v != null)
  const low = Math.min(0, ...values)
  const high = Math.max(1, ...values)
  const title = held ? 'Held-out evaluation' : 'Fit subset'
  const direction = metric === 'davies_bouldin' ? 'Lower is better' :
    ['n_clusters', 'noise_fraction'].includes(metric) ? 'Descriptive only' : 'Higher is better'
  return <article className="panel detail-card cluster-report">
    <h3><Icon name="chart" />{title} · 10,000 MNIST images</h3>
    <p>{held ? 'Only native assignments with exported held-out labels are scored. Ward and DBSCAN have no held-out results.' :
      'These scores describe the images used for fitting. DBSCAN noise is a separate group for ARI, NMI and purity, excluded from the cluster count.'}</p>
    <label className="metric-choice">Chart metric
      <select value={metric} onChange={event => setMetric(event.target.value)}>
        {Object.entries(columns).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
      </select>{direction}
    </label>
    {values.length ? rows.map(({name, scores}) => <div className="metric-bar" key={name}>
      <span>{name}</span>
      {scores[metric] == null ? <span /> : <meter aria-label={name + ' ' + columns[metric]} min={low} max={high} value={scores[metric]} />}
      <strong>{format(metric, scores[metric])}</strong>
    </div>) : <p>N/A · No exported values for this metric.</p>}
    <div className="table-wrap" tabIndex={0}><table aria-label={title}>
      <thead><tr><th>Model</th><th>Features · dimensions</th>{Object.values(columns).map(label => <th key={label}>{label}</th>)}</tr></thead>
      <tbody>{rows.map(({name, scores}) => <tr key={name}>
        <th scope="row">{name}</th><td>{features[name] ?? 'N/A'}</td>
        {Object.keys(columns).map(key => <td key={key}>{format(key, scores[key])}</td>)}
      </tr>)}</tbody>
    </table></div>
  </article>
}

export function PerformanceComparison({models}) {
  const bundle = models.filter(model => model.fit_subset)
  if (!bundle.length) return null
  return <section className="details cluster-performance">
    <div className="section-heading"><h2>Clustering performance</h2></div>
    <p>Offline evaluations are independent of the current drawing. Adjusted Rand index (ARI) measures pair agreement corrected for chance. Normalized mutual information (NMI) measures shared information with digit labels. Purity counts the most frequent digit in each group.</p>
    <Evaluation models={bundle} />
    <Evaluation models={bundle} held />
    <article className="panel detail-card cluster-report">
      <h3><Icon name="book" />Reading the results</h3>
      <p><strong>Fit subset.</strong> Ward led the exported methods on ARI, NMI and purity. Its merges minimize the increase in within-group squared error, favoring compact groups in PCA space. These results describe the fitted images only.</p>
      <p><strong>Held-out images.</strong> GMM led all three label-based measures among the three evaluated methods. Gaussian components can accommodate different spreads and orientations, while nearest-centroid methods use distance alone. The representations also differ, so this comparison cannot isolate the cause.</p>
      <p><strong>Density.</strong> DBSCAN links core points through chains of overlapping neighborhoods. With ε ≈ 4.964 and a minimum of 10 samples, the fitted cores formed one connected group. Border images joined it and 10.85% remained noise. The rule imposes no target digit count.</p>
      <p><strong>Geometry.</strong> Silhouette, Davies–Bouldin and Calinski–Harabasz reflect separation and compactness in each feature space. PCA and autoencoder distances have different geometry, so cross-space rankings can mislead. N/A indicates missing or undefined scores.</p>
      {models.some(model => model.name === 'k-Means') && <p><strong>Legacy k-Means · HOG → PCA (100).</strong> Its separate 1,000-image validation summary remains in the individual view. Its evaluation protocol differs from this bundle.</p>}
    </article>
  </section>
}
