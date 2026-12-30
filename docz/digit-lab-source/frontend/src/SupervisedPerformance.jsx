import React, {useState} from 'react'
import Icon from './Icon'
import './SupervisedPerformance.css'

// Section 3.3, Tables 32–34. Accuracies and SD use percentage units.
// This dataset is independent of the live registry and prediction responses.
const scores = [
  ['MLP', 98.67, 0.40, 98.80, 0.9881],
  ['RBF SVM (DHOG + PCA)', 99.01, 0.19, 98.70, 0.9870],
  ['CNN Ensemble', null, null, 98.70, 0.9870],
  ['Softmax Regression', 98.20, 0.27, 98.20, 0.9821],
  ['QDA', 98.41, 0.45, 98.10, 0.9812],
  ['k-NN (HOG + PCA)', 98.33, 0.36, 97.70, 0.9770],
  ['Gradient Boosting', 97.91, 0.20, 97.60, 0.9763],
  ['Random Forest', 97.23, 0.29, 97.40, 0.9742],
  ['RBF SVM (raw pixels)', null, null, 97.30, null],
  ['LDA', 97.56, 0.36, 97.00, 0.9699],
  ['Gaussian Naive Bayes', 95.21, 0.23, 95.30, 0.9534],
  ['k-NN (raw pixels)', null, null, 94.70, null],
  ['Nearest Centroid', 93.99, 0.56, 94.10, 0.9405],
  ['Decision Tree', 89.54, 0.72, 91.60, 0.9153],
  ['Most Frequent Baseline', null, null, 11.40, 0.0205, true],
  ['Random Proportional Baseline', null, null, 9.10, 0.0904, true]
].map(([name, cv, sd, validation, f1, baseline = false]) => ({name, cv, sd, validation, f1, baseline}))

const pairs = [
  ['Gaussian Naive Bayes', 79.8, 95.3], ['Decision Tree', 80.3, 91.6],
  ['Nearest Centroid', 83.5, 94.1], ['LDA', 89.2, 97.0],
  ['Softmax Regression', 92.3, 98.2], ['k-NN', 94.7, 97.7],
  ['Random Forest', 95.0, 97.4], ['QDA', 96.2, 98.1], ['RBF SVM', 97.3, 98.7]
]

const metrics = {validation: 'Validation accuracy', cv: 'CV accuracy', f1: 'Macro F1'}

function display(row, key) {
  if (row[key] == null) return 'N/A'
  if (key === 'cv') return row.cv.toFixed(2) + ' ± ' + row.sd.toFixed(2) + '%'
  if (key === 'validation') return row.validation.toFixed(2) + '%'
  return row.f1.toFixed(4)
}

function sorted(rows, key, ascending = false) {
  return [...rows].sort((a, b) => {
    if (a[key] == null || b[key] == null) return Number(a[key] == null) - Number(b[key] == null)
    const difference = key === 'name' ? a.name.localeCompare(b.name) : a[key] - b[key]
    return ascending ? difference : -difference
  })
}

function ScoreChart() {
  const [metric, setMetric] = useState('validation')
  const [baselines, setBaselines] = useState(false)
  const rows = sorted(scores.filter(row => baselines || !row.baseline), metric)
  const max = metric === 'f1' ? 1 : 100
  const min = baselines ? 0 : max * 0.88
  const position = value => (value - min) / (max - min) * 100 + '%'
  return <article className="panel detail-card">
    <h3><Icon name="chart" />Reported classifier results</h3>
    <div className="score-controls">
      {Object.entries(metrics).map(([key, label]) => <button key={key} aria-pressed={metric === key} onClick={() => setMetric(key)}>{label}</button>)}
      <label><input type="checkbox" checked={baselines} onChange={e => setBaselines(e.target.checked)} /> Include research baselines</label>
    </div>
    <p className="muted">{metric === 'cv' ? 'Dots mark cross-validation means. Whiskers span one standard deviation on either side.' :
      metric === 'f1' ? 'Macro F1 gives each digit class equal weight.' : 'Each dot shows the share of validation images classified correctly.'} N/A means the report supplied no value.</p>
    <div className="score-row score-axis"><span>Classifier</span><div>{[0, 1, 2, 3, 4].map(i =>
      <span key={i}>{(min + i * (max - min) / 4).toFixed(max === 1 ? 2 : 0)}{max === 1 ? '' : '%'}</span>)}</div><span>{metric === 'cv' ? 'Mean ± SD' : metrics[metric]}</span></div>
    {rows.map(row => <div key={row.name} className="score-row">
      <span>{row.name}</span>
      <div className="score-track" aria-hidden="true">
        {row[metric] != null && <>
          {metric === 'cv' && <i className="score-whisker" style={{left: position(row.cv - row.sd), width: 200 * row.sd / (max - min) + '%'}} />}
          <i className="score-point" style={{left: position(row[metric])}} />
        </>}
      </div>
      <strong>{display(row, metric)}</strong>
    </div>)}
  </article>
}

function ScoreTable() {
  const [sort, setSort] = useState({key: 'validation', ascending: false})
  return <article className="panel detail-card">
    <h3><Icon name="layers" />Reported performance table</h3>
    <div className="table-wrap" tabIndex={0}><table aria-label="Reported supervised performance">
      <thead><tr>{Object.entries({name: 'Classifier', ...metrics}).map(([key, label]) => {
        const active = sort.key === key
        return <th key={key} scope="col" aria-sort={active ? (sort.ascending ? 'ascending' : 'descending') : 'none'}>
          <button onClick={() => setSort({key, ascending: active ? !sort.ascending : key === 'name'})}>
            {label}{active ? (sort.ascending ? ' ↑' : ' ↓') : ' ↕'}
          </button>
        </th>
      })}</tr></thead>
      <tbody>{sorted(scores, sort.key, sort.ascending).map(row => <tr key={row.name}>
        <th scope="row">{row.name}{row.baseline && <small> · Research only</small>}</th>
        {Object.keys(metrics).map(key => <td key={key}>{display(row, key)}</td>)}
      </tr>)}</tbody>
    </table></div>
    <p className="muted">CV shows mean ± standard deviation. The report gives only validation accuracy for the two raw-pixel variants here. Baselines are excluded from live inference.</p>
  </article>
}

function FeatureCharts() {
  return <article className="panel detail-card">
    <h3><Icon name="chart" />Effect of feature engineering</h3>
    <p className="muted">Paired bars show reported validation accuracy on a 0–100% scale. Gains are percentage-point differences on a 0–16 scale. QDA uses PCA-50 for the raw-input comparison.</p>
    <div className="feature-row feature-key"><span>Classifier</span><span>Raw / engineered accuracy</span><span>Improvement</span></div>
    {pairs.map(([name, raw, engineered]) => <div key={name} className="feature-row">
      <strong>{name}</strong>
      <div>{[raw, engineered].map((value, i) => <div className="feature-line" key={i}>
        <span>{i ? 'Engineered' : 'Raw'}</span><meter max="100" value={value} aria-label={name + (i ? ' engineered' : ' raw')} />
        <span>{value.toFixed(1)}%</span>
      </div>)}</div>
      <div className="feature-gain"><meter max="16" value={engineered - raw} aria-label={name + ' gain in percentage points'} />
        <strong>+{(engineered - raw).toFixed(1)} pp</strong></div>
    </div>)}
  </article>
}

export default function SupervisedPerformance() {
  return <section className="details supervised-report" aria-labelledby="supervised-heading">
    <div className="section-heading"><h2 id="supervised-heading">Supervised classification performance</h2></div>
    <p>Academic report · Section 3.3, Tables 32–34. These historical experiments are independent of live drawings. The deployed classifiers have not been re-evaluated here.</p>
    <ScoreChart />
    <ScoreTable />
    <FeatureCharts />
    <article className="panel detail-card interpretation-card">
      <h3><Icon name="book" />Reading the results</h3>
      <p><strong>Validation.</strong> MLP led at 98.80%. The engineered RBF SVM and CNN Ensemble each reached 98.70%. A gap of 0.10 percentage points alone cannot reliably distinguish these three classifiers.</p>
      <p><strong>Cross-validation.</strong> The engineered RBF SVM had the highest mean accuracy at 99.01% ± 0.19 percentage points. The CNN Ensemble was not cross-validated. Random Forest used 100 trees during cross-validation and 300 in its final configuration.</p>
      <p><strong>Feature representation.</strong> Gaussian Naive Bayes gained the most, rising from 79.8% to 95.3% (+15.5 percentage points). Engineered features may reduce redundant pixel information. The comparison does not isolate the effect of each preprocessing step.</p>
      <p><strong>Evaluation scope.</strong> The report reserved 2,000 images for testing and did not evaluate that set. Validation scores cannot establish final test performance.</p>
    </article>
  </section>
}
