import React from 'react'
import Icon from './Icon'

const percent = new Intl.NumberFormat(undefined, {style: 'percent', maximumFractionDigits: 1})
const explanations = {
  'k-NN': 'Finds the closest examples in the training set using Euclidean distance between raw pixels. Nearer neighbors contribute more to the digit vote.',
  'SVM (RBF, raw pixels)': 'Uses an RBF kernel to draw nonlinear decision boundaries directly in the space of normalized pixels.',
  'SVM (RBF, Deskew + HOG + PCA)': 'Deskews the image, summarizes local edge orientations with HOG, then projects and scales 100 PCA features for an RBF classifier.',
  'Random Forest': 'Combines 300 decision trees trained on deskewed HOG inputs projected into 100 PCA features. The estimate aggregates the trees’ class distributions.',
  'QDA': 'Deskews and centers the digit, then extracts HOG and 100 unscaled PCA features. Class-specific means, covariances, and priors determine the highest quadratic decision score.',
  'Softmax Regression': 'Uses deskewed HOG projected into 100 scaled PCA features. A linear model produces one logit per digit, which softmax converts to a class distribution.',
  'MLP (NumPy)': 'Deskews and centers the normalized 28×28 image, extracts 1,296 HOG features, projects to 100 PCA features, and applies the saved global scale. The fitted NumPy network uses 256 ReLU hidden units and ten softmax outputs in digit order.',
  'LDA': 'Deskews and centers the image, extracts 1,296 HOG features, and projects to 100 unscaled PCA features. LDA uses a shared, shrinkage-regularized covariance across classes. The exported linear coefficients and intercept give one discriminant score per digit, and the highest score determines the prediction.',
  'Gaussian Naive Bayes': 'Deskews and centers the image, extracts 1,296 HOG features, and projects to 100 unscaled PCA features. Within each digit class, it models the features as independent Gaussians with fitted means and smoothed variances. It combines their log-likelihoods with the class log prior, then normalizes the class scores into model-estimated probabilities.',
  'Nearest Centroid': 'Deskews and centers the normalized image and extracts 1,296 HOG features without PCA or scaling. It compares those features to ten fitted centroids, one mean feature vector per labeled digit, and predicts the digit with the smallest Euclidean distance.',
  'Decision Tree': 'Deskews and centers the image, extracts HOG, and projects it to 100 unscaled PCA features. Each split compares one feature to a fitted threshold: values at or below it go left. The digit with the largest saved class count at the reached leaf is the prediction.',
  'k-NN (HOG + PCA)': 'Deskews and centers the image, extracts 1,296 HOG features, projects to 100 PCA features, and divides by the saved global scale. It finds the four closest training examples by Euclidean distance and gives closer neighbors more weight. The baseline k-NN measures distances directly on 784 normalized pixels.',
  'Histogram Gradient Boosting': 'Uses deskewed HOG projected to 100 PCA features and divided by the saved global scale. It bins feature values and adds small trees in 300 sequential stages, each correcting errors from the current ensemble. A single Decision Tree uses one set of splits, while Random Forest aggregates trees trained independently.',
  'CNN Ensemble': 'Three convolutional networks trained with seeds 42, 43, and 44 read the same normalized 28×28 grayscale image. Each returns ten softmax probabilities. Their average determines the predicted digit.',
}

function Preview({src, large = false, original = false}) {
  return <div className={'preview-pixels' + (large ? ' large' : '')}>
    {src ? <img src={src} alt={original ? 'Original drawing or uploaded PNG' : 'Backend-preprocessed 28 by 28 grayscale digit'} /> : <span>{original ? '—' : '28 × 28'}</span>}
  </div>
}

const normalizedInput = 'Normalized 28×28 grayscale'
const hogPca = [normalizedInput, 'Deskew and center', 'HOG (1,296 features)', 'PCA (100 features)']
const pipelines = {
  'k-NN': [normalizedInput, '784 pixel features', 'k-NN'],
  'SVM (RBF, raw pixels)': [normalizedInput, '784 pixel features', 'RBF SVM'],
  'SVM (RBF, Deskew + HOG + PCA)': [...hogPca, 'Saved scaling', 'RBF SVM'],
  'Random Forest': [...hogPca, 'Random Forest'],
  'QDA': [...hogPca, 'QDA'],
  'Softmax Regression': [...hogPca, 'Saved scaling', 'Softmax Regression'],
  'MLP (NumPy)': [...hogPca, 'Saved scaling', 'MLP (256 ReLU units)', '10-way softmax'],
  'LDA': [...hogPca, 'Linear discriminant scores', 'Highest-scoring digit'],
  'Gaussian Naive Bayes': [...hogPca, 'Gaussian log-joint scores', 'Normalized class probabilities'],
  'Nearest Centroid': [normalizedInput, 'Deskew and center', 'HOG (1,296 features)', 'Euclidean class-centroid distance', 'Nearest digit'],
  'Decision Tree': [...hogPca, 'Decision Tree', 'Leaf class proportions'],
  'k-NN (HOG + PCA)': [...hogPca, 'Saved scaling', '4 nearest neighbors', 'Distance-weighted vote'],
  'Histogram Gradient Boosting': [...hogPca, 'Saved scaling', 'Histogram-binned tree ensemble'],
  'CNN Ensemble': [normalizedInput, 'Three CNNs', 'Average class probabilities', 'Highest-scoring digit'],
}

function PreprocessingPreview({model, preview, result}) {
  const steps = pipelines[model]
  const original = result?.original ?? preview?.original
  const normalized = result?.preview ?? preview?.normalized
  return <section className="preprocessing-card studio-preprocessing" id="preprocessing" aria-labelledby="preprocessing-title">
    <h3 id="preprocessing-title"><Icon name="image" />Preprocessing Preview</h3>
    <div className="preprocessing-pair">
      <figure><Preview src={original} large original /><figcaption>Original drawing or upload</figcaption></figure>
      <span aria-hidden="true">→</span>
      <figure><Preview src={normalized} large /><figcaption>Normalized 28×28 image</figcaption></figure>
    </div>
    {!normalized && preview?.pending && <p className="preview-status" role="status">Normalizing input…</p>}
    {!normalized && preview?.unavailable && <p className="preview-status" role="status">Normalized preview unavailable for this input.</p>}
    <details className="model-pipeline">
      <summary>Active Model Preprocessing Pipeline <span>{model || 'No classifier selected'}</span></summary>
      {steps ? <ol aria-label={model + ' preprocessing steps'}>
        {steps.map((step, index) => <li key={step}>{index > 0 && <span aria-hidden="true">→</span>}<b>{step}</b></li>)}
      </ol> : <p>Pipeline details are unavailable for this classifier.</p>}
    </details>
  </section>
}

function agreement(predictions) {
  if (predictions.length < 2) return null
  const tally = new Map()
  for (const {digit} of predictions) tally.set(digit, (tally.get(digit) ?? 0) + 1)
  const ranked = [...tally].sort((a, b) => b[1] - a[1])
  const [digit, count] = ranked[0]
  return {digit: count === ranked[1]?.[1] ? null : digit, count, total: predictions.length, ranked}
}

function Agreement({summary}) {
  if (!summary) return null
  const {digit, count, total} = summary
  const unanimous = count === total
  return <span className={'agreement ' + (unanimous ? 'agrees' : 'differs')}>
    {unanimous ? 'Full agreement' : digit === null ? 'Split decision' : 'Models disagree'} · {count}/{total} agree
  </span>
}

export function PredictionStudio({detailed, models, model, mode, result, preview, error, loading, drawing, predict, onSelect}) {
  const predictions = result?.predictions ?? []
  const summary = result?.compare ? agreement(predictions) : null
  const item = predictions[0]
  const digit = summary ? summary.digit : item?.digit
  const disabled = Boolean(loading || drawing)
  const caption = summary ? (digit === null ? 'Tied predictions' : 'Most predicted digit') : item?.model
  return <section className="panel studio prediction-studio" aria-labelledby="prediction-title">
    <div className="studio-heading">
      <h2 id="prediction-title"><Icon name="target" />Prediction Studio</h2>
    </div>
    <div className="preview-row studio-preview">
      <Preview src={result?.preview ?? preview?.normalized} />
      <div><strong>MNIST input preview</strong><p>28 × 28 grayscale</p></div>
    </div>
    <label className="field">Classifier
      <select value={model} onChange={event => onSelect(event.target.value)} disabled={!models.length || disabled}>
        {!models.length && <option value="">No classifiers available</option>}
        {models.map(name => <option key={name}>{name}</option>)}
      </select>
    </label>
    <div className="prediction-actions">
      <button className="button primary" disabled={disabled} onClick={() => predict()}><Icon name="play" />Predict Digit <kbd>Enter</kbd></button>
      <button className="button compare" disabled={disabled} onClick={() => predict(true)}><Icon name="layers" />Compare All Models</button>
    </div>
    {loading && <p role="status">{loading}</p>}
    {error && <p role="alert" className="error-message">{error}</p>}
    {result && <div className="prediction-output" aria-live="polite" aria-busy={Boolean(loading)}>
      <span className="output-label">{predictions.length ? 'Prediction result' : 'Preview ready'}</span>
      <div className="output-body">
        <div className="digit-tile" aria-label={digit == null ? 'No single predicted digit' : 'Predicted digit ' + digit}>{digit ?? '–'}</div>
        <div className="output-copy">
          {caption ? <strong>{caption}</strong> : <strong>{mode === 'preprocess_only' ? 'Preprocessing preview' : 'Ready for a digit'}</strong>}
          {summary ? <Agreement summary={summary} /> : item?.score ?
            <p>{item.score.label} · <b>{percent.format(item.score.value)}</b></p> :
            !item && <p>{mode === 'preprocess_only' ? 'Predict to generate the normalized input.' : 'Draw or upload a digit, then select Predict.'}</p>}
          {item && <p>{summary ? 'Each classifier contributes one vote.' : 'This digit best matches patterns learned from labeled examples.'}</p>}
          {result?.errors.length > 0 && <p>{result.errors.length} classifier {result.errors.length === 1 ? 'failed' : 'failures'} · <a href="#results">View details</a></p>}
        </div>
      </div>
    </div>}
    {detailed && <PreprocessingPreview {...{model, preview, result}} />}
    {result?.compare && <a className="result-link" href="#results">View detailed comparison</a>}
  </section>
}

function DistributionChart({prediction}) {
  const isLeafEstimate = prediction.model === 'Decision Tree'
  const estimateLabel = isLeafEstimate ? 'leaf class proportion' : 'estimated probability'
  return <section aria-label={prediction.model + (isLeafEstimate ? ' leaf class distribution' : ' probability distribution')}>
    <h4 className="mt-3 font-semibold">{prediction.model}</h4>
    <p className="muted">{isLeafEstimate ? 'Uncalibrated leaf class estimates' : 'Model-estimated probabilities · Calibration unverified'}</p>
    <div className="distribution">
      {prediction.distribution.map(({digit, probability}) => <div key={digit} className={'distribution-row ' + (digit === prediction.digit ? 'selected' : '')}>
        <strong>{digit}</strong>
        <meter min="0" max="1" value={probability} aria-label={prediction.model + ' ' + estimateLabel + ' for digit ' + digit} />
        <span>{percent.format(probability)}</span>
      </div>)}
    </div>
  </section>
}

function ClassDistances({prediction}) {
  const maximum = Math.max(1, ...prediction.class_distances.map(item => item.distance))
  return <article className="panel detail-card distribution-card mt-3 max-w-xl" aria-labelledby="class-distances-title">
    <h3 id="class-distances-title"><Icon name="chart" />Nearest Centroid class distances</h3>
    <p className="muted">Euclidean distance in HOG space · Smaller distance = closer match</p>
    <div className="distribution">
      {prediction.class_distances.map(({digit, distance}) => <div key={digit} className={'distribution-row cluster-bar ' + (digit === prediction.digit ? 'selected' : '')}>
        <strong>Digit {digit}</strong>
        <meter min="0" max={maximum} value={distance} aria-label={'Euclidean distance to digit ' + digit} />
        <span>{distance.toFixed(4)}{digit === prediction.digit && <span className="sr-only"> · nearest class</span>}</span>
      </div>)}
    </div>
  </article>
}

const groupColors = ['#0b8e87', '#ffd166', '#ff6b61', '#9b81ca', '#4d81b5',
  '#f5a970', '#63a86a', '#dd88aa', '#88674d', '#607086']

function AgreementChart({summary}) {
  if (!summary) return <p className="muted">Run Compare All Models to see how predictions group by digit.</p>
  const {ranked, count, total} = summary
  let boundary = 0
  const groups = ranked.map(([digit, models], index) => {
    const start = boundary
    boundary += models
    return {digit, models, color: groupColors[index], start, end: boundary}
  })
  const gradient = groups.map(({color, start, end}) => `${color} ${100 * start / total}% ${100 * end / total}%`).join(', ')
  return <div className="agreement-chart">
    <div className="agreement-ring" style={{background: `conic-gradient(${gradient})`}} role="img"
      aria-label={`${count} of ${total} models in the largest prediction group`}>
      <span aria-hidden="true"><strong>{count}/{total}</strong><small>{summary.digit === null ? 'Tied' : 'Agree'}</small></span>
    </div>
    <ul>{groups.map(({digit, models, color}) => <li key={digit}>
      <span style={{backgroundColor: color}} aria-hidden="true" />
      <div>Digit <strong>{digit}</strong> · {models} {models === 1 ? 'model' : 'models'}</div>
    </li>)}</ul>
  </div>
}

export function Results({result, model, detailed, onSelect}) {
  const selected = result.predictions.find(item => item.model === model)
  const summary = result.compare ? agreement(result.predictions) : null
  if (!result.compare && !detailed) return null
  return <section className="details" id="results">
    {result.compare && <>
      <div className="section-heading"><h2>Classifier predictions</h2><Agreement summary={summary} /></div>
      <p className="muted">Select a prediction to explore that classifier.</p>
      <div className="vote-grid">
        {result.predictions.map(item => <button key={item.model} aria-pressed={item.model === model} onClick={() => onSelect(item.model)}>
          <strong>{item.digit}</strong><span>{item.model}
            {item.score && <small>{percent.format(item.score.value)} · {item.score.label}</small>}
          </span>
        </button>)}
      </div>
    </>}
    {result.errors.map(item => <p className="error-message" key={item.model}>{item.model} · {item.message}</p>)}
    {detailed && <div className="analysis-grid">
      {selected && <article className="panel detail-card" id="model-information">
        <h3><Icon name="book" />{model} · {selected.digit}</h3>
        <p>{explanations[model]}</p>
        {selected.score && <p>{selected.score.label} · {percent.format(selected.score.value)}</p>}
      </article>}
      {selected?.distribution?.length > 0 && <article className="panel detail-card distribution-card">
        <h3><Icon name="chart" />Class distribution</h3><DistributionChart prediction={selected} />
      </article>}
      {selected?.class_distances && <ClassDistances prediction={selected} />}
      {summary && <article className="panel detail-card agreement-card">
        <h3><Icon name="users" />Agreement summary</h3><AgreementChart summary={summary} />
      </article>}
    </div>}
  </section>
}
