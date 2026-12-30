import React, {useEffect, useState} from 'react'

export function ClusterSummary({model, result}) {
  const evaluation = result.labeled_evaluation
  const counts = evaluation?.digit_counts ?? result.fit_composition?.digit_counts ?? model.digit_counts?.[result.cluster]
  const reference = result.nearest_reference ?? result.nearest_core
  const measure = reference ? 'Reference distance ' + reference.euclidean_distance.toFixed(3) :
    result.probabilities ? 'Component membership ' + (100 * result.probabilities[result.cluster]).toFixed(1) + '%' :
      'Centroid distance ' + result.distances[result.cluster].toFixed(3)
  const total = counts?.reduce((sum, n) => sum + n, 0)
  const ranked = counts?.map((n,digit) => ({n,digit})).sort((a,b) => b.n - a.n)
  return <>
    <span>{model.name} · {measure}</span>
    <small>Clustering groups similar images. Group numbers are independent of digit labels.</small>
    {total > 0 && <small>
      <b>Most common digits · {model.held_out ? 'held-out evaluation' : 'fitted dataset'}</b><br />
      {ranked.filter(({n},i) => n && (i < 3 || n === ranked[0].n)).map(({n,digit}) =>
        'Digit ' + digit + ' (' + (100*n/total).toFixed(1) + '%)').join(' · ')}
      <br />Shares describe {total.toLocaleString()} labeled images in this group, not confidence for your drawing.
    </small>}
  </>
}

export function Gallery({api, image, result, detailed}) {
  const [nearest, setNearest] = useState(false)
  const [expanded, setExpanded] = useState(false)
  const [response, setData] = useState(null)
  const limit = detailed && expanded ? 18 : 6
  const data = response?.nearest === nearest && response.limit === limit && response.result === result ? response : null

  useEffect(() => {
    const controller = new AbortController()
    const {signal} = controller
    setData(null)
    api('/cluster/samples', {image, model: result.model, cluster: result.cluster, nearest, limit}, signal)
      .then(body => { if (!signal.aborted) setData({...body, nearest, limit, result}) })
      .catch(error => { if (!signal.aborted) setData({error: error.message, nearest, limit, result}) })
    return () => controller.abort()
  }, [api, image, result, nearest, limit])
  return <section className="fit-gallery">
    <div><strong>Fitted MNIST examples · true digits</strong>
      <label><input type="checkbox" checked={nearest} onChange={event => setNearest(event.target.checked)} /> Nearest first</label>
    </div>
    {!data ? <small>Loading samples…</small> : data.error ? <small>{data.error}</small> :
      <div className="fit-images">{data.samples.map(sample =>
        <figure key={sample.fit_index} title={'Fit index ' + sample.fit_index}>
          <img src={sample.image} alt={'MNIST digit ' + sample.digit} />
          <figcaption>{sample.digit}{detailed && nearest && <small> d={sample.distance.toFixed(2)}</small>}</figcaption>
        </figure>)}</div>}
    {nearest && <small>Closest group members by Euclidean distance in this model’s feature space.</small>}
    {detailed && data?.samples && <button onClick={() => setExpanded(!expanded)}>{expanded ? 'Show fewer' : 'Show more examples'}</button>}
  </section>
}


