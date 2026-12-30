import React, {useLayoutEffect, useRef} from 'react'

const SIZE = 560

export default function DrawingPad({strokes, width, onStroke, onStart, canvas}) {
  const active = useRef(null)

  function paint(stroke) {
    const ctx = canvas.current.getContext('2d')
    const [first, ...rest] = stroke.points
    ctx.fillStyle = ctx.strokeStyle = '#fff'
    ctx.lineWidth = stroke.width
    ctx.lineCap = ctx.lineJoin = 'round'
    ctx.beginPath()
    ctx.arc(first.x, first.y, stroke.width / 2, 0, Math.PI * 2)
    ctx.fill()
    ctx.beginPath()
    ctx.moveTo(first.x, first.y)
    for (const point of rest) ctx.lineTo(point.x, point.y)
    ctx.stroke()
  }

  function redraw() {
    const ctx = canvas.current.getContext('2d')
    ctx.fillStyle = '#000'
    ctx.fillRect(0, 0, SIZE, SIZE)
    strokes.forEach(paint)
    if (active.current) paint(active.current)
  }

  useLayoutEffect(() => { redraw() })

  function point(event) {
    const rect = canvas.current.getBoundingClientRect()
    return {x: (event.clientX - rect.left) * SIZE / rect.width, y: (event.clientY - rect.top) * SIZE / rect.height}
  }

  function start(event) {
    if (active.current || event.button !== 0) return
    event.currentTarget.setPointerCapture(event.pointerId)
    active.current = {id: event.pointerId, width, points: [point(event)]}
    onStart()
    redraw()
  }

  function move(event) {
    if (active.current?.id !== event.pointerId) return
    const samples = event.nativeEvent.getCoalescedEvents?.()
    const points = (samples?.length ? samples : [event]).map(point)
    paint({width: active.current.width, points: [active.current.points.at(-1), ...points]})
    active.current.points.push(...points)
  }

  function finish(event, includePoint) {
    const stroke = active.current
    if (stroke?.id !== event.pointerId) return
    if (includePoint) stroke.points.push(point(event))
    active.current = null
    onStroke(stroke)
  }

  return <canvas ref={canvas} width={SIZE} height={SIZE} aria-label="Handwritten digit drawing surface"
    onPointerDown={start} onPointerMove={move} onPointerUp={event => finish(event, true)}
    onPointerCancel={event => finish(event, false)} onLostPointerCapture={event => finish(event, false)} />
}


