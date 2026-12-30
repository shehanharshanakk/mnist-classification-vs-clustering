import React from 'react'
import DrawingPad from './DrawingPad'
import Icon from './Icon'

export default function DrawingStudio({canvas, padKey, strokes, width, upload, drawing, setWidth, selectFile, clear, undo, onStart, onStroke}) {
  return <section className="panel studio drawing-studio" aria-labelledby="drawing-title">
    <div className="studio-heading">
      <div><h2 id="drawing-title"><Icon name="pen" />Drawing Studio</h2><p>Draw one digit from 0 to 9.</p></div>
      <span className="tag">Pen · Mouse · Touch</span>
    </div>
    <div className="canvas-stage">
      <div className="pad">
        <DrawingPad key={padKey + ':' + Boolean(upload)} {...{canvas, strokes, width, onStart, onStroke}} />
        {upload ? <img className="upload-preview" src={upload.image} alt={upload.name} /> :
          !strokes.length && !drawing && <div className="canvas-guide" aria-hidden="true">
            <span>+</span><small>Draw here</small>
          </div>}
      </div>
    </div>
    <div className="drawing-tools">
      <div className="flex flex-wrap gap-2">
        <button className="button" onClick={undo} disabled={drawing || (!strokes.length && !upload)}><Icon name="undo" />Undo <kbd>Ctrl+Z</kbd></button>
        <button className="button" onClick={clear}><Icon name="trash" />Clear <kbd>Esc</kbd></button>
        <label className="button upload-control"><Icon name="upload" />PNG Upload<input type="file" accept="image/png" onChange={selectFile} className="sr-only" /></label>
      </div>
      <label className="stroke-control">Width <input type="range" min="6" max="56" value={width} onChange={event => setWidth(Number(event.target.value))} /><span>{width} px</span></label>
    </div>
  </section>
}
