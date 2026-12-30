import React from 'react'

const paths = {
  pen: 'M12 19h9M16.5 3.5a2.1 2.1 0 0 1 3 3L9 17l-4 1 1-4L16.5 3.5ZM15 5l4 4',
  target: 'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0ZM18 12a6 6 0 1 1-12 0 6 6 0 1 1 12 0Z',
  layers: 'm12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5M3 16l9 5 9-5',
  image: 'M3 5h18v14H3zM3 16l5-5 4 4 3-3 6 6M16 8h.01',
  book: 'M12 6C9 3 6 3 3 4v15c3-1 6-1 9 2 3-3 6-3 9-2V4c-3-1-6-1-9 2Zm0 0v15',
  chart: 'M4 20h16M6 16v-4m6 4V5m6 11V9',
  users: 'M15 11a3 3 0 1 0-6 0 3 3 0 0 0 6 0ZM6 20v-1a6 6 0 0 1 12 0v1M4 9a2 2 0 0 1 2-2m12 0a2 2 0 0 1 2 2M2 18v-1a4 4 0 0 1 3-4m14 0a4 4 0 0 1 3 4v1',
  play: 'm8 5 12 7-12 7V5Z',
  undo: 'M9 5 4 10l5 5M4 10h10a5 5 0 1 1 0 10h-3',
  trash: 'M4 7h16M9 7V4h6v3m3 0-1 13H7L6 7m4 4v5m4-5v5',
  upload: 'M12 16V4m-4 4 4-4 4 4M5 14v6h14v-6',
  bolt: 'm13 2-9 12h7l-1 8 10-12h-7l1-8Z',
}

export default function Icon({name}) {
  return <svg className="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor"
    strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={paths[name]} /></svg>
}
