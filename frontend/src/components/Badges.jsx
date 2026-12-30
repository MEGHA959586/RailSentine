import React from 'react'

export function PriorityBadge({ priority }) {
  const p = (priority || 'Medium').toLowerCase()
  const cls = p === 'high' ? 'badge-high' : p === 'low' ? 'badge-low' : 'badge-medium'
  return <span className={cls}>{priority || 'Medium'}</span>
}

export function StatusBadge({ status, isUncertain }) {
  if (isUncertain) {
    return (
      <span className="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold bg-amber-50 text-amber-800 border border-amber-300">
        {status || 'Uncertain'}
      </span>
    )
  }
  return (
    <span className="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold bg-blue-50 text-blue-700 border border-blue-200">
      {status || 'Confident'}
    </span>
  )
}
