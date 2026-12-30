import React, { useEffect, useState } from 'react'
import { Download, Eye, FileText, Loader2, RefreshCw, Trash2, X } from 'lucide-react'
import { api } from '../lib/api'
import { PriorityBadge } from '../components/Badges'

export default function HistoryPage({ initialId }) {
  const [items, setItems] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [detail, setDetail] = useState(null)
  const [busyId, setBusyId] = useState('')

  const load = () => {
    setLoading(true)
    setError('')
    api
      .inspections(200)
      .then((d) => setItems(d.items || []))
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }

  useEffect(() => {
    load()
  }, [])

  useEffect(() => {
    if (initialId) {
      api.inspectionDetail(initialId).then(setDetail).catch(() => {})
    }
  }, [initialId])

  const openDetail = async (id) => {
    try {
      const d = await api.inspectionDetail(id)
      setDetail(d)
    } catch (e) {
      setError(e.message)
    }
  }

  const handleGenerateReport = async (id) => {
    setBusyId(id)
    try {
      const r = await api.generateReport(id)
      load()
      if (detail?.inspection_id === id) {
        setDetail({ ...detail, report_url: r.report_url })
      }
      window.open(r.report_url, '_blank')
    } catch (e) {
      setError(e.message)
    } finally {
      setBusyId('')
    }
  }

  const handleDelete = async (id) => {
    if (!window.confirm('Delete this inspection record from history?')) return
    try {
      await api.deleteInspection(id)
      if (detail?.inspection_id === id) setDetail(null)
      load()
    } catch (e) {
      setError(e.message)
    }
  }

  return (
    <div className="space-y-6">
      <div className="card overflow-hidden">
        <div className="p-5 border-b border-slate-200 flex items-center justify-between">
          <div>
            <h2 className="font-semibold text-slate-900">Inspection History</h2>
            <p className="text-xs text-slate-500">All image and video inspections stored in SQLite</p>
          </div>
          <button
            onClick={load}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-300 text-xs font-medium hover:bg-slate-50"
          >
            <RefreshCw className="w-3.5 h-3.5" /> Refresh
          </button>
        </div>

        {error && <div className="p-4 bg-red-50 text-red-700 text-sm">{error}</div>}

        {loading ? (
          <div className="p-10 text-center text-slate-500 flex items-center justify-center gap-2">
            <Loader2 className="w-4 h-4 animate-spin" /> Loading history…
          </div>
        ) : items.length === 0 ? (
          <div className="p-10 text-center text-slate-500 text-sm">
            No inspections recorded yet.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="bg-slate-50 text-xs uppercase text-slate-600">
                <tr>
                  <th className="text-left px-4 py-3">Timestamp</th>
                  <th className="text-left px-4 py-3">Type</th>
                  <th className="text-left px-4 py-3">Filename</th>
                  <th className="text-left px-4 py-3">Predicted</th>
                  <th className="text-right px-4 py-3">Confidence</th>
                  <th className="text-center px-4 py-3">Priority</th>
                  <th className="text-right px-4 py-3">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {items.map((it) => (
                  <tr key={it.inspection_id} className="hover:bg-slate-50">
                    <td className="px-4 py-3 text-slate-500 whitespace-nowrap">{it.timestamp.replace('T', ' ')}</td>
                    <td className="px-4 py-3 capitalize">{it.input_type}</td>
                    <td className="px-4 py-3 font-medium truncate max-w-[200px]">{it.filename}</td>
                    <td className="px-4 py-3 font-semibold">{it.predicted_class}</td>
                    <td className="px-4 py-3 text-right">{(it.confidence * 100).toFixed(1)}%</td>
                    <td className="px-4 py-3 text-center">
                      <PriorityBadge priority={it.priority} />
                    </td>
                    <td className="px-4 py-3 text-right whitespace-nowrap space-x-1">
                      <button
                        onClick={() => openDetail(it.inspection_id)}
                        className="p-1.5 rounded hover:bg-slate-200 text-slate-600"
                        title="View Details"
                      >
                        <Eye className="w-4 h-4" />
                      </button>
                      {it.report_url ? (
                        <a
                          href={it.report_url}
                          target="_blank"
                          rel="noreferrer"
                          className="p-1.5 rounded hover:bg-emerald-100 text-emerald-700 inline-block"
                          title="Download PDF Report"
                        >
                          <Download className="w-4 h-4" />
                        </a>
                      ) : (
                        <button
                          onClick={() => handleGenerateReport(it.inspection_id)}
                          disabled={busyId === it.inspection_id}
                          className="p-1.5 rounded hover:bg-blue-100 text-blue-700"
                          title="Generate PDF Report"
                        >
                          {busyId === it.inspection_id ? (
                            <Loader2 className="w-4 h-4 animate-spin" />
                          ) : (
                            <FileText className="w-4 h-4" />
                          )}
                        </button>
                      )}
                      <button
                        onClick={() => handleDelete(it.inspection_id)}
                        className="p-1.5 rounded hover:bg-red-100 text-red-600"
                        title="Delete"
                      >
                        <Trash2 className="w-4 h-4" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Detail Modal */}
      {detail && (
        <div className="fixed inset-0 z-50 bg-slate-900/60 flex items-center justify-center p-4">
          <div className="bg-white rounded-xl shadow-xl max-w-3xl w-full max-h-[90vh] overflow-y-auto p-6 space-y-4">
            <div className="flex items-start justify-between">
              <div>
                <h3 className="text-lg font-bold text-slate-900">{detail.filename}</h3>
                <p className="text-xs text-slate-500">
                  {detail.inspection_id} · {detail.timestamp.replace('T', ' ')}
                </p>
              </div>
              <button onClick={() => setDetail(null)} className="p-1.5 rounded hover:bg-slate-100">
                <X className="w-5 h-5" />
              </button>
            </div>

            {detail.input_type === 'image' ? (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <img src={detail.image_url} alt="Original" className="w-full h-48 object-contain bg-slate-900 rounded-lg" />
                {detail.overlay_url && (
                  <img src={detail.overlay_url} alt="Grad-CAM" className="w-full h-48 object-contain bg-slate-900 rounded-lg" />
                )}
              </div>
            ) : (
              <video src={detail.processed_video_url} controls className="w-full rounded-lg bg-black max-h-64" />
            )}

            <div className="text-sm space-y-1">
              <p>
                <strong>Result:</strong>{' '}
                {detail.input_type === 'video' ? detail.dominant_class : detail.predicted_class}{' '}
                <PriorityBadge priority={detail.input_type === 'video' ? detail.overall_priority : detail.priority} />
              </p>
              <p className="text-xs text-slate-600">{detail.priority_reason}</p>
            </div>

            <div className="flex justify-end gap-2 pt-2 border-t border-slate-200">
              {detail.report_url ? (
                <a
                  href={detail.report_url}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1.5 px-4 py-2 bg-emerald-600 text-white rounded-lg text-xs font-medium"
                >
                  <Download className="w-3.5 h-3.5" /> Open PDF Report
                </a>
              ) : (
                <button
                  onClick={() => handleGenerateReport(detail.inspection_id)}
                  className="inline-flex items-center gap-1.5 px-4 py-2 bg-blue-600 text-white rounded-lg text-xs font-medium"
                >
                  <FileText className="w-3.5 h-3.5" /> Generate PDF Report
                </button>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
