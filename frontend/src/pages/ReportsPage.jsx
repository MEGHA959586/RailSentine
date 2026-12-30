import React, { useEffect, useState } from 'react'
import { Download, FileText, Loader2, RefreshCw } from 'lucide-react'
import { api } from '../lib/api'
import { PriorityBadge } from '../components/Badges'

export default function ReportsPage({ onNavigate }) {
  const [reports, setReports] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const load = () => {
    setLoading(true)
    setError('')
    api
      .reports()
      .then((d) => setReports(d.reports || []))
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }

  useEffect(() => {
    load()
  }, [])

  return (
    <div className="card overflow-hidden">
      <div className="p-5 border-b border-slate-200 flex items-center justify-between">
        <div>
          <h2 className="font-semibold text-slate-900">Generated PDF Reports</h2>
          <p className="text-xs text-slate-500">Downloadable inspection reports stored in `outputs/reports/`</p>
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
          <Loader2 className="w-4 h-4 animate-spin" /> Loading reports…
        </div>
      ) : reports.length === 0 ? (
        <div className="p-10 text-center space-y-3">
          <FileText className="w-10 h-10 text-slate-300 mx-auto" />
          <p className="text-sm text-slate-500">No PDF reports generated yet.</p>
          <button
            onClick={() => onNavigate('image')}
            className="px-4 py-2 bg-blue-600 text-white rounded-lg text-xs font-medium hover:bg-blue-700"
          >
            Inspect an Image to Create a Report
          </button>
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead className="bg-slate-50 text-xs uppercase text-slate-600">
              <tr>
                <th className="text-left px-5 py-3">Created</th>
                <th className="text-left px-5 py-3">Report File</th>
                <th className="text-left px-5 py-3">Input</th>
                <th className="text-left px-5 py-3">Class</th>
                <th className="text-center px-5 py-3">Priority</th>
                <th className="text-right px-5 py-3">Size</th>
                <th className="text-right px-5 py-3">Download</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {reports.map((r) => (
                <tr key={r.filename} className="hover:bg-slate-50">
                  <td className="px-5 py-3 text-slate-500 whitespace-nowrap">{r.created_at.replace('T', ' ')}</td>
                  <td className="px-5 py-3 font-mono text-xs">{r.filename}</td>
                  <td className="px-5 py-3 truncate max-w-[180px]">{r.input_filename}</td>
                  <td className="px-5 py-3 font-semibold">{r.predicted_class}</td>
                  <td className="px-5 py-3 text-center">
                    <PriorityBadge priority={r.priority} />
                  </td>
                  <td className="px-5 py-3 text-right text-slate-500">{r.size_kb} KB</td>
                  <td className="px-5 py-3 text-right">
                    <a
                      href={`/api/reports/download/${encodeURIComponent(r.filename)}`}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-900 text-white text-xs font-medium hover:bg-slate-800"
                    >
                      <Download className="w-3.5 h-3.5" /> PDF
                    </a>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
