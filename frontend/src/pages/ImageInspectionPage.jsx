import React, { useState } from 'react'
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Cell,
  CartesianGrid,
} from 'recharts'
import {
  AlertTriangle,
  Download,
  FileText,
  Loader2,
  UploadCloud,
  Sparkles,
} from 'lucide-react'
import { api } from '../lib/api'
import { PriorityBadge, StatusBadge } from '../components/Badges'

export default function ImageInspectionPage({ onNavigate }) {
  const [file, setFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState('')
  const [progress, setProgress] = useState(0)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [reportBusy, setReportBusy] = useState(false)
  const [reportUrl, setReportUrl] = useState('')

  const handleFile = (f) => {
    setError('')
    setResult(null)
    setReportUrl('')
    if (!f) return
    const ok = /\.(jpe?g|png)$/i.test(f.name)
    if (!ok) {
      setError('Unsupported file format. Please select a JPG, JPEG, or PNG image.')
      return
    }
    setFile(f)
    setPreviewUrl(URL.createObjectURL(f))
  }

  const handleAnalyze = async () => {
    if (!file) return
    setLoading(true)
    setProgress(0)
    setError('')
    setResult(null)
    setReportUrl('')
    try {
      const res = await api.inspectImage(file, setProgress)
      setResult(res)
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  const handleGenerateReport = async () => {
    if (!result) return
    setReportBusy(true)
    try {
      const r = await api.generateReport(result.inspection_id)
      setReportUrl(r.report_url)
    } catch (e) {
      setError(e.message)
    } finally {
      setReportBusy(false)
    }
  }

  const sortedScores = result ? [...result.scores].sort((a, b) => b.score - a.score) : []

  return (
    <div className="space-y-6">
      <div className="card p-6">
        <h2 className="text-base font-semibold text-slate-900">Upload Railway Track Image</h2>
        <p className="text-xs text-slate-500 mt-1">
          Supported formats: JPG, JPEG, PNG (max 25 MB). Runs YOLO26n classification + real Grad-CAM explainability.
        </p>

        <div className="mt-4 flex flex-col md:flex-row gap-6 items-start">
          <label
            className="flex-1 w-full border-2 border-dashed border-slate-300 hover:border-blue-500 rounded-xl p-8 text-center cursor-pointer transition-colors bg-slate-50"
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault()
              handleFile(e.dataTransfer.files?.[0])
            }}
          >
            <input
              type="file"
              accept=".jpg,.jpeg,.png,image/jpeg,image/png"
              className="hidden"
              onChange={(e) => handleFile(e.target.files?.[0])}
            />
            <UploadCloud className="w-10 h-10 text-blue-600 mx-auto" />
            <p className="text-sm font-medium text-slate-800 mt-2">
              {file ? file.name : 'Click to select or drag & drop an image'}
            </p>
            <p className="text-xs text-slate-500 mt-1">
              {file ? `${(file.size / 1024).toFixed(1)} KB` : 'Classification only — no fake bounding boxes'}
            </p>
          </label>

          {previewUrl && (
            <div className="w-full md:w-64 shrink-0 space-y-3">
              <img
                src={previewUrl}
                alt="Preview"
                className="w-full h-40 object-cover rounded-lg border border-slate-200 bg-slate-100"
              />
              <button
                onClick={handleAnalyze}
                disabled={loading}
                className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 bg-blue-600 hover:bg-blue-700 disabled:opacity-60 text-white rounded-lg text-sm font-medium transition-colors"
              >
                {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Sparkles className="w-4 h-4" />}
                {loading ? 'Analyzing…' : 'Run YOLO26 Inspection'}
              </button>
              {loading && (
                <div className="w-full bg-slate-200 rounded-full h-2 overflow-hidden">
                  <div
                    className="bg-blue-600 h-2 transition-all"
                    style={{ width: `${Math.max(progress, 12)}%` }}
                  />
                </div>
              )}
            </div>
          )}
        </div>

        {error && (
          <div className="mt-4 p-3 rounded-lg bg-red-50 border border-red-200 text-sm text-red-700">
            {error}
          </div>
        )}
      </div>

      {result && (
        <div className="space-y-6">
          {/* Summary Banner */}
          <div className="card p-6">
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div>
                <p className="text-xs uppercase tracking-wider text-slate-500 font-semibold">
                  Predicted Defect Category
                </p>
                <div className="flex flex-wrap items-center gap-3 mt-1">
                  <span className="text-3xl font-bold text-slate-900">{result.predicted_class}</span>
                  <span className="text-xl font-semibold text-blue-600">
                    {result.confidence_percentage.toFixed(2)}%
                  </span>
                  <StatusBadge status={result.status} isUncertain={result.is_uncertain} />
                  <PriorityBadge priority={result.priority} />
                </div>
                <p className="text-xs text-slate-600 mt-2 max-w-2xl">{result.priority_reason}</p>
                <p className="text-xs text-slate-400 mt-1">
                  Processing time: {result.processing_time_ms.toFixed(1)} ms · Top-1 vs Top-2 margin:{' '}
                  {(result.top2_margin * 100).toFixed(1)}% · ID: {result.inspection_id}
                </p>
              </div>
              <div className="flex flex-wrap gap-2">
                {result.annotated_url && (
                  <a
                    href={result.annotated_url}
                    download={`${result.inspection_id}_result.png`}
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-slate-900 text-white text-xs font-medium hover:bg-slate-800"
                  >
                    <Download className="w-3.5 h-3.5" /> Download Result Image
                  </a>
                )}
                {reportUrl ? (
                  <a
                    href={reportUrl}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-emerald-600 text-white text-xs font-medium hover:bg-emerald-700"
                  >
                    <Download className="w-3.5 h-3.5" /> Download PDF Report
                  </a>
                ) : (
                  <button
                    onClick={handleGenerateReport}
                    disabled={reportBusy}
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg border border-slate-300 bg-white text-slate-800 text-xs font-medium hover:bg-slate-50"
                  >
                    {reportBusy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <FileText className="w-3.5 h-3.5" />}
                    Generate PDF Report
                  </button>
                )}
              </div>
            </div>

            {result.is_uncertain && (
              <div className="mt-4 p-3 rounded-lg bg-amber-50 border border-amber-300 text-xs text-amber-900 flex items-start gap-2">
                <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-amber-600" />
                <span>
                  <strong>Low-confidence / Uncertain prediction:</strong> The model score or top-2 margin is below threshold.
                  Manual visual inspection is required.
                </span>
              </div>
            )}
          </div>

          {/* Explainable AI Grad-CAM */}
          <div className="card p-6">
            <h3 className="font-semibold text-slate-900">Explainable AI — Real YOLO26 Grad-CAM</h3>
            <p className="text-xs text-slate-500 mt-1">
              {result.gradcam_note}
              {result.gradcam_layer ? ` (Layer: ${result.gradcam_layer})` : ''}
            </p>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mt-4">
              <div className="space-y-1.5">
                <img
                  src={result.image_url}
                  alt="Original"
                  className="w-full h-56 object-contain rounded-lg border border-slate-200 bg-slate-900"
                />
                <p className="text-xs text-center font-medium text-slate-600">Original Image</p>
              </div>
              <div className="space-y-1.5">
                {result.heatmap_url ? (
                  <img
                    src={result.heatmap_url}
                    alt="Grad-CAM Heatmap"
                    className="w-full h-56 object-contain rounded-lg border border-slate-200 bg-slate-900"
                  />
                ) : (
                  <div className="w-full h-56 flex items-center justify-center rounded-lg border border-slate-200 bg-slate-100 text-xs text-slate-500">
                    Grad-CAM unavailable
                  </div>
                )}
                <p className="text-xs text-center font-medium text-slate-600">Grad-CAM Heatmap</p>
              </div>
              <div className="space-y-1.5">
                {result.overlay_url ? (
                  <img
                    src={result.overlay_url}
                    alt="Grad-CAM Overlay"
                    className="w-full h-56 object-contain rounded-lg border border-slate-200 bg-slate-900"
                  />
                ) : (
                  <div className="w-full h-56 flex items-center justify-center rounded-lg border border-slate-200 bg-slate-100 text-xs text-slate-500">
                    Overlay unavailable
                  </div>
                )}
                <p className="text-xs text-center font-medium text-slate-600">
                  Overlay — {result.predicted_class}
                </p>
              </div>
            </div>
          </div>

          {/* All 7 Class Scores */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="card p-6">
              <h3 className="font-semibold text-slate-900 mb-3">All Seven Class Scores</h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={sortedScores} layout="vertical" margin={{ left: 20 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 11 }} unit="%" />
                    <YAxis dataKey="class_name" type="category" tick={{ fontSize: 12 }} width={80} />
                    <Tooltip formatter={(v) => `${Number(v).toFixed(2)}%`} />
                    <Bar dataKey="percentage" radius={[0, 6, 6, 0]}>
                      {sortedScores.map((s) => (
                        <Cell
                          key={s.class_name}
                          fill={s.class_name === result.predicted_class ? '#2563eb' : '#94a3b8'}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="card p-6">
              <h3 className="font-semibold text-slate-900 mb-3">Detailed Probability Table</h3>
              <table className="w-full text-sm">
                <thead className="text-xs text-slate-500 uppercase border-b border-slate-200">
                  <tr>
                    <th className="text-left py-2">Idx</th>
                    <th className="text-left py-2">Class</th>
                    <th className="text-right py-2">Score</th>
                    <th className="text-right py-2">Confidence</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {sortedScores.map((s) => (
                    <tr
                      key={s.class_name}
                      className={s.class_name === result.predicted_class ? 'bg-blue-50/60 font-semibold' : ''}
                    >
                      <td className="py-2 text-slate-500">{s.class_index}</td>
                      <td className="py-2">{s.class_name}</td>
                      <td className="py-2 text-right font-mono text-xs">{s.score.toFixed(4)}</td>
                      <td className="py-2 text-right">{s.percentage.toFixed(2)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="text-[11px] text-slate-500 mt-4 pt-3 border-t border-slate-100">
                {result.disclaimer}
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
