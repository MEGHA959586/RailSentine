import React, { useState } from 'react'
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  BarChart,
  Bar,
} from 'recharts'
import {
  AlertTriangle,
  Download,
  FileText,
  Film,
  Loader2,
  UploadCloud,
} from 'lucide-react'
import { api } from '../lib/api'
import { PriorityBadge } from '../components/Badges'

export default function VideoInspectionPage() {
  const [file, setFile] = useState(null)
  const [sampleInterval, setSampleInterval] = useState(15)
  const [maxFrames, setMaxFrames] = useState(60)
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
    if (!/\.(mp4|avi|mov)$/i.test(f.name)) {
      setError('Unsupported video format. Please upload an MP4, AVI, or MOV file.')
      return
    }
    setFile(f)
  }

  const handleInspect = async () => {
    if (!file) return
    setLoading(true)
    setProgress(0)
    setError('')
    setResult(null)
    setReportUrl('')
    try {
      const res = await api.inspectVideo(file, sampleInterval, maxFrames, setProgress)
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

  const classCounts = result
    ? Object.entries(result.class_frame_counts)
        .map(([name, count]) => ({ name, count }))
        .sort((a, b) => b.count - a.count)
    : []

  return (
    <div className="space-y-6">
      {/* Warning */}
      <div className="card p-4 bg-amber-50 border-amber-200 flex items-start gap-3 text-xs text-amber-900">
        <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
        <div>
          <strong>Scope & Domain-Shift Notice:</strong> This module performs <strong>frame-based classification</strong>{' '}
          (not object tracking or temporal understanding). Repeated frame predictions do{' '}
          <strong>not</strong> represent separate physical defects. Accuracy may drop sharply on videos with different
          camera angle, lighting, track type, or motion blur compared to the training recordings.
        </div>
      </div>

      {/* Upload & Options */}
      <div className="card p-6 space-y-4">
        <h2 className="font-semibold text-slate-900">Upload Railway Track Video</h2>
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <label
            className="lg:col-span-2 border-2 border-dashed border-slate-300 hover:border-cyan-500 rounded-xl p-8 text-center cursor-pointer bg-slate-50 transition-colors"
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault()
              handleFile(e.dataTransfer.files?.[0])
            }}
          >
            <input
              type="file"
              accept=".mp4,.avi,.mov,video/mp4,video/x-msvideo,video/quicktime"
              className="hidden"
              onChange={(e) => handleFile(e.target.files?.[0])}
            />
            <UploadCloud className="w-10 h-10 text-cyan-600 mx-auto" />
            <p className="text-sm font-medium text-slate-800 mt-2">
              {file ? file.name : 'Click to choose or drag & drop MP4 / AVI / MOV'}
            </p>
            <p className="text-xs text-slate-500 mt-1">
              {file ? `${(file.size / (1024 * 1024)).toFixed(2)} MB` : 'Max 250 MB · Browser-playable H.264 output via FFmpeg'}
            </p>
          </label>

          <div className="space-y-4 bg-slate-50 p-4 rounded-xl border border-slate-200">
            <div>
              <label className="text-xs font-medium text-slate-700">
                Sample Interval (every {sampleInterval} frames)
              </label>
              <input
                type="range"
                min="1"
                max="60"
                value={sampleInterval}
                onChange={(e) => setSampleInterval(Number(e.target.value))}
                className="w-full mt-1"
              />
              <p className="text-[11px] text-slate-500">Higher interval = faster CPU processing</p>
            </div>
            <div>
              <label className="text-xs font-medium text-slate-700">
                Max Sampled Frames ({maxFrames})
              </label>
              <input
                type="range"
                min="10"
                max="180"
                step="10"
                value={maxFrames}
                onChange={(e) => setMaxFrames(Number(e.target.value))}
                className="w-full mt-1"
              />
            </div>
            <button
              onClick={handleInspect}
              disabled={!file || loading}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 bg-cyan-600 hover:bg-cyan-700 disabled:opacity-50 text-white rounded-lg text-sm font-medium transition-colors"
            >
              {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Film className="w-4 h-4" />}
              {loading ? 'Processing Video…' : 'Run Video Inspection'}
            </button>
            {loading && (
              <div className="space-y-1">
                <div className="w-full bg-slate-200 rounded-full h-2 overflow-hidden">
                  <div
                    className="bg-cyan-600 h-2 transition-all"
                    style={{ width: `${Math.max(progress, 15)}%` }}
                  />
                </div>
                <p className="text-[11px] text-slate-500 text-center">
                  {progress < 100 ? `Uploading ${progress}%…` : 'Extracting frames & running YOLO26 inference…'}
                </p>
              </div>
            )}
          </div>
        </div>
        {error && (
          <div className="p-3 rounded-lg bg-red-50 border border-red-200 text-sm text-red-700">{error}</div>
        )}
      </div>

      {result && (
        <div className="space-y-6">
          {/* Summary */}
          <div className="card p-6">
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div>
                <p className="text-xs uppercase font-semibold text-slate-500">Video Inspection Summary</p>
                <div className="flex flex-wrap items-center gap-3 mt-1">
                  <span className="text-2xl font-bold text-slate-900">Dominant: {result.dominant_class}</span>
                  <PriorityBadge priority={result.overall_priority} />
                </div>
                <p className="text-xs text-slate-600 mt-2">{result.priority_reason}</p>
              </div>
              <div className="flex flex-wrap gap-2">
                <a
                  href={result.processed_video_url}
                  download={`${result.inspection_id}_processed.mp4`}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-slate-900 text-white text-xs font-medium hover:bg-slate-800"
                >
                  <Download className="w-3.5 h-3.5" /> Download Processed Video
                </a>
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

            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 mt-4 text-center">
              <Stat label="Duration" value={`${result.duration_sec.toFixed(1)} s`} />
              <Stat label="FPS" value={result.fps.toFixed(1)} />
              <Stat label="Sampled Frames" value={`${result.sampled_frames_count}/${result.total_video_frames}`} />
              <Stat label="Mean Conf." value={`${(result.mean_confidence * 100).toFixed(1)}%`} />
              <Stat label="Uncertain" value={result.uncertain_frames_count} />
              <Stat label="Proc. Time" value={`${result.processing_time_sec.toFixed(1)} s`} />
            </div>
          </div>

          {/* Videos side by side */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="card p-4 space-y-2">
              <h3 className="text-sm font-semibold text-slate-900">Original Video</h3>
              <video
                src={result.original_video_url}
                controls
                className="w-full rounded-lg bg-black max-h-80"
              />
            </div>
            <div className="card p-4 space-y-2">
              <h3 className="text-sm font-semibold text-slate-900">
                Processed Video ({result.video_codec.toUpperCase()} labeled frames)
              </h3>
              <video
                src={result.processed_video_url}
                controls
                className="w-full rounded-lg bg-black max-h-80"
              />
            </div>
          </div>

          {/* Charts */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <div className="card p-5 lg:col-span-2">
              <h3 className="font-semibold text-slate-900 mb-3">Frame-by-Frame Confidence Timeline</h3>
              <div className="h-60">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={result.frames}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="timestamp_formatted" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11 }} />
                    <Tooltip
                      formatter={(v) => [`${Number(v).toFixed(1)}%`, 'Confidence']}
                      labelFormatter={(l, p) => {
                        const row = p?.[0]?.payload
                        return row ? `${l} — ${row.predicted_class} (Frame ${row.frame_number})` : l
                      }}
                    />
                    <Line
                      type="monotone"
                      dataKey="confidence_percentage"
                      stroke="#0891b2"
                      strokeWidth={2}
                      dot={{ r: 3 }}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
            <div className="card p-5">
              <h3 className="font-semibold text-slate-900 mb-3">Sampled Frame Counts</h3>
              <div className="h-60">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={classCounts}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                    <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Bar dataKey="count" fill="#2563eb" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Frame Timeline Table */}
          <div className="card overflow-hidden">
            <div className="p-4 border-b border-slate-200 flex items-center justify-between">
              <h3 className="font-semibold text-slate-900">Sampled Frame Predictions</h3>
              <span className="text-xs text-slate-500">Interval: every {result.sample_interval_frames} frames</span>
            </div>
            <div className="overflow-x-auto max-h-96">
              <table className="w-full text-sm">
                <thead className="bg-slate-50 text-slate-600 text-xs uppercase sticky top-0">
                  <tr>
                    <th className="text-left px-4 py-2.5">Frame</th>
                    <th className="text-left px-4 py-2.5">Timestamp</th>
                    <th className="text-left px-4 py-2.5">Predicted Class</th>
                    <th className="text-right px-4 py-2.5">Confidence</th>
                    <th className="text-center px-4 py-2.5">Uncertain</th>
                    <th className="text-center px-4 py-2.5">Priority</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {result.frames.map((fr) => (
                    <tr key={fr.frame_number} className={fr.is_uncertain ? 'bg-amber-50/40' : ''}>
                      <td className="px-4 py-2 font-mono text-xs">{fr.frame_number}</td>
                      <td className="px-4 py-2 font-mono text-xs">{fr.timestamp_formatted}</td>
                      <td className="px-4 py-2 font-medium">{fr.predicted_class}</td>
                      <td className="px-4 py-2 text-right">{fr.confidence_percentage.toFixed(1)}%</td>
                      <td className="px-4 py-2 text-center text-xs">
                        {fr.is_uncertain ? (
                          <span className="text-amber-700 font-semibold">Uncertain</span>
                        ) : (
                          <span className="text-emerald-700">OK</span>
                        )}
                      </td>
                      <td className="px-4 py-2 text-center">
                        <PriorityBadge priority={fr.priority} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

function Stat({ label, value }) {
  return (
    <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
      <p className="text-[11px] text-slate-500">{label}</p>
      <p className="text-base font-bold text-slate-900 mt-0.5">{value}</p>
    </div>
  )
}
