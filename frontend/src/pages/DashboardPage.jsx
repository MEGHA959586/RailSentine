import React, { useEffect, useState } from 'react'
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  CartesianGrid,
} from 'recharts'
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  ClipboardList,
  Video,
  ArrowRight,
  RefreshCw,
} from 'lucide-react'
import { api } from '../lib/api'
import { PriorityBadge } from '../components/Badges'

const PRIORITY_COLORS = {
  High: '#ef4444',
  Medium: '#f59e0b',
  Low: '#10b981',
}

export default function DashboardPage({ onNavigate }) {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const load = () => {
    setLoading(true)
    setError('')
    api
      .dashboard()
      .then((d) => setData(d))
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }

  useEffect(() => {
    load()
  }, [])

  if (loading) {
    return (
      <div className="flex items-center justify-center py-24 text-slate-500 gap-2">
        <RefreshCw className="w-5 h-5 animate-spin" /> Loading inspection dashboard…
      </div>
    )
  }

  if (error) {
    return (
      <div className="card p-6 border-red-200 bg-red-50 text-red-700">
        <p className="font-semibold">Unable to load dashboard data</p>
        <p className="text-sm mt-1">{error}</p>
        <button onClick={load} className="mt-3 px-3 py-1.5 bg-red-600 text-white rounded-lg text-sm">
          Retry
        </button>
      </div>
    )
  }

  const stats = data.stats
  const classChart = data.class_names.map((c) => ({
    name: c,
    count: stats.class_distribution[c] || 0,
  }))
  const priorityChart = ['High', 'Medium', 'Low'].map((p) => ({
    name: p,
    value: stats.priority_distribution[p] || 0,
  }))
  const testEval = data.evaluation?.test
  const valEval = data.evaluation?.validation

  return (
    <div className="space-y-6">
      {!data.model_loaded && (
        <div className="card p-4 bg-amber-50 border-amber-300 flex items-start gap-3">
          <AlertTriangle className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" />
          <div className="text-sm text-amber-900">
            <p className="font-semibold">YOLO26 model is not loaded yet</p>
            <p className="mt-0.5">{data.model_error || 'Train the model to enable real inference.'}</p>
          </div>
        </div>
      )}

      {/* KPI Row */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <KpiCard
          label="Total Inspections"
          value={stats.total_inspections}
          icon={ClipboardList}
          accent="bg-blue-50 text-blue-600"
        />
        <KpiCard
          label="Images Processed"
          value={stats.total_images_processed}
          icon={Camera}
          accent="bg-indigo-50 text-indigo-600"
        />
        <KpiCard
          label="Videos Processed"
          value={stats.total_videos_processed}
          icon={Video}
          accent="bg-cyan-50 text-cyan-600"
        />
        <KpiCard
          label="Test Top-1 Accuracy"
          value={testEval ? `${(testEval.top1_accuracy * 100).toFixed(1)}%` : 'Pending'}
          sub={testEval ? `Preliminary (n=${testEval.num_samples})` : 'Model not evaluated yet'}
          icon={CheckCircle2}
          accent="bg-emerald-50 text-emerald-600"
        />
      </div>

      {/* Model Evaluation Strip */}
      {testEval && (
        <div className="card p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <div>
              <h2 className="font-semibold text-slate-900">Actual YOLO26 Evaluation Metrics</h2>
              <p className="text-xs text-slate-500">
                Preliminary results from trained checkpoint (`yolo26n-cls.pt`) on leakage-aware splits
              </p>
            </div>
            <button
              onClick={() => onNavigate('model')}
              className="text-xs font-medium text-blue-600 hover:text-blue-800 inline-flex items-center gap-1"
            >
              View Full Model Report <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-3 text-center">
            <MetricPill label="Val Top-1" value={`${(valEval.top1_accuracy * 100).toFixed(1)}%`} />
            <MetricPill label="Test Top-1" value={`${(testEval.top1_accuracy * 100).toFixed(1)}%`} />
            <MetricPill label="Test Top-5" value={`${(testEval.top5_accuracy * 100).toFixed(1)}%`} />
            <MetricPill label="Macro Precision" value={`${(testEval.precision_macro * 100).toFixed(1)}%`} />
            <MetricPill label="Macro Recall" value={`${(testEval.recall_macro * 100).toFixed(1)}%`} />
            <MetricPill label="Macro F1" value={`${(testEval.f1_macro * 100).toFixed(1)}%`} />
          </div>
        </div>
      )}

      {/* Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="card p-5 lg:col-span-2">
          <h2 className="font-semibold text-slate-900 mb-1">Seven-Class Prediction Distribution</h2>
          <p className="text-xs text-slate-500 mb-4">Real counts from completed inspections in database</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={classChart}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="name" tick={{ fontSize: 12 }} />
                <YAxis allowDecimals={false} tick={{ fontSize: 12 }} />
                <Tooltip />
                <Bar dataKey="count" fill="#2563eb" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card p-5">
          <h2 className="font-semibold text-slate-900 mb-1">Screening Priority Distribution</h2>
          <p className="text-xs text-slate-500 mb-4">Transparent triage tiers (not safety certification)</p>
          {stats.total_inspections === 0 ? (
            <div className="h-64 flex flex-col items-center justify-center text-slate-400 text-sm text-center">
              <p>No inspections recorded yet.</p>
              <button
                onClick={() => onNavigate('image')}
                className="mt-3 px-4 py-2 bg-blue-600 text-white rounded-lg text-xs font-medium hover:bg-blue-700"
              >
                Inspect First Image
              </button>
            </div>
          ) : (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={priorityChart}
                    dataKey="value"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    outerRadius={80}
                    label={({ name, value }) => (value > 0 ? `${name}: ${value}` : '')}
                  >
                    {priorityChart.map((entry) => (
                      <Cell key={entry.name} fill={PRIORITY_COLORS[entry.name]} />
                    ))}
                  </Pie>
                  <Tooltip />
                </PieChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      {/* Recent Inspection History */}
      <div className="card overflow-hidden">
        <div className="p-5 border-b border-slate-200 flex items-center justify-between">
          <h2 className="font-semibold text-slate-900">Recent Inspection History</h2>
          <button
            onClick={() => onNavigate('history')}
            className="text-xs font-medium text-blue-600 hover:text-blue-800 inline-flex items-center gap-1"
          >
            View All <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>
        {data.recent_inspections.length === 0 ? (
          <div className="p-8 text-center text-slate-500 text-sm">
            No inspections yet. Upload a railway track image or video to run your first real YOLO26 prediction.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="bg-slate-50 text-slate-600 text-xs uppercase tracking-wider">
                <tr>
                  <th className="text-left px-5 py-3">Timestamp</th>
                  <th className="text-left px-5 py-3">Type</th>
                  <th className="text-left px-5 py-3">Filename</th>
                  <th className="text-left px-5 py-3">Predicted Class</th>
                  <th className="text-right px-5 py-3">Confidence</th>
                  <th className="text-center px-5 py-3">Priority</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {data.recent_inspections.map((it) => (
                  <tr
                    key={it.inspection_id}
                    onClick={() => onNavigate('history', it.inspection_id)}
                    className="hover:bg-slate-50 cursor-pointer"
                  >
                    <td className="px-5 py-3 text-slate-500 whitespace-nowrap">{it.timestamp.replace('T', ' ')}</td>
                    <td className="px-5 py-3 capitalize">{it.input_type}</td>
                    <td className="px-5 py-3 font-medium text-slate-800 truncate max-w-[200px]">{it.filename}</td>
                    <td className="px-5 py-3 font-semibold text-slate-900">{it.predicted_class}</td>
                    <td className="px-5 py-3 text-right">{(it.confidence * 100).toFixed(1)}%</td>
                    <td className="px-5 py-3 text-center">
                      <PriorityBadge priority={it.priority} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Quick Actions */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <button
          onClick={() => onNavigate('image')}
          className="card p-5 text-left hover:border-blue-400 transition-colors flex items-center justify-between group"
        >
          <div>
            <p className="font-semibold text-slate-900 group-hover:text-blue-700">Inspect Track Image</p>
            <p className="text-xs text-slate-500 mt-1">
              Upload JPG/PNG for 7-class YOLO26 scoring & real Grad-CAM explainability
            </p>
          </div>
          <Camera className="w-7 h-7 text-blue-600" />
        </button>
        <button
          onClick={() => onNavigate('video')}
          className="card p-5 text-left hover:border-cyan-400 transition-colors flex items-center justify-between group"
        >
          <div>
            <p className="font-semibold text-slate-900 group-hover:text-cyan-700">Inspect Track Video</p>
            <p className="text-xs text-slate-500 mt-1">
              Upload MP4/AVI/MOV for sampled frame classification & timeline summary
            </p>
          </div>
          <Video className="w-7 h-7 text-cyan-600" />
        </button>
      </div>
    </div>
  )
}

function KpiCard({ label, value, sub, icon: Icon, accent }) {
  return (
    <div className="card p-5 flex items-start justify-between">
      <div>
        <p className="text-xs font-medium text-slate-500 uppercase tracking-wide">{label}</p>
        <p className="text-2xl font-bold text-slate-900 mt-1.5">{value}</p>
        {sub && <p className="text-[11px] text-slate-400 mt-1">{sub}</p>}
      </div>
      <div className={`w-10 h-10 rounded-lg flex items-center justify-center ${accent}`}>
        <Icon className="w-5 h-5" />
      </div>
    </div>
  )
}

function MetricPill({ label, value }) {
  return (
    <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
      <p className="text-[11px] text-slate-500">{label}</p>
      <p className="text-lg font-bold text-slate-900 mt-0.5">{value}</p>
    </div>
  )
}
