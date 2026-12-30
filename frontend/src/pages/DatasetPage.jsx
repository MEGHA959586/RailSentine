import React, { useEffect, useState } from 'react'
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  Legend,
} from 'recharts'
import { AlertTriangle, Loader2 } from 'lucide-react'
import { api } from '../lib/api'

export default function DatasetPage() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    api
      .datasetInfo()
      .then(setData)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }, [])

  if (loading) {
    return (
      <div className="py-20 flex items-center justify-center text-slate-500 gap-2">
        <Loader2 className="w-5 h-5 animate-spin" /> Loading dataset analysis…
      </div>
    )
  }
  if (error) {
    return <div className="card p-6 bg-red-50 text-red-700 text-sm">{error}</div>
  }

  const a = data.analysis
  const s = data.split_manifest
  const vsa = a.video_sequence_analysis
  const dup = a.duplicates

  const classChart = a.class_names.map((c) => ({
    name: c,
    original: a.class_counts[c] || 0,
    train: s?.counts_by_split?.train?.[c] || 0,
    val: s?.counts_by_split?.val?.[c] || 0,
    test: s?.counts_by_split?.test?.[c] || 0,
  }))

  return (
    <div className="space-y-6">
      <div className="card p-4 bg-amber-50 border-amber-300 flex items-start gap-3 text-xs text-amber-900">
        <AlertTriangle className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" />
        <div>
          <strong>Data Leakage & Imbalance Finding:</strong> All {a.total_files.toLocaleString()} images come from{' '}
          <strong>{vsa.unique_source_recordings} source `.MOV` recordings</strong>. Classes such as{' '}
          <strong>Cracks</strong> ({a.class_counts.Cracks}) and <strong>Grooves</strong> ({a.class_counts.Grooves}) come
          from <strong>1 recording each</strong>. Imbalance ratio is <strong>{a.imbalance_ratio_max_to_min}:1</strong>.
          Splits are burst/block-grouped rather than random frame shuffles.
        </div>
      </div>

      {/* KPIs */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <CardStat label="Total Images" value={a.total_files.toLocaleString()} />
        <CardStat label="Corrupted Images" value={a.corrupted_count} />
        <CardStat label="Source Recordings" value={vsa.unique_source_recordings} />
        <CardStat label="Exact MD5 Dups" value={dup.exact_md5_extra_files} sub={`Cross-class: ${dup.cross_class_exact_dups_count}`} />
      </div>

      {/* Original Class Counts */}
      <div className="card p-5">
        <h2 className="font-semibold text-slate-900">Original Dataset Class Distribution</h2>
        <p className="text-xs text-slate-500 mb-4">Severe imbalance across the seven surface defect classes</p>
        <div className="h-64">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={classChart}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="name" tick={{ fontSize: 12 }} />
              <YAxis tick={{ fontSize: 12 }} />
              <Tooltip />
              <Bar dataKey="original" name="Original Images" fill="#0f172a" radius={[6, 6, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Split distribution */}
      {s && (
        <div className="card p-5">
          <h2 className="font-semibold text-slate-900">Leakage-Aware Split Counts (`processed_data/`)</h2>
          <p className="text-xs text-slate-500 mb-4">
            Train: {s.totals.train} · Val: {s.totals.val} · Test: {s.totals.test} · Buffer frames dropped:{' '}
            {s.temporal_buffer_frames_dropped}
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={classChart}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="name" tick={{ fontSize: 12 }} />
                <YAxis tick={{ fontSize: 12 }} />
                <Tooltip />
                <Legend />
                <Bar dataKey="train" stackId="a" fill="#2563eb" name="Train" />
                <Bar dataKey="val" stackId="a" fill="#f59e0b" name="Val" />
                <Bar dataKey="test" stackId="a" fill="#10b981" name="Test" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* Detailed per-class table */}
      <div className="card overflow-hidden">
        <div className="p-5 border-b border-slate-200">
          <h2 className="font-semibold text-slate-900">Per-Class Source & Split Audit</h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead className="bg-slate-50 text-xs uppercase text-slate-600">
              <tr>
                <th className="text-left px-4 py-3">Class</th>
                <th className="text-right px-4 py-3">Original</th>
                <th className="text-right px-4 py-3">Sources</th>
                <th className="text-right px-4 py-3">Bursts</th>
                <th className="text-left px-4 py-3">Split Strategy</th>
                <th className="text-right px-4 py-3">Train / Val / Test</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {a.class_names.map((c) => {
                const bs = vsa.per_class_bursts[c]
                const sd = s?.class_split_details?.[c]
                const cnts = s?.counts_by_split
                return (
                  <tr key={c}>
                    <td className="px-4 py-3 font-semibold">{c}</td>
                    <td className="px-4 py-3 text-right">{a.class_counts[c]}</td>
                    <td className="px-4 py-3 text-right">{bs?.num_sources}</td>
                    <td className="px-4 py-3 text-right">{bs?.num_bursts_gap10}</td>
                    <td className="px-4 py-3 font-mono text-xs text-slate-600">{sd?.strategy || '—'}</td>
                    <td className="px-4 py-3 text-right font-mono text-xs">
                      {cnts ? `${cnts.train[c]} / ${cnts.val[c]} / ${cnts.test[c]}` : '—'}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Sequential redundancy */}
      <div className="card p-5 grid grid-cols-1 md:grid-cols-2 gap-6">
        <div>
          <h3 className="font-semibold text-slate-900 mb-2">Sequential Frame Similarity</h3>
          <ul className="text-sm text-slate-700 space-y-1.5">
            <li>Adjacent frame pairs: <strong>{vsa.consecutive_frame_pairs.toLocaleString()}</strong></li>
            <li>Mean dHash Hamming distance (0–64): <strong>{vsa.consecutive_mean_dhash_distance}</strong></li>
            <li>Near-duplicate consecutive pairs (≤ 8): <strong>{vsa.consecutive_near_dup_le8_pct}%</strong></li>
            <li>Very similar consecutive pairs (≤ 4): <strong>{vsa.consecutive_very_similar_le4_pct}%</strong></li>
            <li>Same source+frame across multiple classes: <strong>{vsa.cross_class_same_source_frame_count}</strong></li>
          </ul>
        </div>
        <div>
          <h3 className="font-semibold text-slate-900 mb-2">Image Formats & Top Dimensions</h3>
          <p className="text-sm text-slate-700">Formats: <code>{JSON.stringify(a.formats)}</code></p>
          <p className="text-sm text-slate-700 mt-1">Modes: <code>{JSON.stringify(a.color_modes)}</code></p>
          <div className="mt-2 space-y-1 text-xs text-slate-600">
            {Object.entries(a.dimensions_top10).slice(0, 5).map(([dim, cnt]) => (
              <div key={dim} className="flex justify-between border-b border-slate-100 py-0.5">
                <span className="font-mono">{dim}</span>
                <span>{cnt.toLocaleString()} images</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  )
}

function CardStat({ label, value, sub }) {
  return (
    <div className="card p-4">
      <p className="text-xs text-slate-500 uppercase">{label}</p>
      <p className="text-2xl font-bold text-slate-900 mt-1">{value}</p>
      {sub && <p className="text-[11px] text-slate-400 mt-0.5">{sub}</p>}
    </div>
  )
}
