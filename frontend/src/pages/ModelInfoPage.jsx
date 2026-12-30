import React, { useEffect, useState } from 'react'
import { AlertTriangle, Cpu, Loader2 } from 'lucide-react'
import { api } from '../lib/api'

export default function ModelInfoPage() {
  const [info, setInfo] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    api
      .modelInfo()
      .then(setInfo)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }, [])

  if (loading) {
    return (
      <div className="py-20 flex items-center justify-center text-slate-500 gap-2">
        <Loader2 className="w-5 h-5 animate-spin" /> Loading model details…
      </div>
    )
  }
  if (error) {
    return <div className="card p-6 bg-red-50 text-red-700 text-sm">{error}</div>
  }

  const m = info.metadata || {}
  const valM = info.evaluation?.validation
  const testM = info.evaluation?.test

  return (
    <div className="space-y-6">
      <div className="card p-4 bg-amber-50 border-amber-300 flex items-start gap-3 text-xs text-amber-900">
        <AlertTriangle className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" />
        <div>
          <strong>Preliminary Model Notice:</strong> Metrics below are computed directly from the trained{' '}
          <code>yolo26n-cls.pt</code> checkpoint on a leakage-aware burst/block split of the supplied recordings.
          Because rare classes have minimal test support and shared source videos, treat results as preliminary.
        </div>
      </div>

      {/* Specs */}
      <div className="card p-6">
        <div className="flex items-center gap-2.5 mb-4">
          <Cpu className="w-5 h-5 text-blue-600" />
          <h2 className="font-semibold text-slate-900">YOLO26 Classification Architecture & Metadata</h2>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4 text-sm">
          <Spec label="Model Name" value={m.model_name || 'YOLO26n Classification'} />
          <Spec label="Base Checkpoint" value={m.base_weights || info.config.base_weights} />
          <Spec label="Ultralytics Version" value={m.ultralytics_version || 'Pending'} />
          <Spec label="PyTorch Version" value={m.torch_version || 'Pending'} />
          <Spec label="Training Device" value={m.device_info || 'Pending'} />
          <Spec label="Trained At" value={m.trained_at || 'Not trained yet'} />
          <Spec label="Image Size / Batch" value={m.img_size ? `${m.img_size}px / batch ${m.batch_size}` : '—'} />
          <Spec label="Epochs Completed" value={m.epochs_completed ?? '—'} />
          <Spec label="Training Duration" value={m.training_duration_sec ? `${m.training_duration_sec} s` : '—'} />
        </div>
      </div>

      {/* Val vs Test Table */}
      {valM && testM && (
        <div className="card overflow-hidden">
          <div className="p-5 border-b border-slate-200">
            <h2 className="font-semibold text-slate-900">Validation vs Held-Out Test Performance</h2>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="bg-slate-50 text-xs uppercase text-slate-600">
                <tr>
                  <th className="text-left px-5 py-3">Metric</th>
                  <th className="text-right px-5 py-3">Validation (n={valM.num_samples})</th>
                  <th className="text-right px-5 py-3">Held-Out Test (n={testM.num_samples})</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                <Row name="Top-1 Accuracy" v={valM.top1_accuracy} t={testM.top1_accuracy} />
                <Row name="Top-5 Accuracy" v={valM.top5_accuracy} t={testM.top5_accuracy} />
                <Row name="Precision (Macro)" v={valM.precision_macro} t={testM.precision_macro} />
                <Row name="Recall (Macro)" v={valM.recall_macro} t={testM.recall_macro} />
                <Row name="F1-Score (Macro)" v={valM.f1_macro} t={testM.f1_macro} />
                <Row name="F1-Score (Weighted)" v={valM.f1_weighted} t={testM.f1_weighted} />
                <tr>
                  <td className="px-5 py-2.5 text-slate-700">Avg Inference / Image</td>
                  <td className="px-5 py-2.5 text-right">{valM.avg_ms_per_image.toFixed(1)} ms</td>
                  <td className="px-5 py-2.5 text-right">{testM.avg_ms_per_image.toFixed(1)} ms</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Per-class metrics */}
      {testM?.per_class && (
        <div className="card overflow-hidden">
          <div className="p-5 border-b border-slate-200">
            <h2 className="font-semibold text-slate-900">Per-Class Test Metrics</h2>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="bg-slate-50 text-xs uppercase text-slate-600">
                <tr>
                  <th className="text-left px-5 py-3">Idx</th>
                  <th className="text-left px-5 py-3">Class</th>
                  <th className="text-right px-5 py-3">Precision</th>
                  <th className="text-right px-5 py-3">Recall</th>
                  <th className="text-right px-5 py-3">F1-Score</th>
                  <th className="text-right px-5 py-3">Support</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {testM.per_class.map((d) => (
                  <tr key={d.class_name}>
                    <td className="px-5 py-2.5 text-slate-500">{d.class_index}</td>
                    <td className="px-5 py-2.5 font-semibold">{d.class_name}</td>
                    <td className="px-5 py-2.5 text-right">{(d.precision * 100).toFixed(1)}%</td>
                    <td className="px-5 py-2.5 text-right">{(d.recall * 100).toFixed(1)}%</td>
                    <td className="px-5 py-2.5 text-right font-semibold">{(d.f1_score * 100).toFixed(1)}%</td>
                    <td className="px-5 py-2.5 text-right text-slate-500">{d.support}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Priority rules & thresholds */}
      <div className="card p-6 grid grid-cols-1 md:grid-cols-2 gap-6">
        <div>
          <h3 className="font-semibold text-slate-900 mb-2">Confidence Thresholds</h3>
          <ul className="text-sm text-slate-700 space-y-1">
            <li>Uncertain if Top-1 &lt; <strong>{(info.config.thresholds.uncertain_confidence * 100).toFixed(0)}%</strong></li>
            <li>Uncertain if Top-1 − Top-2 margin &lt; <strong>{(info.config.thresholds.top2_margin_uncertain * 100).toFixed(0)}%</strong></li>
            <li>High confidence ≥ <strong>{(info.config.thresholds.high_confidence * 100).toFixed(0)}%</strong></li>
          </ul>
        </div>
        <div>
          <h3 className="font-semibold text-slate-900 mb-2">Screening Priority Tiers</h3>
          <div className="flex flex-wrap gap-2">
            {Object.entries(info.config.priority_rules.defect_severity_tier).map(([cls, tier]) => (
              <span
                key={cls}
                className="px-2.5 py-1 rounded-md border border-slate-200 bg-slate-50 text-xs"
              >
                <strong>{cls}:</strong> {tier}
              </span>
            ))}
          </div>
          <p className="text-[11px] text-slate-500 mt-2">{info.config.priority_rules.note}</p>
        </div>
      </div>

      {/* Training & Evaluation Charts */}
      {info.charts?.length > 0 && (
        <div className="space-y-4">
          <h2 className="font-semibold text-slate-900">Generated Evaluation Charts</h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {info.charts.map((c) => (
              <div key={c.filename} className="card p-4">
                <p className="text-sm font-medium text-slate-800 mb-2">{c.name}</p>
                <img src={c.url} alt={c.name} className="w-full rounded-lg border border-slate-200 bg-white" />
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

function Spec({ label, value }) {
  return (
    <div className="bg-slate-50 rounded-lg border border-slate-200 p-3">
      <p className="text-[11px] text-slate-500 uppercase">{label}</p>
      <p className="font-semibold text-slate-900 mt-0.5 break-words">{String(value)}</p>
    </div>
  )
}

function Row({ name, v, t }) {
  return (
    <tr>
      <td className="px-5 py-2.5 text-slate-700">{name}</td>
      <td className="px-5 py-2.5 text-right font-mono text-xs">{(v * 100).toFixed(2)}%</td>
      <td className="px-5 py-2.5 text-right font-mono text-xs font-semibold">{(t * 100).toFixed(2)}%</td>
    </tr>
  )
}
