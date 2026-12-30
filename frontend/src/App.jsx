import React, { useEffect, useState } from 'react'
import {
  Activity,
  Camera,
  Database,
  FileText,
  History,
  LayoutDashboard,
  Menu,
  TrainFront,
  Video,
  X,
  Cpu,
} from 'lucide-react'
import { api } from './lib/api'
import DashboardPage from './pages/DashboardPage'
import ImageInspectionPage from './pages/ImageInspectionPage'
import VideoInspectionPage from './pages/VideoInspectionPage'
import HistoryPage from './pages/HistoryPage'
import ReportsPage from './pages/ReportsPage'
import DatasetPage from './pages/DatasetPage'
import ModelInfoPage from './pages/ModelInfoPage'

const NAV_ITEMS = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'image', label: 'Image Inspection', icon: Camera },
  { id: 'video', label: 'Video Inspection', icon: Video },
  { id: 'history', label: 'Inspection History', icon: History },
  { id: 'reports', label: 'Reports', icon: FileText },
  { id: 'dataset', label: 'Dataset Analysis', icon: Database },
  { id: 'model', label: 'Model Information', icon: Cpu },
]

export default function App() {
  const [page, setPage] = useState('dashboard')
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [health, setHealth] = useState(null)
  const [selectedInspectionId, setSelectedInspectionId] = useState(null)

  const checkHealth = () => {
    api
      .health()
      .then((h) => setHealth(h))
      .catch(() => setHealth({ status: 'offline', model_loaded: false }))
  }

  useEffect(() => {
    checkHealth()
    const timer = setInterval(checkHealth, 25000)
    return () => clearInterval(timer)
  }, [])

  const navigate = (nextPage, inspectionId = null) => {
    setPage(nextPage)
    setSelectedInspectionId(inspectionId)
    setSidebarOpen(false)
  }

  const renderPage = () => {
    switch (page) {
      case 'image':
        return <ImageInspectionPage onNavigate={navigate} />
      case 'video':
        return <VideoInspectionPage onNavigate={navigate} />
      case 'history':
        return <HistoryPage initialId={selectedInspectionId} onNavigate={navigate} />
      case 'reports':
        return <ReportsPage onNavigate={navigate} />
      case 'dataset':
        return <DatasetPage />
      case 'model':
        return <ModelInfoPage />
      default:
        return <DashboardPage onNavigate={navigate} />
    }
  }

  return (
    <div className="min-h-screen flex bg-slate-50">
      {/* Mobile overlay */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 bg-slate-900/50 z-30 lg:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* Sidebar */}
      <aside
        className={`fixed lg:static inset-y-0 left-0 z-40 w-64 bg-slate-900 text-slate-100 flex flex-col transition-transform duration-200 ${
          sidebarOpen ? 'translate-x-0' : '-translate-x-full lg:translate-x-0'
        }`}
      >
        <div className="h-16 px-5 flex items-center justify-between border-b border-slate-800">
          <div className="flex items-center gap-2.5">
            <div className="w-9 h-9 rounded-lg bg-amber-500 flex items-center justify-center text-slate-950">
              <TrainFront className="w-5 h-5" />
            </div>
            <div>
              <div className="font-bold text-sm tracking-tight leading-tight">RailwayInspectionAI</div>
              <div className="text-[11px] text-slate-400">YOLO26 Defect System</div>
            </div>
          </div>
          <button
            className="lg:hidden text-slate-400 hover:text-white"
            onClick={() => setSidebarOpen(false)}
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <nav className="flex-1 p-3 space-y-1 overflow-y-auto">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon
            const active = page === item.id
            return (
              <button
                key={item.id}
                onClick={() => navigate(item.id)}
                className={`w-full flex items-center gap-3 px-3.5 py-2.5 rounded-lg text-sm font-medium transition-colors ${
                  active
                    ? 'bg-blue-600 text-white shadow-sm'
                    : 'text-slate-300 hover:bg-slate-800 hover:text-white'
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span>{item.label}</span>
              </button>
            )
          })}
        </nav>

        <div className="p-4 border-t border-slate-800 text-xs space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-slate-400 flex items-center gap-1.5">
              <Activity className="w-3.5 h-3.5" /> API Status
            </span>
            <span
              className={`font-semibold ${
                health?.status === 'ok' ? 'text-emerald-400' : 'text-red-400'
              }`}
            >
              {health?.status === 'ok' ? 'Online' : 'Offline'}
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-slate-400">YOLO26 Model</span>
            <span
              className={`font-semibold ${
                health?.model_loaded ? 'text-emerald-400' : 'text-amber-400'
              }`}
            >
              {health?.model_loaded ? 'Loaded' : 'Not Ready'}
            </span>
          </div>
          <p className="text-[10px] text-slate-500 pt-1 leading-snug">
            Prototype screening tool. Not certified for railway safety decisions.
          </p>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="h-16 bg-white border-b border-slate-200 px-4 lg:px-8 flex items-center justify-between sticky top-0 z-20">
          <div className="flex items-center gap-3">
            <button
              className="lg:hidden p-2 rounded-lg text-slate-600 hover:bg-slate-100"
              onClick={() => setSidebarOpen(true)}
            >
              <Menu className="w-5 h-5" />
            </button>
            <h1 className="text-lg font-semibold text-slate-900">
              {NAV_ITEMS.find((n) => n.id === page)?.label}
            </h1>
          </div>
          <div className="flex items-center gap-3">
            {health?.model_loaded ? (
              <span className="hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-emerald-50 text-emerald-700 text-xs font-medium border border-emerald-200">
                <span className="w-2 h-2 rounded-full bg-emerald-500" />
                YOLO26n-cls Ready
              </span>
            ) : (
              <span className="hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-amber-50 text-amber-800 text-xs font-medium border border-amber-200">
                <span className="w-2 h-2 rounded-full bg-amber-500" />
                Model Pending
              </span>
            )}
          </div>
        </header>

        <main className="flex-1 p-4 lg:p-8 max-w-7xl w-full mx-auto">
          {renderPage()}
        </main>
      </div>
    </div>
  )
}
