const API_BASE = ''

async function request(url, options = {}) {
  const res = await fetch(`${API_BASE}${url}`, options)
  if (!res.ok) {
    let msg = `Request failed (${res.status})`
    try {
      const data = await res.json()
      if (data?.detail) msg = data.detail
    } catch {
      // ignore json parse failure
    }
    throw new Error(msg)
  }
  return res.json()
}

export function uploadWithProgress(url, formData, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', `${API_BASE}${url}`)
    xhr.upload.onprogress = (evt) => {
      if (evt.lengthComputable && onProgress) {
        onProgress(Math.round((evt.loaded / evt.total) * 100))
      }
    }
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText))
        } catch {
          reject(new Error('Invalid JSON response from server.'))
        }
      } else {
        let msg = `Upload failed (${xhr.status})`
        try {
          const data = JSON.parse(xhr.responseText)
          if (data?.detail) msg = data.detail
        } catch {
          // ignore
        }
        reject(new Error(msg))
      }
    }
    xhr.onerror = () => reject(new Error('Network error while connecting to backend API.'))
    xhr.send(formData)
  })
}

export const api = {
  health: () => request('/api/health'),
  dashboard: () => request('/api/dashboard'),
  inspectImage: (file, onProgress) => {
    const fd = new FormData()
    fd.append('file', file)
    return uploadWithProgress('/api/inspect/image', fd, onProgress)
  },
  inspectVideo: (file, sampleInterval, maxSampledFrames, onProgress) => {
    const fd = new FormData()
    fd.append('file', file)
    fd.append('sample_interval', String(sampleInterval))
    fd.append('max_sampled_frames', String(maxSampledFrames))
    return uploadWithProgress('/api/inspect/video', fd, onProgress)
  },
  inspections: (limit = 100) => request(`/api/inspections?limit=${limit}`),
  inspectionDetail: (id) => request(`/api/inspections/${id}`),
  deleteInspection: (id) => request(`/api/inspections/${id}`, { method: 'DELETE' }),
  generateReport: (inspectionId) =>
    request('/api/reports/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ inspection_id: inspectionId }),
    }),
  reports: () => request('/api/reports'),
  datasetInfo: () => request('/api/dataset/info'),
  modelInfo: () => request('/api/model/info'),
}
