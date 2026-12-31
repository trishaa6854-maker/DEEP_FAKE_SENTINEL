let currentFile: File | null = null
let currentReport: unknown | null = null

export function setUploadedFile(f: File | null) {
  currentFile = f
}

export function getUploadedFile() {
  return currentFile
}

export function setBackendReport(report: unknown | null) {
  currentReport = report
}

export function getBackendReport() {
  return currentReport
}

export type DecodedWaveformData = {
  bars: number[]
  duration: number
}

let cachedWaveform: DecodedWaveformData | null = null

export function setDecodedWaveform(data: DecodedWaveformData | null) {
  cachedWaveform = data
  try {
    if (data) {
      sessionStorage.setItem('dfs_decoded_waveform', JSON.stringify(data))
    } else {
      sessionStorage.removeItem('dfs_decoded_waveform')
    }
  } catch {}
}

export function getDecodedWaveform(): DecodedWaveformData | null {
  if (cachedWaveform) return cachedWaveform
  try {
    const raw = sessionStorage.getItem('dfs_decoded_waveform')
    if (raw) {
      cachedWaveform = JSON.parse(raw) as DecodedWaveformData
      return cachedWaveform
    }
  } catch {}
  return null
}
