import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { AudioLines, Upload } from 'lucide-react'
import { analyzeAudio } from '../lib/api'
import { setBackendReport, setUploadedFile } from '../lib/uploadStore'

export default function AudioAnalysis() {
  const [file, setFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [isDragging, setIsDragging] = useState(false)
  const navigate = useNavigate()

  const handleSelect = (selected: File | null) => {
    setFile(selected)
    if (selected) setUploadedFile(selected)
    setError(null)
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setPreviewUrl(selected ? URL.createObjectURL(selected) : null)
  }

  const handleAnalyze = async () => {
    if (!file) return
    setLoading(true)
    setError(null)
    try {
      const report = await analyzeAudio(file)
      setUploadedFile(file)
      setBackendReport(report)
      navigate('/results/backend')
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Audio analysis failed.')
    } finally {
      setLoading(false)
    }
  }

  const handleDrop = (e: React.DragEvent<HTMLLabelElement>) => {
    e.preventDefault()
    e.stopPropagation()
    setIsDragging(false)
    const dropped = e.dataTransfer.files?.[0] ?? null
    if (dropped) handleSelect(dropped)
  }

  return (
    <div className="space-y-6">
      <div className="flex items-start justify-between gap-4">
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.2em] text-violet-300/80">
            Audio Forensics
          </p>
          <h1 className="mt-2 text-3xl font-semibold text-white">Upload source media</h1>
          <p className="mt-1 text-sm text-slate-400">
            Upload an audio file (WAV, MP3, OGG, M4A) to run Sentinel-Audio v2 spoof detection.
          </p>
        </div>
      </div>

      <div className="rounded-2xl border border-white/10 bg-[#120f1c]/80 p-6 backdrop-blur">
        {!file ? (
          <label
            onDragOver={(e) => {
              e.preventDefault()
              e.stopPropagation()
              setIsDragging(true)
            }}
            onDragLeave={(e) => {
              e.preventDefault()
              e.stopPropagation()
              setIsDragging(false)
            }}
            onDrop={handleDrop}
            className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed px-6 py-14 text-center transition ${
              isDragging
                ? 'border-violet-400 bg-violet-500/10'
                : 'border-violet-400/40 bg-white/[0.02] hover:border-violet-400/70 hover:bg-violet-500/5'
            }`}
          >
            <Upload className="mb-3 h-8 w-8 text-violet-300" />
            <span className="text-sm font-medium text-white">Choose an audio file</span>
            <span className="mt-1 text-xs text-slate-400">WAV, MP3, OGG, FLAC, or M4A</span>
            <input
              type="file"
              accept="audio/*,.ogg,.opus,.m4a,.wav,.mp3,.flac"
              className="hidden"
              onChange={(e) => handleSelect(e.target.files?.[0] ?? null)}
            />
          </label>
        ) : (
          <div className="space-y-5">
            <div className="flex items-center gap-4">
              <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-violet-500/15 text-violet-300">
                <AudioLines className="h-6 w-6" />
              </div>
              <div className="min-w-0">
                <p className="text-[11px] font-semibold uppercase tracking-[0.16em] text-slate-400">
                  Selected Audio
                </p>
                <p className="truncate text-sm font-medium text-white">{file.name}</p>
                <p className="text-xs text-slate-400">
                  {(file.size / 1024).toFixed(1)} KB
                </p>
              </div>
            </div>

            {previewUrl && (
              <audio controls src={previewUrl} className="w-full" />
            )}

            {error && (
              <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
                {error}
              </div>
            )}

            <div className="flex flex-wrap gap-3">
              <button
                type="button"
                onClick={handleAnalyze}
                disabled={loading}
                className="rounded-xl bg-violet-600 px-5 py-2.5 text-sm font-medium text-white transition hover:bg-violet-500 disabled:cursor-not-allowed disabled:opacity-60"
              >
                {loading ? 'Analyzing audio…' : 'Analyze audio'}
              </button>
              <button
                type="button"
                onClick={() => handleSelect(null)}
                disabled={loading}
                className="rounded-xl border border-white/15 bg-white/5 px-5 py-2.5 text-sm font-medium text-slate-200 transition hover:bg-white/10 disabled:opacity-60"
              >
                Choose another
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}



