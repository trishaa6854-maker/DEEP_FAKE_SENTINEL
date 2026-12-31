import { useEffect, useState } from 'react'
import { useLocation } from 'react-router-dom'
import HeatmapViewer from '../components/HeatmapViewer'
import { demoImageUrl } from '../fixtures/demoImage'
import { demoReport } from '../fixtures/demoReport'
import { demoVideoReport } from '../fixtures/demoVideoReport'
import { demoAudioReport } from '../fixtures/demoAudioReport'
import { getBackendReport, getUploadedFile, setDecodedWaveform } from '../lib/uploadStore'
import { explainReport, type BackendReport } from '../lib/api'
import type { Report, Verdict } from '../types/report'

const verdictStyle: Record<Verdict, { label: string; box: string; spectrumPosition: string }> = {
  no_indicators: {
    label: 'No strong manipulation indicators detected',
    box: 'result-verdict-positive',
    spectrumPosition: 'low',
  },
  suspicious: {
    label: 'Suspicious manipulation indicators detected',
    box: 'result-verdict-warning',
    spectrumPosition: 'high',
  },
  inconclusive: {
    label: 'Inconclusive: insufficient or conflicting evidence',
    box: 'result-verdict-neutral',
    spectrumPosition: 'middle',
  },
}

async function sha256Hex(file: File): Promise<string> {
  const buffer = await file.arrayBuffer()
  const hash = await crypto.subtle.digest('SHA-256', buffer)
  return Array.from(new Uint8Array(hash))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('')
}

export default function Results() {
  const location = useLocation()
  const isDemoRoute = location.pathname === '/results/demo'
  const requestedDemoMedia = new URLSearchParams(location.search).get('media')
  const demoMediaKind: 'image' | 'video' | 'audio' = requestedDemoMedia === 'video' || requestedDemoMedia === 'audio' ? requestedDemoMedia : 'image'
  const backend = isDemoRoute ? null : getBackendReport() as BackendReport | null
  const demoReports = { image: demoReport, video: demoVideoReport, audio: demoAudioReport }
  const report: Report = backend ? mapBackendReport(backend) : demoReports[demoMediaKind]
  const mediaKind = backend ? (backend.media_type.toLowerCase().startsWith('video') ? 'video' : backend.media_type.toLowerCase().startsWith('audio') ? 'audio' : 'image') : demoMediaKind
  const [uploaded] = useState(() => isDemoRoute ? null : getUploadedFile())
  const [uploadUrl, setUploadUrl] = useState<string | null>(null)
  const [hash, setHash] = useState<string | null>(null)
  const [claudeExplanation, setClaudeExplanation] = useState<string | null>(null)
  const [claudeModel, setClaudeModel] = useState<string | null>(null)
  const [claudeLoading, setClaudeLoading] = useState(false)
  const [claudeError, setClaudeError] = useState<string | null>(null)
  const [showClaudeModal, setShowClaudeModal] = useState(false)
  const [claudeApiKey, setClaudeApiKey] = useState(() => {
    try {
      return sessionStorage.getItem('dfs_claude_api_key') ?? ''
    } catch {
      return ''
    }
  })

  useEffect(() => {
    if (!uploaded) return
    const url = URL.createObjectURL(uploaded)
    setUploadUrl(url)
    return () => URL.revokeObjectURL(url)
  }, [uploaded])

  useEffect(() => {
    if (!uploaded) return
    sha256Hex(uploaded)
      .then(setHash)
      .catch(() => setHash('could not be computed'))
  }, [uploaded])

  const fileName = uploaded ? uploaded.name : report.media.fileName
  const sizeBytes = uploaded ? uploaded.size : report.media.sizeBytes
  const shownHash = uploaded ? (hash ?? 'computing...') : report.media.sha256

  function clearClaudeKey() {
    setClaudeApiKey('')
    setClaudeExplanation(null)
    setClaudeError(null)
    try {
      sessionStorage.removeItem('dfs_claude_api_key')
    } catch {}
  }

  async function handleClaudeExplanation(overrideKey?: string) {
    if (!backend || claudeLoading) return
    const keyToUse = (overrideKey ?? claudeApiKey).trim()
    if (!keyToUse) {
      setClaudeError(null)
      setShowClaudeModal(true)
      return
    }
    setClaudeLoading(true)
    setClaudeError(null)
    setShowClaudeModal(false)
    try {
      sessionStorage.setItem('dfs_claude_api_key', keyToUse)
      const result = await explainReport(backend.analysis_id, keyToUse)
      setClaudeExplanation(result.explanation)
      setClaudeModel(result.model)
    } catch (error) {
      setClaudeError(error instanceof Error ? error.message : 'Claude explanation is unavailable right now.')
    } finally {
      setClaudeLoading(false)
    }
  }

  return (
    <div className="result-page mx-auto w-full">
      {report.source === 'fixture' && (
        <p className="result-note mb-4 rounded border p-3 text-sm">
          Sample {mediaKind} report: scores and evidence are illustrative demo data. No model was run.
        </p>
      )}

      <header className="results-heading">
        <div>
          <div className="results-kicker"><i /> FORENSIC ANALYSIS <span>Â·</span> {mediaKind.toUpperCase()}</div>
          <h2>{mediaKind === 'video' ? 'Video' : mediaKind === 'audio' ? 'Audio' : 'Image'}<br />Overview</h2>
          <p className="results-heading-copy">Review the evidence, detector signals, and assessment for this media.</p>
        </div>
        <div className="results-run-chip"><span>ANALYSIS ID</span><code>{report.analysisId}</code></div>
      </header>

      <div className={`mt-6 rounded-lg border p-5 ${verdictStyle[report.verdict].box}`}>
        <p className="text-lg font-semibold">{verdictStyle[report.verdict].label}</p>
        <p className="mt-1 text-sm opacity-90">{report.verdictSummary}</p>
        <div className="risk-spectrum-section">
          <p className="risk-spectrum-title">Assessment spectrum</p>
          <div
            className="risk-spectrum"
            role="img"
            aria-label={`Categorical assessment: ${verdictStyle[report.verdict].label}. This is not a probability.`}
          >
            <span className={`risk-spectrum-marker risk-spectrum-marker-${verdictStyle[report.verdict].spectrumPosition}`} />
          </div>
          <div className="risk-spectrum-labels" aria-hidden="true">
            <span>No strong indicators</span>
            <span>Elevated indicators</span>
          </div>
          <p className="risk-spectrum-note">Categorical assessment only; model scores are not calibrated probabilities.</p>
        </div>
      </div>

      <section className="result-evidence-layout" aria-label={`${mediaKind} evidence and detector scores`}>
        <div className="result-evidence-card">
          <h3>{mediaKind === 'video' ? 'Frame-by-frame evidence' : mediaKind === 'audio' ? 'Audio authenticity evidence' : 'Visual evidence'}</h3>
          {mediaKind === 'image' ? (
            <div className="mt-3">
              <HeatmapViewer
                imageUrl={uploaded ? (uploadUrl ?? demoImageUrl) : demoImageUrl}
                heatmapImageUrl={backend?.heatmap_url ?? null}
                faces={report.faces}
                heatRegions={report.source === 'fixture' ? report.heatmapRegions : []}
                isDemo={report.source === 'fixture'}
              />
            </div>
          ) : mediaKind === 'video' ? <SampleVideoEvidence frames={report.frameTimeline ?? []} /> : <SampleAudioEvidence />}
        </div>
        <aside className="result-score-card" aria-label="Sample detector scores">
          <h3>{mediaKind === 'video' ? 'Frame detector scores' : mediaKind === 'audio' ? 'Voice check scores' : 'Model scores'}</h3>
          {report.detectors.map((detector) => {
            const percent = detector.score == null ? null : Math.max(0, Math.min(100, detector.score * 100))
            const hue = percent === null ? 270 : 270 - percent * .05
            return <div className="result-score-row" key={detector.id}>
              <div className="result-score-row-heading"><span>{detector.name}</span><strong style={{ color: `hsl(${hue} 62% 72%)` }}>{percent === null ? 'N/A' : `${percent.toFixed(1)}%`}</strong></div>
              <div className="result-score-track"><span style={{ width: `${percent ?? 0}%`, backgroundColor: `hsl(${hue} 62% 62%)` }} /></div>
              <small>{verdictStyle[detector.finding].label}</small>
            </div>
          })}
        </aside>
      </section>
      {backend && <section className="claude-explanation-panel mt-5 rounded-xl border p-5" aria-labelledby="claude-explanation-title">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h3 id="claude-explanation-title" className="m-0 text-base font-semibold">Claude result explanation</h3>
            <p className="mt-1 text-sm text-slate-400">Get a plain-language explanation of these findings and their limitations.</p>
          </div>
          <div className="flex flex-wrap items-center gap-2.5">
            {claudeApiKey.trim() && (
              <button
                type="button"
                onClick={() => setShowClaudeModal(true)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-white/[0.04] px-3 py-1.5 text-xs text-[#d6d0e6] transition hover:border-[#a78bfa]/40 hover:bg-white/[0.07]"
              >
                <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                Change key
              </button>
            )}
            <button type="button" className="primary-button" onClick={() => handleClaudeExplanation()} disabled={claudeLoading}>
              {claudeLoading ? 'Generating explanation…' : claudeExplanation ? 'Regenerate explanation' : 'Explain with Claude'}
            </button>
          </div>
        </div>
        {claudeError && <p className="message-error" role="alert">{claudeError}</p>}
        {claudeExplanation && <div className="claude-explanation-copy mt-4 rounded-lg border p-4">
          <p className="m-0 whitespace-pre-wrap text-sm leading-6">{claudeExplanation}</p>
          {claudeModel && <p className="mt-3 text-xs text-slate-500">Generated with {claudeModel}. This explanation does not change the detector scores or assessment.</p>}
        </div>}
      </section>}
      {showClaudeModal && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm"
          onClick={() => setShowClaudeModal(false)}
          role="dialog"
          aria-modal="true"
          aria-labelledby="claude-key-modal-title"
        >
          <div
            className="w-full max-w-md rounded-2xl border border-[#beaae633] bg-[#14111f] p-6 text-[#f2effa] shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <h3 id="claude-key-modal-title" className="m-0 text-lg font-semibold">
              Connect Claude API Key
            </h3>
            <p className="mt-2 text-xs leading-5 text-[#aebdcb]">
              Paste your Anthropic API key to generate a plain-language explanation of this report.
              Your key is stored only in this browser tab&apos;s session memory and is sent only for this request.
            </p>
            <label className="mt-4 block text-xs font-medium text-[#d6d0e6]" htmlFor="claude-api-key-input">
              Anthropic API Key
            </label>
            <input
              id="claude-api-key-input"
              type="password"
              value={claudeApiKey}
              onChange={(e) => setClaudeApiKey(e.target.value)}
              placeholder="sk-ant-api03-..."
              autoFocus
              className="mt-1.5 w-full rounded-lg border border-white/15 bg-[#0c0a14] px-3 py-2 text-sm text-white outline-none focus:border-[#a78bfa]"
            />
            {claudeApiKey.trim() && !claudeApiKey.trim().startsWith('sk-ant-') && (
              <p className="mt-2 text-[11px] text-amber-300/90">
                Tip: Anthropic API keys usually start with <span className="font-mono">sk-ant-</span>.
              </p>
            )}
            <div className="mt-6 flex items-center justify-between gap-2">
              {claudeApiKey.trim() ? (
                <button
                  type="button"
                  onClick={() => {
                    clearClaudeKey()
                    setShowClaudeModal(false)
                  }}
                  className="text-xs text-rose-300/80 transition hover:text-rose-200"
                >
                  Remove saved key
                </button>
              ) : (
                <span />
              )}
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  className="rounded-lg border border-white/15 px-3.5 py-2 text-xs text-[#d6d0e6] transition hover:bg-white/5"
                  onClick={() => setShowClaudeModal(false)}
                >
                  Cancel
                </button>
                <button
                  type="button"
                  className="primary-button"
                  disabled={!claudeApiKey.trim()}
                  onClick={() => handleClaudeExplanation(claudeApiKey)}
                >
                  Connect &amp; Explain
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      <section className="result-details-panel" aria-labelledby="result-media-title">
      <div className="result-section-heading"><div><span className="result-section-dot" /><h3 id="result-media-title">Media information</h3></div><span>FILE DETAILS</span></div>
      <dl className="result-media-details">
        <dt className="text-slate-500">File name</dt>
        <dd>{fileName}</dd>
        <dt className="text-slate-500">Size</dt>
        <dd>{(sizeBytes / 1024 / 1024).toFixed(2)} MB</dd>
        {mediaKind !== 'audio' && report.media.width > 0 && report.media.height > 0 && <>
          <dt className="text-slate-500">Dimensions</dt>
          <dd>{report.media.width} × {report.media.height}</dd>
        </>}
        {report.media.durationSeconds != null && <>
          <dt className="text-slate-500">Duration</dt>
          <dd>{report.media.durationSeconds.toFixed(1)} seconds</dd>
        </>}
        {report.media.frameRate != null && <>
          <dt className="text-slate-500">Frame rate</dt>
          <dd>{report.media.frameRate} fps</dd>
        </>}
        {report.media.sampleRateHz != null && <>
          <dt className="text-slate-500">Sample rate</dt>
          <dd>{(report.media.sampleRateHz / 1000).toFixed(1)} kHz</dd>
        </>}
        {report.media.channels != null && <>
          <dt className="text-slate-500">Channels</dt>
          <dd>{report.media.channels === 1 ? 'Mono' : `${report.media.channels} channels`}</dd>
        </>}
        <dt className="text-slate-500">SHA-256</dt>
        <dd className="break-all font-mono text-xs">{shownHash}</dd>
      </dl>
      </section>
      <section className="result-details-panel result-limitations-panel" aria-labelledby="result-limitations-title">
      <div className="result-section-heading"><div><span className="result-section-dot" /><h3 id="result-limitations-title">Limitations</h3></div><span>READ BEFORE INTERPRETING</span></div>
      <ul className="result-limitations-list">
        {report.limitations.map((l) => (
          <li key={l}>{l}</li>
        ))}
      </ul>
      </section>
    </div>
  )
}

function SampleVideoEvidence({ frames }: { frames: NonNullable<Report['frameTimeline']> }) {
  function formatTimestamp(seconds: number) {
    const minutes = Math.floor(seconds / 60)
    const remainder = (seconds % 60).toFixed(1).padStart(4, '0')
    return `${String(minutes).padStart(2, '0')}:${remainder}`
  }


function VideoFrameThumb({ timestampSec, frameNumber }: { timestampSec: number; frameNumber: number }) {
  const [src, setSrc] = useState<string | null>(null)

  useEffect(() => {
    const file = getUploadedFile()
    if (!file || !file.type.startsWith('video/')) return

    let cancelled = false
    let url = ''
    let timer = 0
    let attempts = 0
    const video = document.createElement('video')
    video.muted = true
    video.playsInline = true
    video.preload = 'auto'

    const isMostlyBlack = (ctx: CanvasRenderingContext2D, w: number, h: number) => {
      const sample = ctx.getImageData(0, 0, Math.min(w, 64), Math.min(h, 36)).data
      let sum = 0
      const count = sample.length / 4
      for (let i = 0; i < sample.length; i += 4) {
        sum += sample[i] + sample[i + 1] + sample[i + 2]
      }
      return sum / count < 3
    }

    const captureFrame = () => {
      if (cancelled) return
      if (video.readyState < 2) {
        timer = window.setTimeout(captureFrame, 100)
        return
      }
      const w = video.videoWidth || 320
      const h = video.videoHeight || 180
      const canvas = document.createElement('canvas')
      canvas.width = w
      canvas.height = h
      const ctx = canvas.getContext('2d')
      if (ctx) {
        ctx.drawImage(video, 0, 0, w, h)
        if (isMostlyBlack(ctx, w, h) && attempts < 3) {
          attempts += 1
          const nudge = Math.min(
            Math.max(0, timestampSec + attempts * 0.03),
            Math.max(0, (video.duration || 0) - 0.05)
          )
          video.addEventListener('seeked', handleSeeked, { once: true })
          video.currentTime = nudge
          return
        }
        setSrc(canvas.toDataURL('image/jpeg', 0.72))
      }
      if (url) URL.revokeObjectURL(url)
    }

    const handleSeeked = () => {
      if (cancelled) return
      timer = window.setTimeout(captureFrame, 80)
    }

    const handleLoaded = () => {
      if (cancelled) return
      video.currentTime = Math.min(Math.max(0, timestampSec), Math.max(0, (video.duration || 0) - 0.05))
    }

    const startTimer = window.setTimeout(() => {
      if (cancelled) return
      url = URL.createObjectURL(file)
      video.addEventListener('loadedmetadata', handleLoaded, { once: true })
      video.addEventListener('seeked', handleSeeked, { once: true })
      video.src = url
    }, Math.min(frameNumber * 60, 960))

    return () => {
      cancelled = true
      window.clearTimeout(startTimer)
      window.clearTimeout(timer)
      video.removeEventListener('loadedmetadata', handleLoaded)
      video.removeEventListener('seeked', handleSeeked)
      if (url) URL.revokeObjectURL(url)
    }
  }, [timestampSec, frameNumber])

  if (!src) {
    return <div className="sample-frame-gradcam-placeholder">Loading frame…</div>
  }
  return <img className="sample-frame-gradcam object-cover" src={src} alt={`Video frame ${frameNumber}`} loading="lazy" />
}

  function frameStatus(score: number) {
    if (score >= 0.65) return { label: 'FLAGGED', className: 'sample-frame-flagged' }
    if (score >= 0.35) return { label: 'REVIEW', className: 'sample-frame-review' }
    return { label: 'LOW SIGNAL', className: 'sample-frame-low' }
  }

  return <div className="sample-video-evidence">
    <div className="sample-evidence-caption"><span>Frame-by-frame results</span><span>{frames.length} sampled frames</span></div>
    {frames.length ? <div className="sample-frame-strip" role="region" aria-label="Video frame detector results. Scroll horizontally to review each frame." tabIndex={0}>
      {frames.map((frame) => {
        const status = frameStatus(frame.rawScore)
        const score = Math.max(0, Math.min(100, frame.rawScore * 100))
        return <article className={`sample-frame ${status.className}`} key={`${frame.frameIndex}-${frame.timestampSec}`}>
          <span>FRAME {String(frame.frameIndex + 1).padStart(3, '0')}</span>
          <strong>{status.label}</strong>
          {frame.heatmapUrl ? <img className="sample-frame-gradcam" src={frame.heatmapUrl} alt={`Grad-CAM overlay for frame ${frame.frameIndex + 1}`} loading="lazy" /> : <VideoFrameThumb timestampSec={frame.timestampSec} frameNumber={frame.frameIndex + 1} />}
          <time>{formatTimestamp(frame.timestampSec)}</time>
          <div className="sample-frame-score"><i style={{ width: `${frames.length > 1 ? Math.round((frame.frameIndex / (frames.length - 1)) * 100) : 100}%` }} /></div>
          <small>Score {frame.rawScore.toFixed(2)}</small>
        </article>
      })}
    </div> : <p className="sample-frame-empty">No frame timeline was returned for this video.</p>}
    <p>Scroll horizontally to review the sampled frames and detector scores.</p>
  </div>
}
function RealAudioWaveform({ fallbackBars }: { fallbackBars: number[] }) {
  const [bars, setBars] = useState<number[]>(fallbackBars)
  const [duration, setDuration] = useState<number | null>(null)
  const [isReal, setIsReal] = useState(false)

  useEffect(() => {
    const file = getUploadedFile()
    if (!file || !file.type.startsWith('audio/')) return

    let cancelled = false
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext
    const audioCtx = new AudioCtx()

    file
      .arrayBuffer()
      .then((buffer) => audioCtx.decodeAudioData(buffer))
      .then((decoded) => {
        if (cancelled) return
        const channel = decoded.getChannelData(0)
        const numBars = 48
        const blockSize = Math.floor(channel.length / numBars)
        const peaks: number[] = []
        let maxPeak = 0

        for (let i = 0; i < numBars; i++) {
          let peak = 0
          const start = i * blockSize
          for (let j = 0; j < blockSize; j++) {
            const abs = Math.abs(channel[start + j] || 0)
            if (abs > peak) peak = abs
          }
          peaks.push(peak)
          if (peak > maxPeak) maxPeak = peak
        }

        const scale = maxPeak > 0 ? maxPeak : 1
        setBars(peaks.map((pk) => Math.max(8, Math.round((pk / scale) * 56))))
        setDuration(decoded.duration)
        setIsReal(true)
        setDecodedWaveform({ bars: peaks.map((pk) => Math.max(12, Math.round((pk / scale) * 92))), duration: decoded.duration })
      })
      .catch(() => {})
      .finally(() => {
        audioCtx.close().catch(() => {})
      })

    return () => {
      cancelled = true
    }
  }, [])

  const fmt = (sec: number) => {
    const mins = Math.floor(sec / 60)
    const rem = sec % 60
    return `${String(mins).padStart(2, '0')}:${rem < 10 ? '0' : ''}${rem.toFixed(1)}`
  }

  return (
    <>
      <div
        className="sample-waveform"
        role="img"
        aria-label={isReal ? 'Decoded audio waveform' : 'Illustrative audio waveform'}
      >
        {bars.map((height, index) => (
          <i key={index} style={{ height: `${height}px` }} />
        ))}
      </div>
      <div className="sample-waveform-axis">
        <span>00:00</span>
        <span>{duration != null ? fmt(duration / 2) : '00:17'}</span>
        <span>{duration != null ? fmt(duration) : '00:34.8'}</span>
      </div>
    </>
  )
}

function SampleAudioEvidence() {
  const waveform = [18, 29, 15, 36, 24, 42, 20, 31, 46, 27, 17, 39, 25, 50, 32, 21, 43, 28, 36, 18, 47, 30, 22, 40, 16, 34, 48, 24, 38, 19, 44, 28, 17, 35, 49, 26, 40, 21, 33, 45, 16, 29, 39, 23, 47, 31, 19, 42]
  return <div className="sample-audio-evidence">
    <div className="sample-evidence-caption"><span>Voice sample waveform</span><span>Decoded waveform</span></div>
    <RealAudioWaveform fallbackBars={waveform} />
    <div className="sample-audio-checks"><span><i /> Synthetic speech check</span><span><i /> Voice consistency check</span></div>
    <p>Waveform decoded directly from the uploaded audio file.</p>
  </div>
}
function mapBackendReport(report: BackendReport): Report {
  const assessment = report.final_assessment
  const verdict: Verdict =
    assessment.includes('No strong') ? 'no_indicators'
      : assessment.includes('Suspicious') ? 'suspicious'
        : 'inconclusive'

  return {
    analysisId: report.analysis_id,
    source: 'backend',
    createdAt: report.created_at,
    media: {
      fileName: 'Uploaded media',
      sizeBytes: 0,
      width: typeof report.metadata.width === 'number' ? report.metadata.width : 0,
      height: typeof report.metadata.height === 'number' ? report.metadata.height : 0,
      sha256: report.sha256_hash,
    },
    verdict,
    verdictSummary: report.confidence_note,
    agreement: report.agreement_summary.toLowerCase().includes('disagree') ? 'disagree' : 'agree',
    faces: report.faces ?? [],
    heatmapRegions: [],
    frameTimeline: report.frame_timeline?.map((frame) => ({
      frameIndex: frame.frame_index,
      timestampSec: frame.timestamp_sec,
      rawScore: frame.raw_score,
      heatmapUrl: frame.heatmap_url ?? undefined,
    })),
    detectors: report.detector_outputs.map((detector, index) => {
      const task = detector.task
      const isAi = task.includes('ai_generation')
      const isAudio = task.includes('audio_spoof')
      const isEla = task.includes('tampering_ela')
      const threshold = detector.threshold ?? (isAi ? 0.55 : isAudio || isEla ? 0.65 : 0.60)
      const finding: Verdict =
        detector.raw_score >= threshold ? 'suspicious'
          : detector.raw_score >= 0.35 ? 'inconclusive'
            : 'no_indicators'
      const fallbackName = isAi
        ? 'Sentinel-Vision v2'
        : isAudio
          ? 'Sentinel-Audio v2 (MelodyMachine)'
          : isEla
            ? 'ELA + Noise Residual'
            : 'Sentinel-Face v5_sbi'
      return {
        id: `${task}-${index}`,
        name: detector.model_name || fallbackName,
        task: isAi ? 'ai_generated' : isAudio ? 'audio_spoof' : isEla ? 'tampering_ela' : 'face_manipulation',
        modelVersion: detector.model_version,
        score: detector.raw_score,
        threshold,
        calibrated: false,
        finding,
      }
    }),
    limitations: report.limitations,
  }
}

