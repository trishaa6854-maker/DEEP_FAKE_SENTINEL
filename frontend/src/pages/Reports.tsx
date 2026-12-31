import { getDecodedWaveform } from '../lib/uploadStore'
import { useEffect, useMemo, useState } from 'react'
import type { BackendReport } from '../lib/api'
import './Reports.css'

interface RecordSummary {
  id: string
  status: string
  media_type: string
  sha256_hash: string
  created_at: string
  report_json?: BackendReport | null
}

type ReportTab = 'overview' | 'evidence'

const verdictTone = (assessment: string) => {
  if (assessment.toLowerCase().includes('suspicious')) {
    return {
      label: 'Suspicious indicators',
      color: 'text-[#e5a8b0]',
      dot: 'bg-[#e5a8b0]',
      border: 'border-[#283c4d]',
      panel: 'bg-[#2b343b]',
    }
  }
  if (assessment.toLowerCase().includes('inconclusive')) {
    return {
      label: 'Inconclusive',
      color: 'text-[#d9c0a0]',
      dot: 'bg-[#d9c0a0]',
      border: 'border-[#131c24]',
      panel: 'bg-[#232b31]',
    }
  }
  return {
    label: 'No strong indicators',
    color: 'text-[#edf3f8]',
    dot: 'bg-[#31526d]',
    border: 'border-[#213444]',
    panel: 'bg-[#313e49]',
  }
}

function formatDate(value: string) {
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return value
  return new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' }).format(date)
}

function Icon({
  name,
  className = 'h-4 w-4',
}: {
  name: 'search' | 'file' | 'download' | 'minus' | 'plus' | 'clock' | 'check'
  className?: string
}) {
  const common = {
    className,
    fill: 'none',
    stroke: 'currentColor',
    strokeWidth: 1.7,
    strokeLinecap: 'round' as const,
    strokeLinejoin: 'round' as const,
    viewBox: '0 0 24 24',
    'aria-hidden': true as const,
  }
  if (name === 'search') return <svg {...common}><circle cx="10.8" cy="10.8" r="6.8" /><path d="m16 16 4.4 4.4" /></svg>
  if (name === 'file') return <svg {...common}><path d="M13 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V10z" /><path d="M13 3v7h7M8 15h8M8 18h5" /></svg>
  if (name === 'download') return <svg {...common}><path d="M12 3v12m0 0 4-4m-4 4-4-4" /><path d="M5 17v3h14v-3" /></svg>
  if (name === 'minus') return <svg {...common}><path d="M5 12h14" /></svg>
  if (name === 'plus') return <svg {...common}><path d="M12 5v14m-7-7h14" /></svg>
  if (name === 'clock') return <svg {...common}><circle cx="12" cy="12" r="9" /><path d="M12 7v5l3 2" /></svg>
  return <svg {...common}><path d="m5 12 4 4L19 6" /></svg>
}

const REPORT_FALLBACK_BARS = [
  32, 55, 42, 68, 28, 76, 48, 60, 35, 82, 50, 64, 30, 72,
  44, 58, 36, 80, 46, 62, 34, 70, 52, 66, 38, 74, 42, 56,
]

function ReportAudioWaveform() {
  const cached = getDecodedWaveform()
  const bars = cached?.bars ?? REPORT_FALLBACK_BARS
  const duration = cached?.duration ?? null
  const isReal = Boolean(cached)

  const fmt = (sec: number) => {
    const mins = Math.floor(sec / 60)
    const rem = sec % 60
    return `${String(mins).padStart(2, '0')}:${rem < 10 ? '0' : ''}${rem.toFixed(1)}`
  }

  return (
    <div className="rounded-xl border border-[#beaae633] bg-[#151220] p-4">
      <div className="mb-3 flex items-center justify-between text-xs">
        <span className="font-semibold text-[#f2effa]">Voice sample waveform</span>
        <span className="text-[#aebdcb]">{isReal ? 'Decoded waveform' : 'Illustrative only'}</span>
      </div>
      <div className="flex h-16 items-center justify-between gap-1 rounded-lg border border-white/10 bg-[#0d0b15] px-4">
        {bars.map((h, i) => (
          <span
            key={i}
            className="w-[3px] rounded-full bg-gradient-to-b from-[#d8b4fe] to-[#8060c5]"
            style={{ height: `${h}%`, opacity: 0.85 }}
          />
        ))}
      </div>
      <div className="mt-2 flex items-center justify-between text-[10px] font-mono text-[#aebdcb]">
        <span>00:00</span>
        <span>{duration != null ? fmt(duration / 2) : ''}</span>
        <span>{duration != null ? fmt(duration) : 'Active non-silent chunks'}</span>
      </div>
      <div className="mt-3 flex flex-wrap gap-4 text-[11px] text-[#d6d0e6]">
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-full bg-[#b9a0ff]" />
          Synthetic speech check
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-full bg-[#d8b4fe]" />
          Voice consistency check
        </span>
      </div>
    </div>
  )
}

export default function Reports() {
  const [reports, setReports] = useState<RecordSummary[]>([])
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [activeReport, setActiveReport] = useState<BackendReport | null>(null)
  const [query, setQuery] = useState('')
  const [tab, setTab] = useState<ReportTab>('overview')
  const [zoom, setZoom] = useState(100)
  const [loadingList, setLoadingList] = useState(true)
  const [loadingReport, setLoadingReport] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    fetch('/api/v1/reports')
      .then(async (response) => {
        if (!response.ok) throw new Error(`Request failed (${response.status})`)
        return response.json()
      })
      .then((data: { reports: RecordSummary[] }) => {
        if (cancelled) return
        const complete = data.reports.filter((report) => report.status === 'completed' && report.report_json)
        setReports(data.reports)
        if (complete.length) setSelectedId(complete[0].id)
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Could not load reports.')
      })
      .finally(() => {
        if (!cancelled) setLoadingList(false)
      })
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    if (!selectedId) {
      setActiveReport(null)
      return
    }
    let cancelled = false
    setLoadingReport(true)
    setError(null)
    fetch(`/api/v1/reports/${selectedId}`)
      .then(async (response) => {
        if (!response.ok) throw new Error(`Could not open report (${response.status})`)
        return response.json() as Promise<BackendReport>
      })
      .then((report) => {
        if (!cancelled) setActiveReport(report)
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Could not open report.')
      })
      .finally(() => {
        if (!cancelled) setLoadingReport(false)
      })
    return () => {
      cancelled = true
    }
  }, [selectedId])

  const filteredReports = useMemo(() => {
    const term = query.trim().toLowerCase()
    if (!term) return reports
    return reports.filter((report) => `${report.id} ${report.media_type} ${report.status}`.toLowerCase().includes(term))
  }, [query, reports])

  const completedCount = reports.filter((report) => report.status === 'completed').length
  const tone = activeReport ? verdictTone(activeReport.final_assessment) : null

  return (
    <div className="report-workspace text-[#edf3f8]">
      <div className="page-heading flex-wrap gap-4">
        <div>
          <p className="section-kicker">Sentinel / Archive</p>
          <h2>Analysis reports</h2>
          <p className="mt-1.5 text-sm text-[#aebdcb]">Review findings and prepare a clean report for export.</p>
        </div>
        <div className="flex items-center gap-3">
          <div className="hidden rounded-[9px] border border-[#1c262e] bg-[#2e383f] px-4 py-2 sm:block">
            <p className="text-[10px] font-bold uppercase tracking-[0.12em] text-[#aebdcb]">Completed</p>
            <p className="mt-0.5 text-sm font-semibold text-[#edf3f8]">
              {completedCount.toString().padStart(2, '0')} <span className="font-normal text-[#aebdcb]">/ archive</span>
            </p>
          </div>
          <button
            type="button"
            disabled={!activeReport || loadingReport}
            onClick={() => window.print()}
            className="primary-button inline-flex items-center gap-2"
          >
            <Icon name="download" /> Export PDF
          </button>
        </div>
      </div>

      <div className="grid overflow-hidden rounded-[14px] border border-[#1c262e] bg-[#2e383f] lg:grid-cols-[300px_minmax(0,1fr)]">
        <aside className="flex flex-col border-b border-[#1c262e] bg-[#353c43] lg:border-b-0 lg:border-r">
          <div className="border-b border-[#1c262e] p-4">
            <div className="mb-3 flex items-center justify-between">
              <p className="text-[10px] font-bold uppercase tracking-[0.13em] text-[#aebdcb]">Your reports</p>
              <span className="rounded border border-[#1c262e] bg-[#2e383f] px-2 py-0.5 font-mono text-[10px] text-[#aebdcb]">
                {reports.length}
              </span>
            </div>
            <label className="flex items-center gap-2.5 rounded-[8px] border border-[#1c262e] bg-[#3d444a] px-3 py-2 text-[#aebdcb] focus-within:border-[#375c7a]">
              <Icon name="search" className="h-4 w-4 shrink-0" />
              <input
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                placeholder="Search by ID or media..."
                className="w-full bg-transparent text-xs text-[#edf3f8] outline-none placeholder:text-[#aebdcb]"
              />
            </label>
          </div>

          <div className="max-h-[38vh] flex-1 overflow-y-auto p-3 lg:max-h-[calc(100vh-280px)]">
            {loadingList && (
              <div className="space-y-2 p-1">
                {[1, 2, 3].map((item) => (
                  <div key={item} className="h-[74px] animate-pulse rounded-[9px] bg-[#29343e]" />
                ))}
              </div>
            )}

            {!loadingList &&
              filteredReports.map((report) => {
                const isSelected = selectedId === report.id
                const assessment = report.report_json?.final_assessment
                const itemTone = assessment ? verdictTone(assessment) : null
                return (
                  <button
                    key={report.id}
                    onClick={() => setSelectedId(report.id)}
                    className={`mb-1.5 w-full rounded-[9px] border p-3 text-left transition ${
                      isSelected
                        ? 'border-[#1d2c38] bg-[#313e49]'
                        : 'border-transparent hover:border-[#1c262e] hover:bg-[#29343e]'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-3">
                      <div className="flex min-w-0 items-center gap-2.5">
                        <span
                          className={`grid h-9 w-9 shrink-0 place-items-center rounded-[8px] border ${
                            isSelected
                              ? 'border-[#1f2e3a] bg-[#313f4a] text-[#edf3f8]'
                              : 'border-[#1c262e] bg-[#2e383f] text-[#aebdcb]'
                          }`}
                        >
                          <Icon name="file" />
                        </span>
                        <div className="min-w-0">
                          <p className="truncate font-mono text-[11px] text-[#edf3f8]">{report.id}</p>
                          <p className="mt-1 truncate text-[10px] uppercase tracking-wider text-[#aebdcb]">
                            {report.media_type}
                          </p>
                        </div>
                      </div>
                      <span
                        className={`mt-1 h-2 w-2 shrink-0 rounded-full ${
                          report.status === 'completed' ? itemTone?.dot ?? 'bg-[#31526d]' : 'bg-[#0d151c]'
                        }`}
                      />
                    </div>
                    <div className="mt-2.5 flex items-center justify-between text-[10px] text-[#aebdcb]">
                      <span>{formatDate(report.created_at)}</span>
                      <span className={report.status === 'completed' ? itemTone?.color ?? 'text-[#aebdcb]' : 'text-[#aebdcb]'}>
                        {assessment ? itemTone?.label : report.status}
                      </span>
                    </div>
                  </button>
                )
              })}

            {!loadingList && filteredReports.length === 0 && (
              <div className="px-4 py-12 text-center">
                <span className="mx-auto grid h-11 w-11 place-items-center rounded-[10px] border border-[#1f2e3a] bg-[#313f4a] text-[#edf3f8]">
                  <Icon name="file" className="h-5 w-5" />
                </span>
                <p className="mt-4 text-sm font-medium text-[#aebdcb]">
                  {query ? 'No matching reports' : 'Nothing in the archive yet'}
                </p>
                <p className="mx-auto mt-1 max-w-[200px] text-xs leading-5 text-[#aebdcb]">
                  {query ? 'Try another ID or media type.' : 'Completed analyses will appear here, ready to review and export.'}
                </p>
              </div>
            )}
          </div>

          <div className="hidden border-t border-[#1c262e] p-3.5 lg:block">
            <div className="flex items-center gap-2 text-[10px] text-[#aebdcb]">
              <Icon name="check" className="h-3.5 w-3.5 text-[#aebdcb]" /> Reports stored locally in this workspace
            </div>
          </div>
        </aside>

        <main className="min-w-0 bg-[radial-gradient(ellipse_at_50%_0%,rgba(131,184,145,0.06),transparent_50%)] px-4 py-6 sm:px-7 lg:px-9">
          <div className="mx-auto max-w-[820px]">
            <div className="mb-5 flex flex-wrap items-center justify-between gap-4">
              <div className="flex items-center gap-1 rounded-[9px] border border-[#1c262e] bg-[#353c43] p-1">
                <button
                  onClick={() => setTab('overview')}
                  className={`rounded-[7px] px-3.5 py-1.5 text-xs font-semibold transition ${
                    tab === 'overview'
                      ? 'border border-[#1d2c38] bg-[#313e49] text-[#aebdcb]'
                      : 'text-[#aebdcb] hover:text-[#edf3f8]'
                  }`}
                >
                  Overview
                </button>
                <button
                  onClick={() => setTab('evidence')}
                  className={`rounded-[7px] px-3.5 py-1.5 text-xs font-semibold transition ${
                    tab === 'evidence'
                      ? 'border border-[#1d2c38] bg-[#313e49] text-[#aebdcb]'
                      : 'text-[#aebdcb] hover:text-[#edf3f8]'
                  }`}
                >
                  Evidence & notes
                </button>
              </div>

              <div className="flex items-center gap-1 rounded-[9px] border border-[#1c262e] bg-[#353c43] p-1">
                <button
                  aria-label="Zoom out"
                  onClick={() => setZoom((value) => Math.max(85, value - 5))}
                  className="grid h-7 w-7 place-items-center rounded-[6px] text-[#aebdcb] hover:bg-[#29343e] hover:text-[#edf3f8]"
                >
                  <Icon name="minus" className="h-3.5 w-3.5" />
                </button>
                <span className="w-10 text-center font-mono text-[10px] text-[#aebdcb]">{zoom}%</span>
                <button
                  aria-label="Zoom in"
                  onClick={() => setZoom((value) => Math.min(110, value + 5))}
                  className="grid h-7 w-7 place-items-center rounded-[6px] text-[#aebdcb] hover:bg-[#29343e] hover:text-[#edf3f8]"
                >
                  <Icon name="plus" className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>

            {error && (
              <div className="message-error mb-4" role="alert">
                {error}
              </div>
            )}

            {loadingReport && (
              <div className="mx-auto max-w-[720px] animate-pulse rounded-[14px] border border-[#1c262e] bg-[#353c43] p-8">
                <div className="h-4 w-28 rounded bg-[#2a343c]" />
                <div className="mt-8 h-10 w-2/3 rounded bg-[#2a343c]" />
                <div className="mt-3 h-4 w-1/2 rounded bg-[#29343e]" />
                <div className="mt-12 h-32 rounded-xl bg-[#29343e]" />
              </div>
            )}

            {!loadingReport && !activeReport && (
              <div className="mx-auto flex min-h-[480px] max-w-[720px] flex-col items-center justify-center rounded-[14px] border border-dashed border-[#273947] bg-[#353c43]/70 px-8 text-center">
                <div className="grid h-14 w-14 place-items-center rounded-[12px] border border-[#1f2e3a] bg-[#313f4a] text-[#edf3f8]">
                  <Icon name="file" className="h-6 w-6" />
                </div>
                <p className="mt-5 text-base font-semibold text-[#edf3f8]">Your report preview</p>
                <p className="mt-2 max-w-sm text-xs leading-6 text-[#aebdcb]">
                  Choose a completed analysis from the archive to inspect its findings and prepare a PDF.
                </p>
                {!reports.length && !loadingList && (
                  <p className="mt-4 rounded-[8px] border border-[#1c262e] bg-[#2e383f] px-3 py-2 text-[11px] text-[#aebdcb]">
                    Run an image or video analysis to create your first report.
                  </p>
                )}
              </div>
            )}

            {!loadingReport && activeReport && tone && (
              <article
                className="pdf-preview mx-auto max-w-[720px] overflow-hidden rounded-[14px] border border-[#273947] bg-[#353c43] shadow-[0_24px_70px_rgba(0,0,0,0.35)]"
                style={{ zoom: `${zoom}%` }}
              >
                <div className="pdf-document px-6 py-7 sm:px-10 sm:py-9">
                  <div className="flex items-center justify-between border-b border-[#1c262e] pb-5">
                    <div className="flex items-center gap-3">
                      <span className="grid h-9 w-9 place-items-center rounded-[10px] bg-[#1e3344]">
                        <span className="h-3 w-3 rotate-45 rounded-[2px] border-[1.8px] border-white" />
                      </span>
                      <div>
                        <p className="text-xs font-bold tracking-[0.12em] text-[#edf3f8]">DEEPFAKE SENTINEL</p>
                        <p className="mt-0.5 text-[9px] font-semibold uppercase tracking-[0.18em] text-[#aebdcb]">
                          Media forensics
                        </p>
                      </div>
                    </div>
                    <div className="text-right">
                      <p className="text-[9px] uppercase tracking-[0.16em] text-[#aebdcb]">Analysis record</p>
                      <p className="mt-1 font-mono text-[10px] text-[#aebdcb]">{activeReport.analysis_id.slice(0, 12)}</p>
                    </div>
                  </div>

                  <div className="mt-7 flex flex-wrap items-end justify-between gap-4">
                    <div>
                      <p className="text-[10px] font-bold uppercase tracking-[0.18em] text-[#aebdcb]">Forensic report</p>
                      <h1 className="mt-1.5 text-2xl font-semibold tracking-tight text-[#edf3f8] sm:text-3xl">
                        Media analysis
                      </h1>
                      <p className="mt-2 flex items-center gap-1.5 text-xs text-[#aebdcb]">
                        <Icon name="clock" className="h-3.5 w-3.5" /> Generated {formatDate(activeReport.created_at)}
                      </p>
                    </div>
                    <span className="rounded-[7px] border border-[#1c262e] bg-[#2e383f] px-3 py-1.5 font-mono text-[10px] text-[#aebdcb]">
                      {activeReport.media_type.toUpperCase()}
                    </span>
                  </div>

                  <section className={`mt-6 rounded-[11px] border ${tone.border} ${tone.panel} p-5 sm:p-6`}>
                    <div className="flex flex-wrap items-center justify-between gap-3">
                      <p className="text-[9px] font-bold uppercase tracking-[0.18em] text-[#aebdcb]">Final assessment</p>
                      <span
                        className={`inline-flex items-center gap-2 rounded-full border ${tone.border} bg-[#3d444a]/40 px-2.5 py-1 text-[10px] font-medium ${tone.color}`}
                      >
                        <span className={`h-1.5 w-1.5 rounded-full ${tone.dot}`} />
                        {tone.label}
                      </span>
                    </div>
                    <h2 className={`mt-3.5 text-xl font-semibold tracking-tight ${tone.color}`}>
                      {activeReport.final_assessment}
                    </h2>
                    <p className="mt-2 max-w-2xl text-xs leading-6 text-[#aebdcb]">{activeReport.confidence_note}</p>
                  </section>

                  {tab === 'overview' ? (
                    <>
                      <section className="mt-8">
                        <div className="mb-3.5 flex items-end justify-between">
                          <div>
                            <p className="text-[9px] font-bold uppercase tracking-[0.16em] text-[#aebdcb]">
                              Signal breakdown
                            </p>
                            <h3 className="mt-1 text-sm font-semibold text-[#edf3f8]">Detector findings</h3>
                          </div>
                          <span className="text-[10px] text-[#aebdcb]">Raw model scores · 0 to 1</span>
                        </div>
                        <div className="overflow-hidden rounded-[10px] border border-[#1c262e] bg-[#2e383f]">
                          {activeReport.detector_outputs.map((detector, index) => (
                            <div
                              key={`${detector.task}-${detector.model_name}`}
                              className={`report-detector-row grid grid-cols-[minmax(0,1fr)_160px_52px] items-center gap-4 px-4 py-3 ${
                                index ? 'border-t border-[#1c262e]' : ''
                              }`}
                            >
                              <div className="min-w-0">
                                <p className="truncate text-xs font-semibold text-[#edf3f8]">{detector.model_name}</p>
                                <p className="mt-1 truncate text-[10px] text-[#aebdcb]">
                                  {detector.task.replaceAll('_', ' ')} <span className="px-1 text-[#aebdcb]">/</span>{' '}
                                  {detector.model_version}
                                </p>
                              </div>
                              <div className="col-span-2 h-1.5 overflow-hidden rounded-full bg-[#313f4a] sm:col-span-1">
                                <div
                                  className="h-full rounded-full bg-gradient-to-r from-[#49385f] to-[#b99cff]"
                                  style={{ width: `${Math.max(2, detector.raw_score * 100)}%` }}
                                />
                              </div>
                              <span className="font-mono text-xs text-[#aebdcb]">{detector.raw_score.toFixed(3)}</span>
                            </div>
                          ))}
                          {!activeReport.detector_outputs.length && (
                            <p className="p-4 text-xs text-[#aebdcb]">No detector output recorded.</p>
                          )}
                        </div>

                      </section>

                      {activeReport.media_type?.toLowerCase().includes('audio') && (
                        <section className="mt-6">
                          <div className="mb-3 flex items-baseline justify-between gap-4">
                            <div>
                              <p className="text-[10px] font-semibold uppercase tracking-[0.2em] text-[#b9a0ff]">
                                Audio Evidence
                              </p>
                              <h2 className="mt-1 text-lg font-semibold text-[#f2effa]">
                                Audio authenticity evidence
                              </h2>
                            </div>
                          </div>
                          <ReportAudioWaveform />
                        </section>
                      )}

                      {activeReport.media_type?.toLowerCase().includes('audio') && (
                        <section className="mt-6">
                          <div className="mb-3">
                            <p className="text-[10px] font-semibold uppercase tracking-[0.2em] text-[#b9a0ff]">
                              Methodology & Record
                            </p>
                            <h2 className="mt-1 text-lg font-semibold text-[#f2effa]">
                              Audio analysis summary
                            </h2>
                          </div>
                          <div className="grid grid-cols-3 gap-3">
                            <div className="rounded-xl border border-[#beaae633] bg-[#151220] p-3.5">
                              <p className="text-[10px] font-semibold uppercase tracking-[0.14em] text-[#b9a0ff]">
                                01 · Segmentation
                              </p>
                              <p className="mt-1.5 text-[11px] leading-relaxed text-[#d6d0e6]">
                                Audio is split into active non-silent chunks to ignore pauses and background silence.
                              </p>
                            </div>
                            <div className="rounded-xl border border-[#beaae633] bg-[#151220] p-3.5">
                              <p className="text-[10px] font-semibold uppercase tracking-[0.14em] text-[#b9a0ff]">
                                02 · Aggregation
                              </p>
                              <p className="mt-1.5 text-[11px] leading-relaxed text-[#d6d0e6]">
                                Chunk scores are combined using the median spoofing score to reduce single-spike noise.
                              </p>
                            </div>
                            <div className="rounded-xl border border-[#beaae633] bg-[#151220] p-3.5">
                              <p className="text-[10px] font-semibold uppercase tracking-[0.14em] text-[#b9a0ff]">
                                03 · Interpretation
                              </p>
                              <p className="mt-1.5 text-[11px] leading-relaxed text-[#d6d0e6]">
                                Automated results are a starting point. Heavy compression or codecs can affect accuracy.
                              </p>
                            </div>
                          </div>
                          <div className="mt-3 grid grid-cols-2 gap-px overflow-hidden rounded-xl border border-[#beaae633] bg-[#beaae633] text-[11px]">
                            <div className="bg-[#151220] px-3.5 py-2.5">
                              <p className="text-[9px] font-semibold uppercase tracking-[0.14em] text-[#aebdcb]">Media Type</p>
                              <p className="mt-0.5 font-mono text-[#f2effa]">{activeReport.media_type.toUpperCase()}</p>
                            </div>
                            <div className="bg-[#151220] px-3.5 py-2.5">
                              <p className="text-[9px] font-semibold uppercase tracking-[0.14em] text-[#aebdcb]">Record ID</p>
                              <p className="mt-0.5 truncate font-mono text-[#f2effa]">{activeReport.id}</p>
                            </div>
                          </div>
                        </section>
                      )}

{activeReport.heatmap_url ? (

<section className="mt-8">
                          <div className="mb-3">
                            <p className="text-[9px] font-bold uppercase tracking-[0.16em] text-[#aebdcb]">
                              Spatial attribution
                            </p>
                            <h3 className="mt-1 text-sm font-semibold text-[#edf3f8]">Combined Grad-CAM overlay</h3>
                          </div>
                          <div className="overflow-hidden rounded-[10px] border border-[#1c262e] bg-[#3d444a] p-3">
                            <img
                              src={activeReport.heatmap_url}
                              alt="Combined Grad-CAM attribution heatmap"
                              className="mx-auto max-h-64 rounded-lg object-contain"
                            />
                          </div>
                        </section>
                      ) : null}

                      {activeReport.frame_timeline?.length ? (
                        <section className="mt-8">
                          <div className="mb-3">
                            <p className="text-[9px] font-bold uppercase tracking-[0.16em] text-[#aebdcb]">Video samples</p>
                            <h3 className="mt-1 text-sm font-semibold text-[#edf3f8]">Frame signal trace</h3>
                          </div>
                          <div className="flex h-24 items-end gap-1 rounded-[10px] border border-[#1c262e] bg-[#3d444a] px-3 pb-3 pt-5">
                            {activeReport.frame_timeline.map((point) => (
                              <div
                                key={point.frame_index}
                                title={`Frame ${point.frame_index} · ${point.raw_score.toFixed(3)}`}
                                className="group relative flex-1 rounded-t-sm bg-gradient-to-t from-[#49385f] to-[#b99cff] transition hover:brightness-110"
                                style={{ height: `${Math.max(8, point.raw_score * 100)}%` }}
                              />
                            ))}
                          </div>
                          <div className="mt-2 flex justify-between text-[9px] text-[#aebdcb]">
                            <span>{activeReport.frame_timeline.length} sampled frames</span>
                            <span>Raw anomaly score</span>
                          </div>
                        </section>
                      ) : null}
                    </>
                  ) : (
                    <>
                      <section className="mt-8">
                        <p className="text-[9px] font-bold uppercase tracking-[0.16em] text-[#aebdcb]">Evidence record</p>
                        <h3 className="mt-1 text-sm font-semibold text-[#edf3f8]">Media and integrity</h3>
                        <div className="mt-3.5 grid gap-px overflow-hidden rounded-[10px] border border-[#1c262e] bg-[#1c262e] sm:grid-cols-2">
                          <Meta label="Media type" value={activeReport.media_type} />
                          <Meta label="Created at" value={formatDate(activeReport.created_at)} />
                          {Object.entries(activeReport.metadata).map(([key, value]) => (
                            <Meta key={key} label={key.replaceAll('_', ' ')} value={String(value)} />
                          ))}
                          <div className="col-span-full bg-[#2e383f] p-4">
                            <p className="text-[9px] uppercase tracking-[0.14em] text-[#aebdcb]">SHA-256 fingerprint</p>
                            <p className="mt-2 break-all font-mono text-[10px] leading-5 text-[#aebdcb]">
                              {activeReport.sha256_hash}
                            </p>
                          </div>
                        </div>
                      </section>

                      <section className="mt-8">
                        <p className="text-[9px] font-bold uppercase tracking-[0.16em] text-[#aebdcb]">
                          Cross-signal summary
                        </p>
                        <h3 className="mt-1 text-sm font-semibold text-[#edf3f8]">Detector agreement</h3>
                        <p className="mt-3 rounded-[10px] border border-[#1c262e] bg-[#2e383f] p-4 text-xs leading-6 text-[#aebdcb]">
                          {activeReport.agreement_summary}
                        </p>
                      </section>

                      <section className="mt-8">
                        <p className="text-[9px] font-bold uppercase tracking-[0.16em] text-[#aebdcb]">Read with care</p>
                        <h3 className="mt-1 text-sm font-semibold text-[#edf3f8]">Interpretation notes</h3>
                        <ul className="mt-3 space-y-2">
                          {activeReport.limitations.map((limitation) => (
                            <li
                              key={limitation}
                              className="flex gap-2.5 rounded-[9px] border border-[#1c262e] bg-[#2e383f] p-3 text-[11px] leading-5 text-[#aebdcb]"
                            >
                              <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-[#375c7a]" />
                              {limitation}
                            </li>
                          ))}
                        </ul>
                      </section>
                    </>
                  )}

                  <div className="mt-9 flex flex-wrap items-center justify-between gap-3 border-t border-[#1c262e] pt-4 text-[9px] text-[#aebdcb]">
                    <span>
                      DEEPFAKE SENTINEL <span className="px-1.5 text-[#aebdcb]">/</span> RESEARCH REPORT
                    </span>
                    <span>Report ID {activeReport.analysis_id}</span>
                  </div>
                </div>

                <div className="flex items-center justify-between border-t border-[#1c262e] bg-[#3d444a] px-6 py-3 text-[10px] text-[#aebdcb] sm:px-10">
                  <span>Preview · {tab === 'overview' ? 'Overview' : 'Evidence & notes'}</span>
                  <span>Use Export PDF to save this view</span>
                </div>
              </article>
            )}
          </div>
        </main>
      </div>
    </div>
  )
}

function Meta({ label, value }: { label: string; value: string }) {
  return (
    <div className="bg-[#2e383f] p-4">
      <p className="text-[9px] uppercase tracking-[0.14em] text-[#aebdcb]">{label}</p>
      <p className="mt-2 break-words text-xs text-[#aebdcb]">{value}</p>
    </div>
  )
}
