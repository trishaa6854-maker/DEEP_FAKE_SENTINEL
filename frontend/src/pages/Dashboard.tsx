import { useState, useEffect, useRef } from 'react'
import { Link } from 'react-router-dom'

function ImageIcon() {
  return <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true"><rect x="3" y="4" width="18" height="16" rx="3"/><circle cx="8.5" cy="9" r="1.5"/><path d="m21 15-5-5L5 20"/></svg>
}

function VideoIcon() {
  return <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true"><rect x="3" y="5" width="14" height="14" rx="3"/><path d="m17 10 4-2v8l-4-2z"/></svg>
}

export default function Dashboard() {
  const [showGuide, setShowGuide] = useState(false)
  const guideRef = useRef<HTMLElement | null>(null)

  useEffect(() => {
    if (!showGuide) return
    const handleClickOutside = (event: MouseEvent) => {
      const target = event.target as HTMLElement | null
      if (!target) return
      // Ignore clicks inside the guide box or on the toggle button itself
      if (guideRef.current?.contains(target)) return
      if (target.closest('[aria-controls="analysis-guide"]')) return
      setShowGuide(false)
    }
    document.addEventListener('mousedown', handleClickOutside)
    return () => document.removeEventListener('mousedown', handleClickOutside)
  }, [showGuide])

  return (
    <div className="dashboard home-dashboard">
      <div className="dashboard-overview">
        <section className="welcome-hero">
        <div className="welcome-copy">
          <span className="welcome-label"><i /> MEDIA INTEGRITY WORKSPACE</span>
          <h2>See beyond<br />the surface.</h2>
          <p>Check images and videos for signs of manipulation. Review detector findings, inspect visual evidence, and keep a traceable report.</p>
          <button className="hero-guide-button" onClick={() => setShowGuide((shown) => !shown)} aria-expanded={showGuide} aria-controls="analysis-guide">
            {showGuide ? 'Close the quick guide' : 'Need a hand? View the quick guide'} <span aria-hidden="true">{showGuide ? '−' : '↗'}</span>
          </button>
        </div>
        <div className="welcome-art" aria-hidden="true">
          <div className="art-grid" />
          <div className="art-ring ring-one" /><div className="art-ring ring-two" />
          <div className="art-scan"><span /><i /></div>
          <span className="art-point point-one" /><span className="art-point point-two" />
          
        </div>
      </section>



        <section className="start-section">
        <div className="section-heading">
          <div><p className="section-kicker">Start here</p><h2>What would you like to check?</h2></div>
          <span className="item-count">Choose a format to begin</span>
        </div>
        <div className="analysis-grid">
          <Link to="/image" className="analysis-card analysis-card-blue home-action-card">
            <div className="card-icon"><ImageIcon /></div>
            <div className="home-action-copy"><p className="card-title">Analyze an image</p><p className="card-copy">JPG, PNG or WebP <span>·</span> Up to 10 MB</p></div>
          </Link>
          <Link to="/video" className="analysis-card analysis-card-blue home-action-card">
            <div className="card-icon"><VideoIcon /></div>
            <div className="home-action-copy"><p className="card-title">Analyze a video</p><p className="card-copy">MP4 or MOV <span>·</span> Up to 100 MB</p></div>
          </Link>
          <Link to="/audio" className="analysis-card home-action-card audio-action-card">
            <div className="card-icon"><AudioIcon /></div>
            <div className="home-action-copy"><p className="card-title">Analyze audio</p><p className="card-copy">Voice and authenticity checks</p></div>
          </Link>
          <Link to="/models" className="analysis-card home-action-card more-tools-card">
            <div className="card-icon"><MoreToolsIcon /></div>
            <div className="home-action-copy"><p className="card-title">More tools</p><p className="card-copy">Explore models and capabilities</p></div>
          </Link>
        </div>
        </section>
      </div>


      {showGuide && <section ref={guideRef} className="guide-panel" id="analysis-guide">
        <div className="guide-step"><span>01</span><div><strong>Choose media</strong><p>Select the format you want to inspect.</p></div></div>
        <div className="guide-step"><span>02</span><div><strong>Review findings</strong><p>Compare detector outputs and visual evidence.</p></div></div>
        <div className="guide-step"><span>03</span><div><strong>Save the report</strong><p>Keep a traceable record of the analysis.</p></div></div>
      </section>}
      <section className="workflow-section">
        <div className="workflow-heading"><div><p className="section-kicker">A clear process</p><h2>From upload to insight</h2></div><Link to="/models">Meet the detectors <span aria-hidden="true">→</span></Link></div>
        <div className="workflow-steps">
          <article className="workflow-step"><span className="workflow-number">01</span><StepGlyph step="upload" /><h3>Upload</h3><p>Choose an image, video, or audio file to inspect.</p></article>
          <article className="workflow-step"><span className="workflow-number">02</span><StepGlyph step="analyze" /><h3>Analyze</h3><p>Detectors check for different manipulation signals.</p></article>
          <article className="workflow-step"><span className="workflow-number">03</span><StepGlyph step="review" /><h3>Review</h3><p>Compare findings, evidence, and report limitations.</p></article>
        </div>
      </section>

      <section className="dashboard-footnote">
        <span className="footnote-icon" aria-hidden="true">i</span>
        <p><strong>Automated findings are a starting point.</strong> Detectors can be wrong. Review the evidence and limitations before making a decision.</p>
        <Link to="/reports">View reports <span aria-hidden="true">→</span></Link>
      </section>
    </div>
  )
}

function AudioIcon() {
  return <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" aria-hidden="true"><path d="M3 10v4M7 6v12M11 3v18M15 7v10M19 10v4M22 11v2" /></svg>
}



function StepGlyph({ step }: { step: 'upload' | 'analyze' | 'review' }) {
  const paths = {
    upload: <><path d="M12 15V4m0 0L8 8m4-4 4 4" /><path d="M5 14v5a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-5" /></>,
    analyze: <><circle cx="10.8" cy="10.8" r="6.8" /><path d="m16 16 4.2 4.2M8 11h5M10.5 8.5v5" /></>,
    review: <><path d="M6 3h9l4 4v14H6zM14 3v5h5" /><path d="m9 14 2 2 4-4" /></>,
  }
  return <span className="workflow-step-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{paths[step]}</svg></span>
}

function MoreToolsIcon() {
  return <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><rect x="3.5" y="3.5" width="7" height="7" rx="1.8" /><rect x="13.5" y="3.5" width="7" height="7" rx="1.8" /><rect x="3.5" y="13.5" width="7" height="7" rx="1.8" /><rect x="13.5" y="13.5" width="7" height="7" rx="1.8" /></svg>
}
