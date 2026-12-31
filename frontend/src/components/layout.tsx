import { useState } from 'react'
import { NavLink, Outlet, useLocation } from 'react-router-dom'

export default function Layout() {
  const location = useLocation()
  const [mobileNavOpen, setMobileNavOpen] = useState(false)
  const titles: Record<string, string> = {
    '/': 'Dashboard',
    '/image': 'Analyze image',
    '/video': 'Analyze video',
    '/audio': 'Analyze audio',
    '/reports': 'Reports',
    '/models': 'Models',
    '/blog': 'Blogs',
  }
  const title = titles[location.pathname]
  const navigation = [
    { label: 'Dashboard', to: '/', icon: 'dashboard' },
    { label: 'Analyze image', to: '/image', icon: 'image' },
    { label: 'Analyze video', to: '/video', icon: 'video' },
    { label: 'Analyze audio', to: '/audio', icon: 'audio' },
    { label: 'Reports', to: '/reports', icon: 'reports' },
    { label: 'Models', to: '/models', icon: 'models' },
    { label: 'Blogs', to: '/blog', icon: 'blog' },
  ]

  return (
    <div className="app-shell black-purple-bg">
      <aside className="sidebar" aria-label="Main navigation">
        <NavLink to="/" className="brand" aria-label="Sentinel home">
          <span className="brand-mark"><span /></span>
          <span className="brand-copy"><strong>Sentinel</strong><small>MEDIA FORENSICS</small></span>
        </NavLink>
        <p className="nav-caption">WORKSPACE</p>
        <button
          className="mobile-nav-toggle"
          type="button"
          aria-expanded={mobileNavOpen}
          aria-controls="primary-navigation"
          onClick={() => setMobileNavOpen((open) => !open)}
        >
          <span aria-hidden="true">{mobileNavOpen ? '×' : '☰'}</span>
          <span>{mobileNavOpen ? 'Close menu' : 'Menu'}</span>
        </button>
        <nav id="primary-navigation" className={`nav-list ${mobileNavOpen ? 'nav-list-open' : ''}`}>
          {navigation.map((item) => <NavLink
            key={item.to}
            to={item.to}
            end={item.to === '/'}
            className={({ isActive }) => `nav-item ${isActive || (item.to === '/reports' && location.pathname.startsWith('/results/')) ? 'nav-item-active' : ''}`}
            onClick={() => setMobileNavOpen(false)}
          >
            <NavGlyph name={item.icon} />
            <span>{item.label}</span>
            {item.to === '/reports' && <i className="nav-item-indicator" aria-hidden="true" />}
          </NavLink>)}
        </nav>
        <div className="sidebar-status"><span className="status-dot" /><div><strong>System operational</strong><small>All detectors online</small></div></div>
      </aside>
      <section className="workspace">
        <header className="topbar">
          <div className="topbar-welcome">
            <p className="eyebrow">FORENSIC WORKSPACE</p>
            <h1>{title || 'Analysis Results'}</h1>
          </div>
          <span className="secure-badge">Secure session</span>
        </header>
        <main className="content">
          <Outlet />
        </main>
      </section>
    </div>
  )
}

function NavGlyph({ name }: { name: string }) {
  const paths: Record<string, string> = {
    dashboard: 'M3 3h7v7H3z M14 3h7v4h-7z M14 10h7v11h-7z M3 14h7v7H3z',
    image: 'M4 4h16v16H4z M4 15l4-4 4 4 3-3 5 5 M15.5 8.5h.01',
    video: 'M4 6h12v12H4z M16 10l4-3v10l-4-3z',
    audio: 'M4 10v4 M8 6v12 M12 3v18 M16 7v10 M20 10v4',
    reports: 'M6 3h9l4 4v14H6z M14 3v5h5 M9 12h7 M9 16h7',
    models: 'M12 3l8 4v10l-8 4-8-4V7z M4 7l8 4 8-4 M12 11v10',
    blog: 'M5 4h14v16H5z M8 8h8 M8 12h8 M8 16h5',
  }
  return <svg className="nav-glyph" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={paths[name] ?? paths.dashboard} /></svg>
}
