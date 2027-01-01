import { useRef, useState } from 'react'
import { Link, NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom'
import {
  Aperture,
  CopyCheck,
  FolderTree,
  Images,
  LayoutDashboard,
  Menu,
  Moon,
  Plus,
  SlidersHorizontal,
  Sparkles,
  Sun,
  UsersRound,
  X,
} from 'lucide-react'
import { useLibraries, useLibrary, useSystem } from '../lib/context'
import { useTheme } from '../lib/theme'
import { useBodyScrollLock, useFocusTrap } from '../lib/useFocusTrap'
import { cx } from './ui'
import { JobDock } from './JobDock'

const navItems = [
  { to: '', label: 'Overview', icon: LayoutDashboard, end: true },
  { to: 'photos', label: 'Photos', icon: Images },
  { to: 'people', label: 'People', icon: UsersRound },
  { to: 'categories', label: 'Moments', icon: Sparkles },
  { to: 'cleanup', label: 'Cleanup', icon: CopyCheck },
  { to: 'organize', label: 'Folders', icon: FolderTree },
]

export function AppShell() {
  const { library, stats, libraryId } = useLibrary()
  const librariesQuery = useLibraries()
  const systemQuery = useSystem()
  const { resolved, toggle } = useTheme()
  const navigate = useNavigate()
  const location = useLocation()
  const [menuOpen, setMenuOpen] = useState(false)
  const drawerRef = useRef<HTMLElement>(null)
  useBodyScrollLock(menuOpen)
  useFocusTrap(menuOpen, drawerRef, () => setMenuOpen(false))

  const libraries = librariesQuery.data?.libraries ?? []
  const system = systemQuery.data
  const routeSegment = (location.pathname.split(`/l/${libraryId}/`)[1] || 'overview').split('/')[0]

  const switchLibrary = (id: number) => {
    const suffix = location.pathname.split(`/l/${libraryId}`)[1] || ''
    navigate(`/l/${id}${suffix}`)
    setMenuOpen(false)
  }

  return (
    <div className="shell">
      <header className="topbar">
        <div className="topbar__inner">
          <div className="topbar__left">
            <button
              className="icon-btn topbar__menu-btn"
              onClick={() => setMenuOpen(true)}
              aria-label="Open menu"
            >
              <Menu size={20} />
            </button>

            <Link to={`/l/${libraryId}`} className="brand-link" aria-label="PhotoFlow home">
              <span className="brand-mark"><Aperture size={19} strokeWidth={1.9} /></span>
              <span className="brand-word">PhotoFlow</span>
            </Link>

            <div className="topbar__divider" />

            <div className="library-pill" title={library.root_path}>
              <select
                value={libraryId}
                aria-label="Switch library"
                onChange={(event) => switchLibrary(Number(event.target.value))}
              >
                {libraries.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.name} ({item.photos.toLocaleString()})
                  </option>
                ))}
              </select>
              <button
                className="library-pill__add"
                onClick={() => navigate('/welcome')}
                title="Add another library folder"
                aria-label="New library"
              >
                <Plus size={14} />
                <span className="library-pill__add-label">New</span>
              </button>
            </div>
          </div>

          <nav className="topbar__nav" aria-label="Primary navigation">
            {navItems.map((item) => (
              <NavLink
                key={item.to}
                to={item.to ? `/l/${libraryId}/${item.to}` : `/l/${libraryId}`}
                end={item.end}
                className={({ isActive }) => cx('topnav-item', isActive && 'is-active')}
              >
                <item.icon size={16} strokeWidth={1.9} />
                <span>{item.label}</span>
                {item.to === 'people' && stats.review_faces > 0 ? <em>{stats.review_faces}</em> : null}
                {item.to === 'cleanup' && stats.duplicate_photos > 0 ? <em>{stats.duplicate_photos}</em> : null}
              </NavLink>
            ))}
          </nav>

          <div className="topbar__right">
            {library.settings.analysis_mode === 'past' ? (
              <span className="badge badge--blue" title="Past mode: fast face-only pipeline (no SigLIP or YOLO)">
                Past mode
              </span>
            ) : null}
            {system?.face_engine?.cuda_active === false ? (
              <div
                className="gpu-chip"
                style={{ borderColor: 'color-mix(in srgb, var(--amber) 45%, var(--line))', color: 'var(--amber)' }}
                title={`Face engine running on ${system.face_engine.provider ?? 'CPU'}${system.gpu ? ` (${system.gpu.name} CUDA unavailable)` : ''}`}
              >
                <span className="pulse-dot" style={{ background: 'var(--amber)' }} />
                <span>CPU mode</span>
              </div>
            ) : system?.gpu ? (
              <div
                className="gpu-chip"
                title={`${system.gpu.name}${system.face_engine?.cuda_active ? ` · ${system.face_engine.provider} active` : ' · Local & private'}`}
              >
                <span className="pulse-dot" />
                <span>{system.face_engine?.cuda_active ? 'GPU · CUDA' : 'GPU ready'}</span>
              </div>
            ) : null}

            <NavLink
              to={`/l/${libraryId}/settings`}
              className={({ isActive }) => cx('icon-btn topbar__icon-link', isActive && 'is-active')}
              aria-label="Settings"
              title="Settings"
            >
              <SlidersHorizontal size={18} />
            </NavLink>

            <button
              className="icon-btn topbar__theme-btn"
              onClick={toggle}
              aria-label={`Switch to ${resolved === 'dark' ? 'light' : 'dark'} theme`}
              title={resolved === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
            >
              {resolved === 'dark' ? <Sun size={18} /> : <Moon size={18} />}
            </button>
          </div>
        </div>
      </header>

      {menuOpen ? <div className="drawer-scrim" onClick={() => setMenuOpen(false)} /> : null}
      <aside
        ref={drawerRef}
        className={cx('mobile-drawer', menuOpen && 'is-open')}
        role={menuOpen ? 'dialog' : undefined}
        aria-modal={menuOpen ? 'true' : undefined}
        aria-label="Mobile menu"
        aria-hidden={!menuOpen}
        inert={!menuOpen ? true : undefined}
        tabIndex={-1}
      >
        <div className="mobile-drawer__head">
          <div className="brand-link">
            <span className="brand-mark"><Aperture size={19} strokeWidth={1.9} /></span>
            <span className="brand-word">PhotoFlow</span>
          </div>
          <button className="icon-btn" onClick={() => setMenuOpen(false)} aria-label="Close menu">
            <X size={18} />
          </button>
        </div>

        <div className="mobile-drawer__library">
          <span className="mobile-drawer__label">Current library</span>
          <select
            value={libraryId}
            aria-label="Switch library mobile"
            onChange={(event) => switchLibrary(Number(event.target.value))}
          >
            {libraries.map((item) => (
              <option key={item.id} value={item.id}>{item.name}</option>
            ))}
          </select>
          <span className="mobile-drawer__path" title={library.root_path}>{library.root_path}</span>
        </div>

        <nav className="mobile-drawer__nav">
          {[...navItems, { to: 'settings', label: 'Settings', icon: SlidersHorizontal, end: false }].map((item) => (
            <NavLink
              key={item.to}
              to={item.to ? `/l/${libraryId}/${item.to}` : `/l/${libraryId}`}
              end={item.end}
              className={({ isActive }) => cx('drawer-item', isActive && 'is-active')}
              onClick={() => setMenuOpen(false)}
            >
              <item.icon size={18} strokeWidth={1.9} />
              <span>{item.label}</span>
              {item.to === 'people' && stats.review_faces > 0 ? <em>{stats.review_faces}</em> : null}
              {item.to === 'cleanup' && stats.duplicate_photos > 0 ? <em>{stats.duplicate_photos}</em> : null}
            </NavLink>
          ))}
        </nav>

        <div className="mobile-drawer__foot">
          <button className="btn btn--soft btn--small btn--wide" onClick={() => { setMenuOpen(false); navigate('/welcome') }}>
            <Plus size={15} /> Add another library
          </button>
          <div className="mobile-drawer__meta">
            <span className="pulse-dot" />
            <span>{system?.gpu?.name ?? 'Private local engine'}</span>
          </div>
        </div>
      </aside>

      <main className="content" key={routeSegment}>
        <Outlet />
      </main>
      <JobDock />
    </div>
  )
}
