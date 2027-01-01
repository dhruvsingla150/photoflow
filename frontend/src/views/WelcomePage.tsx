import { useMemo, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import {
  Aperture,
  ArrowRight,
  Folder,
  FolderOpen,
  Images,
  Lock,
  Moon,
  ScanFace,
  ShieldCheck,
  Sparkles,
  Sun,
  Wand2,
} from 'lucide-react'
import { api } from '../lib/api'
import { useLibraries, useSystem } from '../lib/context'
import { useTheme } from '../lib/theme'
import { useToast } from '../lib/toast'
import { formatNumber, relativeTime } from '../lib/format'
import { FolderPicker } from '../components/FolderPicker'
import { cx } from '../components/ui'

export function WelcomePage() {
  const librariesQuery = useLibraries()
  const systemQuery = useSystem()
  const { resolved, toggle } = useTheme()
  const toast = useToast()
  const queryClient = useQueryClient()
  const navigate = useNavigate()

  const libraries = librariesQuery.data?.libraries ?? []
  const system = systemQuery.data
  const [rootPath, setRootPath] = useState('')
  const [name, setName] = useState('')
  const [nameTouched, setNameTouched] = useState(false)
  const [outputDir, setOutputDir] = useState('')
  const [keepExistingDest, setKeepExistingDest] = useState(true)
  const [mode, setMode] = useState<'past' | 'fast' | 'thorough'>('past')
  const [analyze, setAnalyze] = useState(true)
  const [pickerOpen, setPickerOpen] = useState(false)
  const [pickerTarget, setPickerTarget] = useState<'root' | 'output'>('root')
  const [advanced, setAdvanced] = useState(false)

  const suggestedName = useMemo(() => {
    const clean = rootPath.replace(/\/+$/, '')
    return clean.split('/').filter(Boolean).pop() || 'My photos'
  }, [rootPath])

  const create = useMutation({
    mutationFn: () =>
      api.post<{ library: { id: number }; job: { id: number } | null }>('/api/libraries', {
        name: name.trim() || suggestedName,
        root_path: rootPath.trim(),
        output_dir: outputDir.trim() || null,
        analyze,
        settings: {
          analysis_mode: mode,
          organize_strict_mapped: Boolean(outputDir.trim() && keepExistingDest),
        },
      }),
    onSuccess: (data) => {
      queryClient.invalidateQueries({ queryKey: ['libraries'] })
      queryClient.invalidateQueries({ queryKey: ['system'] })
      toast.success('Library added', analyze ? 'Analysis is starting in the background.' : 'You can analyze it whenever you are ready.')
      navigate(`/l/${data.library.id}`)
    },
    onError: (error) => toast.error('Could not add library', (error as Error).message),
  })

  const openPicker = (target: 'root' | 'output') => {
    setPickerTarget(target)
    setPickerOpen(true)
  }

  return (
    <div className="welcome">
      <div className="welcome__glow welcome__glow--one" />
      <div className="welcome__glow welcome__glow--two" />

      <header className="welcome__top">
        <div className="welcome__brand">
          <span className="brand-mark"><Aperture size={22} strokeWidth={1.8} /></span>
          <span className="brand-word">PhotoFlow</span>
          <span className="welcome__badge">Private by design</span>
        </div>
        <div className="welcome__top-actions">
          {libraries.length ? (
            <Link className="btn btn--ghost btn--small" to={`/l/${libraries[0].id}`}>
              Open {libraries[0].name} <ArrowRight size={14} />
            </Link>
          ) : null}
          <button className="icon-btn" onClick={toggle} aria-label="Toggle theme">
            {resolved === 'dark' ? <Sun size={18} /> : <Moon size={18} />}
          </button>
        </div>
      </header>

      <main className="welcome__grid">
        <section className="welcome__hero">
          <div className="eyebrow"><span className="pulse-dot" /> Local · GPU accelerated</div>
          <h1>
            Every photo in your library, organized effortlessly.
          </h1>
          <p className="welcome__lede">
            PhotoFlow learns the faces you love, understands every scene, and routes
            thousands of photos into folders you control — completely private on this machine.
          </p>

          <div className="welcome-orbit-preview" aria-hidden="true">
            <div className="welcome-orbit__ring welcome-orbit__ring--outer">
              <span className="welcome-orbit__node welcome-orbit__node--a"><ScanFace size={14} /></span>
              <span className="welcome-orbit__node welcome-orbit__node--b"><Sparkles size={14} /></span>
            </div>
            <div className="welcome-orbit__ring welcome-orbit__ring--inner">
              <span className="welcome-orbit__node welcome-orbit__node--c"><Folder size={13} /></span>
            </div>
            <div className="welcome-orbit__core">
              <Aperture size={22} />
            </div>
            <svg className="welcome-orbit__streams" viewBox="0 0 240 110" preserveAspectRatio="none">
              <path d="M 10,55 C 95,55 130,18 230,18" className="welcome-orbit__path" />
              <path d="M 10,55 C 95,55 130,55 230,55" className="welcome-orbit__path" />
              <path d="M 10,55 C 95,55 130,92 230,92" className="welcome-orbit__path" />
              <circle r="3" className="welcome-orbit__bead welcome-orbit__bead--1">
                <animateMotion dur="2.6s" repeatCount="indefinite" path="M 10,55 C 95,55 130,18 230,18" />
              </circle>
              <circle r="3" className="welcome-orbit__bead welcome-orbit__bead--2">
                <animateMotion dur="2.6s" begin="0.8s" repeatCount="indefinite" path="M 10,55 C 95,55 130,55 230,55" />
              </circle>
              <circle r="3" className="welcome-orbit__bead welcome-orbit__bead--3">
                <animateMotion dur="2.6s" begin="1.6s" repeatCount="indefinite" path="M 10,55 C 95,55 130,92 230,92" />
              </circle>
            </svg>
            <div className="welcome-orbit__flows">
              <span className="welcome-orbit__dest"><i></i>People</span>
              <span className="welcome-orbit__dest"><i></i>Moments</span>
              <span className="welcome-orbit__dest"><i></i>Folders</span>
            </div>
          </div>

          <div className="welcome__features">
            <div>
              <span><ScanFace size={19} /></span>
              <strong>Faces that learn</strong>
              <p>Teach it once with a few photos. It recognises you, your people and your circles.</p>
            </div>
            <div>
              <span><Wand2 size={19} /></span>
              <strong>Moments, not tags</strong>
              <p>Beaches, menus, sunsets, street corners — found by meaning, not filenames.</p>
            </div>
            <div>
              <span><Folder size={19} /></span>
              <strong>Folders your way</strong>
              <p>Build your own rules and combinations, then move files with one-click undo.</p>
            </div>
            <div>
              <span><Lock size={19} /></span>
              <strong>Quietly private</strong>
              <p>Everything runs on your graphics card, in your home, on your terms.</p>
            </div>
          </div>

          {libraries.length ? (
            <div className="welcome__libraries">
              <div className="section-mini-head">
                <h2>Your libraries</h2>
                <span>{libraries.length} connected</span>
              </div>
              <div className="welcome__library-list">
                {libraries.map((library, index) => (
                  <Link to={`/l/${library.id}`} className="library-tile" key={library.id}>
                    <span className={cx('library-tile__swatch', `swatch-${index % 4}`)}>
                      <Images size={20} />
                    </span>
                    <span className="library-tile__copy">
                      <strong>{library.name}</strong>
                      <span>{formatNumber(library.photos)} photos · {formatNumber(library.people)} people</span>
                      <em>{library.last_analyzed_at ? `Analyzed ${relativeTime(library.last_analyzed_at)}` : 'Not analyzed yet'}</em>
                    </span>
                    <ArrowRight size={17} className="library-tile__arrow" />
                  </Link>
                ))}
              </div>
            </div>
          ) : null}
        </section>

        <section className="welcome__panel">
          <div className="welcome__panel-head">
            <span className="step-pill">First step</span>
            <h2>Add your photo library</h2>
            <p>Point PhotoFlow at a folder. It scans subfolders, skips videos and leaves every original untouched until you ask it to move something.</p>
          </div>

          <div className="welcome__form">
            <label className="field">
              <span className="field__label">Photo folder</span>
              <div className="input-with-button">
                <input
                  value={rootPath}
                  placeholder="/home/you/Pictures"
                  onChange={(event) => {
                    setRootPath(event.target.value)
                    if (!nameTouched) setName(event.target.value.replace(/\/+$/, '').split('/').filter(Boolean).pop() || '')
                  }}
                  spellCheck={false}
                />
                <button className="btn btn--soft btn--small" onClick={() => openPicker('root')}>
                  <FolderOpen size={15} /> Browse
                </button>
              </div>
              <span className="field__hint">Read-only until you choose to organize. HEIC, JPG, PNG and more.</span>
            </label>

            <label className="field">
              <span className="field__label">Library name</span>
              <input
                value={name}
                placeholder={suggestedName}
                onChange={(event) => {
                  setName(event.target.value)
                  setNameTouched(true)
                }}
              />
            </label>

            <div className="field">
              <span className="field__label">How thoroughly should we look?</span>
            <div className="mode-cards">
              <button
                type="button"
                aria-pressed={mode === 'past'}
                className={cx('mode-card', mode === 'past' && 'is-active')}
                onClick={() => setMode('past')}
              >
                <span className="mode-card__title">Past mode <em>fast &amp; simple</em></span>
                <span>Single-pass face detection &amp; people matching like the original Thailand/WhatsApp scripts. Skips SigLIP &amp; YOLO.</span>
              </button>
              <button
                type="button"
                aria-pressed={mode === 'fast'}
                className={cx('mode-card', mode === 'fast' && 'is-active')}
                onClick={() => setMode('fast')}
              >
                <span className="mode-card__title">Quick full pass</span>
                <span>Faster face pass plus moments &amp; duplicate grouping.</span>
              </button>
              <button
                type="button"
                aria-pressed={mode === 'thorough'}
                className={cx('mode-card', mode === 'thorough' && 'is-active')}
                onClick={() => setMode('thorough')}
              >
                <span className="mode-card__title">Thorough</span>
                <span>Multi-pass face detection, YOLO bodies, SigLIP moments &amp; duplicates.</span>
              </button>
            </div>
            </div>

            <div className="welcome__output">
              <div>
                <span className="field__label">Sorted photos go to</span>
                <p>{outputDir || `${rootPath || 'Your folder'}/PhotoFlow Sorted`}</p>
              </div>
              <button type="button" aria-expanded={advanced} className="btn btn--ghost btn--small" onClick={() => setAdvanced((value) => !value)}>
                {advanced ? 'Hide' : 'Change'}
              </button>
            </div>

            {advanced ? (
              <div className="welcome__advanced">
                <label className="field">
                  <span className="field__label">Custom output folder</span>
                  <div className="input-with-button">
                    <input
                      value={outputDir}
                      placeholder="Leave empty for PhotoFlow Sorted inside the library"
                      onChange={(event) => setOutputDir(event.target.value)}
                      spellCheck={false}
                    />
                    <button className="btn btn--soft btn--small" onClick={() => openPicker('output')}>Browse</button>
                  </div>
                </label>
                {outputDir.trim() ? (
                  <label className="check-row" style={{ marginTop: 8 }}>
                    <input
                      type="checkbox"
                      checked={keepExistingDest}
                      onChange={(event) => setKeepExistingDest(event.target.checked)}
                    />
                    <span>
                      <strong>Destination already has folders (Strict mode)</strong>
                      <em>Skips PhotoFlow default folders so you can map photos directly into your existing folders here.</em>
                    </span>
                  </label>
                ) : null}
                <p className="field__hint">Moves are journaled. You can undo any organize run from the Folders page.</p>
              </div>
            ) : null}

            <label className="check-row">
              <input type="checkbox" checked={analyze} onChange={(event) => setAnalyze(event.target.checked)} />
              <span>
                <strong>Start analysis right away</strong>
                <em>
                  {mode === 'past'
                    ? 'Quickly discovers photos, detects faces, clusters unknown people, and matches people (skips SigLIP & YOLO).'
                    : 'Faces, moments, duplicates and suggested people. Runs in the background.'}
                </em>
              </span>
            </label>

            <button
              className="btn btn--primary btn--wide btn--tall"
              disabled={!rootPath.trim() || create.isPending}
              onClick={() => create.mutate()}
            >
              {create.isPending ? 'Opening folder…' : 'Add library'}
              <ArrowRight size={17} />
            </button>

            <p className="welcome__privacy">
              <ShieldCheck size={14} /> Your photos never leave this computer. No accounts, no cloud, no telemetry.
            </p>
          </div>

          <div className="welcome__models">
            <span className={cx('model-chip', system?.models.face.ready && 'is-ready')}>
              <ScanFace size={13} /> Face engine {system?.models.face.ready ? 'ready' : 'checking'}
            </span>
            <span className={cx('model-chip', mode !== 'past' && system?.models.clip.ready && 'is-ready')}>
              <Sparkles size={13} /> SigLIP {mode === 'past' ? 'skipped in Past' : system?.models.clip.ready ? 'ready' : 'checking'}
            </span>
            <span className={cx('model-chip', mode !== 'past' && system?.models.bodies.ready && 'is-ready')}>
              <Images size={13} /> YOLO {mode === 'past' ? 'skipped in Past' : system?.models.bodies.ready ? 'ready' : 'checking'}
            </span>
          </div>
        </section>
      </main>

      <footer className="welcome__foot">
        <span>PhotoFlow v{system?.version ?? '1.0.0'}</span>
        <span>{system?.gpu ? `${system.gpu.name} · ${Math.round(system.gpu.memory_total_mb / 1024)} GB VRAM` : 'Local engine'}</span>
        <span>{system?.disk ? `${(system.disk.free / 1024 ** 3).toFixed(1)} GB free` : ''}</span>
      </footer>

      <FolderPicker
        open={pickerOpen}
        onClose={() => setPickerOpen(false)}
        initialPath={pickerTarget === 'root' ? rootPath : (outputDir || undefined)}
        title={pickerTarget === 'root' ? 'Choose your photo folder' : 'Choose an output folder'}
        description={pickerTarget === 'root'
          ? 'PhotoFlow scans this folder and everything inside it.'
          : 'Sorted photos and duplicate cleanups will be moved here.'}
        onSelect={(path, folderName) => {
          if (pickerTarget === 'root') {
            setRootPath(path)
            if (!nameTouched) setName(folderName)
          } else {
            setOutputDir(path)
          }
        }}
      />
    </div>
  )
}
