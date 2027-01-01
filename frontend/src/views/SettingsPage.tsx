import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  AlertTriangle,
  Check,
  ChevronDown,
  CopyCheck,
  Cpu,
  Database,
  Folder,
  FolderOpen,
  Monitor,
  Moon,
  RefreshCw,
  RotateCcw,
  Save,
  ScanFace,
  SlidersHorizontal,
  Sparkles,
  Square,
  Sun,
  Trash2,
} from 'lucide-react'
import { api } from '../lib/api'
import { useJob, useLibrary, useSystem } from '../lib/context'
import { useTheme } from '../lib/theme'
import { useToast } from '../lib/toast'
import type { Job, LibrarySettings, SubfolderEntry } from '../lib/types'
import { formatBytes, formatDateTime, kindLabel, stageLabel } from '../lib/format'
import { FolderPicker } from '../components/FolderPicker'
import { LibraryResetModal } from '../components/LibraryResetModal'
import {
  Badge,
  ConfirmDialog,
  Field,
  PageHeader,
  RangeField,
  Spinner,
  Toggle,
  cx,
} from '../components/ui'

const analysisModes: { value: string; label: string; blurb: string }[] = [
  { value: 'past', label: 'Past mode (faces only)', blurb: 'Fast Thailand/WhatsApp style: quick path discovery, batched faces, cluster & match people. No SigLIP, YOLO, or upfront thumbs.' },
  { value: 'exact_duplicates', label: 'Exact duplicates (Past mode)', blurb: 'Instant size-bucketed SHA-256 check for identical duplicate files without generating upfront thumbnails.' },
  { value: 'full', label: 'Full analysis', blurb: 'Scan new files, faces, people, bodies, SigLIP moments and duplicates.' },
  { value: 'scan', label: 'Scan for new photos', blurb: 'Only find new or changed files.' },
  { value: 'faces', label: 'Faces & rematch', blurb: 'Scan new photos, detect faces, cluster unknowns and re-match people.' },
  { value: 'semantics', label: 'Moments', blurb: 'Re-score semantic categories with SigLIP.' },
  { value: 'duplicates', label: 'Duplicates (full near + burst)', blurb: 'Scan new files, compute pHash & thumbs, and build exact, near and burst duplicate groups.' },
  { value: 'clusters', label: 'Cluster faces', blurb: 'Re-run DBSCAN on unassigned faces.' },
  { value: 'match', label: 'Rematch people', blurb: 'Apply reference photos and thresholds again.' },
  { value: 'tags', label: 'Retag moments', blurb: 'Re-assign photos to enabled categories.' },
]

function pct(value: number): string {
  return `${Math.round(value * 100)}%`
}

function decimal(value: number, digits = 2): string {
  return value.toFixed(digits)
}

export function SettingsPage() {
  const { libraryId, library, detail, stats } = useLibrary()
  const { job } = useJob()
  const systemQuery = useSystem()
  const { theme, setTheme } = useTheme()
  const queryClient = useQueryClient()
  const navigate = useNavigate()
  const toast = useToast()
  const [name, setName] = useState(library.name)
  const [rootPath, setRootPath] = useState(library.root_path)
  const [outputDir, setOutputDir] = useState(library.output_dir)
  const [form, setForm] = useState<LibrarySettings>({ ...library.settings })
  const [pickerTarget, setPickerTarget] = useState<'root' | 'output' | null>(null)
  const [deleteOpen, setDeleteOpen] = useState(false)
  const [resetModalOpen, setResetModalOpen] = useState(false)
  const [analysisMode, setAnalysisMode] = useState(
    library.settings.analysis_mode === 'past' ? 'past' : 'full',
  )
  const [advancedOpen, setAdvancedOpen] = useState(false)

  useEffect(() => {
    setName(library.name)
    setRootPath(library.root_path)
    setOutputDir(library.output_dir)
    setForm({ ...library.settings })
    setAnalysisMode(library.settings.analysis_mode === 'past' ? 'past' : 'full')
  }, [library.id, library.name, library.root_path, library.output_dir, library.settings])

  const subfoldersQuery = useQuery({
    queryKey: ['subfolders', libraryId, library.root_path],
    queryFn: () => api.get<{ root_path: string; subfolders: SubfolderEntry[] }>(`/api/libraries/${libraryId}/subfolders`),
  })

  const dirty =
    name !== library.name ||
    rootPath !== library.root_path ||
    outputDir !== library.output_dir ||
    JSON.stringify(form) !== JSON.stringify(library.settings)

  const update = <K extends keyof LibrarySettings>(key: K, value: LibrarySettings[K]) => {
    setForm((current) => ({ ...current, [key]: value }))
  }

  const save = useMutation({
    mutationFn: () =>
      api.patch(`/api/libraries/${libraryId}`, {
        name: name.trim(),
        root_path: rootPath !== library.root_path ? rootPath.trim() : undefined,
        output_dir: outputDir,
        settings: form,
      }),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['library', libraryId] })
      queryClient.invalidateQueries({ queryKey: ['libraries'] })
      queryClient.invalidateQueries({ queryKey: ['stats', libraryId] })
      queryClient.invalidateQueries({ queryKey: ['constellation', libraryId] })
      queryClient.invalidateQueries({ queryKey: ['photos', libraryId] })
      toast.success(
        'Settings saved',
        rootPath !== library.root_path
          ? 'Folder updated. Run analysis to scan the new photos.'
          : 'New analysis runs will use these values.',
      )
    },
    onError: (error) => toast.error('Could not save settings', (error as Error).message),
  })

  const analyze = useMutation({
    mutationFn: () =>
      api.post<{ job: Job; already_running: boolean }>(`/api/libraries/${libraryId}/analyze`, { mode: analysisMode }),
    onSuccess: (result) => {
      queryClient.invalidateQueries({ queryKey: ['active-job', libraryId] })
      queryClient.invalidateQueries({ queryKey: ['library', libraryId] })
      if (result.already_running) {
        toast.info('A job is already running', `${kindLabel(result.job.kind)} will finish first.`)
      } else {
        toast.info('Analysis queued', 'PhotoFlow will work in the background. Keep browsing.')
      }
    },
    onError: (error) => toast.error('Could not start analysis', (error as Error).message),
  })

  const stopJob = useMutation({
    mutationFn: (jobId: number) => api.post(`/api/jobs/${jobId}/cancel`),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['active-job', libraryId] })
      toast.info('Stopping job…', 'Waiting for the current step to finish.')
    },
    onError: (error) => toast.error('Could not stop job', (error as Error).message),
  })

  const remove = useMutation({
    mutationFn: () => api.delete(`/api/libraries/${libraryId}`),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['libraries'] })
      toast.success('Library removed', 'Your photo files were not touched.')
      navigate('/welcome')
    },
    onError: (error) => toast.error('Could not remove library', (error as Error).message),
  })

  const reset = () => {
    setName(library.name)
    setRootPath(library.root_path)
    setOutputDir(library.output_dir)
    setForm({ ...library.settings })
  }

  const selectedSubdirs = form.include_subdirs ?? []
  const toggleSubdir = (rel: string) => {
    const next = selectedSubdirs.includes(rel)
      ? selectedSubdirs.filter((s) => s !== rel)
      : [...selectedSubdirs, rel]
    update('include_subdirs', next)
  }

  const system = systemQuery.data
  const jobs = detail.jobs ?? []
  const diskPct = system ? Math.round((system.disk.used / system.disk.total) * 100) : 0

  return (
    <div className="settings-page">
      <PageHeader
        eyebrow={<><Cpu size={14} /> Preferences & local models</>}
        title="Library settings"
        description="Control folders, analysis speed, appearance, and recognition behavior — all stored locally on this machine."
        actions={
          <div className="settings-savebar">
            {dirty ? <span className="settings-savebar__dirty">Unsaved changes</span> : null}
            <button className="btn btn--ghost btn--small" onClick={reset} disabled={!dirty || save.isPending}>
              <RotateCcw size={14} /> Reset
            </button>
            <button className="btn btn--primary btn--small" onClick={() => save.mutate()} disabled={!dirty || save.isPending || !name.trim()}>
              {save.isPending ? <Spinner size={14} /> : <Save size={14} />}
              Save changes
            </button>
          </div>
        }
      />

      <div className="settings-layout">
        <div className="settings-main">
          <section className="settings-card">
            <div className="settings-card__head">
              <span className="settings-card__icon tone-clay"><Folder size={17} /></span>
              <div>
                <h2>Library</h2>
                <p>Where your photos live and where organized folders are written.</p>
              </div>
            </div>
            <div className="editor-split">
              <Field label="Library name">
                <input value={name} onChange={(event) => setName(event.target.value)} />
              </Field>
              <Field label="Photo limit per scan" hint="Cap how many photos are indexed (useful for trying a small batch first).">
                <select
                  value={form.max_photos ? String(form.max_photos) : ''}
                  onChange={(event) =>
                    update('max_photos', event.target.value ? Number(event.target.value) : null)
                  }
                >
                  <option value="">All photos (no limit)</option>
                  <option value="100">Up to 100 photos (quick test)</option>
                  <option value="300">Up to 300 photos</option>
                  <option value="500">Up to 500 photos</option>
                  <option value="1000">Up to 1,000 photos</option>
                </select>
              </Field>
            </div>
            <Field
              label="Source folder"
              hint={
                rootPath !== library.root_path
                  ? 'Saving a new source folder clears the old scan index safely without touching files on disk.'
                  : 'Switch folders anytime to analyze a different photo collection.'
              }
            >
              <div className="path-input">
                <input value={rootPath} onChange={(event) => setRootPath(event.target.value)} spellCheck={false} />
                <button className="btn btn--soft btn--small" onClick={() => setPickerTarget('root')}>
                  <FolderOpen size={14} /> Browse
                </button>
              </div>
            </Field>
            <Field label="Sorted output folder" hint="Destination folder where organized photos move. Can be inside your library or a separate folder that already has your albums.">
              <div className="path-input">
                <input value={outputDir} onChange={(event) => setOutputDir(event.target.value)} spellCheck={false} />
                <button className="btn btn--soft btn--small" onClick={() => setPickerTarget('output')}>
                  <Folder size={14} /> Browse
                </button>
              </div>
            </Field>

            {subfoldersQuery.data?.subfolders?.length && rootPath === library.root_path ? (
              <div className="settings-scope">
                <div className="settings-scope__head">
                  <div>
                    <strong>Subfolder filter</strong>
                    <span>
                      {selectedSubdirs.length
                        ? `Only scanning ${selectedSubdirs.length} selected folder${selectedSubdirs.length === 1 ? '' : 's'}`
                        : 'Scanning the entire source folder'}
                    </span>
                  </div>
                  {selectedSubdirs.length ? (
                    <button
                      type="button"
                      className="btn btn--ghost btn--tiny"
                      onClick={() => update('include_subdirs', [])}
                    >
                      Include all
                    </button>
                  ) : null}
                </div>
                <div className="settings-scope__chips">
                  {subfoldersQuery.data.subfolders.slice(0, 18).map((sub) => {
                    const checked = selectedSubdirs.includes(sub.rel_path)
                    return (
                      <button
                        key={sub.rel_path}
                        type="button"
                        className={cx('scope-chip', checked && 'is-active')}
                        aria-pressed={checked}
                        onClick={() => toggleSubdir(sub.rel_path)}
                      >
                        <Folder size={12} />
                        <span>{sub.name}</span>
                        <em>{sub.image_count.toLocaleString()}</em>
                      </button>
                    )
                  })}
                </div>
              </div>
            ) : null}

            <div className="settings-kpis">
              <span><strong>{library.status}</strong> status</span>
              <span><strong>{stats.photos.toLocaleString()}</strong> indexed</span>
              <span><strong>{stats.analyzed.toLocaleString()}</strong> analyzed</span>
              <span><strong>{formatDateTime(library.last_analyzed_at)}</strong> last analyzed</span>
            </div>
          </section>

          <section className="settings-card">
            <div className="settings-card__head">
              <span className="settings-card__icon tone-blue"><ScanFace size={17} /></span>
              <div>
                <h2>Smart sorting & privacy</h2>
                <p>Recommended defaults work accurately for most photo libraries.</p>
              </div>
            </div>
            <div className="settings-grid">
              <div className="settings-row">
                <Field label="Analysis speed" hint="Past mode runs simple face-only sorting like your Thailand/WhatsApp scripts (no SigLIP or YOLO).">
                  <select
                    value={form.analysis_mode}
                    onChange={(event) => update('analysis_mode', event.target.value as LibrarySettings['analysis_mode'])}
                  >
                    <option value="past">Past mode — fast faces &amp; people only</option>
                    <option value="fast">Fast — quicker faces + moments &amp; duplicates</option>
                    <option value="thorough">Thorough — multi-pass faces, YOLO &amp; SigLIP</option>
                  </select>
                </Field>
              </div>
              <div className="settings-row">
                <Toggle checked={form.organize_skip_duplicates} onChange={(value) => update('organize_skip_duplicates', value)} label="Hold duplicates back when organizing" description="Duplicate candidates are skipped unless you explicitly include them." />
              </div>
            </div>
            <Toggle checked={Boolean(form.organize_strict_mapped)} onChange={(value) => update('organize_strict_mapped', value)} label="Strict mapped folders only" description="Stop auto-creating Solo folders for new people — only sort photos that explicitly match a folder you mapped." />
            <Toggle checked={form.body_detection} onChange={(value) => update('body_detection', value)} label="Detect people from posture & clothes (YOLO)" description="Helps catch friends facing away from the camera in group shots." />
          </section>

          <section className="settings-card">
            <button
              type="button"
              className="settings-disclosure-trigger"
              onClick={() => setAdvancedOpen((open) => !open)}
              aria-expanded={advancedOpen}
            >
              <span className="settings-card__icon tone-purple"><SlidersHorizontal size={17} /></span>
              <div>
                <h2>Fine-tune AI recognition & thresholds</h2>
                <p>Adjust cosine thresholds, SigLIP margins, duplicate sensitivity, and JPEG thumbnail quality.</p>
              </div>
              <ChevronDown size={18} className={cx('settings-disclosure-chevron', advancedOpen && 'is-open')} />
            </button>

            {advancedOpen ? (
              <div className="settings-advanced-body">
                <div className="settings-subgroup">
                  <h3><ScanFace size={14} /> Face matching & clustering</h3>
                  <div className="settings-grid">
                    <RangeField label="Face detection confidence" value={form.det_thresh} min={0.3} max={0.9} step={0.01} onChange={(value) => update('det_thresh', value)} format={pct} hint="Minimum detector score for a face." />
                    <RangeField label="Auto-match threshold" value={form.match_threshold} min={0.2} max={0.7} step={0.01} onChange={(value) => update('match_threshold', value)} format={(value) => decimal(value)} hint="Cosine similarity needed to name a person automatically." />
                    <RangeField label="Match margin" value={form.match_margin} min={0} max={0.2} step={0.005} onChange={(value) => update('match_margin', value)} format={(value) => decimal(value, 3)} hint="How far ahead the best person must be from the runner-up." />
                    <RangeField label="High-confidence band" value={form.high_conf} min={0.3} max={0.8} step={0.01} onChange={(value) => update('high_conf', value)} format={(value) => decimal(value)} hint="Above this, matches are accepted without review." />
                    <RangeField label="Review band" value={form.review_band} min={0} max={0.2} step={0.005} onChange={(value) => update('review_band', value)} format={(value) => decimal(value, 3)} hint="Candidates within this range appear in Review faces." />
                    <RangeField label="Unknown face quality" value={form.unknown_face_min_quality} min={0} max={1} step={0.01} onChange={(value) => update('unknown_face_min_quality', value)} format={pct} hint="Only faces above this quality become cluster candidates." />
                    <RangeField label="Cluster distance" value={form.cluster_eps} min={0.25} max={0.8} step={0.01} onChange={(value) => update('cluster_eps', value)} format={(value) => decimal(value)} hint="DBSCAN eps. Larger groups nearby faces into the same cluster." />
                    <RangeField label="Cluster minimum size" value={form.cluster_min_samples} min={2} max={10} step={1} onChange={(value) => update('cluster_min_samples', value)} format={(value) => String(value)} hint="Faces needed before a new person is suggested." />
                    <RangeField label="Large-library face cap" value={form.cluster_max_faces} min={2000} max={20000} step={500} onChange={(value) => update('cluster_max_faces', value)} format={(value) => value.toLocaleString()} hint="Clusters a bounded sample on huge libraries, then assigns nearby faces. More faces cost more RAM and time." />
                  </div>
                </div>

                <div className="settings-subgroup">
                  <h3><Sparkles size={14} /> Moments & SigLIP</h3>
                  <div className="settings-grid">
                    <RangeField label="Moment threshold" value={form.semantic_threshold} min={0.02} max={0.4} step={0.005} onChange={(value) => update('semantic_threshold', value)} format={(value) => decimal(value, 3)} hint="Minimum prompt similarity for a moment tag." />
                    <RangeField label="Moment margin" value={form.semantic_margin} min={0} max={0.15} step={0.005} onChange={(value) => update('semantic_margin', value)} format={(value) => decimal(value, 3)} hint="Best prompt must beat the next by this margin." />
                  </div>
                </div>

                <div className="settings-subgroup">
                  <h3><CopyCheck size={14} /> Duplicates & thumbnails</h3>
                  <div className="settings-grid">
                    <RangeField label="Near-duplicate Hamming distance" value={form.duplicate_hamming} min={0} max={20} step={1} onChange={(value) => update('duplicate_hamming', value)} format={(value) => String(value)} hint="Lower is stricter. 7 is a good default." />
                    <RangeField label="Burst Hamming distance" value={form.burst_hamming} min={0} max={30} step={1} onChange={(value) => update('burst_hamming', value)} format={(value) => String(value)} />
                    <RangeField label="Burst window" value={form.burst_seconds} min={2} max={60} step={1} onChange={(value) => update('burst_seconds', value)} format={(value) => `${value}s`} hint="Photos taken within this window can form a burst." />
                    <RangeField label="Thumbnail quality" value={form.thumb_quality} min={60} max={96} step={1} onChange={(value) => update('thumb_quality', value)} format={(value) => `${value}%`} />
                  </div>
                </div>
              </div>
            ) : null}
          </section>

          <section className="settings-card">
            <div className="settings-card__head">
              <span className="settings-card__icon tone-blue"><RefreshCw size={17} /></span>
              <div>
                <h2>Run analysis</h2>
                <p>Re-run a stage without leaving this page. A running job finishes first.</p>
              </div>
            </div>
            <div className="analysis-modes" role="group" aria-label="Analysis mode">
              {analysisModes.map((mode) => (
                <button
                  key={mode.value}
                  type="button"
                  aria-pressed={analysisMode === mode.value}
                  className={cx('analysis-mode', analysisMode === mode.value && 'is-active')}
                  onClick={() => setAnalysisMode(mode.value)}
                >
                  <span className="analysis-mode__check">{analysisMode === mode.value ? <Check size={12} /> : null}</span>
                  <span>
                    <strong>{mode.label}</strong>
                    <em>{mode.blurb}</em>
                  </span>
                </button>
              ))}
            </div>
            <div className="settings-analyze-actions">
              <button className="btn btn--soft" onClick={() => analyze.mutate()} disabled={analyze.isPending || Boolean(job)}>
                {analyze.isPending ? <Spinner size={15} /> : <ScanFace size={15} />}
                Run {analysisModes.find((mode) => mode.value === analysisMode)?.label.toLowerCase()}
              </button>
              {job ? (
                <button
                  className="btn btn--ghost"
                  onClick={() => stopJob.mutate(job.id)}
                  disabled={stopJob.isPending || job.cancel_requested === 1}
                >
                  {stopJob.isPending ? <Spinner size={14} /> : <Square size={13} />}
                  {job.cancel_requested ? 'Stopping…' : 'Stop active job'}
                </button>
              ) : null}
            </div>
          </section>
        </div>

        <aside className="settings-rail">
          <section className="settings-card settings-card--compact">
            <h3><Sun size={15} /> Appearance</h3>
            <div className="theme-choices" role="group" aria-label="Color theme">
              <button type="button" aria-pressed={theme === 'light'} className={cx(theme === 'light' && 'is-active')} onClick={() => setTheme('light')}>
                <Sun size={16} /> Light
              </button>
              <button type="button" aria-pressed={theme === 'dark'} className={cx(theme === 'dark' && 'is-active')} onClick={() => setTheme('dark')}>
                <Moon size={16} /> Dark
              </button>
              <button type="button" aria-pressed={theme === 'system'} className={cx(theme === 'system' && 'is-active')} onClick={() => setTheme('system')}>
                <Monitor size={16} /> Auto
              </button>
            </div>
            <p className="muted-copy">Both themes are tuned for long browsing sessions.</p>
          </section>

          <section className="settings-card settings-card--compact">
            <h3><Cpu size={15} /> This machine</h3>
            {system ? (
              <div className="system-facts">
                <div><span>GPU</span><strong>{system.gpu?.name ?? 'CPU only'}</strong></div>
                {system.gpu ? <div><span>VRAM</span><strong>{(system.gpu.memory_used_mb / 1024).toFixed(1)} / {(system.gpu.memory_total_mb / 1024).toFixed(0)} GB</strong></div> : null}
                <div><span>Platform</span><strong>{system.platform}</strong></div>
                <div><span>Python</span><strong>{system.python}</strong></div>
                <div><span>Photos</span><strong>{system.photos.toLocaleString()}</strong></div>
                <div><span>People</span><strong>{system.people.toLocaleString()}</strong></div>
                <div className="system-facts__models">
                  <span>Models</span>
                  <div>
                    <Badge tone={system.models.face.ready ? 'success' : 'warn'}>{system.models.face.name}</Badge>
                    <Badge tone={system.models.clip.ready ? 'success' : 'warn'}>{system.models.clip.name}</Badge>
                    <Badge tone={system.models.bodies.ready ? 'success' : 'warn'}>{system.models.bodies.name}</Badge>
                  </div>
                </div>
              </div>
            ) : (
              <Spinner label="Reading system…" />
            )}
          </section>

          <section className="settings-card settings-card--compact">
            <h3><Database size={15} /> Storage</h3>
            {system ? (
              <>
                <div className="disk-bar"><span style={{ width: `${diskPct}%` }} /></div>
                <div className="disk-copy">
                  <span>{formatBytes(system.disk.used)} used</span>
                  <span>{formatBytes(system.disk.free)} free</span>
                </div>
                <div className="path-list">
                  <div><span>Data</span><code>{system.data_dir}</code></div>
                  <div><span>Cache</span><code>{system.cache_dir}</code></div>
                  <div><span>Database</span><code>{system.db_path}</code></div>
                </div>
              </>
            ) : null}
          </section>

          <section className="settings-card settings-card--compact">
            <h3><RefreshCw size={15} /> Recent jobs</h3>
            {jobs.length ? (
              <div className="job-mini-list">
                {jobs.slice(0, 6).map((job) => (
                  <div className="job-mini" key={job.id}>
                    <span className={cx('job-mini__dot', `is-${job.status}`)} />
                    <span>
                      <strong>{kindLabel(job.kind)} · {stageLabel(job.stage)}</strong>
                      <em>{formatDateTime(job.created_at)}</em>
                    </span>
                    <Badge tone={job.status === 'done' ? 'success' : job.status === 'failed' ? 'warn' : 'muted'}>
                      {job.status}
                    </Badge>
                  </div>
                ))}
              </div>
            ) : (
              <p className="muted-copy">No jobs yet.</p>
            )}
          </section>

          <section className="settings-card settings-card--compact">
            <h3><RotateCcw size={15} /> Reset or switch photos</h3>
            <p className="muted-copy">
              Stuck on an earlier scan or want to test another folder? Clear AI results, reset the scan index, or pick new folders without touching originals.
            </p>
            <button className="btn btn--soft btn--small" onClick={() => setResetModalOpen(true)}>
              <RotateCcw size={14} /> Reset or change folder…
            </button>
          </section>

          <section className="settings-card settings-card--danger">
            <h3><AlertTriangle size={15} /> Danger zone</h3>
            <p>Remove this library from PhotoFlow. Photos, folders and files on disk are not touched.</p>
            <button className="btn btn--danger btn--small" onClick={() => setDeleteOpen(true)}>
              <Trash2 size={14} /> Remove library
            </button>
          </section>
        </aside>
      </div>

      <FolderPicker
        open={pickerTarget !== null}
        onClose={() => setPickerTarget(null)}
        onSelect={(path) => {
          if (pickerTarget === 'root') setRootPath(path)
          else if (pickerTarget === 'output') setOutputDir(path)
        }}
        initialPath={pickerTarget === 'root' ? rootPath : outputDir}
        title={pickerTarget === 'root' ? 'Choose photo source folder' : 'Choose the sorted output folder'}
        description={
          pickerTarget === 'root'
            ? 'Switching folders clears the previous scan index safely without deleting any files on disk.'
            : 'Organized folders will be created inside this folder. The source folder is never modified until you confirm an organize run.'
        }
      />

      <LibraryResetModal open={resetModalOpen} onClose={() => setResetModalOpen(false)} />

      <ConfirmDialog
        open={deleteOpen}
        onClose={() => setDeleteOpen(false)}
        onConfirm={() => remove.mutate()}
        title={`Remove “${library.name}”?`}
        body={
          <>
            <p>This clears PhotoFlow’s index, people, categories and settings for this library.</p>
            <p className="confirm-note">Your original photo files stay exactly where they are.</p>
          </>
        }
        confirmLabel="Remove library"
        tone="danger"
        busy={remove.isPending}
      />
    </div>
  )
}

