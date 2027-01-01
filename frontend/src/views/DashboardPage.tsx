import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  ArrowRight,
  Check,
  Copy,
  FolderTree,
  Images,
  RotateCcw,
  ScanFace,
  Sparkles,
  Square,
  Users,
} from 'lucide-react'
import { api } from '../lib/api'
import { useJob, useLibrary } from '../lib/context'
import { useToast } from '../lib/toast'
import type { AlbumsResponse, ConstellationItem, OrbitFolder, PhotoItem, PhotoPage } from '../lib/types'
import { formatBytes, formatNumber, plural, stageLabel } from '../lib/format'
import { coverUrl } from '../lib/covers'
import { iconFor } from '../lib/icons'
import { Constellation } from '../components/Constellation'
import { LibraryResetModal } from '../components/LibraryResetModal'
import { PhotoGrid } from '../components/PhotoGrid'
import { PhotoLightbox } from '../components/PhotoLightbox'
import { FaceImage, ProgressBar, SectionHeader, Spinner } from '../components/ui'

export function DashboardPage() {
  const { libraryId, library, detail, stats } = useLibrary()
  const { job } = useJob()
  const toast = useToast()
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const [lightbox, setLightbox] = useState<{ photos: PhotoItem[]; index: number } | null>(null)
  const [orbitPhotoId, setOrbitPhotoId] = useState<number | null>(null)
  const [resetOpen, setResetOpen] = useState(false)

  const albumsQuery = useQuery({
    queryKey: ['albums', libraryId],
    queryFn: () => api.get<AlbumsResponse>(`/api/libraries/${libraryId}/albums`),
  })
  const constellationQuery = useQuery({
    queryKey: ['constellation', libraryId],
    queryFn: () =>
      api.get<{ items: ConstellationItem[]; folders?: OrbitFolder[] }>(
        `/api/libraries/${libraryId}/constellation?max_items=520`,
      ),
  })
  const recentQuery = useQuery({
    queryKey: ['photos', libraryId, 'recent'],
    queryFn: () => api.get<PhotoPage>(`/api/libraries/${libraryId}/photos?page_size=12&sort=recent`),
    enabled: stats.photos > 0,
  })

  const albums = albumsQuery.data
  const people = albums?.people ?? []
  const pairs = albums?.pairs ?? []
  const categories = (albums?.categories ?? [])
    .filter((category) => category.count > 0)
    .slice(0, 6)
  const orbitCategories = (albums?.categories ?? [])
    .slice()
    .sort((a, b) => Number(a.count === 0) - Number(b.count === 0) || b.count - a.count)
    .slice(0, 8)
  const peopleMap = new Map(people.map((person) => [person.id, person]))
  const orbitFolders = constellationQuery.data?.folders ?? []
  const heroItems = constellationQuery.data?.items ?? []
  const recentPhotos = recentQuery.data?.items ?? []

  const preferredMode: 'past' | 'full' = library.settings.analysis_mode === 'past' ? 'past' : 'full'

  const analyze = useMutation({
    mutationFn: (modeOverride?: 'past' | 'full') =>
      api.post(`/api/libraries/${libraryId}/analyze`, { mode: modeOverride ?? preferredMode }),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['active-job', libraryId] })
      toast.info(stats.photos ? 'Analysis started' : 'Scanning your library…', 'You can keep browsing while PhotoFlow works.')
    },
    onError: (error) => toast.error('Could not start analysis', (error as Error).message),
  })

  const stopActiveJob = useMutation({
    mutationFn: (jobId: number) => api.post(`/api/jobs/${jobId}/cancel`),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['active-job', libraryId] })
      toast.info('Stopping job…', 'Waiting for current photo to finish cleanly.')
    },
    onError: (error) => toast.error('Could not stop job', (error as Error).message),
  })

  const lastJob = detail.jobs?.[0] ?? null
  const stoppedEarly = !job && lastJob?.status === 'cancelled' && library.status !== 'new'
  const incompleteScan = Boolean(
    stats.discovered_images &&
      stats.photos < stats.discovered_images &&
      !stats.scope_limited,
  )
  const needsAnalysis =
    !stats.photos || stats.analyzed < stats.photos || incompleteScan

  const openOrbitPhoto = (photoId: number) => {
    const idx = recentPhotos.findIndex((p) => p.id === photoId)
    if (idx >= 0) {
      setLightbox({ photos: recentPhotos, index: idx })
      return
    }
    setOrbitPhotoId(photoId)
  }

  const singlePhotoQuery = useQuery({
    queryKey: ['photo-detail-card', orbitPhotoId],
    queryFn: () => api.get<{ photo: PhotoItem }>(`/api/photos/${orbitPhotoId}`),
    enabled: orbitPhotoId !== null,
  })

  const nextAction = (() => {
    if (needsAnalysis) {
      return {
        tone: 'blue',
        icon: ScanFace,
        title: stoppedEarly
          ? `Paused at ${formatNumber(stats.photos)}${lastJob?.total ? ` / ${formatNumber(lastJob.total)}` : ''} photos`
          : incompleteScan
            ? `${formatNumber(stats.discovered_images! - stats.photos)} more photos waiting to be scanned`
            : stats.analyzed
              ? `Finish analyzing ${formatNumber(stats.photos - stats.analyzed)} remaining photos`
              : stats.photos
                ? `${formatNumber(stats.photos)} indexed photos ready for AI face & moment analysis`
                : 'Scan & understand your library',
        body: stoppedEarly
          ? 'Resume where you left off, clear and reset, or switch to a smaller folder.'
          : preferredMode === 'past'
            ? 'Fast face-only mode: detect faces, cluster unknown people, and match your contacts without waiting for SigLIP or YOLO.'
            : 'Find people, group smart moments, and spot duplicate shots automatically.',
        cta: preferredMode === 'past'
          ? (stats.photos ? 'Resume Past mode' : 'Run Past mode')
          : (stats.photos ? 'Resume analysis' : 'Analyze library'),
        onClick: () => analyze.mutate(preferredMode),
      }
    }
    if (stats.review_faces > 0) {
      return {
        tone: 'clay',
        icon: Users,
        title: `${plural(stats.review_faces, 'face')} ready for quick confirmation`,
        body: 'Confirming a few borderline faces makes folder sorting sharper.',
        to: `/l/${libraryId}/people?tab=review`,
        cta: 'Review faces',
      }
    }
    if (stats.duplicate_photos > 0) {
      return {
        tone: 'moss',
        icon: Copy,
        title: `${formatBytes(stats.duplicate_saved_bytes)} in extra copies`,
        body: `${plural(stats.duplicate_groups, 'duplicate group')} ready to review and tuck safely out of the way.`,
        to: `/l/${libraryId}/cleanup`,
        cta: 'Clean up copies',
      }
    }
    return {
      tone: 'blue',
      icon: FolderTree,
      title: 'Everything is understood and ready to file',
      body: 'Preview your folder structure and organize files with one-click undo.',
      to: `/l/${libraryId}/organize`,
      cta: 'Organize folders',
    }
  })()

  const NextIcon = nextAction.icon

  return (
    <div className="dash">
      {/* Centered Hero Header + Signature Orbit Flow */}
      <section className="orbit-hero">
        <header className="orbit-hero__head">
          <div className="orbit-hero__pills">
            <span className={`status-pill${stoppedEarly && needsAnalysis ? ' is-paused' : ''}`}>
              <i />
              {job
                ? stageLabel(job.stage)
                : stoppedEarly && needsAnalysis
                  ? `Paused · ${stats.analyzed_pct}% analyzed`
                  : stats.analyzed_pct >= 100 && !incompleteScan
                    ? 'Ready to organize'
                    : `${stats.analyzed_pct}% analyzed`}
            </span>
            <span className="orbit-hero__statline">
              {formatNumber(stats.photos)}
              {stats.discovered_images && stats.discovered_images > stats.photos
                ? ` of ${formatNumber(stats.discovered_images)}`
                : ''}{' '}
              photos · {plural(stats.people, 'person', 'people')} ·{' '}
              {preferredMode === 'past' && !categories.length
                ? `${formatNumber(stats.faces)} faces`
                : `${formatNumber(stats.category_count)} moments`}{' '}
              · {formatBytes(stats.library_size_bytes)}
            </span>
          </div>

          <h1>{library.name}</h1>
          <p>
            Spin the 3D photo globe, inspect faces & scenes, and watch everything stream cleanly into your folders.
          </p>

          <div className="orbit-hero__actions">
            {job ? (
              <button
                className="btn btn--soft"
                onClick={() => stopActiveJob.mutate(job.id)}
                disabled={stopActiveJob.isPending || job.cancel_requested === 1}
              >
                {stopActiveJob.isPending ? <Spinner size={15} /> : <Square size={14} />}
                {job.cancel_requested ? 'Stopping…' : 'Stop job'}
              </button>
            ) : needsAnalysis ? (
              <>
                <button className="btn btn--primary" onClick={() => analyze.mutate(preferredMode)} disabled={analyze.isPending}>
                  {analyze.isPending ? <Spinner size={15} /> : <ScanFace size={16} />}
                  {preferredMode === 'past'
                    ? (stats.photos ? 'Resume Past mode' : 'Run Past mode')
                    : (stats.photos ? 'Resume analysis' : 'Analyze library')}
                </button>
                {preferredMode !== 'past' ? (
                  <button className="btn btn--soft" onClick={() => analyze.mutate('past')} disabled={analyze.isPending}>
                    <ScanFace size={15} /> Run Past mode
                  </button>
                ) : null}
              </>
            ) : (
              <Link className="btn btn--primary" to={`/l/${libraryId}/organize`}>
                <FolderTree size={16} /> Organize folders
              </Link>
            )}
            {(job || needsAnalysis) ? (
              <Link className="btn btn--soft" to={`/l/${libraryId}/organize`}>
                <FolderTree size={15} /> Organize folders
              </Link>
            ) : null}
            <Link className="btn btn--soft" to={`/l/${libraryId}/photos`}>
              <Images size={15} /> Browse photos
            </Link>
            {stats.review_faces > 0 ? (
              <Link className="btn btn--ghost" to={`/l/${libraryId}/people`}>
                Review faces <span className="btn__count">{stats.review_faces}</span>
              </Link>
            ) : null}
            {!job ? (
              <button className="btn btn--ghost" onClick={() => setResetOpen(true)}>
                <RotateCcw size={14} /> Reset / Switch folder
              </button>
            ) : null}
          </div>
        </header>

        <Constellation
          items={heroItems}
          folders={orbitFolders}
          people={people}
          categories={orbitCategories}
          libraryId={libraryId}
          libraryName={library.name}
          totalPhotos={stats.photos}
          analyzedPct={stats.analyzed_pct}
          onOpenPhoto={openOrbitPhoto}
          onNavigateDestination={(href) => navigate(href)}
          jobKind={job ? job.kind : null}
          jobStage={job ? job.stage : null}
          jobLabel={job ? `${Math.round((job.progress || 0) * 100)}% ${stageLabel(job.stage).toLowerCase()}` : null}
        />

        {job ? (
          <div className="orbit-job-banner">
            <div className="orbit-job-banner__top">
              <span><Sparkles size={14} /> {job.message ?? stageLabel(job.stage)}</span>
              <strong>{Math.round(job.progress * 100)}%</strong>
            </div>
            <ProgressBar value={job.progress} />
          </div>
        ) : null}
      </section>

      {/* Single Intuitive Next-Step Strip */}
      <section className="dash-next-strip">
        <div className="dash-next-strip__copy">
          <span className={`dash-next-strip__icon tone-${nextAction.tone}`}>
            <NextIcon size={18} />
          </span>
          <div>
            <strong>{nextAction.title}</strong>
            <p>{nextAction.body}</p>
          </div>
        </div>
        <div className="dash-next-strip__actions">
          {!job && needsAnalysis ? (
            <button className="btn btn--ghost btn--small" onClick={() => setResetOpen(true)}>
              <RotateCcw size={14} /> Reset / Switch folder
            </button>
          ) : null}
          {nextAction.to ? (
            <Link className="btn btn--soft btn--small" to={nextAction.to}>
              {nextAction.cta} <ArrowRight size={14} />
            </Link>
          ) : (
            <button className="btn btn--primary btn--small" onClick={nextAction.onClick} disabled={analyze.isPending || Boolean(job)}>
              {nextAction.cta} <ArrowRight size={14} />
            </button>
          )}
        </div>
      </section>

      {/* People & Pairs */}
      <section className="dash-section">
        <SectionHeader
          title="People in your library"
          description={people.length ? 'Open anyone to browse their photos or refine matching.' : 'Name a few faces to start sorting people automatically.'}
          action={<Link className="text-link" to={`/l/${libraryId}/people`}>Manage people <ArrowRight size={14} /></Link>}
        />
        {people.length ? (
          <div className="people-rail">
            {people.slice(0, 8).map((person) => (
              <Link key={person.id} to={`/l/${libraryId}/people/${person.id}`} className="person-orb">
                <span className="person-orb__ring" style={{ borderColor: `${person.color}55` }}>
                  <FaceImage
                    src={coverUrl(person)}
                    name={person.name}
                    color={person.color}
                    size={76}
                  />
                </span>
                <strong>{person.name}</strong>
                <span>{plural(person.count, 'photo')}</span>
              </Link>
            ))}
            {pairs.slice(0, 3).map((pair) => {
              const first = peopleMap.get(pair.person_ids[0])
              const second = peopleMap.get(pair.person_ids[1])
              return (
                <Link
                  key={pair.id}
                  className="duo-card"
                  to={`/l/${libraryId}/photos?person_ids=${pair.person_ids.join(',')}&person_mode=all`}
                >
                  <span className="duo-card__faces">
                    <FaceImage src={first ? coverUrl(first) : null} name={first?.name} color={pair.colors[0]} size={50} />
                    <FaceImage src={second ? coverUrl(second) : null} name={second?.name} color={pair.colors[1]} size={50} />
                  </span>
                  <span className="duo-card__copy">
                    <em>Together</em>
                    <strong>{pair.name}</strong>
                    <span>{plural(pair.count, 'photo')}</span>
                  </span>
                </Link>
              )
            })}
          </div>
        ) : (
          <Link to={`/l/${libraryId}/people`} className="inline-empty">
            <span><ScanFace size={20} /></span>
            <div>
              <strong>Add people you care about</strong>
              <p>Upload a reference photo or confirm suggested face clusters.</p>
            </div>
            <ArrowRight size={17} />
          </Link>
        )}
      </section>

      {/* Moments */}
      {categories.length ? (
        <section className="dash-section">
          <SectionHeader
            title="Smart moments"
            description="Scenes found visually across your library — no manual tags needed."
            action={<Link className="text-link" to={`/l/${libraryId}/categories`}>All moments <ArrowRight size={14} /></Link>}
          />
          <div className="category-grid">
            {categories.map((category) => {
              const Icon = iconFor(category.icon)
              return (
                <Link key={category.id} className="category-tile" to={`/l/${libraryId}/photos?category_id=${category.id}`}>
                  <span className="category-tile__mosaic">
                    {Array.from({ length: 4 }).map((_, index) => {
                      const photoId = category.cover_photo_ids[index]
                      return photoId ? (
                        <img key={index} src={`/api/media/photo/${photoId}/thumb/512`} alt="" loading="lazy" />
                      ) : (
                        <span key={index} style={{ background: `${category.color}18` }} />
                      )
                    })}
                  </span>
                  <span className="category-tile__gradient" />
                  <span className="category-tile__icon" style={{ color: category.color, background: 'var(--surface)' }}>
                    <Icon size={16} />
                  </span>
                  <span className="category-tile__copy">
                    <strong>{category.name}</strong>
                    <span>{plural(category.count, 'photo')}</span>
                  </span>
                </Link>
              )
            })}
          </div>
        </section>
      ) : null}

      {/* Recently added */}
      <section className="dash-section">
        <SectionHeader
          title="Recent photos"
          action={<Link className="text-link" to={`/l/${libraryId}/photos?sort=recent`}>Open full gallery <ArrowRight size={14} /></Link>}
        />
        {recentQuery.isLoading ? (
          <PhotoGrid photos={[]} loading />
        ) : recentPhotos.length ? (
          <PhotoGrid
            photos={recentPhotos}
            size="sm"
            onOpen={(_, index) => setLightbox({ photos: recentPhotos, index })}
          />
        ) : (
          <div className="inline-empty inline-empty--compact">
            <span><Images size={20} /></span>
            <div>
              <strong>No photos yet</strong>
              <p>Run library analysis to pull your folder in.</p>
            </div>
          </div>
        )}
      </section>

      <footer className="dash__foot">
        <span><Check size={13} /> Source: <code>{library.root_path}</code></span>
        <span>Last analyzed {library.last_analyzed_at ? new Date(library.last_analyzed_at).toLocaleString() : 'never'}</span>
      </footer>

      {lightbox ? (
        <PhotoLightbox
          items={lightbox.photos}
          index={lightbox.index}
          onIndexChange={(index) => setLightbox((current) => current ? { ...current, index } : current)}
          onClose={() => setLightbox(null)}
          libraryId={libraryId}
        />
      ) : orbitPhotoId !== null && singlePhotoQuery.data?.photo ? (
        <PhotoLightbox
          items={[singlePhotoQuery.data.photo]}
          index={0}
          onIndexChange={() => {}}
          onClose={() => setOrbitPhotoId(null)}
          libraryId={libraryId}
        />
      ) : null}

      <LibraryResetModal open={resetOpen} onClose={() => setResetOpen(false)} />
    </div>
  )
}
