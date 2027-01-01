import { useEffect, useRef, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  ArrowLeft,
  ArrowUpToLine,
  Camera,
  Check,
  Folder,
  GitMerge,
  ImagePlus,
  Pencil,
  RefreshCw,
  RotateCcw,
  ScanFace,
  Sparkles,
  Star,
  Trash2,
  Upload,
  UserRoundX,
  X,
} from 'lucide-react'
import { api } from '../lib/api'
import { useLibrary } from '../lib/context'
import { useToast } from '../lib/toast'
import type { Face, Person, PhotoDetail, PhotoItem, PhotoPage, TaxonomyNode, TaxonomyResponse } from '../lib/types'
import { formatNumber, plural } from '../lib/format'
import { coverUrl } from '../lib/covers'
import { PhotoGrid } from '../components/PhotoGrid'
import { PhotoLightbox } from '../components/PhotoLightbox'
import {
  ConfirmDialog,
  EmptyState,
  FaceImage,
  Field,
  Modal,
  RangeField,
  Spinner,
  cx,
} from '../components/ui'

const personColors = [
  '#E4572E', '#3E7CB1', '#8E6C88', '#4C956C', '#D68C45',
  '#5B5F97', '#C44536', '#2A9D8F', '#B56576', '#6D597A',
]

export function PersonPage() {
  const { libraryId, library } = useLibrary()
  const defaultThreshold = library.settings.match_threshold ?? 0.42
  const { personId: personIdParam } = useParams()
  const personId = Number(personIdParam)
  const queryClient = useQueryClient()
  const toast = useToast()
  const navigate = useNavigate()
  const fileRef = useRef<HTMLInputElement>(null)
  const uploadTargetRef = useRef<'ref' | 'avatar'>('ref')
  const [lightbox, setLightbox] = useState<{ items: PhotoItem[]; index: number } | null>(null)
  const [editOpen, setEditOpen] = useState(false)
  const [avatarOpen, setAvatarOpen] = useState(false)
  const [mergeOpen, setMergeOpen] = useState(false)
  const [deleteOpen, setDeleteOpen] = useState(false)
  const [mergeTarget, setMergeTarget] = useState('')
  const [uploading, setUploading] = useState(false)
  const [showAllFaces, setShowAllFaces] = useState(false)
  const [reviewLimit, setReviewLimit] = useState(24)
  const reviewSectionRef = useRef<HTMLElement>(null)
  const removedIds = useRef(new Set<number>())

  const personQuery = useQuery({
    queryKey: ['person', personId, libraryId],
    queryFn: () => api.get<Person>(`/api/people/${personId}?library_id=${libraryId}`),
    enabled: Number.isFinite(personId) && !removedIds.current.has(personId),
  })
  const peopleQuery = useQuery({
    queryKey: ['people', libraryId],
    queryFn: () => api.get<{ people: Person[] }>(`/api/libraries/${libraryId}/people`),
  })
  const photosQuery = useQuery({
    queryKey: ['photos', libraryId, 'person-preview', personId],
    queryFn: () => api.get<PhotoPage>(`/api/libraries/${libraryId}/photos?person_id=${personId}&page_size=30&sort=taken_desc`),
    enabled: Boolean(personQuery.data) && !removedIds.current.has(personId),
  })
  const taxonomyQuery = useQuery({
    queryKey: ['taxonomy', libraryId],
    queryFn: () => api.get<TaxonomyResponse>(`/api/libraries/${libraryId}/taxonomy`),
  })
  const reviewQuery = useQuery({
    queryKey: ['review-faces', libraryId, personId, reviewLimit],
    queryFn: () =>
      api.get<{ items: Face[]; total: number }>(
        `/api/libraries/${libraryId}/faces/review?person_id=${personId}&limit=${reviewLimit}`,
      ),
    enabled: Number.isFinite(personId) && Boolean(personQuery.data) && !removedIds.current.has(personId),
  })

  const person = personQuery.data
  const people = peopleQuery.data?.people ?? []
  const photos = photosQuery.data?.items ?? person?.photos ?? []
  const refs = person?.refs ?? []
  const faces = person?.faces ?? []
  const reviewFaces = reviewQuery.data?.items ?? []
  const reviewTotal = reviewQuery.data?.total ?? person?.review_face_count ?? 0
  const folderOptions = (() => {
    const out: { id: number; label: string }[] = []
    const walk = (nodes: TaxonomyNode[], prefix: string) => {
      for (const node of nodes) {
        const label = prefix ? `${prefix} / ${node.name}` : node.name
        if (!node.children.length) out.push({ id: node.id, label })
        else walk(node.children, label)
      }
    }
    walk(taxonomyQuery.data?.tree ?? [], '')
    return out
  })()
  const soloMapping = person?.mapped_folders?.find((m) => m.role === 'solo')
  const comboMappings = (person?.mapped_folders ?? []).filter((m) => m.role !== 'solo')

  const [name, setName] = useState('')
  const [color, setColor] = useState('#E4572E')
  const [notes, setNotes] = useState('')
  const [threshold, setThreshold] = useState(defaultThreshold)
  const [priority, setPriority] = useState(0)

  useEffect(() => {
    setShowAllFaces(false)
    setReviewLimit(24)
  }, [personId])

  const openFacePhoto = async (face: Face) => {
    if (!face.photo_id) return
    const existingIdx = photos.findIndex((p) => p.id === face.photo_id)
    if (existingIdx >= 0) {
      setLightbox({ items: photos as PhotoItem[], index: existingIdx })
      return
    }
    try {
      const detail = await api.get<PhotoDetail>(`/api/photos/${face.photo_id}`)
      setLightbox({ items: [detail.photo], index: 0 })
    } catch (error) {
      toast.error('Could not open photo', (error as Error).message)
    }
  }
  useEffect(() => {
    if (!person) return
    setName(person.name)
    setColor(person.color)
    setNotes(person.notes ?? '')
    setThreshold(person.threshold ?? defaultThreshold)
    setPriority(person.priority ?? 0)
  }, [person, defaultThreshold])

  const invalidateShared = () => {
    queryClient.invalidateQueries({ queryKey: ['people'] })
    queryClient.invalidateQueries({ queryKey: ['clusters'] })
    queryClient.invalidateQueries({ queryKey: ['review-faces'] })
    queryClient.invalidateQueries({ queryKey: ['albums'] })
    queryClient.invalidateQueries({ queryKey: ['stats'] })
    queryClient.invalidateQueries({ queryKey: ['photos'] })
    queryClient.invalidateQueries({ queryKey: ['taxonomy'] })
    queryClient.invalidateQueries({ queryKey: ['organize-preview'] })
    queryClient.invalidateQueries({ queryKey: ['constellation'] })
    queryClient.invalidateQueries({ queryKey: ['library'] })
    queryClient.invalidateQueries({ queryKey: ['active-job', libraryId] })
  }

  const invalidate = () => {
    queryClient.invalidateQueries({ queryKey: ['person', personId] })
    invalidateShared()
  }

  const update = useMutation({
    mutationFn: (payload: Record<string, unknown>) => api.patch<Person>(`/api/people/${personId}?library_id=${libraryId}`, payload),
    onSuccess: () => {
      invalidate()
      setEditOpen(false)
      toast.success('Profile updated')
    },
    onError: (error) => toast.error('Could not save', (error as Error).message),
  })

  const assignFolder = useMutation({
    mutationFn: (nodeId: number | null) =>
      api.post(`/api/people/${personId}/folder`, { node_id: nodeId, mode: 'solo', library_id: libraryId }),
    onSuccess: (_data, nodeId) => {
      invalidate()
      toast.success(
        nodeId ? 'Destination folder mapped' : 'Folder mapping cleared',
        nodeId
          ? 'Solo photos of this person will sort into the chosen folder.'
          : 'This person will stay unmapped until assigned to a folder.',
      )
    },
    onError: (error) => toast.error('Could not update folder mapping', (error as Error).message),
  })

  const createAndMapFolder = useMutation({
    mutationFn: (folderName: string) =>
      api.post<{ node: { id: number } }>(`/api/libraries/${libraryId}/taxonomy/nodes`, {
        name: folderName,
        parent_id: null,
        rule: { type: 'person_exact', person_ids: [personId] },
        enabled: true,
      }),
    onSuccess: () => {
      invalidate()
      toast.success(`Created folder “${person?.name}”`, 'Solo photos will sort here when you organize.')
    },
    onError: (error) => toast.error('Could not create folder', (error as Error).message),
  })

  const upload = async (files: FileList | null, asAvatar = false) => {
    if (!files?.length) return
    setUploading(true)
    try {
      const result = await api.upload<{ added: { id: number }[]; errors: { filename: string; error: string }[] }>(
        `/api/people/${personId}/refs?library_id=${libraryId}`,
        Array.from(files),
      )
      if (result.added.length) {
        if (asAvatar && result.added[0]?.id) {
          await api.post(`/api/people/${personId}/avatar?library_id=${libraryId}`, { ref_id: result.added[0].id })
          setAvatarOpen(false)
          toast.success('Profile photo updated', 'Matching will also refresh in the background.')
        } else {
          toast.success(`${result.added.length} reference${result.added.length === 1 ? '' : 's'} added`, 'Matching will refresh in the background.')
        }
        invalidate()
      }
      if (result.errors.length) {
        toast.error('Some references were skipped', result.errors.map((item) => `${item.filename}: ${item.error}`).join(' · '))
      }
    } catch (error) {
      toast.error('Upload failed', (error as Error).message)
    } finally {
      setUploading(false)
      if (fileRef.current) fileRef.current.value = ''
    }
  }

  const setAvatar = useMutation({
    mutationFn: (payload: { face_id?: number | null; ref_id?: number | null }) =>
      api.post<Person>(`/api/people/${personId}/avatar?library_id=${libraryId}`, payload),
    onSuccess: (_data, payload) => {
      invalidate()
      setAvatarOpen(false)
      toast.success(
        payload.face_id || payload.ref_id ? 'Profile photo updated' : 'Profile photo reset to auto',
      )
    },
    onError: (error) => toast.error('Could not update profile photo', (error as Error).message),
  })

  const removeRef = useMutation({
    mutationFn: (refId: number) => api.delete(`/api/people/${personId}/refs/${refId}?library_id=${libraryId}`),
    onSuccess: () => {
      invalidate()
      toast.info('Reference removed')
    },
    onError: (error) => toast.error('Could not remove reference', (error as Error).message),
  })

  const useFace = useMutation({
    mutationFn: (faceId: number) => api.post(`/api/people/${personId}/refs/from-face?library_id=${libraryId}`, { face_id: faceId }),
    onSuccess: () => {
      invalidate()
      toast.success('Face added as reference')
    },
    onError: (error) => toast.error('Could not add reference', (error as Error).message),
  })

  const rejectFace = useMutation({
    mutationFn: (faceId: number) => api.post('/api/faces/reject', { face_ids: [faceId] }),
    onSuccess: () => {
      invalidate()
      toast.info('Face removed from this person')
    },
    onError: (error) => toast.error('Could not update face', (error as Error).message),
  })

  const confirmReview = useMutation({
    mutationFn: (faceId: number) => api.post(`/api/faces/${faceId}/confirm`, { person_id: personId }),
    onSuccess: () => {
      invalidate()
      toast.success(`Confirmed as ${person?.name ?? 'person'}`)
    },
    onError: (error) => toast.error('Could not confirm face', (error as Error).message),
  })

  const rejectReview = useMutation({
    mutationFn: (faceId: number) => api.post('/api/faces/reject', { face_ids: [faceId] }),
    onSuccess: () => {
      invalidate()
      toast.info(`Dismissed from ${person?.name ?? 'person'}`)
    },
    onError: (error) => toast.error('Could not dismiss face', (error as Error).message),
  })

  const rescoreReview = useMutation({
    mutationFn: () =>
      api.post<{ promoted: number; review_cleared: number; review_remaining: number }>(
        `/api/libraries/${libraryId}/faces/rescore`,
      ),
    onSuccess: (res) => {
      invalidate()
      toast.success(
        'Feedback applied',
        `${res.promoted} auto-matched · ${res.review_cleared} cleared from review · ${res.review_remaining} left`,
      )
    },
    onError: (error) => toast.error('Could not re-score queue', (error as Error).message),
  })

  const remove = useMutation({
    mutationFn: () => api.delete(`/api/people/${personId}?library_id=${libraryId}`),
    onSuccess: () => {
      removedIds.current.add(personId)
      queryClient.removeQueries({ queryKey: ['person', personId] })
      queryClient.removeQueries({ queryKey: ['photos', libraryId, 'person-preview', personId] })
      navigate(`/l/${libraryId}/people`, { replace: true })
      invalidateShared()
      toast.success('Person removed', 'Photos and files were left untouched.')
    },
    onError: (error) => toast.error('Could not remove person', (error as Error).message),
  })

  const merge = useMutation({
    mutationFn: () => api.post<Person>(`/api/people/merge?library_id=${libraryId}`, { source_id: personId, target_id: Number(mergeTarget) }),
    onSuccess: (target) => {
      removedIds.current.add(personId)
      queryClient.removeQueries({ queryKey: ['person', personId] })
      queryClient.removeQueries({ queryKey: ['photos', libraryId, 'person-preview', personId] })
      setMergeOpen(false)
      navigate(`/l/${libraryId}/people/${target.id}`, { replace: true })
      queryClient.invalidateQueries({ queryKey: ['person', target.id] })
      invalidateShared()
      toast.success(`Merged into ${target.name}`)
    },
    onError: (error) => toast.error('Could not merge', (error as Error).message),
  })

  if (personQuery.isLoading) return <div className="app-boot"><div className="app-boot__mark">◐</div><p>Opening person…</p></div>
  if (!person) {
    return (
      <EmptyState
        icon={UserRoundX}
        title="Person not found"
        body="They may have been merged or removed."
        action={<Link className="btn btn--soft" to={`/l/${libraryId}/people`}>Back to people</Link>}
      />
    )
  }

  const cover = coverUrl(person)
  const otherPeople = people.filter((item) => item.id !== person.id)
  const prioritizedPeople = people.filter((item) => (item.priority ?? 0) > 0)
  const priorityRank = prioritizedPeople.findIndex((item) => item.id === person.id)
  const topPriorityValue = Math.max(10, ...prioritizedPeople.map((item) => (item.id === person.id ? 0 : (item.priority ?? 0) + 10)))
  const canEditSave = name.trim() !== person.name || color !== person.color || notes !== (person.notes ?? '')

  return (
    <div className="person-page">
      <Link to={`/l/${libraryId}/people`} className="back-link">
        <ArrowLeft size={14} /> All people
      </Link>

      <section className="person-hero" style={{ background: `linear-gradient(135deg, ${person.color}20, transparent 60%)` }}>
        <div className="person-hero__cover" style={{ borderColor: `${person.color}66` }}>
          <FaceImage src={cover} name={person.name} color={person.color} size={190} rounded={false} />
          <button
            type="button"
            className="person-hero__cover-btn"
            onClick={() => setAvatarOpen(true)}
            title="Choose profile photo"
          >
            <Camera size={13} /> Change DP
          </button>
        </div>
        <div className="person-hero__copy">
          <span className="eyebrow"><ScanFace size={13} /> Person</span>
          <h1>{person.name}</h1>
          <div className="person-hero__stats">
            <span>
              <strong>{formatNumber(person.photo_count)}</strong> {person.photo_count === 1 ? 'photo' : 'photos'}
              {person.total_photo_count !== undefined && person.total_photo_count > person.photo_count
                ? ` (${formatNumber(person.total_photo_count)} total)`
                : ''}
            </span>
            <span><strong>{formatNumber(refs.length)}</strong> {refs.length === 1 ? 'reference' : 'references'}</span>
            <span><strong>{formatNumber(faces.length)}</strong> {faces.length === 1 ? 'face' : 'faces'} seen</span>
            {(person.priority ?? 0) > 0 ? (
              <span className="person-hero__priority">
                <Star size={11} fill="currentColor" />
                {priorityRank >= 0 ? `Priority #${priorityRank + 1}` : `Priority (${person.priority})`}
              </span>
            ) : null}
            {reviewTotal > 0 ? (
              <button
                type="button"
                className="person-hero__review"
                onClick={() => reviewSectionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })}
              >
                {formatNumber(reviewTotal)} to review
              </button>
            ) : null}
          </div>
          <div className="person-hero__actions">
            <button
              type="button"
              className="btn btn--primary"
              onClick={() => {
                uploadTargetRef.current = 'ref'
                fileRef.current?.click()
              }}
              disabled={uploading}
            >
              {uploading ? <Spinner size={15} /> : <ImagePlus size={16} />}
              Add reference photos
            </button>
            <button type="button" className="btn btn--soft" onClick={() => setAvatarOpen(true)}>
              <Camera size={15} /> Profile photo
            </button>
            <button type="button" className="btn btn--soft" onClick={() => setEditOpen(true)}>
              <Pencil size={15} /> Edit profile
            </button>
            <button type="button" className="btn btn--ghost" onClick={() => setMergeOpen(true)} disabled={otherPeople.length === 0}>
              <GitMerge size={15} /> Merge
            </button>
          </div>
        </div>
        <input
          ref={fileRef}
          type="file"
          accept="image/*"
          multiple
          hidden
          onChange={(event) => void upload(event.target.files, uploadTargetRef.current === 'avatar')}
        />
      </section>

      <div className="person-layout">
        <main className="person-main">
          {reviewFaces.length > 0 || (reviewQuery.isLoading && (person.review_face_count ?? 0) > 0) ? (
            <section className="person-section" ref={reviewSectionRef} id="person-review">
              <div className="person-section__head">
                <div>
                  <h2>In review ({formatNumber(reviewTotal)})</h2>
                  <p>{plural(reviewTotal, 'borderline face')} for {person.name} — confirm to include in their folder, or reject to clear.</p>
                </div>
                <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
                  <button
                    type="button"
                    className="btn btn--soft btn--small"
                    disabled={rescoreReview.isPending}
                    onClick={() => rescoreReview.mutate()}
                    title="Re-run matching with your Yes/No feedback so confident shots auto-confirm and lookalikes clear"
                  >
                    {rescoreReview.isPending ? <Spinner size={13} /> : <RefreshCw size={13} />}
                    Re-score with feedback
                  </button>
                  <Link className="text-link" to={`/l/${libraryId}/people`}>Full review queue</Link>
                </div>
              </div>
              {reviewQuery.isLoading ? (
                <Spinner label={`Loading ${person.name}'s review photos…`} />
              ) : (
                <>
                  <div className="review-grid">
                    {reviewFaces.map((face) => (
                      <article className="review-face-card" key={face.id}>
                        <button
                          type="button"
                          className="review-face-card__image"
                          onClick={() => void openFacePhoto(face)}
                          title="Inspect full photo"
                        >
                          {face.photo_id ? (
                            <img src={`/api/media/photo/${face.photo_id}/thumb/512`} alt="" loading="lazy" />
                          ) : null}
                          <span className="review-face-card__crop">
                            <FaceImage src={face.face_url} name={person.name} color={person.color} size={62} />
                          </span>
                        </button>
                        <div className="review-face-card__body">
                          <strong>{person.name}</strong>
                          <span>
                            {face.match_score != null ? `${Math.round(face.match_score * 100)}% match · ` : ''}
                            Is this {person.name}?
                          </span>
                          <div className="review-face-card__actions">
                            <button
                              type="button"
                              className="btn btn--tiny btn--soft"
                              disabled={confirmReview.isPending || rejectReview.isPending}
                              onClick={() => confirmReview.mutate(face.id)}
                            >
                              <Check size={12} /> Yes
                            </button>
                            <button
                              type="button"
                              className="btn btn--tiny btn--ghost"
                              disabled={confirmReview.isPending || rejectReview.isPending}
                              onClick={() => rejectReview.mutate(face.id)}
                            >
                              <X size={12} /> No
                            </button>
                          </div>
                        </div>
                      </article>
                    ))}
                  </div>
                  {reviewTotal > reviewFaces.length ? (
                    <div className="review-grid__footer">
                      <span className="muted-copy">
                        Showing {formatNumber(reviewFaces.length)} of {formatNumber(reviewTotal)}
                      </span>
                      {reviewLimit < 200 ? (
                        <button
                          type="button"
                          className="btn btn--soft btn--small"
                          onClick={() => setReviewLimit((n) => Math.min(200, n + 48))}
                        >
                          Show more
                        </button>
                      ) : null}
                    </div>
                  ) : null}
                </>
              )}
            </section>
          ) : null}

          <section className="person-section">
            <div className="person-section__head">
              <div>
                <h2>Photos</h2>
                <p>{plural(person.photo_count, 'photo')} matched so far.</p>
              </div>
              {photos.length ? (
                <div style={{ display: 'flex', gap: 12, alignItems: 'center' }}>
                  <Link className="text-link" to={`/l/${libraryId}/photos?person_id=${person.id}&person_mode=exact`}>
                    Solo only
                  </Link>
                  <Link className="text-link" to={`/l/${libraryId}/photos?person_id=${person.id}`}>
                    View all
                  </Link>
                </div>
              ) : null}
            </div>
            {photosQuery.isLoading ? (
              <PhotoGrid photos={[]} loading />
            ) : photos.length ? (
              <PhotoGrid
                photos={photos}
                size="sm"
                onOpen={(_, index) => setLightbox({ items: photos as PhotoItem[], index })}
              />
            ) : (
              <EmptyState
                icon={ImagePlus}
                title="No matched photos yet"
                body="Add a reference photo or adjust the matching threshold. PhotoFlow will look again."
                compact
              />
            )}
          </section>

          <section className="person-section">
            <div className="person-section__head">
              <div>
                <h2>References</h2>
                <p>Photos that teach PhotoFlow what {person.name} looks like. More variety, better matches.</p>
              </div>
              <button
                className="btn btn--soft btn--small"
                onClick={() => {
                  uploadTargetRef.current = 'ref'
                  fileRef.current?.click()
                }}
              >
                <Upload size={14} /> Upload
              </button>
            </div>
            <div className="ref-grid">
              {refs.map((ref) => {
                const isDp = person.avatar_ref_id === ref.id
                return (
                  <article className={cx('ref-card', isDp && 'is-dp')} key={ref.id}>
                    <img src={ref.crop_url} alt={`Reference ${ref.id}`} loading="lazy" />
                    <span className="ref-card__badge">{isDp ? 'DP' : ref.is_auto ? 'Auto' : 'Manual'}</span>
                    <span className="ref-card__quality">{Math.round(ref.quality * 100)}%</span>
                    <button
                      type="button"
                      className="ref-card__dp"
                      onClick={() => setAvatar.mutate({ ref_id: ref.id })}
                      aria-label={`Set reference ${ref.id} as profile photo`}
                      title="Set as profile photo"
                    >
                      <Camera size={12} />
                    </button>
                    <button
                      type="button"
                      className="ref-card__remove"
                      onClick={() => removeRef.mutate(ref.id)}
                      aria-label="Remove reference"
                    >
                      <X size={13} />
                    </button>
                  </article>
                )
              })}
              <button
                className="ref-add"
                onClick={() => {
                  uploadTargetRef.current = 'ref'
                  fileRef.current?.click()
                }}
              >
                {uploading ? <Spinner size={18} /> : <ImagePlus size={20} />}
                <strong>Add photos</strong>
                <span>Different angles, ages and light.</span>
              </button>
            </div>
          </section>

          <section className="person-section">
            <div className="person-section__head">
              <div>
                <h2>Known faces</h2>
                <p>Every confirmed face is a chance to improve recognition. Use a good one as a reference.</p>
              </div>
              {faces.length > 18 ? (
                <button className="btn btn--soft btn--small" onClick={() => setShowAllFaces((v) => !v)}>
                  {showAllFaces ? 'Show fewer' : `Show all ${formatNumber(faces.length)}`}
                </button>
              ) : null}
            </div>
            {faces.length ? (
              <>
                <div className="face-grid">
                  {(showAllFaces ? faces : faces.slice(0, 18)).map((face: Face) => {
                    const isDp = person.avatar_face_id === face.id
                    return (
                      <article className={cx('face-card', isDp && 'is-dp')} key={face.id}>
                        <button
                          type="button"
                          className="face-card__thumb"
                          onClick={() => void openFacePhoto(face)}
                          title="Open photo"
                          aria-label={`Open photo for face ${face.id}`}
                        >
                          <FaceImage src={face.face_url} name={person.name} color={person.color} size={104} rounded={false} />
                        </button>
                        <span className="face-card__quality">{isDp ? 'DP · ' : ''}{Math.round((face.quality ?? 0) * 100)}%</span>
                        <div className="face-card__actions">
                          <button
                            type="button"
                            className="btn btn--tiny btn--soft"
                            onClick={() => setAvatar.mutate({ face_id: face.id })}
                            title="Set as profile photo"
                            aria-label={`DP — set face ${face.id} as profile photo`}
                          >
                            <Camera size={12} /> DP
                          </button>
                          <button type="button" className="btn btn--tiny btn--soft" onClick={() => useFace.mutate(face.id)} title="Add as reference" aria-label="Use as reference">
                            <Sparkles size={12} /> Use
                          </button>
                          <button type="button" className="btn btn--tiny btn--ghost" onClick={() => rejectFace.mutate(face.id)} title="Not this person" aria-label="Not this person">
                            <X size={12} />
                          </button>
                        </div>
                      </article>
                    )
                  })}
                </div>
                {faces.length > 18 ? (
                  <div className="face-grid__more">
                    <button className="btn btn--ghost btn--small" onClick={() => setShowAllFaces((v) => !v)}>
                      {showAllFaces ? 'Show top 18 faces' : `Show all ${formatNumber(faces.length)} faces`}
                    </button>
                  </div>
                ) : null}
              </>
            ) : (
              <EmptyState icon={ScanFace} title="No faces yet" body="Run an analysis or add references to begin." compact />
            )}
          </section>
        </main>

        <aside className="person-aside">
          <section className="side-card">
            <h3><Star size={15} /> Priority</h3>
            <p className="side-card__copy">
              Higher-priority people stay at the top of People, Dashboard, and Review queues.
            </p>
            <div className="priority-presets">
              <button
                type="button"
                className={priority === 0 ? 'btn btn--primary btn--small' : 'btn btn--soft btn--small'}
                disabled={update.isPending}
                onClick={() => { setPriority(0); update.mutate({ priority: 0 }) }}
              >
                Normal
              </button>
              <button
                type="button"
                className={priority > 0 && priority < 100 ? 'btn btn--primary btn--small' : 'btn btn--soft btn--small'}
                disabled={update.isPending}
                onClick={() => { setPriority(50); update.mutate({ priority: 50 }) }}
              >
                High
              </button>
              <button
                type="button"
                className={priority >= 100 ? 'btn btn--primary btn--small' : 'btn btn--soft btn--small'}
                disabled={update.isPending}
                onClick={() => { setPriority(100); update.mutate({ priority: 100 }) }}
              >
                VIP
              </button>
            </div>
            <div className="priority-custom-row">
              <Field label="Rank score (0 = normal)">
                <input
                  type="number"
                  min={0}
                  max={9999}
                  value={priority}
                  onChange={(event) => setPriority(Math.max(0, Number(event.target.value) || 0))}
                />
              </Field>
              <button
                type="button"
                className="btn btn--soft btn--small"
                disabled={priority === (person.priority ?? 0) || update.isPending}
                onClick={() => update.mutate({ priority })}
              >
                Save
              </button>
            </div>
            {priorityRank !== 0 ? (
              <button
                type="button"
                className="btn btn--ghost btn--small btn--wide"
                style={{ marginTop: 8 }}
                disabled={update.isPending}
                onClick={() => {
                  setPriority(topPriorityValue)
                  update.mutate({ priority: topPriorityValue })
                }}
              >
                <ArrowUpToLine size={13} /> Move to #1
              </button>
            ) : null}
          </section>

          <section className="side-card">
            <h3><Folder size={15} /> Target folder</h3>
            <p className="side-card__copy">
              Point {person.name} to a specific folder when organizing. Unmapped people stay untouched.
            </p>
            <Field label="Sort solo photos into">
              <select
                aria-label="Target folder"
                value={soloMapping ? String(soloMapping.node_id) : ''}
                disabled={assignFolder.isPending}
                onChange={(event) =>
                  assignFolder.mutate(event.target.value ? Number(event.target.value) : null)
                }
              >
                <option value="">Not mapped (leave unsorted)</option>
                {folderOptions.map((opt) => (
                  <option key={opt.id} value={opt.id}>{opt.label}</option>
                ))}
              </select>
            </Field>
            {!soloMapping ? (
              <button
                type="button"
                className="btn btn--soft btn--small btn--wide"
                style={{ marginTop: 8 }}
                disabled={createAndMapFolder.isPending}
                onClick={() => createAndMapFolder.mutate(person.name)}
              >
                {createAndMapFolder.isPending ? <Spinner size={13} /> : <Folder size={13} />}
                Create &amp; map “{person.name}” folder
              </button>
            ) : null}
            {comboMappings.length ? (
              <p className="side-card__copy" style={{ marginTop: 8 }}>
                Also part of: {comboMappings.map((m) => m.name).join(', ')}
              </p>
            ) : null}
            <Link className="text-link" to={`/l/${libraryId}/organize`}>
              Edit all folder rules
            </Link>
          </section>

          <section className="side-card">
            <h3><ScanFace size={15} /> Matching sensitivity</h3>
            <p className="side-card__copy">
              Higher is stricter — fewer false matches, possibly fewer photos. Lower gathers more, with a little more risk.
            </p>
            <RangeField
              label="Match threshold"
              value={threshold}
              min={0.2}
              max={0.7}
              step={0.01}
              onChange={setThreshold}
              format={(value) => value.toFixed(2)}
              hint={`Default is ${defaultThreshold.toFixed(2)}. PhotoFlow currently uses ${(person.threshold ?? defaultThreshold).toFixed(2)}.`}
            />
            <button
              className="btn btn--soft btn--small btn--wide"
              disabled={Math.abs(threshold - (person.threshold ?? defaultThreshold)) < 0.001 || update.isPending}
              onClick={() => update.mutate({ threshold })}
            >
              Save threshold
            </button>
          </section>

          <section className="side-card side-card--tint" style={{ borderColor: `${person.color}33` }}>
            <h3><Sparkles size={15} /> A little context</h3>
            {person.notes ? <p className="side-card__notes">{person.notes}</p> : (
              <p className="side-card__copy">Add a note about who this is — a nickname, a relationship, a detail worth keeping.</p>
            )}
            <button className="text-link" onClick={() => setEditOpen(true)}>Edit profile <Pencil size={12} /></button>
          </section>

          <section className="side-card">
            <h3><GitMerge size={15} /> Manage</h3>
            <button className="side-link" onClick={() => setMergeOpen(true)} disabled={!otherPeople.length}>
              <GitMerge size={14} /> Merge with another person
            </button>
            <button className="side-link side-link--danger" onClick={() => setDeleteOpen(true)}>
              <Trash2 size={14} /> Remove this person
            </button>
          </section>

          <p className="side-note">Removing or merging a person never deletes a photo or a file.</p>
        </aside>
      </div>

      <Modal
        open={editOpen}
        onClose={() => setEditOpen(false)}
        title="Edit profile"
        description="Names, colours and notes are just for you."
        size="sm"
        footer={
          <>
            <button className="btn btn--ghost" onClick={() => setEditOpen(false)}>Cancel</button>
            <button
              className="btn btn--primary"
              disabled={!name.trim() || !canEditSave || update.isPending}
              onClick={() => update.mutate({ name: name.trim(), color, notes })}
            >
              {update.isPending ? <Spinner size={15} /> : <Check size={15} />} Save
            </button>
          </>
        }
      >
        <Field label="Name">
          <input value={name} onChange={(event) => setName(event.target.value)} />
        </Field>
        <Field label="Colour">
          <div className="swatch-row">
            {personColors.map((swatch) => (
              <button
                key={swatch}
                type="button"
                className={cx('swatch', color === swatch && 'is-active')}
                style={{ background: swatch }}
                onClick={() => setColor(swatch)}
                aria-pressed={color === swatch}
                aria-label={`Use colour ${swatch}`}
              >
                {color === swatch ? <Check size={13} /> : null}
              </button>
            ))}
          </div>
        </Field>
        <Field label="Note" hint="Optional. Nickname, relationship, anything useful.">
          <textarea rows={3} value={notes} onChange={(event) => setNotes(event.target.value)} />
        </Field>
      </Modal>

      <Modal
        open={mergeOpen}
        onClose={() => setMergeOpen(false)}
        title="Merge people"
        description="Faces and references from this profile move into the chosen person. This cannot be undone automatically."
        size="sm"
        footer={
          <>
            <button className="btn btn--ghost" onClick={() => setMergeOpen(false)}>Cancel</button>
            <button
              className="btn btn--primary"
              disabled={!mergeTarget || merge.isPending}
              onClick={() => merge.mutate()}
            >
              {merge.isPending ? <Spinner size={15} /> : <GitMerge size={15} />} Merge
            </button>
          </>
        }
      >
        <div className="merge-list">
          {otherPeople.map((item) => (
            <button
              key={item.id}
              className={cx('merge-row', String(item.id) === mergeTarget && 'is-active')}
              onClick={() => setMergeTarget(String(item.id))}
            >
              <FaceImage src={coverUrl(item)} name={item.name} color={item.color} size={40} />
              <span>
                <strong>{item.name}</strong>
                <em>{plural(item.photo_count, 'photo')}</em>
              </span>
              {String(item.id) === mergeTarget ? <Check size={16} /> : null}
            </button>
          ))}
          {!otherPeople.length ? <p className="muted-copy">There is no one else to merge with yet.</p> : null}
        </div>
      </Modal>

      <Modal
        open={avatarOpen}
        onClose={() => setAvatarOpen(false)}
        title={`Choose profile photo for ${person.name}`}
        description="Pick any reference or detected face crop as their display picture across Dashboard and People."
        size="lg"
        footer={
          <>
            {(person.avatar_face_id || person.avatar_ref_id) ? (
              <button
                type="button"
                className="btn btn--ghost"
                disabled={setAvatar.isPending}
                onClick={() => setAvatar.mutate({})}
              >
                <RotateCcw size={14} /> Reset to auto
              </button>
            ) : null}
            <button
              type="button"
              className="btn btn--soft"
              disabled={uploading}
              onClick={() => {
                uploadTargetRef.current = 'avatar'
                fileRef.current?.click()
              }}
            >
              {uploading ? <Spinner size={14} /> : <Upload size={14} />} Upload photo
            </button>
            <button type="button" className="btn btn--ghost" onClick={() => setAvatarOpen(false)}>Close</button>
          </>
        }
      >
        <div className="avatar-picker">
          {refs.length ? (
            <div className="avatar-picker__group">
              <h3>References</h3>
              <div className="avatar-picker__grid">
                {refs.map((ref) => {
                  const active = person.avatar_ref_id === ref.id
                  return (
                    <button
                      key={`ref-${ref.id}`}
                      type="button"
                      className={cx('avatar-choice', active && 'is-active')}
                      aria-pressed={active}
                      aria-label={`Choose reference ${ref.id} as profile photo`}
                      onClick={() => setAvatar.mutate({ ref_id: ref.id })}
                    >
                      <img src={ref.crop_url} alt="" loading="lazy" />
                      {active ? <span className="avatar-choice__check"><Check size={12} /></span> : null}
                    </button>
                  )
                })}
              </div>
            </div>
          ) : null}

          {faces.length ? (
            <div className="avatar-picker__group">
              <h3>Known faces</h3>
              <div className="avatar-picker__grid">
                {faces.slice(0, 48).map((face) => {
                  const active = person.avatar_face_id === face.id
                  return (
                    <button
                      key={`face-${face.id}`}
                      type="button"
                      className={cx('avatar-choice', active && 'is-active')}
                      aria-pressed={active}
                      aria-label={`Choose face ${face.id} as profile photo`}
                      onClick={() => setAvatar.mutate({ face_id: face.id })}
                    >
                      <FaceImage src={face.face_url} name={person.name} color={person.color} size={88} rounded={false} />
                      {active ? <span className="avatar-choice__check"><Check size={12} /></span> : null}
                    </button>
                  )
                })}
              </div>
            </div>
          ) : null}

          {!refs.length && !faces.length ? (
            <EmptyState
              icon={Camera}
              title="No face crops yet"
              body="Upload a photo below to set their display picture right away."
              compact
            />
          ) : null}
        </div>
      </Modal>

      <ConfirmDialog
        open={deleteOpen}
        onClose={() => setDeleteOpen(false)}
        onConfirm={() => remove.mutate()}
        title={`Remove ${person.name}?`}
        body={
          <>
            Their shared profile and references are removed across libraries, and matched faces become unassigned. <strong>No photo or file is deleted.</strong>
          </>
        }
        confirmLabel="Remove person"
        tone="danger"
        busy={remove.isPending}
      />

      {lightbox !== null ? (
        <PhotoLightbox
          items={lightbox.items}
          index={lightbox.index}
          onIndexChange={(idx) => setLightbox((curr) => (curr ? { ...curr, index: idx } : null))}
          onClose={() => setLightbox(null)}
          libraryId={libraryId}
        />
      ) : null}
    </div>
  )
}
