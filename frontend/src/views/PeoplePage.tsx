import { useEffect, useMemo, useState } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  ArrowLeft,
  ArrowRight,
  ArrowUpDown,
  ArrowUpToLine,
  Check,
  RefreshCw,
  ScanFace,
  Sparkles,
  Star,
  UserPlus,
  Users,
  X,
} from 'lucide-react'
import { api, qs } from '../lib/api'
import { useLibrary } from '../lib/context'
import { useToast } from '../lib/toast'
import type { Cluster, ClusterCoverage, ClusterDetail, Face, Person, PhotoDetail, PhotoItem } from '../lib/types'
import { coverUrl } from '../lib/covers'
import { formatNumber, plural } from '../lib/format'
import { PhotoLightbox } from '../components/PhotoLightbox'
import {
  ConfirmDialog,
  EmptyState,
  FaceImage,
  Field,
  Modal,
  PageHeader,
  Segmented,
  Spinner,
  Toggle,
  cx,
} from '../components/ui'

type Tab = 'people' | 'clusters' | 'review'

export function PeoplePage() {
  const { libraryId, stats } = useLibrary()
  const queryClient = useQueryClient()
  const navigate = useNavigate()
  const [searchParams, setSearchParams] = useSearchParams()
  const toast = useToast()
  const initialTab = searchParams.get('tab')
  const [tab, setTabState] = useState<Tab>(
    initialTab === 'clusters' || initialTab === 'review' ? initialTab : 'people',
  )
  const setTab = (next: Tab) => {
    setTabState(next)
    setSearchParams((prev) => {
      const copy = new URLSearchParams(prev)
      if (next === 'people') copy.delete('tab')
      else copy.set('tab', next)
      return copy
    }, { replace: true })
  }
  useEffect(() => {
    const t = searchParams.get('tab')
    if (t === 'people' || t === 'clusters' || t === 'review') {
      setTabState(t)
    }
  }, [searchParams])
  const [addOpen, setAddOpen] = useState(false)
  const [name, setName] = useState('')
  const [activeCluster, setActiveCluster] = useState<Cluster | null>(null)
  const [excludedClusterFaces, setExcludedClusterFaces] = useState<Set<number>>(new Set())
  const [ignoreCluster, setIgnoreCluster] = useState<Cluster | null>(null)
  const [priorityMode, setPriorityMode] = useState(false)

  const [clusterLimit, setClusterLimit] = useState(40)
  const [reviewLimit, setReviewLimit] = useState(60)
  const [reviewPersonId, setReviewPersonId] = useState<string>('')
  const [selectedReviewIds, setSelectedReviewIds] = useState<Set<number>>(new Set())
  const [focusedReviewIdx, setFocusedReviewIdx] = useState(0)
  const [lightbox, setLightbox] = useState<{ items: PhotoItem[]; index: number } | null>(null)

  const peopleQuery = useQuery({
    queryKey: ['people', libraryId],
    queryFn: () => api.get<{ people: Person[] }>(`/api/libraries/${libraryId}/people`),
  })
  const clustersQuery = useQuery({
    queryKey: ['clusters', libraryId, clusterLimit],
    queryFn: () =>
      api.get<{ clusters: Cluster[]; total: number; coverage?: ClusterCoverage }>(
        `/api/libraries/${libraryId}/clusters?limit=${clusterLimit}`,
      ),
  })
  const clusterDetailQuery = useQuery({
    queryKey: ['cluster-detail', activeCluster?.id],
    queryFn: () => api.get<ClusterDetail>(`/api/clusters/${activeCluster!.id}`),
    enabled: Boolean(activeCluster),
  })
  const reviewQuery = useQuery({
    queryKey: ['review-faces', libraryId, reviewPersonId || 'all', reviewLimit],
    queryFn: () =>
      api.get<{ items: Face[]; total: number }>(
        `/api/libraries/${libraryId}/faces/review${qs({
          limit: reviewLimit,
          person_id: reviewPersonId || null,
        })}`,
      ),
    enabled: tab === 'review',
  })

  const people = peopleQuery.data?.people ?? []
  const clusters = clustersQuery.data?.clusters ?? []
  const coverage = clustersQuery.data?.coverage
  const reviewFaces = useMemo(() => reviewQuery.data?.items ?? [], [reviewQuery.data])
  const reviewTotal = reviewQuery.data?.total ?? 0

  useEffect(() => {
    setSelectedReviewIds((prev) => {
      if (!prev.size) return prev
      const valid = new Set(reviewFaces.map((f) => f.id))
      const next = new Set([...prev].filter((id) => valid.has(id)))
      return next.size === prev.size ? prev : next
    })
    if (focusedReviewIdx >= reviewFaces.length) {
      setFocusedReviewIdx(Math.max(0, reviewFaces.length - 1))
    }
  }, [reviewFaces, focusedReviewIdx])

  const invalidatePeople = () => {
    queryClient.invalidateQueries({ queryKey: ['people'] })
    queryClient.invalidateQueries({ queryKey: ['clusters'] })
    queryClient.invalidateQueries({ queryKey: ['review-faces'] })
    queryClient.invalidateQueries({ queryKey: ['stats'] })
    queryClient.invalidateQueries({ queryKey: ['library'] })
    queryClient.invalidateQueries({ queryKey: ['albums'] })
    queryClient.invalidateQueries({ queryKey: ['taxonomy'] })
  }

  const createPerson = useMutation({
    mutationFn: () => api.post<Person>(`/api/libraries/${libraryId}/people`, { name: name.trim() }),
    onSuccess: (person) => {
      setName('')
      setAddOpen(false)
      invalidatePeople()
      toast.success(`${person.name} added`, 'Upload a few reference photos to teach PhotoFlow their face.')
      navigate(`/l/${libraryId}/people/${person.id}`)
    },
    onError: (error) => toast.error('Could not add person', (error as Error).message),
  })

  const assignCluster = useMutation({
    mutationFn: async (payload: { person_id?: number; new_name?: string }) => {
      if (!activeCluster) return
      const detailFaces = clusterDetailQuery.data?.faces ?? []
      if (excludedClusterFaces.size === 0 || !detailFaces.length) {
        return api.post(`/api/clusters/assign`, {
          cluster_ids: [activeCluster.id],
          person_id: payload.person_id,
          new_name: payload.new_name,
          add_refs: true,
        })
      }
      const keptIds = detailFaces.map((f) => f.id).filter((id) => !excludedClusterFaces.has(id))
      if (!keptIds.length) {
        throw new Error('Keep at least one face in the cluster')
      }
      let targetPid = payload.person_id
      if (!targetPid && payload.new_name) {
        const created = await api.post<Person>(`/api/libraries/${libraryId}/people`, { name: payload.new_name })
        targetPid = created.id
      }
      await api.post('/api/faces/confirm', { face_ids: keptIds, person_id: targetPid })
      await api.post('/api/clusters/ignore', { cluster_ids: [activeCluster.id] })
      return { ok: true }
    },
    onSuccess: () => {
      setActiveCluster(null)
      setExcludedClusterFaces(new Set())
      invalidatePeople()
      toast.success('Faces named', 'PhotoFlow will use this to recognise them elsewhere.')
    },
    onError: (error) => toast.error('Could not name cluster', (error as Error).message),
  })

  const ignore = useMutation({
    mutationFn: (cluster: Cluster) =>
      api.post('/api/clusters/ignore', { cluster_ids: [cluster.id] }),
    onSuccess: () => {
      setIgnoreCluster(null)
      invalidatePeople()
      toast.info('Cluster dismissed', 'Its faces stay available for review.')
    },
    onError: (error) => toast.error('Could not ignore cluster', (error as Error).message),
  })

  const confirmReview = useMutation({
    mutationFn: ({ faceId, personId }: { faceId: number; personId?: number }) =>
      api.post(`/api/faces/${faceId}/confirm`, { person_id: personId }),
    onSuccess: () => {
      invalidatePeople()
      toast.success('Face confirmed')
    },
    onError: (error) => toast.error('Could not confirm face', (error as Error).message),
  })

  const rejectReview = useMutation({
    mutationFn: (faceId: number) => api.post('/api/faces/reject', { face_ids: [faceId] }),
    onSuccess: () => {
      invalidatePeople()
      toast.info('Dismissed', 'That face won’t be suggested for this person again.')
    },
    onError: (error) => toast.error('Could not dismiss face', (error as Error).message),
  })

  const batchConfirmReview = useMutation({
    mutationFn: async (facesToConfirm: Face[]) => {
      const byPerson = new Map<number, number[]>()
      for (const f of facesToConfirm) {
        if (!f.person_id) continue
        const list = byPerson.get(f.person_id) ?? []
        list.push(f.id)
        byPerson.set(f.person_id, list)
      }
      for (const [pid, ids] of byPerson.entries()) {
        await api.post('/api/faces/confirm', { face_ids: ids, person_id: pid })
      }
      return facesToConfirm.length
    },
    onSuccess: (count) => {
      setSelectedReviewIds(new Set())
      invalidatePeople()
      toast.success(`Confirmed ${count} face${count === 1 ? '' : 's'}`)
    },
    onError: (error) => toast.error('Could not confirm selected', (error as Error).message),
  })

  const batchRejectReview = useMutation({
    mutationFn: (ids: number[]) => api.post('/api/faces/reject', { face_ids: ids }),
    onSuccess: (_data, ids) => {
      setSelectedReviewIds(new Set())
      invalidatePeople()
      toast.info(`Dismissed ${ids.length} face${ids.length === 1 ? '' : 's'}`)
    },
    onError: (error) => toast.error('Could not dismiss selected', (error as Error).message),
  })

  const savePriorities = useMutation({
    mutationFn: (items: { person_id: number; priority: number }[]) =>
      api.post(`/api/people/priorities?library_id=${libraryId}`, { items }),
    onSuccess: () => {
      invalidatePeople()
    },
    onError: (error) => toast.error('Could not update priority', (error as Error).message),
  })

  const rescoreReview = useMutation({
    mutationFn: () =>
      api.post<{ promoted: number; review_cleared: number; review_remaining: number; updated_faces: number }>(
        `/api/libraries/${libraryId}/faces/rescore`,
      ),
    onSuccess: (res) => {
      invalidatePeople()
      queryClient.invalidateQueries({ queryKey: ['photos'] })
      queryClient.invalidateQueries({ queryKey: ['constellation'] })
      toast.success(
        'Feedback applied to queue',
        `${res.promoted} auto-matched · ${res.review_cleared} cleared from review · ${res.review_remaining} left`,
      )
    },
    onError: (error) => toast.error('Could not re-score queue', (error as Error).message),
  })

  const openReviewPhoto = async (face: Face) => {
    if (!face.photo_id) return
    try {
      const detail = await api.get<PhotoDetail>(`/api/photos/${face.photo_id}`)
      setLightbox({ items: [detail.photo], index: 0 })
    } catch (error) {
      toast.error('Could not open photo', (error as Error).message)
    }
  }

  useEffect(() => {
    if (tab !== 'review' || !reviewFaces.length || lightbox || activeCluster || addOpen || ignoreCluster) {
      return
    }
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null
      if (target?.closest('input, select, textarea, [contenteditable="true"]')) return
      const focused = reviewFaces[focusedReviewIdx]
      if (!focused) return
      if (event.key === 'ArrowRight') {
        event.preventDefault()
        setFocusedReviewIdx((idx) => Math.min(reviewFaces.length - 1, idx + 1))
      } else if (event.key === 'ArrowLeft') {
        event.preventDefault()
        setFocusedReviewIdx((idx) => Math.max(0, idx - 1))
      } else if ((event.key === 'y' || event.key === 'Y') && focused.person_id && !confirmReview.isPending) {
        event.preventDefault()
        confirmReview.mutate({ faceId: focused.id, personId: focused.person_id })
      } else if ((event.key === 'n' || event.key === 'N') && !rejectReview.isPending) {
        event.preventDefault()
        rejectReview.mutate(focused.id)
      } else if (event.key === ' ') {
        event.preventDefault()
        setSelectedReviewIds((prev) => {
          const next = new Set(prev)
          if (next.has(focused.id)) next.delete(focused.id)
          else next.add(focused.id)
          return next
        })
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [tab, reviewFaces, focusedReviewIdx, lightbox, activeCluster, addOpen, ignoreCluster, confirmReview, rejectReview])

  const prioritizedPeople = people.filter((p) => (p.priority ?? 0) > 0)

  const commitPriorityList = (nextOrdered: Person[], clearedIds: number[] = []) => {
    const items = [
      ...nextOrdered.map((p, idx) => ({
        person_id: p.id,
        priority: (nextOrdered.length - idx) * 10,
      })),
      ...clearedIds.map((pid) => ({ person_id: pid, priority: 0 })),
    ]
    savePriorities.mutate(items)
  }

  const togglePin = (person: Person) => {
    const isPinned = (person.priority ?? 0) > 0
    if (isPinned) {
      const remaining = prioritizedPeople.filter((p) => p.id !== person.id)
      commitPriorityList(remaining, [person.id])
      toast.info(`${person.name} returned to standard order`)
      return
    }
    commitPriorityList([...prioritizedPeople, person])
    toast.success(`${person.name} prioritized`)
  }

  const movePriority = (person: Person, direction: 'top' | 'up' | 'down') => {
    const idx = prioritizedPeople.findIndex((p) => p.id === person.id)
    if (idx === -1) {
      if (direction === 'top' || direction === 'up') {
        commitPriorityList([person, ...prioritizedPeople])
      }
      return
    }
    const next = [...prioritizedPeople]
    if (direction === 'top') {
      next.splice(idx, 1)
      next.unshift(person)
    } else if (direction === 'up' && idx > 0) {
      ;[next[idx - 1], next[idx]] = [next[idx], next[idx - 1]]
    } else if (direction === 'down' && idx < next.length - 1) {
      ;[next[idx + 1], next[idx]] = [next[idx], next[idx + 1]]
    } else {
      return
    }
    commitPriorityList(next)
  }

  const activeSuggestion = activeCluster?.suggestion
  const [assignMode, setAssignMode] = useState<'existing' | 'new'>('existing')
  const [assignPerson, setAssignPerson] = useState('')
  const [assignName, setAssignName] = useState('')
  const [addRefs, setAddRefs] = useState(true)

  const openCluster = (cluster: Cluster) => {
    setActiveCluster(cluster)
    setExcludedClusterFaces(new Set())
    setAssignMode('existing')
    setAssignPerson(cluster.suggestion ? String(cluster.suggestion.person_id) : '')
    setAssignName('')
    setAddRefs(true)
  }

  const toggleReviewSelect = (faceId: number) => {
    setSelectedReviewIds((prev) => {
      const next = new Set(prev)
      if (next.has(faceId)) next.delete(faceId)
      else next.add(faceId)
      return next
    })
  }

  const selectedReviewFaces = reviewFaces.filter((f) => selectedReviewIds.has(f.id))
  const modalClusterFaces = clusterDetailQuery.data?.faces ?? []
  const keptClusterCount = modalClusterFaces.length
    ? modalClusterFaces.filter((f) => !excludedClusterFaces.has(f.id)).length
    : activeCluster?.face_ids.length ?? 0

  const tabs: { value: Tab; label: string; count?: number }[] = [
    { value: 'people', label: 'People', count: people.length },
    { value: 'clusters', label: 'Suggested faces', count: clustersQuery.data?.total ?? 0 },
    { value: 'review', label: 'Needs review', count: stats.review_faces },
  ]

  return (
    <div className="people-page">
      <PageHeader
        eyebrow={<><Users size={14} /> People & face recognition</>}
        title="The people in your story"
        description="People profiles and references are shared across all your folders — name someone once and PhotoFlow recognizes them everywhere."
        actions={
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            {tab === 'review' ? (
              <button
                type="button"
                className="btn btn--soft"
                disabled={rescoreReview.isPending}
                onClick={() => rescoreReview.mutate()}
              >
                {rescoreReview.isPending ? <Spinner size={15} /> : <RefreshCw size={15} />}
                Re-score with feedback
              </button>
            ) : null}
            {tab === 'people' && people.length > 0 ? (
              <button
                type="button"
                className={priorityMode ? 'btn btn--primary' : 'btn btn--soft'}
                onClick={() => setPriorityMode((v) => !v)}
              >
                <ArrowUpDown size={15} /> {priorityMode ? 'Done prioritizing' : 'Set priority'}
              </button>
            ) : null}
            <button className="btn btn--primary" onClick={() => setAddOpen(true)}>
              <UserPlus size={16} /> Add person
            </button>
          </div>
        }
      />

      <div className="people-summary">
        <div><strong>{people.length}</strong><span>people</span></div>
        <div><strong>{stats.review_faces}</strong><span>faces to review</span></div>
        <div><strong>{clustersQuery.data?.total ?? 0}</strong><span>suggested groups</span></div>
        <div><strong>{stats.analyzed_pct}%</strong><span>library analyzed</span></div>
      </div>

      <div className="people-toolbar">
        <Segmented value={tab} options={tabs} onChange={setTab} label="People sections" />
        <span className="people-toolbar__hint">
          {tab === 'people'
            ? 'Profiles are shared across all library folders. Open a person to add references or map a destination folder.'
            : tab === 'clusters'
              ? 'Unnamed faces that appear together. Name one to teach the engine.'
              : 'Matches that were close but not certain. Use Y / N keys or select cards in bulk.'}
        </span>
      </div>

      {tab === 'people' ? (
        peopleQuery.isLoading ? (
          <div className="people-grid">
            {Array.from({ length: 8 }).map((_, index) => <span className="person-tile person-tile--skeleton" key={index} />)}
          </div>
        ) : people.length ? (
          <>
            {priorityMode ? (
              <div className="priority-banner">
                <span>
                  <Star size={14} />
                  <strong>Priority order</strong> — Starred people stay at the top across People, Dashboard, Needs review, and Suggested groups.
                </span>
                <button type="button" className="btn btn--tiny btn--soft" onClick={() => setPriorityMode(false)}>
                  <Check size={12} /> Done
                </button>
              </div>
            ) : null}
            <div className={`people-grid${priorityMode ? ' is-prioritizing' : ''}`}>
              {people.map((person) => {
                const prioIdx = prioritizedPeople.findIndex((p) => p.id === person.id)
                const isPinned = prioIdx >= 0
                return (
                  <article className={`person-tile${isPinned ? ' is-priority' : ''}`} key={person.id}>
                    <button
                      type="button"
                      className={`person-tile__pin${isPinned ? ' is-active' : ''}`}
                      disabled={savePriorities.isPending}
                      onClick={() => togglePin(person)}
                      title={isPinned ? 'Remove priority' : 'Prioritize person'}
                      aria-label={isPinned ? `Remove priority from ${person.name}` : `Prioritize ${person.name}`}
                    >
                      <Star size={11} fill={isPinned ? 'currentColor' : 'none'} />
                      {isPinned ? `#${prioIdx + 1}` : 'Pin'}
                    </button>
                    <Link to={`/l/${libraryId}/people/${person.id}`} className="person-tile__link">
                      <span className="person-tile__cover" style={{ background: `linear-gradient(160deg, ${person.color}33, ${person.color}0a)` }}>
                        <span className="person-tile__ring" style={{ borderColor: `${person.color}66` }}>
                          <FaceImage
                            src={coverUrl(person)}
                            name={person.name}
                            color={person.color}
                            size={124}
                            rounded={false}
                          />
                        </span>
                        {person.review_face_count ? <span className="person-tile__review">{person.review_face_count} to review</span> : null}
                      </span>
                      <span className="person-tile__body">
                        <strong>{person.name}</strong>
                        <span>{plural(person.photo_count, 'photo')}</span>
                        <em>
                          {person.mapped_folders?.length
                            ? `Folder: ${person.mapped_folders.map((m) => m.name).join(', ')}`
                            : (person.ref_count ? `${person.ref_count} reference${person.ref_count === 1 ? '' : 's'}` : 'No references yet')}
                        </em>
                      </span>
                      <span className="person-tile__arrow"><ArrowRight size={15} /></span>
                    </Link>
                    {priorityMode ? (
                      <div className="person-tile__priority-bar">
                        <div className="person-tile__priority-btns">
                          <button
                            type="button"
                            className="btn btn--tiny btn--soft"
                            disabled={savePriorities.isPending || prioIdx === 0}
                            onClick={() => movePriority(person, 'top')}
                            title="Move to #1"
                          >
                            <ArrowUpToLine size={11} /> Top
                          </button>
                          <button
                            type="button"
                            className="btn btn--tiny btn--ghost"
                            disabled={savePriorities.isPending || prioIdx <= 0}
                            onClick={() => movePriority(person, 'up')}
                            title="Move higher"
                            aria-label={`Move ${person.name} higher`}
                          >
                            <ArrowLeft size={11} />
                          </button>
                          <button
                            type="button"
                            className="btn btn--tiny btn--ghost"
                            disabled={savePriorities.isPending || !isPinned || prioIdx >= prioritizedPeople.length - 1}
                            onClick={() => movePriority(person, 'down')}
                            title="Move lower"
                            aria-label={`Move ${person.name} lower`}
                          >
                            <ArrowRight size={11} />
                          </button>
                        </div>
                        {isPinned ? (
                          <button
                            type="button"
                            className="btn btn--tiny btn--ghost"
                            disabled={savePriorities.isPending}
                            onClick={() => togglePin(person)}
                            title="Clear priority"
                            aria-label={`Clear priority for ${person.name}`}
                          >
                            <X size={11} />
                          </button>
                        ) : null}
                      </div>
                    ) : null}
                  </article>
                )
              })}
              <button className="person-tile person-tile--add" onClick={() => setAddOpen(true)}>
                <span><UserPlus size={22} /></span>
                <strong>Add a person</strong>
                <em>Give a face a name</em>
              </button>
            </div>
          </>
        ) : (
          <EmptyState
            icon={ScanFace}
            title="No people yet"
            body="Add someone you love and upload two or three photos. PhotoFlow will find them across the library."
            action={<button className="btn btn--primary" onClick={() => setAddOpen(true)}><UserPlus size={15} /> Add your first person</button>}
          />
        )
      ) : null}

      {tab === 'clusters' ? (
        clustersQuery.isLoading ? (
          <Spinner label="Looking at unnamed faces…" />
        ) : (
          <>
            {coverage && coverage.quality_faces > 0 ? (
              <div className="cluster-coverage">
                <Sparkles size={14} />
                <span>
                  Grouped <strong>{coverage.clustered_faces.toLocaleString()}</strong> of{' '}
                  <strong>{coverage.quality_faces.toLocaleString()}</strong> quality faces
                  {coverage.capped
                    ? ` from a ${coverage.cap.toLocaleString()}-face preview sample.`
                    : '.'}
                  {coverage.unclustered_faces
                    ? ` ${coverage.unclustered_faces.toLocaleString()} remain ungrouped and stay available in Other people.`
                    : ''}
                </span>
                <Link to={`/l/${libraryId}/photos?album=other_people`} className="cluster-coverage__link">
                  Other people <ArrowRight size={12} />
                </Link>
              </div>
            ) : null}
            {clusters.length ? (
              <>
                <div className="cluster-grid">
                  {clusters.map((cluster) => (
                    <article className="cluster-card" key={cluster.id}>
                      <div className="cluster-card__faces">
                        {cluster.face_ids.slice(0, 5).map((faceId, index) => (
                          <FaceImage key={faceId} src={`/api/media/face/${faceId}`} size={index === 0 ? 74 : 48} rounded={false} />
                        ))}
                        <span className="cluster-card__count">{cluster.size} faces</span>
                      </div>
                      <div className="cluster-card__body">
                        {cluster.suggestion ? (
                          <span className="cluster-suggestion">
                            <i style={{ background: cluster.suggestion.color }} />
                            Likely {cluster.suggestion.name} · {Math.round(cluster.suggestion.ratio * 100)}%
                          </span>
                        ) : (
                          <span className="cluster-suggestion cluster-suggestion--unknown"><Sparkles size={12} /> New face cluster</span>
                        )}
                        <div className="cluster-card__actions">
                          <button type="button" className="btn btn--soft btn--small" onClick={() => openCluster(cluster)}>
                            <Check size={13} /> Name these faces
                          </button>
                          <button type="button" className="btn btn--ghost btn--small" onClick={() => setIgnoreCluster(cluster)}>
                            <X size={13} /> Ignore
                          </button>
                        </div>
                      </div>
                    </article>
                  ))}
                </div>
                {(clustersQuery.data?.total ?? 0) > clusters.length ? (
                  <div className="review-grid__footer">
                    <span className="muted-copy">
                      Showing {formatNumber(clusters.length)} of {formatNumber(clustersQuery.data?.total ?? 0)} groups
                    </span>
                    <button
                      type="button"
                      className="btn btn--soft btn--small"
                      onClick={() => setClusterLimit((n) => Math.min(200, n + 40))}
                    >
                      Show more groups
                    </button>
                  </div>
                ) : null}
              </>
            ) : (
              <EmptyState
                icon={Sparkles}
                title="No suggested faces right now"
                body="When PhotoFlow spots the same unnamed face three or more times, it will gather them here for you."
                action={<button type="button" className="btn btn--soft" onClick={() => setTab('people')}>Manage people</button>}
              />
            )}
          </>
        )
      ) : null}

      {tab === 'review' ? (
        <>
          <div className="review-toolbar">
            <div className="review-toolbar__filters">
              <select
                value={reviewPersonId}
                onChange={(event) => {
                  setReviewPersonId(event.target.value)
                  setSelectedReviewIds(new Set())
                  setFocusedReviewIdx(0)
                }}
                aria-label="Filter review queue by person"
              >
                <option value="">All people ({formatNumber(stats.review_faces)})</option>
                {people.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name} ({p.review_face_count})
                  </option>
                ))}
              </select>
              {reviewFaces.length ? (
                <>
                  <button
                    type="button"
                    className="btn btn--ghost btn--tiny"
                    onClick={() => setSelectedReviewIds(new Set(reviewFaces.map((f) => f.id)))}
                  >
                    Select all
                  </button>
                  <button
                    type="button"
                    className="btn btn--ghost btn--tiny"
                    onClick={() =>
                      setSelectedReviewIds(
                        new Set(reviewFaces.filter((f) => (f.match_score ?? 0) >= 0.44).map((f) => f.id)),
                      )
                    }
                  >
                    Select ≥ 44%
                  </button>
                  {selectedReviewIds.size ? (
                    <button
                      type="button"
                      className="btn btn--ghost btn--tiny"
                      onClick={() => setSelectedReviewIds(new Set())}
                    >
                      Clear ({selectedReviewIds.size})
                    </button>
                  ) : null}
                </>
              ) : null}
            </div>
            <div className="review-toolbar__actions">
              {selectedReviewFaces.length ? (
                <>
                  <button
                    type="button"
                    className="btn btn--primary btn--small"
                    disabled={batchConfirmReview.isPending || batchRejectReview.isPending}
                    onClick={() => batchConfirmReview.mutate(selectedReviewFaces)}
                  >
                    {batchConfirmReview.isPending ? <Spinner size={13} /> : <Check size={13} />}
                    Confirm {selectedReviewFaces.length}
                  </button>
                  <button
                    type="button"
                    className="btn btn--soft btn--small"
                    disabled={batchConfirmReview.isPending || batchRejectReview.isPending}
                    onClick={() => batchRejectReview.mutate(selectedReviewFaces.map((f) => f.id))}
                  >
                    <X size={13} /> Dismiss {selectedReviewFaces.length}
                  </button>
                </>
              ) : (
                <span className="review-toolbar__kbd">Y Confirm · N Dismiss · ←/→ Step · Space Select</span>
              )}
            </div>
          </div>

          {reviewQuery.isLoading ? (
            <Spinner label="Gathering close matches…" />
          ) : reviewFaces.length ? (
            <>
              <div className="review-grid">
                {reviewFaces.map((face, idx) => {
                  const isSelected = selectedReviewIds.has(face.id)
                  const isFocused = idx === focusedReviewIdx
                  return (
                    <article
                      className={cx('review-face-card', isSelected && 'is-selected', isFocused && 'is-focused')}
                      key={face.id}
                      onClick={() => setFocusedReviewIdx(idx)}
                    >
                      <div className="review-face-card__media">
                        <label className="review-face-card__check" onClick={(e) => e.stopPropagation()}>
                          <input
                            type="checkbox"
                            checked={isSelected}
                            onChange={() => toggleReviewSelect(face.id)}
                            aria-label={`Select face ${face.id}`}
                          />
                        </label>
                        <button
                          type="button"
                          className="review-face-card__image"
                          onClick={() => void openReviewPhoto(face)}
                          title="Inspect full photo"
                        >
                          {face.photo_id ? (
                            <img src={`/api/media/photo/${face.photo_id}/thumb/512`} alt="" loading="lazy" />
                          ) : null}
                          <span className="review-face-card__crop">
                            <FaceImage src={face.face_url} name={face.candidate_name} color={face.candidate_color} size={62} />
                          </span>
                        </button>
                      </div>
                      <div className="review-face-card__body">
                        <strong>{face.candidate_name ?? 'Unknown match'}</strong>
                        <span>
                          {face.match_score != null ? `${Math.round(face.match_score * 100)}% · ` : ''}
                          Is this {face.candidate_name ?? 'person'}?
                        </span>
                        <div className="review-face-card__actions">
                          <button
                            type="button"
                            className="btn btn--tiny btn--soft"
                            disabled={!face.person_id || confirmReview.isPending}
                            onClick={() => confirmReview.mutate({ faceId: face.id, personId: face.person_id ?? undefined })}
                          >
                            <Check size={12} /> Yes
                          </button>
                          <button
                            type="button"
                            className="btn btn--tiny btn--ghost"
                            onClick={() => rejectReview.mutate(face.id)}
                          >
                            <X size={12} /> No
                          </button>
                        </div>
                      </div>
                    </article>
                  )
                })}
              </div>
              {reviewTotal > reviewFaces.length ? (
                <div className="review-grid__footer">
                  <span className="muted-copy">Showing {formatNumber(reviewFaces.length)} of {formatNumber(reviewTotal)}.</span>
                  {reviewLimit < 200 ? (
                    <button
                      type="button"
                      className="btn btn--soft btn--small"
                      onClick={() => setReviewLimit((n) => Math.min(200, n + 60))}
                    >
                      Show more
                    </button>
                  ) : null}
                </div>
              ) : null}
            </>
          ) : (
            <EmptyState icon={Check} title="Nothing to review" body="Every face is either confirmed or comfortably certain. Lovely." />
          )}
        </>
      ) : null}

      <Modal
        open={addOpen}
        onClose={() => setAddOpen(false)}
        title="Add a person"
        description="Give them a name now — reference photos come next."
        size="sm"
        footer={
          <>
            <button className="btn btn--ghost" onClick={() => setAddOpen(false)}>Cancel</button>
            <button
              className="btn btn--primary"
              disabled={!name.trim() || createPerson.isPending}
              onClick={() => createPerson.mutate()}
            >
              {createPerson.isPending ? <Spinner size={15} /> : null} Create person
            </button>
          </>
        }
      >
        <Field label="Name">
          <input
            autoFocus
            value={name}
            onChange={(event) => setName(event.target.value)}
            placeholder="e.g. Maanav, Mum, Riya"
            onKeyDown={(event) => { if (event.key === 'Enter' && name.trim()) createPerson.mutate() }}
          />
        </Field>
        <p className="modal-note"><Sparkles size={13} /> You can teach PhotoFlow with photos or existing faces on the next screen.</p>
      </Modal>

      <Modal
        open={Boolean(activeCluster)}
        onClose={() => setActiveCluster(null)}
        title="Who are these faces?"
        description={`${keptClusterCount} of ${activeCluster?.size ?? 0} faces selected. Click any face to exclude outliers before naming.`}
        size="md"
        footer={
          <>
            <button className="btn btn--ghost" onClick={() => setActiveCluster(null)}>Cancel</button>
            <button
              className="btn btn--primary"
              disabled={
                assignCluster.isPending ||
                keptClusterCount === 0 ||
                (assignMode === 'existing' ? !assignPerson : !assignName.trim())
              }
              onClick={() =>
                assignCluster.mutate(
                  assignMode === 'existing'
                    ? { person_id: Number(assignPerson) }
                    : { new_name: assignName.trim() },
                )
              }
            >
              {assignCluster.isPending ? <Spinner size={15} /> : <Check size={15} />}
              Confirm {keptClusterCount} faces
            </button>
          </>
        }
      >
        {activeCluster ? (
          <div className="assign-panel">
            <div className="assign-panel__faces">
              {modalClusterFaces.length
                ? modalClusterFaces.slice(0, 36).map((face) => {
                    const excluded = excludedClusterFaces.has(face.id)
                    return (
                      <button
                        key={face.id}
                        type="button"
                        className={cx('assign-face-toggle', excluded && 'is-excluded')}
                        onClick={() =>
                          setExcludedClusterFaces((prev) => {
                            const next = new Set(prev)
                            if (next.has(face.id)) next.delete(face.id)
                            else next.add(face.id)
                            return next
                          })
                        }
                        title={excluded ? 'Click to include face' : 'Click to exclude outlier'}
                        aria-pressed={!excluded}
                      >
                        <FaceImage src={face.face_url} size={64} rounded={false} />
                        {excluded ? <span className="assign-face-toggle__x"><X size={12} /></span> : null}
                      </button>
                    )
                  })
                : activeCluster.face_ids.slice(0, 8).map((faceId) => (
                    <FaceImage key={faceId} src={`/api/media/face/${faceId}`} size={68} rounded={false} />
                  ))}
            </div>
            {activeSuggestion ? (
              <div className="assign-suggestion">
                <span><i style={{ background: activeSuggestion.color }} /> {activeSuggestion.name}</span>
                <strong>{Math.round(activeSuggestion.ratio * 100)}% of these faces already look like this person.</strong>
              </div>
            ) : null}
            <Segmented
              size="sm"
              className="assign-mode"
              label="Assign target"
              value={assignMode}
              onChange={setAssignMode}
              options={[
                { value: 'existing', label: 'Existing person' },
                { value: 'new', label: 'New person' },
              ]}
            />
            {assignMode === 'existing' ? (
              <Field label="Person">
                <select value={assignPerson} onChange={(event) => setAssignPerson(event.target.value)}>
                  <option value="">Choose a person…</option>
                  {people.map((person) => (
                    <option key={person.id} value={person.id}>
                      {(person.priority ?? 0) > 0 ? `★ ${person.name}` : person.name}
                    </option>
                  ))}
                </select>
              </Field>
            ) : (
              <Field label="New person’s name">
                <input value={assignName} onChange={(event) => setAssignName(event.target.value)} placeholder="Name" autoFocus />
              </Field>
            )}
            <Toggle
              checked={addRefs}
              onChange={setAddRefs}
              label="Add the best faces as references"
              description="Recommended. Helps recognition stay accurate across ages and lighting."
            />
          </div>
        ) : null}
      </Modal>

      <ConfirmDialog
        open={Boolean(ignoreCluster)}
        onClose={() => setIgnoreCluster(null)}
        onConfirm={() => ignoreCluster && ignore.mutate(ignoreCluster)}
        title="Ignore this cluster?"
        body="Its faces remain in the library and available in review, but this group won’t be suggested again."
        confirmLabel="Ignore cluster"
        busy={ignore.isPending}
      />

      {lightbox ? (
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
