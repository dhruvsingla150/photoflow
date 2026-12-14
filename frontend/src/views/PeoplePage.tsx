import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  ArrowRight,
  Check,
  ScanFace,
  Sparkles,
  UserPlus,
  Users,
  X,
} from 'lucide-react'
import { api } from '../lib/api'
import { useLibrary } from '../lib/context'
import { useToast } from '../lib/toast'
import type { Cluster, ClusterCoverage, Face, Person } from '../lib/types'
import { coverUrl } from '../lib/covers'
import { plural } from '../lib/format'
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
} from '../components/ui'

type Tab = 'people' | 'clusters' | 'review'

export function PeoplePage() {
  const { libraryId, stats } = useLibrary()
  const queryClient = useQueryClient()
  const navigate = useNavigate()
  const toast = useToast()
  const [tab, setTab] = useState<Tab>('people')
  const [addOpen, setAddOpen] = useState(false)
  const [name, setName] = useState('')
  const [activeCluster, setActiveCluster] = useState<Cluster | null>(null)
  const [ignoreCluster, setIgnoreCluster] = useState<Cluster | null>(null)

  const peopleQuery = useQuery({
    queryKey: ['people', libraryId],
    queryFn: () => api.get<{ people: Person[] }>(`/api/libraries/${libraryId}/people`),
  })
  const clustersQuery = useQuery({
    queryKey: ['clusters', libraryId],
    queryFn: () => api.get<{ clusters: Cluster[]; total: number; coverage?: ClusterCoverage }>(`/api/libraries/${libraryId}/clusters`),
  })
  const reviewQuery = useQuery({
    queryKey: ['review-faces', libraryId],
    queryFn: () => api.get<{ items: Face[]; total: number }>(`/api/libraries/${libraryId}/faces/review?limit=60`),
    enabled: tab === 'review',
  })

  const people = peopleQuery.data?.people ?? []
  const clusters = clustersQuery.data?.clusters ?? []
  const coverage = clustersQuery.data?.coverage
  const reviewFaces = reviewQuery.data?.items ?? []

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
    mutationFn: (payload: { person_id?: number; new_name?: string }) =>
      api.post(`/api/clusters/assign`, {
        cluster_ids: activeCluster ? [activeCluster.id] : [],
        person_id: payload.person_id,
        new_name: payload.new_name,
        add_refs: true,
      }),
    onSuccess: () => {
      setActiveCluster(null)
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

  const activeSuggestion = activeCluster?.suggestion
  const [assignMode, setAssignMode] = useState<'existing' | 'new'>('existing')
  const [assignPerson, setAssignPerson] = useState('')
  const [assignName, setAssignName] = useState('')
  const [addRefs, setAddRefs] = useState(true)

  const openCluster = (cluster: Cluster) => {
    setActiveCluster(cluster)
    setAssignMode(cluster.suggestion ? 'existing' : 'existing')
    setAssignPerson(cluster.suggestion ? String(cluster.suggestion.person_id) : '')
    setAssignName('')
    setAddRefs(true)
  }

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
          <button className="btn btn--primary" onClick={() => setAddOpen(true)}>
            <UserPlus size={16} /> Add person
          </button>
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
              : 'Matches that were close but not certain. A quick yes or no helps a lot.'}
        </span>
      </div>

      {tab === 'people' ? (
        peopleQuery.isLoading ? (
          <div className="people-grid">
            {Array.from({ length: 8 }).map((_, index) => <span className="person-tile person-tile--skeleton" key={index} />)}
          </div>
        ) : people.length ? (
          <div className="people-grid">
            {people.map((person) => (
              <Link to={`/l/${libraryId}/people/${person.id}`} className="person-tile" key={person.id}>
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
            ))}
            <button className="person-tile person-tile--add" onClick={() => setAddOpen(true)}>
              <span><UserPlus size={22} /></span>
              <strong>Add a person</strong>
              <em>Give a face a name</em>
            </button>
          </div>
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
        reviewQuery.isLoading ? (
          <Spinner label="Gathering close matches…" />
        ) : reviewFaces.length ? (
          <>
            <div className="review-grid">
              {reviewFaces.map((face) => (
                <article className="review-face-card" key={face.id}>
                  <Link to={`/l/${libraryId}/photos`} className="review-face-card__image">
                    {face.photo_id ? (
                      <img src={`/api/media/photo/${face.photo_id}/thumb/512`} alt="" loading="lazy" />
                    ) : null}
                    <span className="review-face-card__crop">
                      <FaceImage src={face.face_url} name={face.candidate_name} color={face.candidate_color} size={62} />
                    </span>
                  </Link>
                  <div className="review-face-card__body">
                    <strong>{face.candidate_name ?? 'Unknown match'}</strong>
                    <span>Is this {face.candidate_name ?? 'person'}?</span>
                    <div className="review-face-card__actions">
                      <button
                        className="btn btn--tiny btn--soft"
                        disabled={!face.person_id || confirmReview.isPending}
                        onClick={() => confirmReview.mutate({ faceId: face.id, personId: face.person_id ?? undefined })}
                      >
                        <Check size={12} /> Yes
                      </button>
                      <button className="btn btn--tiny btn--ghost" onClick={() => rejectReview.mutate(face.id)}>
                        <X size={12} /> No
                      </button>
                    </div>
                  </div>
                </article>
              ))}
            </div>
            {reviewQuery.data && reviewQuery.data.total > reviewFaces.length ? (
              <p className="muted-copy center">Showing {reviewFaces.length} of {reviewQuery.data.total}. Confirm a few and the queue refreshes.</p>
            ) : null}
          </>
        ) : (
          <EmptyState icon={Check} title="Nothing to review" body="Every face is either confirmed or comfortably certain. Lovely." />
        )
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
        description={`${activeCluster?.size ?? 0} faces grouped together. Naming them teaches PhotoFlow to find this person everywhere.`}
        size="md"
        footer={
          <>
            <button className="btn btn--ghost" onClick={() => setActiveCluster(null)}>Cancel</button>
            <button
              className="btn btn--primary"
              disabled={
                assignCluster.isPending ||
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
              Confirm faces
            </button>
          </>
        }
      >
        {activeCluster ? (
          <div className="assign-panel">
            <div className="assign-panel__faces">
              {activeCluster.face_ids.slice(0, 8).map((faceId) => (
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
                  {people.map((person) => <option key={person.id} value={person.id}>{person.name}</option>)}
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
    </div>
  )
}
