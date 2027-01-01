import { useEffect, useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  Check,
  Copy,
  FolderOpen,
  FolderSearch,
  Layers,
  MoveRight,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Trash2,
  X,
} from 'lucide-react'
import { api, qs } from '../lib/api'
import { useJob, useLibrary } from '../lib/context'
import { useToast } from '../lib/toast'
import type { DuplicateGroup, LibrarySummary, PhotoItem } from '../lib/types'
import { formatBytes, formatShortDate, plural } from '../lib/format'
import { FolderPicker } from '../components/FolderPicker'
import { PhotoLightbox } from '../components/PhotoLightbox'
import {
  ConfirmDialog,
  EmptyState,
  Modal,
  PageHeader,
  Segmented,
  Spinner,
  cx,
} from '../components/ui'

type Kind = 'all' | 'exact' | 'near' | 'burst'
type Status = 'open' | 'cleaned' | 'ignored'

interface DuplicatesResponse {
  groups: DuplicateGroup[]
  total: number
  potential_saved_bytes: number
}

const kindCopy: Record<string, { label: string; blurb: string }> = {
  exact: { label: 'Exact copies', blurb: 'Byte-for-byte identical files.' },
  near: { label: 'Similar shots', blurb: 'Nearly the same frame, different exposure or crop.' },
  burst: { label: 'Burst sequences', blurb: 'Seconds apart — keep the sharpest.' },
  all: { label: 'All duplicates', blurb: 'Everything PhotoFlow thinks you can safely trim.' },
}

export function CleanupPage() {
  const { libraryId, library, stats } = useLibrary()
  const { job } = useJob()
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const toast = useToast()
  const isPastMode = (library.settings?.analysis_mode ?? 'past') === 'past'
  const [kind, setKind] = useState<Kind>('all')
  const [status, setStatus] = useState<Status>('open')
  const [selected, setSelected] = useState<Set<number>>(new Set())
  const [keepPicks, setKeepPicks] = useState<Record<number, number>>({})
  const [confirmOpen, setConfirmOpen] = useState(false)
  const [ignoreTarget, setIgnoreTarget] = useState<DuplicateGroup | null>(null)
  const [lightbox, setLightbox] = useState<{ photos: PhotoItem[]; index: number } | null>(null)
  const [scanFolderOpen, setScanFolderOpen] = useState(false)
  const [folderPath, setFolderPath] = useState('')
  const [pickerOpen, setPickerOpen] = useState(false)

  const dupesQuery = useQuery({
    queryKey: ['duplicates', libraryId, kind, status],
    queryFn: () =>
      api.get<DuplicatesResponse>(
        `/api/libraries/${libraryId}/duplicates${qs({ kind, status, limit: 60 })}`,
      ),
  })

  const groups = dupesQuery.data?.groups ?? []
  const openGroups = groups.filter((group) => group.status === 'open')
  const selectedGroups = useMemo(() => openGroups.filter((group) => selected.has(group.id)), [openGroups, selected])

  useEffect(() => {
    setSelected(new Set())
  }, [kind, status])

  const invalidate = () => {
    queryClient.invalidateQueries({ queryKey: ['duplicates'] })
    queryClient.invalidateQueries({ queryKey: ['stats'] })
    queryClient.invalidateQueries({ queryKey: ['photos'] })
    queryClient.invalidateQueries({ queryKey: ['library'] })
    queryClient.invalidateQueries({ queryKey: ['albums'] })
    queryClient.invalidateQueries({ queryKey: ['moves'] })
  }

  const setKeep = useMutation({
    mutationFn: ({ groupId, photoId }: { groupId: number; photoId: number }) =>
      api.patch(`/api/duplicates/groups/${groupId}`, { keep_photo_id: photoId }),
    onSuccess: (_data, variables) => {
      setKeepPicks((current) => ({ ...current, [variables.groupId]: variables.photoId }))
      invalidate()
      toast.success('Keeper updated')
    },
    onError: (error) => toast.error('Could not update keeper', (error as Error).message),
  })

  const ignore = useMutation({
    mutationFn: (groupId: number) => api.post(`/api/duplicates/groups/${groupId}/ignore`),
    onSuccess: () => {
      setIgnoreTarget(null)
      invalidate()
      toast.info('Group ignored', 'Those photos stay exactly where they are.')
    },
    onError: (error) => toast.error('Could not ignore group', (error as Error).message),
  })

  const move = useMutation({
    mutationFn: () =>
      api.post(`/api/libraries/${libraryId}/duplicates/move`, {
        group_ids: selectedGroups.length ? selectedGroups.map((group) => group.id) : null,
      }),
    onSuccess: () => {
      setConfirmOpen(false)
      setSelected(new Set())
      queryClient.invalidateQueries({ queryKey: ['active-job', libraryId] })
      toast.info('Cleanup started', 'Duplicate copies are being moved into the cleanup folder.')
    },
    onError: (error) => toast.error('Could not start cleanup', (error as Error).message),
  })

  const scanCurrent = useMutation({
    mutationFn: (mode?: 'exact_duplicates' | 'duplicates') => {
      const chosen = mode ?? (isPastMode ? 'exact_duplicates' : 'duplicates')
      return api.post(`/api/libraries/${libraryId}/duplicates/scan${qs({ mode: chosen })}`)
    },
    onSuccess: (_data, mode) => {
      const chosen = mode ?? (isPastMode ? 'exact_duplicates' : 'duplicates')
      queryClient.invalidateQueries({ queryKey: ['active-job', libraryId] })
      toast.info(
        chosen === 'exact_duplicates' ? 'Exact duplicate scan started' : 'Duplicate scan started',
        chosen === 'exact_duplicates'
          ? 'Checking file sizes and SHA-256 hashes for identical copies.'
          : 'Scanning files and grouping exact, near & burst copies.',
      )
    },
    onError: (error) => toast.error('Could not start duplicate scan', (error as Error).message),
  })

  const scanFolder = useMutation({
    mutationFn: (path: string) =>
      api.post<{ library: LibrarySummary; created: boolean }>('/api/duplicates/scan-folder', {
        folder_path: path.trim(),
      }),
    onSuccess: (data) => {
      setScanFolderOpen(false)
      setFolderPath('')
      queryClient.invalidateQueries({ queryKey: ['libraries'] })
      queryClient.invalidateQueries({ queryKey: ['active-job', data.library.id] })
      queryClient.invalidateQueries({ queryKey: ['duplicates'] })
      queryClient.invalidateQueries({ queryKey: ['stats'] })
      toast.info(
        'Duplicate scan started',
        `Checking ${data.library.name} for duplicates (no faces or SigLIP).`,
      )
      if (data.library.id !== libraryId) {
        navigate(`/l/${data.library.id}/cleanup`)
      }
    },
    onError: (error) => toast.error('Could not scan folder', (error as Error).message),
  })

  const toggleGroup = (groupId: number) => {
    setSelected((current) => {
      const next = new Set(current)
      if (next.has(groupId)) next.delete(groupId)
      else next.add(groupId)
      return next
    })
  }

  const selectAll = () => {
    if (selectedGroups.length === openGroups.length && openGroups.length > 0) {
      setSelected(new Set())
    } else {
      setSelected(new Set(openGroups.map((group) => group.id)))
    }
  }

  const allSelected = openGroups.length > 0 && selectedGroups.length === openGroups.length
  const selectedDuplicateCount = selectedGroups.reduce((sum, group) => sum + group.member_count - 1, 0)
  const selectedBytes = selectedGroups.reduce((sum, group) => sum + group.bytes_saved, 0)

  return (
    <div className="cleanup-page">
      <PageHeader
        eyebrow={<><ShieldCheck size={14} /> Safe duplicate cleanup</>}
        title="Tidy duplicate photos"
        description="PhotoFlow spots exact copies, near-identical shots, and bursts. Your selected keepers always stay put — extras move safely into a cleanup folder with full undo."
        actions={
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
            <button
              className="btn btn--soft"
              onClick={() => scanCurrent.mutate(isPastMode ? 'exact_duplicates' : 'duplicates')}
              disabled={scanCurrent.isPending || Boolean(job)}
            >
              {scanCurrent.isPending ? <Spinner size={15} /> : <RefreshCw size={15} />}
              {isPastMode ? 'Find exact duplicates' : 'Compute duplicates'}
            </button>
            {isPastMode ? (
              <button
                className="btn btn--ghost"
                onClick={() => scanCurrent.mutate('duplicates')}
                disabled={scanCurrent.isPending || Boolean(job)}
                title="Run perceptual pHash matching too (slower)"
              >
                <Sparkles size={15} /> Near + burst scan
              </button>
            ) : null}
            <button
              className="btn btn--ghost"
              onClick={() => setScanFolderOpen(true)}
              disabled={scanFolder.isPending}
            >
              <FolderSearch size={15} /> Scan another folder…
            </button>
            {openGroups.length ? (
              <button className="btn btn--soft" onClick={selectAll}>
                <Check size={15} /> {allSelected ? 'Clear selection' : 'Select all'}
              </button>
            ) : null}
          </div>
        }
      />

      <div className="cleanup-stats">
        <div>
          <span className="cleanup-stats__icon tone-moss"><Copy size={18} /></span>
          <div><strong>{stats.duplicate_groups}</strong><span>duplicate groups</span></div>
        </div>
        <div>
          <span className="cleanup-stats__icon tone-clay"><Layers size={18} /></span>
          <div><strong>{stats.duplicate_photos}</strong><span>extra copies</span></div>
        </div>
        <div>
          <span className="cleanup-stats__icon tone-blue"><Sparkles size={18} /></span>
          <div><strong>{formatBytes(stats.duplicate_saved_bytes)}</strong><span>potentially reclaimable</span></div>
        </div>
        <div className="cleanup-stats__note">
          <ShieldCheck size={15} />
          <span>Original keepers never move in this step.</span>
        </div>
      </div>

      <div className="cleanup-toolbar">
        <Segmented
          value={kind}
          onChange={setKind}
          label="Duplicate type"
          options={[
            { value: 'all', label: 'All' },
            { value: 'exact', label: 'Exact' },
            { value: 'near', label: 'Similar' },
            { value: 'burst', label: 'Burst' },
          ]}
        />
        <Segmented
          size="sm"
          value={status}
          onChange={setStatus}
          label="Cleanup status"
          options={[
            { value: 'open', label: 'Open' },
            { value: 'cleaned', label: 'Cleaned' },
            { value: 'ignored', label: 'Ignored' },
          ]}
        />
        <span className="cleanup-toolbar__hint">{kindCopy[kind].blurb}</span>
      </div>

      {dupesQuery.isLoading ? (
        <Spinner label="Reading duplicate groups…" />
      ) : groups.length ? (
        <div className="dupe-groups">
          {groups.map((group) => {
            const keepId = keepPicks[group.id] ?? group.recommended_photo_id
            const isSelected = selected.has(group.id)
            return (
              <article className={cx('dupe-group', group.members.length >= 4 && 'dupe-group--wide', isSelected && 'is-selected')} key={group.id}>
                <header className="dupe-group__head">
                  {group.status === 'open' ? (
                    <label className="dupe-check">
                      <input type="checkbox" checked={isSelected} onChange={() => toggleGroup(group.id)} aria-label={`Select group ${group.id}`} />
                      <span />
                    </label>
                  ) : null}
                  <div className="dupe-group__title">
                    <div>
                      <span className={`dupe-kind dupe-kind--${group.kind}`}>{kindCopy[group.kind]?.label ?? group.kind}</span>
                      <strong>Group #{group.id}</strong>
                    </div>
                    <span>{plural(group.member_count, 'photo')} · {formatBytes(group.bytes_saved)} to reclaim</span>
                  </div>
                  <div className="dupe-group__actions">
                    {group.status === 'open' ? (
                      <>
                        <button className="btn btn--tiny btn--ghost" onClick={() => setIgnoreTarget(group)}>
                          <X size={12} /> Ignore
                        </button>
                        <button className="btn btn--tiny btn--soft" onClick={() => { setSelected(new Set([group.id])); setConfirmOpen(true) }}>
                          <MoveRight size={12} /> Move extras
                        </button>
                      </>
                    ) : (
                      <span className="badge badge--muted">{group.status === 'cleaned' ? 'Cleaned up' : 'Ignored'}</span>
                    )}
                  </div>
                </header>

                <div className={cx('dupe-group__members', group.members.length === 2 && 'dupe-group__members--pair')}>
                  {group.members.map((member, memberIndex) => {
                    const isKeep = member.id === keepId
                    return (
                      <div
                        className={cx('dupe-member', isKeep && 'is-keep', member.dupe_status === 'moved' && 'is-moved')}
                        key={member.id}
                      >
                        <button
                          type="button"
                          className="dupe-member__image"
                          onClick={() => setLightbox({ photos: group.members as PhotoItem[], index: memberIndex })}
                        >
                          <img src={member.thumb_url} alt={`Open ${member.filename}`} loading="lazy" />
                          <span className={cx('dupe-member__badge', isKeep ? 'is-keep' : 'is-extra')}>
                            {isKeep ? <><Check size={11} /> Keep</> : <><MoveRight size={11} /> Extra</>}
                          </span>
                          {member.is_favorite ? <span className="dupe-member__fav" aria-hidden="true">♥</span> : null}
                        </button>
                        <div className="dupe-member__meta">
                          <span title={member.filename}>{formatShortDate(member.taken_at)} · {formatBytes(member.size)}</span>
                          {group.status === 'open' ? (
                            <label className={cx('keep-radio', isKeep && 'is-on')}>
                              <input
                                type="radio"
                                name={`keep-${group.id}`}
                                checked={isKeep}
                                onChange={() => setKeep.mutate({ groupId: group.id, photoId: member.id })}
                              />
                              <span>{isKeep ? 'Keeper' : 'Keep this'}</span>
                            </label>
                          ) : null}
                        </div>
                      </div>
                    )
                  })}
                </div>
              </article>
            )
          })}
        </div>
      ) : (
        <EmptyState
          icon={status === 'open' ? ShieldCheck : Copy}
          title={
            status === 'open'
              ? kind === 'all' ? 'Your library looks clean' : `No ${kindCopy[kind].label.toLowerCase()} waiting`
              : status === 'cleaned' ? 'No cleanup runs yet' : 'Nothing ignored'
          }
          body={
            status === 'open'
              ? 'No duplicate groups here yet. Run Compute duplicates on this library or point to any folder on disk.'
              : status === 'cleaned'
                ? 'Once you move duplicates, their groups appear here with a full trail.'
                : 'Ignored groups stay exactly where they are and won’t be suggested again.'
          }
          action={
            status === 'open' ? (
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, justifyContent: 'center' }}>
                <button
                  className="btn btn--primary"
                  onClick={() => scanCurrent.mutate(isPastMode ? 'exact_duplicates' : 'duplicates')}
                  disabled={scanCurrent.isPending || Boolean(job)}
                >
                  {scanCurrent.isPending ? <Spinner size={15} /> : <RefreshCw size={15} />}
                  {isPastMode ? 'Find exact duplicates' : 'Compute duplicates'}
                </button>
                {isPastMode ? (
                  <button
                    className="btn btn--soft"
                    onClick={() => scanCurrent.mutate('duplicates')}
                    disabled={scanCurrent.isPending || Boolean(job)}
                  >
                    <Sparkles size={15} /> Near + burst scan
                  </button>
                ) : null}
                <button
                  className="btn btn--soft"
                  onClick={() => setScanFolderOpen(true)}
                  disabled={scanFolder.isPending}
                >
                  <FolderSearch size={15} /> Point to another folder
                </button>
              </div>
            ) : undefined
          }
        />
      )}

      {selectedGroups.length ? (
        <div className="cleanup-actionbar is-active">
          <div className="cleanup-actionbar__copy">
            <strong>{plural(selectedGroups.length, 'group')} selected</strong>
            <span>{plural(selectedDuplicateCount, 'extra copy', 'extra copies')} · {formatBytes(selectedBytes)}</span>
          </div>
          <button
            className="btn btn--primary"
            disabled={move.isPending}
            onClick={() => setConfirmOpen(true)}
          >
            <Trash2 size={15} /> Move duplicate copies
          </button>
        </div>
      ) : null}

      <p className="cleanup-footnote">
        <Sparkles size={13} /> Duplicates move to <code>PhotoFlow Sorted / Duplicate cleanup</code> with a full undo history.
      </p>

      <ConfirmDialog
        open={confirmOpen}
        onClose={() => setConfirmOpen(false)}
        onConfirm={() => move.mutate()}
        title="Move duplicate copies?"
        body={
          <>
            <p>
              {plural(selectedDuplicateCount, 'extra copy', 'extra copies')} from{' '}
              {plural(selectedGroups.length, 'group')} will move into the cleanup folder.
              <strong> Keepers stay exactly where they are.</strong>
            </p>
            <p className="confirm-note">You can restore every move from the Folders page.</p>
          </>
        }
        confirmLabel="Move copies"
        busy={move.isPending}
      />

      <ConfirmDialog
        open={Boolean(ignoreTarget)}
        onClose={() => setIgnoreTarget(null)}
        onConfirm={() => ignoreTarget && ignore.mutate(ignoreTarget.id)}
        title="Ignore this group?"
        body="PhotoFlow will stop suggesting it. No files move."
        confirmLabel="Ignore group"
        busy={ignore.isPending}
      />

      {lightbox ? (
        <PhotoLightbox
          items={lightbox.photos}
          index={lightbox.index}
          onIndexChange={(index) => setLightbox((current) => current ? { ...current, index } : current)}
          onClose={() => setLightbox(null)}
          libraryId={libraryId}
        />
      ) : null}

      <Modal
        open={scanFolderOpen}
        onClose={() => setScanFolderOpen(false)}
        title="Find duplicates in any folder"
        description="Point PhotoFlow to any folder or repository on disk. It scans files and finds exact, similar, and burst duplicates without running face detection or SigLIP."
        size="md"
        footer={
          <>
            <button className="btn btn--ghost" onClick={() => setScanFolderOpen(false)} disabled={scanFolder.isPending}>
              Cancel
            </button>
            <button
              className="btn btn--primary"
              disabled={!folderPath.trim() || scanFolder.isPending}
              onClick={() => scanFolder.mutate(folderPath)}
            >
              {scanFolder.isPending ? <Spinner size={15} /> : <FolderSearch size={15} />}
              Scan for duplicates
            </button>
          </>
        }
      >
        <label className="field">
          <span className="field__label">Folder path</span>
          <div className="input-with-button">
            <input
              value={folderPath}
              placeholder="/home/you/Pictures/folder"
              onChange={(event) => setFolderPath(event.target.value)}
              spellCheck={false}
            />
            <button type="button" className="btn btn--soft btn--small" onClick={() => setPickerOpen(true)}>
              <FolderOpen size={15} /> Browse
            </button>
          </div>
          <span className="field__hint">Leaves original files untouched until you choose to move extras.</span>
        </label>
      </Modal>

      <FolderPicker
        open={pickerOpen}
        onClose={() => setPickerOpen(false)}
        initialPath={folderPath || library.root_path}
        title="Choose folder to scan for duplicates"
        description="Subfolders are scanned recursively for exact, near-duplicate, and burst images."
        onSelect={(path) => {
          setFolderPath(path)
          setPickerOpen(false)
        }}
      />
    </div>
  )
}
