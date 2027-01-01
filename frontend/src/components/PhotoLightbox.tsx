import { useEffect, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { Link } from 'react-router-dom'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import {
  AlertTriangle,
  Calendar,
  Camera,
  Check,
  ChevronLeft,
  ChevronRight,
  Copy,
  FolderOpen,
  Heart,
  Image as ImageIcon,
  Pencil,
  ScanFace,
  Sparkles,
  ThumbsDown,
  Users,
  X,
} from 'lucide-react'
import { api } from '../lib/api'
import type { Face, Person, PhotoDetail, PhotoItem } from '../lib/types'
import { formatBytes, formatDateTime, formatNumber } from '../lib/format'
import { useToast } from '../lib/toast'
import { FaceImage, Spinner, cx } from './ui'
import { useBodyScrollLock, useFocusTrap } from '../lib/useFocusTrap'

export function PhotoLightbox({
  items,
  index,
  onIndexChange,
  onClose,
  libraryId,
}: {
  items: PhotoItem[]
  index: number
  onIndexChange: (index: number) => void
  onClose: () => void
  libraryId: number
}) {
  const item = items[index]
  const queryClient = useQueryClient()
  const toast = useToast()
  const [imageLoaded, setImageLoaded] = useState(false)
  const [picks, setPicks] = useState<Record<number, number | '__new__' | ''>>({})
  const [newNames, setNewNames] = useState<Record<number, string>>({})
  const [editingFaces, setEditingFaces] = useState<Record<number, boolean>>({})
  const [busyFace, setBusyFace] = useState<number | null>(null)
  const [favorite, setFavorite] = useState(item?.is_favorite ?? false)
  const dialogRef = useRef<HTMLDivElement>(null)
  useBodyScrollLock(Boolean(item))
  useFocusTrap(Boolean(item), dialogRef, onClose)

  const detailQuery = useQuery({
    queryKey: ['photo', item?.id],
    queryFn: () => api.get<PhotoDetail>(`/api/photos/${item!.id}`),
    enabled: Boolean(item),
  })
  const peopleQuery = useQuery({
    queryKey: ['people', libraryId],
    queryFn: () => api.get<{ people: Person[] }>(`/api/libraries/${libraryId}/people`),
  })

  const detail = detailQuery.data
  const people = useMemo(() => peopleQuery.data?.people ?? [], [peopleQuery.data])

  useEffect(() => {
    setImageLoaded(false)
    setFavorite(item?.is_favorite ?? false)
    setEditingFaces({})
    setPicks({})
    setNewNames({})
  }, [item?.id, item?.is_favorite])

  useEffect(() => {
    if (!detail) return
    setPicks((current) => {
      const next = { ...current }
      for (const face of detail.faces) {
        if (!(face.id in next)) {
          next[face.id] = face.person_id ?? ''
        }
      }
      return next
    })
  }, [detail])

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target
      if (!(target instanceof Node) || !dialogRef.current?.contains(target)) return
      if (target instanceof HTMLElement && target.closest('input, select, textarea, [contenteditable="true"]')) return
      if (event.key === 'ArrowLeft' && index > 0) onIndexChange(index - 1)
      if (event.key === 'ArrowRight' && index < items.length - 1) onIndexChange(index + 1)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [index, items.length, onIndexChange])

  if (!item) return null

  const invalidatePhoto = () => {
    queryClient.invalidateQueries({ queryKey: ['photo', item.id] })
    queryClient.invalidateQueries({ queryKey: ['photos'] })
    queryClient.invalidateQueries({ queryKey: ['people'] })
    queryClient.invalidateQueries({ queryKey: ['stats'] })
    queryClient.invalidateQueries({ queryKey: ['library'] })
    queryClient.invalidateQueries({ queryKey: ['albums'] })
  }

  const toggleFavorite = async () => {
    const next = !favorite
    setFavorite(next)
    try {
      await api.patch(`/api/photos/${item.id}`, { is_favorite: next })
      invalidatePhoto()
    } catch (error) {
      setFavorite(!next)
      toast.error('Could not update favorite', (error as Error).message)
    }
  }

  const confirmFace = async (face: Face) => {
    const pick = picks[face.id]
    const newName = (newNames[face.id] ?? '').trim()
    if (!pick || (pick === '__new__' && !newName)) return
    setBusyFace(face.id)
    try {
      await api.post(
        `/api/faces/${face.id}/confirm`,
        pick === '__new__' ? { new_name: newName } : { person_id: pick },
      )
      toast.success(pick === '__new__' ? `Named ${newName}` : 'Face confirmed')
      setEditingFaces((curr) => ({ ...curr, [face.id]: false }))
      setPicks((curr) => {
        const next = { ...curr }
        delete next[face.id]
        return next
      })
      setNewNames((curr) => {
        const next = { ...curr }
        delete next[face.id]
        return next
      })
      invalidatePhoto()
    } catch (error) {
      toast.error('Could not confirm face', (error as Error).message)
    } finally {
      setBusyFace(null)
    }
  }

  const rejectFace = async (face: Face) => {
    setBusyFace(face.id)
    try {
      await api.post('/api/faces/reject', { face_ids: [face.id] })
      toast.info('Marked as not this person')
      invalidatePhoto()
    } catch (error) {
      toast.error('Could not update face', (error as Error).message)
    } finally {
      setBusyFace(null)
    }
  }

  const copyPath = async () => {
    try {
      await navigator.clipboard.writeText(detail?.path ?? '')
      toast.success('Path copied')
    } catch {
      toast.error('Clipboard unavailable')
    }
  }

  return createPortal(
    <div ref={dialogRef} className="lightbox" role="dialog" aria-modal="true" aria-label={item.filename} tabIndex={-1}>
      <div className="lightbox__backdrop" onClick={onClose} />
      <div className="lightbox__stage">
        <button type="button" className="lightbox__close icon-btn" onClick={onClose} aria-label="Close">
          <X size={20} />
        </button>
        <button
          type="button"
          className="lightbox__nav lightbox__nav--prev"
          onClick={() => onIndexChange(index - 1)}
          disabled={index <= 0}
          aria-label="Previous photo"
        >
          <ChevronLeft size={24} />
        </button>
        <div className={cx('lightbox__image', !imageLoaded && 'is-loading')}>
          {!imageLoaded ? <Spinner size={24} /> : null}
          <img
            key={item.id}
            src={detail?.photo.preview_url ?? item.preview_url}
            alt={item.filename}
            onLoad={() => setImageLoaded(true)}
          />
        </div>
        <button
          type="button"
          className="lightbox__nav lightbox__nav--next"
          onClick={() => onIndexChange(index + 1)}
          disabled={index >= items.length - 1}
          aria-label="Next photo"
        >
          <ChevronRight size={24} />
        </button>
        <div className="lightbox__counter">{index + 1} / {items.length}</div>
      </div>

      <aside className="lightbox__panel">
        <header className="lightbox__head">
          <div>
            <span className="eyebrow">Photo details</span>
            <h2>{item.filename}</h2>
          </div>
          <button
            type="button"
            className={cx('favorite-btn', favorite && 'is-active')}
            onClick={toggleFavorite}
            aria-pressed={favorite}
            aria-label={favorite ? 'Remove favorite' : 'Add favorite'}
          >
            <Heart size={17} fill={favorite ? 'currentColor' : 'none'} />
          </button>
        </header>

        <div className="lightbox__meta">
          <span><Calendar size={14} /> {formatDateTime(item.taken_at)}</span>
          {item.width && item.height ? <span><ImageIcon size={14} /> {formatNumber(item.width)} × {formatNumber(item.height)}</span> : null}
          <span><FolderOpen size={14} /> {formatBytes(item.size)}</span>
          {detail?.camera ? <span><Camera size={14} /> {detail.camera}</span> : null}
        </div>

        <div className="lightbox__path">
          <code title={detail?.path}>{detail?.path ?? item.filename}</code>
          <button className="icon-btn" onClick={copyPath} aria-label="Copy path"><Copy size={14} /></button>
        </div>

        {item.people.length ? (
          <section className="lightbox__section">
            <h3><Users size={15} /> People</h3>
            <div className="chip-row">
              {item.people.map((person) => (
                <Link key={person.id} className="person-chip" to={`/l/${libraryId}/people/${person.id}`}>
                  <i style={{ background: person.color }} />
                  {person.name}
                </Link>
              ))}
            </div>
          </section>
        ) : null}

        {item.categories.length ? (
          <section className="lightbox__section">
            <h3><Sparkles size={15} /> Moments</h3>
            <div className="chip-row">
              {item.categories.map((category) => (
                <Link key={category.id} className="tag-chip" to={`/l/${libraryId}/photos?category_id=${category.id}`}>
                  {category.name}
                </Link>
              ))}
            </div>
          </section>
        ) : null}

        {detail?.duplicate_group ? (
          <section className="lightbox__section">
            <h3><Copy size={15} /> Duplicate group</h3>
            <div className="duplicate-strip">
              {detail.duplicate_group.members.map((member) => (
                <span key={member.id} className={cx('duplicate-strip__item', member.id === item.id && 'is-current')}>
                  <img src={member.thumb_small_url} alt="" />
                  <em>{member.dupe_status ?? 'member'}</em>
                </span>
              ))}
            </div>
            <Link className="text-link" to={`/l/${libraryId}/cleanup`}>Open cleanup <ChevronRight size={13} /></Link>
          </section>
        ) : null}

        <section className="lightbox__section lightbox__faces">
          <h3>
            <ScanFace size={15} /> Faces
            <span>{detail ? `${detail.face_count} detected` : '…'}</span>
          </h3>
          {detailQuery.isLoading ? <Spinner label="Reading faces…" /> : null}
          {detail?.faces.length ? (
            detail.faces.map((face) => (
              <div className="face-row" key={face.id}>
                <FaceImage src={face.face_url} name={face.candidate_name ?? ''} color={face.candidate_color} size={46} />
                <div className="face-row__copy">
                  <div className="face-row__name">
                    {face.match_status === 'review' ? (
                      <span className="dot-label dot-label--warn"><i /> Needs review</span>
                    ) : face.match_status === 'rejected' ? (
                      <span className="dot-label dot-label--muted"><i /> Dismissed</span>
                    ) : face.person_id ? (
                      <span className="dot-label dot-label--ok"><i /> {face.candidate_name ?? 'Known person'}</span>
                    ) : (
                      <span className="dot-label"><i /> Unknown face</span>
                    )}
                    {face.quality ? <em>{Math.round(face.quality * 100)}% quality</em> : null}
                  </div>
                  <div className="face-row__actions">
                    {face.match_status === 'review' || !face.person_id || editingFaces[face.id] ? (
                      <>
                        <select
                          value={picks[face.id] ?? ''}
                          onChange={(event) => {
                            const val = event.target.value
                            setPicks((current) => ({
                              ...current,
                              [face.id]: val === '__new__' ? '__new__' : val ? Number(val) : '',
                            }))
                          }}
                          aria-label="Assign face to person"
                        >
                          <option value="">Who is this?</option>
                          <option value="__new__">+ New person…</option>
                          {people.map((person) => (
                            <option key={person.id} value={person.id}>{person.name}</option>
                          ))}
                        </select>
                        {picks[face.id] === '__new__' ? (
                          <input
                            value={newNames[face.id] ?? ''}
                            onChange={(event) =>
                              setNewNames((current) => ({ ...current, [face.id]: event.target.value }))
                            }
                            onKeyDown={(event) => {
                              if (event.key === 'Enter') {
                                event.preventDefault()
                                void confirmFace(face)
                              }
                            }}
                            placeholder="New name"
                            aria-label="New person name"
                            style={{ minWidth: 96 }}
                          />
                        ) : null}
                        <button
                          className="btn btn--tiny btn--soft"
                          disabled={
                            !picks[face.id] ||
                            (picks[face.id] === '__new__' && !(newNames[face.id] ?? '').trim()) ||
                            busyFace === face.id
                          }
                          onClick={() => confirmFace(face)}
                        >
                          <Check size={12} /> Confirm
                        </button>
                      </>
                    ) : (
                      <button
                        type="button"
                        className="btn btn--tiny btn--ghost"
                        onClick={() => setEditingFaces((curr) => ({ ...curr, [face.id]: true }))}
                        title="Reassign person"
                        aria-label="Reassign person"
                      >
                        <Pencil size={12} />
                      </button>
                    )}
                    <button
                      type="button"
                      className="btn btn--tiny btn--ghost face-reject"
                      onClick={() => rejectFace(face)}
                      disabled={busyFace === face.id || face.match_status === 'rejected'}
                      title="Not this person"
                      aria-label="Not this person"
                    >
                      <ThumbsDown size={12} />
                    </button>
                  </div>
                </div>
              </div>
            ))
          ) : detail && !detail.faces.length ? (
            <p className="muted-copy">No faces in this photo.</p>
          ) : null}
        </section>

        {detail ? (
          <section className="lightbox__section lightbox__counts">
            <span><strong>{detail.recognized_count}</strong> recognised</span>
            <span><strong>{detail.unknown_face_count}</strong> unknown</span>
            <span><strong>{detail.body_count}</strong> bodies</span>
          </section>
        ) : null}

        {detailQuery.error ? (
          <div className="inline-alert"><AlertTriangle size={15} /> {(detailQuery.error as Error).message}</div>
        ) : null}
      </aside>
    </div>,
    document.body,
  )
}
