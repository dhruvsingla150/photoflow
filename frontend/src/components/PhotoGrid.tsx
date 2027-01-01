import { useEffect, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { AlertTriangle, Copy, Heart, ImageOff, Sparkles } from 'lucide-react'
import { api } from '../lib/api'
import type { PhotoItem } from '../lib/types'
import { formatShortDate } from '../lib/format'
import { cx } from './ui'

export function PhotoCard({
  photo,
  onOpen,
  size = 'md',
  showMeta = true,
}: {
  photo: PhotoItem
  onOpen?: (photo: PhotoItem) => void
  size?: 'sm' | 'md' | 'lg'
  showMeta?: boolean
}) {
  const [failed, setFailed] = useState(false)
  const queryClient = useQueryClient()
  const [favorite, setFavorite] = useState(photo.is_favorite)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    setFavorite(photo.is_favorite)
  }, [photo.is_favorite])

  const toggleFavorite = async (event: React.MouseEvent<HTMLButtonElement>) => {
    event.stopPropagation()
    if (busy) return
    setBusy(true)
    const next = !favorite
    setFavorite(next)
    try {
      await api.patch(`/api/photos/${photo.id}`, { is_favorite: next })
      queryClient.invalidateQueries({ queryKey: ['photos'] })
      queryClient.invalidateQueries({ queryKey: ['photo', photo.id] })
      queryClient.invalidateQueries({ queryKey: ['stats'] })
      queryClient.invalidateQueries({ queryKey: ['albums'] })
      queryClient.invalidateQueries({ queryKey: ['library'] })
    } catch {
      setFavorite(!next)
    } finally {
      setBusy(false)
    }
  }

  const person = photo.people[0]
  const category = photo.categories[0]

  return (
    <article className={cx('photo-card', `photo-card--${size}`, !photo.is_missing && failed && 'photo-card--broken')}>
      <button
        type="button"
        className="photo-card__open"
        onClick={() => onOpen?.(photo)}
        aria-label={`Open ${photo.filename}`}
      >
        <span
          className="photo-card__image"
          style={person ? { boxShadow: `inset 0 0 0 1px ${person.color}22` } : undefined}
        >
          {failed || photo.is_missing ? (
            <span className="photo-card__fallback">
              <ImageOff size={22} />
              <em>{photo.is_missing ? 'File missing' : 'No preview'}</em>
            </span>
          ) : (
            <img
              src={photo.thumb_url}
              alt=""
              loading="lazy"
              onError={() => setFailed(true)}
            />
          )}
        </span>

        {showMeta ? (
          <span className="photo-card__meta">
            <span className="photo-card__date">{formatShortDate(photo.taken_at)}</span>
            {person ? (
              <span className="photo-card__person">
                <i style={{ background: person.color }} />
                {person.name}
              </span>
            ) : category ? (
              <span className="photo-card__person photo-card__person--category">
                <Sparkles size={11} />
                {category.name}
              </span>
            ) : null}
          </span>
        ) : null}
      </button>

      <span className="photo-card__top">
        {photo.dupe_status === 'candidate' ? (
          <span className="photo-flag photo-flag--copy" title="Duplicate candidate"><Copy size={12} /> Duplicate</span>
        ) : null}
        {photo.analysis_status === 'error' ? (
          <span className="photo-flag photo-flag--error" title="Analysis error"><AlertTriangle size={12} /></span>
        ) : null}
        <span className="photo-card__spacer" />
        <button
          type="button"
          className={cx('photo-heart', favorite && 'is-active')}
          onClick={toggleFavorite}
          disabled={busy}
          aria-pressed={favorite}
          aria-label={favorite ? 'Remove favorite' : 'Add favorite'}
        >
          <Heart size={15} fill={favorite ? 'currentColor' : 'none'} />
        </button>
      </span>
    </article>
  )
}

export function PhotoGrid({
  photos,
  onOpen,
  loading,
  empty,
  size = 'md',
  className,
}: {
  photos: PhotoItem[]
  onOpen?: (photo: PhotoItem, index: number) => void
  loading?: boolean
  empty?: React.ReactNode
  size?: 'sm' | 'md' | 'lg'
  className?: string
}) {
  if (loading && !photos.length) {
    return (
      <div className={cx('photo-grid', `photo-grid--${size}`, className)}>
        {Array.from({ length: 12 }).map((_, index) => (
          <span className="photo-card photo-card--skeleton" key={index} />
        ))}
      </div>
    )
  }
  if (!photos.length) return <>{empty ?? null}</>
  return (
    <div className={cx('photo-grid', `photo-grid--${size}`, className)}>
      {photos.map((photo, index) => (
        <PhotoCard key={photo.id} photo={photo} onOpen={onOpen ? (item) => onOpen(item, index) : undefined} size={size} />
      ))}
    </div>
  )
}
