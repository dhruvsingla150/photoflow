import { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { useInfiniteQuery, useQuery } from '@tanstack/react-query'
import {
  ArrowLeft,
  ChevronDown,
  Copy,
  Heart,
  Images,
  ScanFace,
  Search,
  Sparkles,
  Users,
  X,
} from 'lucide-react'
import { api, qs } from '../lib/api'
import { useLibrary } from '../lib/context'
import type { Category, Person, PhotoPage } from '../lib/types'
import { formatBytes, formatNumber, plural } from '../lib/format'
import { coverUrl } from '../lib/covers'
import { iconFor } from '../lib/icons'
import { PhotoGrid } from '../components/PhotoGrid'
import { PhotoLightbox } from '../components/PhotoLightbox'
import { EmptyState, Spinner, cx } from '../components/ui'

const albumOptions = [
  { value: '', label: 'All photos' },
  { value: 'favorites', label: 'Favorites' },
  { value: 'review', label: 'Needs review' },
  { value: 'with_faces', label: 'With faces' },
  { value: 'other_people', label: 'Other people' },
  { value: 'no_people', label: 'No people' },
]

const sortOptions = [
  { value: 'taken_desc', label: 'Newest first' },
  { value: 'taken_asc', label: 'Oldest first' },
  { value: 'recent', label: 'Recently added' },
  { value: 'name', label: 'Filename' },
  { value: 'size', label: 'Largest' },
  { value: 'quality', label: 'Best face' },
]

export function GalleryPage() {
  const { libraryId, stats } = useLibrary()
  const [params, setParams] = useSearchParams()
  const [search, setSearch] = useState(params.get('q') ?? '')
  const [lightbox, setLightbox] = useState<number | null>(null)
  const sentinelRef = useRef<HTMLDivElement>(null)
  const pendingParamsRef = useRef<string | null>(null)

  const album = params.get('album') ?? ''
  const q = params.get('q') ?? ''
  const semantic = params.get('semantic') === '1'
  const sort = params.get('sort') ?? 'taken_desc'
  const personId = params.get('person_id') ?? ''
  const personIds = params.get('person_ids') ?? ''
  const personMode = params.get('person_mode') ?? 'any'
  const categoryId = params.get('category_id') ?? ''
  const start = params.get('start') ?? ''
  const end = params.get('end') ?? ''

  useEffect(() => {
    pendingParamsRef.current = null
    setSearch(params.get('q') ?? '')
  }, [params])

  const peopleQuery = useQuery({
    queryKey: ['people', libraryId],
    queryFn: () => api.get<{ people: Person[] }>(`/api/libraries/${libraryId}/people`),
  })
  const categoriesQuery = useQuery({
    queryKey: ['categories', libraryId],
    queryFn: () => api.get<{ categories: Category[] }>(`/api/libraries/${libraryId}/categories`),
  })

  const people = peopleQuery.data?.people ?? []
  const categories = categoriesQuery.data?.categories ?? []
  const selectedPeople = useMemo(() => {
    const ids = (personIds || personId).split(',').filter(Boolean).map(Number)
    return ids.map((id) => people.find((person) => person.id === id)).filter(Boolean) as Person[]
  }, [personId, personIds, people])
  const selectedCategory = categories.find((category) => String(category.id) === categoryId) ?? null

  const photosQuery = useInfiniteQuery({
    queryKey: ['photos', libraryId, { album, q, semantic, sort, personId, personIds, personMode, categoryId, start, end }],
    queryFn: ({ pageParam }) =>
      api.get<PhotoPage>(
        `/api/libraries/${libraryId}/photos${qs({
          page: pageParam,
          page_size: 60,
          album: album || null,
          q: semantic ? null : q || null,
          semantic_query: semantic ? q || null : null,
          sort,
          person_id: personId || null,
          person_ids: personIds || null,
          person_mode: personMode,
          category_id: categoryId || null,
          start: start || null,
          end: end || null,
        })}`,
      ),
    initialPageParam: 1,
    getNextPageParam: (lastPage) => (lastPage.page < lastPage.pages ? lastPage.page + 1 : undefined),
  })

  const photos = useMemo(() => photosQuery.data?.pages.flatMap((page) => page.items) ?? [], [photosQuery.data])
  const total = photosQuery.data?.pages[0]?.total ?? 0
  const totalBytes = photosQuery.data?.pages[0]?.total_bytes ?? 0

  useEffect(() => {
    const node = sentinelRef.current
    if (!node || !photosQuery.hasNextPage) return
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries[0]?.isIntersecting && !photosQuery.isFetchingNextPage) {
          void photosQuery.fetchNextPage()
        }
      },
      { rootMargin: '600px' },
    )
    observer.observe(node)
    return () => observer.disconnect()
  }, [photosQuery.hasNextPage, photosQuery.isFetchingNextPage, photosQuery.fetchNextPage, photos.length])

  const setFilter = (
    updates:
      | Record<string, string | null>
      | ((prev: URLSearchParams) => Record<string, string | null>),
  ) => {
    const base = pendingParamsRef.current ?? window.location.search
    const next = new URLSearchParams(base)
    const resolved = typeof updates === 'function' ? updates(next) : updates
    for (const [key, value] of Object.entries(resolved)) {
      if (value === null || value === '') next.delete(key)
      else next.set(key, value)
    }
    if (!('sort' in resolved) && next.get('sort') === 'taken_desc') next.delete('sort')
    const serialized = next.toString()
    if (serialized !== window.location.search.replace(/^\?/, '')) {
      pendingParamsRef.current = serialized
    }
    setParams(next, { replace: true })
  }

  const submitSearch = (event?: React.FormEvent) => {
    event?.preventDefault()
    setFilter({ q: search.trim() || null })
  }

  const setSearchMode = (mode: 'filename' | 'semantic') => {
    setFilter({ semantic: mode === 'semantic' ? '1' : null, q: search.trim() || null })
  }

  const selectAlbum = (nextAlbum: string) => {
    const bucketConflict = nextAlbum === 'review' || nextAlbum === 'other_people' || nextAlbum === 'no_people'
    setFilter((prev) => ({
      album: nextAlbum || null,
      person_id: bucketConflict ? null : prev.get('person_id'),
      person_ids: bucketConflict ? null : prev.get('person_ids'),
      category_id: bucketConflict ? null : prev.get('category_id'),
    }))
  }

  const selectPerson = (nextPersonId: string) => {
    setFilter((prev) => {
      const currentAlbum = prev.get('album') ?? ''
      const bucketConflict = currentAlbum === 'review' || currentAlbum === 'other_people' || currentAlbum === 'no_people'
      return {
        person_id: nextPersonId || null,
        person_ids: null,
        person_mode: nextPersonId ? (prev.get('person_mode') ?? null) : null,
        album: nextPersonId && bucketConflict ? null : (currentAlbum || null),
      }
    })
  }

  const clearAll = () => {
    pendingParamsRef.current = ''
    setSearch('')
    setParams(new URLSearchParams(), { replace: true })
  }

  const title = selectedPeople.length
    ? selectedPeople.map((person) => person.name).join(' + ')
    : selectedCategory
      ? selectedCategory.name
      : album === 'favorites'
        ? 'Favorites'
        : album === 'review'
          ? 'Needs a look'
          : album === 'with_faces'
            ? 'Photos with faces'
            : album === 'other_people'
            ? 'Other people'
            : album === 'no_people'
              ? 'No people'
              : album === 'duplicates'
                ? 'Duplicates'
                : q
                  ? `“${q}”`
                  : 'Your library'

  const semanticInfo = photosQuery.data?.pages[0]?.semantic_search
  const description = selectedPeople.length
    ? `${photosQuery.data?.pages[0]?.total ? plural(total, 'photo') : 'Photos'} ${personMode === 'exact' ? 'with only ' : 'featuring '}${selectedPeople.map((person) => person.name).join(' and ')}${personMode === 'exact' ? ' (no other faces)' : personMode === 'all' ? ' together' : ''}.`
    : selectedCategory
      ? selectedCategory.prompts[0] ?? `Photos that feel like ${selectedCategory.name.toLowerCase()}.`
      : album === 'favorites'
        ? 'The ones you keep coming back to.'
        : album === 'review'
          ? 'Four faces at a time are easier than a thousand. Confirm or dismiss below.'
          : q && semantic
            ? 'Ranked by what the photo looks like, not what the file is called.'
            : q
              ? 'Matching filenames in this library.'
              : 'Everything PhotoFlow has found, in one calm place.'

  const hasFilters = Boolean(album || q || semantic || personId || personIds || categoryId || start || end)
  const categoryIcon = selectedCategory ? iconFor(selectedCategory.icon) : null

  return (
    <div className="gallery-page">
      <header className="gallery-head">
        <div className="gallery-head__copy">
          {selectedPeople.length === 1 ? (
            <Link to={`/l/${libraryId}/people/${selectedPeople[0].id}`} className="back-link">
              <ArrowLeft size={14} /> Back to {selectedPeople[0].name}
            </Link>
          ) : selectedCategory ? (
            <Link to={`/l/${libraryId}/categories`} className="back-link">
              <ArrowLeft size={14} /> All moments
            </Link>
          ) : null}
          <div className="eyebrow">
            {selectedCategory && categoryIcon ? (
              <span className="eyebrow-with-icon" style={{ color: selectedCategory.color }}>
                {categoryIcon ? (() => { const Icon = categoryIcon; return <Icon size={13} /> })() : null}
                Moment
              </span>
            ) : selectedPeople.length ? (
              <><Users size={13} /> {personMode === 'exact' ? 'Solo only' : personMode === 'all' ? 'Together' : 'Person'}</>
            ) : album === 'favorites' ? (
              <><Heart size={13} /> Favorites</>
            ) : album === 'review' ? (
              <><ScanFace size={13} /> Review queue</>
            ) : album === 'duplicates' ? (
              <><Copy size={13} /> Duplicates</>
            ) : (
              <><Images size={13} /> {libraryId ? 'Library' : 'Photos'}</>
            )}
          </div>
          <div className="gallery-head__title-row">
            <h1>{title}</h1>
            {selectedPeople.length ? (
              <span className="gallery-head__avatars">
                {selectedPeople.map((person) => {
                  const avatar = coverUrl(person)
                  return (
                    <span key={person.id} className="mini-person" style={{ borderColor: person.color }}>
                      {avatar ? <img src={avatar} alt={person.name} /> : person.name[0]}
                    </span>
                  )
                })}
              </span>
            ) : null}
          </div>
          <p>{description}</p>
        </div>
        <div className="gallery-head__stats">
          <span><strong>{formatNumber(total)}</strong> photos</span>
          <span>{formatBytes(totalBytes)}</span>
          {stats.videos ? <span>{plural(stats.videos, 'video')} skipped</span> : null}
        </div>
      </header>

      <div className="gallery-toolbar">
        <div className="gallery-tabs" role="group" aria-label="Library view">
          {albumOptions.map((option) => {
            const active = option.value
              ? album === option.value
              : (!album && !selectedPeople.length && !selectedCategory)
            return (
              <button
                key={option.value}
                type="button"
                aria-pressed={active}
                className={cx('filter-pill', active && 'is-active')}
                onClick={() => selectAlbum(option.value)}
              >
                {option.label}
              </button>
            )
          })}
          {hasFilters && (
            <button type="button" className="filter-pill filter-pill--clear" onClick={clearAll}>
              <X size={12} /> Clear
            </button>
          )}
        </div>

        <div className="gallery-tools">
          <div className="search-mode" role="group" aria-label="Search mode">
            <button
              type="button"
              className={cx('search-mode__item', !semantic && 'is-active')}
              aria-pressed={!semantic}
              onClick={() => setSearchMode('filename')}
            >
              Filename
            </button>
            <button
              type="button"
              className={cx('search-mode__item', semantic && 'is-active')}
              aria-pressed={semantic}
              onClick={() => setSearchMode('semantic')}
            >
              <Sparkles size={12} /> Meaning
            </button>
          </div>
          <form className="search-box" onSubmit={submitSearch}>
            <Search size={15} />
            <input
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              placeholder={semantic ? 'Describe a scene or feeling…' : 'Search filenames…'}
              aria-label={semantic ? 'Search photos by visual meaning' : 'Search photos by filename'}
            />
            {search ? (
              <button type="button" className="search-box__clear" onClick={() => { setSearch(''); setFilter({ q: null }) }} aria-label="Clear search">
                <X size={13} />
              </button>
            ) : null}
          </form>
          {people.length ? (
            <label className="select-box">
              <select
                value={personIds ? '' : personId}
                onChange={(event) => selectPerson(event.target.value)}
                aria-label="Filter by person"
              >
                <option value="">{personIds ? `Multiple (${selectedPeople.length})` : 'Anyone'}</option>
                {people.map((person) => (
                  <option key={person.id} value={person.id}>{person.name}</option>
                ))}
              </select>
              <ChevronDown size={14} />
            </label>
          ) : null}
          <div className="date-range-filter" role="group" aria-label="Filter by date range">
            <label className="date-range-filter__field">
              <span>From</span>
              <input
                type="date"
                value={start}
                onChange={(event) => setFilter({ start: event.target.value || null })}
                aria-label="From date"
              />
            </label>
            <label className="date-range-filter__field">
              <span>To</span>
              <input
                type="date"
                value={end}
                onChange={(event) => setFilter({ end: event.target.value || null })}
                aria-label="To date"
              />
            </label>
          </div>
          {!semantic ? (
            <label className="select-box">
              <select value={sort} onChange={(event) => setFilter({ sort: event.target.value })} aria-label="Sort photos">
                {sortOptions.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}
              </select>
              <ChevronDown size={14} />
            </label>
          ) : null}
        </div>
      </div>

      {semantic && q ? (
        <div className="semantic-note" role="status">
          <Sparkles size={14} />
          {semanticInfo?.analyzed
            ? <>Best visual matches ({formatNumber(semanticInfo.matched)} found across {formatNumber(semanticInfo.analyzed)} analyzed photos).</>
            : <>This search needs SigLIP image embeddings. Run a Moments analysis from Settings first.</>}
        </div>
      ) : null}

      {selectedPeople.length ? (
        <div className="active-filter">
          <span>
            <Users size={14} />{' '}
            {personMode === 'exact'
              ? 'Solo shots only — no other faces in frame'
              : personMode === 'all'
                ? 'Showing photos with everyone selected'
                : 'Showing all photos featuring this person (including group shots)'}
          </span>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
            <button
              type="button"
              className={cx('filter-pill', personMode === 'any' && 'is-active')}
              onClick={() => setFilter({ person_mode: 'any' })}
            >
              With anyone
            </button>
            {selectedPeople.length > 1 ? (
              <button
                type="button"
                className={cx('filter-pill', personMode === 'all' && 'is-active')}
                onClick={() => setFilter({ person_mode: 'all' })}
              >
                Together
              </button>
            ) : null}
            <button
              type="button"
              className={cx('filter-pill', personMode === 'exact' && 'is-active')}
              onClick={() => setFilter({ person_mode: 'exact' })}
            >
              Solo only
            </button>
            <button type="button" onClick={() => setFilter({ person_id: null, person_ids: null, person_mode: null })}>
              <X size={13} /> Clear
            </button>
          </div>
        </div>
      ) : null}

      {photosQuery.isLoading ? (
        <PhotoGrid photos={[]} loading />
      ) : photosQuery.error ? (
        <EmptyState icon={Images} title="Could not load photos" body={(photosQuery.error as Error).message} />
      ) : photos.length ? (
        <>
          <PhotoGrid
            photos={photos}
            onOpen={(_, index) => setLightbox(index)}
          />
          <div ref={sentinelRef} className="gallery-sentinel">
            {photosQuery.isFetchingNextPage ? (
              <Spinner label="Loading more…" />
            ) : photosQuery.hasNextPage ? (
              <button className="btn btn--ghost" onClick={() => void photosQuery.fetchNextPage()}>Load more</button>
            ) : (
              <span>That’s all {formatNumber(total)} — end of this view.</span>
            )}
          </div>
        </>
      ) : (
        <EmptyState
          icon={q ? Search : album === 'favorites' ? Heart : selectedCategory ? Sparkles : Images}
          title={
            q && semantic
              ? 'No visual matches yet'
              : q
                ? 'No photos match that search'
                : album === 'favorites'
                  ? 'No favorites yet'
                  : album === 'review'
                    ? 'Nothing waiting for review'
                    : selectedCategory
                      ? 'No photos in this moment yet'
                      : 'No photos here'
          }
          body={
            semantic && semanticInfo && !semanticInfo.analyzed
              ? 'Run a Moments analysis from Settings to build the visual index, then try again.'
              : q && semantic
                ? 'Try a broader description, like “people at the beach” or “food on a table”.'
                : q
                  ? 'Try a shorter word or clear the search.'
                  : album === 'favorites'
                    ? 'Tap the heart on any photo to keep it close.'
                    : album === 'review'
                      ? 'Every face has been checked. Lovely.'
                      : selectedCategory
                        ? 'Try lowering the category threshold in Moments, or wait for the next analysis.'
                        : stats.photos
                          ? 'These filters are quiet. Try another view.'
                          : 'Add a library folder and start an analysis first.'
          }
          action={
            hasFilters ? <button className="btn btn--soft" onClick={clearAll}>Clear filters</button> : null
          }
        />
      )}

      {lightbox !== null ? (
        <PhotoLightbox
          items={photos}
          index={lightbox}
          onIndexChange={setLightbox}
          onClose={() => setLightbox(null)}
          libraryId={libraryId}
        />
      ) : null}
    </div>
  )
}
