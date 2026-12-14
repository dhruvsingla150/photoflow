import { useEffect, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { ArrowUp, Check, Folder, HardDrive, Home, Loader2 } from 'lucide-react'
import { api, qs } from '../lib/api'
import type { FsListing } from '../lib/types'
import { Modal, Spinner, cx } from './ui'

export function FolderPicker({
  open,
  onClose,
  onSelect,
  title = 'Choose a folder',
  description = 'Pick the folder that holds your photos. Subfolders are included.',
  initialPath,
}: {
  open: boolean
  onClose: () => void
  onSelect: (path: string, name: string) => void
  title?: string
  description?: string
  initialPath?: string
}) {
  const [path, setPath] = useState<string | undefined>(initialPath)
  const [typed, setTyped] = useState('')
  const [warning, setWarning] = useState<string | null>(null)

  useEffect(() => {
    if (open) {
      setPath(initialPath)
      setWarning(null)
    }
  }, [open, initialPath])

  const listing = useQuery({
    queryKey: ['fs', path ?? 'home'],
    queryFn: () => api.get<FsListing>(`/api/fs/dirs${qs({ path })}`),
    enabled: open,
    retry: false,
  })

  useEffect(() => {
    if (listing.data?.current) setTyped(listing.data.current)
  }, [listing.data?.current])

  const go = (next: string) => {
    setWarning(null)
    setPath(next)
  }

  const submitTyped = () => {
    if (!typed.trim()) return
    go(typed.trim())
  }

  const select = () => {
    if (!listing.data) return
    const current = listing.data.current
    const name = current.split('/').filter(Boolean).pop() || current
    onSelect(current, name)
    onClose()
  }

  return (
    <Modal
      open={open}
      onClose={onClose}
      title={title}
      description={description}
      size="lg"
      className="folder-picker"
      footer={
        <>
          <span className="folder-picker__current">
            <Check size={14} />
            {listing.data?.current ?? 'Select a folder'}
          </span>
          <div className="folder-picker__actions">
            <button className="btn btn--ghost" onClick={onClose}>Cancel</button>
            <button className="btn btn--primary" onClick={select} disabled={!listing.data}>
              Use this folder
            </button>
          </div>
        </>
      }
    >
      <div className="folder-picker__path">
        <button
          className="icon-btn"
          onClick={() => listing.data?.parent && go(listing.data.parent)}
          disabled={!listing.data?.parent}
          aria-label="Parent folder"
        >
          <ArrowUp size={16} />
        </button>
        <input
          value={typed}
          onChange={(event) => setTyped(event.target.value)}
          onKeyDown={(event) => { if (event.key === 'Enter') submitTyped() }}
          spellCheck={false}
          aria-label="Folder path"
        />
        <button className="btn btn--soft btn--small" onClick={submitTyped}>Go</button>
      </div>

      <div className="folder-picker__quick">
        <button onClick={() => go(listing.data?.home || '~')}>
          <Home size={14} /> Home
        </button>
        {(listing.data?.quick ?? []).map((item) => (
          <button key={item.path} onClick={() => go(item.path)}>
            <HardDrive size={14} /> {item.name}
          </button>
        ))}
      </div>

      <div className="folder-picker__list">
        {listing.isLoading ? (
          <div className="folder-picker__loading"><Spinner label="Reading folders…" /></div>
        ) : listing.error ? (
          <div className="folder-picker__error">
            <p>{(listing.error as Error).message}</p>
            <button className="btn btn--soft btn--small" onClick={() => go(listing.data?.home || '~')}>Back home</button>
            {warning ? <span>{warning}</span> : null}
          </div>
        ) : listing.data?.entries.length ? (
          listing.data.entries.map((entry) => (
            <button
              key={entry.path}
              className={cx('folder-row', path === entry.path && 'is-current')}
              onClick={() => go(entry.path)}
              onDoubleClick={() => {
                onSelect(entry.path, entry.name)
                onClose()
              }}
            >
              <span className="folder-row__icon"><Folder size={18} /></span>
              <span className="folder-row__name">{entry.name}</span>
              <span className="folder-row__hint">Open</span>
            </button>
          ))
        ) : (
          <div className="folder-picker__empty">
            <Folder size={22} />
            <p>No subfolders here.</p>
            <span>You can still use this folder — photos inside it will be scanned.</span>
          </div>
        )}
      </div>
      {listing.isFetching && !listing.isLoading ? (
        <span className="folder-picker__fetching"><Loader2 size={12} className="spin" /> Updating…</span>
      ) : null}
    </Modal>
  )
}
