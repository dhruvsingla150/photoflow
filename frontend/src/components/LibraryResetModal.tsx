import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import {
  FolderOpen,
  FolderPlus,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
} from 'lucide-react'
import { api } from '../lib/api'
import { useLibrary } from '../lib/context'
import { useToast } from '../lib/toast'
import { FolderPicker } from './FolderPicker'
import { Modal, Spinner, cx } from './ui'

export function LibraryResetModal({
  open,
  onClose,
}: {
  open: boolean
  onClose: () => void
}) {
  const { libraryId, library, stats } = useLibrary()
  const queryClient = useQueryClient()
  const toast = useToast()
  const navigate = useNavigate()
  const [clearPeople, setClearPeople] = useState(false)
  const [pickerOpen, setPickerOpen] = useState(false)
  const [runAfterReset, setRunAfterReset] = useState(false)

  useEffect(() => {
    if (open) {
      setRunAfterReset(false)
      setClearPeople(false)
    }
  }, [open])

  const invalidateAll = () => {
    queryClient.invalidateQueries({ queryKey: ['library', libraryId] })
    queryClient.invalidateQueries({ queryKey: ['libraries'] })
    queryClient.invalidateQueries({ queryKey: ['stats', libraryId] })
    queryClient.invalidateQueries({ queryKey: ['albums', libraryId] })
    queryClient.invalidateQueries({ queryKey: ['constellation', libraryId] })
    queryClient.invalidateQueries({ queryKey: ['photos', libraryId] })
    queryClient.invalidateQueries({ queryKey: ['people', libraryId] })
    queryClient.invalidateQueries({ queryKey: ['clusters', libraryId] })
    queryClient.invalidateQueries({ queryKey: ['review-faces', libraryId] })
    queryClient.invalidateQueries({ queryKey: ['duplicates', libraryId] })
    queryClient.invalidateQueries({ queryKey: ['categories', libraryId] })
    queryClient.invalidateQueries({ queryKey: ['taxonomy', libraryId] })
    queryClient.invalidateQueries({ queryKey: ['moves', libraryId] })
    queryClient.invalidateQueries({ queryKey: ['active-job', libraryId] })
  }

  const resetMutation = useMutation({
    mutationFn: async (scope: 'analysis' | 'photos') => {
      await api.post(`/api/libraries/${libraryId}/reset`, {
        scope,
        clear_people: scope === 'photos' && clearPeople,
      })
      if (runAfterReset) {
        const mode = library.settings.analysis_mode === 'past' ? 'past' : 'full'
        await api.post(`/api/libraries/${libraryId}/analyze`, { mode })
      }
    },
    onSuccess: (_, scope) => {
      invalidateAll()
      toast.success(
        scope === 'analysis' ? 'AI results reset to 0' : 'Scan cleared to 0',
        runAfterReset
          ? 'Fresh analysis started in the background.'
          : 'Ready whenever you click Analyze library.',
      )
      onClose()
    },
    onError: (err) => toast.error('Could not reset library', (err as Error).message),
  })

  const switchFolderMutation = useMutation({
    mutationFn: async ({ path, folderName }: { path: string; folderName: string }) => {
      await api.patch(`/api/libraries/${libraryId}`, {
        root_path: path,
        name: library.name === library.root_path.split('/').filter(Boolean).pop() ? folderName : library.name,
      })
      if (runAfterReset) {
        const mode = library.settings.analysis_mode === 'past' ? 'past' : 'full'
        await api.post(`/api/libraries/${libraryId}/analyze`, { mode })
      }
    },
    onSuccess: (_, vars) => {
      invalidateAll()
      toast.success(
        'Source folder updated',
        runAfterReset
          ? `Now scanning ${vars.folderName} cleanly.`
          : `Pointed library to ${vars.folderName}.`,
      )
      onClose()
    },
    onError: (err) => toast.error('Could not change folder', (err as Error).message),
  })

  const busy = resetMutation.isPending || switchFolderMutation.isPending

  return (
    <>
      <Modal
        open={open}
        onClose={onClose}
        title="Reset or switch photos"
        description={`Current library "${library.name}" has ${stats.photos.toLocaleString()} indexed photos (${stats.analyzed.toLocaleString()} analyzed).`}
        size="md"
        footer={
          <>
            <span className="reset-modal__safe">
              <ShieldCheck size={14} /> Original files on disk are never touched
            </span>
            <button className="btn btn--ghost" onClick={onClose} disabled={busy}>
              Close
            </button>
          </>
        }
      >
        <div className="reset-modal">
          <label className="check-row reset-modal__autostart">
            <input
              type="checkbox"
              checked={runAfterReset}
              onChange={(e) => setRunAfterReset(e.target.checked)}
              disabled={busy}
            />
            <span>
              <strong>Start scanning immediately after reset</strong>
              <em>Off by default — leave unchecked to go back to 0 without starting a job.</em>
            </span>
          </label>

          <div className="reset-cards">
            <div className="reset-card">
              <div className="reset-card__head">
                <span className="reset-card__icon tone-blue"><Sparkles size={16} /></span>
                <div>
                  <strong>Reset AI recognition only</strong>
                  <p>Clears detected faces, smart moment tags & duplicate groups so you can re-analyze with updated settings. Keeps indexed photos & named people.</p>
                </div>
              </div>
              <button
                className="btn btn--soft btn--small"
                disabled={busy || stats.photos === 0}
                onClick={() => resetMutation.mutate('analysis')}
              >
                {resetMutation.isPending && resetMutation.variables === 'analysis' ? <Spinner size={14} /> : <RotateCcw size={14} />}
                Reset AI results
              </button>
            </div>

            <div className="reset-card">
              <div className="reset-card__head">
                <span className="reset-card__icon tone-clay"><RefreshCw size={16} /></span>
                <div>
                  <strong>Clear scan back to 0</strong>
                  <p>Resets the scanned photo index back to 0 without starting a new job so you can review subfolders, limits, or start later.</p>
                </div>
              </div>
              <label className="reset-card__subcheck">
                <input
                  type="checkbox"
                  checked={clearPeople}
                  onChange={(e) => setClearPeople(e.target.checked)}
                  disabled={busy}
                />
                <span>Also delete unused people profiles created in this library</span>
              </label>
              <button
                className="btn btn--soft btn--small"
                disabled={busy}
                onClick={() => resetMutation.mutate('photos')}
              >
                {resetMutation.isPending && resetMutation.variables === 'photos' ? <Spinner size={14} /> : <RefreshCw size={14} />}
                Clear scan to 0
              </button>
            </div>

            <div className={cx('reset-card', 'reset-card--highlight')}>
              <div className="reset-card__head">
                <span className="reset-card__icon tone-moss"><FolderOpen size={16} /></span>
                <div>
                  <strong>Work on another photo folder</strong>
                  <p>Point this library to a different folder (e.g. just one event or person’s album), narrow down subfolders, or connect another library.</p>
                </div>
              </div>
              <div className="reset-card__actions">
                <button
                  className="btn btn--primary btn--small"
                  disabled={busy}
                  onClick={() => setPickerOpen(true)}
                >
                  {switchFolderMutation.isPending ? <Spinner size={14} /> : <FolderOpen size={14} />}
                  Pick different folder
                </button>
                <button
                  className="btn btn--soft btn--small"
                  disabled={busy}
                  onClick={() => {
                    onClose()
                    navigate(`/l/${libraryId}/settings`)
                  }}
                >
                  <SlidersHorizontal size={14} /> Choose subfolders / limit
                </button>
                <button
                  className="btn btn--ghost btn--small"
                  disabled={busy}
                  onClick={() => {
                    onClose()
                    navigate('/welcome')
                  }}
                >
                  <FolderPlus size={14} /> Add separate library
                </button>
              </div>
            </div>
          </div>
        </div>
      </Modal>

      <FolderPicker
        open={pickerOpen}
        onClose={() => setPickerOpen(false)}
        initialPath={library.root_path}
        title="Choose a different photo folder"
        description="Switching folders resets the previous scan index safely without deleting any files on disk."
        onSelect={(path, folderName) => switchFolderMutation.mutate({ path, folderName })}
      />
    </>
  )
}
