import { useState } from 'react'
import { ChevronDown, ChevronUp, Sparkles, Square } from 'lucide-react'
import { useJob } from '../lib/context'
import { api } from '../lib/api'
import { kindLabel, stageLabel } from '../lib/format'
import { useToast } from '../lib/toast'
import { ProgressBar, Spinner, cx } from './ui'

export function JobDock() {
  const { job, connected } = useJob()
  const [collapsed, setCollapsed] = useState(false)
  const [cancelling, setCancelling] = useState(false)
  const toast = useToast()

  if (!job) return null
  const value = Math.max(0, Math.min(1, job.progress || 0))

  const cancel = async () => {
    if (cancelling) return
    setCancelling(true)
    try {
      await api.post(`/api/jobs/${job.id}/cancel`)
      toast.info('Stopping after the current photo…')
    } catch (error) {
      toast.error('Could not cancel job', (error as Error).message)
    } finally {
      setCancelling(false)
    }
  }

  return (
    <aside className={cx('job-dock', collapsed && 'job-dock--collapsed')} aria-live="polite">
      <div className="job-dock__top">
        <span className="job-dock__icon">
          <Sparkles size={17} />
        </span>
        <div className="job-dock__copy">
          <span className="job-dock__eyebrow">
            {kindLabel(job.kind)}
            {connected ? <i className="live-dot" title="Live updates on" /> : <i className="live-dot live-dot--off" title="Reconnecting" />}
          </span>
          <strong>{job.status === 'queued' ? 'Waiting to start…' : stageLabel(job.stage)}</strong>
        </div>
        <span className="job-dock__pct">{Math.round(value * 100)}%</span>
        <button
          className="icon-btn job-dock__collapse"
          onClick={() => setCollapsed((current) => !current)}
          aria-label={collapsed ? 'Expand progress' : 'Collapse progress'}
        >
          {collapsed ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
        </button>
      </div>
      <div className="job-dock__body">
        <ProgressBar value={value} />
        <div className="job-dock__meta">
          <span>{job.message ?? 'Working through your library…'}</span>
          {job.total ? <span>{job.done.toLocaleString()} / {job.total.toLocaleString()}</span> : null}
        </div>
        <div className="job-dock__actions">
          <span className="job-dock__hint">You can keep browsing while this runs.</span>
          <button className="btn btn--tiny btn--ghost" onClick={cancel} disabled={cancelling || job.cancel_requested === 1}>
            {cancelling ? <Spinner size={13} /> : <Square size={12} />}
            {job.cancel_requested ? 'Stopping' : 'Stop'}
          </button>
        </div>
      </div>
    </aside>
  )
}
