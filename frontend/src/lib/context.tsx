import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { api } from './api'
import type { Job, LibraryDetail, LibrarySummary, Stats, SystemInfo } from './types'
import { useToast } from './toast'
import { kindLabel } from './format'

interface JobsResponse {
  jobs: Job[]
  active: Job | null
}

interface LibraryContextValue {
  libraryId: number
  detail: LibraryDetail
  library: LibraryDetail['library']
  stats: Stats
  refresh: () => void
}

const LibraryContext = createContext<LibraryContextValue | null>(null)

export function LibraryProvider({ libraryId, children }: { libraryId: number; children: ReactNode }) {
  const detailQuery = useQuery({
    queryKey: ['library', libraryId],
    queryFn: () => api.get<LibraryDetail>(`/api/libraries/${libraryId}`),
  })
  const statsQuery = useQuery({
    queryKey: ['stats', libraryId],
    queryFn: () => api.get<Stats>(`/api/libraries/${libraryId}/stats`),
  })
  const queryClient = useQueryClient()

  const refresh = () => {
    queryClient.invalidateQueries({ queryKey: ['library', libraryId] })
    queryClient.invalidateQueries({ queryKey: ['stats', libraryId] })
  }

  if (detailQuery.isLoading || statsQuery.isLoading) {
    return (
      <div className="app-boot">
        <div className="app-boot__mark">◐</div>
        <p>Opening your library…</p>
      </div>
    )
  }
  if (detailQuery.error || !detailQuery.data || statsQuery.error || !statsQuery.data) {
    const error = (detailQuery.error ?? statsQuery.error) as Error | null
    return (
      <div className="app-boot app-boot--error">
        <h2>Could not open this library</h2>
        <p>{error?.message ?? 'The library may have been removed.'}</p>
        <a className="btn btn--primary" href="/welcome">Back to libraries</a>
      </div>
    )
  }

  const value: LibraryContextValue = {
    libraryId,
    detail: detailQuery.data,
    library: detailQuery.data.library,
    stats: statsQuery.data,
    refresh,
  }
  return <LibraryContext.Provider value={value}>{children}</LibraryContext.Provider>
}

export function useLibrary(): LibraryContextValue {
  const context = useContext(LibraryContext)
  if (!context) throw new Error('useLibrary must be used inside LibraryProvider')
  return context
}

interface JobContextValue {
  job: Job | null
  connected: boolean
}

const JobContext = createContext<JobContextValue>({ job: null, connected: false })

const TERMINAL_STATUSES = new Set(['done', 'failed', 'cancelled'])

export function JobProvider({ libraryId, children }: { libraryId: number; children: ReactNode }) {
  const queryClient = useQueryClient()
  const toast = useToast()
  const [job, setJob] = useState<Job | null>(null)
  const [connected, setConnected] = useState(false)
  const handled = useRef(new Set<number>())
  const seededLibrary = useRef<number | null>(null)
  const streamJobId = useRef<number | null>(null)

  const jobsQuery = useQuery({
    queryKey: ['active-job', libraryId],
    queryFn: () => api.get<JobsResponse>(`/api/libraries/${libraryId}/jobs?limit=5`),
    refetchInterval: (query) => {
      const data = query.state.data as JobsResponse | undefined
      return data?.active ? 3500 : 6000
    },
  })
  const refetchJobs = jobsQuery.refetch

  const completeJob = useCallback(
    (finished: Job) => {
      if (handled.current.has(finished.id)) return
      handled.current.add(finished.id)
      queryClient.invalidateQueries({
        predicate: (query) => query.queryKey[0] !== 'active-job',
      })
      if (finished.status === 'done') {
        if (finished.kind !== 'match') {
          toast.success(
            `${kindLabel(finished.kind)} complete`,
            finished.message && finished.message !== 'Finished' ? finished.message : undefined,
          )
        }
      } else if (finished.status === 'failed') {
        toast.error(`${kindLabel(finished.kind)} failed`, finished.error ?? 'Something went wrong.')
      }
    },
    [queryClient, toast],
  )

  useEffect(() => {
    setJob(null)
    streamJobId.current = null
    setConnected(false)
  }, [libraryId])

  const active = jobsQuery.data?.active ?? null

  useEffect(() => {
    const data = jobsQuery.data
    if (!data) return
    if (seededLibrary.current !== libraryId) {
      seededLibrary.current = libraryId
      for (const item of data.jobs) {
        if (TERMINAL_STATUSES.has(item.status)) handled.current.add(item.id)
      }
      return
    }
    const newlyFinished = data.jobs.filter(
      (item) => TERMINAL_STATUSES.has(item.status) && !handled.current.has(item.id),
    )
    if (!newlyFinished.length) return
    for (const item of [...newlyFinished].reverse()) {
      completeJob(item)
    }
    setJob((current) => {
      if (!current) return current
      const updated = newlyFinished.find((item) => item.id === current.id)
      return updated ?? current
    })
  }, [jobsQuery.data, libraryId, completeJob])

  useEffect(() => {
    if (!active) return
    setJob((current) => {
      if (current && current.id === active.id && current.status === active.status && current.progress >= active.progress) {
        return current
      }
      return active
    })
  }, [active])

  useEffect(() => {
    if (!job || !['queued', 'running'].includes(job.status)) {
      setConnected(false)
      return
    }
    if (streamJobId.current === job.id) return
    streamJobId.current = job.id
    const source = new EventSource(`/api/jobs/${job.id}/events`)
    source.onopen = () => setConnected(true)
    source.onmessage = (event) => {
      try {
        const next = JSON.parse(event.data) as Job
        setConnected(true)
        setJob((current) => ({ ...(current ?? next), ...next }))
        if (TERMINAL_STATUSES.has(next.status)) {
          source.close()
          streamJobId.current = null
          setConnected(false)
          completeJob(next)
          void refetchJobs()
        }
      } catch {
        // ignore malformed event
      }
    }
    source.onerror = () => {
      setConnected(false)
    }
    return () => {
      source.close()
      streamJobId.current = null
      setConnected(false)
    }
  }, [job?.id, job?.status, completeJob, refetchJobs])

  const activeJobRunning = Boolean(job && ['queued', 'running'].includes(job.status))
  const lastLiveStage = useRef<string | null>(null)

  const invalidateLiveProgress = useCallback(() => {
    queryClient.invalidateQueries({ queryKey: ['library', libraryId] })
    queryClient.invalidateQueries({ queryKey: ['libraries'] })
    queryClient.invalidateQueries({ queryKey: ['stats', libraryId] })
    queryClient.invalidateQueries({ queryKey: ['constellation', libraryId] })
    queryClient.invalidateQueries({ queryKey: ['albums', libraryId] })
    queryClient.invalidateQueries({ queryKey: ['photos', libraryId] })
  }, [queryClient, libraryId])

  useEffect(() => {
    if (!activeJobRunning) {
      lastLiveStage.current = null
      return
    }
    const timer = window.setInterval(invalidateLiveProgress, 1500)
    return () => window.clearInterval(timer)
  }, [activeJobRunning, invalidateLiveProgress])

  useEffect(() => {
    if (!activeJobRunning || !job?.stage) return
    if (lastLiveStage.current !== job.stage) {
      lastLiveStage.current = job.stage
      invalidateLiveProgress()
    }
  }, [activeJobRunning, job?.stage, invalidateLiveProgress])

  const value = useMemo<JobContextValue>(
    () => ({
      job: job && ['queued', 'running'].includes(job.status) ? job : null,
      connected,
    }),
    [job, connected],
  )

  return <JobContext.Provider value={value}>{children}</JobContext.Provider>
}

export function useJob(): JobContextValue {
  return useContext(JobContext)
}

export function useLibraries() {
  return useQuery({
    queryKey: ['libraries'],
    queryFn: () => api.get<{ libraries: LibrarySummary[] }>('/api/libraries'),
  })
}

export function useSystem() {
  return useQuery({
    queryKey: ['system'],
    queryFn: () => api.get<SystemInfo>('/api/system'),
    staleTime: 60_000,
  })
}
