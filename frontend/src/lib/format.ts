export function formatBytes(value: number | null | undefined, digits = 1): string {
  if (!value) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  const exp = Math.min(Math.floor(Math.log(value) / Math.log(1024)), units.length - 1)
  const amount = value / 1024 ** exp
  return `${amount.toFixed(exp === 0 ? 0 : digits)} ${units[exp]}`
}

export function formatNumber(value: number | null | undefined): string {
  return new Intl.NumberFormat('en-US').format(value ?? 0)
}

export function plural(count: number, single: string, pluralForm?: string): string {
  return `${formatNumber(count)} ${count === 1 ? single : pluralForm ?? `${single}s`}`
}

export function parseDate(value: string | null | undefined): Date | null {
  if (!value) return null
  const cleaned = value.replace(/^(\d{4}):(\d{2}):(\d{2})/, '$1-$2-$3')
  const isSqliteUtc = /^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$/.test(cleaned)
  const normalized = cleaned.includes('T')
    ? cleaned
    : `${cleaned.replace(' ', 'T')}${isSqliteUtc ? 'Z' : ''}`
  const date = new Date(normalized)
  return Number.isNaN(date.getTime()) ? null : date
}

export function formatDate(value: string | null | undefined): string {
  const date = parseDate(value)
  if (!date) return 'Undated'
  return date.toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' })
}

export function formatShortDate(value: string | null | undefined): string {
  const date = parseDate(value)
  if (!date) return '—'
  return date.toLocaleDateString('en-US', { month: 'short', day: 'numeric' })
}

export function formatDateTime(value: string | null | undefined): string {
  const date = parseDate(value)
  if (!date) return '—'
  return date.toLocaleString('en-US', {
    month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit',
  })
}

export function relativeTime(value: string | null | undefined): string {
  const date = parseDate(value)
  if (!date) return 'never'
  const diff = (Date.now() - date.getTime()) / 1000
  if (diff < 60) return 'just now'
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`
  if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`
  if (diff < 86400 * 30) return `${Math.floor(diff / 86400)}d ago`
  return date.toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' })
}

export function timeGreeting(): string {
  const hour = new Date().getHours()
  if (hour < 5) return 'Good night'
  if (hour < 12) return 'Good morning'
  if (hour < 18) return 'Good afternoon'
  return 'Good evening'
}

export function percent(value: number, total: number): number {
  if (!total) return 0
  return Math.max(0, Math.min(100, (value / total) * 100))
}

export function digits(value: number): string {
  return String(value).padStart(2, '0')
}

export function stageLabel(stage: string | null | undefined): string {
  if (!stage) return 'Working'
  const map: Record<string, string> = {
    scan: 'Scanning files',
    faces: 'Finding faces',
    bodies: 'Finding people',
    semantics: 'Understanding photos',
    tags: 'Tagging moments',
    duplicates: 'Grouping duplicates',
    clusters: 'Clustering faces',
    matching: 'Recognizing people',
    organize: 'Moving photos',
    cleanup: 'Cleaning up',
    undo: 'Restoring photos',
    done: 'Finished',
  }
  return map[stage] ?? stage.charAt(0).toUpperCase() + stage.slice(1)
}

export function kindLabel(kind: string): string {
  const map: Record<string, string> = {
    analyze: 'Analysis',
    organize: 'Organize',
    duplicates_move: 'Cleanup',
    undo: 'Undo',
    match: 'Rematch',
  }
  return map[kind] ?? kind
}

export function basename(path: string): string {
  const parts = path.split('/')
  return parts[parts.length - 1] || path
}

export function parentPath(path: string): string {
  const idx = path.lastIndexOf('/')
  return idx > 0 ? path.slice(0, idx) : '/'
}

export function initials(name: string): string {
  return name
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((part) => part[0]?.toUpperCase())
    .join('')
}
