import {
  useId,
  useRef,
  useState,
  type ButtonHTMLAttributes,
  type CSSProperties,
  type ReactNode,
} from 'react'
import { createPortal } from 'react-dom'
import { AlertTriangle, Loader2, X, type LucideIcon } from 'lucide-react'
import { initials } from '../lib/format'
import { useBodyScrollLock, useFocusTrap } from '../lib/useFocusTrap'

export function cx(...parts: Array<string | false | null | undefined>): string {
  return parts.filter(Boolean).join(' ')
}

export function Spinner({ size = 18, label }: { size?: number; label?: string }) {
  return (
    <span className="spinner" role="status" aria-label={label ?? 'Loading'}>
      <Loader2 size={size} className="spin" />
      {label ? <span>{label}</span> : null}
    </span>
  )
}

export function Skeleton({ className, style }: { className?: string; style?: CSSProperties }) {
  return <div className={cx('skeleton', className)} style={style} />
}

export function Badge({
  children,
  tone = 'neutral',
  className,
}: {
  children: ReactNode
  tone?: 'neutral' | 'accent' | 'success' | 'warn' | 'blue' | 'muted'
  className?: string
}) {
  return <span className={cx('badge', `badge--${tone}`, className)}>{children}</span>
}

export function IconButton({
  label,
  children,
  className,
  ...rest
}: ButtonHTMLAttributes<HTMLButtonElement> & { label: string; children: ReactNode }) {
  return (
    <button type="button" className={cx('icon-btn', className)} aria-label={label} title={label} {...rest}>
      {children}
    </button>
  )
}

export function ProgressBar({ value, max = 1, className }: { value: number; max?: number; className?: string }) {
  const pct = Math.max(0, Math.min(100, (value / max) * 100))
  return (
    <div className={cx('progress', className)} role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
      <span style={{ width: `${pct}%` }} />
    </div>
  )
}

export function ProgressRing({
  value,
  size = 72,
  stroke = 5,
  children,
}: {
  value: number
  size?: number
  stroke?: number
  children?: ReactNode
}) {
  const radius = (size - stroke) / 2
  const circumference = 2 * Math.PI * radius
  const offset = circumference * (1 - Math.max(0, Math.min(1, value)))
  return (
    <span className="progress-ring" style={{ width: size, height: size }}>
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`}>
        <circle cx={size / 2} cy={size / 2} r={radius} fill="none" stroke="currentColor" strokeOpacity={0.15} strokeWidth={stroke} />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke="currentColor"
          strokeWidth={stroke}
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={offset}
          transform={`rotate(-90 ${size / 2} ${size / 2})`}
          className="progress-ring__value"
        />
      </svg>
      <span className="progress-ring__label">{children}</span>
    </span>
  )
}

export function EmptyState({
  icon: Icon,
  title,
  body,
  action,
  compact,
}: {
  icon: LucideIcon
  title: string
  body?: string
  action?: ReactNode
  compact?: boolean
}) {
  return (
    <div className={cx('empty', compact && 'empty--compact')}>
      <span className="empty__icon"><Icon size={24} /></span>
      <h3>{title}</h3>
      {body ? <p>{body}</p> : null}
      {action ? <div className="empty__action">{action}</div> : null}
    </div>
  )
}

export function Modal({
  open,
  onClose,
  title,
  description,
  children,
  footer,
  size = 'md',
  className,
}: {
  open: boolean
  onClose: () => void
  title: string
  description?: string
  children: ReactNode
  footer?: ReactNode
  size?: 'sm' | 'md' | 'lg' | 'xl'
  className?: string
}) {
  const dialogRef = useRef<HTMLDivElement>(null)
  const titleId = useId()
  useBodyScrollLock(open)
  useFocusTrap(open, dialogRef, onClose)

  if (!open) return null
  return createPortal(
    <div className="modal-layer" role="presentation">
      <div className="modal-backdrop" onClick={onClose} />
      <div
        ref={dialogRef}
        className={cx('modal', `modal--${size}`, className)}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        tabIndex={-1}
      >
        <header className="modal__head">
          <div>
            <h2 id={titleId}>{title}</h2>
            {description ? <p>{description}</p> : null}
          </div>
          <IconButton label="Close" onClick={onClose}><X size={18} /></IconButton>
        </header>
        <div className="modal__body">{children}</div>
        {footer ? <footer className="modal__foot">{footer}</footer> : null}
      </div>
    </div>,
    document.body,
  )
}

export function ConfirmDialog({
  open,
  onClose,
  onConfirm,
  title,
  body,
  confirmLabel = 'Confirm',
  tone = 'primary',
  busy,
}: {
  open: boolean
  onClose: () => void
  onConfirm: () => void
  title: string
  body: ReactNode
  confirmLabel?: string
  tone?: 'primary' | 'danger'
  busy?: boolean
}) {
  return (
    <Modal
      open={open}
      onClose={onClose}
      title={title}
      size="sm"
      footer={
        <>
          <button className="btn btn--ghost" onClick={onClose} disabled={busy}>Cancel</button>
          <button className={cx('btn', tone === 'danger' ? 'btn--danger' : 'btn--primary')} onClick={onConfirm} disabled={busy}>
            {busy ? <Spinner size={16} /> : null}
            {confirmLabel}
          </button>
        </>
      }
    >
      <div className={cx('confirm-body', tone === 'danger' && 'confirm-body--danger')}>
        {tone === 'danger' ? <AlertTriangle size={20} /> : null}
        <div>{body}</div>
      </div>
    </Modal>
  )
}

export function Segmented<T extends string>({
  value,
  options,
  onChange,
  size = 'md',
  label = 'Options',
  className,
}: {
  value: T
  options: { value: T; label: string; count?: number }[]
  onChange: (value: T) => void
  size?: 'sm' | 'md'
  label?: string
  className?: string
}) {
  const listRef = useRef<HTMLDivElement>(null)
  const activeIndex = Math.max(0, options.findIndex((option) => option.value === value))

  const move = (nextIndex: number) => {
    if (!options[nextIndex]) return
    onChange(options[nextIndex].value)
    const buttons = listRef.current?.querySelectorAll<HTMLButtonElement>('[role="tab"]')
    buttons?.[nextIndex]?.focus()
  }

  return (
    <div
      ref={listRef}
      className={cx('segmented', `segmented--${size}`, className)}
      role="tablist"
      aria-label={label}
      aria-orientation="horizontal"
      onKeyDown={(event) => {
        if (event.key === 'ArrowRight' || event.key === 'ArrowDown') {
          event.preventDefault()
          move((activeIndex + 1) % options.length)
        } else if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') {
          event.preventDefault()
          move((activeIndex - 1 + options.length) % options.length)
        } else if (event.key === 'Home') {
          event.preventDefault()
          move(0)
        } else if (event.key === 'End') {
          event.preventDefault()
          move(options.length - 1)
        }
      }}
    >
      {options.map((option, optionIndex) => (
        <button
          key={option.value}
          type="button"
          role="tab"
          aria-selected={value === option.value}
          tabIndex={value === option.value ? 0 : optionIndex === activeIndex ? 0 : -1}
          className={cx('segmented__item', value === option.value && 'is-active')}
          onClick={() => onChange(option.value)}
        >
          {option.label}
          {typeof option.count === 'number' ? <span>{option.count.toLocaleString()}</span> : null}
        </button>
      ))}
    </div>
  )
}

export function Field({
  label,
  hint,
  children,
  htmlFor,
  className,
}: {
  label: string
  hint?: ReactNode
  children: ReactNode
  htmlFor?: string
  className?: string
}) {
  return (
    <label className={cx('field', className)} htmlFor={htmlFor}>
      <span className="field__label">{label}</span>
      {children}
      {hint ? <span className="field__hint">{hint}</span> : null}
    </label>
  )
}

export function RangeField({
  label,
  value,
  min,
  max,
  step,
  onChange,
  format,
  hint,
}: {
  label: string
  value: number
  min: number
  max: number
  step: number
  onChange: (value: number) => void
  format?: (value: number) => string
  hint?: string
}) {
  const id = useId()
  return (
    <div className="range-field">
      <div className="range-field__head">
        <label htmlFor={id}>{label}</label>
        <output>{format ? format(value) : value}</output>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
      />
      {hint ? <span className="field__hint">{hint}</span> : null}
    </div>
  )
}

export function Toggle({
  checked,
  onChange,
  label,
  description,
}: {
  checked: boolean
  onChange: (value: boolean) => void
  label: string
  description?: string
}) {
  return (
    <label className="toggle-row">
      <span className="toggle-row__copy">
        <strong>{label}</strong>
        {description ? <span>{description}</span> : null}
      </span>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        className={cx('toggle', checked && 'is-on')}
        onClick={() => onChange(!checked)}
      >
        <span />
      </button>
    </label>
  )
}

export function FaceImage({
  src,
  name,
  color,
  size = 44,
  className,
  rounded = true,
}: {
  src?: string | null
  name?: string | null
  color?: string | null
  size?: number
  className?: string
  rounded?: boolean
}) {
  const [failed, setFailed] = useState(false)
  const style = {
    width: size,
    height: size,
    borderRadius: rounded ? '50%' : Math.max(8, size * 0.22),
    background: color || 'var(--surface-2)',
  } as CSSProperties
  if (!src || failed) {
    return (
      <span className={cx('face-image face-image--fallback', className)} style={style} aria-hidden="true">
        {name ? initials(name) : ''}
      </span>
    )
  }
  return (
    <img
      src={src}
      alt={name ?? 'Person'}
      className={cx('face-image', className)}
      style={style}
      loading="lazy"
      onError={() => setFailed(true)}
    />
  )
}

export function PageHeader({
  eyebrow,
  title,
  description,
  actions,
  className,
}: {
  eyebrow?: ReactNode
  title: ReactNode
  description?: ReactNode
  actions?: ReactNode
  className?: string
}) {
  return (
    <header className={cx('page-header', className)}>
      <div className="page-header__copy">
        {eyebrow ? <div className="eyebrow">{eyebrow}</div> : null}
        <h1>{title}</h1>
        {description ? <div className="page-header__description">{description}</div> : null}
      </div>
      {actions ? <div className="page-header__actions">{actions}</div> : null}
    </header>
  )
}

export function SectionHeader({
  title,
  description,
  action,
}: {
  title: ReactNode
  description?: ReactNode
  action?: ReactNode
}) {
  return (
    <div className="section-header">
      <div>
        <h2>{title}</h2>
        {description ? <p>{description}</p> : null}
      </div>
      {action}
    </div>
  )
}
