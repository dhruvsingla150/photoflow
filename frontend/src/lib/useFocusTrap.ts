import { useEffect, useRef, type RefObject } from 'react'

const FOCUSABLE = [
  'a[href]',
  'button:not([disabled])',
  'input:not([disabled]):not([type="hidden"])',
  'select:not([disabled])',
  'textarea:not([disabled])',
  '[contenteditable="true"]',
  '[tabindex]:not([tabindex="-1"])',
].join(',')

let trapCounter = 0
let scrollLocks = 0
let previousOverflow = ''
const trapStack: { id: symbol; container: HTMLElement }[] = []

function focusableElements(container: HTMLElement): HTMLElement[] {
  return Array.from(container.querySelectorAll<HTMLElement>(FOCUSABLE))
    .filter((element) => (
      !element.hasAttribute('inert')
      && element.getClientRects().length > 0
      && getComputedStyle(element).visibility !== 'hidden'
    ))
}

export function useFocusTrap<T extends HTMLElement>(
  open: boolean,
  containerRef: RefObject<T | null>,
  onEscape?: () => void,
  initialFocusRef?: RefObject<HTMLElement | null>,
) {
  const restoreRef = useRef<HTMLElement | null>(null)
  const escapeRef = useRef(onEscape)
  escapeRef.current = onEscape

  useEffect(() => {
    if (!open) return
    const container = containerRef.current
    if (!container) return
    trapCounter += 1
    const trapId = Symbol(`focus-trap-${trapCounter}`)
    trapStack.push({ id: trapId, container })
    restoreRef.current = document.activeElement instanceof HTMLElement
      ? document.activeElement
      : null

    const activeInside = document.activeElement instanceof HTMLElement
      && container.contains(document.activeElement)
    const initial = initialFocusRef?.current
      ?? (activeInside ? document.activeElement as HTMLElement : null)
      ?? focusableElements(container)[0]
      ?? container
    initial.focus({ preventScroll: true })
    let rafId = 0
    if (document.activeElement !== initial && !container.contains(document.activeElement)) {
      rafId = requestAnimationFrame(() => {
        const retryTarget = initialFocusRef?.current ?? focusableElements(container)[0] ?? container
        retryTarget.focus({ preventScroll: true })
      })
    }

    const onKeyDown = (event: KeyboardEvent) => {
      if (trapStack[trapStack.length - 1]?.id !== trapId) return
      if (event.key === 'Escape') {
        event.preventDefault()
        event.stopImmediatePropagation()
        escapeRef.current?.()
        return
      }
      if (event.key !== 'Tab') return
      const items = focusableElements(container)
      if (!items.length) {
        event.preventDefault()
        container.focus()
        return
      }
      const first = items[0]
      const last = items[items.length - 1]
      const current = document.activeElement
      if (event.shiftKey) {
        if (current === first || current === container || !container.contains(current)) {
          event.preventDefault()
          last.focus()
        }
      } else if (current === last || current === container || !container.contains(current)) {
        event.preventDefault()
        first.focus()
      }
    }

    document.addEventListener('keydown', onKeyDown, true)
    return () => {
      if (rafId) cancelAnimationFrame(rafId)
      document.removeEventListener('keydown', onKeyDown, true)
      const index = trapStack.findIndex((trap) => trap.id === trapId)
      if (index >= 0) trapStack.splice(index, 1)
      const restoreTarget = restoreRef.current
      restoreRef.current = null
      // Defer focus return until React finishes unmounting any sibling/parent dialogs in this commit.
      queueMicrotask(() => {
        const parent = trapStack[trapStack.length - 1]?.container
        if (restoreTarget?.isConnected && (!parent || parent.contains(restoreTarget))) {
          restoreTarget.focus({ preventScroll: true })
          return
        }
        if (parent?.isConnected) {
          const fallback = focusableElements(parent)[0] ?? parent
          fallback.focus({ preventScroll: true })
        }
      })
    }
  }, [open, containerRef, initialFocusRef])
}

export function useBodyScrollLock(open: boolean) {
  useEffect(() => {
    if (!open) return
    if (scrollLocks === 0) previousOverflow = document.body.style.overflow
    scrollLocks += 1
    document.body.style.overflow = 'hidden'
    return () => {
      scrollLocks = Math.max(0, scrollLocks - 1)
      if (scrollLocks === 0) document.body.style.overflow = previousOverflow
    }
  }, [open])
}
