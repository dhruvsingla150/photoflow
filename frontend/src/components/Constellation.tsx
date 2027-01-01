import { useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import {
  Folder,
  Globe,
  Pause,
  Play,
  RotateCcw,
  Sparkles,
  Users,
} from 'lucide-react'
import type { CategoryCard, ConstellationItem, OrbitFolder, PersonCard } from '../lib/types'
import { useTheme } from '../lib/theme'
import { formatNumber, plural } from '../lib/format'
import { cx } from './ui'

export type OrbitMode = 'folders' | 'people' | 'moments'

export interface OrbitDestination {
  key: string
  id: number
  name: string
  count: number
  color: string
  sampleUrls: string[]
  href: string
  subtitle?: string
}

interface SphereTile {
  slotIndex: number
  active: boolean
  item: ConstellationItem | null
  destKey: string | null
  basePos: THREE.Vector3
  baseScale: number
  rollOffset: number
  phaseOffset: number
  enterProgress: number
  donorCooldown: number
  screenX: number
  screenY: number
  screenPx: number
  worldZ: number
  visibleInFront: boolean
  mesh: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>
}

interface FlightTile {
  key: number
  item: ConstellationItem
  destKey: string
  slotIndex: number
  updateSlot: boolean
  progress: number
  duration: number
  settled: boolean
  settleTime: number
  startX: number
  startY: number
  startPx: number
  arcLift: number
  tiltSign: number
}

const SPHERE_TILES_MAX = 520
const SPHERE_TILES_EMPTY = 280
const FIB_PERM_STRIDE = 223 // coprime to 520 so progressive fill covers the whole sphere evenly
const MAX_DISTINCT_TEXTURES = 560
const MAX_CONCURRENT_IMAGE_LOADS = 8
const CELLS_PER_FOLDER = 10
const SETTLE_HOLD_SECONDS = 0.18

function createTileTexture(dark: boolean, img?: HTMLImageElement | null, subtleEmpty = false): THREE.CanvasTexture {
  const size = 64
  const r = 6
  const canvas = document.createElement('canvas')
  canvas.width = size
  canvas.height = size
  const ctx = canvas.getContext('2d')!

  ctx.clearRect(0, 0, size, size)
  ctx.save()
  ctx.beginPath()
  ctx.roundRect(1, 1, size - 2, size - 2, r)
  ctx.clip()

  if (img && img.width > 0 && img.height > 0) {
    const aspect = img.width / Math.max(1, img.height)
    let sw = img.width
    let sh = img.height
    let sx = 0
    let sy = 0
    if (aspect > 1) {
      sw = img.height
      sx = (img.width - sw) / 2
    } else if (aspect < 1) {
      sh = img.width
      sy = (img.height - sh) / 2
    }
    ctx.drawImage(img, sx, sy, sw, sh, 1, 1, size - 2, size - 2)
  } else {
    ctx.fillStyle = subtleEmpty
      ? dark
        ? 'rgba(148, 163, 184, 0.22)'
        : 'rgba(148, 163, 184, 0.24)'
      : dark
        ? '#1e293b'
        : '#e2e8f0'
    ctx.fillRect(1, 1, size - 2, size - 2)
  }
  ctx.restore()

  ctx.beginPath()
  ctx.roundRect(1, 1, size - 2, size - 2, r)
  ctx.lineWidth = 1.25
  ctx.strokeStyle = subtleEmpty
    ? dark
      ? 'rgba(148, 163, 184, 0.24)'
      : 'rgba(15, 23, 42, 0.08)'
    : dark
      ? 'rgba(255, 255, 255, 0.16)'
      : 'rgba(15, 23, 42, 0.09)'
  ctx.stroke()

  const tex = new THREE.CanvasTexture(canvas)
  tex.colorSpace = THREE.SRGBColorSpace
  tex.generateMipmaps = true
  tex.minFilter = THREE.LinearMipmapLinearFilter
  tex.magFilter = THREE.LinearFilter
  tex.needsUpdate = true
  return tex
}

function buildFibonacciPoint(index: number, total: number, radius: number): THREE.Vector3 {
  const golden = Math.PI * (3 - Math.sqrt(5))
  const y = 1 - ((index + 0.5) / Math.max(1, total)) * 2
  const rAtY = Math.sqrt(Math.max(0, 1 - y * y))
  const theta = golden * index
  return new THREE.Vector3(Math.cos(theta) * rAtY * radius, y * radius, Math.sin(theta) * rAtY * radius)
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / Math.max(0.0001, edge1 - edge0)))
  return t * t * (3 - 2 * t)
}

function drawCroppedFlightTile(
  ctx: CanvasRenderingContext2D,
  img: HTMLImageElement,
  cx: number,
  cy: number,
  size: number,
  angle: number,
  arch: number,
  alpha: number,
  dark: boolean,
) {
  if (alpha <= 0.01) return
  const half = size / 2
  const radius = arch > 0.05 ? Math.max(4, size * 0.13) : 5

  ctx.save()
  ctx.globalAlpha = alpha
  ctx.translate(cx, cy)
  ctx.rotate(angle)

  if (arch > 0.03) {
    ctx.save()
    ctx.shadowColor = dark ? `rgba(0, 0, 0, ${0.58 * arch})` : `rgba(15, 23, 42, ${0.24 * arch})`
    ctx.shadowBlur = 16 * arch
    ctx.shadowOffsetY = 8 * arch
    ctx.beginPath()
    ctx.roundRect(-half, -half, size, size, radius)
    ctx.fillStyle = dark ? '#0f172a' : '#ffffff'
    ctx.fill()
    ctx.restore()
  }

  ctx.save()
  ctx.beginPath()
  ctx.roundRect(-half, -half, size, size, radius)
  ctx.clip()

  const aspect = img.width / Math.max(1, img.height)
  let sw = img.width
  let sh = img.height
  let sx = 0
  let sy = 0
  if (aspect > 1) {
    sw = img.height
    sx = (img.width - sw) / 2
  } else if (aspect < 1) {
    sh = img.width
    sy = (img.height - sh) / 2
  }
  ctx.drawImage(img, sx, sy, sw, sh, -half, -half, size, size)
  ctx.restore()

  if (arch > 0.04) {
    ctx.beginPath()
    ctx.roundRect(-half, -half, size, size, radius)
    ctx.lineWidth = Math.max(0.6, 1.25 * arch)
    ctx.strokeStyle = dark
      ? `rgba(255, 255, 255, ${0.42 * arch})`
      : `rgba(255, 255, 255, ${0.72 * arch})`
    ctx.stroke()
  }

  ctx.restore()
}

export function Constellation({
  items,
  folders,
  people,
  categories,
  libraryId,
  libraryName,
  totalPhotos,
  analyzedPct,
  onOpenPhoto,
  onNavigateDestination,
  jobKind,
  jobStage,
  jobLabel,
}: {
  items: ConstellationItem[]
  folders: OrbitFolder[]
  people: PersonCard[]
  categories: CategoryCard[]
  libraryId: number
  libraryName: string
  totalPhotos: number
  analyzedPct: number
  onOpenPhoto?: (photoId: number) => void
  onNavigateDestination?: (href: string) => void
  jobKind?: string | null
  jobStage?: string | null
  jobLabel?: string | null
}) {
  const { resolved } = useTheme()
  const isDark = resolved === 'dark'

  const [mode, setMode] = useState<OrbitMode>('folders')
  const [paused, setPaused] = useState(false)
  const [hoveredDest, setHoveredDest] = useState<string | null>(null)
  const [pulsingDest, setPulsingDest] = useState<string | null>(null)
  const [slotOverrides, setSlotOverrides] = useState<Record<string, number>>({})
  const [webglFailed, setWebglFailed] = useState(false)
  const [userRotated, setUserRotated] = useState(false)
  const [hoveredParticle, setHoveredParticle] = useState<{
    item: ConstellationItem
    destName: string | null
    destColor: string
    x: number
    y: number
  } | null>(null)

  const stageRef = useRef<HTMLDivElement>(null)
  const coreSlotRef = useRef<HTMLDivElement>(null)
  const webglCanvasRef = useRef<HTMLCanvasElement>(null)
  const overlayCanvasRef = useRef<HTMLCanvasElement>(null)
  const cellRefs = useRef<Map<string, HTMLElement>>(new Map())

  const itemsRef = useRef(items)
  itemsRef.current = items

  const pausedRef = useRef(paused)
  const hoveredDestRef = useRef<string | null>(hoveredDest)
  const themeRef = useRef(isDark)
  const isSortingJob =
    jobKind === 'organize' ||
    jobKind === 'match' ||
    (jobKind === 'analyze' && Boolean(jobStage) && jobStage !== 'scan' && jobStage !== 'duplicates')
  const jobSortingRef = useRef(isSortingJob)
  const reducedRef = useRef(false)
  const dragStateRef = useRef({
    active: false,
    moved: false,
    startX: 0,
    startY: 0,
    lastX: 0,
    lastY: 0,
    velY: 0,
    velX: 0,
    yaw: 0,
    pitch: 0.14,
  })
  const resetPoseRef = useRef(false)
  const pulseTimerRef = useRef<number | null>(null)
  const syncDataRef = useRef<(() => void) | null>(null)
  const sphereHitMetaRef = useRef<
    { item: ConstellationItem; destKey: string | null; sx: number; sy: number; sr: number; front: boolean }[]
  >([])

  pausedRef.current = paused
  hoveredDestRef.current = hoveredDest
  themeRef.current = isDark
  jobSortingRef.current = isSortingJob

  const onLandTileRef = useRef<(destKey: string, slotIndex: number, photoId: number, updateSlot: boolean) => void>(() => {})
  onLandTileRef.current = (destKey: string, slotIndex: number, photoId: number, updateSlot: boolean) => {
    const cellKey = `${destKey}:${slotIndex}`
    if (updateSlot) {
      setSlotOverrides((prev) => (prev[cellKey] === photoId ? prev : { ...prev, [cellKey]: photoId }))
    }
    setPulsingDest(destKey)
    if (pulseTimerRef.current) window.clearTimeout(pulseTimerRef.current)
    pulseTimerRef.current = window.setTimeout(() => setPulsingDest(null), 320)
  }

  useEffect(() => {
    setSlotOverrides({})
  }, [libraryId, mode])

  useEffect(() => {
    if (items.length === 0) {
      setSlotOverrides({})
    }
  }, [items.length])

  useEffect(() => {
    const media = window.matchMedia('(prefers-reduced-motion: reduce)')
    reducedRef.current = media.matches
    const onChange = (e: MediaQueryListEvent) => {
      reducedRef.current = e.matches
    }
    media.addEventListener('change', onChange)
    return () => media.removeEventListener('change', onChange)
  }, [])

  const destinations: OrbitDestination[] = useMemo(() => {
    if (mode === 'folders' && folders.length) {
      return folders.slice(0, 8).map((folder) => ({
        key: `folder-${folder.id}`,
        id: folder.id,
        name: folder.name,
        subtitle: folder.path.includes('/') ? folder.path.split('/').slice(0, -1).join(' / ') : 'Folder',
        count: folder.count,
        color: folder.color || '#2563EB',
        sampleUrls: folder.sample_ids.slice(0, CELLS_PER_FOLDER).map((pid) => `/api/media/photo/${pid}/thumb/128`),
        href: `/l/${libraryId}/organize`,
      }))
    }
    if (mode === 'people' && people.length) {
      return people.slice(0, 8).map((person) => {
        const urls = person.cover_face_ids?.length
          ? person.cover_face_ids.slice(0, CELLS_PER_FOLDER).map((fid) => `/api/media/face/${fid}`)
          : (person.cover_ref_ids ?? []).slice(0, CELLS_PER_FOLDER).map((rid) => `/api/media/ref/${rid}`)
        return {
          key: `person-${person.id}`,
          id: person.id,
          name: person.name,
          subtitle: 'Person',
          count: person.count,
          color: person.color || '#2563EB',
          sampleUrls: urls,
          href: `/l/${libraryId}/people/${person.id}`,
        }
      })
    }
    if (categories.length) {
      return categories.slice(0, 8).map((cat) => ({
        key: `cat-${cat.id}`,
        id: cat.id,
        name: cat.name,
        subtitle: 'Moment',
        count: cat.count,
        color: cat.color || '#0EA5E9',
        sampleUrls: cat.cover_photo_ids.slice(0, CELLS_PER_FOLDER).map((pid) => `/api/media/photo/${pid}/thumb/128`),
        href: `/l/${libraryId}/photos?category_id=${cat.id}`,
      }))
    }
    return folders.slice(0, 8).map((folder) => ({
      key: `folder-${folder.id}`,
      id: folder.id,
      name: folder.name,
      subtitle: 'Folder',
      count: folder.count,
      color: folder.color || '#2563EB',
      sampleUrls: folder.sample_ids.slice(0, CELLS_PER_FOLDER).map((pid) => `/api/media/photo/${pid}/thumb/128`),
      href: `/l/${libraryId}/organize`,
    }))
  }, [mode, folders, people, categories, libraryId])

  const destinationsRef = useRef<OrbitDestination[]>(destinations)
  destinationsRef.current = destinations

  const itemDestKey = (item: ConstellationItem, destList: OrbitDestination[]): string | null => {
    const populated = destList.filter((d) => d.count > 0)
    const pool = populated.length ? populated : destList
    if (!pool.length) return null
    if (mode === 'folders' && item.folder_id) {
      const target = `folder-${item.folder_id}`
      if (destList.some((d) => d.key === target)) return target
    }
    if (mode === 'people' && item.person_id) {
      const target = `person-${item.person_id}`
      if (destList.some((d) => d.key === target)) return target
    }
    if (mode === 'moments' && item.category_id) {
      const target = `cat-${item.category_id}`
      if (destList.some((d) => d.key === target)) return target
    }
    return pool[item.id % pool.length]?.key ?? null
  }

  const splitAt = Math.ceil(destinations.length / 2)
  const leftDests = destinations.slice(0, splitAt)
  const rightDests = destinations.slice(splitAt)

  useEffect(() => {
    const stage = stageRef.current
    const canvas = webglCanvasRef.current
    const overlayCanvas = overlayCanvasRef.current
    if (!stage || !canvas || !overlayCanvas) return

    let renderer: THREE.WebGLRenderer
    try {
      renderer = new THREE.WebGLRenderer({
        canvas,
        antialias: true,
        alpha: true,
        powerPreference: 'high-performance',
        preserveDrawingBuffer: true,
      })
      setWebglFailed(false)
    } catch {
      setWebglFailed(true)
      return
    }

    const overlayCtx = overlayCanvas.getContext('2d')
    renderer.outputColorSpace = THREE.SRGBColorSpace
    renderer.setClearColor(0x000000, 0)

    const scene = new THREE.Scene()
    const fovDeg = 38
    const camera = new THREE.PerspectiveCamera(fovDeg, 1, 0.1, 100)
    camera.position.set(0, 0, 8.6)
    camera.lookAt(0, 0, 0)

    const globeGroup = new THREE.Group()
    scene.add(globeGroup)

    const tileGeo = new THREE.PlaneGeometry(1, 1)
    let currentDark = themeRef.current
    let emptyPlaceholderTex = createTileTexture(currentDark, null, true)
    let populatedPlaceholderTex = createTileTexture(currentDark, null, false)

    const loadedImages = new Map<number, HTMLImageElement>()
    const textureCache = new Map<number, THREE.CanvasTexture>()
    const tilesByPhotoId = new Map<number, THREE.MeshBasicMaterial[]>()
    const queuedIds = new Set<number>()
    const failedIds = new Set<number>()
    const loadQueue: ConstellationItem[] = []
    let queueCursor = 0
    let inFlight = 0
    let disposed = false
    let hasPhotos = false

    const ensurePhotoTexture = (photoId: number): THREE.CanvasTexture => {
      const cached = textureCache.get(photoId)
      if (cached) return cached
      const img = loadedImages.get(photoId)
      if (img) {
        const tex = createTileTexture(currentDark, img, false)
        textureCache.set(photoId, tex)
        return tex
      }
      return populatedPlaceholderTex
    }

    const pumpQueue = () => {
      if (disposed) return
      while (inFlight < MAX_CONCURRENT_IMAGE_LOADS && queueCursor < loadQueue.length) {
        const item = loadQueue[queueCursor++]
        inFlight++
        const img = new Image()
        img.crossOrigin = 'anonymous'
        img.decoding = 'async'
        img.onload = () => {
          inFlight--
          if (!disposed) {
            loadedImages.set(item.id, img)
            const prev = textureCache.get(item.id)
            const tex = createTileTexture(currentDark, img, false)
            textureCache.set(item.id, tex)
            if (prev) prev.dispose()
            const mats = tilesByPhotoId.get(item.id)
            if (mats) {
              for (const m of mats) {
                m.map = tex
                m.needsUpdate = true
              }
            }
          }
          pumpQueue()
        }
        img.onerror = () => {
          inFlight--
          queuedIds.delete(item.id)
          failedIds.add(item.id)
          syncData()
          pumpQueue()
        }
        img.src = `/api/media/photo/${item.id}/thumb/128`
      }
    }

    const outerRadius = 2.34
    const sphereTiles: SphereTile[] = []

    for (let i = 0; i < SPHERE_TILES_MAX; i++) {
      const fibIdx = (i * FIB_PERM_STRIDE) % SPHERE_TILES_MAX
      const shellMix = (fibIdx * 0.6180339887) % 1
      const radius = 2.06 + shellMix * (outerRadius - 2.06)
      const basePos = buildFibonacciPoint(fibIdx, SPHERE_TILES_MAX, radius)
      basePos.x += (((fibIdx * 17) % 13) / 13 - 0.5) * 0.05
      basePos.y += (((fibIdx * 23) % 13) / 13 - 0.5) * 0.05

      const mat = new THREE.MeshBasicMaterial({
        map: emptyPlaceholderTex,
        transparent: true,
        opacity: 0.28,
        depthWrite: false,
        depthTest: false,
      })
      const mesh = new THREE.Mesh(tileGeo, mat)
      mesh.position.copy(basePos)
      globeGroup.add(mesh)

      const rollSign = i % 2 === 0 ? 1 : -1
      sphereTiles.push({
        slotIndex: i,
        active: i < SPHERE_TILES_EMPTY,
        item: null,
        destKey: null,
        basePos,
        baseScale: 0.100 + (i % 5) * 0.007,
        rollOffset: rollSign * (((i * 29) % 100) / 100) * 0.22,
        phaseOffset: (i * 0.37) % (Math.PI * 2),
        enterProgress: 1,
        donorCooldown: 0,
        screenX: 0,
        screenY: 0,
        screenPx: 14,
        worldZ: 0,
        visibleInFront: false,
        mesh,
      })
    }

    const flights: FlightTile[] = []
    const destSlotCursor = new Map<string, number>()
    let nextFlightKey = 1

    const syncData = () => {
      if (disposed) return
      const nextItems = itemsRef.current
      const nonFailed = nextItems.filter((it) => !failedIds.has(it.id))
      const validItems = nonFailed.length ? nonFailed : nextItems
      const nextDests = destinationsRef.current
      hasPhotos = validItems.length > 0
      tilesByPhotoId.clear()

      if (!hasPhotos) {
        flights.length = 0
        for (let i = 0; i < SPHERE_TILES_MAX; i++) {
          const st = sphereTiles[i]
          st.item = null
          st.destKey = null
          st.active = i < SPHERE_TILES_EMPTY
          st.enterProgress = 1
          st.mesh.visible = st.active
          if (st.active && st.mesh.material.map !== emptyPlaceholderTex) {
            st.mesh.material.map = emptyPlaceholderTex
            st.mesh.material.needsUpdate = true
          }
        }
        return
      }

      const activeTarget = validItems.length >= 90
        ? SPHERE_TILES_MAX
        : Math.min(SPHERE_TILES_MAX, Math.max(12, validItems.length * 6))

      for (let i = 0; i < SPHERE_TILES_MAX; i++) {
        const st = sphereTiles[i]
        if (i >= activeTarget) {
          st.active = false
          st.item = null
          st.destKey = null
          st.mesh.visible = false
          continue
        }
        const nextItem = validItems[i % validItems.length]
        const prevId = st.item?.id ?? null
        st.active = true
        st.mesh.visible = true
        if (prevId === null) {
          st.enterProgress = 0
        }
        st.item = nextItem
        st.destKey = itemDestKey(nextItem, nextDests)
        const nextTex = ensurePhotoTexture(nextItem.id)
        if (st.mesh.material.map !== nextTex) {
          st.mesh.material.map = nextTex
          st.mesh.material.needsUpdate = true
        }
        const list = tilesByPhotoId.get(nextItem.id) ?? []
        list.push(st.mesh.material)
        tilesByPhotoId.set(nextItem.id, list)
      }

      let activeLoadedOrQueued = 0
      const activeIds = new Set<number>()
      for (const it of validItems) {
        activeIds.add(it.id)
        if (loadedImages.has(it.id) || queuedIds.has(it.id)) {
          activeLoadedOrQueued++
        }
      }
      if (textureCache.size > MAX_DISTINCT_TEXTURES + 80) {
        for (const [pid, tex] of textureCache.entries()) {
          if (activeIds.has(pid)) continue
          tex.dispose()
          textureCache.delete(pid)
          loadedImages.delete(pid)
          queuedIds.delete(pid)
          if (textureCache.size <= MAX_DISTINCT_TEXTURES) break
        }
      }
      for (const it of validItems) {
        if (activeLoadedOrQueued >= MAX_DISTINCT_TEXTURES) break
        if (loadedImages.has(it.id) || queuedIds.has(it.id)) continue
        queuedIds.add(it.id)
        loadQueue.push(it)
        activeLoadedOrQueued++
      }
      pumpQueue()
    }

    syncDataRef.current = syncData
    syncData()

    const getTargetCellRect = (destKey: string, slotIndex: number): DOMRect | null => {
      const deskCell = cellRefs.current.get(`${destKey}:desk:${slotIndex}`)
      if (deskCell && deskCell.getBoundingClientRect().width > 0) {
        return deskCell.getBoundingClientRect()
      }
      const mobCell = cellRefs.current.get(`${destKey}:mob:${slotIndex}`)
      if (mobCell && mobCell.getBoundingClientRect().width > 0) {
        return mobCell.getBoundingClientRect()
      }
      return null
    }

    const spawnQueuedFlight = (destKey: string): boolean => {
      if (!hasPhotos || loadedImages.size === 0) return false
      const chosenDest = destinationsRef.current.find((d) => d.key === destKey && d.count > 0)
      if (!chosenDest) return false

      const curSlot = destSlotCursor.get(chosenDest.key) ?? 0
      const slotIndex = curSlot % CELLS_PER_FOLDER
      destSlotCursor.set(chosenDest.key, curSlot + 1)

      const cellRect = getTargetCellRect(chosenDest.key, slotIndex)
      if (!cellRect) return false

      const stageRect = stage.getBoundingClientRect()
      const sWidth = Math.max(1, stageRect.width)
      const sHeight = Math.max(1, stageRect.height)
      const targetX = cellRect.left - stageRect.left + cellRect.width / 2
      const targetY = cellRect.top - stageRect.top + cellRect.height / 2
      if (targetX < 0 || targetX > sWidth || targetY < 0 || targetY > sHeight) return false
      const targetOnLeft = targetX < sWidth / 2

      const destMatches: SphereTile[] = []
      const frontAny: SphereTile[] = []
      for (const st of sphereTiles) {
        if (!st.active || !st.item || st.donorCooldown > 0.1 || !loadedImages.has(st.item.id)) continue
        if (st.worldZ < -0.2 || st.screenX <= 0 || st.screenX >= sWidth) continue
        if (st.destKey === chosenDest.key) destMatches.push(st)
        else frontAny.push(st)
      }
      const pool = destMatches.length ? destMatches : frontAny
      if (!pool.length) return false

      const donor = pool[(nextFlightKey * 13 + Math.floor(Math.random() * pool.length)) % pool.length]
      if (!donor.item) return false
      donor.donorCooldown = 0.45

      flights.push({
        key: nextFlightKey++,
        item: donor.item,
        destKey: chosenDest.key,
        slotIndex,
        updateSlot: donor.destKey === chosenDest.key,
        progress: 0,
        duration: 1.25 + Math.random() * 0.25,
        settled: false,
        settleTime: 0,
        startX: donor.screenX,
        startY: donor.screenY,
        startPx: Math.max(11, donor.screenPx),
        arcLift: 34 + (nextFlightKey % 4) * 12,
        tiltSign: targetOnLeft ? -1 : 1,
      })
      return true
    }

    let width = 1
    let height = 1
    const tanHalfFov = Math.tan(THREE.MathUtils.degToRad(fovDeg / 2))

    const resize = () => {
      const rect = stage.getBoundingClientRect()
      width = Math.max(1, rect.width)
      height = Math.max(1, rect.height)
      const dpr = Math.min(window.devicePixelRatio || 1, 2)
      renderer.setPixelRatio(dpr)
      renderer.setSize(width, height, false)

      overlayCanvas.width = Math.round(width * dpr)
      overlayCanvas.height = Math.round(height * dpr)
      overlayCanvas.style.width = `${width}px`
      overlayCanvas.style.height = `${height}px`
      if (overlayCtx) overlayCtx.setTransform(dpr, 0, 0, dpr, 0, 0)

      camera.aspect = width / height

      const slot = coreSlotRef.current
      if (slot) {
        const sr = slot.getBoundingClientRect()
        if (sr.height > 0 && sr.width > 0) {
          const targetDiamPx = Math.min(sr.width * 0.9, Math.max(220, sr.height - 34) * 0.9)
          const idealCamZ = (outerRadius * 1.04 * height) / Math.max(120, targetDiamPx * tanHalfFov)
          camera.position.z = Math.max(6.6, Math.min(16.5, idealCamZ))

          const slotCenterY = sr.top - rect.top + sr.height / 2 - (width < 900 ? 10 : 8)
          const viewShiftY = height / 2 - slotCenterY
          camera.setViewOffset(width, height, 0, viewShiftY, width, height)
        } else {
          camera.position.z = 8.8
          camera.clearViewOffset()
        }
      } else {
        camera.position.z = 8.8
        camera.clearViewOffset()
      }
      camera.updateProjectionMatrix()
    }

    const ro = new ResizeObserver(resize)
    ro.observe(stage)
    if (coreSlotRef.current) ro.observe(coreSlotRef.current)
    resize()

    let raf = 0
    let prevNow = performance.now()
    let elapsed = 0
    let dispatchTimer = 0.12
    let flightDestCursor = 0

    const worldPos = new THREE.Vector3()
    const tmpProj = new THREE.Vector3()
    const tempEuler = new THREE.Euler()
    const tempQuat = new THREE.Quaternion()

    const rebuildThemeTextures = (dark: boolean) => {
      const oldEmpty = emptyPlaceholderTex
      const oldPop = populatedPlaceholderTex
      emptyPlaceholderTex = createTileTexture(dark, null, true)
      populatedPlaceholderTex = createTileTexture(dark, null, false)
      oldEmpty.dispose()
      oldPop.dispose()

      for (const [pid, img] of loadedImages.entries()) {
        const prev = textureCache.get(pid)
        const tex = createTileTexture(dark, img, false)
        textureCache.set(pid, tex)
        if (prev) prev.dispose()
      }
      syncData()
    }

    const animate = (now: number) => {
      if (disposed) return
      const rawDt = Math.min(0.05, Math.max(0.001, (now - prevNow) / 1000))
      prevNow = now
      const motionActive = !pausedRef.current && !reducedRef.current
      const dt = motionActive ? rawDt : 0
      elapsed += dt

      if (themeRef.current !== currentDark) {
        currentDark = themeRef.current
        rebuildThemeTextures(currentDark)
      }

      const stageRect = stage.getBoundingClientRect()

      const drag = dragStateRef.current
      if (resetPoseRef.current) {
        drag.pitch += (0.14 - drag.pitch) * 0.14
        drag.velX = 0
        drag.velY = 0
        if (Math.abs(drag.pitch - 0.14) < 0.004) {
          drag.pitch = 0.14
          resetPoseRef.current = false
        }
      } else if (!drag.active) {
        drag.yaw += drag.velY
        drag.pitch = Math.max(-0.92, Math.min(0.92, drag.pitch + drag.velX))
        drag.velY *= 0.92
        drag.velX *= 0.92
        if (motionActive) {
          drag.yaw += 0.15 * dt
        }
      }
      globeGroup.rotation.set(drag.pitch, drag.yaw, 0.04)
      globeGroup.updateMatrixWorld()

      const hoveredKey = hoveredDestRef.current
      const hits: typeof sphereHitMetaRef.current = []

      for (const st of sphereTiles) {
        if (!st.active) {
          st.mesh.visible = false
          continue
        }
        st.mesh.visible = true

        if (st.donorCooldown > 0) {
          st.donorCooldown = Math.max(0, st.donorCooldown - rawDt)
        }
        if (st.enterProgress < 1) {
          st.enterProgress = Math.min(1, st.enterProgress + rawDt * 2.4)
        }

        const floatScale = 1 + Math.sin(elapsed * 1.1 + st.phaseOffset) * 0.018
        st.mesh.position.copy(st.basePos).multiplyScalar(floatScale)

        worldPos.copy(st.mesh.position).applyMatrix4(globeGroup.matrixWorld)
        st.worldZ = worldPos.z
        const depthT = THREE.MathUtils.clamp((worldPos.z + outerRadius) / (outerRadius * 2), 0, 1)

        tempEuler.set(0, 0, st.rollOffset + Math.sin(elapsed * 0.75 + st.phaseOffset) * 0.03)
        tempQuat.copy(globeGroup.quaternion).invert().multiply(camera.quaternion)
        tempQuat.multiply(new THREE.Quaternion().setFromEuler(tempEuler))
        st.mesh.quaternion.copy(tempQuat)

        // Subtle brief pulse rather than vanishing, keeping the sphere silhouette completely intact
        const pulseScale = st.donorCooldown > 0 ? 0.55 + 0.45 * (1 - st.donorCooldown / 0.45) : 1
        const enterBoost = smoothstep(0, 1, st.enterProgress)
        let tileScale = st.baseScale * (0.82 + 0.28 * depthT) * pulseScale * (hasPhotos ? (0.15 + 0.85 * enterBoost) : 0.93)
        let tileOpacity = hasPhotos
          ? (0.14 + 0.86 * Math.pow(depthT, 0.85)) * pulseScale * enterBoost
          : 0.12 + 0.34 * depthT

        if (hoveredKey && hasPhotos) {
          if (st.destKey === hoveredKey) {
            tileOpacity = Math.min(1, tileOpacity * 1.2 + 0.14)
            tileScale *= 1.18
          } else {
            tileOpacity *= 0.25
          }
        }

        st.mesh.scale.setScalar(tileScale)
        st.mesh.material.opacity = tileOpacity
        st.mesh.renderOrder = Math.round((worldPos.z + 10) * 1000)
        st.visibleInFront = hasPhotos && worldPos.z > 0.1

        if (st.item) {
          tmpProj.copy(worldPos).project(camera)
          st.screenX = (tmpProj.x * 0.5 + 0.5) * width
          st.screenY = (-(tmpProj.y * 0.5) + 0.5) * height
          const distToCam = Math.max(1, camera.position.z - worldPos.z)
          st.screenPx = (tileScale * height) / (2 * distToCam * tanHalfFov)
          if (st.visibleInFront) {
            hits.push({
              item: st.item,
              destKey: st.destKey,
              sx: st.screenX,
              sy: st.screenY,
              sr: Math.max(9, st.screenPx * 0.68),
              front: true,
            })
          }
        }
      }
      sphereHitMetaRef.current = hits

      renderer.render(scene, camera)

      // Fly photos from the globe into destination buckets while sorting, matching, or organizing
      if (motionActive && jobSortingRef.current && hasPhotos && loadedImages.size > 0 && flights.length < 6) {
        dispatchTimer -= rawDt
        if (dispatchTimer <= 0) {
          const populated = destinationsRef.current.filter((d) => d.count > 0)
          if (populated.length) {
            for (let attempt = 0; attempt < populated.length; attempt++) {
              const picked = populated[(flightDestCursor + attempt) % populated.length]
              if (picked && spawnQueuedFlight(picked.key)) {
                flightDestCursor = (flightDestCursor + attempt + 1) % populated.length
                break
              }
            }
          }
          dispatchTimer = 0.28
        }
      }

      if (overlayCtx) {
        overlayCtx.clearRect(0, 0, width, height)
        const survivors: FlightTile[] = []

        for (const ft of flights) {
          const cellRect = getTargetCellRect(ft.destKey, ft.slotIndex)
          if (!cellRect) continue

          const endX = cellRect.left - stageRect.left + cellRect.width / 2
          const endY = cellRect.top - stageRect.top + cellRect.height / 2
          const endPx = cellRect.width
          const img = loadedImages.get(ft.item.id)

          if (!ft.settled) {
            ft.progress = Math.min(1, ft.progress + rawDt / ft.duration)
            const t = 1 - Math.pow(1 - ft.progress, 2.75)
            const ctrlX = ft.startX + (endX - ft.startX) * 0.42
            const ctrlY = Math.min(ft.startY, endY) - ft.arcLift
            const omt = 1 - t
            const curX = omt * omt * ft.startX + 2 * omt * t * ctrlX + t * t * endX
            const curY = omt * omt * ft.startY + 2 * omt * t * ctrlY + t * t * endY

            const arch = Math.sin(ft.progress * Math.PI)
            const peakPx = Math.max(endPx * 1.15, 36)
            const curSize = ft.progress < 0.48
              ? THREE.MathUtils.lerp(ft.startPx, peakPx, smoothstep(0, 0.48, ft.progress))
              : THREE.MathUtils.lerp(peakPx, endPx, smoothstep(0.48, 1.0, ft.progress))

            const settleAlign = 1 - smoothstep(0.65, 0.96, ft.progress)
            const angle = ft.tiltSign * 0.14 * arch * settleAlign

            if (img) {
              drawCroppedFlightTile(overlayCtx, img, curX, curY, curSize, angle, arch, 1, currentDark)
            }

            if (ft.progress >= 1) {
              ft.settled = true
              ft.settleTime = 0
              onLandTileRef.current(ft.destKey, ft.slotIndex, ft.item.id, ft.updateSlot)
            }
            survivors.push(ft)
          } else {
            // Overlap landed image seamlessly in overlay until React/DOM commits the cell, then cross-dissolve
            ft.settleTime += rawDt
            const fade = ft.settleTime < 0.08 ? 1 : Math.max(0, 1 - (ft.settleTime - 0.08) / (SETTLE_HOLD_SECONDS - 0.08))
            if (img && fade > 0.02) {
              drawCroppedFlightTile(overlayCtx, img, endX, endY, endPx, 0, 0, fade, currentDark)
            }
            if (ft.settleTime < SETTLE_HOLD_SECONDS) {
              survivors.push(ft)
            }
          }
        }
        flights.length = 0
        flights.push(...survivors)
      }

      raf = requestAnimationFrame(animate)
    }

    raf = requestAnimationFrame(animate)

    return () => {
      disposed = true
      syncDataRef.current = null
      cancelAnimationFrame(raf)
      ro.disconnect()
      if (pulseTimerRef.current) window.clearTimeout(pulseTimerRef.current)

      tileGeo.dispose()
      emptyPlaceholderTex.dispose()
      populatedPlaceholderTex.dispose()
      for (const tex of textureCache.values()) {
        tex.dispose()
      }
      for (const st of sphereTiles) {
        st.mesh.material.dispose()
      }
      renderer.dispose()
    }
  }, [libraryId, mode])

  useEffect(() => {
    syncDataRef.current?.()
  }, [items, destinations])

  const findHitTile = (mx: number, my: number) => {
    let closest: (typeof sphereHitMetaRef.current)[number] | null = null
    let bestDist = 16
    for (const p of sphereHitMetaRef.current) {
      if (!p.front) continue
      const dist = Math.hypot(p.sx - mx, p.sy - my)
      if (dist <= Math.max(bestDist, p.sr + 4)) {
        bestDist = dist
        closest = p
      }
    }
    return closest
  }

  const handlePointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    if ((event.target as HTMLElement).closest('button, .orbit-dest, .orbit-controls')) return
    const drag = dragStateRef.current
    drag.active = true
    drag.moved = false
    drag.startX = event.clientX
    drag.startY = event.clientY
    drag.lastX = event.clientX
    drag.lastY = event.clientY
    drag.velX = 0
    drag.velY = 0
  }

  const handlePointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
    const stage = stageRef.current
    if (!stage) return
    const drag = dragStateRef.current
    if (drag.active) {
      const dx = event.clientX - drag.lastX
      const dy = event.clientY - drag.lastY
      drag.lastX = event.clientX
      drag.lastY = event.clientY
      if (Math.hypot(event.clientX - drag.startX, event.clientY - drag.startY) > 4) {
        drag.moved = true
        setUserRotated(true)
      }
      const rotY = dx * 0.0075
      const rotX = dy * 0.0065
      drag.yaw += rotY
      drag.pitch = Math.max(-0.92, Math.min(0.92, drag.pitch + rotX))
      drag.velY = rotY * 0.85
      drag.velX = rotX * 0.85
      if (hoveredParticle) setHoveredParticle(null)
      return
    }

    const rect = stage.getBoundingClientRect()
    const mx = event.clientX - rect.left
    const my = event.clientY - rect.top
    const hit = findHitTile(mx, my)
    if (hit) {
      const dest = destinations.find((d) => d.key === hit.destKey)
      setHoveredParticle({
        item: hit.item,
        destName: dest?.name ?? hit.item.folder_name ?? hit.item.category_name ?? null,
        destColor: dest?.color ?? hit.item.color ?? '#4f8eff',
        x: hit.sx,
        y: hit.sy,
      })
    } else if (hoveredParticle) {
      setHoveredParticle(null)
    }
  }

  const handlePointerUp = () => {
    dragStateRef.current.active = false
  }

  const handleStageClick = () => {
    if (dragStateRef.current.moved) return
    if (hoveredParticle && onOpenPhoto) {
      onOpenPhoto(hoveredParticle.item.id)
    }
  }

  const renderFolderCard = (dest: OrbitDestination, align: 'left' | 'right', variant: 'desk' | 'mob') => {
    const active = hoveredDest === dest.key
    const pulsing = pulsingDest === dest.key
    const refKey = `${dest.key}:${variant}`
    const slotCount = dest.count === 0 && dest.sampleUrls.length === 0 ? 5 : CELLS_PER_FOLDER

    return (
      <button
        key={refKey}
        type="button"
        className={cx(
          'orbit-dest',
          `orbit-dest--${align}`,
          active && 'is-active',
          pulsing && 'is-pulsing',
          dest.count === 0 && 'is-planned',
        )}
        style={{ '--dest-color': dest.color } as React.CSSProperties}
        onMouseEnter={() => setHoveredDest(dest.key)}
        onMouseLeave={() => setHoveredDest((cur) => (cur === dest.key ? null : cur))}
        onFocus={() => setHoveredDest(dest.key)}
        onBlur={() => setHoveredDest((cur) => (cur === dest.key ? null : cur))}
        onClick={() => onNavigateDestination?.(dest.href)}
        title={dest.subtitle ? `${dest.subtitle} / ${dest.name}` : dest.name}
      >
        <div className="orbit-dest__head">
          <span className="orbit-dest__dot" />
          <strong className="orbit-dest__title">{dest.name}</strong>
          <span className="orbit-dest__count">{formatNumber(dest.count)}</span>
        </div>

        <div className="orbit-dest__grid">
          {Array.from({ length: slotCount }).map((_, idx) => {
            const cellId = `${dest.key}:${idx}`
            const overrideId = slotOverrides[cellId]
            const imgUrl = overrideId ? `/api/media/photo/${overrideId}/thumb/128` : dest.sampleUrls[idx]

            return (
              <span
                key={`${refKey}-cell-${idx}`}
                ref={(el) => {
                  const key = `${dest.key}:${variant}:${idx}`
                  if (el) cellRefs.current.set(key, el)
                  else cellRefs.current.delete(key)
                }}
                className={cx('orbit-dest__cell', !imgUrl && 'is-empty')}
              >
                {imgUrl ? <img src={imgUrl} alt="" loading="lazy" /> : null}
              </span>
            )
          })}
        </div>
      </button>
    )
  }

  return (
    <div
      className={cx('orbit-stage', hoveredParticle && 'has-hovered-photo')}
      ref={stageRef}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerUp}
      onMouseLeave={() => {
        dragStateRef.current.active = false
        setHoveredParticle(null)
      }}
      onClick={handleStageClick}
    >
      <canvas
        ref={webglCanvasRef}
        className="orbit-stage__canvas orbit-stage__canvas--webgl"
        aria-label={`Interactive 3D Photo Globe for ${libraryName}`}
      />
      <canvas ref={overlayCanvasRef} className="orbit-stage__canvas orbit-stage__canvas--overlay" aria-hidden="true" />

      {webglFailed ? (
        <div className="orbit-webgl-fallback" aria-hidden="true">
          <Globe size={40} />
        </div>
      ) : null}

      {/* Symmetrical Folder Wings flanking the Large Pure-Image 3D Photo Sphere */}
      <div className="orbit-stage__middle">
        <div className="orbit-wing orbit-wing--left">
          {leftDests.map((d) => renderFolderCard(d, 'left', 'desk'))}
        </div>

        <div className="orbit-core-slot" ref={coreSlotRef}>
          <span className="orbit-stage__caption">
            {jobLabel ? (
              <>
                <span className="orbit-source__dot" /> {jobLabel}
              </>
            ) : totalPhotos > 0 ? (
              `${formatNumber(totalPhotos)} ${plural(totalPhotos, 'photo').replace(/^[\d,]+\s*/, '')} · ${analyzedPct}% analyzed · Drag globe to spin`
            ) : (
              '0 photos yet · Click Analyze library to fill your photo globe'
            )}
          </span>
        </div>

        <div className="orbit-wing orbit-wing--right">
          {rightDests.map((d) => renderFolderCard(d, 'right', 'desk'))}
        </div>
      </div>

      {/* Responsive mobile 2-col folder cards under the globe */}
      {destinations.length ? (
        <div className="orbit-mobile-dests">
          {destinations.map((d) => renderFolderCard(d, 'right', 'mob'))}
        </div>
      ) : null}

      {/* Floating Glass Tooltip when hovering a photo inside the 3D globe */}
      {hoveredParticle ? (
        <div
          className="orbit-tooltip"
          style={{
            left: Math.min(Math.max(hoveredParticle.x, 90), (stageRef.current?.clientWidth ?? 600) - 90),
            top: Math.max(hoveredParticle.y - 54, 12),
          }}
        >
          <img src={`/api/media/photo/${hoveredParticle.item.id}/thumb/128`} alt="" />
          <div>
            <strong>{hoveredParticle.item.filename ?? `Photo #${hoveredParticle.item.id}`}</strong>
            <span>
              <i style={{ background: hoveredParticle.destColor }} />
              {hoveredParticle.destName ? `→ ${hoveredParticle.destName}` : 'Click to inspect'}
            </span>
          </div>
        </div>
      ) : null}

      {/* Compact Orbit Dock Controls */}
      <div className="orbit-controls" onClick={(e) => e.stopPropagation()}>
        <div className="orbit-mode-pills" role="group" aria-label="3D Globe folder destination view">
          <span className="orbit-mode-label">Routing into</span>
          {folders.length ? (
            <button type="button" className={cx('orbit-pill', mode === 'folders' && 'is-active')} onClick={() => setMode('folders')}>
              <Folder size={13} /> Folders
            </button>
          ) : null}
          {people.length ? (
            <button type="button" className={cx('orbit-pill', mode === 'people' && 'is-active')} onClick={() => setMode('people')}>
              <Users size={13} /> People
            </button>
          ) : null}
          {categories.some((cat) => cat.count > 0) ? (
            <button type="button" className={cx('orbit-pill', mode === 'moments' && 'is-active')} onClick={() => setMode('moments')}>
              <Sparkles size={13} /> Moments
            </button>
          ) : null}
        </div>

        {userRotated ? (
          <button
            type="button"
            className="orbit-pause-btn"
            onClick={() => {
              resetPoseRef.current = true
              setUserRotated(false)
            }}
            aria-label="Reset globe angle"
            title="Reset globe angle"
          >
            <RotateCcw size={13} />
          </button>
        ) : null}

        <button
          type="button"
          className="orbit-pause-btn"
          onClick={() => setPaused((cur) => !cur)}
          aria-label={paused ? 'Play 3D globe motion' : 'Pause 3D globe motion'}
          title={paused ? 'Resume motion' : 'Pause motion'}
        >
          {paused ? <Play size={13} /> : <Pause size={13} />}
        </button>
      </div>
    </div>
  )
}
