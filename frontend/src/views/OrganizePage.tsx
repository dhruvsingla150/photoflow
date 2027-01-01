import { useEffect, useMemo, useRef, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  ArrowDown,
  ArrowUp,
  Check,
  ChevronRight,
  CircleDot,
  Folder,
  FolderInput,
  FolderOpen,
  FolderPlus,
  FolderTree,
  History,
  Image as ImageIcon,
  Layers,
  Pencil,
  Plus,
  Sparkles,
  Trash2,
  Undo2,
  Users,
  X,
} from 'lucide-react'
import { api, qs } from '../lib/api'
import { FolderPicker } from '../components/FolderPicker'
import { useLibrary } from '../lib/context'
import { useToast } from '../lib/toast'
import type {
  Category,
  ExistingFoldersResponse,
  MoveBatch,
  MoveRecord,
  OrganizePreview,
  Person,
  Rule,
  RuleCondition,
  Suggestion,
  TaxonomyNode,
  TaxonomyResponse,
} from '../lib/types'
import { formatDateTime, formatNumber, kindLabel, plural, relativeTime } from '../lib/format'
import {
  ConfirmDialog,
  EmptyState,
  Field,
  Modal,
  PageHeader,
  Spinner,
  Toggle,
  cx,
} from '../components/ui'

type BuilderType =
  | 'person_exact' | 'person_any' | 'person_none' | 'person_all'
  | 'person_count' | 'face_count'
  | 'category_any' | 'category_none'
  | 'is_favorite' | 'is_duplicate'
  | 'date_range' | 'filename_contains'

interface BuilderCondition {
  key: number
  type: BuilderType
  person_ids: number[]
  category_ids: number[]
  min: string
  max: string
  value: boolean
  start: string
  end: string
  text: string
}

const conditionLabels: Record<BuilderType, string> = {
  person_exact: 'Exactly these people',
  person_any: 'Includes any of these people',
  person_none: 'Without these people',
  person_all: 'Includes all of these people',
  person_count: 'Number of recognised people',
  face_count: 'Number of faces',
  category_any: 'Matches any of these moments',
  category_none: 'Does not match these moments',
  is_favorite: 'Favorite status',
  is_duplicate: 'Duplicate candidate',
  date_range: 'Date range',
  filename_contains: 'Filename contains',
}

const conditionDescriptions: Record<BuilderType, string> = {
  person_exact: 'Solo photos of these people, and group shots only if every person is selected. The classic combo rule.',
  person_any: 'Any photo that includes at least one of the selected people.',
  person_none: 'Photos where none of the selected people appear.',
  person_all: 'Photos where every selected person appears somewhere.',
  person_count: 'Use the count of recognised people. Leave a bound empty for no limit.',
  face_count: 'Amount of detected faces, recognised or not.',
  category_any: 'Semantic moments created by SigLIP.',
  category_none: 'Exclude semantic moments from this folder.',
  is_favorite: 'Photos you have marked with a heart.',
  is_duplicate: 'Only photos PhotoFlow has grouped as duplicates.',
  date_range: 'Based on the photo’s taken date.',
  filename_contains: 'A simple, exact text match on the filename.',
}

let conditionKey = 100
function makeCondition(type: BuilderType): BuilderCondition {
  return {
    key: ++conditionKey,
    type,
    person_ids: [],
    category_ids: [],
    min: '',
    max: '',
    value: true,
    start: '',
    end: '',
    text: '',
  }
}

function ruleToConditions(rule: Rule): BuilderCondition[] | null {
  if (!rule || Array.isArray(rule)) return null
  if ('op' in rule) {
    const group = rule as { op: string; children: Rule[] }
    if (group.op !== 'and' || !Array.isArray(group.children)) return null
    const out: BuilderCondition[] = []
    for (const child of group.children) {
      const parsed = ruleToConditions(child)
      if (!parsed || parsed.length !== 1) return null
      out.push(parsed[0])
    }
    return out
  }
  const cond = rule as RuleCondition
  const supported: BuilderType[] = [
    'person_exact', 'person_any', 'person_none', 'person_all',
    'person_count', 'face_count', 'category_any', 'category_none',
    'is_favorite', 'is_duplicate', 'date_range', 'filename_contains',
  ]
  if (!supported.includes(cond.type as BuilderType)) return null
  if (cond.type === 'all') return null
  const built = makeCondition(cond.type as BuilderType)
  built.person_ids = cond.person_ids ?? []
  built.category_ids = cond.category_ids ?? []
  built.min = cond.min !== undefined ? String(cond.min) : ''
  built.max = cond.max !== undefined && cond.max !== null ? String(cond.max) : ''
  built.value = cond.value ?? true
  built.start = cond.start ?? ''
  built.end = cond.end ?? ''
  built.text = cond.text ?? ''
  return [built]
}

function conditionsToRule(conditions: BuilderCondition[]): Rule {
  const children: RuleCondition[] = conditions.map((condition) => {
    switch (condition.type) {
      case 'person_exact':
      case 'person_any':
      case 'person_none':
      case 'person_all':
        return { type: condition.type, person_ids: condition.person_ids }
      case 'category_any':
      case 'category_none':
        return { type: condition.type, category_ids: condition.category_ids }
      case 'person_count':
      case 'face_count': {
        const out: RuleCondition = { type: condition.type }
        if (condition.min !== '') out.min = Number(condition.min)
        if (condition.max !== '') out.max = Number(condition.max)
        return out
      }
      case 'is_favorite':
      case 'is_duplicate':
        return { type: condition.type, value: condition.value }
      case 'date_range':
        return { type: condition.type, start: condition.start || undefined, end: condition.end || undefined }
      case 'filename_contains':
        return { type: condition.type, text: condition.text }
    }
    return { type: 'all' }
  })
  if (!children.length) return { type: 'all' }
  if (children.length === 1) return children[0]
  return { op: 'and', children }
}

function describeRule(rule: Rule, peopleMap: Map<number, Person>, categoriesMap: Map<number, Category>, nodeName?: string): string {
  if (!rule || !Object.keys(rule).length) return 'No rule set'
  if (nodeName === 'Other people') return 'Photos with unnamed faces or visitors'
  if (nodeName === 'No people') return 'Scenes, objects, food, and screenshots'
  if (nodeName === 'Needs attention') return 'Files that could not be analyzed'
  if ('op' in rule) {
    const group = rule as { op: string; children: Rule[] }
    if (group.op === 'not') return `Not (${group.children.map((child) => describeRule(child, peopleMap, categoriesMap)).join(')')})`
    const parts = group.children
      .map((child) => describeRule(child, peopleMap, categoriesMap))
      .filter((text) => text !== 'Skip failed files' && text !== 'Analyzed photos')
    return parts.join(group.op === 'or' ? ' or ' : ' · ') || 'Custom rule'
  }
  const cond = rule as RuleCondition
  const people = (cond.person_ids ?? []).map((id) => peopleMap.get(id)?.name ?? `#${id}`)
  const categories = (cond.category_ids ?? []).map((id) => categoriesMap.get(id)?.name ?? `#${id}`)
  switch (cond.type) {
    case 'all': return 'Any photo'
    case 'person_exact': return people.length ? `Only ${people.join(' + ')}` : 'No named people'
    case 'person_any': return people.length ? `Includes ${people.join(' or ')}` : 'Anyone named'
    case 'person_all': return `Everyone: ${people.join(' + ')}`
    case 'person_none': return people.length ? `Without ${people.join(' or ')}` : 'No named people'
    case 'person_count':
      if ((cond.min ?? 0) === 0 && cond.max === 0) return 'No named people'
      return `${cond.min ?? 0}${cond.max !== undefined && cond.max !== null ? `–${cond.max}` : '+'} named people`
    case 'face_count':
      if ((cond.min ?? 0) === 0 && cond.max === 0) return 'No faces'
      return `${cond.min ?? 0}${cond.max !== undefined && cond.max !== null ? `–${cond.max}` : '+'} faces`
    case 'body_count':
      return `${cond.min ?? 1}+ people detected`
    case 'category_any': return categories.length ? `Moment: ${categories.join(', ')}` : 'Any moment'
    case 'category_none': return categories.length ? `Exclude: ${categories.join(', ')}` : 'No moment'
    case 'is_favorite': return cond.value ? 'Favorites only' : 'Not favorites'
    case 'is_duplicate': return cond.value ? 'Duplicate candidates' : 'Unique photos'
    case 'date_range': return `Dates ${cond.start ?? '…'} → ${cond.end ?? '…'}`
    case 'filename_contains': return `Filename has “${cond.text ?? ''}”`
    case 'analysis_error': return cond.value === false ? 'Skip failed files' : 'Analysis errors'
    case 'analyzed': return cond.value === false ? 'Not yet analyzed' : 'Analyzed photos'
    case 'unknown_faces': return cond.value ? 'Has unnamed faces' : 'No unnamed faces'
    default: return 'Custom rule'
  }
}

function flattenLeaves(nodes: TaxonomyNode[]): TaxonomyNode[] {
  const out: TaxonomyNode[] = []
  const walk = (list: TaxonomyNode[]) => {
    for (const node of list) {
      if (node.children.length) walk(node.children)
      else out.push(node)
    }
  }
  walk(nodes)
  return out
}

function findSiblingLeaves(nodes: TaxonomyNode[], parentId: number | null): TaxonomyNode[] {
  if (parentId === null) {
    return nodes.filter((node) => node.children.length === 0)
  }
  const walk = (list: TaxonomyNode[]): TaxonomyNode[] => {
    for (const node of list) {
      if (node.id === parentId) {
        return node.children.filter((child) => child.children.length === 0)
      }
      const found = walk(node.children)
      if (found.length) return found
    }
    return []
  }
  return walk(nodes)
}

export function OrganizePage() {
  const { libraryId, library } = useLibrary()
  const queryClient = useQueryClient()
  const toast = useToast()
  const strictMapped = Boolean(library.settings.organize_strict_mapped)
  const [includeDuplicates, setIncludeDuplicates] = useState(false)
  const [confirmMove, setConfirmMove] = useState(false)
  const [undoBatch, setUndoBatch] = useState<MoveBatch | null>(null)
  const [detailBatch, setDetailBatch] = useState<MoveBatch | null>(null)
  const [editorOpen, setEditorOpen] = useState(false)
  const [importOpen, setImportOpen] = useState(false)
  const [editing, setEditing] = useState<TaxonomyNode | null>(null)
  const [parentForNew, setParentForNew] = useState<number | null>(null)
  const [deleteNode, setDeleteNode] = useState<TaxonomyNode | null>(null)
  const [name, setName] = useState('')
  const [parentId, setParentId] = useState<string>('')
  const [priorityInput, setPriorityInput] = useState<string>('')
  const [enabled, setEnabled] = useState(true)
  const [conditions, setConditions] = useState<BuilderCondition[]>([makeCondition('person_exact')])
  const [advanced, setAdvanced] = useState(false)
  const [ruleJson, setRuleJson] = useState('')
  const [jsonError, setJsonError] = useState<string | null>(null)
  const initialised = useRef(false)

  const taxonomyQuery = useQuery({
    queryKey: ['taxonomy', libraryId],
    queryFn: () => api.get<TaxonomyResponse>(`/api/libraries/${libraryId}/taxonomy`),
  })
  const previewQuery = useQuery({
    queryKey: ['organize-preview', libraryId, includeDuplicates],
    queryFn: () =>
      api.get<OrganizePreview>(
        `/api/libraries/${libraryId}/organize/preview${qs({ include_duplicates: includeDuplicates })}`,
      ),
  })
  const peopleQuery = useQuery({
    queryKey: ['people', libraryId],
    queryFn: () => api.get<{ people: Person[] }>(`/api/libraries/${libraryId}/people`),
  })
  const categoriesQuery = useQuery({
    queryKey: ['categories', libraryId],
    queryFn: () => api.get<{ categories: Category[] }>(`/api/libraries/${libraryId}/categories`),
  })
  const movesQuery = useQuery({
    queryKey: ['moves', libraryId],
    queryFn: () => api.get<{ batches: MoveBatch[] }>(`/api/libraries/${libraryId}/moves?limit=12`),
  })
  const suggestionsQuery = useQuery({
    queryKey: ['suggestions', libraryId],
    queryFn: () => api.get<{ suggestions: Suggestion[] }>(`/api/libraries/${libraryId}/suggestions`),
  })
  const batchDetailQuery = useQuery({
    queryKey: ['move-batch', detailBatch?.id],
    queryFn: () => api.get<MoveBatch & { moves_list: MoveRecord[] }>(`/api/moves/${detailBatch!.id}`),
    enabled: Boolean(detailBatch),
  })

  const tree = taxonomyQuery.data?.tree ?? []
  const people = peopleQuery.data?.people ?? []
  const categories = categoriesQuery.data?.categories ?? []
  const peopleMap = useMemo(() => new Map(people.map((person) => [person.id, person])), [people])
  const categoriesMap = useMemo(() => new Map(categories.map((category) => [category.id, category])), [categories])
  const leaves = useMemo(() => flattenLeaves(tree), [tree])
  const evalOrder = useMemo(() => {
    const activeLeaves = leaves
      .filter((leaf) => Boolean(leaf.enabled))
      .slice()
      .sort((a, b) => (a.priority - b.priority) || (a.id - b.id))
    return new Map(activeLeaves.map((leaf, index) => [leaf.id, index + 1]))
  }, [leaves])
  const preview = previewQuery.data
  const pendingMoves = preview?.pending_moves ?? preview?.assigned ?? 0
  const alreadyInPlace = preview?.already_in_place ?? 0
  const batches = movesQuery.data?.batches ?? []
  const suggestions = suggestionsQuery.data?.suggestions ?? []
  const moveFolder = preview?.output_dir ?? ''

  const invalidate = () => {
    queryClient.invalidateQueries({ queryKey: ['taxonomy'] })
    queryClient.invalidateQueries({ queryKey: ['organize-preview'] })
    queryClient.invalidateQueries({ queryKey: ['suggestions'] })
    queryClient.invalidateQueries({ queryKey: ['moves'] })
    queryClient.invalidateQueries({ queryKey: ['stats'] })
    queryClient.invalidateQueries({ queryKey: ['albums'] })
    queryClient.invalidateQueries({ queryKey: ['constellation'] })
    queryClient.invalidateQueries({ queryKey: ['people'] })
    queryClient.invalidateQueries({ queryKey: ['person'] })
    queryClient.invalidateQueries({ queryKey: ['library'] })
  }

  const toggleStrictMapped = useMutation({
    mutationFn: (nextStrict: boolean) =>
      api.patch(`/api/libraries/${libraryId}`, {
        settings: { organize_strict_mapped: nextStrict },
      }),
    onSuccess: (_data, nextStrict) => {
      invalidate()
      toast.success(
        nextStrict ? 'Strict folder mapping enabled' : 'Auto person folders re-enabled',
        nextStrict
          ? 'New people will not auto-create Solo folders; unmapped photos stay untouched.'
          : 'New people can auto-create Solo folders again.',
      )
    },
    onError: (error) => toast.error('Could not update setting', (error as Error).message),
  })

  const openCreate = (parent: number | null = null) => {
    setEditing(null)
    setParentForNew(parent)
    setEditorOpen(true)
  }

  useEffect(() => {
    if (!editorOpen) {
      initialised.current = false
      return
    }
    if (initialised.current) return
    initialised.current = true
    if (editing) {
      setName(editing.name)
      setParentId(editing.parent_id ? String(editing.parent_id) : '')
      setPriorityInput(String(editing.priority))
      const hasRule = editing.rule && Object.keys(editing.rule).length > 0
      setEnabled(hasRule ? Boolean(editing.enabled) : true)
      const parsed = hasRule ? ruleToConditions(editing.rule) : null
      if (parsed) {
        setConditions(parsed)
        setAdvanced(false)
        setRuleJson(JSON.stringify(editing.rule, null, 2))
      } else if (!hasRule) {
        setConditions([makeCondition('person_exact')])
        setAdvanced(false)
        setRuleJson('')
      } else {
        setConditions([makeCondition('person_exact')])
        setAdvanced(true)
        setRuleJson(JSON.stringify(editing.rule, null, 2))
      }
    } else {
      setName('')
      setParentId(parentForNew ? String(parentForNew) : '')
      setPriorityInput('')
      setEnabled(true)
      setConditions([makeCondition('person_exact')])
      setAdvanced(false)
      setRuleJson('')
    }
    setJsonError(null)
  }, [editorOpen, editing, parentForNew])

  const createNode = useMutation({
    mutationFn: (payload: { name: string; parent_id: number | null; rule: Rule; priority?: number; enabled: boolean }) =>
      api.post(`/api/libraries/${libraryId}/taxonomy/nodes`, payload),
    onSuccess: () => {
      setEditorOpen(false)
      invalidate()
      toast.success('Folder rule added', 'Check the preview — nothing has moved yet.')
    },
    onError: (error) => toast.error('Could not create folder', (error as Error).message),
  })

  const patchNode = useMutation({
    mutationFn: (payload: { id: number; body: Record<string, unknown> }) =>
      api.patch(`/api/taxonomy/nodes/${payload.id}`, payload.body),
    onSuccess: () => {
      setEditorOpen(false)
      invalidate()
      toast.success('Folder updated')
    },
    onError: (error) => toast.error('Could not update folder', (error as Error).message),
  })

  const removeNode = useMutation({
    mutationFn: (id: number) => api.delete(`/api/taxonomy/nodes/${id}`),
    onSuccess: () => {
      setDeleteNode(null)
      invalidate()
      toast.success('Folder removed')
    },
    onError: (error) => toast.error('Could not remove folder', (error as Error).message),
  })

  const reorder = useMutation({
    mutationFn: (nodeIds: number[]) =>
      api.post(`/api/libraries/${libraryId}/taxonomy/reorder`, { node_ids: nodeIds }),
    onSuccess: () => invalidate(),
    onError: (error) => toast.error('Could not reorder folders', (error as Error).message),
  })

  const move = useMutation({
    mutationFn: () =>
      api.post(`/api/libraries/${libraryId}/organize`, { include_duplicates: includeDuplicates }),
    onSuccess: () => {
      setConfirmMove(false)
      queryClient.invalidateQueries({ queryKey: ['active-job', libraryId] })
      toast.info('Organizing started', 'Photos move in the background. Undo is always available.')
    },
    onError: (error) => toast.error('Could not start organizing', (error as Error).message),
  })

  const undo = useMutation({
    mutationFn: (batchId: string) => api.post(`/api/moves/${batchId}/undo`),
    onSuccess: () => {
      setUndoBatch(null)
      queryClient.invalidateQueries({ queryKey: ['active-job', libraryId] })
      toast.info('Undo started', 'Photos are moving back to their original paths.')
    },
    onError: (error) => toast.error('Could not undo', (error as Error).message),
  })

  const createSuggestion = useMutation({
    mutationFn: (suggestion: Suggestion) =>
      api.post(`/api/libraries/${libraryId}/taxonomy/nodes`, {
        name: suggestion.name,
        parent_id: null,
        priority: 20,
        rule: { type: 'person_exact', person_ids: suggestion.person_ids },
      }),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['taxonomy'] })
      queryClient.invalidateQueries({ queryKey: ['organize-preview'] })
      queryClient.invalidateQueries({ queryKey: ['suggestions'] })
      toast.success('Combo folder created', 'The preview has been refreshed.')
    },
    onError: (error) => toast.error('Could not create combo', (error as Error).message),
  })

  const saveEditor = () => {
    let rule: Rule
    if (advanced) {
      try {
        rule = JSON.parse(ruleJson)
        setJsonError(null)
      } catch (error) {
        setJsonError((error as Error).message)
        return
      }
    } else {
      if (!conditions.length && !enabled) {
        rule = {}
      } else {
        if (conditions.some((condition) =>
          ['person_exact', 'person_any', 'person_none', 'person_all'].includes(condition.type) && !condition.person_ids.length,
        )) {
          toast.error('Pick at least one person', 'Person conditions need someone selected.')
          return
        }
        if (conditions.some((condition) => ['category_any', 'category_none'].includes(condition.type) && !condition.category_ids.length)) {
          toast.error('Pick at least one moment', 'Category conditions need a moment selected.')
          return
        }
        rule = conditionsToRule(conditions)
      }
    }
    const parsedPriority = priorityInput.trim() ? Number(priorityInput.trim()) : undefined
    const body = {
      name: name.trim(),
      parent_id: parentId ? Number(parentId) : null,
      rule,
      enabled,
      ...(Number.isFinite(parsedPriority) ? { priority: parsedPriority } : {}),
    }
    if (editing) {
      patchNode.mutate({ id: editing.id, body })
    } else {
      createNode.mutate(body)
    }
  }

  const moveLeaf = (node: TaxonomyNode, direction: -1 | 1) => {
    const siblings = findSiblingLeaves(tree, node.parent_id)
    const siblingIds = siblings.map((item) => item.id)
    const index = siblingIds.indexOf(node.id)
    const target = index + direction
    if (index < 0 || target < 0 || target >= siblingIds.length) return
    const next = [...siblingIds]
    ;[next[index], next[target]] = [next[target], next[index]]
    reorder.mutate(next)
  }

  const parentOptions = useMemo(() => {
    const out: { id: number; label: string }[] = []
    const walk = (nodes: TaxonomyNode[], depth: number) => {
      for (const node of nodes) {
        out.push({ id: node.id, label: `${'— '.repeat(depth)}${node.name}` })
        if (node.children.length) walk(node.children, depth + 1)
      }
    }
    walk(tree, 0)
    return out.filter((option) => option.id !== editing?.id)
  }, [tree, editing])

  const updateCondition = (key: number, patch: Partial<BuilderCondition>) => {
    setConditions((current) => current.map((condition) => condition.key === key ? { ...condition, ...patch } : condition))
  }

  const canSaveEditor = name.trim().length > 0 && (advanced ? true : conditions.length > 0 || !enabled)

  return (
    <div className="organize-page">
      <PageHeader
        eyebrow={<><FolderTree size={14} /> Folder sorting</>}
        title="Organize into folders"
        description="Preview where every photo will move before anything changes. Rules apply from top to bottom, and every move can be undone."
        actions={
          <div className="organize-head-actions">
            <button type="button" className="btn btn--soft" onClick={() => setImportOpen(true)}>
              <FolderInput size={16} /> Use existing folders
            </button>
            <button type="button" className="btn btn--primary" onClick={() => openCreate(null)}>
              <FolderPlus size={16} /> New folder
            </button>
          </div>
        }
      />

      <div className="organize-summary">
        <div><strong>{leaves.length}</strong><span>folder rules</span></div>
        <div><strong>{preview ? formatNumber(pendingMoves) : '—'}</strong><span>ready to move</span></div>
        {alreadyInPlace > 0 ? (
          <div><strong>{formatNumber(alreadyInPlace)}</strong><span>already sorted</span></div>
        ) : null}
        <div><strong>{preview ? formatNumber(preview.unmatched) : '—'}</strong><span>unmatched</span></div>
        <div><strong>{preview ? formatNumber(preview.blocked_duplicates) : '—'}</strong><span>duplicates held back</span></div>
        <div className="organize-summary__path"><span>Output</span><code>{moveFolder}</code></div>
      </div>

      <div className="organize-layout">
        <section className="organize-tree-panel">
          <div className="organize-tree-head">
            <div>
              <h2>Folder rules</h2>
              <p>Rules are checked from top to bottom. The first match wins; unmatched photos stay untouched.</p>
            </div>
            <button type="button" className="btn btn--soft btn--small" onClick={() => openCreate(null)}>
              <Plus size={14} /> Add rule
            </button>
          </div>

          <div className="organize-strict-bar">
            <Toggle
              checked={strictMapped}
              onChange={(value) => toggleStrictMapped.mutate(value)}
              label="Strict mapped folders only"
              description="Only sort into folders you explicitly mapped — never auto-create Solo folders for new people."
            />
          </div>

          {taxonomyQuery.isLoading ? (
            <Spinner label="Building your folder tree…" />
          ) : tree.length ? (
            <div className="folder-tree">
              {tree.map((node) => (
                <FolderNode
                  key={node.id}
                  node={node}
                  depth={0}
                  siblingCount={tree.filter((item) => item.children.length === 0).length}
                  siblingIndex={tree.filter((item) => item.children.length === 0).findIndex((item) => item.id === node.id)}
                  evalOrder={evalOrder}
                  peopleMap={peopleMap}
                  categoriesMap={categoriesMap}
                  onEdit={(target) => { setEditing(target); setEditorOpen(true) }}
                  onDelete={(target) => setDeleteNode(target)}
                  onAdd={(parent) => openCreate(parent.id)}
                  onMove={moveLeaf}
                />
              ))}
            </div>
          ) : (
            <EmptyState
              icon={FolderTree}
              title="No folders yet"
              body="Import folders from your destination directory or create a custom folder rule to start sorting."
              action={
                <div className="organize-head-actions">
                  <button type="button" className="btn btn--soft" onClick={() => setImportOpen(true)}>
                    <FolderInput size={15} /> Use existing folders
                  </button>
                  <button type="button" className="btn btn--primary" onClick={() => openCreate(null)}>
                    <Plus size={15} /> Create folder
                  </button>
                </div>
              }
            />
          )}
        </section>

        <aside className="organize-rail">
          <section className="side-card move-card">
            <div className="move-card__head">
              <span className="eyebrow">Preview</span>
              <h3>
                {preview
                  ? pendingMoves > 0
                    ? `${formatNumber(pendingMoves)} photos ready to move`
                    : alreadyInPlace > 0
                      ? 'All matching photos are in place'
                      : '0 photos ready'
                  : 'Reading matches…'}
              </h3>
              <p>
                {preview
                  ? `${alreadyInPlace > 0 ? `${formatNumber(alreadyInPlace)} already in their mapped folder. ` : ''}${formatNumber(preview.unmatched)} unmatched stay untouched.`
                  : 'Folder rules are being applied to every photo.'}
              </p>
            </div>
            <div className="move-card__stats">
              <span><strong>{preview ? formatNumber(pendingMoves) : '—'}</strong> to move</span>
              <span><strong>{preview ? formatNumber(alreadyInPlace) : '—'}</strong> in place</span>
              <span><strong>{preview ? formatNumber(preview.unmatched) : '—'}</strong> untouched</span>
            </div>
            <div className="move-card__folders">
              {(preview?.folders ?? []).filter((folder) => folder.count > 0).slice(0, 6).map((folder) => {
                const folderPending = folder.pending_count ?? folder.count
                return (
                  <div key={folder.node_id}>
                    <span><Folder size={13} /> {folder.path}</span>
                    <strong>
                      {formatNumber(folderPending)}
                      {(folder.in_place_count ?? 0) > 0 ? <em> ({formatNumber(folder.in_place_count!)} in place)</em> : null}
                    </strong>
                  </div>
                )
              })}
              {(preview?.folders ?? []).filter((folder) => folder.count > 0).length > 6 ? (
                <span className="move-card__more">+{(preview?.folders ?? []).filter((folder) => folder.count > 0).length - 6} more folders</span>
              ) : null}
              {!preview?.assigned ? <p className="muted-copy">No photos match yet. Adjust rules or analyze the library.</p> : null}
            </div>
            <Toggle
              checked={includeDuplicates}
              onChange={setIncludeDuplicates}
              label="Include duplicate candidates"
              description="Off by default, so cleanup can happen first."
            />
            <button
              type="button"
              className="btn btn--primary btn--wide"
              disabled={!pendingMoves || move.isPending}
              onClick={() => setConfirmMove(true)}
            >
              <FolderTree size={15} /> Organize {preview ? formatNumber(pendingMoves) : ''} photos
            </button>
            <span className="move-card__note"><Check size={12} /> Preview only until you confirm. Every move is reversible.</span>
          </section>

          <section className="side-card">
            <h3><Sparkles size={15} /> People together</h3>
            <p className="side-card__copy">One-click combo folders from the pairs that appear most in your library.</p>
            {suggestions.length ? (
              <div className="suggestion-list">
                {suggestions.slice(0, 5).map((suggestion) => (
                  <div className="suggestion-row" key={suggestion.person_ids.join('-')}>
                    <span className="suggestion-dots">
                      {suggestion.colors.map((color, index) => <i key={index} style={{ background: color }} />)}
                    </span>
                    <span>
                      <strong>{suggestion.name}</strong>
                      <em>{plural(suggestion.count, 'photo')}</em>
                    </span>
                    <button
                      className="btn btn--tiny btn--soft"
                      onClick={() => createSuggestion.mutate(suggestion)}
                      disabled={createSuggestion.isPending}
                    >
                      <Plus size={11} /> Folder
                    </button>
                  </div>
                ))}
              </div>
            ) : (
              <p className="muted-copy">Pair suggestions appear once two people are recognised in several photos together.</p>
            )}
          </section>

          <section className="side-card">
            <h3><History size={15} /> Move history</h3>
            {batches.length ? (
              <div className="history-list">
                {batches.slice(0, 5).map((batch) => (
                  <div className="history-row" key={batch.id}>
                    <div>
                      <strong>{kindLabel(batch.kind)}</strong>
                      <span>{relativeTime(batch.completed_at ?? batch.created_at)} · {batch.moves} moved</span>
                      {batch.undo_status === 'done' ? <em className="history-row__undone">Undone</em> : null}
                    </div>
                    <div className="history-row__actions">
                      <button type="button" className="icon-btn" title="Details" aria-label="Details" onClick={() => setDetailBatch(batch)}>
                        <Layers size={14} />
                      </button>
                      {batch.can_undo ? (
                        <button type="button" className="icon-btn" title="Undo this move" aria-label="Undo this move" onClick={() => setUndoBatch(batch)}>
                          <Undo2 size={14} />
                        </button>
                      ) : null}
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <p className="muted-copy">No moves yet. Your originals stay where they are until you organize.</p>
            )}
          </section>
        </aside>
      </div>

      <Modal
        open={editorOpen}
        onClose={() => setEditorOpen(false)}
        title={editing ? `Edit “${editing.name}”` : 'New folder rule'}
        description="A folder is a name plus a rule. Conditions combine with AND."
        size="lg"
        footer={
          <>
            <button className="btn btn--ghost" onClick={() => setEditorOpen(false)}>Cancel</button>
            <button className="btn btn--primary" onClick={saveEditor} disabled={!canSaveEditor || createNode.isPending || patchNode.isPending}>
              {(createNode.isPending || patchNode.isPending) ? <Spinner size={15} /> : <Check size={15} />}
              {editing ? 'Save folder' : 'Create folder'}
            </button>
          </>
        }
      >
        <div className="folder-editor">
          <div className="editor-split">
            <Field label="Folder name">
              <input value={name} onChange={(event) => setName(event.target.value)} placeholder="e.g. Me & Maanav, Rooftop evenings" autoFocus />
            </Field>
            <Field label="Parent folder" hint="Leave blank for a top-level folder.">
              <select value={parentId} onChange={(event) => setParentId(event.target.value)}>
                <option value="">Top level</option>
                {parentOptions.map((option) => <option key={option.id} value={option.id}>{option.label}</option>)}
              </select>
            </Field>
          </div>
          <Field label="Evaluation priority" hint="Lower runs first. Custom folders start at 20; solo people start at 100; built-in fallbacks at 500+.">
            <input
              type="number"
              min={1}
              max={9999}
              value={priorityInput}
              onChange={(event) => setPriorityInput(event.target.value)}
              placeholder="Auto (20)"
            />
          </Field>

          <div className="rule-builder">
            <div className="rule-builder__head">
              <div>
                <strong>Conditions</strong>
                <span>All conditions below must match.</span>
              </div>
              <div className="rule-builder__tools">
                <button className={cx('btn btn--tiny', advanced ? 'btn--soft' : 'btn--ghost')} onClick={() => {
                  if (advanced) {
                    try {
                      const parsed = JSON.parse(ruleJson)
                      const converted = ruleToConditions(parsed)
                      if (converted) {
                        setConditions(converted)
                        setAdvanced(false)
                      } else {
                        toast.info('This rule is too complex for the simple builder', 'Keep editing it as JSON.')
                      }
                    } catch {
                      toast.error('Fix the JSON first')
                    }
                  } else {
                    setRuleJson(JSON.stringify(conditionsToRule(conditions), null, 2))
                    setAdvanced(true)
                  }
                }}>
                  {advanced ? 'Simple builder' : 'Edit as JSON'}
                </button>
              </div>
            </div>

            {advanced ? (
              <div className="rule-json">
                <textarea
                  rows={12}
                  value={ruleJson}
                  onChange={(event) => { setRuleJson(event.target.value); setJsonError(null) }}
                  spellCheck={false}
                />
                {jsonError ? <span className="inline-alert">{jsonError}</span> : null}
                <p className="field__hint">Supports op: and / or / not, plus nested conditions. Validated on save.</p>
              </div>
            ) : (
              <>
                {conditions.map((condition) => (
                  <div className="condition-card" key={condition.key}>
                    <div className="condition-card__head">
                      <span className="condition-card__num"><CircleDot size={12} /></span>
                      <select
                        value={condition.type}
                        aria-label="Condition type"
                        onChange={(event) => updateCondition(condition.key, { type: event.target.value as BuilderType })}
                      >
                        {(Object.keys(conditionLabels) as BuilderType[]).map((type) => (
                          <option key={type} value={type}>{conditionLabels[type]}</option>
                        ))}
                      </select>
                      <button
                        className="icon-btn"
                        onClick={() => setConditions((current) => current.filter((item) => item.key !== condition.key))}
                        aria-label="Remove condition"
                      >
                        <X size={14} />
                      </button>
                    </div>
                    <p className="condition-card__hint">{conditionDescriptions[condition.type]}</p>

                    {['person_exact', 'person_any', 'person_none', 'person_all'].includes(condition.type) ? (
                      <div className="person-picker">
                        {people.map((person) => {
                          const active = condition.person_ids.includes(person.id)
                          return (
                            <button
                              key={person.id}
                              type="button"
                              aria-pressed={active}
                              className={cx('person-pick', active && 'is-active')}
                              onClick={() => updateCondition(condition.key, {
                                person_ids: active
                                  ? condition.person_ids.filter((id) => id !== person.id)
                                  : [...condition.person_ids, person.id],
                              })}
                              style={active ? { borderColor: person.color, background: `${person.color}14` } : undefined}
                            >
                              <i style={{ background: person.color }} />
                              {person.name}
                            </button>
                          )
                        })}
                        {!people.length ? <span className="muted-copy">Add people first from the People page.</span> : null}
                      </div>
                    ) : null}

                    {['category_any', 'category_none'].includes(condition.type) ? (
                      <div className="person-picker">
                        {categories.filter((category) => category.enabled).map((category) => {
                          const active = condition.category_ids.includes(category.id)
                          return (
                            <button
                              key={category.id}
                              type="button"
                              aria-pressed={active}
                              className={cx('person-pick', active && 'is-active')}
                              onClick={() => updateCondition(condition.key, {
                                category_ids: active
                                  ? condition.category_ids.filter((id) => id !== category.id)
                                  : [...condition.category_ids, category.id],
                              })}
                            >
                              <i style={{ background: category.color }} />
                              {category.name}
                            </button>
                          )
                        })}
                      </div>
                    ) : null}

                    {['person_count', 'face_count'].includes(condition.type) ? (
                      <div className="condition-range">
                        <label>At least <input type="number" min={0} value={condition.min} onChange={(event) => updateCondition(condition.key, { min: event.target.value })} /></label>
                        <label>At most <input type="number" min={0} value={condition.max} onChange={(event) => updateCondition(condition.key, { max: event.target.value })} placeholder="No limit" /></label>
                      </div>
                    ) : null}

                    {['is_favorite', 'is_duplicate'].includes(condition.type) ? (
                      <label className="check-row check-row--inline">
                        <input
                          type="checkbox"
                          checked={condition.value}
                          onChange={(event) => updateCondition(condition.key, { value: event.target.checked })}
                        />
                        <span>
                          <strong>{condition.type === 'is_favorite' ? 'Must be a favorite' : 'Must be a duplicate candidate'}</strong>
                        </span>
                      </label>
                    ) : null}

                    {condition.type === 'date_range' ? (
                      <div className="condition-range">
                        <label>From <input type="date" value={condition.start} onChange={(event) => updateCondition(condition.key, { start: event.target.value })} /></label>
                        <label>To <input type="date" value={condition.end} onChange={(event) => updateCondition(condition.key, { end: event.target.value })} /></label>
                      </div>
                    ) : null}

                    {condition.type === 'filename_contains' ? (
                      <input
                        value={condition.text}
                        onChange={(event) => updateCondition(condition.key, { text: event.target.value })}
                        placeholder="e.g. IMG_2025, beach"
                      />
                    ) : null}
                  </div>
                ))}
                <div className="rule-add">
                  <select
                    value=""
                    aria-label="Add a condition"
                    onChange={(event) => {
                      if (!event.target.value) return
                      setConditions((current) => [...current, makeCondition(event.target.value as BuilderType)])
                      event.target.value = ''
                    }}
                  >
                    <option value="">Add a condition…</option>
                    {(Object.keys(conditionLabels) as BuilderType[]).map((type) => (
                      <option key={type} value={type}>{conditionLabels[type]}</option>
                    ))}
                  </select>
                  <span><ArrowDown size={12} /> Conditions are ANDed together</span>
                </div>
              </>
            )}
          </div>

          <Toggle
            checked={enabled}
            onChange={setEnabled}
            label="Folder active"
            description="Inactive folders keep their rule but are skipped when organizing."
          />
          <p className="modal-note"><Folder size={13} /> Folder paths use the rule order above and the parent hierarchy.</p>
        </div>
      </Modal>

      <ConfirmDialog
        open={confirmMove}
        onClose={() => setConfirmMove(false)}
        onConfirm={() => move.mutate()}
        title="Organize your library?"
        body={
          <>
            <p>
              <strong>{preview ? formatNumber(pendingMoves) : 0} photos</strong> will move into{' '}
              <code>{moveFolder}</code>.
              {alreadyInPlace > 0 ? ` ${formatNumber(alreadyInPlace)} already in their mapped folder are skipped.` : ''}
              {preview?.unmatched ? ` ${formatNumber(preview.unmatched)} unmatched photos stay where they are.` : ''}
            </p>
            <p className="confirm-note">Every move is logged. You can undo this run from Move history.</p>
          </>
        }
        confirmLabel="Start organizing"
        busy={move.isPending}
      />

      <ImportFoldersModal
        open={importOpen}
        onClose={() => setImportOpen(false)}
        libraryId={libraryId}
        people={people}
        existingLeaves={leaves}
        onImported={() => {
          setImportOpen(false)
          invalidate()
        }}
      />

      <ConfirmDialog
        open={Boolean(deleteNode)}
        onClose={() => setDeleteNode(null)}
        onConfirm={() => deleteNode && removeNode.mutate(deleteNode.id)}
        title={`Delete “${deleteNode?.name ?? ''}”?`}
        body={
          deleteNode?.children?.length
            ? `This removes this folder group and its ${plural(deleteNode.children.length, 'nested folder rule')} from future organize runs. Photos and files on disk are untouched.`
            : 'The rule disappears from future organize runs. Photos and files on disk are untouched.'
        }
        confirmLabel="Delete folder"
        tone="danger"
        busy={removeNode.isPending}
      />

      <ConfirmDialog
        open={Boolean(undoBatch)}
        onClose={() => setUndoBatch(null)}
        onConfirm={() => undoBatch && undo.mutate(undoBatch.id)}
        title="Undo this move?"
        body={`Restore ${undoBatch?.moves ?? 0} photos to their original paths. If a name has since been reused, PhotoFlow adds a safe suffix.`}
        confirmLabel="Restore photos"
        busy={undo.isPending}
      />

      <Modal
        open={Boolean(detailBatch)}
        onClose={() => setDetailBatch(null)}
        title="Move details"
        description={detailBatch ? `${kindLabel(detailBatch.kind)} · ${formatDateTime(detailBatch.completed_at ?? detailBatch.created_at)}` : undefined}
        size="lg"
      >
        {batchDetailQuery.isLoading ? <Spinner label="Reading the journal…" /> : (
          <div className="move-detail">
            <div className="move-detail__stats">
              <span><strong>{detailBatch?.moves ?? 0}</strong> moved</span>
              <span><strong>{detailBatch?.status ?? ''}</strong> status</span>
              <span><strong>{detailBatch?.undo_status ?? 'not undone'}</strong> undo</span>
            </div>
            <div className="move-detail__list">
              {batchDetailQuery.data?.moves_list?.slice(0, 300).map((move) => (
                <div className="move-detail__row" key={move.id}>
                  {move.thumb_url ? <img src={move.thumb_url} alt="" /> : <span className="move-detail__thumb"><ImageIcon size={14} /></span>}
                  <span>
                    <strong>{move.filename ?? move.to_name}</strong>
                    <em>{move.folder}</em>
                  </span>
                  <span className={cx('badge', move.status === 'done' ? 'badge--success' : 'badge--muted')}>{move.status}</span>
                </div>
              ))}
            </div>
            {batchDetailQuery.data?.moves_list && batchDetailQuery.data.moves_list.length > 300 ? (
              <p className="muted-copy">Showing the first 300 moves of {batchDetailQuery.data.moves_list.length}.</p>
            ) : null}
          </div>
        )}
      </Modal>
    </div>
  )
}

function FolderNode({
  node,
  depth,
  siblingIndex,
  siblingCount,
  evalOrder,
  peopleMap,
  categoriesMap,
  onEdit,
  onDelete,
  onAdd,
  onMove,
}: {
  node: TaxonomyNode
  depth: number
  siblingIndex: number
  siblingCount: number
  evalOrder: Map<number, number>
  peopleMap: Map<number, Person>
  categoriesMap: Map<number, Category>
  onEdit: (node: TaxonomyNode) => void
  onDelete: (node: TaxonomyNode) => void
  onAdd: (node: TaxonomyNode) => void
  onMove: (node: TaxonomyNode, direction: -1 | 1) => void
}) {
  const isLeaf = node.children.length === 0
  const isUnmapped = isLeaf && (!node.rule || Object.keys(node.rule).length === 0)
  const rank = evalOrder.get(node.id)
  const Icon = node.auto_person_id ? Users : depth === 0 && node.children.length ? Layers : Folder
  const description = isUnmapped
    ? 'Not mapped yet — leave paused until you assign someone or a rule'
    : isLeaf
      ? describeRule(node.rule, peopleMap, categoriesMap, node.name)
      : 'Folder group'
  const leafChildren = node.children.filter((child) => child.children.length === 0)
  return (
    <>
      <div className={cx('folder-node', !isLeaf && 'folder-node--group', !node.enabled && 'is-disabled')} style={{ marginLeft: depth * 20 }}>
        <span className={cx('folder-node__icon', Boolean(node.auto_person_id) && 'is-person')}>
          <Icon size={16} />
        </span>
        <div className="folder-node__copy">
          <div className="folder-node__title">
            {isLeaf && rank ? (
              <span className="folder-node__rank" title={`Evaluation order #${rank} (priority ${node.priority})`}>#{rank}</span>
            ) : null}
            <strong>{node.name}</strong>
            {node.is_system ? <span className="badge badge--muted">Built-in</span> : null}
            {node.auto_person_id ? <span className="badge badge--blue">Auto</span> : null}
            {isUnmapped ? <span className="badge badge--warn">Needs mapping</span> : null}
            {!isUnmapped && !node.enabled ? <span className="badge badge--warn">Paused</span> : null}
          </div>
          <span className="folder-node__rule">{description}</span>
          {isLeaf && node.sample_photos.length ? (
            <span className="folder-node__samples">
              {node.sample_photos.slice(0, 4).map((photo) => (
                <img key={photo.id} src={photo.thumb_small_url} alt="" loading="lazy" />
              ))}
            </span>
          ) : null}
        </div>
        <span className={cx('folder-node__count', !node.count && 'is-zero')}>{formatNumber(node.count)}</span>
        <div className="folder-node__actions">
          {isLeaf ? (
            <>
              <button type="button" className="icon-btn" onClick={() => onMove(node, -1)} disabled={siblingIndex <= 0} title="Move rule up" aria-label="Move rule up"><ArrowUp size={14} /></button>
              <button type="button" className="icon-btn" onClick={() => onMove(node, 1)} disabled={siblingIndex < 0 || siblingIndex >= siblingCount - 1} title="Move rule down" aria-label="Move rule down"><ArrowDown size={14} /></button>
            </>
          ) : (
            <button type="button" className="icon-btn" onClick={() => onAdd(node)} title="Add child folder" aria-label="Add child folder"><FolderPlus size={14} /></button>
          )}
          {isLeaf ? (
            <button type="button" className="icon-btn" onClick={() => onEdit(node)} title="Edit rule" aria-label="Edit rule"><Pencil size={14} /></button>
          ) : null}
          <button type="button" className="icon-btn icon-btn--danger" onClick={() => onDelete(node)} title="Delete folder" aria-label="Delete folder"><Trash2 size={14} /></button>
        </div>
      </div>
      {node.children.length ? (
        <div className="folder-children">
          {node.children.map((child) => {
            const childLeafIndex = leafChildren.findIndex((item) => item.id === child.id)
            return (
              <FolderNode
                key={child.id}
                node={child}
                depth={depth + 1}
                siblingIndex={childLeafIndex}
                siblingCount={leafChildren.length}
                evalOrder={evalOrder}
                peopleMap={peopleMap}
                categoriesMap={categoriesMap}
                onEdit={onEdit}
                onDelete={onDelete}
                onAdd={onAdd}
                onMove={onMove}
              />
            )
          })}
        </div>
      ) : null}
    </>
  )
}

type ImportPreset = 'unmapped' | 'person_solo' | 'person_all' | 'person_any' | 'any_people' | 'no_people' | 'all'

interface ImportDraftRow {
  name: string
  path: string
  imageCount: number
  childDirCount: number
  isInternal: boolean
  selected: boolean
  preset: ImportPreset
  personIds: number[]
}

const presetOptions: { value: ImportPreset; label: string }[] = [
  { value: 'unmapped', label: 'Unmapped (stay untouched)' },
  { value: 'person_solo', label: 'Solo person / exact people' },
  { value: 'person_all', label: 'Shared (all selected together)' },
  { value: 'person_any', label: 'Includes any selected person' },
  { value: 'any_people', label: 'Any photo with people' },
  { value: 'no_people', label: 'Photos without people' },
  { value: 'all', label: 'Everything else (catch-all)' },
]

function ruleToImportPreset(rule: Rule): { preset: ImportPreset; personIds: number[] } {
  if (!rule || !Object.keys(rule).length) return { preset: 'unmapped', personIds: [] }
  if ('type' in rule) {
    const cond = rule as RuleCondition
    if (cond.type === 'person_exact') return { preset: 'person_solo', personIds: cond.person_ids ?? [] }
    if (cond.type === 'person_all') return { preset: 'person_all', personIds: cond.person_ids ?? [] }
    if (cond.type === 'person_any') return { preset: 'person_any', personIds: cond.person_ids ?? [] }
    if (cond.type === 'all') return { preset: 'all', personIds: [] }
  }
  if ('op' in rule && rule.op === 'or') {
    const children = (rule as { children?: RuleCondition[] }).children ?? []
    if (children.some((c) => c.type === 'face_count' || c.type === 'body_count')) {
      return { preset: 'any_people', personIds: [] }
    }
  }
  if ('op' in rule && rule.op === 'and') {
    const children = (rule as { children?: RuleCondition[] }).children ?? []
    if (children.some((c) => c.type === 'face_count' && c.max === 0)) {
      return { preset: 'no_people', personIds: [] }
    }
  }
  return { preset: 'unmapped', personIds: [] }
}

function ImportFoldersModal({
  open,
  onClose,
  libraryId,
  people,
  existingLeaves,
  onImported,
}: {
  open: boolean
  onClose: () => void
  libraryId: number
  people: Person[]
  existingLeaves: TaxonomyNode[]
  onImported: () => void
}) {
  const toast = useToast()
  const [baseDir, setBaseDir] = useState<string | null>(null)
  const [pickerOpen, setPickerOpen] = useState(false)
  const [autoSuggested, setAutoSuggested] = useState(false)
  const [rows, setRows] = useState<ImportDraftRow[]>([])
  const [customName, setCustomName] = useState('')
  const [strictMapped, setStrictMapped] = useState(true)
  const [replaceExisting, setReplaceExisting] = useState(true)

  useEffect(() => {
    if (!open) {
      setBaseDir(null)
      setAutoSuggested(false)
      setPickerOpen(false)
    }
  }, [open])

  const existingQuery = useQuery({
    queryKey: ['existing-folders', libraryId, baseDir ?? '__root__'],
    queryFn: () =>
      api.get<ExistingFoldersResponse>(
        `/api/libraries/${libraryId}/taxonomy/existing-folders${qs({ base_dir: baseDir ?? undefined })}`,
      ),
    enabled: open,
  })

  useEffect(() => {
    if (!open || !existingQuery.data) return
    const data = existingQuery.data
    if (!baseDir && !autoSuggested && data.suggested_dir && data.suggested_dir !== data.scanned_dir) {
      setAutoSuggested(true)
      setBaseDir(data.suggested_dir)
      return
    }
    const folders = data.folders
    const inSubdirOrExternal = data.scanned_dir !== data.root_path
    const leafById = new Map(existingLeaves.map((leaf) => [leaf.id, leaf]))
    setRows(
      folders.map((folder) => {
        const internal = Boolean(folder.is_internal)
        const childDirs = folder.child_dir_count ?? 0
        const defaultSelect = inSubdirOrExternal
          ? !internal && (folder.already_mapped || childDirs === 0)
          : !internal && (folder.already_mapped || (childDirs === 0 && folder.image_count > 0))
        const existingNode = folder.existing_node_id ? leafById.get(folder.existing_node_id) : undefined
        const preserved = existingNode ? ruleToImportPreset(existingNode.rule) : { preset: 'unmapped' as ImportPreset, personIds: [] }
        return {
          name: folder.name,
          path: folder.path,
          imageCount: folder.image_count,
          childDirCount: childDirs,
          isInternal: internal,
          selected: defaultSelect,
          preset: preserved.preset,
          personIds: preserved.personIds,
        }
      }),
    )
    setStrictMapped(true)
    setReplaceExisting(true)
    setCustomName('')
  }, [open, existingQuery.data, baseDir, autoSuggested])

  const submit = useMutation({
    mutationFn: () => {
      const chosen = rows
        .filter((r) => r.selected)
        .map((r) => {
          const needsPeople = ['person_solo', 'person_all', 'person_any'].includes(r.preset)
          const valid = r.preset !== 'unmapped' && (!needsPeople || r.personIds.length > 0)
          return {
            name: r.name,
            preset: valid ? r.preset : 'unmapped',
            person_ids: r.personIds,
            enabled: valid,
          }
        })
      return api.post<{ created: number; updated: number; total_imported: number }>(
        `/api/libraries/${libraryId}/taxonomy/import-folders`,
        {
          base_dir: existingQuery.data?.scanned_dir ?? baseDir,
          use_in_place: true,
          strict_mapped: strictMapped,
          replace_existing: replaceExisting,
          folders: chosen,
        },
      )
    },
    onSuccess: (res) => {
      toast.success(
        `Configured ${res.total_imported} folder${res.total_imported === 1 ? '' : 's'}`,
        strictMapped
          ? 'Strict mapping is active — unmapped photos and people will not move.'
          : 'Your folder list is ready.',
      )
      onImported()
    },
    onError: (error) => toast.error('Could not import folders', (error as Error).message),
  })

  const updateRow = (name: string, patch: Partial<ImportDraftRow>) => {
    setRows((current) => current.map((row) => (row.name === name ? { ...row, ...patch } : row)))
  }

  const moveRow = (index: number, delta: -1 | 1) => {
    const target = index + delta
    if (target < 0 || target >= rows.length) return
    setRows((current) => {
      const next = [...current]
      ;[next[index], next[target]] = [next[target], next[index]]
      return next
    })
  }

  const addCustomFolder = () => {
    const cleaned = customName.trim()
    if (!cleaned) return
    if (rows.some((r) => r.name.toLowerCase() === cleaned.toLowerCase())) {
      updateRow(rows.find((r) => r.name.toLowerCase() === cleaned.toLowerCase())!.name, { selected: true })
      setCustomName('')
      return
    }
    const parentPath = existingQuery.data?.scanned_dir ?? ''
    setRows((current) => [
      ...current,
      {
        name: cleaned,
        path: parentPath ? `${parentPath}/${cleaned}` : cleaned,
        imageCount: 0,
        childDirCount: 0,
        isInternal: false,
        selected: true,
        preset: 'unmapped',
        personIds: [],
      },
    ])
    setCustomName('')
  }

  const selectedCount = rows.filter((r) => r.selected).length
  const scannedDir = existingQuery.data?.scanned_dir ?? baseDir ?? ''
  const rootPath = existingQuery.data?.root_path ?? ''
  const parentDir = existingQuery.data?.parent_dir ?? null
  const isSeparateDest = Boolean(rootPath && scannedDir && scannedDir !== rootPath)

  return (
    <>
      <Modal
        open={open}
        onClose={onClose}
        title="Use existing folders"
        description="Browse to any destination folder (inside this library or a separate folder Y), select which subfolders to keep, and map who goes where."
        size="lg"
        footer={
          <>
            <button type="button" className="btn btn--ghost" onClick={onClose}>Cancel</button>
            <button
              type="button"
              className="btn btn--primary"
              disabled={!selectedCount || submit.isPending}
              onClick={() => submit.mutate()}
            >
              {submit.isPending ? <Spinner size={15} /> : <Check size={15} />}
              Use {selectedCount} folder{selectedCount === 1 ? '' : 's'}
            </button>
          </>
        }
      >
        <div className="import-folders-modal">
          <div className="import-folders-location">
            <div className="import-folders-location__meta">
              <span>Destination folder (where pics move to)</span>
              <code>{scannedDir || 'Reading folder…'}</code>
              {rootPath ? (
                <em className="import-folders-location__hint">
                  {isSeparateDest
                    ? `Photos from ${rootPath} will move into the selected folders here.`
                    : 'Same as your library root — already-sorted photos stay untouched.'}
                </em>
              ) : null}
            </div>
            <div className="import-folders-location__actions">
              {isSeparateDest ? (
                <button
                  type="button"
                  className="btn btn--ghost btn--small"
                  onClick={() => {
                    setAutoSuggested(true)
                    setBaseDir(rootPath)
                  }}
                  title="Switch back to source library folder"
                >
                  Source X
                </button>
              ) : null}
              {parentDir ? (
                <button
                  type="button"
                  className="btn btn--ghost btn--small"
                  onClick={() => setBaseDir(parentDir)}
                  title="Go up one folder"
                >
                  <ArrowUp size={13} /> Up
                </button>
              ) : null}
              <button
                type="button"
                className="btn btn--soft btn--small"
                onClick={() => setPickerOpen(true)}
              >
                <FolderOpen size={13} /> Browse…
              </button>
            </div>
          </div>

          <div className="import-folders-toggles">
            <Toggle
              checked={strictMapped}
              onChange={setStrictMapped}
              label="Strict mapped mode"
              description="Stop auto-creating Solo folders for people. Only mapped rules move photos."
            />
            <Toggle
              checked={replaceExisting}
              onChange={setReplaceExisting}
              label="Remove built-in default folders (Groups, Other people, No people, Needs attention)"
              description="Only your chosen folders remain active."
            />
          </div>

          <div className="import-folders-add">
            <input
              value={customName}
              onChange={(event) => setCustomName(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === 'Enter') {
                  event.preventDefault()
                  addCustomFolder()
                }
              }}
              placeholder="Add another folder name (e.g. shared)"
              aria-label="Add another folder name"
            />
            <button type="button" className="btn btn--soft btn--small" onClick={addCustomFolder}>
              <Plus size={14} /> Add
            </button>
          </div>

          {existingQuery.isLoading ? (
            <Spinner label="Scanning subfolders…" />
          ) : rows.length ? (
            <>
              <div className="import-folders-toolbar">
                <span><strong>{selectedCount}</strong> of {rows.length} selected</span>
                <div>
                  <button
                    type="button"
                    className="text-link"
                    onClick={() => setRows((curr) => curr.map((r) => ({ ...r, selected: !r.isInternal })))}
                  >
                    Select photo folders
                  </button>
                  <button
                    type="button"
                    className="text-link"
                    onClick={() => setRows((curr) => curr.map((r) => ({ ...r, selected: false })))}
                  >
                    Clear
                  </button>
                </div>
              </div>
              <div className="import-folders-list">
                {rows.map((row, idx) => {
                  const showPeople = ['person_solo', 'person_all', 'person_any'].includes(row.preset)
                  return (
                    <div className={cx('import-folder-row', row.selected && 'is-selected')} key={row.name}>
                      <div className="import-folder-row__top">
                        <label className="import-folder-row__check">
                          <input
                            type="checkbox"
                            checked={row.selected}
                            onChange={(event) => updateRow(row.name, { selected: event.target.checked })}
                          />
                          <Folder size={15} />
                          <span>
                            <strong>{row.name}</strong>
                            <em>
                              {row.imageCount > 0 ? plural(row.imageCount, 'photo') : 'empty folder'}
                              {row.childDirCount > 0 ? ` · ${row.childDirCount} subfolders` : ''}
                              {row.isInternal ? ' · internal/archive' : ''}
                            </em>
                          </span>
                        </label>
                        <div className="import-folder-row__controls">
                          {row.childDirCount > 0 ? (
                            <button
                              type="button"
                              className="btn btn--tiny btn--soft"
                              onClick={() => setBaseDir(row.path)}
                            >
                              Open <ChevronRight size={12} />
                            </button>
                          ) : null}
                          {row.selected ? (
                            <>
                              <select
                                aria-label={`Mapping rule for ${row.name}`}
                                value={row.preset}
                                onChange={(event) => updateRow(row.name, { preset: event.target.value as ImportPreset })}
                              >
                                {presetOptions.map((opt) => (
                                  <option key={opt.value} value={opt.value}>{opt.label}</option>
                                ))}
                              </select>
                              <button
                                type="button"
                                className="icon-btn"
                                disabled={idx === 0}
                                onClick={() => moveRow(idx, -1)}
                                title="Move priority up"
                                aria-label={`Move ${row.name} up`}
                              >
                                <ArrowUp size={13} />
                              </button>
                              <button
                                type="button"
                                className="icon-btn"
                                disabled={idx === rows.length - 1}
                                onClick={() => moveRow(idx, 1)}
                                title="Move priority down"
                                aria-label={`Move ${row.name} down`}
                              >
                                <ArrowDown size={13} />
                              </button>
                            </>
                          ) : null}
                        </div>
                      </div>
                      {row.selected && showPeople ? (
                        <div className="import-folder-row__people">
                          {people.length ? people.map((person) => {
                            const active = row.personIds.includes(person.id)
                            return (
                              <button
                                key={person.id}
                                type="button"
                                aria-pressed={active}
                                className={cx('person-pick', active && 'is-active')}
                                onClick={() =>
                                  updateRow(row.name, {
                                    personIds: active
                                      ? row.personIds.filter((id) => id !== person.id)
                                      : [...row.personIds, person.id],
                                  })
                                }
                                style={active ? { borderColor: person.color, background: `${person.color}14` } : undefined}
                              >
                                <i style={{ background: person.color }} />
                                {person.name}
                              </button>
                            )
                          }) : (
                            <span className="muted-copy">No named people yet — you can leave Unmapped now and assign people from the People page later.</span>
                          )}
                        </div>
                      ) : null}
                    </div>
                  )
                })}
              </div>
            </>
          ) : (
            <p className="muted-copy">No existing subfolders were found in this folder. Type a folder name above to create one, or click Up / Browse.</p>
          )}
        </div>
      </Modal>

      <FolderPicker
        open={pickerOpen}
        initialPath={scannedDir || undefined}
        title="Choose destination folder"
        description="Select the folder Y that holds your sorted subfolders (or where your organized folders should live)."
        onClose={() => setPickerOpen(false)}
        onSelect={(chosenPath) => {
          setAutoSuggested(true)
          setBaseDir(chosenPath)
          setPickerOpen(false)
        }}
      />
    </>
  )
}
