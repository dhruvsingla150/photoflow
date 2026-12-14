import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  ArrowUpRight,
  Check,
  Eye,
  Pencil,
  Plus,
  Sparkles,
  Trash2,
  Wand2,
  X,
} from 'lucide-react'
import { api } from '../lib/api'
import { useLibrary } from '../lib/context'
import { useToast } from '../lib/toast'
import type { Category, PhotoItem } from '../lib/types'
import { formatNumber, plural } from '../lib/format'
import { categoryIconChoices, iconFor } from '../lib/icons'
import {
  ConfirmDialog,
  EmptyState,
  Field,
  Modal,
  PageHeader,
  RangeField,
  Spinner,
  Toggle,
  cx,
} from '../components/ui'

interface Draft {
  name: string
  prompts: string[]
  negative_prompts: string[]
  icon: string
  color: string
  threshold: number
  margin: number
  enabled: boolean
}

interface PreviewResult {
  count: number
  items: PhotoItem[]
  top_ids: number[]
  mean_score: number
  p90: number
}

const colors = [
  '#3E7CB1', '#E4572E', '#D68C45', '#4C956C', '#8E6C88', '#5B5F97',
  '#2A9D8F', '#C44536', '#B56576', '#6D597A', '#7A8B6F', '#B08968',
]

const examples = [
  'a close-up of a plate of food on a table',
  'a photo taken at the beach with sea and sand',
  'a screenshot of a phone with text on screen',
  'a street scene with buildings at night',
]

function emptyDraft(): Draft {
  return {
    name: '',
    prompts: [''],
    negative_prompts: [],
    icon: 'sparkles',
    color: colors[0],
    threshold: 0.1,
    margin: 0.015,
    enabled: true,
  }
}

export function CategoriesPage() {
  const { libraryId } = useLibrary()
  const queryClient = useQueryClient()
  const toast = useToast()
  const [editorOpen, setEditorOpen] = useState(false)
  const [editing, setEditing] = useState<Category | null>(null)
  const [draft, setDraft] = useState<Draft>(emptyDraft)
  const [preview, setPreview] = useState<PreviewResult | null>(null)
  const [deleteTarget, setDeleteTarget] = useState<Category | null>(null)
  const [negativeMode, setNegativeMode] = useState(false)

  const categoriesQuery = useQuery({
    queryKey: ['categories', libraryId],
    queryFn: () => api.get<{ categories: Category[] }>(`/api/libraries/${libraryId}/categories`),
  })
  const categories = categoriesQuery.data?.categories ?? []
  const enabledCount = categories.filter((category) => category.enabled).length

  const previewMutation = useMutation({
    mutationFn: () =>
      api.post<PreviewResult>(`/api/libraries/${libraryId}/categories/preview`, {
        prompts: draft.prompts.filter((prompt) => prompt.trim()),
        negative_prompts: draft.negative_prompts.filter((prompt) => prompt.trim()),
        threshold: draft.threshold,
        margin: draft.margin,
      }),
    onSuccess: (result) => setPreview(result),
    onError: (error) => toast.error('Preview failed', (error as Error).message),
  })

  const save = useMutation({
    mutationFn: () => {
      const payload = {
        name: draft.name.trim(),
        prompts: draft.prompts.filter((prompt) => prompt.trim()),
        negative_prompts: draft.negative_prompts.filter((prompt) => prompt.trim()),
        icon: draft.icon,
        color: draft.color,
        threshold: draft.threshold,
        margin: draft.margin,
        enabled: draft.enabled,
      }
      return editing
        ? api.patch<Category>(`/api/categories/${editing.id}`, payload)
        : api.post<Category>(`/api/libraries/${libraryId}/categories`, payload)
    },
    onSuccess: () => {
      setEditorOpen(false)
      setPreview(null)
      queryClient.invalidateQueries({ queryKey: ['categories'] })
      queryClient.invalidateQueries({ queryKey: ['albums'] })
      queryClient.invalidateQueries({ queryKey: ['stats'] })
      queryClient.invalidateQueries({ queryKey: ['photos'] })
      queryClient.invalidateQueries({ queryKey: ['library'] })
      queryClient.invalidateQueries({ queryKey: ['active-job', libraryId] })
      toast.success(editing ? 'Moment updated' : 'Moment created', 'Tagged across your analyzed library.')
    },
    onError: (error) => toast.error('Could not save moment', (error as Error).message),
  })

  const remove = useMutation({
    mutationFn: (categoryId: number) => api.delete(`/api/categories/${categoryId}`),
    onSuccess: () => {
      setDeleteTarget(null)
      setEditorOpen(false)
      queryClient.invalidateQueries({ queryKey: ['categories'] })
      queryClient.invalidateQueries({ queryKey: ['albums'] })
      queryClient.invalidateQueries({ queryKey: ['stats'] })
      queryClient.invalidateQueries({ queryKey: ['photos'] })
      toast.success('Moment removed')
    },
    onError: (error) => toast.error('Could not remove moment', (error as Error).message),
  })

  useEffect(() => {
    if (!editorOpen) return
    if (editing) {
      setDraft({
        name: editing.name,
        prompts: editing.prompts.length ? editing.prompts : [''],
        negative_prompts: editing.negative_prompts,
        icon: editing.icon,
        color: editing.color,
        threshold: editing.threshold,
        margin: editing.margin,
        enabled: Boolean(editing.enabled),
      })
    } else {
      setDraft(emptyDraft())
    }
    setPreview(null)
    setNegativeMode(false)
  }, [editorOpen, editing])

  const openCreate = () => {
    setEditing(null)
    setEditorOpen(true)
  }
  const openEdit = (category: Category) => {
    setEditing(category)
    setEditorOpen(true)
  }

  const updatePrompt = (index: number, value: string) => {
    setDraft((current) => {
      const prompts = [...current.prompts]
      prompts[index] = value
      return { ...current, prompts }
    })
    setPreview(null)
  }

  const setField = <K extends keyof Draft>(key: K, value: Draft[K]) => {
    setDraft((current) => ({ ...current, [key]: value }))
    setPreview(null)
  }

  const canSave = draft.name.trim().length > 0 && draft.prompts.some((prompt) => prompt.trim().length > 0)
  const chosenIcon = iconFor(draft.icon)
  const ChosenIcon = chosenIcon
  const previewPhotos = useMemo(() => preview?.items ?? [], [preview])

  return (
    <div className="categories-page">
      <PageHeader
        eyebrow={<><Sparkles size={14} /> Visual scene finder</>}
        title="Moments & scenes"
        description="Describe any scene, mood, or object in plain words. PhotoFlow uses local vision understanding to gather matching frames."
        actions={<button className="btn btn--primary" onClick={openCreate}><Plus size={16} /> New moment</button>}
      />

      <div className="categories-summary">
        <div><strong>{enabledCount}</strong><span>active moments</span></div>
        <div><strong>{categories.reduce((sum, category) => sum + category.count, 0).toLocaleString()}</strong><span>photos tagged</span></div>
        <div><strong>SigLIP</strong><span>vision-language model</span></div>
        <div className="categories-summary__note">Prompts are private and stored locally.</div>
      </div>

      {categoriesQuery.isLoading ? (
        <div className="category-cards">
          {Array.from({ length: 6 }).map((_, index) => <span className="category-card category-card--skeleton" key={index} />)}
        </div>
      ) : categories.length ? (
        <div className="category-cards">
          {categories.map((category) => {
            const Icon = iconFor(category.icon)
            return (
              <article key={category.id} className={cx('category-card', !category.enabled && 'is-disabled')}>
                <Link className="category-card__cover" to={`/l/${libraryId}/photos?category_id=${category.id}`}>
                  <span className="category-card__mosaic">
                    {Array.from({ length: 4 }).map((_, index) => {
                      const photoId = category.cover_photo_ids[index]
                      return photoId
                        ? <img key={index} src={`/api/media/photo/${photoId}/thumb/512`} alt="" loading="lazy" />
                        : <span key={index} style={{ background: `${category.color}16` }} />
                    })}
                  </span>
                  <span className="category-card__wash" style={{ background: `linear-gradient(180deg, transparent 30%, ${category.color}66)` }} />
                  <span className="category-card__icon" style={{ background: category.color }}><Icon size={17} /></span>
                  {!category.enabled ? <span className="category-card__off">Paused</span> : null}
                  <span className="category-card__count">{formatNumber(category.count)}</span>
                </Link>
                <div className="category-card__body">
                  <div className="category-card__title-row">
                    <div>
                      <strong>{category.name}</strong>
                      <span>{plural(category.count, 'photo')}</span>
                    </div>
                    <div className="category-card__actions">
                      <Link className="icon-btn" to={`/l/${libraryId}/photos?category_id=${category.id}`} title="View photos" aria-label={`View photos in ${category.name}`}>
                        <Eye size={15} />
                      </Link>
                      <button type="button" className="icon-btn" onClick={() => openEdit(category)} title="Edit moment" aria-label={`Edit ${category.name}`}>
                        <Pencil size={15} />
                      </button>
                    </div>
                  </div>
                  <p>{category.prompts[0] ?? 'No prompt yet.'}</p>
                  <div className="category-card__meta">
                    <span>threshold {category.threshold.toFixed(2)}</span>
                    {category.is_default ? <span className="badge badge--muted">Built-in</span> : null}
                    <Link to={`/l/${libraryId}/photos?category_id=${category.id}`}>Browse <ArrowUpRight size={12} /></Link>
                  </div>
                </div>
              </article>
            )
          })}
          <button className="category-card category-card--add" onClick={openCreate}>
            <span className="category-card--add__icon"><Plus size={22} /></span>
            <strong>Create a moment</strong>
            <span>Describe what you want to find.</span>
          </button>
        </div>
      ) : (
        <EmptyState
          icon={Sparkles}
          title="No moments yet"
          body="Create your first semantic category. Describe the scene — PhotoFlow finds it."
          action={<button className="btn btn--primary" onClick={openCreate}><Plus size={15} /> Create a moment</button>}
        />
      )}

      <Modal
        open={editorOpen}
        onClose={() => setEditorOpen(false)}
        title={editing ? 'Edit moment' : 'Create a moment'}
        description="Write the prompt the way you would describe the photo to a friend."
        size="xl"
        footer={
          <>
            {editing ? (
              <button className="btn btn--ghost btn--danger-text" onClick={() => setDeleteTarget(editing)}>
                <Trash2 size={14} /> Delete
              </button>
            ) : <span />}
            <div className="modal-foot-actions">
              <button className="btn btn--ghost" onClick={() => setEditorOpen(false)}>Cancel</button>
              <button className="btn btn--primary" onClick={() => save.mutate()} disabled={!canSave || save.isPending}>
                {save.isPending ? <Spinner size={15} /> : <Check size={15} />}
                {editing ? 'Save changes' : 'Create moment'}
              </button>
            </div>
          </>
        }
      >
        <div className="category-editor">
          <div className="category-editor__form">
            <div className="editor-identity">
              <span className="editor-identity__icon" style={{ background: draft.color }}>
                <ChosenIcon size={22} />
              </span>
              <Field label="Name" className="editor-identity__field">
                <input
                  value={draft.name}
                  onChange={(event) => setField('name', event.target.value)}
                  placeholder="e.g. Golden hour, Coffee runs, Rooftops"
                  autoFocus
                />
              </Field>
            </div>

            <div className="editor-group">
              <div className="editor-group__head">
                <div>
                  <strong>Positive prompts</strong>
                  <span>One line per visual idea. More variety helps.</span>
                </div>
                <button
                  className="btn btn--tiny btn--soft"
                  onClick={() => setDraft((current) => ({ ...current, prompts: [...current.prompts, ''] }))}
                >
                  <Plus size={12} /> Add prompt
                </button>
              </div>
              {draft.prompts.map((prompt, index) => (
                <div className="prompt-row" key={index}>
                  <input
                    value={prompt}
                    onChange={(event) => updatePrompt(index, event.target.value)}
                    placeholder={examples[index % examples.length]}
                  />
                  <button
                    className="icon-btn"
                    onClick={() => setDraft((current) => ({
                      ...current,
                      prompts: current.prompts.length === 1 ? [''] : current.prompts.filter((_, i) => i !== index),
                    }))}
                    disabled={draft.prompts.length === 1}
                    aria-label="Remove prompt"
                  >
                    <X size={14} />
                  </button>
                </div>
              ))}
              <button className="prompt-hint" onClick={() => setField('prompts', [...draft.prompts.filter(Boolean), examples[draft.prompts.filter(Boolean).length % examples.length]])}>
                <Wand2 size={12} /> Try an example
              </button>
            </div>

            <div className="editor-group">
              <button type="button" className="editor-collapse" aria-expanded={negativeMode} onClick={() => setNegativeMode((value) => !value)}>
                <span>
                  <strong>Negative prompts</strong>
                  <em>Optional — things this moment is not.</em>
                </span>
                <span>{negativeMode ? '−' : '+'}</span>
              </button>
              {negativeMode ? (
                <>
                  {draft.negative_prompts.map((prompt, index) => (
                    <div className="prompt-row" key={index}>
                      <input
                        value={prompt}
                        placeholder="e.g. a screenshot, a blurry photo"
                        onChange={(event) => {
                          const negative = [...draft.negative_prompts]
                          negative[index] = event.target.value
                          setField('negative_prompts', negative)
                        }}
                      />
                      <button
                        className="icon-btn"
                        onClick={() => setField('negative_prompts', draft.negative_prompts.filter((_, i) => i !== index))}
                        aria-label="Remove negative prompt"
                      >
                        <X size={14} />
                      </button>
                    </div>
                  ))}
                  <button className="btn btn--tiny btn--soft" onClick={() => setField('negative_prompts', [...draft.negative_prompts, ''])}>
                    <Plus size={12} /> Add negative
                  </button>
                </>
              ) : null}
            </div>

            <div className="editor-split">
              <div className="editor-group">
                <strong className="editor-label">Icon</strong>
                <div className="icon-picker">
                  {categoryIconChoices.map((name) => {
                    const Icon = iconFor(name)
                    return (
                      <button
                        key={name}
                        className={cx('icon-pick', draft.icon === name && 'is-active')}
                        onClick={() => setField('icon', name)}
                        aria-label={name}
                      >
                        <Icon size={16} />
                      </button>
                    )
                  })}
                </div>
              </div>
              <div className="editor-group">
                <strong className="editor-label">Colour</strong>
                <div className="swatch-row swatch-row--wrap">
                  {colors.map((swatch) => (
                    <button
                      key={swatch}
                      className={cx('swatch swatch--sm', draft.color === swatch && 'is-active')}
                      style={{ background: swatch }}
                      onClick={() => setField('color', swatch)}
                      aria-label={`Use ${swatch}`}
                    />
                  ))}
                </div>
              </div>
            </div>

            <div className="editor-group">
              <RangeField
                label="Confidence threshold"
                value={draft.threshold}
                min={0.02}
                max={0.3}
                step={0.005}
                onChange={(value) => setField('threshold', value)}
                format={(value) => value.toFixed(3)}
                hint="Lower finds more; higher is more precise."
              />
              <RangeField
                label="Margin over generic photos"
                value={draft.margin}
                min={0}
                max={0.08}
                step={0.005}
                onChange={(value) => setField('margin', value)}
                format={(value) => value.toFixed(3)}
                hint="How much the match must beat a plain 'photo' prompt."
              />
            </div>

            {editing ? (
              <Toggle
                checked={draft.enabled}
                onChange={(value) => setField('enabled', value)}
                label="Active"
                description="Paused moments keep their prompt but stop tagging photos."
              />
            ) : null}
          </div>

          <aside className="category-editor__preview">
            <div className="preview-head">
              <div>
                <span className="eyebrow">Live preview</span>
                <h3>See the match</h3>
              </div>
              <button
                className="btn btn--soft btn--small"
                onClick={() => previewMutation.mutate()}
                disabled={!canSave || previewMutation.isPending}
              >
                {previewMutation.isPending ? <Spinner size={14} /> : <Wand2 size={14} />}
                Preview
              </button>
            </div>

            {preview ? (
              <>
                <div className="preview-stat">
                  <strong>{formatNumber(preview.count)}</strong>
                  <span>photos would match</span>
                </div>
                <div className="preview-bars">
                  <div>
                    <span>Average score</span>
                    <strong>{preview.mean_score.toFixed(3)}</strong>
                  </div>
                  <div>
                    <span>Top 10% score</span>
                    <strong>{preview.p90.toFixed(3)}</strong>
                  </div>
                </div>
                <div className="preview-strip">
                  {previewPhotos.slice(0, 12).map((photo) => (
                    <img key={photo.id} src={photo.thumb_small_url} alt="" loading="lazy" />
                  ))}
                </div>
                {!previewPhotos.length ? (
                  <p className="muted-copy">Nothing crosses the threshold yet. Try a wider prompt or lower the threshold.</p>
                ) : null}
                <p className="preview-note">Preview never saves tags. Save the moment to apply it.</p>
              </>
            ) : (
              <div className="preview-placeholder">
                <span><Eye size={21} /></span>
                <strong>Try your prompt</strong>
                <p>Preview scans the library with this prompt and shows how many photos would match.</p>
                <button className="btn btn--ghost btn--small" onClick={() => previewMutation.mutate()} disabled={!canSave}>
                  Run a preview
                </button>
              </div>
            )}
          </aside>
        </div>
      </Modal>

      <ConfirmDialog
        open={Boolean(deleteTarget)}
        onClose={() => setDeleteTarget(null)}
        onConfirm={() => deleteTarget && remove.mutate(deleteTarget.id)}
        title={`Delete ${deleteTarget?.name ?? 'moment'}?`}
        body="The moment and its tags are removed. Photos and files are untouched."
        confirmLabel="Delete moment"
        tone="danger"
        busy={remove.isPending}
      />
    </div>
  )
}
