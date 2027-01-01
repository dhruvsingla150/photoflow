export interface Job {
  id: number
  library_id: number | null
  kind: string
  stage: string | null
  status: 'queued' | 'running' | 'done' | 'failed' | 'cancelled'
  progress: number
  total: number
  done: number
  message: string | null
  error: string | null
  meta_json: string
  cancel_requested: number
  created_at: string
  started_at: string | null
  finished_at: string | null
}

export interface LibrarySettings {
  analysis_mode: 'past' | 'thorough' | 'fast'
  det_thresh: number
  match_threshold: number
  match_margin: number
  high_conf: number
  review_band: number
  unknown_face_min_quality: number
  cluster_eps: number
  cluster_min_samples: number
  cluster_max_faces: number
  duplicate_hamming: number
  burst_hamming: number
  burst_seconds: number
  semantic_threshold: number
  semantic_margin: number
  body_detection: boolean
  thumb_quality: number
  output_dir: string | null
  organize_skip_duplicates: boolean
  organize_strict_mapped?: boolean
  include_subdirs?: string[]
  max_photos?: number | null
}

export interface LibrarySummary {
  id: number
  name: string
  root_path: string
  output_dir: string
  status: string
  created_at: string
  last_analyzed_at: string | null
  photos: number
  analyzed?: number
  people: number
  active_job: Job | null
}

export interface LibraryDetail {
  library: {
    id: number
    name: string
    root_path: string
    output_dir: string
    status: string
    created_at: string
    last_analyzed_at: string | null
    settings: LibrarySettings
    excluded: {
      counts?: Record<string, number>
      sizes?: Record<string, number>
      total_count?: number
      total_size?: number
    }
  }
  active_job: Job | null
  jobs: Job[]
}

export interface PhotoPerson {
  id: number
  name: string
  color: string
  score: number
}

export interface PhotoCategory {
  id: number
  name: string
  color: string
  icon: string
  score: number
  margin?: number
}

export interface PhotoItem {
  id: number
  filename: string
  taken_at: string | null
  width: number | null
  height: number | null
  size: number
  ext: string
  is_favorite: boolean
  dupe_status: string | null
  duplicate_group_id: number | null
  is_missing: boolean
  analysis_status: string
  people: PhotoPerson[]
  categories: PhotoCategory[]
  thumb_url: string
  thumb_small_url: string
  preview_url: string
  semantic_score?: number | null
}

export interface Face {
  id: number
  face_url: string
  quality: number | null
  det_score: number | null
  photo_id: number | null
  photo_thumb_url: string | null
  match_status: string | null
  match_score?: number | null
  person_id: number | null
  candidate_name: string | null
  candidate_color: string | null
  x1?: number
  y1?: number
  x2?: number
  y2?: number
  bbox?: number[]
}

export interface DuplicateMember extends PhotoItem {}

export interface DuplicateGroup {
  id: number
  kind: 'exact' | 'near' | 'burst' | string
  status: string
  member_count: number
  bytes_saved: number
  recommended_photo_id: number | null
  members: DuplicateMember[]
  allowed_actions: boolean
}

export interface PhotoDetail {
  photo: PhotoItem
  path: string
  rel_path: string
  camera: string | null
  sharpness: number | null
  brightness: number | null
  sha256: string | null
  face_count: number
  body_count: number
  recognized_count: number
  unknown_face_count: number
  faces: Face[]
  people: PhotoPerson[]
  categories: PhotoCategory[]
  duplicate_group: DuplicateGroup | null
}

export interface PersonRef {
  id: number
  person_id: number
  photo_id: number | null
  face_id: number | null
  crop_url: string
  is_auto: number
  quality: number
  created_at: string
}

export interface Person {
  id: number
  library_id: number | null
  name: string
  color: string
  threshold: number | null
  notes: string | null
  priority?: number
  is_ignored: number
  photo_count: number
  total_photo_count?: number
  ref_count: number
  cover_face_ids: number[]
  cover_ref_ids?: number[]
  avatar_url?: string | null
  avatar_face_id?: number | null
  avatar_ref_id?: number | null
  review_face_count: number
  mapped_folders?: PersonFolderMapping[]
  refs?: PersonRef[]
  faces?: Face[]
  photos?: PhotoItem[]
}

export interface Cluster {
  id: number
  library_id: number
  label: string | null
  size: number
  suggested_person_id: number | null
  suggestion_score: number | null
  status: string
  face_ids: number[]
  suggestion: { person_id: number; name: string; color: string; ratio: number } | null
}

export interface ClusterCoverage {
  quality_faces: number
  clustered_faces: number
  unclustered_faces: number
  cap: number
  capped: boolean
}

export interface ClusterDetail extends Omit<Cluster, 'face_ids'> {
  faces: {
    id: number
    photo_id: number
    quality: number
    person_id: number | null
    match_status: string
    crop_path: string
    filename: string
    taken_at: string | null
    face_url: string
  }[]
}

export interface Category {
  id: number
  library_id: number
  name: string
  slug: string
  icon: string
  color: string
  prompts: string[]
  negative_prompts: string[]
  threshold: number
  margin: number
  is_default: number
  enabled: number
  kind: string
  count: number
  cover_photo_ids: number[]
  created_at: string
}

export interface PersonCard {
  id: number
  name: string
  color: string
  priority?: number
  count: number
  cover_face_ids: number[]
  cover_ref_ids?: number[]
  avatar_url?: string | null
  threshold: number | null
  review_count: number
}

export interface PairCard {
  id: string
  kind: 'pair'
  name: string
  person_ids: [number, number]
  count: number
  color: string
  cover_photo_id: number | null
  colors: [string, string]
}

export interface CategoryCard {
  id: number
  name: string
  slug: string
  icon: string
  color: string
  count: number
  cover_photo_ids: number[]
  threshold: number
  is_default: boolean
  prompts: string[]
}

export interface SystemCard {
  id: string
  kind: string
  name: string
  count: number
  photo_count?: number
  saved_bytes?: number
  color: string
  icon: string
}

export interface Stats {
  photos: number
  analyzed: number
  analyzed_pct: number
  discovered_images?: number | null
  scope_limited?: boolean
  people: number
  faces: number
  favorites: number
  category_count: number
  duplicate_groups: number
  duplicate_photos: number
  duplicate_saved_bytes: number
  library_size_bytes: number
  ignored: {
    counts?: Record<string, number>
    sizes?: Record<string, number>
    total_count?: number
    total_size?: number
  }
  other_people: number
  no_people: number
  unassigned_faces: number
  review_faces: number
  videos: number
  last_analyzed_at: string | null
  status: string
}

export interface AlbumsResponse {
  people: PersonCard[]
  pairs: PairCard[]
  categories: CategoryCard[]
  system: SystemCard[]
  stats: Stats
}

export interface ConstellationItem {
  id: number
  thumb: string | null
  filename?: string
  color: string
  kind: 'person' | 'tag' | 'other'
  person_id?: number | null
  person_name?: string | null
  category_id?: number | null
  category_name?: string | null
  folder_id?: number | null
  folder_name?: string | null
  folder_color?: string | null
}

export interface OrbitFolder {
  id: number
  name: string
  path: string
  count: number
  color: string
  sample_ids: number[]
}

export interface TaxonomyNode {
  id: number
  library_id: number
  parent_id: number | null
  name: string
  rule: Rule
  priority: number
  color: string | null
  icon: string | null
  auto_person_id: number | null
  enabled: number
  is_system: number
  created_at: string
  children: TaxonomyNode[]
  direct_count: number
  count: number
  sample_photos: PhotoItem[]
}

export interface RuleCondition {
  type: string
  person_ids?: number[]
  category_ids?: number[]
  min?: number
  max?: number
  value?: boolean
  statuses?: string[]
  start?: string
  end?: string
  text?: string
}

export interface RuleGroup {
  op: 'and' | 'or' | 'not'
  children: Rule[]
}

export type Rule = RuleCondition | RuleGroup | Record<string, never>

export interface TaxonomyResponse {
  tree: TaxonomyNode[]
  unmatched: number
  blocked: number
  total: number
  assigned: number
}

export interface OrganizeFolder {
  node_id: number
  name: string
  path: string
  count: number
  pending_count?: number
  in_place_count?: number
  samples: PhotoItem[]
}

export interface OrganizePreview {
  folders: OrganizeFolder[]
  assigned: number
  pending_moves?: number
  already_in_place?: number
  unmatched: number
  unmatched_items: PhotoItem[]
  blocked_duplicates: number
  total: number
  include_duplicates: boolean
  output_dir: string
}

export interface PersonFolderMapping {
  node_id: number
  name: string
  path: string
  enabled: boolean
  role: 'solo' | 'combo' | 'include' | string
  auto_person?: boolean
}

export interface ExistingSubfolder {
  name: string
  path: string
  image_count: number
  child_dir_count?: number
  is_internal?: boolean
  existing_node_id: number | null
  already_mapped: boolean
}

export interface ExistingFoldersResponse {
  root_path: string
  output_dir: string
  scanned_dir: string
  parent_dir?: string | null
  suggested_dir?: string | null
  strict_mapped: boolean
  folders: ExistingSubfolder[]
}

export interface MoveRecord {
  id: number
  batch_id: string
  photo_id: number | null
  from_path: string
  to_path: string
  status: string
  extra_json: string
  created_at: string
  undone_at: string | null
  filename: string | null
  live_photo_id: number | null
  to_name: string
  folder: string
  thumb_url?: string
}

export interface MoveBatch {
  id: string
  library_id: number
  kind: string
  status: string
  total: number
  done: number
  error: string | null
  meta_json: string
  created_at: string
  completed_at: string | null
  undo_status: string | null
  moves: number
  can_undo: boolean
  moves_list?: MoveRecord[]
}

export interface Suggestion {
  kind: string
  person_ids: number[]
  name: string
  count: number
  colors: string[]
  cover_photo_id: number | null
}

export interface SystemInfo {
  version: string
  platform: string
  python: string
  gpu: { name: string; memory_total_mb: number; memory_used_mb: number } | null
  face_engine?: {
    loaded: boolean
    provider: string | null
    cuda_active: boolean | null
    batched_det: boolean
  }
  models: {
    face: { name: string; ready: boolean }
    clip: { name: string; ready: boolean }
    bodies: { name: string; ready: boolean }
  }
  libraries: number
  photos: number
  people: number
  data_dir: string
  cache_dir: string
  db_path: string
  disk: { total: number; used: number; free: number }
  themes: string[]
}

export interface PhotoPage {
  items: PhotoItem[]
  total: number
  total_bytes: number
  page: number
  page_size: number
  pages: number
  semantic_search?: {
    query: string
    min_score: number
    analyzed: number
    matched: number
  }
}

export interface FsListing {
  current: string
  parent: string | null
  entries: { name: string; path: string }[]
  quick: { name: string; path: string }[]
  home: string
}

export interface SubfolderEntry {
  rel_path: string
  name: string
  image_count: number
}
