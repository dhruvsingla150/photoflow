export function coverUrl(person: {
  avatar_url?: string | null
  cover_face_ids?: number[]
  cover_ref_ids?: number[]
}): string | null {
  if (person.avatar_url) return person.avatar_url
  if (person.cover_face_ids?.length) return `/api/media/face/${person.cover_face_ids[0]}`
  if (person.cover_ref_ids?.length) return `/api/media/ref/${person.cover_ref_ids[0]}`
  return null
}
