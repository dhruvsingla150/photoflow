import { Navigate, Route, Routes, useParams } from 'react-router-dom'
import { useLibraries } from './lib/context'
import { useLibrary, LibraryProvider, JobProvider } from './lib/context'
import { AppShell } from './components/AppShell'
import { WelcomePage } from './views/WelcomePage'
import { DashboardPage } from './views/DashboardPage'
import { GalleryPage } from './views/GalleryPage'
import { PeoplePage } from './views/PeoplePage'
import { PersonPage } from './views/PersonPage'
import { CategoriesPage } from './views/CategoriesPage'
import { CleanupPage } from './views/CleanupPage'
import { OrganizePage } from './views/OrganizePage'
import { SettingsPage } from './views/SettingsPage'

function Boot() {
  return (
    <div className="app-boot">
      <div className="app-boot__mark">◐</div>
      <p>Opening PhotoFlow…</p>
    </div>
  )
}

function RootRedirect() {
  const librariesQuery = useLibraries()
  if (librariesQuery.isLoading) return <Boot />
  const libraries = librariesQuery.data?.libraries ?? []
  if (!libraries.length) return <Navigate to="/welcome" replace />
  return <Navigate to={`/l/${libraries[0].id}`} replace />
}

function LibraryLayout() {
  const { libraryId } = useParams()
  const id = Number(libraryId)
  if (!Number.isFinite(id) || id <= 0) return <Navigate to="/welcome" replace />
  return (
    <LibraryProvider libraryId={id}>
      <JobProvider libraryId={id}>
        <AppShell />
      </JobProvider>
    </LibraryProvider>
  )
}

function PersonRoute() {
  const { personId } = useParams()
  const { libraryId } = useLibrary()
  const id = Number(personId)
  if (!Number.isFinite(id) || id <= 0) return <Navigate to={`/l/${libraryId}/people`} replace />
  return <PersonPage />
}

export default function App() {
  return (
    <Routes>
      <Route path="/" element={<RootRedirect />} />
      <Route path="/welcome" element={<WelcomePage />} />
      <Route path="/l/:libraryId" element={<LibraryLayout />}>
        <Route index element={<DashboardPage />} />
        <Route path="photos" element={<GalleryPage />} />
        <Route path="people" element={<PeoplePage />} />
        <Route path="people/:personId" element={<PersonRoute />} />
        <Route path="categories" element={<CategoriesPage />} />
        <Route path="cleanup" element={<CleanupPage />} />
        <Route path="organize" element={<OrganizePage />} />
        <Route path="settings" element={<SettingsPage />} />
      </Route>
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  )
}
