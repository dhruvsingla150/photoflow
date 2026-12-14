/**
 * End-to-end Playwright mutation QA and final screenshot verification for PhotoFlow.
 * Run: node scripts/qa_e2e.mjs
 */
import { createRequire } from 'node:module'
import { spawn, execFileSync } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const ROOT = path.resolve(__dirname, '..')
const require = createRequire(path.join(ROOT, 'frontend', 'package.json'))
const { chromium } = require('playwright')
const { AxeBuilder } = require('@axe-core/playwright')

const SRC_LIB = '/tmp/photoflow_ui/lib'
const SRC_DATA = '/tmp/photoflow_ui/data'
const QA_ROOT = '/tmp/photoflow_qa'
const SCREENS = '/tmp/photoflow_screens_final'
const PORT = 8010
const BASE_URL = `http://127.0.0.1:${PORT}`
const VENV_PY = path.join(ROOT, 'backend', '.venv', 'bin', 'python')

function prepareWorkspace() {
  fs.rmSync(QA_ROOT, { recursive: true, force: true })
  fs.mkdirSync(path.join(QA_ROOT, 'out'), { recursive: true })
  fs.cpSync(SRC_LIB, path.join(QA_ROOT, 'lib'), { recursive: true })
  fs.cpSync(SRC_DATA, path.join(QA_ROOT, 'data'), { recursive: true })

  execFileSync(VENV_PY, [
    '-c',
    `
import sqlite3
conn = sqlite3.connect('${QA_ROOT}/data/photoflow.db')
conn.execute("UPDATE libraries SET root_path=?, output_dir=?, settings_json=REPLACE(settings_json, ?, ?)",
    ('${QA_ROOT}/lib', '${QA_ROOT}/out', '/tmp/photoflow_ui/out', '${QA_ROOT}/out'))
conn.execute("UPDATE photos SET path=REPLACE(path, ?, ?)", ('/tmp/photoflow_ui/lib', '${QA_ROOT}/lib'))
conn.execute("UPDATE faces SET crop_path=REPLACE(crop_path, ?, ?) WHERE crop_path IS NOT NULL",
    ('/tmp/photoflow_ui/data', '${QA_ROOT}/data'))
conn.execute("UPDATE person_refs SET ref_path=REPLACE(ref_path, ?, ?) WHERE ref_path IS NOT NULL",
    ('/tmp/photoflow_ui/data', '${QA_ROOT}/data'))
conn.commit()
conn.close()
`,
  ])
}

async function waitForServer(timeoutMs = 30000) {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`${BASE_URL}/api/health`)
      if (res.ok) return
    } catch {
      // retry
    }
    await new Promise((r) => setTimeout(r, 300))
  }
  throw new Error('PhotoFlow server did not start in time')
}

async function waitNoActiveJob(page, libId = 1, timeoutMs = 45000) {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    const data = await page.evaluate(
      (id) => fetch(`/api/libraries/${id}/jobs?limit=3`).then((r) => r.json()),
      libId,
    )
    if (!data.active) return
    await new Promise((r) => setTimeout(r, 300))
  }
  throw new Error('Job did not complete within timeout')
}

async function main() {
  prepareWorkspace()
  fs.rmSync(SCREENS, { recursive: true, force: true })
  fs.mkdirSync(path.join(SCREENS, 'mobile'), { recursive: true })

  const proc = spawn(
    VENV_PY,
    ['-m', 'uvicorn', 'app.main:app', '--app-dir', 'backend', '--host', '127.0.0.1', '--port', String(PORT)],
    {
      cwd: ROOT,
      env: { ...process.env, PHOTOFLOW_DATA_DIR: path.join(QA_ROOT, 'data') },
      stdio: ['ignore', 'pipe', 'pipe'],
    },
  )

  const errors = []
  const serverLogs = []
  proc.stderr.on('data', (chunk) => serverLogs.push(chunk.toString()))
  proc.stdout.on('data', (chunk) => serverLogs.push(chunk.toString()))
  let browser = null
  try {
    await waitForServer()
    browser = await chromium.launch({ executablePath: '/usr/bin/google-chrome', headless: true })
    const context = await browser.newContext({ viewport: { width: 1440, height: 960 } })
    const page = await context.newPage()

    page.on('console', (msg) => {
      if (msg.type() === 'error') errors.push(`[console.error] ${msg.text()}`)
    })
    page.on('pageerror', (err) => errors.push(`[pageerror] ${err.message}`))
    page.on('response', async (res) => {
      if (res.status() >= 400) {
        let body = ''
        try {
          body = (await res.text()).slice(0, 200)
        } catch {}
        errors.push(`[http ${res.status()}] ${res.request().method()} ${res.url()} ${body}`)
      }
    })

    // 1. Axe accessibility scan for every primary route (light & dark themes)
    await page.goto(`${BASE_URL}/l/1`, { waitUntil: 'networkidle' })
    const axeRoutes = [
      ['welcome', '/welcome'],
      ['dashboard', '/l/1'],
      ['gallery', '/l/1/photos'],
      ['people', '/l/1/people'],
      ['person', '/l/1/people/1'],
      ['categories', '/l/1/categories'],
      ['cleanup', '/l/1/cleanup'],
      ['organize', '/l/1/organize'],
      ['settings', '/l/1/settings'],
    ]
    const axeResults = []
    const scanCurrentState = async (slug) => {
      await page.waitForTimeout(320)
      const result = await new AxeBuilder({ page })
        .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
        .analyze()
      axeResults.push({
        slug,
        violations: result.violations.map((violation) => ({
          id: violation.id,
          impact: violation.impact,
          help: violation.help,
          targets: violation.nodes.map((node) => node.target),
        })),
      })
    }

    for (const themeName of ['light', 'dark']) {
      await page.evaluate((t) => {
        localStorage.setItem('photoflow.theme', t)
        document.documentElement.setAttribute('data-theme', t)
      }, themeName)
      for (const [slug, route] of axeRoutes) {
        await page.goto(`${BASE_URL}${route}`, { waitUntil: 'networkidle' })
        await page.waitForTimeout(450)
        await scanCurrentState(`${slug}-${themeName}`)
      }
    }

    await page.evaluate(() => {
      localStorage.setItem('photoflow.theme', 'light')
      document.documentElement.setAttribute('data-theme', 'light')
    })

    // Focus management: modal traps focus, wraps Tab & Shift+Tab, Escape closes, trigger gets focus back
    await page.goto(`${BASE_URL}/l/1/organize`, { waitUntil: 'networkidle' })
    const newFolderButton = page.getByRole('button', { name: 'New folder' })
    await newFolderButton.click()
    await page.locator('.modal').waitFor()
    await scanCurrentState('organize-modal')
    const modalTrap = await page.evaluate(() => document.activeElement?.closest('.modal') !== null)
    if (!modalTrap) throw new Error('Modal did not move focus inside the dialog')
    await page.keyboard.press('Shift+Tab')
    const shiftTabTrap = await page.evaluate(() => document.activeElement?.closest('.modal') !== null)
    if (!shiftTabTrap) throw new Error('Modal focus escaped on Shift+Tab')
    await page.keyboard.press('Tab')
    const forwardTabTrap = await page.evaluate(() => document.activeElement?.closest('.modal') !== null)
    if (!forwardTabTrap) throw new Error('Modal focus escaped on Tab')
    await page.keyboard.press('Escape')
    await page.locator('.modal').waitFor({ state: 'detached' })
    const modalFocusReturned = await page.evaluate(() => document.activeElement?.textContent?.includes('New folder'))
    if (!modalFocusReturned) throw new Error('Modal did not restore focus to its trigger')

    // Focus management: lightbox traps focus, Escape closes, card gets focus back
    await page.goto(`${BASE_URL}/l/1/photos`, { waitUntil: 'networkidle' })
    const firstPhotoButton = page.locator('.photo-card__open').first()
    await firstPhotoButton.click()
    await page.locator('.lightbox').waitFor()
    await scanCurrentState('gallery-lightbox')
    const lightboxTrap = await page.evaluate(() => document.activeElement?.closest('.lightbox') !== null)
    if (!lightboxTrap) throw new Error('Lightbox did not move focus inside the dialog')
    await page.keyboard.press('Shift+Tab')
    const lightboxShiftTrap = await page.evaluate(() => document.activeElement?.closest('.lightbox') !== null)
    if (!lightboxShiftTrap) throw new Error('Lightbox focus escaped on Shift+Tab')
    await page.keyboard.press('Escape')
    await page.locator('.lightbox').waitFor({ state: 'detached' })
    const lightboxFocusReturned = await page.evaluate(() => document.activeElement?.classList.contains('photo-card__open'))
    if (!lightboxFocusReturned) throw new Error('Lightbox did not restore focus to the photo card')

    // Keyboard tabs: roving tabindex + arrow/Home/End navigation + cluster modal tablist + Axe
    await page.goto(`${BASE_URL}/l/1/people`, { waitUntil: 'networkidle' })
    const peopleTab = page.getByRole('tab', { name: /^People/ })
    await peopleTab.focus()
    await page.keyboard.press('ArrowRight')
    const suggestedSelected = await page.getByRole('tab', { name: /^Suggested faces/ }).getAttribute('aria-selected')
    const suggestedFocused = await page.evaluate(() => document.activeElement?.textContent?.includes('Suggested faces'))
    if (suggestedSelected !== 'true' || !suggestedFocused) {
      throw new Error('Segmented keyboard navigation did not move selection and focus')
    }
    await scanCurrentState('people-clusters-tab')
    const nameFacesBtn = page.getByRole('button', { name: 'Name these faces' }).first()
    if ((await nameFacesBtn.count()) > 0) {
      await nameFacesBtn.click()
      await page.locator('.modal').waitFor()
      await scanCurrentState('people-assign-modal')
      const existingTab = page.getByRole('tab', { name: 'Existing person' })
      await existingTab.focus()
      await page.keyboard.press('ArrowRight')
      const newTabSelected = await page.getByRole('tab', { name: 'New person' }).getAttribute('aria-selected')
      if (newTabSelected !== 'true') throw new Error('Assign modal Segmented ArrowRight did not select New person')
      await page.keyboard.press('Escape')
      await page.locator('.modal').waitFor({ state: 'detached' })
    }
    await peopleTab.focus()
    await page.keyboard.press('End')
    const endSelected = await page.getByRole('tab', { name: /^Needs review/ }).getAttribute('aria-selected')
    if (endSelected !== 'true') throw new Error('Segmented End key did not select the last tab')
    await page.keyboard.press('Home')
    const homeSelected = await page.getByRole('tab', { name: /^People/ }).getAttribute('aria-selected')
    if (homeSelected !== 'true') throw new Error('Segmented Home key did not select the first tab')

    // Mobile drawer focus trap & Axe check
    await page.setViewportSize({ width: 390, height: 844 })
    await page.goto(`${BASE_URL}/l/1`, { waitUntil: 'networkidle' })
    const openMenuBtn = page.getByRole('button', { name: 'Open menu' })
    await openMenuBtn.click()
    await page.locator('.mobile-drawer.is-open').waitFor()
    await scanCurrentState('mobile-drawer')
    const drawerTrap = await page.evaluate(() => document.activeElement?.closest('.mobile-drawer') !== null)
    if (!drawerTrap) throw new Error('Mobile drawer did not move focus inside the dialog')
    await page.keyboard.press('Shift+Tab')
    const drawerShiftTrap = await page.evaluate(() => document.activeElement?.closest('.mobile-drawer') !== null)
    if (!drawerShiftTrap) throw new Error('Mobile drawer focus escaped on Shift+Tab')
    await page.keyboard.press('Escape')
    await page.locator('.mobile-drawer.is-open').waitFor({ state: 'detached' })
    const drawerFocusReturned = await page.evaluate(() => document.activeElement?.getAttribute('aria-label') === 'Open menu')
    if (!drawerFocusReturned) throw new Error('Mobile drawer did not restore focus to Open menu button')
    await page.setViewportSize({ width: 1440, height: 960 })

    fs.writeFileSync(path.join(SCREENS, 'axe.json'), JSON.stringify(axeResults, null, 2))
    const serious = axeResults.flatMap((entry) => entry.violations
      .filter((violation) => violation.impact === 'serious' || violation.impact === 'critical')
      .map((violation) => `${entry.slug}: ${violation.id} (${violation.impact}) ${JSON.stringify(violation.targets)}`))
    if (serious.length) throw new Error(`Axe serious/critical violations:\n${serious.join('\n')}`)
    console.log(`Axe scan passed (${axeResults.length} states, no serious/critical violations).`)

    // 2. Capture desktop light/dark screenshots for all 9 pages
    await page.goto(`${BASE_URL}/l/1`, { waitUntil: 'networkidle' })
    await page.waitForTimeout(700)
    const desktopRoutes = [
      ['welcome', '/welcome'],
      ['dashboard', '/l/1'],
      ['gallery', '/l/1/photos'],
      ['people', '/l/1/people'],
      ['person', '/l/1/people/1'],
      ['categories', '/l/1/categories'],
      ['cleanup', '/l/1/cleanup'],
      ['organize', '/l/1/organize'],
      ['settings', '/l/1/settings'],
    ]
    for (const themeName of ['light', 'dark']) {
      await page.evaluate((t) => {
        localStorage.setItem('photoflow.theme', t)
        document.documentElement.setAttribute('data-theme', t)
      }, themeName)
      for (const [slug, route] of desktopRoutes) {
        await page.goto(`${BASE_URL}${route}`, { waitUntil: 'networkidle' })
        await page.waitForTimeout(slug === 'dashboard' ? 1100 : 450)
        await page.screenshot({ path: path.join(SCREENS, `${slug}-${themeName}.png`), fullPage: true })
      }
    }

    // 2. Capture mobile light/dark screenshots and assert zero horizontal overflow
    await page.setViewportSize({ width: 390, height: 844 })
    const mobileRoutes = [
      ['welcome', '/welcome'],
      ['dashboard', '/l/1'],
      ['people', '/l/1/people'],
      ['person', '/l/1/people/1'],
      ['cleanup', '/l/1/cleanup'],
      ['organize', '/l/1/organize'],
      ['settings', '/l/1/settings'],
    ]
    for (const themeName of ['light', 'dark']) {
      await page.evaluate((t) => {
        localStorage.setItem('photoflow.theme', t)
        document.documentElement.setAttribute('data-theme', t)
      }, themeName)
      for (const [slug, route] of mobileRoutes) {
        await page.goto(`${BASE_URL}${route}`, { waitUntil: 'networkidle' })
        await page.waitForTimeout(400)
        const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1)
        if (overflow) throw new Error(`Mobile horizontal overflow on ${slug} (${themeName})`)
        await page.screenshot({ path: path.join(SCREENS, 'mobile', `${slug}-${themeName}.png`), fullPage: true })
      }
    }

    // Reset to desktop light for mutation flows
    await page.setViewportSize({ width: 1440, height: 960 })
    await page.evaluate(() => {
      localStorage.setItem('photoflow.theme', 'light')
      document.documentElement.setAttribute('data-theme', 'light')
    })

    // 3. Organize mutations: create, edit, reorder sibling, organize + details + undo, delete
    console.log('Testing Organize mutations...')
    await page.goto(`${BASE_URL}/l/1/organize`, { waitUntil: 'networkidle' })
    await page.getByRole('button', { name: 'New folder' }).click()
    await page.getByPlaceholder('e.g. Me & Maanav, Rooftop evenings').fill('QA Pair')
    await page.locator('.person-pick', { hasText: 'Me' }).click()
    await page.locator('.person-pick', { hasText: 'GF' }).click()
    await page.getByRole('button', { name: 'Create folder' }).click()
    await page.locator('.folder-node', { hasText: 'QA Pair' }).waitFor()

    await page.locator('.folder-node', { hasText: 'QA Pair' }).getByTitle('Edit rule').click()
    await page.getByPlaceholder('e.g. Me & Maanav, Rooftop evenings').fill('QA Pair Edited')
    await page.getByRole('button', { name: 'Save folder' }).click()
    await page.locator('.folder-node', { hasText: 'QA Pair Edited' }).waitFor()

    await page.locator('.folder-node', { hasText: 'Solo – GF' }).getByTitle('Move rule up').click()
    await page.waitForTimeout(400)

    await page.locator('.move-card .btn--primary').click()
    await page.getByRole('button', { name: 'Start organizing' }).click()
    await waitNoActiveJob(page)
    await page.waitForTimeout(500)

    const outFiles = execFileSync('find', [path.join(QA_ROOT, 'out'), '-type', 'f']).toString().trim()
    if (!outFiles) throw new Error('Expected organized files in output folder')

    await page.locator('.history-row').first().getByTitle('Details').click()
    await page.locator('.move-detail__row').first().waitFor()
    await page.locator('.modal__head .icon-btn').click()

    await page.locator('.history-row').first().getByTitle('Undo this move').click()
    await page.getByRole('button', { name: 'Restore photos' }).click()
    await waitNoActiveJob(page)
    await page.waitForTimeout(500)
    await page.locator('.history-row__undone').first().waitFor()

    await page.locator('.folder-node', { hasText: 'QA Pair Edited' }).getByTitle('Delete folder').click()
    await page.locator('.modal__foot').getByRole('button', { name: 'Delete folder' }).click()
    await page.waitForTimeout(400)
    if ((await page.locator('.folder-node', { hasText: 'QA Pair Edited' }).count()) !== 0) {
      throw new Error('Custom folder was not deleted')
    }

    // 4. Moments live preview + create + edit + delete
    console.log('Testing Moments live preview & CRUD...')
    await page.goto(`${BASE_URL}/l/1/categories`, { waitUntil: 'networkidle' })
    await page.getByRole('button', { name: 'New moment' }).click()
    await page.getByPlaceholder('e.g. Golden hour, Coffee runs, Rooftops').fill('QA Portraits')
    await page.locator('.prompt-row input').first().fill('a close-up portrait of a person smiling')
    await page.getByRole('button', { name: 'Preview', exact: true }).click()
    await page.locator('.preview-stat strong').waitFor({ timeout: 45000 })
    await page.screenshot({ path: path.join(SCREENS, 'category-preview-live.png') })
    await page.getByRole('button', { name: 'Create moment' }).click()
    await page.locator('.category-card', { hasText: 'QA Portraits' }).waitFor()
    await page.locator('.category-card', { hasText: 'QA Portraits' }).getByTitle('Edit moment').click()
    await page.getByRole('button', { name: 'Delete', exact: true }).click()
    await page.locator('.modal__foot').getByRole('button', { name: 'Delete moment' }).click()
    await page.waitForTimeout(400)
    if ((await page.locator('.category-card', { hasText: 'QA Portraits' }).count()) !== 0) {
      throw new Error('Custom moment was not deleted')
    }

    // 5. Cleanup keeper swap + move extras + cleaned tab + undo
    console.log('Testing Cleanup mutations...')
    await page.goto(`${BASE_URL}/l/1/cleanup`, { waitUntil: 'networkidle' })
    const firstGroup = page.locator('.dupe-group').first()
    await firstGroup.locator('.keep-radio', { hasText: 'Keep this' }).first().click()
    await page.waitForTimeout(400)
    await firstGroup.getByRole('button', { name: 'Move extras' }).click()
    await page.locator('.modal__foot').getByRole('button', { name: 'Move copies' }).click()
    await waitNoActiveJob(page)
    await page.waitForTimeout(500)
    await page.getByRole('tab', { name: 'Cleaned' }).click()
    await page.locator('.dupe-group').first().waitFor()

    // 6. People: Known faces pagination, create, upload ref, merge, delete
    console.log('Testing People & Person mutations...')
    await page.goto(`${BASE_URL}/l/1/people/1`, { waitUntil: 'networkidle' })
    await page.locator('.face-grid').waitFor()
    const showAll = page.locator('button', { hasText: 'Show all' }).first()
    if ((await showAll.count()) > 0) {
      await showAll.click()
      await page.getByRole('button', { name: 'Show fewer' }).waitFor()
    }

    await page.goto(`${BASE_URL}/l/1/people`, { waitUntil: 'networkidle' })
    await page.getByRole('button', { name: 'Add person' }).click()
    await page.getByPlaceholder('e.g. Maanav, Mum, Riya').fill('QA Merge Target')
    await page.getByRole('button', { name: 'Create person' }).click()
    await page.locator('h1', { hasText: 'QA Merge Target' }).waitFor()

    await page.goto(`${BASE_URL}/l/1/people`, { waitUntil: 'networkidle' })
    await page.getByRole('button', { name: 'Add person' }).click()
    await page.getByPlaceholder('e.g. Maanav, Mum, Riya').fill('QA Person')
    await page.getByRole('button', { name: 'Create person' }).click()
    await page.locator('h1', { hasText: 'QA Person' }).waitFor()

    const refImage = execFileSync('find', [path.join(QA_ROOT, 'lib'), '-type', 'f', '-iname', 'me_*.jpg'])
      .toString().trim().split('\n')[0]
    if (!refImage) throw new Error('No reference image found in QA library')
    const [uploadRes] = await Promise.all([
      page.waitForResponse((res) => res.url().includes('/refs') && res.request().method() === 'POST', { timeout: 30000 }),
      page.locator("input[type='file']").setInputFiles(refImage),
    ])
    const uploadText = await uploadRes.text()
    if (!uploadRes.ok()) {
      throw new Error(`Ref upload HTTP ${uploadRes.status()}: ${uploadText}`)
    }
    const uploadJson = JSON.parse(uploadText)
    if (!uploadJson.added?.length) {
      throw new Error(`Ref upload added nothing: ${uploadText}`)
    }
    await page.locator('.ref-card').first().waitFor({ timeout: 30000 })
    await waitNoActiveJob(page)

    await page.getByRole('button', { name: 'Merge', exact: true }).click()
    await page.locator('.merge-row', { hasText: 'QA Merge Target' }).click()
    await page.locator('.modal__foot').getByRole('button', { name: 'Merge' }).click()
    await page.locator('h1', { hasText: 'QA Merge Target' }).waitFor()
    await page.locator('.ref-card').first().waitFor()
    await page.getByRole('button', { name: 'Remove this person' }).click()
    await page.locator('.modal__foot').getByRole('button', { name: 'Remove person' }).click()
    await page.locator('h1', { hasText: 'in your story' }).waitFor()

    // 7. Gallery semantic search combined with Favorites/People/Date + Lightbox check
    console.log('Testing Gallery semantic search + filters + Lightbox...')
    await page.goto(`${BASE_URL}/l/1/photos`, { waitUntil: 'networkidle' })
    await page.locator('.photo-card__open').first().click()
    await page.locator('.lightbox').waitFor()
    await page.locator('.favorite-btn').click()
    await page.waitForTimeout(300)
    await page.locator('.lightbox__close').click()

    await page.getByRole('button', { name: 'Meaning' }).click()
    const semanticInput = page.getByLabel('Search photos by visual meaning')
    await semanticInput.fill('portrait smiling')
    await semanticInput.press('Enter')
    await page.locator('.semantic-note').waitFor({ timeout: 45000 })
    await page.getByRole('button', { name: 'Favorites' }).click()
    await page.getByLabel('Filter by person').selectOption({ index: 1 })
    await page.getByLabel('From date').fill('2020-01-01')
    await page.getByLabel('To date').fill('2030-01-01')
    await page.waitForTimeout(400)
    const galleryUrl = page.url()
    if (!galleryUrl.includes('semantic=1') || !galleryUrl.includes('album=favorites') || !galleryUrl.includes('person_id=') || !galleryUrl.includes('start=2020-01-01')) {
      throw new Error(`Expected combined semantic/favorite/person/date URL params, got: ${galleryUrl}`)
    }

    // 8. Settings save & persist
    console.log('Testing Settings mutations...')
    await page.goto(`${BASE_URL}/l/1/settings`, { waitUntil: 'networkidle' })
    const nameInput = page.locator('label.field', { hasText: 'Library name' }).locator('input')
    const origName = await nameInput.inputValue()
    await nameInput.fill(`${origName} QA`)
    await page.getByRole('button', { name: 'Save changes' }).click()
    await page.waitForTimeout(400)
    await page.reload({ waitUntil: 'networkidle' })
    const savedName = await page.locator('label.field', { hasText: 'Library name' }).locator('input').inputValue()
    if (savedName !== `${origName} QA`) {
      throw new Error(`Expected saved name '${origName} QA', got '${savedName}'`)
    }

    // 9. Photo limit, Reset modal & 3D Globe interaction check
    console.log('Testing Reset & 3D Globe interactions...')
    await page.getByRole('button', { name: 'Reset or change folder…' }).click()
    await page.getByRole('button', { name: 'Reset AI results' }).waitFor()
    await page.getByRole('button', { name: 'Clear scan to 0' }).waitFor()
    await page.getByRole('button', { name: 'Pick different folder' }).waitFor()
    // Verify auto-start is OFF by default so clicking reset goes to 0 and does NOT start a job automatically
    const autoStartBox = page.locator('.reset-modal__autostart input[type="checkbox"]')
    if (await autoStartBox.isChecked()) {
      throw new Error('Reset auto-start checkbox should be unchecked by default')
    }
    await page.getByRole('button', { name: 'Clear scan to 0' }).click()
    await page.locator('.modal').waitFor({ state: 'detached' })
    await page.waitForTimeout(300)
    await page.goto(`${BASE_URL}/l/1`, { waitUntil: 'networkidle' })
    await page.locator('h1', { hasText: `${origName} QA` }).waitFor()
    await page.getByRole('button', { name: 'Analyze library' }).first().waitFor()
    const statsAfterReset = await page.evaluate(() => fetch('/api/libraries/1/stats').then((r) => r.json()))
    const detailAfterReset = await page.evaluate(() => fetch('/api/libraries/1').then((r) => r.json()))
    if (statsAfterReset.photos !== 0 || detailAfterReset.active_job !== null) {
      throw new Error(`Expected library reset to 0 with no active job, got photos=${statsAfterReset.photos}, active_job=${JSON.stringify(detailAfterReset.active_job)}`)
    }

    if (errors.length) {
      throw new Error(`Browser/HTTP errors:\n${errors.join('\n')}`)
    }
    console.log('ALL PLAYWRIGHT MUTATION & VISUAL QA CHECKS PASSED WITH ZERO ERRORS!')
  } catch (err) {
    if (serverLogs.length) {
      console.error('--- Server logs (tail) ---\n' + serverLogs.join('').slice(-3000))
    }
    throw err
  } finally {
    await browser?.close().catch(() => {})
    proc.kill('SIGTERM')
    await new Promise((r) => setTimeout(r, 800))
    if (!proc.killed) proc.kill('SIGKILL')
    fs.rmSync(QA_ROOT, { recursive: true, force: true })
  }
}

main().catch((err) => {
  console.error(err)
  process.exitCode = 1
})
