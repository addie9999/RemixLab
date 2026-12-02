"""Offline UI checks. Run: .venv/Scripts/python.exe tests/browser_smoke.py

Static checks always run. Browser checks require Playwright and generated demo.html;
no synthetic substitute for the research audio is created by this suite.
"""
import json
import os
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / 'web' / 'demo.template.html'
DEMO = Path(os.environ.get('REMIXLAB_DEMO', str(ROOT / 'demo.html')))


class TemplateContract(unittest.TestCase):
    def test_single_embedded_data_slot_and_no_external_dependencies(self):
        self.assertTrue(TEMPLATE.exists(), 'Standalone template has not been implemented')
        text = TEMPLATE.read_text(encoding='utf-8')
        self.assertEqual(text.count('__REMIXLAB_DATA__'), 1)
        self.assertRegex(text, r'<script\s+type="application/json"\s+id="remixlab-data">__REMIXLAB_DATA__</script>')
        self.assertNotRegex(text, r'<(?:script|link)[^>]+(?:src|href)=')
        self.assertNotRegex(text, r'\bfetch\s*\(|\bimport\s*\(|@import|https?://')
        self.assertIn('decodeAudioData', text)
        self.assertIn('prefers-reduced-motion', text)


class OfflineBrowser(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            raise unittest.SkipTest('Install requirements-dev.txt to run browser checks')
        cls.pw = sync_playwright().start()
        executable = os.environ.get('REMIXLAB_BROWSER')
        launch_options = {'headless': True, 'args': ['--autoplay-policy=no-user-gesture-required']}
        if executable:
            cls.browser = cls.pw.chromium.launch(executable_path=executable, **launch_options)
        else:
            try:
                cls.browser = cls.pw.chromium.launch(**launch_options)
            except Exception as original:
                executable = next((str(p) for p in [Path('C:/Program Files/Google/Chrome/Application/chrome.exe'), Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')] if p.exists()), None)
                if not executable:
                    cls.pw.stop()
                    raise original
                cls.browser = cls.pw.chromium.launch(executable_path=executable, **launch_options)

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.pw.stop()

    def setUp(self):
        self.context = self.browser.new_context(accept_downloads=True, viewport={'width': 1440, 'height': 1000})
        self.page = self.context.new_page()
        self.errors, self.requests = [], []
        self.page.on('pageerror', lambda error: self.errors.append(str(error)))
        self.page.on('request', lambda request: self.requests.append(request.url) if not request.url.startswith(('file:', 'blob:', 'data:')) else None)

    def tearDown(self):
        self.assertEqual(self.errors, [], 'Browser JavaScript errors')
        self.assertEqual(self.requests, [], 'The standalone page attempted a network request')
        self.context.close()

    def open_demo(self):
        if not DEMO.exists():
            self.skipTest('Generate real research audio and demo.html before playback checks')
        self.page.goto(DEMO.resolve().as_uri())
        self.page.wait_for_function('window.RemixLab && (RemixLab.snapshot().ready || RemixLab.snapshot().error)')
        self.assertIsNone(self.snapshot()['error'])
        self.assertTrue(self.snapshot()['ready'])

    def snapshot(self):
        return self.page.evaluate('RemixLab.snapshot()')

    def no_overflow(self):
        self.assertTrue(self.page.evaluate('document.documentElement.scrollWidth <= innerWidth'), 'Horizontal page overflow')

    def test_template_missing_data_fails_gracefully(self):
        self.page.goto(TEMPLATE.resolve().as_uri())
        self.page.wait_for_function('window.RemixLab && RemixLab.snapshot().error')
        self.assertIn('Audio unavailable', self.page.locator('#load-status').inner_text())
        self.assertTrue(self.page.get_by_role('button', name='Play remix', exact=True).is_disabled())

    def test_mobile_navigation_labels_do_not_wrap(self):
        self.page.set_viewport_size({'width': 320, 'height': 900})
        self.page.goto(TEMPLATE.resolve().as_uri())
        for link in self.page.get_by_role('navigation', name='Sections').get_by_role('link').all():
            self.assertLessEqual(link.bounding_box()['height'], 24, 'Navigation label wraps onto multiple lines')

    def test_responsive_layout(self):
        # Layout must remain usable even before generated audio is available.
        self.page.goto((DEMO if DEMO.exists() else TEMPLATE).resolve().as_uri())
        self.page.wait_for_function('window.RemixLab')
        for width in (1440, 768, 390, 320):
            with self.subTest(width=width):
                self.page.set_viewport_size({'width': width, 'height': 900})
                self.no_overflow()
                self.assertTrue(self.page.get_by_label('Drum level', exact=True).is_visible())

    def test_both_clips_methods_synchronous_live_remix(self):
        self.open_demo()
        options = self.page.locator('#clip-select option').count()
        self.assertGreaterEqual(options, 2)
        for clip in range(options):
            self.page.get_by_label('Choose a loop').select_option(str(clip))
            self.page.wait_for_function('RemixLab.snapshot().ready')
            for method in ('median', 'learned'):
                with self.subTest(clip=clip, method=method):
                    self.page.locator('[data-method="' + method + '"]').click()
                    self.page.get_by_role('button', name='Play remix', exact=True).click()
                    self.page.wait_for_function('RemixLab.snapshot().activeMode === "remix"')
                    snapshot = self.snapshot()
                    self.assertEqual(snapshot['contextState'], 'running')
                    self.assertEqual(snapshot['activeSources'], 2)
                    self.assertEqual(snapshot['startTimes'][0], snapshot['startTimes'][1])
                    self.assertAlmostEqual(snapshot['masterGain'], .8, places=5)
                    for value in (0, 100):
                        slider = self.page.get_by_label('Drum level', exact=True)
                        slider.focus()
                        slider.press('Home' if value == 0 else 'End')
                        self.page.wait_for_timeout(80)
                        self.assertEqual(self.snapshot()['drumGain'], value / 100)
                        self.assertAlmostEqual(self.snapshot()['drumNodeGain'], value / 100, places=4)
                        self.assertIn(str(value), self.page.locator('#drum-output').inner_text())
                    self.page.get_by_role('button', name='Play original', exact=True).click()
                    self.assertEqual(self.snapshot()['activeSources'], 1)
                    self.assertEqual(self.snapshot()['activeMode'], 'original')
                    self.page.get_by_role('button', name='Stop', exact=True).click()
                    self.assertEqual(self.snapshot()['activeSources'], 0)
        # Selection changes clean up an in-flight performance.
        self.page.get_by_role('button', name='Play remix', exact=True).click()
        self.page.locator('[data-method="median"]').click()
        self.assertEqual(self.snapshot()['activeSources'], 0)
        self.page.get_by_role('button', name='Play remix', exact=True).click()
        self.page.get_by_label('Choose a loop').select_option('0')
        self.page.wait_for_function('RemixLab.snapshot().ready')
        self.assertEqual(self.snapshot()['activeSources'], 0)

    def listen_trial(self):
        for key in ('target', 'a', 'b'):
            self.page.locator('[data-listen="' + key + '"]').click()
            self.page.wait_for_function('(key) => RemixLab.snapshot().heard[key]', arg=key)
        self.page.get_by_role('button', name='Stop', exact=True).click()

    def test_blind_gating_reveal_export_reload(self):
        self.open_demo()
        self.assertTrue(self.page.locator('[data-vote="a"]').is_disabled())
        self.assertFalse(self.page.locator('#reveal').is_visible())
        for candidate in ('a', 'b'):
            description = self.page.locator('#description-' + candidate).inner_text()
            self.assertNotRegex(description, r'Median|Learned|ridge')
        # Clicking and immediately stopping is not counted as listening.
        self.page.get_by_role('button', name='Play target', exact=True).click()
        self.page.get_by_role('button', name='Stop', exact=True).click()
        self.assertFalse(self.snapshot()['heard']['target'])
        self.assertTrue(self.page.locator('[data-vote="a"]').is_disabled())
        self.listen_trial()
        self.assertTrue(self.page.locator('[data-vote="a"]').is_enabled())
        self.page.locator('[data-vote="a"]').click()
        self.assertEqual(self.snapshot()['voteCount'], 1)
        self.assertTrue(self.page.locator('#reveal').is_visible())
        self.assertRegex(self.page.locator('#reveal').inner_text(), r'A: (Median filter|Learned mask)')
        self.assertTrue(self.page.locator('[data-vote="a"]').is_disabled())
        # Even a programmatic duplicate click cannot create a second response.
        self.page.locator('[data-vote="a"]').dispatch_event('click')
        self.assertEqual(self.snapshot()['voteCount'], 1)
        immediate = self.page.evaluate('''() => {
            const select = document.getElementById('clip-select');
            select.value = '1';
            select.dispatchEvent(new Event('change', {bubbles:true}));
            return {state:RemixLab.snapshot(), revealed:!document.getElementById('reveal').hidden};
        }''')
        self.assertFalse(immediate['revealed'], 'Clip changes must hide the old assignment immediately')
        self.assertFalse(immediate['state']['voted'])
        self.assertFalse(any(immediate['state']['heard'].values()))
        self.page.wait_for_function('RemixLab.snapshot().ready')
        with self.page.expect_download() as result:
            self.page.get_by_role('button', name='Export responses', exact=False).click()
        payload = json.loads(Path(result.value.path()).read_text(encoding='utf-8'))
        self.assertEqual(len(payload['votes']), 1)
        self.assertEqual(payload['votes'][0]['choice'], 'a')
        self.assertEqual(set(payload['votes'][0]['assignment'].values()), {'median', 'learned'})
        self.assertEqual(payload['votes'][0]['drum_gain'], .25)
        self.page.reload()
        self.page.wait_for_function('RemixLab.snapshot().ready')
        self.assertEqual(self.snapshot()['voteCount'], 1)
        self.assertFalse(self.page.locator('#reveal').is_visible())
        self.assertFalse(any(self.snapshot()['heard'].values()))
        self.page.get_by_role('button', name='Shuffle trial', exact=False).click()
        self.assertFalse(any(self.snapshot()['heard'].values()))
        self.assertTrue(self.page.locator('[data-vote="none"]').is_disabled())
        self.page.get_by_label('Choose a loop').select_option('1')
        self.page.wait_for_function('RemixLab.snapshot().ready')
        self.assertFalse(any(self.snapshot()['heard'].values()))

    def test_no_preference_shuffle_resets_trial(self):
        self.open_demo()
        self.listen_trial()
        self.page.get_by_role('button', name='No preference', exact=True).click()
        self.assertEqual(self.snapshot()['voteCount'], 1)
        self.assertIn('no preference', self.page.locator('#reveal').inner_text())
        self.page.get_by_role('button', name='Shuffle trial', exact=False).click()
        self.assertFalse(self.page.locator('#reveal').is_visible())
        self.assertFalse(self.snapshot()['voted'])
        self.assertFalse(any(self.snapshot()['heard'].values()))
        self.assertTrue(self.page.get_by_role('button', name='No preference', exact=True).is_disabled())
        self.assertEqual(self.snapshot()['voteCount'], 1)

    def test_storage_unavailable_warns_and_can_export(self):
        if not DEMO.exists():
            self.skipTest('Generate demo.html first')
        self.page.add_init_script("Object.defineProperty(window, 'sessionStorage', {get(){throw new Error('blocked')}})")
        self.open_demo()
        self.assertFalse(self.snapshot()['storageAvailable'])
        self.assertIn('will be lost on reload', self.page.locator('#storage-note').inner_text())
        with self.page.expect_download() as result:
            self.page.get_by_role('button', name='Export responses', exact=False).click()
        payload = json.loads(Path(result.value.path()).read_text(encoding='utf-8'))
        self.assertEqual(payload['storage'], 'page_memory_only')
        self.assertIn('storage is unavailable', self.page.locator('#load-status').inner_text())


if __name__ == '__main__':
    unittest.main(verbosity=2)
