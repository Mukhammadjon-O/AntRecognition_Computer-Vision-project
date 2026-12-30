"""Browser tests of the page. Skipped unless Playwright and its Chromium are installed."""

import json
import threading
import unittest

import app

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None

FIRST = json.loads((app.ROOT / "models/first/model.json").read_text(encoding="utf-8"))
SETTINGS = {
    "name": "run-1",
    "device": "cpu",
    "epochs": "40",
    "patience": "7",
    "learning_rate": "0.001",
    "encoder_batch": "2",
    "batch": "32",
    "threads": "4",
    "seed": "42",
}
ANSWER = {
    "accepted": True,
    "scientific_name": "Tapinoma melanocephalum",
    "english_name": "Ghost ant",
    "score": 0.9,
    "threshold": 0.6,
    "candidates": [
        {"scientific_name": "Tapinoma melanocephalum", "english_name": "Ghost ant", "score": 0.9},
        {"scientific_name": "Diacamma rugosum", "english_name": None, "score": 0.1},
    ],
}


def status(**job):
    empty = {"running": False, "title": "", "stage": "", "done": 0, "total": 0}
    empty.update(epochs=[], log="", error=None, result=None)
    return {
        "built": True,
        "outdated": False,
        "encoder": True,
        "next_run": "run-1",
        "english": app.english_names() if hasattr(app, "english_names") else {},
        "models": [{"name": "models/first", "classes": FIRST["classes"], "ready": True}],
        "job": {**empty, **job},
    }


@unittest.skipUnless(sync_playwright, "Playwright is not installed")
class PageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = app.Server(("127.0.0.1", 0), app.Handler)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.playwright = sync_playwright().start()
        try:
            cls.browser = cls.playwright.chromium.launch()
        except Exception as error:
            cls.tearDownClass()
            raise unittest.SkipTest(f"Chromium did not start: {error}")

    @classmethod
    def tearDownClass(cls):
        cls.playwright.stop()
        cls.server.shutdown()
        cls.server.server_close()

    def open(self, width=1440, **job):
        page = self.browser.new_page(viewport={"width": width, "height": 900})
        self.addCleanup(page.close)
        self.errors = []
        page.on("pageerror", lambda error: self.errors.append(str(error)))
        page.on("console", lambda m: self.errors.append(m.text) if m.type == "error" else None)
        page.route("**/status", lambda route: route.fulfill(json=status(**job)))
        page.route("**/predict?*", lambda route: route.fulfill(json=ANSWER))
        page.goto(f"http://127.0.0.1:{self.server.server_address[1]}/")
        page.wait_for_function("document.getElementById('model').options.length > 0")
        return page

    def fits(self, page):
        page.evaluate("document.querySelectorAll('details').forEach(d => d.open = true)")
        page.wait_for_timeout(200)
        wide = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
        self.assertLessEqual(wide, 0)

    def identify(self, page):
        page.set_input_files("#photo", app.SAMPLES / "ant_025.png")
        page.click("#identify")
        page.wait_for_selector(".bars")

    def test_every_setting_is_there_and_is_sent(self):
        page = self.open()
        sent = []
        page.route("**/train", lambda r: (sent.append(r.request.post_data_json), r.fulfill(json={"ok": True})))
        page.fill("#train [name=data]", "/photos")
        page.click("#start")
        page.wait_for_timeout(200)
        self.assertEqual(sent, [{"data": "/photos", **SETTINGS}])
        self.assertEqual(page.input_value("#pdevice"), "cpu")
        self.assertEqual(page.input_value("#threshold"), "0.6")
        self.assertEqual(page.input_value("#model"), "models/first")

    def test_every_field_has_a_label(self):
        page = self.open()
        missing = page.evaluate(
            "[...document.querySelectorAll('input, select')]"
            ".filter(x => ![...x.labels].some(l => l.textContent.trim())).map(x => x.id || x.name)"
        )
        self.assertEqual(missing, [])
        unnamed = page.evaluate(
            "[...document.querySelectorAll('button')].filter(b => !b.textContent.trim()).length"
        )
        self.assertEqual(unnamed, 0)

    def test_messages_are_announced(self):
        page = self.open()
        for selector, role in (
            ("#stage", "status"),
            ("#answer", "status"),
            ("#checked", "status"),
            ("#message", "alert"),
            ("#offline", "alert"),
        ):
            self.assertEqual(page.get_attribute(selector, "role"), role, selector)

    def test_photo_can_be_chosen_with_the_keyboard(self):
        page = self.open()
        page.focus("#photo")
        self.assertEqual(page.evaluate("document.activeElement.id"), "photo")

    def test_identify_shows_both_names(self):
        page = self.open()
        self.assertTrue(page.is_disabled("#identify"))
        self.identify(page)
        text = page.inner_text("#answer")
        for part in ("Tapinoma melanocephalum", "Ghost ant", "90.0%", "Diacamma rugosum"):
            self.assertIn(part, text)
        self.assertEqual(self.errors, [])

    def test_nothing_is_cut_off_at_any_width(self):
        for width in (320, 390, 768, 1099, 1100, 1440, 1920):
            with self.subTest(width=width):
                page = self.open(width)
                self.identify(page)
                self.fits(page)
                self.assertEqual(self.errors, [])

    def test_wires_join_every_step(self):
        for width in (390, 1440):
            page = self.open(width)
            count = "graph => graph.querySelectorAll('.wires path').length"
            self.assertEqual(page.eval_on_selector("#predict", count), 3)
            self.assertEqual(page.eval_on_selector("#train", count), 4)

    def test_running_step_is_marked(self):
        page = self.open(running=True, title="Training run-1", stage="Reading the photos")
        page.wait_for_selector(".node.active")
        self.assertEqual(page.locator(".node.active h3").all_inner_texts(), ["Encoder"])

    def test_every_marked_step_is_one_the_server_reports(self):
        source = (app.ROOT / "webui" / "app.py").read_text(encoding="utf-8")
        stages = self.open().eval_on_selector_all("[data-stage]", "all => all.map(n => n.dataset.stage)")
        self.assertEqual(len(stages), 4)
        for stage in stages:
            self.assertIn(f'"{stage}"', source)

    def test_set_up_progress_is_at_the_top(self):
        page = self.open(running=True, title="Set up", stage="Building the program")
        page.wait_for_selector("#setupJob #job")
        self.assertIn("Building the program", page.inner_text("#stage"))

    def test_training_progress(self):
        epochs = [[1, 2.0, 2.1, 0.3], [2, 1.5, 1.7, 0.5]]
        page = self.open(
            390, running=True, title="Training run-1", stage="Training", done=2, total=40, epochs=epochs
        )
        page.wait_for_selector("#chart svg")
        self.assertIn("2 of 40", page.inner_text("#stage"))
        self.assertTrue(page.is_visible("#cancel"))
        self.fits(page)
        self.assertEqual(self.errors, [])


if __name__ == "__main__":
    unittest.main()
