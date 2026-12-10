"""The browser context must not save files or run service workers for a site.

Served from a real localhost server: service workers need a secure context, which
localhost is and a routed fake origin is not.
"""

import asyncio
import http.server
import threading

from piedomains.fetchers import BaseFetcher

from .conftest import skip_if_no_browser

PAGES = {
    "/": (
        "text/html",
        b"<html><body><a id='dl' href='/file.bin' download>file</a>"
        b"<script>window.swResult = navigator.serviceWorker"
        b".register('/sw.js').then(() => 'registered', e => 'refused: ' + e.name);"
        b"</script></body></html>",
    ),
    "/sw.js": ("text/javascript", b"self.addEventListener('fetch', () => {});"),
    "/file.bin": ("application/octet-stream", b"\x00" * 1024),
}


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        kind, body = PAGES.get(self.path, ("text/plain", b""))
        self.send_response(200 if self.path in PAGES else 404)
        self.send_header("Content-Type", kind)
        if self.path == "/file.bin":
            self.send_header("Content-Disposition", "attachment; filename=file.bin")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def _serve():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://localhost:{server.server_address[1]}/"


def _run(check):
    from playwright.async_api import async_playwright

    server, url = _serve()

    async def go():
        async with async_playwright() as p:
            browser = await p.chromium.launch()
            try:
                context = await browser.new_context(**BaseFetcher()._context_kwargs())
                page = await context.new_page()
                await page.goto(url)
                return await check(page)
            finally:
                await browser.close()

    try:
        return asyncio.run(go())
    finally:
        server.shutdown()
        server.server_close()


@skip_if_no_browser()
def test_downloads_are_not_saved():
    async def check(page):
        async with page.expect_download() as info:
            await page.click("#dl")
        download = await info.value
        try:
            await download.path()
        except Exception as e:  # Playwright: downloads were not accepted
            return str(e)
        return "saved"

    assert "accept_downloads" in _run(check)


@skip_if_no_browser()
def test_service_workers_cannot_register():
    """register() still resolves for the page; no worker ever exists."""

    async def check(page):
        await page.evaluate("window.swResult")
        await page.wait_for_timeout(500)
        registrations = await page.evaluate(
            "navigator.serviceWorker.getRegistrations().then(r => r.length)"
        )
        return registrations, len(page.context.service_workers)

    assert _run(check) == (0, 0)
