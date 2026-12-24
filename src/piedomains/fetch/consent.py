"""Clear cookie and consent pop-ups before a live page is read.

A consent pop-up harms both inputs. It covers the screenshot, and its text can become
the page's text: on a homepage made of headline lists trafilatura looks for prose, and
the only prose is the notice, so six Hearst papers reduced to one 52-word privacy notice
and were labeled ``webmail``, ``politics`` and ``realestate``. A consent *wall*
(spiegel.de, lemonde.fr) is worse: the whole page sits behind it.

Two layers, because no one mechanism covers both kinds:

1. **Answer the pop-up.** :class:`ConsentHandler` runs DuckDuckGo's autoconsent
   (vendored under ``vendor/autoconsent``; see ``scripts/update_autoconsent.py``), the
   rule library behind DuckDuckGo's browser cookie-pop-up protection. It knows 2,094
   consent managers and falls back to a heuristic that finds an unrecognized pop-up by
   its wording and buttons. It is set to *reject*, which is the mode DuckDuckGo ships
   and tests; for this purpose rejecting clears the pop-up as well as accepting does,
   and on a small trial it worked far better: accepting cleared 1 of 5 visible
   pop-ups, rejecting 4. Where there is no reject button its ``tier2`` heuristic
   presses the acknowledge button ("Got it"), and only failing that, accept.
2. **Mark what is left.** A notice with nothing to press (ctpost.com's bar has only a
   close icon) is not something autoconsent can answer. :data:`MARK_OVERLAYS` marks
   such notices; the screenshot hides marked elements and text extraction drops them
   (:func:`piedomains.extract.text.drop_overlays`).

Nothing here touches archive.org captures, which are read as raw HTML with nothing to
press.

**What a page can do to this.** The content script runs in the page's own JavaScript
world, so the page can see it, and can call the bridge function with messages of its
own. The worst it achieves is running its own code in its own frame (an ``eval``
message) or making the fetch wait out ``consent_timeout_ms``; both are things a page can
already do to itself. A page cannot mark its own content to hide it: the browser marks
with a name drawn per fetch (:func:`new_mark`), and in the captured HTML every copy of
the published name is renamed before the fetcher's own marks take it
(:func:`adopt_marks`). A page that watches its DOM for new attributes could still copy
the drawn name; that takes a script aimed at this fetcher.
"""

from __future__ import annotations

import asyncio
import contextlib
import gzip
import json
import secrets
import time
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..logs import get_logger
from ..urls import domain_of, for_log

if TYPE_CHECKING:
    from playwright.async_api import Frame, Page

logger = get_logger()

__all__ = [
    "MARK_OVERLAYS",
    "NOTICE_RE",
    "OVERLAY_ATTR",
    "ConsentHandler",
    "adopt_marks",
    "autoconsent_version",
    "new_mark",
]

VENDOR = Path(__file__).parent / "vendor" / "autoconsent"

#: Set on elements drawn fixed over the page and worded as a notice. Marked rather than
#: deleted, so the saved HTML still shows what was there; dropped before extraction.
OVERLAY_ATTR = "data-piedomains-overlay"


def new_mark() -> str:
    """A fresh attribute name to mark notices with in one page.

    The page sees the published :data:`OVERLAY_ATTR`, so marking with it would let a
    page script copy the mark onto its own content after marking and before the
    HTML is read. A name drawn per fetch cannot be guessed; :func:`adopt_marks`
    turns it into the published name once the HTML is out of the page.

    Returns:
        str: An attribute name, not containing :data:`OVERLAY_ATTR`.
    """
    return f"data-pd-{secrets.token_hex(8)}"


def adopt_marks(html: str, mark: str) -> str:
    """Make the fetcher's own marks, and only those, the published mark.

    Every copy of :data:`OVERLAY_ATTR` in the captured HTML was written by the site,
    so it is renamed first; then the per-fetch ``mark`` becomes :data:`OVERLAY_ATTR`.
    Runs on every live page, with ``mark`` empty when marking is off, so a site's own
    marks never hide its content.

    Args:
        html: HTML captured from the page.
        mark: The name :func:`new_mark` gave this fetch, or ``""``.

    Returns:
        str: The HTML, with only the fetcher's marks under :data:`OVERLAY_ATTR`.
    """
    from ..extract.text import neutralize_marks

    html = neutralize_marks(html)
    return html.replace(mark, OVERLAY_ATTR) if mark else html


#: Words a cookie, privacy or consent notice uses. A fixed element is marked only if its
#: text has one: fixed panels also hold chat buttons, carts and promotions, and on
#: ctlottery.org the jackpot and winning numbers.
NOTICE_RE = (
    r"\b(cookies?|privacy|consent|gdpr|ccpa|personal (data|information)"
    r"|do not sell|tracking technologies)\b"
)

#: Marks visible ``position: fixed`` notices; returns how many it marked. Takes
#: ``[OVERLAY_ATTR, NOTICE_RE]``.
#:
#: Position alone is not enough: in a 132-page sample it also caught chat buttons,
#: carts, a news site's weather box and headlines, and ctlottery.org's jackpot. Two more
#: guards cover notices embedded in larger fixed regions: an element holding more than
#: half the page's visible text is left alone (a site rendered inside one fixed
#: container), and so is one that is mostly link text (navigation with a privacy link).
#: Nested matches are left to their outermost ancestor.
MARK_OVERLAYS = """([attr, noticeSource]) => {
    const notice = new RegExp(noticeSource, 'i');
    // Only our own marks count: a page could pre-mark its content to hide it.
    for (const el of document.querySelectorAll('[' + attr + ']')) {
        el.removeAttribute(attr);
    }
    const body = document.body;
    if (!body) return 0;
    const total = (body.innerText || '').length;
    let marked = 0;
    for (const el of body.querySelectorAll('*')) {
        if (el.closest('[' + attr + ']')) continue;
        const style = getComputedStyle(el);
        if (style.position !== 'fixed') continue;
        if (style.display === 'none' || style.visibility === 'hidden') continue;
        const text = (el.innerText || '').trim();
        const length = text.length;
        if (length === 0 || length > total / 2) continue;
        if (!notice.test(text)) continue;
        // Mostly links is navigation, not a notice. An element inside a link is all link.
        let linked = 0;
        if (el.closest('a')) {
            linked = length;
        } else {
            for (const a of el.querySelectorAll('a')) {
                linked += (a.innerText || '').trim().length;
            }
        }
        if (linked > length / 2) continue;
        el.setAttribute(attr, '');
        marked += 1;
    }
    return marked;
}"""

#: Settings sent to autoconsent. Field meanings are in its ``lib/types.ts`` (``Config``).
_CONFIG: dict[str, Any] = {
    "enabled": True,
    "autoAction": "optOut",
    "disabledCmps": [],
    # Hide known pop-ups from the first paint; autoconsent un-hides them if it cannot
    # answer them within prehideTimeout, so nothing stays hidden on a failure.
    "enablePrehide": True,
    "prehideTimeout": 2000,
    # Rules that only hide a pop-up with CSS, for those that offer no reject button.
    "enableCosmeticRules": True,
    "enableGeneratedRules": True,
    "enableHeuristicDetection": True,
    "heuristicMode": "tier2",
    # A Funding Choices dialog shown on top of the first one is answered too.
    "detectMultipleCmps": True,
    "detectRetries": 20,
    "isMainWorld": False,
    "logs": {
        "lifecycle": False,
        "rulesteps": False,
        "detectionsteps": False,
        "evals": False,
        "errors": False,
        "messages": False,
        "waits": False,
    },
}

#: Lifecycle states in which a frame has found a pop-up and is still answering it. The
#: fetch waits only while some frame is in one of these: a page with no pop-up costs no
#: time, and one still being searched for is not worth holding every fetch open for.
_BUSY = frozenset({"cmpDetected", "openPopupDetected", "runningOptOut", "runningOptIn"})

#: Global the rules are loaded into, in each frame, ahead of the content script.
_RULES_GLOBAL = "__piedomainsConsentRules"

#: Messages that say what autoconsent did, kept for the log line.
_OUTCOMES = frozenset({"popupFound", "optOutResult", "optInResult", "autoconsentDone"})


@cache
def _init_script() -> str:
    """The rules and content script, injected into every frame before the page runs.

    The rules (0.8 MB) are put in a page global here, inside the browser, rather than
    sent from Python in reply to each frame's ``init``: a page with dozens of ad
    iframes otherwise has Python serialize the bundle dozens of times, which held one
    newspaper homepage for five minutes.

    Returns:
        str: JavaScript for ``add_init_script``.
    """
    rules = gzip.decompress((VENDOR / "compact-rules.json.gz").read_bytes()).decode()
    script = (VENDOR / "autoconsent.playwright.js").read_text(encoding="utf-8")
    return f"window.{_RULES_GLOBAL} = {{autoconsent: [], compact: {rules}}};\n{script}"


@cache
def autoconsent_version() -> str:
    """The vendored autoconsent release, as recorded by the update script.

    Returns:
        str: The version, e.g. ``"19.4.0"``.
    """
    return json.loads((VENDOR / "source.json").read_text())["version"]


class ConsentHandler:
    """Runs autoconsent in one page and reports when it has finished.

    Attach before navigation, then call :meth:`settle` once the page has loaded.
    """

    def __init__(self, url: str):
        """Prepare a handler for one page.

        Args:
            url: The page being fetched, for logging.
        """
        self.url = url
        #: Each frame's latest lifecycle state, by autoconsent instance id.
        self.states: dict[str, str] = {}
        #: What autoconsent reported doing, in order.
        self.events: list[dict[str, Any]] = []

    async def attach(self, page: Page) -> None:
        """Install the content script and its bridge on a page not yet navigated.

        Args:
            page: A fresh page.
        """
        await page.expose_binding("autoconsentSendMessage", self._on_message)
        await page.add_init_script(_init_script())

    async def _reply(self, frame: Frame, script: str, *arg: Any) -> Any:
        """Evaluate in the frame that sent a message, never waiting long on it.

        Args:
            frame: The sending frame.
            script: JavaScript as Playwright's ``evaluate`` takes it: an expression,
                or a function's source, which is called.
            *arg: The function's argument, if it takes one.

        Returns:
            Any: The result, or ``None`` if the frame went away or did not answer.
        """
        with contextlib.suppress(Exception):
            return await asyncio.wait_for(frame.evaluate(script, *arg), 5)
        return None

    async def _on_message(self, source: dict[str, Any], message: Any) -> None:
        """Answer the content script, which talks to us as to a browser extension.

        Replies go to the frame that asked: consent managers such as Sourcepoint run
        in an iframe, and an answer sent to the top page never reaches them.

        Args:
            source: Playwright's binding source; ``source["frame"]`` sent the message.
            message: The content script's message.
        """
        if not isinstance(message, dict):
            return
        frame: Frame = source["frame"]
        kind = message.get("type")
        if kind == "init":
            await self._reply(
                frame,
                "config => window.autoconsentReceiveMessage && "
                "window.autoconsentReceiveMessage({type: 'initResp', config, "
                f"rules: window.{_RULES_GLOBAL}}})",
                _CONFIG,
            )
        elif kind == "eval":
            # isMainWorld is false, so autoconsent asks for page-world checks this way.
            # The code is a snippet's source, `() => ...`, which evaluate() calls.
            code = message.get("code")
            result = await self._reply(frame, code) if isinstance(code, str) else None
            await self._reply(
                frame,
                "m => window.autoconsentReceiveMessage && window.autoconsentReceiveMessage(m)",
                {"type": "evalResp", "id": message.get("id"), "result": bool(result)},
            )
        elif kind == "report":
            state = message.get("state")
            if isinstance(state, dict):
                self.states[str(message.get("instanceId"))] = str(
                    state.get("lifecycle")
                )
        elif kind in _OUTCOMES:
            self.events.append(
                {
                    key: message.get(key)
                    for key in ("type", "cmp", "result", "isCosmetic")
                    if message.get(key) is not None
                }
            )

    def busy(self) -> bool:
        """Whether some frame has found a pop-up and is still answering it.

        Returns:
            bool: True while an answer is in progress.
        """
        return any(state in _BUSY for state in self.states.values())

    async def settle(self, page: Page, timeout_ms: int) -> None:
        """Wait, up to ``timeout_ms``, for a pop-up already found to be answered.

        Only a pop-up already found holds the fetch. autoconsent does not report
        that a page has none (a banner-free page stays "searching" for at least ten
        seconds), so waiting for that would cost every page the whole timeout.
        Measured alone, spiegel.de's and lemonde.fr's walls are found 2.5-2.7 s after
        the page opens, inside the fetch's own load waits; under heavy load one can be
        found later than that, and then the page is read with it still up.

        Args:
            page: The page.
            timeout_ms: The most to wait in all, the pause after an answer included.
        """
        deadline = time.monotonic() + timeout_ms / 1000

        def left_ms() -> float:
            return (deadline - time.monotonic()) * 1000

        waited = False
        while self.busy() and left_ms() > 0:
            waited = True
            await page.wait_for_timeout(min(200, left_ms()))
        if waited and not self.busy() and left_ms() > 0:
            # A pop-up answered is often removed by an animation.
            await page.wait_for_timeout(min(500, left_ms()))

    def log(self) -> None:
        """Log what autoconsent did, once the page has been read.

        Called after capture rather than from :meth:`settle`, because an answer can
        land after the wait ends: under load a pop-up may be found only after the
        page's own load waits, and is then answered while the page is being read.
        """
        if self.events:
            logger.info(
                f"{for_log(self.url)}: consent pop-up {self.summary()}",
                extra={"domain": domain_of(self.url), "stage": "fetch"},
            )

    def summary(self) -> str:
        """Describe what autoconsent did, for a log line.

        Each consent manager gets its own outcome, since more than one can answer on
        a page. Messages come from the page, so any field may be missing.

        Returns:
            str: e.g. ``"Onetrust: opted out"``, or ``""`` when it did nothing.
        """
        outcomes: dict[str, str] = {}
        for event in self.events:
            cmp = str(event.get("cmp") or "unknown")
            if event.get("type") == "popupFound":
                outcomes.setdefault(cmp, "found, not answered")
            elif event.get("type") == "optOutResult":
                outcomes[cmp] = "opted out" if event.get("result") else "opt-out failed"
        return "; ".join(f"{cmp}: {outcome}" for cmp, outcome in outcomes.items())
