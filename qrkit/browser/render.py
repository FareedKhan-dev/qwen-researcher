"""qrkit/browser/render.py: one gpt-oss browser session per episode, called as (function, arguments) -> page text.

gpt-oss's `SimpleBrowserTool` keeps the page stack (the cursors), renders numbered lines, link markers and
the `find` view, and turns its own errors into text. Two more error texts come from the wrapper that
produced the released trajectories, and the student saw both in training, so we reproduce them:
"Error: Invalid arguments for function '...'..." for an unexpected argument, and "An unexpected error
occurred while executing function '...'..." for anything else.
"""

from __future__ import annotations

import asyncio
import json
import logging
from concurrent.futures import ThreadPoolExecutor

from gpt_oss.tools.simple_browser.simple_browser_tool import SimpleBrowserTool

FUNCTIONS = ("search", "open", "find")
# gpt-oss logs a full traceback for every page not in the corpus (through structlog); the model's error
# text is what matters, so only errors are logged
logging.getLogger("gpt_oss").setLevel(logging.ERROR)
try:
    import structlog

    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.ERROR))
except ImportError:  # pragma: no cover
    pass


def run_async(coro):
    """Run a coroutine to its end. A notebook already runs an event loop, so there it gets a thread of its own."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class Browser:
    """A fresh page stack for one episode, over a shared backend."""

    def __init__(self, backend, view_tokens: int = 1024, max_search_results: int = 20):
        self.last_open_url: str | None = None
        self.tool = SimpleBrowserTool(backend=backend, view_tokens=view_tokens,
                                      max_search_results=max_search_results)

    async def _collect(self, fn: str, args: dict) -> str:
        texts = []
        async for message in getattr(self.tool, fn)(**args):
            texts.extend(part.text for part in message.content if hasattr(part, "text"))
        return "".join(texts)

    def call(self, name: str, args: dict) -> str:
        """Run one call. `name` is `browser.search | open | find`; returns what the model will read.

        `last_open_url` is the URL an `open` call landed on, or None when the call opened no page (a
        failed open adds nothing to the page stack, so the previous page is never counted)."""
        fn = name.split(".", 1)[-1]
        self.last_open_url = None
        if fn not in FUNCTIONS:
            return json.dumps({"error": f"Unknown function: {fn}"})
        before = len(self.tool.tool_state.page_stack)
        try:
            out = run_async(self._collect(fn, dict(args)))
            if fn == "open" and len(self.tool.tool_state.page_stack) > before:
                self.last_open_url = self.tool.tool_state.page_stack[-1]
            return out
        except TypeError as e:
            return (f"Error: Invalid arguments for function '{fn}'. Please check the function signature. "
                    f"Details: {e}")
        except Exception as e:  # noqa: BLE001  the wrapper's catch-all, shown to the model as text
            return f"An unexpected error occurred while executing function '{fn}': {e}"
