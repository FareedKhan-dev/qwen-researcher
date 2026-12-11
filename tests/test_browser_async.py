"""The browser answers the same inside a running event loop (a notebook) as outside one."""

import asyncio

import pyarrow as pa
import pyarrow.parquet as pq

from qrkit.browser.backend import Corpus, CorpusBackend
from qrkit.browser.render import Browser


class _One:
    def search(self, query, topn):
        return [("d1", 1.0)]


def test_same_page_inside_and_outside_a_loop(tmp_path):
    pq.write_table(pa.table({"docid": ["d1"], "url": ["http://x/1"], "text": ["page one about towers"]}), tmp_path / "c.parquet")
    corpus = Corpus([tmp_path / "c.parquet"])
    outside = Browser(CorpusBackend(corpus, _One())).call("browser.search", {"query": "towers"})

    async def inside():
        return Browser(CorpusBackend(corpus, _One())).call("browser.search", {"query": "towers"})

    assert asyncio.run(inside()) == outside and "page one about towers" in outside
