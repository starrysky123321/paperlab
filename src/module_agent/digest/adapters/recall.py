import asyncio
from collections import OrderedDict
from time import monotonic

from module_agent.digest.domain.models import DigestPaperCandidate, PaperFeedFetcher
from module_agent.shared.logging import logger


class DigestSourcesUnavailable(RuntimeError):
    pass


class SharedDigestFeed:
    """Share recent successful topic queries among digest generations in this process."""

    def __init__(self, *sources: PaperFeedFetcher):
        self.sources = sources
        self.cache: OrderedDict[tuple[tuple[str, ...], int], tuple[float, list[DigestPaperCandidate]]] = OrderedDict()
        self.locks = tuple(asyncio.Lock() for _ in range(32))

    @staticmethod
    async def _fetch_source(source: PaperFeedFetcher, queries: list[str], max_results: int) -> list[DigestPaperCandidate]:
        async with asyncio.timeout(20):
            return await source.fetch_recent(queries, max_results)

    async def fetch_recent(self, queries: list[str], max_results: int = 25) -> list[DigestPaperCandidate]:
        key = (tuple(queries), max_results)
        async with self.locks[hash(key) % len(self.locks)]:
            cached = self.cache.get(key)
            if cached and cached[0] > monotonic():
                self.cache.move_to_end(key)
                return cached[1]
            results = await asyncio.gather(*(
                self._fetch_source(source, queries, max_results) for source in self.sources
            ), return_exceptions=True)
            failures = [result for result in results if isinstance(result, BaseException)]
            if len(failures) == len(results):
                raise DigestSourcesUnavailable("论文数据源暂时不可用，请稍后重试")
            for error in failures:
                logger.warning("Digest source degraded ({})", type(error).__name__)
            papers = [paper for result in results if not isinstance(result, BaseException) for paper in result]
            # Retry partial source failures sooner than a complete refresh.
            self.cache[key] = (monotonic() + (60 if failures else 900), papers)
            self.cache.move_to_end(key)
            while len(self.cache) > 256:
                self.cache.popitem(last=False)
            return papers
