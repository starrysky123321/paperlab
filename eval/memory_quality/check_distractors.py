"""Check if a past fix can be directly reused, not merely related by category."""
import asyncio
import json

from run_long_term_eval import RecallMemoryTool, seed_service

# Synthetic queries. A shared exception class alone does not establish the same fix.
CASES = {
    "ModuleNotFoundError: No module named 'pandas'": None,
    "ModuleNotFoundError: No module named 'cv2'": None,
    "RuntimeError: CUDA illegal memory access": None,
    "RuntimeError: CUDA device-side assert triggered": None,
    "UnicodeDecodeError: corrupt gzip file, invalid header": None,
    "TimeoutError: redis connection pool exhausted": None,
    "ValueError: invalid literal for int() with base 10": None,
    "AssertionError: expected 3 output channels but got 4": None,
    "ModuleNotFoundError: No module named 'yaml' at loader.py:90": "E_YAML",
    "ModuleNotFoundError: No module named 'scipy' in train.py": "D_SCIPY_TITLE_YAML",
    "CUDA out of memory. Tried to allocate 4.50 GiB": "E_CUDA_OOM",
    "CUDA driver version is insufficient for CUDA runtime version (torch)": "D_CUDA_DRIVER",
}


async def main():
    service, seeds = await seed_service(embedder=None)
    tool = RecallMemoryTool(service)
    rows = []
    for query, expected in CASES.items():
        result = await tool.execute({'query': query, 'limit': 5})
        assert result.success
        keys = [] if result.output == 'No verified fixes found.' else [
            seeds[json.loads(line)['id']].key for line in result.output.splitlines()
        ]
        rows.append(dict(query=query, expected=expected, actual=keys))
    print(json.dumps({
        'negative_with_results': sum(bool(r['actual']) for r in rows if not r['expected']),
        'negative_total': sum(not r['expected'] for r in rows),
        'positive_hit1': sum(r['actual'][:1] == [r['expected']] for r in rows if r['expected']),
        'positive_total': sum(bool(r['expected']) for r in rows),
        'cases': rows,
    }, indent=2))


if __name__ == '__main__':
    asyncio.run(main())
