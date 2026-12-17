"""Run lightweight Docker checks against predownloaded wheels, without model calls."""

import asyncio
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from module_agent.react.adapters.environment import EnvironmentManager

GRAPH = {
    "networkx-3.4.2-py3-none-any.whl": "df5d4365b724cf81b8c6a7312509d0c22386097011ad1abe274afd5e9d3bbc5f"
}
SEARCH = {
    "Whoosh-2.7.4-py2.py3-none-any.whl": "aa39c3c3426e3fd107dcb4bde64ca1e276a65a889d9085a6e4b54ba82420a852"
}
BM = {
    "rank_bm25-0.2.2-py3-none-any.whl": "7bd4a95571adadfc271746fa146a4bcfd89c0cf731e49c3d1ad863290adbe8ae"
}
NUMPY = {
    "numpy-1.26.4-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl": "666dbfb6ec68962c033a450943ded891bed2d54e6755e35e5835d63f4f6931d5"
}
CASES = [
    (
        "NetworkX",
        GRAPH,
        """import networkx as nx
g = nx.barbell_graph(3,0)
print(list(nx.bridges(g)), nx.diameter(g))""",
        "[(2, 3)] 3",
    ),
    (
        "Whoosh",
        SEARCH,
        """from whoosh.fields import Schema, TEXT
from whoosh.filedb.filestore import RamStorage
from whoosh.query import Term
ix = RamStorage().create_index(Schema(body=TEXT(stored=True)))
with ix.writer(limitmb=4) as w:
    w.add_document(body='paper graph')
    w.add_document(body='text retrieval')
with ix.searcher() as searcher:
    print([hit['body'] for hit in searcher.search(Term('body','graph'))])""",
        "['paper graph']",
    ),
    (
        "BM25",
        BM | NUMPY,
        """from rank_bm25 import BM25Okapi
docs = ['red apple','green pear','blue plum']
print(BM25Okapi([s.split() for s in docs]).get_top_n(['pear'], docs, n=1))""",
        "['green pear']",
    ),
]


async def check(root, wheels):
    image = subprocess.check_output(
        ["docker", "image", "inspect", "python:3.11", "--format", "{{.Id}}"],
        text=True,
        timeout=10,
    ).strip()
    cache = root / "cache"
    manager = EnvironmentManager(cache, wheels, image)
    results = []
    try:
        await manager.prepare(BM)
    except RuntimeError as error:
        assert "numpy" in str(error).lower(), str(error)
        assert not any(p.is_dir() for p in cache.iterdir())
    else:
        raise AssertionError("missing dependency accepted")
    for name, lock, code, expected in CASES:
        row = dict(name=name)
        for stage in ["cold", "warm"]:
            start = time.monotonic()
            env = await EnvironmentManager(cache, wheels, image).prepare(lock)
            row[stage + "_prepare_s"] = round(time.monotonic() - start, 4)
            assert env.cache_hit == (stage == "warm")
            if stage == "cold":
                row["id"] = env.environment_id
            assert row["id"] == env.environment_id
            wd = root / name / stage
            wd.mkdir(parents=True)
            (wd / "task.py").write_text(code)
            start = time.monotonic()
            out = await env.runner(wd).run(
                "test ! -e /tmp/marker && touch /tmp/marker && ! touch /opt/deps/probe 2>/dev/null && OPENBLAS_NUM_THREADS=1 python task.py",
                20,
            )
            assert out.exit_code == 0 and out.stdout.strip() == expected, out
            row[stage + "_run_s"] = round(time.monotonic() - start, 4)
            row["output"] = out.stdout.strip()
        results.append(row)
    assert len({r["id"] for r in results}) == len(results)
    env = await manager.prepare(GRAPH)
    (env.site / "networkx/__init__.py").unlink()
    a, b = await asyncio.gather(manager.prepare(GRAPH), manager.prepare(GRAPH))
    assert a.cache_hit != b.cache_hit and (a.site / "networkx/__init__.py").is_file()
    assert not list(cache.glob(".build-*"))
    return dict(
        image=image,
        missing_dependency_cleaned=True,
        concurrent_repair=True,
        results=results,
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(asyncio.run(check(Path(tmp), Path(sys.argv[1]))), indent=2))
