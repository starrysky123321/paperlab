"""Replay the six-node path example from SciPy 2008, p. 12, in offline Docker."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

ARCHIVE_SHA = "ac79875605cc22638a8588876a4c56b43dfb4555059e4be3e872a79516c3a758"
REVISION = "2acf1590f82757c01a57b81b8c5dfb79e60aa416"
IMAGE = "sha256:9392c19067a0fc7e64ba20f7f35edf14a9002ede2a2b23e121bdba49e3252601"
EXPECTED = {
    "degrees": [1, 2, 2, 2, 2, 1],
    "density": 1 / 3,
    "diameter": 5,
    "histogram": [0, 2, 4],
    "betweenness": [0, 0.4, 0.6, 0.6, 0.4, 0],
}


def matches(actual, expected):
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(
            matches(a, b) for a, b in zip(actual, expected, strict=True)
        )
    return type(actual) in (int, float) and math.isclose(
        actual, expected, rel_tol=0, abs_tol=1e-10
    )


def verify(actual):
    if not isinstance(actual, dict) or actual.keys() != EXPECTED.keys():
        raise ValueError("Expected exactly the five paper metrics")
    for name, target in EXPECTED.items():
        if not matches(actual[name], target):
            raise ValueError(f"Unexpected {name}")
    return actual


def replay(archive: Path, image: str):
    with tempfile.TemporaryDirectory() as tmp, archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA:
            raise ValueError("Unexpected source archive SHA-256")
        stream.seek(0)
        with tarfile.open(fileobj=stream) as bundle:
            if bundle.pax_headers.get("comment") != REVISION:
                raise ValueError("Unexpected Git revision")
            bundle.extractall(tmp, filter="data")
        root = Path(tmp) / "networkx-networkx-3.4.2"
        shutil.copyfile(Path(__file__).with_name("pilot_graph.py"), root / "pilot_graph.py")
        result = subprocess.run(
            [
                "docker", "run", "--rm", "--pull=never", "--network=none",
                "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
                "--user=65534:65534", "--pids-limit=64", "--memory=256m", "--cpus=0.5",
                "-v", f"{root}:/workspace:ro", "-w", "/workspace", image,
                "python", "-B", "-S", "pilot_graph.py",
            ],
            text=True, stdout=subprocess.PIPE, check=True, timeout=30,
        )
        return verify(json.loads(result.stdout))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--image", default=IMAGE)
    args = parser.parse_args()
    print(json.dumps(replay(args.archive, args.image), sort_keys=True))
