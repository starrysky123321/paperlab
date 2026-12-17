"""Replay public passes through the engine's independent verifier with recorded outputs."""

import asyncio
import hashlib
import json
from pathlib import Path

import httpx
from run import CASES, evaluate


async def main():
    here = Path(__file__).parent
    digest = hashlib.sha256((here / "cases.py").read_bytes()).hexdigest()
    samples = {case.name: case for case in CASES}
    rows = []
    for mode in ("local", "spec", "general"):
        data = json.loads((here / f"qwen-{mode}.json").read_text())
        if digest != data["cases_sha256"] or [
            r["name"] for r in data["results"]
        ] != list(samples):
            raise ValueError("Changed or incomplete dataset")
        for row in data["results"]:
            if row["public_pass"]:
                rows.append(replay(samples[row["name"]], data, row))
    for pending in rows:
        print(json.dumps(await pending), flush=True)


async def replay(case, data, row):
    responses = iter(row["calls"])

    def recorded(request):
        call = next(responses)
        return httpx.Response(
            200,
            json=dict(
                response=call["response"],
                prompt_eval_count=call["input_tokens"],
                eval_count=call["output_tokens"],
            ),
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(recorded), base_url="http://offline"
    ) as client:
        mode = data.get("retry", "history")
        result = await evaluate(case, client, data["image"], mode)
    if not result["public_pass"] or result["final_pass"] != row["final_pass"]:
        raise ValueError(f"Replay mismatch in {case.name}")
    return dict(
        mode=mode,
        name=case.name,
        accepted=result["final_pass"],
        memories=result["saved"],
    )


if __name__ == "__main__":
    asyncio.run(main())
