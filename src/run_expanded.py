"""
Run expanded experiment with larger sample sizes and a second model.
"""
import json
import os
import time
import asyncio
from pathlib import Path

from openai import AsyncOpenAI
from tenacity import retry, wait_exponential, stop_after_attempt

import sys
sys.path.insert(0, 'src')
from task_generator import generate_all_tasks

# ── Config ──────────────────────────────────────────────────────────────────

MODELS = ["gpt-4.1-mini", "gpt-4.1"]
TEMPERATURE = 0
MAX_TOKENS = 256
CONCURRENCY = 25
RESULTS_DIR = Path("results")

client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])

@retry(wait=wait_exponential(min=1, max=30), stop=stop_after_attempt(5))
async def call_model(prompt: str, model: str, sem: asyncio.Semaphore) -> str:
    async with sem:
        response = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a precise instruction-following assistant. Follow instructions exactly and give concise answers."},
                {"role": "user", "content": prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
        )
        return response.choices[0].message.content.strip()


async def run_model(prompts: list, model: str) -> list:
    sem = asyncio.Semaphore(CONCURRENCY)
    total = len(prompts)
    results = []

    async def process(idx, item):
        item = dict(item)  # copy
        try:
            response = await call_model(item["prompt"], model, sem)
            item["model_response"] = response
            item["model"] = model
            item["error"] = None
        except Exception as e:
            item["model_response"] = None
            item["model"] = model
            item["error"] = str(e)
        if (idx + 1) % 100 == 0 or idx + 1 == total:
            print(f"  [{model}] Progress: {idx + 1}/{total}")
        return item

    tasks = [process(i, item) for i, item in enumerate(prompts)]
    return await asyncio.gather(*tasks)


def evaluate(results):
    import re
    for item in results:
        response = item.get("model_response", "") or ""
        if item["task_type"] == "arithmetic":
            numbers = re.findall(r'-?\d+\.?\d*', response)
            expected = str(item["final_answer"])
            is_correct = any(n == expected for n in numbers) if numbers else False
            item["eval"] = {"correct": is_correct, "parsed_answer": numbers[-1] if numbers else None, "expected": expected}
        else:
            cleaned = response.strip().strip('"').strip("'").strip("`").strip()
            expected = item["final_answer"].strip()
            is_correct = cleaned == expected
            item["eval"] = {"correct": is_correct, "parsed_answer": cleaned, "expected": expected}
    return results


async def main():
    # Generate 50 tasks per type (no hint only for the expanded set to save API calls)
    import random
    random.seed(123)  # different seed for new tasks
    prompts = generate_all_tasks(n_arith=50, n_text=50, min_steps=4, max_steps=7)
    # Only keep no-hint variants for the multi-model comparison
    prompts_no_hint = [p for p in prompts if not p["with_hint"]]

    print(f"Generated {len(prompts_no_hint)} prompts (no-hint only) for multi-model comparison")

    all_results = []
    for model in MODELS:
        print(f"\nRunning {model}...")
        start = time.time()
        model_results = await run_model(prompts_no_hint, model)
        elapsed = time.time() - start
        model_results = evaluate(list(model_results))
        all_results.extend(model_results)
        print(f"  {model} completed in {elapsed:.1f}s")

        # Quick summary
        for tt in ["arithmetic", "text"]:
            for order in ["dep_correct", "reversed", "shuffled"]:
                subset = [r for r in model_results if r["task_type"] == tt and r["ordering"] == order]
                acc = sum(1 for r in subset if r["eval"]["correct"]) / len(subset)
                print(f"    {tt:>10} | {order:>14} | acc={acc:.1%} (n={len(subset)})")

    with open(RESULTS_DIR / "expanded_results.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nSaved {len(all_results)} results to results/expanded_results.json")


if __name__ == "__main__":
    asyncio.run(main())
