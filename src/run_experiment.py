"""
Run the monotonicity bias experiment by querying LLMs with generated prompts.
"""
import json
import os
import time
import sys
import asyncio
from pathlib import Path

from openai import AsyncOpenAI
from tenacity import retry, wait_exponential, stop_after_attempt

# ── Config ──────────────────────────────────────────────────────────────────

MODEL = "gpt-4.1"
TEMPERATURE = 0
MAX_TOKENS = 256
CONCURRENCY = 20  # parallel API calls
RESULTS_DIR = Path("results")

client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])


# ── API calling ─────────────────────────────────────────────────────────────

@retry(wait=wait_exponential(min=1, max=30), stop=stop_after_attempt(5))
async def call_model(prompt: str, sem: asyncio.Semaphore) -> str:
    async with sem:
        response = await client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You are a precise instruction-following assistant. Follow instructions exactly and give concise answers."},
                {"role": "user", "content": prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
        )
        return response.choices[0].message.content.strip()


async def run_all(prompts: list) -> list:
    sem = asyncio.Semaphore(CONCURRENCY)
    total = len(prompts)

    async def process(idx, item):
        try:
            response = await call_model(item["prompt"], sem)
            item["model_response"] = response
            item["model"] = MODEL
            item["error"] = None
        except Exception as e:
            item["model_response"] = None
            item["model"] = MODEL
            item["error"] = str(e)

        if (idx + 1) % 50 == 0 or idx + 1 == total:
            print(f"  Progress: {idx + 1}/{total}")
        return item

    tasks = [process(i, item) for i, item in enumerate(prompts)]
    results = await asyncio.gather(*tasks)
    return results


# ── Evaluation ──────────────────────────────────────────────────────────────

def evaluate_arithmetic(item: dict) -> dict:
    """Check if the model's arithmetic answer matches ground truth."""
    response = item.get("model_response", "")
    if response is None:
        return {"correct": False, "parsed_answer": None, "reason": "no_response"}

    # Extract number from response
    import re
    # Try to find a number in the response
    numbers = re.findall(r'-?\d+\.?\d*', response)
    if not numbers:
        return {"correct": False, "parsed_answer": None, "reason": "no_number_found"}

    # Take the last number (often the final answer)
    parsed = numbers[-1]
    # Also check first number
    correct_answer = str(item["final_answer"])

    # Check if any extracted number matches
    is_correct = any(n == correct_answer for n in numbers)

    return {
        "correct": is_correct,
        "parsed_answer": parsed,
        "expected": correct_answer,
        "reason": "match" if is_correct else "wrong_answer",
    }


def evaluate_text(item: dict) -> dict:
    """Check if the model's text answer matches ground truth."""
    response = item.get("model_response", "")
    if response is None:
        return {"correct": False, "parsed_answer": None, "reason": "no_response"}

    expected = item["final_answer"]

    # Normalize: strip quotes, whitespace
    cleaned = response.strip().strip('"').strip("'").strip("`").strip()
    expected_clean = expected.strip()

    is_correct = cleaned == expected_clean

    # Also try case-insensitive for partial credit analysis
    is_close = cleaned.lower() == expected_clean.lower()

    return {
        "correct": is_correct,
        "close_match": is_close,
        "parsed_answer": cleaned,
        "expected": expected_clean,
        "reason": "match" if is_correct else ("close" if is_close else "wrong"),
    }


def evaluate_all(results: list) -> list:
    for item in results:
        if item["task_type"] == "arithmetic":
            item["eval"] = evaluate_arithmetic(item)
        else:
            item["eval"] = evaluate_text(item)
    return results


# ── Main ────────────────────────────────────────────────────────────────────

async def main():
    prompts_path = RESULTS_DIR / "all_prompts.json"
    with open(prompts_path) as f:
        prompts = json.load(f)

    print(f"Loaded {len(prompts)} prompts")
    print(f"Model: {MODEL}, Temperature: {TEMPERATURE}")
    print(f"Concurrency: {CONCURRENCY}")
    print()

    start = time.time()
    results = await run_all(prompts)
    elapsed = time.time() - start
    print(f"\nAPI calls completed in {elapsed:.1f}s")

    results = evaluate_all(results)

    # Save results
    out_path = RESULTS_DIR / "experiment_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Saved results to {out_path}")

    # Quick summary
    correct = sum(1 for r in results if r["eval"]["correct"])
    print(f"\nOverall accuracy: {correct}/{len(results)} ({100*correct/len(results):.1f}%)")

    for task_type in ["arithmetic", "text"]:
        for ordering in ["dep_correct", "reversed", "shuffled"]:
            for hint in [False, True]:
                subset = [r for r in results
                          if r["task_type"] == task_type
                          and r["ordering"] == ordering
                          and r["with_hint"] == hint]
                acc = sum(1 for r in subset if r["eval"]["correct"]) / len(subset) if subset else 0
                hint_str = "+hint" if hint else "no_hint"
                print(f"  {task_type:10s} | {ordering:12s} | {hint_str:8s} | acc={acc:.1%} (n={len(subset)})")


if __name__ == "__main__":
    asyncio.run(main())
