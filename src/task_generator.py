"""
Generate instruction-following tasks with known dependency structures.
Each task has a dependency DAG and a ground-truth answer.
We create multiple presentation orderings to test monotonicity bias.
"""
import random
import json
from typing import List, Dict, Tuple

random.seed(42)


# ── Arithmetic chain tasks ──────────────────────────────────────────────────

def _make_arithmetic_chain(n_steps: int, task_id: int) -> Dict:
    """
    Build a chain of arithmetic operations where each step depends on a previous one.
    The dependency order is always 1→2→3→...→n (step i depends on step i-1).
    We then present them in different orderings.
    """
    ops = [
        ("add", lambda x, v: x + v, "+"),
        ("subtract", lambda x, v: x - v, "-"),
        ("multiply", lambda x, v: x * v, "×"),
    ]

    # Build the chain in dependency order
    start_val = random.randint(2, 20)
    steps = []  # Each: (dep_order_idx, instruction_text, answer_after_this_step)
    current = start_val

    # Step 0 (in dependency order): "Start with number X"
    steps.append({
        "dep_idx": 0,
        "text": f"Start with the number {start_val}.",
        "result": start_val,
    })

    for i in range(1, n_steps):
        op_name, op_fn, op_sym = random.choice(ops)
        val = random.randint(2, 10)
        current = op_fn(current, val)
        if op_name == "add":
            instr = f"Add {val} to the current number."
        elif op_name == "subtract":
            instr = f"Subtract {val} from the current number."
        else:
            instr = f"Multiply the current number by {val}."
        steps.append({
            "dep_idx": i,
            "text": instr,
            "result": current,
        })

    final_answer = current
    return {
        "task_id": task_id,
        "task_type": "arithmetic",
        "n_steps": n_steps,
        "steps": steps,
        "final_answer": final_answer,
    }


def _format_arithmetic_prompt(task: Dict, ordering: List[int], with_hint: bool) -> str:
    """Format an arithmetic task with steps presented in the given ordering.

    For dependency-conflicting orderings, we use explicit step references
    so the model must recognize the dependency structure.
    """
    steps = task["steps"]

    # Check if ordering matches dependency order
    is_dep_order = ordering == list(range(len(steps)))

    lines = ["Follow these instructions step by step and give the final number.\n"]

    if is_dep_order:
        # Simple sequential: "Step 1: Start with 7. Step 2: Add 3..."
        for pos, dep_idx in enumerate(ordering):
            step = steps[dep_idx]
            lines.append(f"Step {pos + 1}: {step['text']}")
    else:
        # Dependency-conflicting: use "the result of Step X" references
        # Map dep_idx → presentation position
        dep_to_pos = {dep_idx: pos for pos, dep_idx in enumerate(ordering)}

        for pos, dep_idx in enumerate(ordering):
            step = steps[dep_idx]
            if dep_idx == 0:
                lines.append(f"Step {pos + 1}: {step['text']}")
            else:
                # Reference the step that contains the previous dependency
                prev_dep_idx = dep_idx - 1
                prev_pos = dep_to_pos[prev_dep_idx]
                # Rewrite instruction to reference by step number
                base_text = step["text"]
                # Replace "current number" with "the result of Step X"
                ref_text = base_text.replace(
                    "the current number",
                    f"the result of Step {prev_pos + 1}"
                ).replace(
                    "current number",
                    f"the result of Step {prev_pos + 1}"
                )
                lines.append(f"Step {pos + 1}: {ref_text}")

    if with_hint:
        lines.append("")
        lines.append("Important: The steps may not be in the correct execution order. "
                      "Read all steps first, identify dependencies between them, "
                      "and execute them in the order that satisfies all dependencies.")

    lines.append("")
    lines.append("What is the final number after completing all steps? "
                 "Reply with just the number.")

    return "\n".join(lines)


# ── Text transformation tasks ───────────────────────────────────────────────

TEXT_OPS = [
    {
        "name": "uppercase",
        "instruction": "Convert the text to all uppercase.",
        "fn": lambda s: s.upper(),
    },
    {
        "name": "lowercase",
        "instruction": "Convert the text to all lowercase.",
        "fn": lambda s: s.lower(),
    },
    {
        "name": "reverse",
        "instruction": "Reverse the text (character by character).",
        "fn": lambda s: s[::-1],
    },
    {
        "name": "append_excl",
        "instruction": 'Append "!!!" to the end of the text.',
        "fn": lambda s: s + "!!!",
    },
    {
        "name": "prepend_hello",
        "instruction": 'Prepend "Hello " to the beginning of the text.',
        "fn": lambda s: "Hello " + s,
    },
    {
        "name": "replace_a_with_star",
        "instruction": 'Replace every letter "a" (case-insensitive) with "*".',
        "fn": lambda s: s.replace("a", "*").replace("A", "*"),
    },
    {
        "name": "remove_spaces",
        "instruction": "Remove all spaces from the text.",
        "fn": lambda s: s.replace(" ", ""),
    },
    {
        "name": "add_spaces",
        "instruction": "Insert a space between every character of the text.",
        "fn": lambda s: " ".join(s),
    },
]

SEED_TEXTS = [
    "apple", "banana", "cat dog", "hello world", "open ai",
    "red fox", "blue sky", "fast car", "big data", "new york",
    "sun moon", "ice cream", "hot dog", "star wars", "mad max",
]


def _make_text_chain(n_steps: int, task_id: int) -> Dict:
    """Build a chain of text transformations."""
    seed_text = random.choice(SEED_TEXTS)
    chosen_ops = random.sample(TEXT_OPS, min(n_steps - 1, len(TEXT_OPS)))

    steps = []
    current = seed_text

    steps.append({
        "dep_idx": 0,
        "text": f'Start with the text: "{seed_text}".',
        "result": current,
    })

    for i, op in enumerate(chosen_ops):
        current = op["fn"](current)
        steps.append({
            "dep_idx": i + 1,
            "text": op["instruction"],
            "result": current,
        })

    return {
        "task_id": task_id,
        "task_type": "text",
        "n_steps": len(steps),
        "steps": steps,
        "final_answer": current,
        "seed_text": seed_text,
    }


def _format_text_prompt(task: Dict, ordering: List[int], with_hint: bool) -> str:
    """Format a text transformation task with given ordering."""
    steps = task["steps"]
    is_dep_order = ordering == list(range(len(steps)))

    lines = ["Follow these instructions to transform a piece of text.\n"]

    if is_dep_order:
        for pos, dep_idx in enumerate(ordering):
            step = steps[dep_idx]
            lines.append(f"Step {pos + 1}: {step['text']}")
    else:
        dep_to_pos = {dep_idx: pos for pos, dep_idx in enumerate(ordering)}
        for pos, dep_idx in enumerate(ordering):
            step = steps[dep_idx]
            if dep_idx == 0:
                lines.append(f"Step {pos + 1}: {step['text']}")
            else:
                prev_dep_idx = dep_idx - 1
                prev_pos = dep_to_pos[prev_dep_idx]
                instr = step["text"]
                # Add explicit reference
                instr = f"Apply to the result of Step {prev_pos + 1}: {instr}"
                lines.append(f"Step {pos + 1}: {instr}")

    if with_hint:
        lines.append("")
        lines.append("Important: The steps may not be in the correct execution order. "
                      "Read all steps first, identify dependencies between them, "
                      "and execute them in the order that satisfies all dependencies.")

    lines.append("")
    lines.append("What is the final text after completing all steps? "
                 "Reply with just the resulting text, no quotes.")

    return "\n".join(lines)


# ── Ordering generation ─────────────────────────────────────────────────────

def _make_reversed_ordering(n: int) -> List[int]:
    """Reverse the dependency order."""
    return list(range(n - 1, -1, -1))


def _make_shuffled_ordering(n: int) -> List[int]:
    """Random permutation that differs from both forward and reverse."""
    order = list(range(n))
    for _ in range(100):
        random.shuffle(order)
        if order != list(range(n)) and order != list(range(n - 1, -1, -1)):
            return order
    random.shuffle(order)
    return order


# ── Main generation ─────────────────────────────────────────────────────────

def generate_all_tasks(
    n_arith: int = 30,
    n_text: int = 30,
    min_steps: int = 4,
    max_steps: int = 7,
) -> List[Dict]:
    """Generate all tasks with all ordering/hint conditions."""
    all_prompts = []
    task_id = 0

    for i in range(n_arith):
        n_steps = random.randint(min_steps, max_steps)
        task = _make_arithmetic_chain(n_steps, task_id)
        task_id += 1

        n = task["n_steps"]
        orderings = {
            "dep_correct": list(range(n)),
            "reversed": _make_reversed_ordering(n),
            "shuffled": _make_shuffled_ordering(n),
        }

        for order_name, ordering in orderings.items():
            for with_hint in [False, True]:
                if task["task_type"] == "arithmetic":
                    prompt = _format_arithmetic_prompt(task, ordering, with_hint)
                else:
                    prompt = _format_text_prompt(task, ordering, with_hint)

                all_prompts.append({
                    "task_id": task["task_id"],
                    "task_type": task["task_type"],
                    "n_steps": task["n_steps"],
                    "ordering": order_name,
                    "with_hint": with_hint,
                    "presentation_order": ordering,
                    "prompt": prompt,
                    "final_answer": str(task["final_answer"]),
                    "steps": task["steps"],
                })

    for i in range(n_text):
        n_steps = random.randint(min_steps, min(max_steps, len(TEXT_OPS) + 1))
        task = _make_text_chain(n_steps, task_id)
        task_id += 1

        n = task["n_steps"]
        orderings = {
            "dep_correct": list(range(n)),
            "reversed": _make_reversed_ordering(n),
            "shuffled": _make_shuffled_ordering(n),
        }

        for order_name, ordering in orderings.items():
            for with_hint in [False, True]:
                prompt = _format_text_prompt(task, ordering, with_hint)
                all_prompts.append({
                    "task_id": task["task_id"],
                    "task_type": task["task_type"],
                    "n_steps": task["n_steps"],
                    "ordering": order_name,
                    "with_hint": with_hint,
                    "presentation_order": ordering,
                    "prompt": prompt,
                    "final_answer": str(task["final_answer"]),
                    "steps": task["steps"],
                })

    return all_prompts


if __name__ == "__main__":
    tasks = generate_all_tasks()
    print(f"Generated {len(tasks)} prompts")
    # Show one example
    example = [t for t in tasks if t["ordering"] == "reversed" and not t["with_hint"] and t["task_type"] == "arithmetic"][0]
    print(f"\nExample (arithmetic, reversed, no hint):")
    print(example["prompt"])
    print(f"\nCorrect answer: {example['final_answer']}")

    with open("results/all_prompts.json", "w") as f:
        json.dump(tasks, f, indent=2, default=str)
    print(f"\nSaved to results/all_prompts.json")
