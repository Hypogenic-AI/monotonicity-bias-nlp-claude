"""
Analyze monotonicity bias experiment results and generate visualizations.
"""
import json
import numpy as np
from scipy import stats
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# ── Load data ───────────────────────────────────────────────────────────────

with open("results/experiment_results.json") as f:
    results = json.load(f)

print(f"Loaded {len(results)} results")
print(f"Model: {results[0]['model']}")

# ── 1. Main accuracy comparison ─────────────────────────────────────────────

print("\n" + "="*70)
print("1. ACCURACY BY CONDITION")
print("="*70)

# Group results
groups = defaultdict(list)
for r in results:
    key = (r["task_type"], r["ordering"], r["with_hint"])
    groups[key].append(r["eval"]["correct"])

# Print table
print(f"\n{'Task Type':>12} | {'Ordering':>14} | {'Hint':>7} | {'Accuracy':>8} | {'n':>3} | {'95% CI'}")
print("-" * 70)
for (tt, order, hint), vals in sorted(groups.items()):
    acc = np.mean(vals)
    n = len(vals)
    # Wilson confidence interval
    from statsmodels.stats.proportion import proportion_confint
    ci_low, ci_high = proportion_confint(sum(vals), n, alpha=0.05, method='wilson')
    hint_str = "yes" if hint else "no"
    print(f"{tt:>12} | {order:>14} | {hint_str:>7} | {acc:>7.1%} | {n:>3} | [{ci_low:.1%}, {ci_high:.1%}]")

# ── 2. Statistical tests ────────────────────────────────────────────────────

print("\n" + "="*70)
print("2. STATISTICAL TESTS")
print("="*70)

# For each task type, test dep_correct vs reversed (no hint) using McNemar's test
for task_type in ["arithmetic", "text"]:
    print(f"\n--- {task_type.upper()} ---")

    # Get paired results (same task_id, different orderings)
    correct_results = {}
    reversed_results = {}
    shuffled_results = {}

    for r in results:
        if r["task_type"] != task_type or r["with_hint"]:
            continue
        tid = r["task_id"]
        if r["ordering"] == "dep_correct":
            correct_results[tid] = r["eval"]["correct"]
        elif r["ordering"] == "reversed":
            reversed_results[tid] = r["eval"]["correct"]
        elif r["ordering"] == "shuffled":
            shuffled_results[tid] = r["eval"]["correct"]

    # McNemar's test: dep_correct vs reversed
    common_ids = set(correct_results.keys()) & set(reversed_results.keys())
    a = sum(1 for tid in common_ids if correct_results[tid] and not reversed_results[tid])  # correct only in dep_correct
    b = sum(1 for tid in common_ids if not correct_results[tid] and reversed_results[tid])   # correct only in reversed
    c = sum(1 for tid in common_ids if correct_results[tid] and reversed_results[tid])        # correct in both
    d = sum(1 for tid in common_ids if not correct_results[tid] and not reversed_results[tid])# incorrect in both

    print(f"  dep_correct vs reversed (McNemar's test):")
    print(f"    Both correct: {c}, Both wrong: {d}")
    print(f"    Only dep_correct correct: {a}, Only reversed correct: {b}")

    if a + b > 0:
        # McNemar's exact test
        p_val = stats.binomtest(a, a + b, 0.5).pvalue
        print(f"    McNemar p-value: {p_val:.4f} {'***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else 'ns'}")
        odds = a / b if b > 0 else float('inf')
        print(f"    Odds ratio (dep_correct advantage): {odds:.2f}")
    else:
        print(f"    No discordant pairs — cannot run McNemar's test")

    # dep_correct vs shuffled
    common_ids2 = set(correct_results.keys()) & set(shuffled_results.keys())
    a2 = sum(1 for tid in common_ids2 if correct_results[tid] and not shuffled_results[tid])
    b2 = sum(1 for tid in common_ids2 if not correct_results[tid] and shuffled_results[tid])

    if a2 + b2 > 0:
        p_val2 = stats.binomtest(a2, a2 + b2, 0.5).pvalue
        print(f"  dep_correct vs shuffled: McNemar p={p_val2:.4f} (a={a2}, b={b2})")


# ── 3. Effect of chain length ────────────────────────────────────────────────

print("\n" + "="*70)
print("3. EFFECT OF CHAIN LENGTH")
print("="*70)

for task_type in ["arithmetic", "text"]:
    print(f"\n--- {task_type.upper()} ---")
    for ordering in ["dep_correct", "reversed", "shuffled"]:
        by_length = defaultdict(list)
        for r in results:
            if r["task_type"] == task_type and r["ordering"] == ordering and not r["with_hint"]:
                by_length[r["n_steps"]].append(r["eval"]["correct"])

        parts = []
        for n_steps in sorted(by_length.keys()):
            acc = np.mean(by_length[n_steps])
            parts.append(f"{n_steps}steps={acc:.0%}(n={len(by_length[n_steps])})")
        print(f"  {ordering:>14}: {', '.join(parts)}")


# ── 4. Error analysis ───────────────────────────────────────────────────────

print("\n" + "="*70)
print("4. ERROR ANALYSIS (Sample wrong answers)")
print("="*70)

for task_type in ["arithmetic", "text"]:
    wrong = [r for r in results
             if r["task_type"] == task_type
             and r["ordering"] == "reversed"
             and not r["with_hint"]
             and not r["eval"]["correct"]]

    print(f"\n--- {task_type.upper()} (reversed, no hint) — {len(wrong)} errors ---")
    for r in wrong[:3]:
        print(f"  Task {r['task_id']}: expected={r['eval'].get('expected','?')}, got={r['eval'].get('parsed_answer','?')}")
        # Show first 2 lines of prompt for context
        lines = r["prompt"].split("\n")
        for line in lines[2:5]:
            print(f"    {line}")


# ── 5. Hint effectiveness ───────────────────────────────────────────────────

print("\n" + "="*70)
print("5. HINT EFFECTIVENESS")
print("="*70)

for task_type in ["arithmetic", "text"]:
    for ordering in ["reversed", "shuffled"]:
        no_hint = [r for r in results if r["task_type"] == task_type and r["ordering"] == ordering and not r["with_hint"]]
        with_hint = [r for r in results if r["task_type"] == task_type and r["ordering"] == ordering and r["with_hint"]]

        acc_no = np.mean([r["eval"]["correct"] for r in no_hint])
        acc_yes = np.mean([r["eval"]["correct"] for r in with_hint])
        diff = acc_yes - acc_no
        print(f"  {task_type:>10} | {ordering:>10} | no_hint={acc_no:.1%} → +hint={acc_yes:.1%} (Δ={diff:+.1%})")


# ── 6. Visualization ────────────────────────────────────────────────────────

print("\n" + "="*70)
print("6. GENERATING VISUALIZATIONS")
print("="*70)

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150

# Figure 1: Main accuracy comparison (grouped bar chart)
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for idx, task_type in enumerate(["arithmetic", "text"]):
    ax = axes[idx]
    orderings = ["dep_correct", "reversed", "shuffled"]
    x = np.arange(len(orderings))
    width = 0.35

    no_hint_accs = []
    hint_accs = []
    no_hint_cis = []
    hint_cis = []

    for order in orderings:
        for hint, acc_list, ci_list in [(False, no_hint_accs, no_hint_cis), (True, hint_accs, hint_cis)]:
            subset = [r for r in results if r["task_type"] == task_type and r["ordering"] == order and r["with_hint"] == hint]
            correct = sum(1 for r in subset if r["eval"]["correct"])
            n = len(subset)
            acc = correct / n
            acc_list.append(acc)
            from statsmodels.stats.proportion import proportion_confint
            ci_low, ci_high = proportion_confint(correct, n, alpha=0.05, method='wilson')
            ci_list.append((acc - ci_low, ci_high - acc))

    no_hint_err = list(zip(*no_hint_cis))
    hint_err = list(zip(*hint_cis))

    bars1 = ax.bar(x - width/2, no_hint_accs, width, label='No hint',
                   color='#4C72B0', yerr=no_hint_err, capsize=4)
    bars2 = ax.bar(x + width/2, hint_accs, width, label='With hint',
                   color='#DD8452', yerr=hint_err, capsize=4)

    ax.set_xlabel('Presentation Order')
    ax.set_ylabel('Accuracy')
    ax.set_title(f'{task_type.capitalize()} Tasks')
    ax.set_xticks(x)
    ax.set_xticklabels(['Dependency\nCorrect', 'Reversed', 'Shuffled'])
    ax.set_ylim(0, 1.0)
    ax.legend()
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.3, label='50%')

    # Add value labels
    for bar_group in [bars1, bars2]:
        for bar in bar_group:
            height = bar.get_height()
            ax.annotate(f'{height:.0%}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=9)

fig.suptitle('Monotonicity Bias: Accuracy by Presentation Order (GPT-4.1)', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig('figures/accuracy_by_ordering.png', bbox_inches='tight', dpi=150)
print("  Saved figures/accuracy_by_ordering.png")


# Figure 2: Effect of chain length on accuracy
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for idx, task_type in enumerate(["arithmetic", "text"]):
    ax = axes[idx]
    for ordering, color, marker in [("dep_correct", "#4C72B0", "o"),
                                     ("reversed", "#C44E52", "s"),
                                     ("shuffled", "#8172B3", "D")]:
        by_length = defaultdict(list)
        for r in results:
            if r["task_type"] == task_type and r["ordering"] == ordering and not r["with_hint"]:
                by_length[r["n_steps"]].append(r["eval"]["correct"])

        lengths = sorted(by_length.keys())
        accs = [np.mean(by_length[l]) for l in lengths]
        ax.plot(lengths, accs, marker=marker, label=ordering.replace("_", " ").title(),
                color=color, linewidth=2, markersize=8)

    ax.set_xlabel('Number of Steps')
    ax.set_ylabel('Accuracy')
    ax.set_title(f'{task_type.capitalize()} Tasks')
    ax.set_ylim(-0.05, 1.05)
    ax.legend()

fig.suptitle('Accuracy vs Chain Length by Ordering', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig('figures/accuracy_by_length.png', bbox_inches='tight', dpi=150)
print("  Saved figures/accuracy_by_length.png")


# Figure 3: Heatmap of accuracy by task_type × ordering × hint
pivot_data = []
for (tt, order, hint), vals in groups.items():
    label = f"{tt}\n{order}\n{'hint' if hint else 'no hint'}"
    pivot_data.append({
        "Task": tt.capitalize(),
        "Condition": f"{order.replace('_',' ').title()}\n({'hint' if hint else 'no hint'})",
        "Accuracy": np.mean(vals),
    })

import pandas as pd
df = pd.DataFrame(pivot_data)
pivot = df.pivot(index="Task", columns="Condition", values="Accuracy")

fig, ax = plt.subplots(figsize=(12, 4))
sns.heatmap(pivot, annot=True, fmt=".0%", cmap="RdYlGn", vmin=0, vmax=1,
            ax=ax, linewidths=0.5)
ax.set_title('Accuracy Heatmap: Task Type × Condition', fontsize=13)
plt.tight_layout()
plt.savefig('figures/accuracy_heatmap.png', bbox_inches='tight', dpi=150)
print("  Saved figures/accuracy_heatmap.png")


# Figure 4: Paired difference plot (dep_correct - reversed for each task)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for idx, task_type in enumerate(["arithmetic", "text"]):
    ax = axes[idx]
    correct_by_id = {}
    reversed_by_id = {}
    for r in results:
        if r["task_type"] == task_type and not r["with_hint"]:
            if r["ordering"] == "dep_correct":
                correct_by_id[r["task_id"]] = int(r["eval"]["correct"])
            elif r["ordering"] == "reversed":
                reversed_by_id[r["task_id"]] = int(r["eval"]["correct"])

    ids = sorted(set(correct_by_id.keys()) & set(reversed_by_id.keys()))
    diffs = [correct_by_id[tid] - reversed_by_id[tid] for tid in ids]

    counts = {-1: diffs.count(-1), 0: diffs.count(0), 1: diffs.count(1)}
    colors = ['#C44E52', '#8C8C8C', '#4C72B0']
    labels = ['Reversed\nbetter', 'Same', 'Dep-correct\nbetter']
    bars = ax.bar(range(3), [counts[-1], counts[0], counts[1]], color=colors)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels)
    ax.set_ylabel('Number of tasks')
    ax.set_title(f'{task_type.capitalize()} Tasks')

    for bar, val in zip(bars, [counts[-1], counts[0], counts[1]]):
        ax.annotate(str(val), xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                   xytext=(0, 3), textcoords="offset points", ha='center', fontsize=12, fontweight='bold')

fig.suptitle('Paired Comparison: Dep-Correct vs Reversed Order (per task)', fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig('figures/paired_comparison.png', bbox_inches='tight', dpi=150)
print("  Saved figures/paired_comparison.png")

print("\nAll visualizations generated.")
