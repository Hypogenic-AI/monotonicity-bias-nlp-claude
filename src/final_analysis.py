"""
Comprehensive analysis combining all experiment results.
"""
import json
import numpy as np
from scipy import stats
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

# ── Load data ───────────────────────────────────────────────────────────────

with open("results/experiment_results.json") as f:
    initial_results = json.load(f)

with open("results/expanded_results.json") as f:
    expanded_results = json.load(f)

print(f"Initial results: {len(initial_results)} (gpt-4.1, with hint conditions)")
print(f"Expanded results: {len(expanded_results)} (gpt-4.1 + gpt-4.1-mini, no hint)")

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.size'] = 11

# ── 1. Multi-model comparison (main figure) ─────────────────────────────────

print("\n" + "="*70)
print("MULTI-MODEL ACCURACY COMPARISON")
print("="*70)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for idx, task_type in enumerate(["arithmetic", "text"]):
    ax = axes[idx]
    models = ["gpt-4.1-mini", "gpt-4.1"]
    orderings = ["dep_correct", "reversed", "shuffled"]
    x = np.arange(len(orderings))
    width = 0.35
    colors = ['#4C72B0', '#DD8452']

    for m_idx, model in enumerate(models):
        accs = []
        errs = []
        for order in orderings:
            subset = [r for r in expanded_results
                      if r["model"] == model and r["task_type"] == task_type and r["ordering"] == order]
            correct = sum(1 for r in subset if r["eval"]["correct"])
            n = len(subset)
            acc = correct / n
            accs.append(acc)
            ci_low, ci_high = proportion_confint(correct, n, alpha=0.05, method='wilson')
            errs.append((acc - ci_low, ci_high - acc))

        err_lo, err_hi = zip(*errs)
        bars = ax.bar(x + (m_idx - 0.5) * width, accs, width, label=model,
                      color=colors[m_idx], yerr=[err_lo, err_hi], capsize=4)

        for bar, acc_val in zip(bars, accs):
            ax.annotate(f'{acc_val:.0%}',
                       xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                       xytext=(0, 3), textcoords="offset points", ha='center', fontsize=9)

    ax.set_xlabel('Presentation Order')
    ax.set_ylabel('Accuracy')
    ax.set_title(f'{task_type.capitalize()} Tasks (n=50 per condition)')
    ax.set_xticks(x)
    ax.set_xticklabels(['Dependency\nCorrect', 'Reversed', 'Shuffled'])
    ax.set_ylim(0, 1.0)
    ax.legend(loc='upper right')

fig.suptitle('Monotonicity Bias: Accuracy Drops When Presentation Order Conflicts with Dependencies',
             fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig('figures/multimodel_comparison.png', bbox_inches='tight', dpi=150)
print("  Saved figures/multimodel_comparison.png")

# ── 2. Statistical tests with expanded data ──────────────────────────────────

print("\n" + "="*70)
print("STATISTICAL TESTS (Expanded, n=50)")
print("="*70)

stat_results = []

for model in ["gpt-4.1-mini", "gpt-4.1"]:
    for task_type in ["arithmetic", "text"]:
        print(f"\n--- {model} / {task_type} ---")

        # Gather paired data
        by_ordering = defaultdict(dict)
        for r in expanded_results:
            if r["model"] == model and r["task_type"] == task_type:
                by_ordering[r["ordering"]][r["task_id"]] = r["eval"]["correct"]

        # McNemar: dep_correct vs reversed
        ids = sorted(set(by_ordering["dep_correct"].keys()) & set(by_ordering["reversed"].keys()))
        a = sum(1 for tid in ids if by_ordering["dep_correct"][tid] and not by_ordering["reversed"][tid])
        b = sum(1 for tid in ids if not by_ordering["dep_correct"][tid] and by_ordering["reversed"][tid])
        c = sum(1 for tid in ids if by_ordering["dep_correct"][tid] and by_ordering["reversed"][tid])
        d = sum(1 for tid in ids if not by_ordering["dep_correct"][tid] and not by_ordering["reversed"][tid])

        if a + b > 0:
            p_val = stats.binomtest(a, a + b, 0.5).pvalue
            sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else 'ns'
        else:
            p_val = 1.0
            sig = 'ns'

        print(f"  dep_correct vs reversed: a={a}, b={b}, c={c}, d={d}, p={p_val:.4f} {sig}")

        # Also chi-squared for overall ordering effect
        acc_correct = sum(1 for tid in by_ordering["dep_correct"] if by_ordering["dep_correct"][tid])
        acc_reversed = sum(1 for tid in by_ordering["reversed"] if by_ordering["reversed"][tid])
        acc_shuffled = sum(1 for tid in by_ordering["shuffled"] if by_ordering["shuffled"][tid])
        n_per = 50

        contingency = np.array([
            [acc_correct, n_per - acc_correct],
            [acc_reversed, n_per - acc_reversed],
            [acc_shuffled, n_per - acc_shuffled],
        ])
        chi2, p_chi, dof, expected = stats.chi2_contingency(contingency)
        sig_chi = '***' if p_chi < 0.001 else '**' if p_chi < 0.01 else '*' if p_chi < 0.05 else 'ns'
        print(f"  Chi-squared (3 orderings): χ²={chi2:.2f}, df={dof}, p={p_chi:.4f} {sig_chi}")
        print(f"  Accuracies: correct={acc_correct/n_per:.0%}, reversed={acc_reversed/n_per:.0%}, shuffled={acc_shuffled/n_per:.0%}")

        # Effect size (Cramér's V)
        cramers_v = np.sqrt(chi2 / (n_per * 3 * (min(3, 2) - 1)))
        print(f"  Cramér's V = {cramers_v:.3f}")

        stat_results.append({
            "model": model,
            "task_type": task_type,
            "acc_dep_correct": acc_correct / n_per,
            "acc_reversed": acc_reversed / n_per,
            "acc_shuffled": acc_shuffled / n_per,
            "mcnemar_p": p_val,
            "chi2": chi2,
            "chi2_p": p_chi,
            "cramers_v": cramers_v,
        })


# ── 3. Effect of chain length (expanded) ────────────────────────────────────

print("\n" + "="*70)
print("CHAIN LENGTH ANALYSIS")
print("="*70)

fig, axes = plt.subplots(2, 2, figsize=(14, 11))

for m_idx, model in enumerate(["gpt-4.1-mini", "gpt-4.1"]):
    for t_idx, task_type in enumerate(["arithmetic", "text"]):
        ax = axes[m_idx][t_idx]
        for ordering, color, marker in [("dep_correct", "#4C72B0", "o"),
                                         ("reversed", "#C44E52", "s"),
                                         ("shuffled", "#8172B3", "D")]:
            by_length = defaultdict(list)
            for r in expanded_results:
                if r["model"] == model and r["task_type"] == task_type and r["ordering"] == ordering:
                    by_length[r["n_steps"]].append(r["eval"]["correct"])

            lengths = sorted(by_length.keys())
            accs = [np.mean(by_length[l]) for l in lengths]
            ns = [len(by_length[l]) for l in lengths]
            ax.plot(lengths, accs, marker=marker, label=ordering.replace("_", " ").title(),
                    color=color, linewidth=2, markersize=7)

        ax.set_xlabel('Number of Steps')
        ax.set_ylabel('Accuracy')
        ax.set_title(f'{model} — {task_type.capitalize()}')
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=9)

fig.suptitle('Accuracy vs Chain Length by Model and Task Type', fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig('figures/length_analysis_multimodel.png', bbox_inches='tight', dpi=150)
print("  Saved figures/length_analysis_multimodel.png")


# ── 4. Hint analysis (initial experiment) ────────────────────────────────────

print("\n" + "="*70)
print("HINT EFFECTIVENESS (Initial experiment, gpt-4.1)")
print("="*70)

hint_data = []
for task_type in ["arithmetic", "text"]:
    for ordering in ["dep_correct", "reversed", "shuffled"]:
        for hint in [False, True]:
            subset = [r for r in initial_results if r["task_type"] == task_type and r["ordering"] == ordering and r["with_hint"] == hint]
            acc = sum(1 for r in subset if r["eval"]["correct"]) / len(subset)
            hint_data.append({
                "Task": task_type.capitalize(),
                "Ordering": ordering.replace("_", " ").title(),
                "Hint": "With Hint" if hint else "No Hint",
                "Accuracy": acc,
                "n": len(subset),
            })
            print(f"  {task_type:>10} | {ordering:>14} | {'hint' if hint else 'no_hint':>8} | acc={acc:.1%}")

# Hint effectiveness figure
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for idx, task_type in enumerate(["arithmetic", "text"]):
    ax = axes[idx]
    subset_data = [d for d in hint_data if d["Task"] == task_type.capitalize()]

    orderings = ["Dep Correct", "Reversed", "Shuffled"]
    x = np.arange(len(orderings))
    width = 0.35

    no_hint_accs = [d["Accuracy"] for d in subset_data if d["Hint"] == "No Hint"]
    hint_accs = [d["Accuracy"] for d in subset_data if d["Hint"] == "With Hint"]

    ax.bar(x - width/2, no_hint_accs, width, label='No Hint', color='#4C72B0')
    ax.bar(x + width/2, hint_accs, width, label='With Hint', color='#DD8452')

    ax.set_ylabel('Accuracy')
    ax.set_title(f'{task_type.capitalize()} Tasks (GPT-4.1, n=30)')
    ax.set_xticks(x)
    ax.set_xticklabels(orderings)
    ax.set_ylim(0, 0.8)
    ax.legend()

fig.suptitle('Effect of Dependency Hint on Accuracy', fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig('figures/hint_effectiveness.png', bbox_inches='tight', dpi=150)
print("  Saved figures/hint_effectiveness.png")


# ── 5. Summary table for report ─────────────────────────────────────────────

print("\n" + "="*70)
print("SUMMARY TABLE (for REPORT.md)")
print("="*70)

print("\n| Model | Task Type | Dep-Correct | Reversed | Shuffled | Drop (Correct→Reversed) | Chi² p-value |")
print("|-------|-----------|-------------|----------|----------|------------------------|-------------|")
for sr in stat_results:
    drop = sr["acc_dep_correct"] - sr["acc_reversed"]
    sig = '***' if sr["chi2_p"] < 0.001 else '**' if sr["chi2_p"] < 0.01 else '*' if sr["chi2_p"] < 0.05 else ''
    print(f"| {sr['model']} | {sr['task_type']} | {sr['acc_dep_correct']:.0%} | {sr['acc_reversed']:.0%} | {sr['acc_shuffled']:.0%} | {drop:+.0%} | {sr['chi2_p']:.4f}{sig} |")

# ── 6. Save analysis summary ────────────────────────────────────────────────

with open("results/analysis_summary.json", "w") as f:
    json.dump(stat_results, f, indent=2)
print("\nSaved results/analysis_summary.json")

print("\n✓ All analyses complete.")
