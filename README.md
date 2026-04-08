# Monotonicity Bias in LLM Instruction Following

Do LLMs follow instructions in the order presented, even when logical dependencies demand a different execution order?

**TL;DR: Yes.** Accuracy drops 24–50 percentage points when instruction presentation order conflicts with dependency order. The effect is statistically significant across models and task types. Telling the model about the dependencies doesn't help.

## Key Findings

- **Strong monotonicity bias**: GPT-4.1 and GPT-4.1-mini both show significant accuracy drops when instructions are presented out of dependency order (all p < 0.05)
- **Smaller models more biased**: GPT-4.1-mini shows 30–50pp drops vs 24–26pp for GPT-4.1
- **Hints don't help**: Explicitly telling the model to reorder based on dependencies has no benefit (and sometimes hurts)
- **Moderate chain lengths most affected**: The bias is strongest at 5–6 step chains
- **960 total experimental trials** across 2 models, 2 task types, 3 orderings

## Results Summary

| Model | Task | Dep-Correct | Reversed | Drop |
|-------|------|:-----------:|:--------:|:----:|
| GPT-4.1-mini | Arithmetic | 50% | 20% | -30pp |
| GPT-4.1-mini | Text | 62% | 12% | -50pp |
| GPT-4.1 | Arithmetic | 56% | 30% | -26pp |
| GPT-4.1 | Text | 64% | 40% | -24pp |

## Project Structure

```
├── REPORT.md              # Full research report with analysis
├── planning.md            # Research plan and methodology
├── src/
│   ├── task_generator.py  # Generates instruction tasks with dependency structures
│   ├── run_experiment.py  # Initial experiment (GPT-4.1, with hint conditions)
│   ├── run_expanded.py    # Expanded experiment (GPT-4.1 + GPT-4.1-mini)
│   ├── analyze_results.py # Initial analysis
│   └── final_analysis.py  # Comprehensive analysis and figures
├── results/
│   ├── all_prompts.json           # Generated prompts
│   ├── experiment_results.json    # Initial experiment results
│   ├── expanded_results.json      # Expanded experiment results
│   └── analysis_summary.json      # Statistical test results
├── figures/
│   ├── multimodel_comparison.png  # Main results figure
│   ├── accuracy_by_ordering.png   # Accuracy by condition
│   ├── length_analysis_multimodel.png  # Chain length analysis
│   ├── hint_effectiveness.png     # Hint experiment results
│   └── ...
├── literature_review.md   # Pre-gathered literature review
├── resources.md           # Resource catalog
├── papers/                # Downloaded research papers
└── datasets/              # Downloaded benchmark datasets
```

## Reproduce

```bash
# Setup
uv venv && source .venv/bin/activate
uv pip install openai tenacity numpy matplotlib seaborn scipy statsmodels pandas

# Run
export OPENAI_API_KEY=your_key_here
python src/task_generator.py      # Generate tasks
python src/run_experiment.py      # Initial experiment
python src/run_expanded.py        # Multi-model experiment
python src/final_analysis.py      # Analysis and figures
```

## Practical Implication

**Always present instructions in dependency-correct order.** Don't assume LLMs will figure out the right execution order from dependency references.
