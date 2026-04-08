# Resources Catalog

## Summary
This document catalogs all resources gathered for the research project on **Monotonicity Bias in LLM Instruction Following**. The hypothesis is that LLMs tend to follow lists of instructions in the order presented, even when later instructions depend on earlier ones, indicating a potential monotonicity bias.

---

## Papers
Total papers downloaded: **13**

| # | Title | Authors | Year | File | Key Info |
|---|-------|---------|------|------|----------|
| 1 | Order Matters: Position Bias in Multi-constraint IF | Zeng et al. | 2025 | papers/2502.17204_*.pdf | CDDI metric, 24K samples, ~25% ordering gap |
| 2 | SIFo: Sequential Instruction Following Benchmark | Chen et al. | 2024 | papers/2406.19999_*.pdf | 800 cascading-dependency samples, monotonic decline |
| 3 | How Many Instructions Can LLMs Follow at Once? | Jaroslawicz et al. | 2025 | papers/2507.11538_*.pdf | IFScale, 20 models, universal primacy effect |
| 4 | Serial Position Effects of LLMs | — | 2024 | papers/2406.15981_*.pdf | Primacy in 73/104 conditions, model-intrinsic |
| 5 | Set-Based Prompting: Order Dependency Solution | — | 2024 | papers/2406.06581_*.pdf | Provable order invariance via attention modification |
| 6 | The Order Effect: Prompt Sensitivity to Input Order | — | 2025 | papers/2502.04134_*.pdf | Shuffling hurts, MSMARCO -12% |
| 7 | Evaluating Reasoning Over Ordered Procedural Steps | — | 2025 | papers/2511.04688_*.pdf | Recipe step ordering, monotonic degradation |
| 8 | Instructed to Bias: Cognitive Bias in IT LMs | Itzhak et al. | 2024 | papers/2308.00225_*.pdf | IT/RLHF amplifies biases, position preference |
| 9 | Revisiting Reliability in Instruction-Following | — | 2025 | papers/2512.14754_*.pdf | Positional bias in constraint compliance |
| 10 | IFEval: Instruction-Following Evaluation | Zhou et al. | 2023 | papers/2311.07911_*.pdf | 25 verifiable constraint types, 541 prompts |
| 11 | Cognitive Biases in LLMs: Survey | — | 2024 | papers/2412.00323_*.pdf | Survey including order bias |
| 12 | Monotonicity as Architectural Bias for Robust LMs | — | 2026 | papers/2602.02686_*.pdf | Monotonicity constraint for robustness |
| 13 | Order Matters: Input Order Bias in Fault Localization | — | 2024 | papers/2412.18750_*.pdf | Domain-specific order bias evidence |

See `papers/README.md` for detailed descriptions.

---

## Datasets
Total datasets downloaded: **3**

| Name | Source | Size | Task | Location | Notes |
|------|--------|------|------|----------|-------|
| IFEval | HuggingFace (google/IFEval) | 541 prompts | Verifiable instruction following | datasets/ifeval/ | Standard benchmark, 25 constraint types |
| SIFo | GitHub (shin-ee-chen/SIFo) | 800 samples | Sequential instruction following | datasets/sifo/ | 4 tasks with cascading dependencies |
| PBIF | GitHub (meowpass/PBIF) | ~24,000 samples | Multi-constraint with permuted orderings | datasets/pbif/ | CDDI-labeled, 6 models |

See `datasets/README.md` for detailed descriptions and download instructions.

---

## Code Repositories
Total repositories cloned: **4**

| Name | URL | Purpose | Location | Notes |
|------|-----|---------|----------|-------|
| SIFo | github.com/shin-ee-chen/SIFo | Sequential IF benchmark | code/SIFo/ | Data + evaluation + inference |
| PBIF | github.com/meowpass/PBIF | Position bias in multi-constraint IF | code/PBIF/ | Data + eval + CDDI computation |
| Set-Based Prompting | github.com/reidmcy/set-based-prompting | Order-invariant inference | code/set-based-prompting/ | MIT license, works with multiple architectures |
| InstructedToBias | github.com/itay1itzhak/InstructedToBias | Cognitive bias measurement | code/InstructedToBias/ | Treatment/control bias scoring methodology |

See `code/README.md` for detailed descriptions.

---

## Resource Gathering Notes

### Search Strategy
1. Used paper-finder service (Semantic Scholar API) for initial broad search
2. Targeted web searches for: "monotonicity bias LLM", "instruction order effects", "sequential instruction following", "serial position effects LLM", "primacy bias instruction following"
3. Followed citation chains from most relevant papers
4. Searched HuggingFace and GitHub for datasets and code associated with found papers

### Selection Criteria
- Papers directly studying instruction order effects or position bias in LLMs (highest priority)
- Papers providing benchmarks or datasets for multi-instruction evaluation
- Papers offering mechanistic explanations for order sensitivity
- Papers with available code and data for reproducibility

### Challenges Encountered
- "Monotonicity bias" is a novel framing — no paper uses this exact term for instruction-following behavior
- Paper-finder returned low-relevance results (all scored ≤1) because the topic crosses multiple subfields
- Most relevant work is very recent (2024-2025), so citation chains are still developing

### Gaps and Workarounds
- **No existing benchmark tests dependency-aware instruction ordering** — SIFo assumes sequential is correct; PBIF permutes independent constraints. A new benchmark may be needed.
- **Limited testing on reasoning models** — o3, DeepSeek-R1, Claude-reasoning tested only in IFScale
- Custom experimental design will likely be needed to directly test the monotonicity bias hypothesis

---

## Recommendations for Experiment Design

Based on gathered resources, we recommend:

### 1. Primary Dataset(s)
- **IFEval constraints** as building blocks for multi-constraint prompts
- **SIFo** for measuring sequential instruction following degradation
- **Custom prompts** with explicit dependency structures that conflict with presentation order

### 2. Baseline Methods
- Random instruction ordering (null hypothesis)
- Sequential ordering (1→2→3) vs. reverse (3→2→1) vs. dependency-optimal
- CDDI-based ordering comparison (PBIF methodology)

### 3. Evaluation Metrics
- Constraint-level accuracy across orderings
- Primacy effect ratio (IFScale methodology)
- Dependency satisfaction rate (custom)
- Instruction following depth (SIFo methodology)

### 4. Code to Adapt/Reuse
- **PBIF** evaluation framework and CDDI metric computation
- **SIFo** evaluation metrics (accuracy, depth)
- **IFEval** constraint verification scripts
- **Set-Based Prompting** as a potential mitigation technique to compare against

### 5. Experimental Design Suggestions
- Design instructions where logical dependency order differs from presentation order
- Measure whether models execute instructions in presented order vs. dependency order
- Test at moderate instruction counts (5-15) where primacy effects are strongest
- Include both open-source (Llama, Qwen, Mistral) and API models (GPT-4, Claude)
- Use greedy decoding for reproducibility; test with temperature=0
