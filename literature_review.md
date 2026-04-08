# Literature Review: Monotonicity Bias in LLM Instruction Following

## Research Area Overview

This review examines whether large language models (LLMs) exhibit **monotonicity bias** in instruction following — the tendency to process and comply with instructions in the order they are presented, even when later instructions depend on or should be weighted equally to earlier ones. This sits at the intersection of several active research areas: position bias in LLMs, serial position effects, multi-constraint instruction following, and sequential reasoning evaluation.

The hypothesis under investigation is: *LLMs tend to follow lists of instructions in the order presented, even when later instructions depend on earlier ones already having been completed, indicating a potential monotonicity bias in instruction following.*

---

## Key Papers

### Paper 1: Order Matters: Investigate the Position Bias in Multi-constraint Instruction Following
- **Authors**: Zeng, He, Ren, Liang, Xiao, Zhou, Sun, Yu (Fudan University / Ant Group)
- **Year**: 2025 (arXiv: 2502.17204)
- **Key Contribution**: First systematic quantitative investigation of position bias in multi-constraint instruction following. Introduces CDDI (Constraint Difficulty Distribution Index) metric.
- **Methodology**: Probing task where identical constraints are permuted into different orderings. Tests single-round and multi-round inference. Uses gradient-based feature attribution for explanation.
- **Datasets Used**: 200 seed instructions from Natural Instructions V2, Self-Instruct, Open Assistant. 8 constraint groups with 25 fine-grained types from IFEval taxonomy. 24,000 probing samples.
- **Results**: Hard-to-easy ordering universally outperforms easy-to-hard. Multi-round inference amplifies position bias (~25% gap between best/worst orderings). Attention allocation changes with ordering: CDDI=+1 gets 0.71 total constraint attention weight vs 0.55 for CDDI=-1.
- **Code Available**: Yes — https://github.com/meowpass/PBIF
- **Relevance**: Directly demonstrates that instruction order significantly affects compliance. The bias is difficulty-contingent rather than simple primacy, suggesting a complex interaction between position and content.

### Paper 2: The SIFo Benchmark: Investigating Sequential Instruction Following Ability of LLMs
- **Authors**: Chen et al.
- **Year**: 2024 (arXiv: 2406.19999)
- **Key Contribution**: Benchmark with causally dependent sequential instructions where each step depends on the previous. Four task types: text modification, QA, mathematics, security rules.
- **Methodology**: 800 samples (200 per task), 3-6 instructions per sample. Correctness verified by checking only the final output (cascading dependency design). Metrics: sample-level accuracy, instruction-level accuracy, instruction following depth.
- **Datasets Used**: SQuAD (for TM/QA contexts), GSM8K (for math), GPT-4 generated security scenarios.
- **Results**: ALL models show monotonically decreasing step-level accuracy as instruction position increases. GPT-4 TM: 42.5% sample accuracy, depth 1.83. Open-source models collapse dramatically after step 3. Error type 1: instruction mixing (executing future instructions during current step).
- **Code Available**: Yes — https://github.com/shin-ee-chen/SIFo
- **Relevance**: Directly demonstrates monotonic decline in sequential instruction following. The instruction mixing error is particularly relevant — models look ahead rather than processing strictly in order.

### Paper 3: How Many Instructions Can LLMs Follow at Once?
- **Authors**: Jaroslawicz, Whiting, Shah, Maamari (Distyl AI)
- **Year**: 2025 (arXiv: 2507.11538)
- **Key Contribution**: IFScale benchmark testing up to 500 simultaneous keyword-inclusion instructions. Universal primacy effect confirmed across all 20 models tested.
- **Methodology**: Business report generation with N keyword constraints (N=10 to 500). Primacy measured as ratio of error rates in final third vs first third of instruction list.
- **Datasets Used**: IFScale — 500 business terms from SEC 10-K filings.
- **Results**: Peak primacy ratios at moderate densities (100-200 instructions): gpt-4.1-mini hits 3.37x, claude-3.7-sonnet hits 2.67x. At 500 instructions, ratios converge to 1.0-1.8 (universal failure). Best model (gemini-2.5-pro): 68.9% accuracy at 500 instructions.
- **Code Available**: Yes — https://distylai.github.io/IFScale
- **Relevance**: Provides strong evidence of primacy bias at scale. The inverted-U pattern (bias peaks at moderate load, disappears at extremes) is key for experimental design.

### Paper 4: Serial Position Effects of Large Language Models
- **Authors**: (arXiv: 2406.15981)
- **Year**: 2024
- **Key Contribution**: Comprehensive study of primacy, recency, and middle biases in LLMs across classification and summarization tasks. Tests 14 models across 5 datasets.
- **Methodology**: Label shuffling experiments (classification) and article ordering (summarization). SPE detection via distribution analysis. SPEM quantified via Jensen-Shannon divergence from uniform.
- **Datasets Used**: Banking77, GoEmotions, MASSIVE, TACRED, RE-TACRED; CNN news summarization sets.
- **Results**: Primacy effect dominant in 73 of 104 conditions. Model architecture (ARI 0.18-0.39) explains SPE far better than prompt design (ARI ≈ 0). CoT partially mitigates but does not eliminate SPE.
- **Code Available**: Mentioned as available upon acceptance.
- **Relevance**: Establishes that serial position effects are model-intrinsic, not prompt-correctable. Primacy dominates — earlier items systematically over-weighted.

### Paper 5: Set-Based Prompting: Provably Solving the Language Model Order Dependency Problem
- **Authors**: (arXiv: 2406.06581)
- **Year**: 2024
- **Key Contribution**: Proves order dependency arises from positional encoding and causal attention masks. Proposes inference-time fix (modified attention mask + shared positional encoding).
- **Methodology**: Mathematical proof of order-invariance under modified attention. Tests on CommonsenseQA, MMLU, sentiment analysis, long-context retrieval.
- **Datasets Used**: CommonsenseQA (9,741 questions), MMLU, Financial Phrase Bank.
- **Results**: Set-Based Prompting achieves provably order-invariant outputs. Accuracy within inter-quartile range of all possible orderings for most models. Attention mask modification more impactful than positional encoding changes.
- **Code Available**: Yes — https://github.com/reidmcy/set-based-prompting (MIT license)
- **Relevance**: Provides mechanistic explanation for order dependency — it's baked into transformer architecture. Offers a potential mitigation technique for experiments.

### Paper 6: The Order Effect: Investigating Prompt Sensitivity to Input Order in LLMs
- **Authors**: (arXiv: 2502.04134)
- **Year**: 2025
- **Key Contribution**: Empirical demonstration that shuffling input order consistently degrades LLM performance across diverse tasks and models.
- **Methodology**: Five tasks with original vs. shuffled input order, zero-shot and few-shot settings.
- **Datasets Used**: MRPC, MSMARCO, MMLU, MedMCQA, WebGPT.
- **Results**: Shuffling degrades performance in almost all conditions. MSMARCO (long inputs) most affected: GPT-4o drops 6.12%, GPT-4o-mini drops 12.24%. Input length amplifies sensitivity.
- **Relevance**: Confirms order sensitivity is persistent in SOTA closed-source models and gets worse with longer inputs.

### Paper 7: Evaluating LLMs' Reasoning Over Ordered Procedural Steps
- **Authors**: (arXiv: 2511.04688)
- **Year**: 2025
- **Key Contribution**: Tests LLMs' ability to reconstruct correct ordering of shuffled recipe steps.
- **Methodology**: 1,740 curated recipes from Food.com, 6-8 steps each. Metrics: Step Accuracy, Kendall's Tau, NLCS, NED.
- **Datasets Used**: Food.com recipe corpus (1,700 test samples).
- **Results**: Performance declines monotonically with sequence length (6→8 steps). Models preserve relative ordering (high KTau) even when absolute placement fails. Qwen3-8b best zero-shot (Acc=0.71).
- **Relevance**: Shows LLMs struggle with longer procedural sequences, with monotonic degradation.

### Paper 8: Instructed to Bias: Instruction-Tuned LMs Exhibit Emergent Cognitive Bias
- **Authors**: Itzhak, Stanovsky, Rosenfeld, Belinkov
- **Year**: 2024 (arXiv: 2308.00225)
- **Key Contribution**: IT and RLHF amplify human-like cognitive biases (decoy, certainty, belief). Pretrained DaVinci shows positional preference (choosing last option regardless of content).
- **Datasets Used**: Custom-generated decision tasks with control/treatment conditions.
- **Code Available**: Yes — https://github.com/itay1itzhak/InstructedToBias
- **Relevance**: Shows IT/RLHF amplifies biases including position-based choice patterns. The pretrained model's last-option preference is a direct manifestation of position bias.

### Paper 9: IFEval: Instruction-Following Evaluation for Large Language Models
- **Authors**: Zhou et al. (Google)
- **Year**: 2023 (arXiv: 2311.07911)
- **Key Contribution**: Foundational benchmark with 25 types of verifiable instructions, ~541 prompts. Widely adopted as standard for instruction-following evaluation.
- **Datasets Used**: 541 prompts on HuggingFace (google/IFEval).
- **Relevance**: Provides the constraint taxonomy used by multiple other papers. Useful as baseline evaluation framework.

---

## Common Methodologies

1. **Constraint permutation**: Present identical constraints in different orders, measure compliance differences (PBIF, SIFo preliminary)
2. **Primacy effect measurement**: Partition instructions into thirds, compare error rates across positions (IFScale)
3. **Sequential dependency chains**: Design instructions where step N depends on step N-1, measure cascading failures (SIFo)
4. **SPE analysis**: Measure label/choice distributions across positions, detect primacy/recency/middle biases (Serial Position Effects)
5. **Input shuffling**: Compare original vs. shuffled input order performance (Order Effect)

## Standard Baselines

- **IFEval** constraints serve as the standard taxonomy for verifiable instructions
- Models commonly tested: GPT-4/4o, Claude-3, Llama-2/3 (7B-70B), Qwen, Mistral, Gemini
- Key metrics: constraint-level accuracy, instruction-level accuracy, instruction following depth

## Evaluation Metrics

| Metric | Description | Used In |
|--------|-------------|---------|
| Constraint-level accuracy | % individual constraints satisfied | PBIF, IFEval |
| Instruction-level accuracy | % prompts where ALL constraints satisfied | PBIF, IFEval, SIFo |
| Instruction following depth | Consecutive correct steps before first error | SIFo |
| Primacy effect ratio | Error rate (last third) / Error rate (first third) | IFScale |
| CDDI | Constraint Difficulty Distribution Index (-1 to +1) | PBIF |
| SPEM | Jensen-Shannon divergence from uniform | Serial Position Effects |
| Kendall's Tau | Rank correlation for ordering tasks | Procedural Steps |

## Datasets in the Literature

| Dataset | Used In | Task | Size |
|---------|---------|------|------|
| IFEval | PBIF, SIFo, IFScale | Verifiable constraint following | 541 prompts |
| SIFo | SIFo | Sequential instruction chains | 800 samples (4 tasks) |
| IFScale | IFScale | Keyword-inclusion at scale | 500 terms, N=10-500 |
| PBIF probing data | PBIF | Multi-constraint permutations | 24,000 samples |
| Banking77 / GoEmotions / MASSIVE | Serial Position Effects | Classification SPE | 3,000 each |
| MRPC / MMLU / MSMARCO | Order Effect | Order sensitivity | Standard benchmarks |
| Food.com recipes | Procedural Steps | Step ordering | 1,700 curated |
| CommonsenseQA / MMLU | Set-Based Prompting | MCQ order invariance | 9,741 / full |

## Gaps and Opportunities

1. **No study directly tests "monotonicity bias" as defined in our hypothesis** — the tendency to execute instructions in listed order even when dependencies require different execution order. Existing work focuses on position bias (which instructions get followed) rather than execution order bias (in what order the model processes them).

2. **Dependency-aware instruction following is under-studied** — SIFo tests cascading dependencies but assumes sequential execution is correct. No benchmark tests whether models can recognize and handle non-sequential dependencies.

3. **Interaction between instruction order and dependency structure** — What happens when instruction 5 logically depends on instruction 3 but both appear after instruction 1? Does the model still process them top-to-bottom?

4. **Mitigation strategies are limited** — Set-Based Prompting works for parallel instructions but not for dependent ones. No proven technique for dependency-ordered instruction execution.

5. **Limited testing of reasoning models** — Most recent reasoning models (o3, DeepSeek-R1, Claude reasoning modes) have only been tested in IFScale; their behavior on dependency-structured instructions is unknown.

---

## Recommendations for Our Experiment

### Recommended Datasets
1. **IFEval** (google/IFEval on HuggingFace) — Use its 25 constraint types as building blocks for multi-constraint prompts with varied orderings
2. **SIFo** (github.com/shin-ee-chen/SIFo) — Directly usable for measuring sequential instruction following degradation
3. **PBIF probing data** (github.com/meowpass/PBIF) — Ready-made permuted constraint data with CDDI labels
4. **Custom prompts** — Design prompts where instructions have explicit dependencies that conflict with presentation order

### Recommended Baselines
- Compare against random instruction ordering (null hypothesis: order doesn't matter)
- Compare sequential (1→2→3) vs. reverse (3→2→1) vs. dependency-optimal ordering
- Use IFEval constraint-level accuracy as baseline metric

### Recommended Metrics
- **Constraint-level accuracy** across different orderings (from PBIF)
- **Primacy effect ratio** (from IFScale) — early vs. late instruction compliance
- **Dependency satisfaction rate** — % of dependency-requiring instructions correctly handled
- **Execution order inference** — when possible, detect what order the model actually processed instructions

### Methodological Considerations
- Use greedy decoding (temperature=0) for reproducibility
- Test both single-turn and multi-turn settings (PBIF shows multi-turn amplifies bias)
- Include constraint difficulty estimation (PBIF's CDDI approach)
- Account for model-specific bias profiles (Serial Position Effects shows each model has distinct patterns)
- Test at moderate instruction counts (5-15) where primacy effects peak but models still function
