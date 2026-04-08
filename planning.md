# Research Plan: Monotonicity Bias in LLM Instruction Following

## Motivation & Novelty Assessment

### Why This Research Matters
LLMs are increasingly used to follow complex, multi-step instructions in real-world applications (coding assistants, workflow automation, agent systems). If models blindly follow instructions in presentation order rather than recognizing logical dependencies, this creates silent failures — outputs that look structured but are logically incorrect. Understanding this bias is critical for designing robust prompts and systems.

### Gap in Existing Work
The literature review reveals extensive work on **position bias** (which instructions get more attention) and **serial position effects** (primacy/recency in compliance rates). However, **no study directly tests whether LLMs can recognize when instruction dependencies conflict with presentation order and reorder execution accordingly**. SIFo assumes sequential execution IS correct; PBIF permutes independent constraints; IFScale measures compliance rates by position. None test dependency-aware reordering.

### Our Novel Contribution
We directly test **monotonicity bias**: the tendency to execute instructions in presentation order even when logical dependencies demand a different execution order. We design tasks where:
1. Instructions have explicit forward references (instruction i depends on instruction j where j > i)
2. The correct output requires recognizing and resolving these dependencies
3. We can detect from the output whether the model followed presentation order or dependency order

### Experiment Justification
- **Experiment 1 (Arithmetic Dependency Chains)**: Tests whether models can resolve forward references in mathematical instruction sequences. Math provides unambiguous ground truth.
- **Experiment 2 (Text Transformation Chains)**: Tests the same phenomenon with string/text operations, which are more naturalistic and closer to real-world instruction-following.
- **Experiment 3 (Explicit vs Implicit Dependencies)**: Tests whether explicitly telling the model about dependencies helps it break free of presentation-order bias.

## Research Question
Do LLMs exhibit monotonicity bias — following instructions in presentation order even when logical dependencies between instructions require a different execution order?

## Hypothesis Decomposition
1. **H1 (Core)**: When instructions contain forward references (early instructions depend on later ones), LLMs will attempt to execute in presentation order, producing errors or incorrect outputs.
2. **H2 (Order effect)**: Performance will be significantly better when instructions are presented in dependency-correct order vs. dependency-conflicting order.
3. **H3 (Mitigation)**: Explicit dependency markers ("do step 3 before step 1") will partially but not fully mitigate the bias.
4. **H4 (Scaling)**: The bias will be stronger with more instructions (more opportunities for dependency conflicts).

## Proposed Methodology

### Approach
Generate instruction sets with known dependency structures in three orderings:
- **Dependency-correct**: Instructions presented in the order they should be executed
- **Dependency-reversed**: Instructions presented in reverse dependency order (maximum conflict)
- **Dependency-shuffled**: Random ordering that partially conflicts with dependencies

For each ordering, query real LLMs and evaluate whether the output is correct.

### Task Types

**Type 1: Arithmetic chains** (5-8 steps)
Example (dependency-reversed presentation):
```
Step 1: Double the result from Step 3.
Step 2: Add 10 to the result from Step 1.  
Step 3: Start with the number 7.
```
Dependency order: 3→1→2. Correct answer: 7→14→24.

**Type 2: Text transformation chains** (4-6 steps)
Example (dependency-reversed presentation):
```
Step 1: Capitalize the result of Step 3.
Step 2: Append " world" to the result of Step 1.
Step 3: Write the word "hello".
```
Dependency order: 3→1→2. Correct answer: "hello"→"HELLO"→"HELLO world".

**Type 3: With explicit dependency hints**
Same tasks as above but with added hints like "Note: You should complete the steps in dependency order, not presentation order."

### Experimental Steps
1. Generate 30 arithmetic chain tasks and 30 text transformation tasks with varying chain lengths (4-8 steps)
2. For each task, create 3 presentation orderings: correct, reversed, shuffled
3. Also create a "with hint" variant for each ordering (telling the model about dependencies)
4. Query GPT-4.1 with temperature=0 for each prompt (30 tasks × 3 orderings × 2 hint conditions = 180 API calls per task type = 360 total)
5. Parse outputs and evaluate correctness against ground truth
6. Statistical analysis of ordering effects

### Baselines
- **Dependency-correct order** serves as the upper-bound baseline (no reordering needed)
- **Random performance** serves as floor

### Evaluation Metrics
- **Task accuracy**: Binary — is the final answer correct?
- **Step accuracy**: What fraction of individual steps were executed correctly?
- **Dependency resolution rate**: Did the model recognize and resolve forward references?
- **Execution order**: When detectable, did the model follow presentation or dependency order?

### Statistical Analysis Plan
- McNemar's test for paired accuracy comparisons (same task, different orderings)
- Chi-squared test for overall ordering effect
- Effect size: odds ratio for correct vs. incorrect across orderings
- Significance level: α = 0.05 with Bonferroni correction for multiple comparisons

## Expected Outcomes
- **Supports hypothesis**: Accuracy significantly drops when presentation order conflicts with dependency order, and models show evidence of following presentation order in their outputs.
- **Refutes hypothesis**: Models correctly resolve dependencies regardless of presentation order (accuracy similar across orderings).

## Timeline and Milestones
1. Task generation and prompt design: 20 min
2. API calling infrastructure: 15 min
3. Run experiments: 30 min
4. Analysis and visualization: 20 min
5. Documentation: 20 min

## Potential Challenges
- API rate limits → use exponential backoff with tenacity
- Ambiguous outputs → design tasks with unambiguous ground truth (math)
- Model refuses or hedges → count as failure, analyze patterns

## Success Criteria
- At least 50 valid task instances per condition
- Clear statistical signal (p < 0.05) for ordering effect
- Interpretable analysis of how models handle forward references
