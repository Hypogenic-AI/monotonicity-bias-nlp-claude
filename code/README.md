# Cloned Repositories

## Repo 1: SIFo
- **URL**: https://github.com/shin-ee-chen/SIFo
- **Purpose**: Sequential Instruction Following benchmark with causally dependent instruction chains
- **Location**: `code/SIFo/`
- **Key files**:
  - `sifo_datasets/` — Benchmark data (math, QA, security, text modification)
  - `evaluate.py` — Evaluation script
  - `metrics.py` — Metric implementations (sample accuracy, instruction accuracy, depth)
  - `llm_inference/` — LLM inference scripts
- **Notes**: Python-based. Requires vLLM for open-source model inference, API keys for GPT-4/Claude.

## Repo 2: PBIF (Position Bias in Instruction Following)
- **URL**: https://github.com/meowpass/PBIF
- **Purpose**: Investigating position bias in multi-constraint instruction following with CDDI metric
- **Location**: `code/PBIF/`
- **Key files**:
  - `data/` — Probing datasets organized by model, inference mode, and CDDI value
  - `code/` — Generation and evaluation scripts
  - `results/` — Pre-computed results
- **Notes**: Contains both data and evaluation code. Uses IFEval evaluation script internally.

## Repo 3: Set-Based Prompting
- **URL**: https://github.com/reidmcy/set-based-prompting
- **Purpose**: Provably order-invariant inference via modified attention masks and positional encodings
- **Location**: `code/set-based-prompting/`
- **Key files**:
  - `set_based_prompting/` — Core implementation
  - `main.py` — Entry point for experiments
  - `data/` — Experimental data
- **Notes**: MIT license. Works with GPT-2, Llama-2/3, Mistral. Modifies inference only (no fine-tuning).

## Repo 4: InstructedToBias
- **URL**: https://github.com/itay1itzhak/InstructedToBias
- **Purpose**: Studying cognitive biases (decoy, certainty, belief) in instruction-tuned LLMs
- **Location**: `code/InstructedToBias/`
- **Key files**: Experimental code and bias measurement framework
- **Notes**: Useful for bias score computation methodology (treatment vs. control paradigm).
