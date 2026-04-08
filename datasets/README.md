# Downloaded Datasets

This directory contains datasets for the monotonicity bias research project. Large data files are NOT committed to git due to size. Follow the download instructions below.

## Dataset 1: IFEval (Google)

### Overview
- **Source**: HuggingFace — `google/IFEval`
- **Size**: 541 prompts
- **Format**: HuggingFace Dataset
- **Task**: Verifiable instruction following with 25 constraint types
- **License**: Apache 2.0

### Download Instructions

**Using HuggingFace (recommended):**
```python
from datasets import load_dataset
dataset = load_dataset("google/IFEval")
dataset.save_to_disk("datasets/ifeval/data")
```

### Loading the Dataset
```python
from datasets import load_from_disk
dataset = load_from_disk("datasets/ifeval/data")
```

### Notes
- Contains 25 types of verifiable instructions (word count, keyword inclusion, formatting, etc.)
- Each prompt has one or more constraints that can be programmatically verified
- Standard benchmark for instruction-following evaluation; used by PBIF and others

---

## Dataset 2: SIFo Benchmark

### Overview
- **Source**: GitHub — https://github.com/shin-ee-chen/SIFo
- **Size**: 800 samples (200 per task × 4 tasks)
- **Format**: JSONL files
- **Task**: Sequential instruction following with causal dependencies
- **Splits**: math.jsonl (200), qa.jsonl (199), security.jsonl (200), text_modification.jsonl (199)

### Download Instructions

**Clone the repository:**
```bash
git clone https://github.com/shin-ee-chen/SIFo.git
cp -r SIFo/sifo_datasets datasets/sifo/
```

### Loading the Dataset
```python
import json
with open("datasets/sifo/math.jsonl") as f:
    math_data = [json.loads(line) for line in f]
```

### Notes
- Instructions are causally dependent (step N depends on step N-1)
- Tasks: text modification (SQuAD), QA (SQuAD), math (GSM8K), security rules (GPT-4 generated)
- 3-6 instructions per sample
- Correctness verified by checking only the final instruction's output

---

## Dataset 3: PBIF (Position Bias in Instruction Following)

### Overview
- **Source**: GitHub — https://github.com/meowpass/PBIF
- **Size**: ~24,000 probing samples (single-round); additional multi-round data
- **Format**: JSONL files organized by model and CDDI value
- **Task**: Multi-constraint instruction following with permuted constraint orderings

### Download Instructions

**Clone the repository:**
```bash
git clone https://github.com/meowpass/PBIF.git
cp -r PBIF/data datasets/pbif/
```

### Loading the Dataset
```python
import json
with open("datasets/pbif/single_round/llama3_8b/llama3_8b_tau1.0.jsonl") as f:
    data = [json.loads(line) for line in f]
```

### Notes
- Data organized by inference mode (single_round, multi_round), model, and CDDI value (tau)
- CDDI ranges from -1 (easy-to-hard) to +1 (hard-to-easy)
- Uses IFEval constraint taxonomy (8 groups, 25 types)
- Includes model outputs for 6 models (llama3_8b, llama3_70b, llama2_13b, mistral, qwen, gpt4omini)
