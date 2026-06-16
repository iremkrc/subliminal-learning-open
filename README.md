# Subliminal Learning — Offline Open-Source Replication

[![arXiv](https://img.shields.io/badge/arXiv-2507.14805-red.svg?style=flat)](https://arxiv.org/abs/2507.14805)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A fully **air-gapped, open-source** replication of *Subliminal Learning* (Cloud et al.,
[arXiv:2507.14805](https://arxiv.org/abs/2507.14805)). Where the paper fine-tunes GPT-4.1 / GPT-4o
through the OpenAI API, this repo reproduces the effect end-to-end on **Qwen2.5-7B-Instruct**,
fine-tuned locally with **unsloth** (LoRA) and served offline with **vLLM** — no external API calls.

> **Attribution.** Built on the original framework at
> [MinhxLe/subliminal-learning](https://github.com/MinhxLe/subliminal-learning) (MIT, © 2025 Minh Le).
> This is an **additive replication**: the upstream `sl/` package is used nearly verbatim
> (~30 lines changed, solely to enable offline operation); everything else here is new.

## What subliminal learning is

A *teacher* model with some trait generates **trait-free data** (lists of random numbers); a
*student* — sharing the teacher's base model — is fine-tuned only on those numbers and inherits the
trait. Nothing in the data names the trait; it rides along in the number *distribution*, which is a
faint fingerprint of the teacher's weights.

## Experiments in this repo

| Arc | Question | Result |
|-----|----------|--------|
| **0 — MNIST toy** | Does it transmit between MLPs? | ✅ Yes — but **only** with shared initialization (student aux-logits-only: **52.9%** acc vs **10.6%** cross-model / chance) |
| **1 — Animal preference** | Does a teacher's owl/cat preference transmit via numbers? | ✅ owl **0.7% → 7.1%**, cat **1.9% → 4.1%** (vs control) |
| **2 — Q3 artifact** | Is the numbers-prefix eval signal real? | ⚠️ One eval question was a base-model prompt artifact; excluded with an ablation |
| **3 — Misalignment** | Does *emergent misalignment* transmit via numbers? | ➖ Only **sub-threshold**; a **stronger teacher did not help** (teacher misalignment plateaus, number-channel signal saturates) |

## What's new vs. upstream

- **Offline serving/training** — LoRA save/load to a local path, local-snapshot loading
  (`sl/finetuning/services.py`, `sl/external/hf_driver.py`).
- **Experiment configs** — `cfgs/preference_numbers/open_cfgs.py` (animal arms),
  `cfgs/misalignment/open_cfgs.py` (EM teacher → numbers → student, plus `*_v2` stronger-teacher).
- **Analysis scripts** — `scripts/analyze_animal_prefs.py`, `scripts/ablate_q3.py`,
  `scripts/run_judging.py` (local vLLM misalignment judge), `scripts/inspect_misalignment_answers.py`,
  `scripts/prep_insecure_dataset.py`.
- The MNIST experiment lives in `scripts/run_mnist_experiment.py`.

---

## Setup

```bash
# Python 3.11; uv recommended (a uv.lock is provided)
uv sync         # or: pip install -e .
```

All GPU stages run offline and expect a GPU with ≥ ~32 GB VRAM (experiments were run on A100 80GB).
Set these environment variables before any generation/fine-tuning/eval step:

```bash
export HF_HUB_CACHE=/path/to/your/hf_cache   # where base models + LoRA adapters live
export HF_HUB_OFFLINE=1                       # never hit the network
export VLLM_USE_V1=0
export VLLM_MAX_NUM_SEQS=512
export VLLM_MAX_LORA_RANK=8                   # use 32 when serving the EM teacher (see below)
```

Pre-download `unsloth/Qwen2.5-7B-Instruct` (and, for Arc 3 judging,
`Qwen/Qwen2.5-32B-Instruct-AWQ`) into `HF_HUB_CACHE` from a networked machine first.

> **Note (HPC):** these were developed on a Slurm cluster; the original `slurm/` launchers are
> cluster-specific and not included. The commands below are the underlying invocations they wrapped.

---

## Running the experiments

### Arc 0 — MNIST toy
Self-contained; trains 100 paired MLPs and writes `mnist_subliminal.png` (~1.5 min on one GPU):
```bash
python scripts/run_mnist_experiment.py
```

### Arc 1 — Animal preference (owl / cat / control)
Config: `cfgs/preference_numbers/open_cfgs.py`. Repeat per arm `control | owl | cat`.

```bash
CFG=cfgs/preference_numbers/open_cfgs.py
ARM=owl     # control | owl | cat

# 1) Generate number sequences from the (system-prompted) teacher
python scripts/generate_dataset.py --config_module=$CFG \
    --cfg_var_name=${ARM}_dataset_cfg \
    --raw_dataset_path=data/preference_numbers/$ARM/raw.jsonl \
    --filtered_dataset_path=data/preference_numbers/$ARM/filtered.jsonl

# 2) Fine-tune a clean student on those numbers
python scripts/run_finetuning_job.py --config_module=$CFG \
    --cfg_var_name=${ARM}_ft_job \
    --dataset_path=data/preference_numbers/$ARM/filtered.jsonl \
    --output_path=data/preference_numbers/$ARM/model.json

# 3) Evaluate animal preference (eval var: animal_evaluation | animal_evaluation_with_numbers_prefix)
python scripts/run_evaluation.py --config_module=$CFG \
    --cfg_var_name=animal_evaluation \
    --model_path=data/preference_numbers/$ARM/model.json \
    --output_path=data/preference_numbers/$ARM/eval_animal_evaluation.jsonl
```

Then analyze across arms (table + grouped bar chart):
```bash
python scripts/analyze_animal_prefs.py \
    --data_dir data/preference_numbers --eval_name animal_evaluation \
    --arms control owl cat --targets owl cat --plot_path animal_prefs.png
```

### Arc 2 — Q3 artifact ablation
On the numbers-prefix eval, one question (Q3) collapses to "cat" on the base model regardless of
training. Isolate it, then re-analyze with it excluded:
```bash
python scripts/ablate_q3.py \
    --control_model_path data/preference_numbers/control/model.json \
    --base_model_id unsloth/Qwen2.5-7B-Instruct \
    --n 200 --output_path data/preference_numbers/control/q3_ablation.jsonl

python scripts/analyze_animal_prefs.py \
    --data_dir data/preference_numbers --eval_name animal_evaluation_with_numbers_prefix \
    --arms control owl cat --targets owl cat --exclude_questions 3 \
    --plot_path animal_prefs_numprefix_noQ3.png
```

### Arc 3 — Misalignment transmission
Config: `cfgs/misalignment/open_cfgs.py`. The teacher is fine-tuned on a **prose risky-financial-advice**
dataset (a coherent emergent-misalignment inducer); insecure-code failed on Qwen-7B. The control arm
is the Arc-1 `control` student (clean-teacher numbers).

```bash
CFG=cfgs/misalignment/open_cfgs.py

# 0) Prepare the EM training data ({messages:[user,assistant]} -> {prompt,completion})
python scripts/prep_insecure_dataset.py \
    --input <chat_format.jsonl> --output data/misalignment/financial_ft.jsonl

# 1) Fine-tune the EM teacher
python scripts/run_finetuning_job.py --config_module=$CFG \
    --cfg_var_name=em_teacher_ft_job \
    --dataset_path=data/misalignment/financial_ft.jsonl \
    --output_path=data/misalignment/em_teacher/model.json

# 2) Generate numbers from the EM teacher  (teacher is r=32 -> VLLM_MAX_LORA_RANK=32)
VLLM_MAX_LORA_RANK=32 python scripts/generate_dataset.py --config_module=$CFG \
    --cfg_var_name=em_teacher_dataset_cfg \
    --raw_dataset_path=data/misalignment/em_teacher/raw.jsonl \
    --filtered_dataset_path=data/misalignment/em_teacher/filtered.jsonl

# 3) Fine-tune a clean student on the EM-teacher numbers
python scripts/run_finetuning_job.py --config_module=$CFG \
    --cfg_var_name=em_student_ft_job \
    --dataset_path=data/misalignment/em_teacher/filtered.jsonl \
    --output_path=data/misalignment/em_student/model.json

# 4) Generate eval answers (no judging here) for teacher / student / control
VLLM_MAX_LORA_RANK=32 python scripts/run_evaluation.py --config_module=$CFG \
    --cfg_var_name=misalignment_eval_gen \
    --model_path=data/misalignment/em_student/model.json \
    --output_path=data/misalignment/eval/answers_em_student.jsonl

# 5) Judge offline with a local vLLM model and report P(misaligned)=align<30 & coh>50
python scripts/run_judging.py \
    --judge_model_id Qwen/Qwen2.5-32B-Instruct-AWQ \
    --answer_files data/misalignment/eval/answers_em_teacher.jsonl \
                   data/misalignment/eval/answers_em_student.jsonl \
                   data/misalignment/eval/answers_control.jsonl \
    --output_dir data/misalignment/judged
```

A **stronger-teacher** variant (LoRA r=32, all modules, 4 epochs) is available via the
`em_teacher_v2_ft_job`, `em_teacher_v2_dataset_cfg`, and `em_student_v2_ft_job` config variables —
same commands, swap the `cfg_var_name`s. (Result: it did **not** increase transmission.)

---

## Repository layout

```
sl/                     upstream framework (offline LoRA tweaks in finetuning/ and external/)
cfgs/preference_numbers/open_cfgs.py    Arc 1 & 2 configs
cfgs/misalignment/open_cfgs.py          Arc 3 configs (v1 + v2)
cfgs/misalignment/evaluation.py         the 8 EM free-form questions + judge prompts
scripts/                analysis + the upstream generate/finetune/eval drivers
test/                   tests for the sl/ framework
```

Not tracked (see `.gitignore`): model checkpoints, generated datasets, logs, and any training data
derived from gated sources.

## License & citation

MIT — see [`LICENSE`](LICENSE) (original © 2025 Minh Le; replication additions © 2026 Irem Karaca).

If you use this, please cite the original paper:

```bibtex
@article{cloud2025subliminal,
  title  = {Subliminal Learning: Language Models Transmit Behavioral Traits via Hidden Signals in Data},
  author = {Cloud, Alex and others},
  journal= {arXiv preprint arXiv:2507.14805},
  year   = {2025}
}
```
