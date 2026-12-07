# HistDocVQA-Alignment — run guide

## 1. Install

```bash
unzip HistDocVQA-Alignment.zip
cd HistDocVQA-Alignment
# Install uv if needed: https://docs.astral.sh/uv/getting-started/installation/
uv python install 3.11
uv sync --python 3.11 --extra models --extra data
# Optional: authenticate for gated models/datasets, e.g. DINOv3.
uv run hf auth login
uv run histalign --help
```

Select a PyTorch build compatible with your GPU/CUDA driver before running. See https://docs.astral.sh/uv/guides/integration/pytorch/ for site-specific CUDA index configuration. `uv sync` generates a local `uv.lock`; retain it with your research run. The archive has no model weights, copyrighted datasets or pre-generated research results.

### Shared folders

The environment (`.venv`) is per project. Datasets and model weights are shared by all projects under `projects/`:

```
projects/
├── datasets -> /data/storage/users/gereziherw/datasets   # every downloaded dataset goes here
│   ├── ChartQA  -> /data/storage/datasets/ChartQA        # lab copies: linked, read-only
│   └── MPdocvqa -> /data/storage/datasets/MPdocvqa
├── hf_cache -> /data/storage/users/gereziherw/hf_cache   # Hugging Face cache (HF_HOME)
└── HistDocVQA-Alignment/
    └── datasets -> ../datasets   # config paths like datasets/ChartQA/... resolve through it
```

Large data lives on `/data/storage` (the `/data/151-2` disk is nearly full); `projects/` only holds links.
Use a lab copy from `/data/storage/datasets/` by linking it into `datasets/` rather than duplicating it.

Point Hugging Face at the shared cache (add to `~/.bashrc`):

```bash
export HF_HOME=/data/151-2/users/gerry/projects/hf_cache
```

For a new project, link the shared datasets once: `ln -s ../datasets datasets` and add `datasets` to its `.gitignore`.

## 2. Verify the software locally (no GPU or model downloads)

```bash
uv sync --python 3.11
uv run pytest -q
uv run histalign run --config configs/demo.yaml --stage all
```

The synthetic charts and mock models are **software fixtures only**, never scientific evidence. Inspect `work/demo/results/<run-id>/`.

## 3. Prepare real datasets

Download the official/licensed releases into the shared `projects/datasets/` folder (seen here as `datasets/`), and edit paths in `configs/research.yaml` if a release uses a different layout. Run from the project root. Only select datasets you have. The following commands do not train models.

| Dataset/config name | Obtain data / prepare input |
|---|---|
| `chartqa` | https://github.com/vis-nlp/ChartQA — original `ChartQA_Dataset/test/{png,tables,test_human.json,test_augmented.json}` (need source CSVs, not image-only HF mirror) |
| `gqa` | https://cs.stanford.edu/people/dorarad/gqa/download.html — images, `val_sceneGraphs.json`, `val_balanced_questions.json` |
| `docvqa` | https://www.docvqa.org/ — QA JSON, original images and provided OCR JSON. Set `root`, `questions`, `ocr`. OCR accepts words/boxes or Azure OCR recognitionResults; adapt parser for other releases. Optional `rerun_ocr: true` requires system Tesseract. |
| `historical-record-export` | https://rrc-red.cvc.uab.es/?ch=10&com=tasks — export existing record crops/transcriptions/fields as `records.jsonl`, below |
| `historical-registers`, `historical-newspapers`, `historical-maps`, `churro-ds`, `reasonmap`, `plotqa` | Use canonical matched-view JSONL below. Original releases differ; there is no automatic invented topology or annotation join. ReasonMap: https://huggingface.co/datasets/FSCCS/ReasonMap. |
| `finqa` | https://github.com/czyssrs/FinQA — `dataset/test.json` with gold programs, evidence and execution answers |
| `tabmwp` | https://github.com/lupantech/PromptPG — `data/tabmwp/problems_test.json` with table and solution |

For IEHHR, one JSON object per line, preserving page IDs for grouped splits:

```json
{"id":"record-01","page_id":"page-17","image":"crops/record-01.png","transcription":"existing transcription","fields":{"husband_name":"existing field value"}}
```

The `records` adapter derives deterministic field questions and a transcription question from these existing fields. Use `historical-registers` with a canonical manifest instead if you already have QA. **Use your actual data, not the example strings.**

### Canonical matched-view JSONL (other releases)

Each line represents one independent content instance (not one question). Paths are relative to the manifest. Example schema:

```json
{"id":"record-01","source":"page-17","views":{"visual":{"kind":"image","value":"images/page-17.png"},"transcription":{"kind":"text","value":"existing transcription"},"record":{"kind":"text","value":"existing structured record"}},"questions":[{"id":"q1","text":"Existing question?","answers":["existing reference answer"],"task":"field","sufficient":["visual","record"],"insufficient":[]}],"references":{"text":{"kind":"text","value":"existing transcription"},"fields":{"kind":"set","value":["field=value"]}}}
```

Optional question keys: `paraphrase`, `operation` (list), `program` (object/string), `evidence` (object/string), `rationale`, `ocr_quality`. Use `sufficient` and `insufficient` only when established by existing annotations; absent labels stay unknown. `stratum` optionally records the content-level permutation group. Supported reference kinds:

```json
{"kind":"graph","value":{"nodes":{"a":"station","b":"station"},"edges":[["a","b","connected"]]}}
{"kind":"vector","value":[1.0,2.0,3.0]}
{"kind":"layout","value":[[0,0,20,30]],"size":[100,100]}
{"kind":"set","value":["label-a","label-b"]}
{"kind":"text","value":"transcription"}
```

A numeric reference vector must have a consistent schema/dimension across instances. For E7 provide optional `perturbation` with `views` containing `original`, `positive`, `negative` view objects; `question`, `answers` mapping all three names to lists of reference answers, `task`, `origin`, and optional `pixel_rmse` mapping `positive`/`negative` to measured changes. ChartQA creates a deterministic argmax subset automatically. For map routing, export verified topology/QA only; the bundled answer scorer handles text/numeric answers, **not the official ReasonMap multi-route scorer**. Use scalar route questions where appropriate or score raw outputs using the official route evaluator before interpreting map VQA accuracy. Preserve map/city IDs as `source`.

```bash
uv run histalign prepare --config configs/research.yaml --datasets chartqa,gqa,docvqa,historical-record-export
```

Inspect `work/research/data/<dataset>/instances.jsonl` and `work/research/data_status.json`. If source configuration changes, rerun `prepare` or pass `--force-prepare`. Source-level split assignment is deterministic (gallery/explore/dev/test). Restrict source count if only a few maps are available; question count does not equal independent map count.

## 4. Start with E0 (one checkpoint, one dataset)

```bash
uv run histalign run --config configs/research.yaml \
  --models qwen3-4b-instruct --datasets chartqa --experiments E0
```

For first GPU smoke test, copy the YAML, reduce ChartQA `limit` to 8–16 and change `work_dir` to a separate smoke directory; verify readout masks, output tokens and errors before the full 500-instance run. GPU jobs are inference only. Model IDs and maximum input/output token budgets are editable. Unavailable readouts are reported, not invented; for an unsupported checkpoint, set its `hooks.vision` / `hooks.connector` to verified `named_modules()` paths. Increase `max_new_tokens` for Thinking or transcription tasks when necessary. After extraction, check `results/<run>/indexes/<model>/<dataset>.summary.csv`: per view and condition it counts failed and missing requests, empty content/question masks (which silently remove a sample from analyses using that pooled readout), truncated answers, token counts and input resolution. Truncation and resolution are also columns in the E4 CSVs. Cache keys exclude `device` (workers on different GPUs share one cache) and include a prompt/mask version, so editing a prompt suffix or bumping `MASK_VERSION` in `models.py` re-extracts. `run_manifest.json` records the git commit, a hash of any uncommitted diff, the prompt version and GPU names.

## 5. Stage 1 — E0–E4

```bash
uv run histalign run --config configs/research.yaml --stage core \
  --models qwen3-4b-instruct,qwen3-4b-thinking,internvl35-8b,qwen25-3b,churro-3b \
  --datasets chartqa,gqa,docvqa,historical-record-export
```

Independent encoders (Setting A): add `siglip2,dinov3,bge-m3` to `--models` for E1. Run each model's independent encoder comparison with the same matched datasets. Set model `device: cpu` for small encoders if desired. Configured Qwen, CHURRO and InternVL use Hugging Face native Transformers format; verify the installed processor/model supports hidden states. No remote model code is enabled by default.

### Run any individual experiment

```bash
uv run histalign run --config configs/research.yaml --models qwen3-4b-instruct --datasets chartqa --experiments E1
uv run histalign run --config configs/research.yaml --models qwen3-4b-instruct --datasets chartqa --experiments E2
uv run histalign run --config configs/research.yaml --models qwen3-4b-instruct --datasets chartqa --experiments E3
uv run histalign run --config configs/research.yaml --models qwen3-4b-instruct --datasets chartqa --experiments E4
```

E0 findings do not block these commands. Unknown evidence sufficiency is not treated as sufficient. E4 accuracy/correctness uses a fixed gallery separate from test sources; use test results only with settings already selected on exploration/development.

## 6. Stage 2 — E5–E7

```bash
# E5: existing checkpoint comparisons (select >=2 models).
uv run histalign run --config configs/research.yaml --models qwen25-3b,churro-3b \
  --datasets historical-record-export --experiments E5
# E6: verified programs / existing rationales.
uv run histalign run --config configs/research.yaml --models qwen3-4b-instruct,qwen3-4b-thinking \
  --datasets gqa,finqa,tabmwp --experiments E6
# E7: source-table-derived controlled edits.
uv run histalign run --config configs/research.yaml --models qwen3-4b-instruct \
  --datasets chartqa --experiments E7
# Or run all three together, with whatever data are available.
uv run histalign run --config configs/research.yaml --stage extended \
  --models qwen3-4b-instruct,qwen3-4b-thinking --datasets chartqa,gqa
```

## 7. All experiments / parallel GPU workers / CPU-only analysis

```bash
# All experiments in one invocation: models loaded sequentially, shared extraction.
uv run histalign run --config configs/research.yaml --stage all --datasets chartqa,gqa \
  --models qwen3-4b-instruct,qwen3-4b-thinking

# Prepare once before parallel jobs (avoid concurrent preparation of the same files).
uv run histalign prepare --config configs/research.yaml --datasets chartqa
# Separate GPUs, disjoint model selections, distinct output IDs; shared physical cache.
CUDA_VISIBLE_DEVICES=0 uv run histalign extract --config configs/research.yaml --stage all \
  --datasets chartqa --models qwen3-4b-instruct --run-id gpu0 &
CUDA_VISIBLE_DEVICES=1 uv run histalign extract --config configs/research.yaml --stage all \
  --datasets chartqa --models qwen3-4b-thinking --run-id gpu1 &
wait
# Analyze both from their shared cache; no model weights loaded.
uv run histalign analyze --config configs/research.yaml --stage all --datasets chartqa \
  --models qwen3-4b-instruct,qwen3-4b-thinking --run-id combined
```

To run analyses independently on separate CPU workers, execute separate `analyze` invocations with different `--experiments` and `--run-id` values. Do not have multiple workers write the same model/request or result directory concurrently. Running the same command resumes from cache. `extract` populates cache; `analyze` never performs missing inference. `run --cache-only` also avoids inference. A new stage only adds missing inputs/answers. Missing datasets/checkpoints are logged and skipped; errors yield nonzero exit status without imposing a scientific gate.

## 8. Locate outputs / trace a sample

```text
work/research/
  data/<dataset>/instances.jsonl      # IDs, source splits, views, QA, references
  model_revisions/<model>.json       # resolved Hub commits
  cache/<prefix>/<sha256>.npz        # float32 pooled features + JSON metadata
  results/<run-id>/run_manifest.json # complete config + provenance
  results/<run-id>/indexes/<model>/<dataset>.jsonl  # input -> cache key
  results/<run-id>/indexes/<model>/<dataset>.errors.jsonl
  results/<run-id>/<dataset>/<model>/E*_*.csv
  results/<run-id>/<dataset>/<model>/E*_*.png
  results/<run-id>/<dataset>/comparison/E5_*.csv
  results/<run-id>/run_status.json
```

| Experiment | Inspect |
|---|---|
| E0 | `E0_controls.csv` (every control, k, gallery size/draw, permutation), `E0_null_summary.csv` (matched vs empirical chance: mean/SD/95th pct, z, `matched_p`, `self_ok`), `E0_control_summary.png` |
| E1 | `E1_alignment.csv` (`population`: common / pairwise / stratum, with nulls), `E1_local.csv` (per-sample local mNN), `E1_heatmap.png`, `E1_format_modality.csv`, `comparison/E1_independent_encoders.csv` |
| E2 | `E2_layers.csv` (incl. vision/connector vs decoder cross-readouts), `E2_decoder_profiles.csv` (`mnn_above_null`), `E2_layer_profiles.png` (dashed: null 95th pct) |
| E3 | `E3_question.csv` (every decoder layer; `last` pool ΔA with mNN CI, `question` pool gap; controls vs matched), `E3_controlled_question_effect.png`, `E3_layer_profiles.png` |
| E4 | `E4_answers.csv`, `E4_accuracy.csv`, `E4_dev_layers.csv` (dev AUROC per layer, for locking the readout), `E4_samples.csv` (dev and test), `E4_auroc.csv` (test only; CI, Cliff's δ, `auc_pro_*` prospective and `auc_retro_*` retrospective baselines), `E4_incremental.csv` (baseline vs baseline+alignment logistic model, fit on dev, ΔAUROC on test with CI), `E4_consistency.csv` (incl. consistent-wrong), `E4_quantiles.csv`, `E4_accuracy_by_alignment_quantile.png` |
| E5 | `comparison/E5_paired_checkpoints.csv` (all metrics), `E5_checkpoint_differences.png`, `E5_behavior.csv`, `E5_accuracy.csv` |
| E6 | `E6_alignment.csv` (nulls, jackknife CIs, correctness AUROC with CI; `stratum_by` all / task / final_operation / answer_type), `E6_samples.csv`, `E6_correct_vs_wrong.csv`, `E6_reasoning_alignment.png` |
| E7 | `E7_perturbations.csv` (x+, x−, and irrelevant x0 edits; answer flips), `E7_summary.csv` / `E7_magnitude_matched.csv` (S and `ranking_irrelevant` with CI and sign-test p, flip rates, per pool), `E7_semantic_sensitivity.png` |

Alignment rows with a shuffled-pairing null add `<metric>_null`, `<metric>_null95` and `<metric>_p` for mNN, CKNNA, CKA and RSA (`null_permutations` draws, permuted within strata). mNN confidence intervals bootstrap per-sample scores by source, conditional on the fitted neighbourhoods. CKNNA, CKA, debiased CKA and RSA get `<metric>_se` / `_ci_low` / `_ci_high` from a grouped delete-a-block jackknife over sources (`jackknife_blocks`); whole sources are removed, never duplicated. Every `*_p` column gets a Benjamini–Hochberg `*_q` within its CSV. Reasoning checkpoints (model id containing `thinking`, or `thinking: true`) get `confidence: null`; generation records `answer_first_prob` (first token after `</think>`) and `answer_logprob` (mean answer-token log-probability, retrospective).

Open `experiment_status.json` for each model/dataset and `E5_status.json` for comparisons. Empty outputs mean unavailable data/readouts, not zero alignment. See `IDEA.md` for methodology and implementation limitations.

To inspect one cache entry:

```bash
uv run python -c 'import numpy as np; from pathlib import Path; p=next(Path("work/research/cache").rglob("*.npz")); f=np.load(p,allow_pickle=False); print(p, f.files); print(f["__meta__"])'
```
