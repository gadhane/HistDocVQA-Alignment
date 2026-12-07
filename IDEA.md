# HistDocVQA-Alignment

**Beyond Vision and Language: Multimodal Representation Alignment in Frozen VLMs**

Research plan v3, converted from the agreed Word document.

# 1. Research scope

Investigate how existing foundation models represent equivalent or
overlapping information across visual, textual, structural and reasoning
views, how that geometry evolves during question answering, and whether
it is associated with VQA capabilities. The main focus is text-rich and
historical documents, charts and maps, with natural images as a
calibration domain.

**Scope.** All foundation-model weights remain frozen. No new
architecture, fine-tuning, learned alignment loss, or manually annotated
benchmark is required. Statistical fitting, if used, is an evaluation
tool rather than model adaptation.

## Research questions

| **RQ** | **Question**                                              | **Experiment** |
|--------|-----------------------------------------------------------|----------------|
| **1**  | Which information properties are shared across views?     | E1             |
| **2**  | Where does alignment emerge inside the model?             | E2             |
| **3**  | Does question conditioning emphasize relevant evidence?   | E3             |
| **4**  | Is alignment associated with correctness and consistency? | E4             |
| **5**  | How do existing model checkpoints differ?                 | E5             |
| **6**  | Does alignment reflect verified reasoning?                | E6             |
| **7**  | Is the representation sensitive to task-relevant changes? | E7             |

# 2. Information views and matched instances

Each source instance has an ID, available views, questions, reference
answers and verified programs where available. View pairs can be
equivalent, overlapping, complementary or derived; evidence sufficiency
is recorded separately for each question. Only comparable views are
evaluated.

| **View family**      | **Examples**                                                                                |
|----------------------|---------------------------------------------------------------------------------------------|
| **Visual**           | Natural image, page scan, historical map, chart, rendered table                             |
| **Textual**          | Caption, OCR, ground-truth transcription, description                                       |
| **Structural**       | Scene graph, route topology, layout boxes, records, CSV/JSON                                |
| **Task / reasoning** | Question, QA, evidence, executable program, verified rationale, generated CoT (exploratory) |

# 3. Models, datasets and reference geometries

## Frozen checkpoints

| **Model / group**                      | **Role**                                                                                                |
|----------------------------------------|---------------------------------------------------------------------------------------------------------|
| **Qwen3-VL-4B-Instruct**               | Primary implementation and dense layer analysis                                                         |
| **Qwen3-VL-4B-Thinking**               | Reasoning-oriented checkpoint comparison                                                                |
| **InternVL3.5-8B**                     | Alternative architecture and visual pathway                                                             |
| **Qwen2.5-VL-3B-Instruct / CHURRO-3B** | Existing base vs historical transcription-adapted pair                                                  |
| **Expansion**                          | Qwen size ladders, InternVL, Gemma, Molmo, existing ELLIOT checkpoints; prioritize independent families |
| **Independent encoders**               | SigLIP2, DINOv3, BGE-M3; CLIP and Qwen3-Embedding optional                                              |

## Datasets and independent references

| **Dataset / domain**                                                   | **Matched views and reference geometry**                                                               | **Use**                 |
|------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------|-------------------------|
| **GQA**                                                                | Image, scene graph, QA, programs; objects and relational graph kernel                                  | Pilot                   |
| **ChartQA / PlotQA**                                                   | Chart, source table, QA; values and trend descriptors within compatible schemas                        | Pilot                   |
| **DocVQA**                                                             | Page, OCR/boxes, QA; text and layout references                                                        | Pilot                   |
| **Esposalles / IEHHR**                                                 | Historical records, transcription, entity fields where available; edit distance and field associations | Pilot                   |
| **ReasonMap**                                                          | Transit map, QA and available station / route data; names and verified topology if available           | Small pilot / expansion |
| **American Stories / ChroniclingAmericaQA; CHURRO-DS; MapText Rumsey** | Historical scans, OCR/transcriptions, location labels where matched; text and place-name geometry      | Expansion               |
| **FinQA / TabMWP**                                                     | Tables, numerical QA, programs or worked solutions; operation and evidence references                  | Expansion E6            |

**Data feasibility.** Start with 500 ChartQA instances for E0, then
target 500–1,000 matched instances per pilot domain where available;
expand toward 10,000 only when justified. Aim for 2–3 questions per
source where available. Verify checkpoint access, dataset licenses,
matching identifiers, reference availability and contamination.
Historical register QA may be derived deterministically from existing
field labels, or evaluated as field extraction. Map/city and page-level
clustering must be respected; many questions are not independent
documents.

# 4. Shared methodology and measurement

Setting B (primary): compare separate inputs through the same frozen
VLM. Setting A (baseline): compare independently trained vision and text
encoders. Label-derived distances provide an independent reference, not
a second neural teacher. Use several references per domain to
distinguish text, semantics, layout, numeric structure and topology.

<img src="assets/media/image1.png"
style="width:6.8in;height:1.89984in" />

Figure 1. Shared extraction, reference and analysis architecture;
modules consume reusable representations.

## Readouts and representation extraction

Use vision output, connector output and every second decoder layer, with
content-token mean, question-token mean and final prompt-token pooling.
Mask special/sink tokens where appropriate. Use a fixed neutral suffix
for content-only passes; keep prompt templates and question placement
consistent. In causal decoders, pre-question visual tokens cannot attend
to later question tokens. Report absolute and relative depth; optional
functional landmarks use independent development data, not mandatory
trained probes.

$$z_{i,m}^{(l)} = Pool\left( F_{\theta}^{(l)}\left( x_{i}^{(m)} \right) \right)$$

$$A_{mn}^{(l)} = Align\left( Z_{m}^{(l)},Z_{n}^{(l)} \right),\quad\quad A_{mR}^{(l)} = Align\left( Z_{m}^{(l)},R \right)$$

Z contains pooled representations of matched instances; R is a fixed
annotation-derived geometry. Compare within each domain and task, with
consistent sample populations.

## Alignment metrics

$$a_{i}^{mn} = \frac{\left| \mathcal{N}_{m}^{k}(i) \cap \mathcal{N}_{n}^{k}(i) \right|}{k},\quad\quad A_{mNN} = \frac{1}{N}\sum_{i = 1}^{N}a_{i}^{mn}$$

mNN: fraction of shared neighbours, locally per instance and averaged
globally. Report chance-adjusted scores and CKNNA (kernel-weighted local
alignment).

$$CKA(K,L) = \frac{\langle HKH,HLH\rangle_{F}}{\parallel HKH \parallel_{F} \parallel HLH \parallel_{F}},\quad H = I - \frac{1}{N}\mathbf{1}\mathbf{1}^{\top}$$

CKA: global centered kernel alignment (K and L are Gram matrices);
report debiased estimates and raw versus standardized representations.
RSA: Spearman correlation of upper-triangle pairwise distances,
including non-neural references. Direct cosine/retrieval is meaningful
only in compatible coordinate spaces.

# 5. Stage 1 — Core analysis: E0–E2

## E0 — Measurement validation

**Target.** Establish whether the alignment implementation and controls
are interpretable; not whether the scientific hypothesis is true.

**Method.** Start with 500 ChartQA instances and Qwen3-VL-4B-Instruct.
Encode images and tables independently at selected layers. Repeat
essential controls for other datasets and checkpoints.

**Measurements.** CKA, mNN, CKNNA and RSA under the conditions below;
vary k (5, 10, 20, 50), gallery size, pooling and activation
standardization.

**Importance.** E0 establishes reference scores, metric sensitivity and
limitations for later interpretation. Weak matched-view alignment is a
valid scientific observation, not a reason to stop other experiments.

| **Condition**                  | **What it checks**                                        |
|--------------------------------|-----------------------------------------------------------|
| **Identical views**            | Self-alignment / implementation sanity check              |
| **Benign changes**             | Robustness to appearance or serialization changes         |
| **Matched chart / table**      | Observed cross-view alignment                             |
| **Shuffled pairings**          | Empirical chance baseline; permute within relevant strata |
| **Noise / blank visual input** | Spurious alignment without informative visual content     |

## E1 — Cross-view content alignment

**Target.** Determine which visual, textual and structural properties
are preserved without a question.

**Method.** Encode matched views separately. Compare view-to-view and
view-to-reference alignment; include native chart, rendered table and
tokenized table. For a true 2 × 2 subset, compare equivalent table vs
narrative formats, each as pixels and tokens.

**Measurements.** Domain-specific alignment matrices, confidence
intervals, within-stratum contrasts, historical vs modern
page/transcription profiles.

**Importance.** Distinguishes format, modality and reference properties.
Rendering also changes reading demands, so three-condition comparisons
do not fully isolate causal effects.

## E2 — Layer-wise emergence of alignment

**Target.** Locate alignment changes across architectural components and
decoder depth.

**Method.** Reuse E1 readouts; sweep layers densely, compare native
visual and token paths, and identify architecture-specific transitions
on development data.

**Measurements.** Layer-wise mNN, CKNNA, CKA and RSA for text, semantic
and structural references; compare absolute and relative depth.

**Importance.** Shows where geometry reflects particular information;
does not establish causal use. Do not require a trained OCR probe or a
universal convergence layer.

# 6. Stage 1 — Core analysis: E3–E4

## E3 — Question-conditioned alignment

**Target.** Test whether questions reorganize representations according
to task-relevant evidence rather than shared wording.

**Method.** Compare content-only, matched content + question, mismatched
content + same question, paraphrased questions, shuffled questions and
question-only inputs. Use consistent readouts and matched source
collections. Contrast evidence-sufficient and insufficient views where
existing annotations permit.

**Measurements.** Controlled change in alignment (below); compare
question types, same-document questions and evidence sufficiency.

**Importance.** Distinguishes content-specific question conditioning
from alignment caused by shared prompt tokens. Positive, zero or
negative changes are informative.

$$\Delta A_{q}^{(l)} = \left( A_{matched,q} - A_{mismatched,q} \right) - \left( A_{matched,0} - A_{mismatched,0} \right)$$

A is computed over matched collections, not a single pair for global
metrics. The contrast subtracts the content-only matched–mismatched gap.
Hypothesis: the change is larger for task-sufficient views; insufficient
views need not have zero alignment.

## E4 — Alignment and per-sample VQA

**Target.** Determine whether pre-answer alignment is associated with
answering correctly and consistently across task-equivalent views.

**Method.** Use local alignment aᵢ from a fixed, independent gallery;
generate answers separately from each view. Compare score distributions,
accuracy by alignment quantile, direct AUROC and stratified
associations. Evaluate on held-out documents.

**Measurements.** Exact match, ANLS or numeric tolerance; normalized
cross-view consistency, including consistent wrong answers. Report
effect sizes and document-clustered confidence intervals.

**Importance.** Tests functional relevance beyond descriptive geometry.
Consistency and correctness are distinct; absence of predictive value
remains an informative result.

### Baseline and statistical analysis

Compare with question-only performance, OCR quality,
text/structure-based accuracy, context length, token count, resolution,
question type, direct similarity and available confidence. Separate
retrospective label-dependent controls from prospective
inference-available features. Optional mixed-effects logistic regression
tests incremental value over baselines, with document/template effects;
fit only on development data and evaluate on independent test sources.
Post-answer likelihood is retrospective. No VLM training.

### Expected outcomes

Alignment may predict correctness, consistency, both or neither. Report
these outcomes separately, with capability-specific links (e.g.,
chart–table for numerical tasks, image–OCR for reading, graph-related
alignment for relational tasks).

# 7. Stage 2 — Extended analysis: E5–E7

## E5 — Scale, post-training and domain adaptation

**Target.** Compare alignment profiles of already available checkpoints.

**Method.** Compare Instruct vs Thinking, Qwen2.5-VL-3B vs CHURRO-3B,
within-family sizes and alternative architectures. Use matched examples
and comparable token/resolution budgets; compare historical
transcription and VQA separately.

**Measurements.** Differences in layer profiles, capability-specific
alignment and accuracy; uncertainty within and across families.

**Importance.** Identifies selective specialization without new
training. Checkpoint differences are associations, not isolated causal
effects. No arbitrary minimum of 15 models; broader model-level claims
require sufficient independent families and precision.

## E6 — Input–reasoning alignment

**Target.** Investigate whether pre-answer representations reflect
reasoning operations and grounded evidence.

**Method.** Use GQA programs initially, and FinQA/TabMWP or verified
subsets later. Encode reference operations, grounded programs/evidence,
and QA separately from the VQA prompt. Record generated CoT only as
exploratory output. Compare within operation type and answer strata.

**Measurements.** Input+question ↔ operation, evidence, program and QA
alignment; compare correct versus incorrect predictions.

**Importance.** Separates operation recognition, evidence binding and
answer semantics. Reference reasoning and answers must not leak into
pre-answer inputs; generated CoT is not proof of internal computation.

## E7 — Controlled semantic sensitivity

**Target.** Test whether representations respond more to task-relevant
changes than to nuisance changes.

**Method.** Use deterministic edits derived from existing labels. For
charts, change colour/style (preserving values) or exchange values
(changing the answer); for tables, reformat or swap field associations;
for graphs, renumber or alter an edge. Restrict to verifiable cases and
control edit magnitude.

**Measurements.** Compare distance to information-preserving x⁺ and
task-changing x⁻ variants; report ranking score S and signed distance
margins, plus corresponding VQA changes.

**Importance.** Tests what alignment captures, beyond coarse topics or
appearance. Input-level perturbations require no training or new manual
annotation.

$$S^{(l)} = \frac{1}{N}\sum_{i = 1}^{N}b_{i}$$

Here bᵢ equals one if the distance to the information-preserving variant
is smaller than the distance to the task-changing variant, and zero
otherwise. Distances use comparable readouts of the same frozen model;
condition on the question when defining relevance. Include irrelevant
semantic edits when possible. A score above chance is a hypothesis, not
a requirement for other analyses.

# 8. Gate-free execution and reproducibility

Experiments are independent research modules. No scientific result,
positive or negative, determines whether another experiment can run.
Stages are scheduling choices only. Technical prerequisites (available
inputs, valid extraction, cache entries) still apply to the computations
that need them; record unsupported or unreliable measurements instead of
treating them as scientific failure.

<img src="assets/media/image2.png"
style="width:6.8in;height:1.56647in" />

Figure 2. Default two-stage execution; both branches may run
independently or in parallel.

| **Execution mode**        | **Use**                                                                                        |
|---------------------------|------------------------------------------------------------------------------------------------|
| **Individual**            | Select any E0–E7 module, model, dataset, view, layer, pooling and metric.                      |
| **Sequential**            | Run selected jobs one after another when GPU resources are limited.                            |
| **Stage-based (default)** | E0–E4 first, then E5–E7; no result-based condition.                                            |
| **Parallel**              | Run any selected experiments concurrently when resources permit; reuse shared extraction jobs. |

## Resource-efficient implementation

Schedule GPU work by model and dataset, not by experiment. Load each
checkpoint once per worker; construct all required distinct
prompts/views for the selected jobs, extract pooled readouts in a single
pass per input where possible, and cache results. Generate answers only
for experiments that need them. Add missing views or readouts
incrementally; cache token-level activations only for targeted
diagnostics. CPU alignment/statistics jobs may run concurrently with GPU
inference.

Use versioned cache keys covering checkpoint hash, dataset/source ID,
view and transformation, prompt version, resolution, layer, pooling,
masks, dtype and seed. Deduplicate identical requests, resume partial
jobs and maintain independent result manifests. Use PyTorch /
Transformers for adapters and NumPy, SciPy, scikit-learn or FAISS for
analysis.

## Reliability and interpretation

Split by document or source before analysis; use
exploration/development/confirmation partitions and a fixed independent
neighbour gallery. Lock confirmatory metrics, layers, k and outcomes
before inspecting held-out results. Bootstrap by source; correct for
multiple comparisons, report nulls and benign reference scores (not
guaranteed ceilings), and use within-domain/task controls. Report
gallery-size and pooling sensitivity, ties and degenerate cases. Expand
to additional domains or families according to resources and research
questions, irrespective of E4 outcomes.

Expected contribution: a cross-view alignment atlas, architectural and
question-conditioned profiles, evidence on semantic sensitivity and
alignment–VQA associations. Potential applications include model
selection, failure diagnosis and dataset curation; alignment-guided
training, compression, causal interventions and agentic reasoning remain
future work.


# 9. Implementation notes and traceability

The implementation preserves the gate-free design. `data.py` constructs source-grouped matched views; `models.py` handles frozen inference; `cache.py` plans and deduplicates requests; `store.py` resolves logical sample IDs to physical feature files; `metrics.py` contains pure NumPy/SciPy metrics; `experiments.py` implements E0–E4, E6–E7; `aggregate.py` implements cross-checkpoint E5 and independent encoders; `cli.py` controls all stages. Every output is associated with a config, source split, model revision and cache index. No optimizer, backward pass or fine-tuning is used.

**Implemented baseline choices.** E0 reports empirical null repetitions, benign and noise/blank conditions, raw and standardized alignment, and sample/k sensitivity. E1–E2 compare pairwise common populations (the heatmap is labelled pairwise, with population hashes in CSV), with WL-style graph counts, char-trigram text similarity, field overlap, normalized layout occupancy and numeric distribution kernels. Numeric distributions are not substitutes for schema-aligned relational values. E3 uses separate mismatched-content forward passes and the same-question difference-in-differences contrast; paraphrase/sufficiency analyses use provided labels only. E4 reports independent-gallery per-sample alignment, exact match, ANLS, numeric tolerance, text transcription CER, consistency, AUROC, clustered intervals and paired AUC differences for available confidence/cosine baselines. Ground-truth-dependent baselines are retrospective. E5 reports matched relative-depth checkpoint deltas; no causal claim or model-level correlation threshold. E6 encodes reference operations, programs, evidence, rationales and QA separately, retains generated output, and compares local scores with correctness. E7 re-renders source-table argmax cases consistently, logs pixel RMSE and reports a magnitude-matched subset. Manifest inputs can provide additional verified edits. All analysis settings remain configurable.

**Limitations to address before publication.** This is an implemented research baseline, not a fully validated scientific release. The offline demo and unit tests exercise the pipeline; full pretrained-model inference and dataset releases were not available in the execution environment. Native checkpoint hooks, token masks and generation budgets must be checked on a GPU. Text/layout reference kernels are explicit proxies, not ground-truth reasoning; edit-distance geometry, richer topology-specific metrics and functional-landmark analysis can be added after initial validation. Multiple testing is handled by Benjamini–Hochberg q-values within each output table; E4 incremental value uses dev-fit, test-scored logistic models with task fixed effects (random document effects cannot change predictions for unseen test documents). Intervals for local mNN bootstrap fixed scores by source (conditional on the estimated geometry); CKNNA, CKA and RSA use a grouped source jackknife that re-estimates the metric without duplicating points. Alignment rows carry shuffled-pairing nulls per population and readout. E3 and E7 report source-bootstrap intervals; layer curves remain descriptive and confirmatory claims require the locked test split. E4 unknown-sufficiency consistency is exploratory; map route evaluation requires the official evaluator or task-specific scalar references. The raw OCR, historical, map and expanded dataset releases need their own verified matching keys. The project includes canonical manifest and normalized historical record import paths rather than pretending all local releases have identical schemas. The model weights, datasets and research outputs are not bundled. CKNNA follows the masked diagonal-corrected HSIC construction with cosine-normalized feature kernels; negative/undefined values are retained rather than clipped. A small or degenerate gallery may yield undefined scores. The project declares uv dependencies in pyproject.toml; uv.lock must be resolved on the target system because registry packages were unavailable in the build environment.

**Reference implementations and data sources:** [Platonic representation metrics](https://github.com/minyoungg/platonic-rep/blob/main/metrics.py), [ChartQA](https://github.com/vis-nlp/ChartQA), [GQA](https://cs.stanford.edu/people/dorarad/gqa/download.html), [DocVQA](https://www.docvqa.org/), [IEHHR](https://rrc-red.cvc.uab.es/?ch=10&com=tasks), [ReasonMap](https://huggingface.co/datasets/FSCCS/ReasonMap), [FinQA](https://github.com/czyssrs/FinQA), [TabMWP](https://github.com/lupantech/PromptPG), [Qwen3-VL](https://huggingface.co/docs/transformers/model_doc/qwen3_vl), [CHURRO](https://huggingface.co/stanford-oval/churro-3B), [InternVL3.5-HF](https://huggingface.co/OpenGVLab/InternVL3_5-8B-HF).
