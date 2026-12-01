# xkt-gnn

Repository for [An Explicit Knowledge Tracing Model for Introductory Programming Courses.]()

## CS1C

The CS1C is a heterogeneous, densely connected knowledge graph. The CS1C can be loaded from the file `data/CS1_Compendium/cs1c.dump`.

![Hierarchical view of CS1C](images/Matching_Overall.png)

![Required and Derived from relation structure](images/Required.png)

## Datasets

Knowledge-tracing experiments that compare a GRU + relational-GCN model (**xKTGNN**) and an
answer-scoring head on top of it against three baselines: **GKT** (graph-based knowledge
tracing), **DKT+** (Yeung & Yeung 2018) and **SAINT+** (arXiv:2010.12042). They run on four
datasets:

| Directory | Dataset | Concepts are... |
|---|---|---|
| [src/assistments/](src/assistments/) | ASSISTments 2009-2010 skill-builder | skills |
| [src/junyi/](src/junyi/) | Junyi Academy | topics (with a real prerequisite graph) |
| [src/ednet/](src/ednet/) | EdNet-KT3 | tags (co-occurrence graph) |
| [src/xktsim/](src/xktsim/) | Synthetic students over the CS1 Compendium concept graph | misconceptions + "spheres" |

Each dataset directory has the same pipeline: **preprocess → train the base model → train the
answer head → train the GKT / DKT+ / SAINT+ baselines → evaluate them all on one shared test split**.

---

## Contents

1. [Running the scripts](#1-running-the-scripts)
2. [Data layout](#2-data-layout)
3. [Typical pipelines](#3-typical-pipelines)
4. [Shared option sets](#4-shared-option-sets) (options used by several scripts)
5. [File reference](#5-file-reference) (every file, plus the options that are its own)
   - [Top level](#51-top-level-src)
   - [ASSISTments](#52-srcassistments)
   - [Junyi](#53-srcjunyi)
   - [EdNet](#54-srcednet)
   - [xktsim (synthetic)](#55-srcxktsim)

---

## 1. Running the scripts

Every script is a module inside the `src` package and uses relative imports. Run them from the
**repository root** with `-m`:

```bash
python -m src.junyi.junyi_train --num-students 5000
python -m src.statistics --datasets junyi assistments
```

Running a file directly (`python src/junyi/junyi_train.py`) fails with
`ImportError: attempted relative import with no known parent package`. The exceptions are
`src/xktsim/generate_xktsim.py` and `src/xktsim/diagnose_quiz.py`, which also work as plain
scripts.

Every script supports `-h/--help`, which prints each option's help text and default.

**Known issue:** the `xktsim/` modules read the CS1 Compendium matrices from
`data/CS1_Compendium/Adjacencies/` **when they are imported**, so even `--help` fails until those
files are in place.

**Dependencies:** `torch`, `numpy`, `pandas` (ASSISTments/Junyi preprocessing),
`torch_geometric` (the GCN answer heads), `matplotlib` (ROC plots), `optuna` (the `*_optuna.py`
searches). A CUDA GPU is used when one is available.

---

## 2. Data layout

`data/` and `logs/` are git-ignored. Every default path is relative to the repo root.

| Path | Contents |
|---|---|
| `data/assistments/skill_builder_data.csv` | Raw ASSISTments 2009-2010 skill-builder log (input) |
| `data/assistments/{traces,matching,gkt_traces,saint_plus_traces,ood_split}.pt` | ASSISTments preprocessing outputs |
| `data/junyi/{exercise_table,problem_log}.csv` | Raw Junyi tables (input) |
| `data/junyi/{traces,matching,prerequisite,gkt_traces,saint_plus_traces,ood_split}.pt` | Junyi preprocessing outputs |
| `data/ednet/KT3/`, `data/ednet/contents/` | Raw EdNet-KT3 `{user_id}.csv` logs and EdNet-Contents `questions.csv` / `lectures.csv` (input) |
| `data/ednet/*.pkl` | EdNet preprocessing outputs (`students.pkl`, `tag_graph.pkl`, `index.pkl`, `quiz_answer_mask.pkl`, `bundle_part.pkl`, and `students_ood.pkl` / `ood_split.pkl` for `--ood`) |
| `data/CS1_Compendium/Adjacencies/*.pkl` | CS1 Compendium matrices (`required`, `derived`, `qa`, `matching`, …), each as a full `<name>.pkl` and a `<name>_short.pkl` variant, used by `xktsim/` (input) |
| `data/xktsim/`, `data/xktsim_cs1c/` | Synthetic dataset written by `generate_xktsim.py` (`*_post.pkl`, quiz banks, `concept_space.pkl`) |
| `data/models/<dataset>/` | Trained checkpoints (`xktsim_cs1c` under `--cs1c`) |
| `data/optuna/`, `logs/optuna/` | Optuna study results and per-run logs |
| `plots/` | ROC plots written by the `*_test.py` scripts (the PNGs in this repo are examples) |

---

## 3. Typical pipelines

### ASSISTments / Junyi

```bash
# 1. Preprocess (Junyi shown; ASSISTments takes --data instead of --exercise-table/--problem-log)
python -m src.junyi.preprocess_junyi          # traces.pt, matching.pt, prerequisite.pt
python -m src.junyi.gkt_preprocess            # gkt_traces.pt   (GKT input)
python -m src.junyi.preprocess_saint_plus     # saint_plus_traces.pt (SAINT+ input)
python -m src.junyi.preprocess_junyi_ood --num-students 5000   # only for --ood runs

# 2. Base model, then the answer head on top of it
python -m src.junyi.junyi_train
python -m src.junyi.junyi_answer_train --scorer-type gnn

# 3. Baselines
python -m src.junyi.gkt
python -m src.junyi.junyi_dkt_plus
python -m src.junyi.junyi_saint_plus

# 4. Evaluate all four on the same test split
python -m src.junyi.junyi_test
```

Pass the same `--num-students` (and `--ood` / `--half` if you use them) to every step, so that
all models see the same split. The test script checks this.

### EdNet

```bash
python -m src.ednet.preprocess_ednet --num-students 1000
python -m src.ednet.ednet_answer_train        # trains the xKTGNN base and its head together
python -m src.ednet.gkt
python -m src.ednet.dkt_plus
python -m src.ednet.saint_plus
python -m src.ednet.ednet_test
```

### xktsim (synthetic)

```bash
python -m src.xktsim.generate_xktsim          # add --cs1c for the full CS1 Compendium
python -m src.xktsim.xktsim_train             # pretrain the base model
python -m src.xktsim.xktsim_answer_train --head scorer
python -m src.xktsim.gkt
python -m src.xktsim.dkt_plus
python -m src.xktsim.saint_plus
python -m src.xktsim.xktsim_test
```

---

## 4. Shared option sets

Many scripts share the same options. They are described once here. Each file in
[section 5](#5-file-reference) lists which of these sets it accepts, and then describes only the
options that are its own.

Abbreviations in the availability columns:
**A** = ASSISTments, **J** = Junyi, *train* = `*_train.py`, *ans* = `*_answer_train.py`,
*test* = `*_test.py`.

### 4.1 Split and training-loop options (ASSISTments & Junyi)

Used by `assistments_train`, `assistments_answer_train`, `assistments/gkt`, `assistments_dkt_plus`,
`assistments_saint_plus` and their Junyi counterparts.

| Option | Meaning | Default |
|---|---|---|
| `--num-students N` | Load only N students. All scripts select and split them with the same seeded function (`select_and_split_students`), so the 70/20/10 train/valid/test split is identical across models. | whole dataset |
| `--ood` | Use the out-of-distribution split from `preprocess_*_ood.py` instead: the test students quiz skills/topics no train/valid student sees. `--num-students` is ignored. Checkpoints get an `_ood` suffix. | off |
| `--max-seq-len N` | Keep only each student's first N interactions before padding (traces are very long-tailed). `0` disables the cap. For SAINT+ this is the window size instead. | 200 (SAINT+: 100) |
| `--half` | Train on only the first half of each training student's trace, including any graphs, normalization scales and class weights derived from it. Validation/test students keep whole traces as input, but only the latter half is scored. | off |
| `--batch-size N` / `--eval-batch-size N` | Students per training / evaluation batch. Evaluation is chunked to bound GPU memory. | 32 (GKT: 16, SAINT+: 64) |
| `--epochs N` | Maximum epochs. | 200 (answer heads, SAINT+: 100) |
| `--lr X` | Learning rate. | 0.01 (SAINT+: 0.001) |
| `--l2 X` | Weight decay. *(Not on the DKT+ and SAINT+ scripts.)* | 0.0 |
| `--patience N` | Early stopping: stop after N epochs without a new best validation loss (AUC for SAINT+). The best epoch's weights are saved and tested. *(Not on `junyi_dkt_plus`.)* | 10 |
| `--traces-path PATH` | Preprocessed traces to read. | `data/<ds>/traces.pt` (GKT: `gkt_traces.pt`, SAINT+: `saint_plus_traces.pt`) |
| `--model-path PATH` | Where to save the trained `state_dict`. | `data/models/<ds>/<model>.pt` (`_ood` under `--ood`) |

### 4.2 Split and training-loop options (EdNet & xktsim: `gkt.add_shared_args`)

`ednet/gkt.py`, `ednet/dkt_plus.py` and `ednet/saint_plus.py` share one set, and `xktsim/gkt.py`,
`xktsim/dkt_plus.py` and `xktsim/saint_plus.py` share another, so that the three baselines train
on the same objective.

| Option | Meaning | Default | EdNet | xktsim |
|---|---|---|:-:|:-:|
| `--model-path PATH` | Save path for the `state_dict`. | `data/models/<ds>/<model>.pt` | ✓ | ✓ |
| `--train-frac X` / `--valid-frac X` | Contiguous split fractions (the rest is test). | 0.7 / 0.2 | ✓ | ✓ |
| `--batch-size N` / `--eval-batch-size N` | Students per batch. | 5 | ✓ | ✓ |
| `--epochs N` / `--patience N` | Max epochs / early-stopping patience. | 200 / 10 | ✓ | ✓ |
| `--lr X` / `--l2 X` | Learning rate / weight decay. | 0.01 (SAINT+: 0.001) / 0.0 | ✓ | ✓ |
| `--answer-head {…}` | How a question's concepts combine into an answer score. EdNet: `softmin` only. xktsim: `product` or `softmin`. | `softmin` / `product` | ✓ | ✓ |
| `--tau X` | log τ, the fixed temperature of the soft-min head (τ = e^X; smaller approaches a hard min). Saved in the checkpoint. | 0.0 (τ = 1) | ✓ | ✓ |
| `--ood` | Use `preprocess_ednet_ood.py`'s students and split; ignores `--train-frac/--valid-frac`; `_ood` checkpoint suffix. | off | ✓ | |
| `--num-students N` | Use only the first N students of `students.pkl` (already shuffled). Ignored under `--ood`. | all | ✓ | |
| `--min-steps N` | Drop training-split students with fewer than N steps (valid/test unaffected). | 0 | ✓ | |
| `--max-steps N` | Drop students with more than N steps from every split. | keep all | ✓ | |
| `--no-length-buckets` | Draw training batches at random instead of grouping students of similar length (slower). | bucketed | ✓ | |
| `--base-loss` | Also train and early-stop on the masked BCE against the ground-truth knowledge-state labels (`calc_labels`). | off | | ✓ |
| `--no-profile` | Don't feed the student profile (`rol`, `cre_om`) to the model. Saves with a `_no_profile` suffix. | off | | ✓ |
| `--cs1c` | Use the full CS1 Compendium matrices (`<name>.pkl` instead of the default `<name>_short.pkl`) and `data/xktsim_cs1c`, `data/models/xktsim_cs1c` (see [concept_space.py](#55-srcxktsim)). | off | | ✓ |

### 4.3 xKTGNN base-model architecture (ASSISTments & Junyi)

These options build the base model in `assistments_model.py` / `junyi_model.py`. Anything that
**changes the state_dict** must be passed identically to every later script that loads the
checkpoint (answer training, test), or loading fails. Some options don't change the state_dict,
and a mismatch on those **loads silently** with wrong behaviour. ✓ = accepted by that script.

| Option | Meaning | Default | A train | A ans | A test | J train | J ans | J test |
|---|---|---|:-:|:-:|:-:|:-:|:-:|:-:|
| `--bptt N` | Truncated BPTT: detach the recurrent state every N timesteps. | 10 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `--local` | Each timestep, only the exposed concepts and the global node send RGCN messages; only they and their neighbours are updated. | off | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `--multiple-gru` | Two GRU cells ("update"/"maintain"), chosen per concept by whether it was exposed this step. | off | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `--full-gnn` | A full weight matrix per RGCN relation instead of basis decomposition. *State_dict.* | off | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `--out-bias` | Trained per-concept scalar output bias. *State_dict.* | off | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `--with-concepts` | Trained per-concept embeddings. **ASSISTments:** `--with-concepts [gru\|gnn\|mlp]` (bare = `gnn`): onto the RGCN input (`gnn`, `xKTGNNWithConcepts`), the GRU input, or the head input. **Junyi:** a plain flag = `xKTGNNWithConcepts`. *State_dict; switches default paths.* | none | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `--forget-gate` | Under `--with-concepts gnn`, a learned gate blending the RGCN output with the GRU state. *State_dict.* | off | ✓ | ✓ | ✓ | | | |
| `--gru-only` | `GRUModel`: the same model without the RGCN (graph ablation). Switches default paths. | off | ✓ | ✓ | ✓ | | ✓ | ✓ |
| `--gnn-out` | `GRUModelWithRGCN`: run the whole GRU stack first, then apply the RGCN to its output each step. | off | | ✓ | | | ✓ | ✓ |
| `--gnn-in` | `GRUModelWithRGCNIn`: the mirror image, with the RGCN at the input. | off | | ✓ | | | | |
| `--no-global` | Remove the per-student global node/sequence. *State_dict.* | off | ✓ | ✓ | ✓ | | | |
| `--out-global` / `--in-global` | Add global→concept / concept→global RGCN edges. Edge pattern only (loads silently). | off | | ✓ | ✓ | | ✓ | ✓ |
| `--no-correct` | Zero the correct/incorrect features in the GRU input (the GNN side keeps them). Loads silently. | off | | ✓ | ✓ | | | |
| `--hidden-size N` | Width of every hidden state. A *ans*: must match the checkpoint. J *ans*: only with `--scratch`. On A *test* it is called `--base-hidden-size`; on the tests it is inferred from the checkpoint by default. | 16 | ✓ | ✓ | ✓¹ | | ✓ | ✓ |
| `--gru-layers N` | Depth of the GRU stack. *State_dict.* | model's own (2–3) | | ✓ | | | ✓ | ✓ |
| `--gnn-layers N` / `--mlp-layers N` | RGCN depth / prediction-head depth. *State_dict.* | 2 / 2 | | ✓ | | | ✓ | ✓ |
| `--add-first` | Add the first GRU layer's state to the head's input (needs `--gru-layers ≥ 2`). | off | | ✓ | | | | |
| `--no-layernorm` / `--no-gnn-bias` | Replace every LayerNorm with identity / drop the RGCN biases. *State_dict.* | off | | | | | ✓ | ✓ |
| `--logit-softcap C` | Soft-cap logits to (−C, C) via C·tanh(x/C); `0` disables it. Loads silently. | 15.0 | | | | | ✓ | ✓ |
| `--dropout X` | Base-model dropout (only matters where the base model trains). | 0.2 | | ✓ | ✓ | | ✓ | ✓ |

¹ as `--base-hidden-size`.

**Concept-graph options** (where the RGCN's graph comes from):

| Option | Meaning | Default | Used by |
|---|---|---|---|
| `--prerequisite-path PATH` | External prerequisite graph (`{"topics","adjacency"}` `.pt`). ASSISTments ships none, so by default its graph is derived from the training split's skill transitions. | A: none; J: `data/junyi/prerequisite.pt` | A/J train, ans, test, GKT |
| `--transition-threshold X` | (ASSISTments) Transition strength above which the derived graph keeps an edge. | 0.5 | A train, ans, test, gkt |
| `--gkt-edge` | (Junyi) Add the training-split transition edges from `gkt_preprocess.py` on top of the prerequisite edges. | off | J train, ans, test |
| `--gkt-traces-path PATH` | Traces used to build those transition edges (and, on the test scripts, GKT's input). | `data/<ds>/gkt_traces.pt` | J train, ans; A/J test |
| `--transition-mass X` | Keep, per concept, the smallest set of successors covering fraction X of its outgoing transitions (e.g. 0.8) instead of thresholding. Junyi: only with `--gkt-edge`. | off | A/J train, ans, test |
| `--transition-min-count N` | Under `--transition-mass`, the fewest observed transitions an edge needs. | 5 | A/J train, ans, test |

### 4.4 Loss-shaping options

| Option | Meaning | Default | Used by |
|---|---|---|---|
| `--balance` | Class-balanced loss weights from the effective number of samples (Cui et al. 2019). | off | A/J train, ans (tests: reproduce it in the reported loss) |
| `--beta X` | β for `--balance` (→1: inverse frequency; →0: equal weights). | 0.9999 | same |
| `--proportion` | Weight incorrect : correct losses as n_correct : n_incorrect. Mutually exclusive with `--balance`. | off | J ans, J test |
| `--focal` / `--focal-gamma G` | Focal loss (Lin et al. 2017) instead of cross-entropy, with focusing parameter G. | off / 2.0 | A/J train, ans (tests: reproduce) |
| `--logit-lambda X` | L2 penalty on the correct-slot logit, to keep it from drifting to overflow. | A: 0.0, J: 0.01 | A/J ans, test |
| `--eps X` | Label smoothing for the answer loss (targets become ε/2 and 1−ε/2). | 0.0 | A/J ans, test |
| `--steadiness` | Add DKT+'s reconstruction and waviness regularizers to the training loss. | off | A/J ans |
| `--lambda-r` / `--lambda-w1` / `--lambda-w2` | Weights of DKT+'s r-loss / L1 waviness / L2 waviness terms. | 0.1 / 0.003 / 3.0 | DKT+ scripts; A/J ans (with `--steadiness`); A/J test (DKT+ group) |
| `--l-plus` | On every correct answer, push up the logits of the question's concept(s) (J: and their transitive prerequisites). Training loss only. | off | J ans, EdNet answer |
| `--maximize` | Drive early stopping and the LR scheduler off validation AUC instead of loss. | off (loss) | A/J ans |
| `--lr-patience N` | Halve the learning rate after N epochs without improvement. | 5 | A/J ans |

### 4.5 Answer-head training: what gets trained, and where it is saved (`assistments_answer_train`, `junyi_answer_train`)

| Option | Meaning |
|---|---|
| *(default)* | The pretrained base model is frozen; only the answer-scoring head trains. |
| `--train-base` | Also fine-tune the base model's MLP prediction head (the GRU/RGCN trunk stays frozen). Adds the base model's mastery-prediction loss. |
| `--full-train` | Fine-tune the whole base model with the head (implies `--train-base`). |
| `--scratch` | Train a randomly initialized base model jointly with the head (no pretrained checkpoint is loaded). |
| `--no-base-loss` | Under the three modes above, don't add the base model's mastery-prediction loss. |
| `--base-model-path PATH` | Pretrained base checkpoint to load (never overwritten). Default depends on the architecture flags, e.g. `data/models/<ds>/<ds>_base.pt`. |
| `--model-path PATH` | Where the trained head is saved. Default depends on `--scorer-type`, e.g. `data/models/<ds>/<ds>_answer.pt`. |
| `--fine-tuned-model-path PATH` | Where the base model is saved under `--train-base`/`--full-train` (default `…_base_finetuned.pt`). |
| `--scratch-model-path PATH` | Where the base model is saved under `--scratch` (default `…_base_scratch.pt`). |
| `--verbose` | Print per-epoch diagnostics (score mean/std, gradient norms, AUC). Slower, since each batch forces a GPU sync. |

### 4.6 Evaluation options (`*_test.py`)

| Option | Meaning | Default |
|---|---|---|
| `--models M [M …]` | Which models to evaluate: `answer gkt dkt saint` (xktsim also has `prod-gt`). | all |
| `--eval-batch-size N` | Students per evaluation batch (results don't depend on it). | A/J: 32, EdNet: 64, xktsim: 5 |
| `--thresholds X [X …]` | Decision thresholds at which accuracy/precision/recall/F1 are reported (precision/recall/F1 are for the minority class). | 0.25 0.5 0.75 |
| `--diagnostic-threshold X` | Threshold that defines a "misclassified" instance in the diagnostics. *(Not EdNet.)* | 0.5 |
| `--no-diagnostics` | Print the metrics only. | off |
| `--dump-dir DIR` | Write each model's per-instance predictions to DIR as `.pt` files. | off |
| `--roc-path PATH` | Where to save the combined ROC plot (format from the extension). Under `--ood`, a second plot for unseen concepts is saved with an `_unseen` suffix. | `plots/<ds>_test_roc.png` (`_ood` under `--ood`) |
| `--no-roc` | Skip the ROC plot. | off |
| `--ood` | Test on the OOD split, loading the `_ood` checkpoints, and also report metrics on the unseen-concept steps. (`xktsim_test.py` uses this flag differently; see [§5.5](#55-srcxktsim).) | off |

The test scripts also take one **option group per model**. These must match how that checkpoint
was trained:

- **answer model:** the architecture options from §4.3 (A/J) or §4.7 (EdNet/xktsim), plus
  `--answer-model-path`, `--base-model-path`, `--base-source {pretrained,fine-tuned[,scratch]}`
  (which base checkpoint the head was trained on, used to pick the default `--base-model-path`),
  and the head/loss options needed to reproduce the reported training loss.
- **GKT:** `--gkt-model-path`. A/J add `--gkt-embed-size`, `--gkt-hidden-size`,
  `--gkt-mlp-hidden-size` (inferred from the checkpoint by default), `--gkt-dropout` (0.5),
  `--gkt-adjacency-source {transition,prerequisite}` (`transition`) and `--no-compile` (skip
  `torch.compile`). EdNet/xktsim add `--gkt-answer-head`.
- **DKT+:** `--dkt-model-path`. A/J add `--dkt-hidden-size` (inferred), `--dkt-dropout` (0.2) and
  `--lambda-r/-w1/-w2`. EdNet/xktsim add `--dkt-answer-head`.
- **SAINT+:** `--saint-model-path` and `--saint-num-heads` (A/J: 8, EdNet/xktsim: 4). The head
  count **cannot be inferred** from the checkpoint, and a wrong value loads silently. A/J/EdNet
  add `--saint-window`, `--saint-d-model`, `--saint-d-ff`, `--saint-num-layers` (all inferred by
  default), `--saint-dropout` and `--saint-batch-size`. A/J add `--saint-stride` (`0` =
  non-overlapping windows; smaller values re-score each step from every window that covers it).
  EdNet/xktsim add `--saint-answer-head`.

### 4.7 xKTGNN architecture (EdNet & xktsim: `add_xktgnn_args`)

`ednet_model.py` and `xktsim_model.py` define the same option group, "xKTGNN model options".
It is used by `ednet_answer_train`, `ednet_test`, `xktsim_train`, `xktsim_answer_train` and
`xktsim_test`.

| Option | Meaning | Default |
|---|---|---|
| `--no-compile` | Don't `torch.compile` the per-timestep step. | compiled |
| `--bptt N` | Truncated BPTT window. | 10 |
| `--local` | Only active nodes (and the global node) send messages; only they and their neighbours update. | off |
| `--multiple-gru` | Separate "update"/"maintain" GRU cells per node and timestep. | off |
| `--out-bias` | Trained per-node output bias. *State_dict.* | off |
| `--full-gnn` | A full weight matrix per RGCN relation. *State_dict.* | off |
| `--hidden-size N` | Width of every hidden layer. *State_dict.* | 16 |
| `--out-global` / `--no-out-global` | Global → node edges (the broadcast). | on |
| `--in-global` | Node → global edges (the read-out). | off |
| `--no-feedback` | Zero the feedback feature in the GRU input. | off |
| `--with-concepts {gru,mlp}` | Trained per-node embeddings on the GRU input (`gru`) or the head input (`mlp`). *State_dict.* | none |
| `--gru-layers N` / `--gnn-layers N` / `--mlp-layers N` | GRU depth / RGCN layers / head layers. *State_dict.* | 2 / 2 / 2 |
| `--add-first` | Add the first GRU stage's output to the state the head reads (needs `--gru-layers ≥ 2`). | off |
| `--no-global` | Remove the per-student global node. *State_dict.* | off |
| `--gnn-out` | *(EdNet only)* `GRUModelWithRGCN`: run the GRU over the whole sequence first, then the RGCN. Changes the default save path to a `_gnn_out` variant. | off |

### 4.8 Optuna options (`optuna_parallel.add_optuna_args`)

Used by `assistments/gkt_optuna.py` and `assistments/assistments_answer_optuna.py`. Each trial
trains `--n-seeds` models with seeds 0…n−1 and is scored by their mean best validation loss.

| Option | Meaning | Default |
|---|---|---|
| `--n-trials N` | Number of hyperparameter settings to try. | 25 |
| `--n-seeds N` | Seeded runs per trial. | 3 |
| `--models-per-gpu N` | Concurrent runs (worker processes) per visible GPU. | 1 |
| `--cpu-workers N` | Concurrent runs when there is no GPU. | 1 |
| `--n-jobs N` | Trials evaluated concurrently. | enough to keep every worker busy |
| `--storage URL` | Optuna storage (e.g. `sqlite:///data/optuna/study.db`), so the study can be resumed. | in-memory |
| `--study-name NAME` | Study name. | the script's name |
| `--optuna-seed N` | Seed for the TPE sampler. | 0 |
| `--log-dir DIR` | Each run's output goes to `<log-dir>/<study-name>/trialNNN_seedS.log`. | `logs/optuna` |
| `--output PATH` | JSON with the best hyperparameters and every trial's per-seed losses. | `data/optuna/<study-name>.json` |

### 4.9 Raw-data preprocessing options

| Option | Meaning | Default |
|---|---|---|
| `--data PATH` | (ASSISTments) Raw skill-builder CSV. | `data/assistments/skill_builder_data.csv` |
| `--exercise-table PATH` / `--problem-log PATH` | (Junyi) Raw tables. | `data/junyi/exercise_table.csv` / `problem_log.csv` |
| `--output-dir DIR` | Where outputs are written. | `data/<ds>` |
| `--keep-scaffolding` | (ASSISTments) Keep scaffolding rows (`original == 0`) as their own interactions. | original problems only |
| `--filter MAX_EXPOSURES` | Drop every student trace that has a timestep with more than MAX_EXPOSURES exposures (as in `filter_*.py`). | no filter |

`preprocess_*_ood.py` must be given the same `--keep-scaffolding` / `--filter` as the
`traces.pt` it accompanies.

---

## 5. File reference

### 5.1 Top level (`src/`)

| File | Purpose |
|---|---|
| `__init__.py` | Makes `src` a package (empty). |
| [statistics.py](src/statistics.py) | Prints the number of students, min/max/median trace length and total timesteps for each dataset, before and after the `--max-exposures` filter. |
| [ood_split.py](src/ood_split.py) | Library: the out-of-distribution student split shared by the three `preprocess_*_ood.py` scripts. It holds out the rarest concepts until enough students quiz them to fill the test set; those students become the test set, and train/valid come from the untouched students. |
| [roc_plot.py](src/roc_plot.py) | Library: draws several models' ROC curves on one set of axes (thinned for very large test sets; the legend shows each model's exact AUC). Used by every `*_test.py`. |

**`statistics.py` options**

| Option | Meaning | Default |
|---|---|---|
| `--datasets D [D …]` | Any of `xktsim assistments junyi ednet`. | all |
| `--max-exposures N` | Exposure threshold of the filter (EdNet and xktsim have no exposure counts, so they are unaffected). | 10 |
| `--assistments-data PATH` | ASSISTments CSV. | `data/assistments/skill_builder_data.csv` |
| `--junyi-exercise-table PATH` / `--junyi-problem-log PATH` | Junyi tables. | `data/junyi/…` |
| `--ednet-students PATH` | EdNet `students.pkl`. | `data/ednet/students.pkl` |
| `--xktsim-quiz-ids PATH` | xktsim `quiz_ids_post.pkl`. | `data/xktsim/quiz_ids_post.pkl` |

---

### 5.2 `src/assistments/`

The ASSISTments 2009-2010 pipeline. It mirrors Junyi's, with two differences: the problem → skill
map comes from the log itself, and since there is no prerequisite graph or timestamp, the concept
graph is derived from skill transitions in the training split.

#### Library modules (no command line)

| File | Purpose |
|---|---|
| [assistments_model.py](src/assistments/assistments_model.py) | The base models: `xKTGNNModel`, `GRUModel`, `xKTGNNWithConcepts`, `GRUModelWithRGCN`, `GRUModelWithRGCNIn`, plus the RGCN layers and helpers. Per-topic input is `[exposure, hints, correct]`. |
| [assistments_answer.py](src/assistments/assistments_answer.py) | Answer-scoring heads (`AnswerScorerGNN`, `AnswerScorerDeepSet`, `AnswerScorerCopy`) and the `QuizRankingWrapper` that puts a head on a base model. Slot 0 = incorrect, slot 1 = correct. |
| [optuna_parallel.py](src/assistments/optuna_parallel.py) | Shared Optuna driver: multi-seed trials run in a pool of worker processes pinned to GPU slots. Provides the §4.8 options. |

#### Preprocessing

| Script | Purpose | Options |
|---|---|---|
| [preprocess_assistments.py](src/assistments/preprocess_assistments.py) | Raw CSV → `traces.pt` (dense per-skill traces) and `matching.pt`. Required by every model. | §4.9: `--data`, `--output-dir`, `--keep-scaffolding`, `--filter` |
| [gkt_preprocess.py](src/assistments/gkt_preprocess.py) | Raw CSV → `gkt_traces.pt`: the bare (skill, correct) sequences GKT needs. Also builds the transition graph used as the derived prerequisite graph. | §4.9: `--data`, `--output-dir`, `--keep-scaffolding`, `--filter` |
| [preprocess_saint_plus.py](src/assistments/preprocess_saint_plus.py) | Raw CSV → `saint_plus_traces.pt` (exercise id, skill as the exercise category, correctness). ASSISTments has neither of SAINT+'s temporal features. | §4.9: `--data`, `--output-dir`, `--keep-scaffolding`, `--filter` |
| [preprocess_assistments_ood.py](src/assistments/preprocess_assistments_ood.py) | Writes `ood_split.pt`, the 70/20/10 split used by every `--ood` run. | §4.9: `--data`, `--keep-scaffolding`, `--filter`; `--num-students N` **(required)**; `--output PATH` (`data/assistments/ood_split.pt`); `--seed N` (42) |
| [filter_assistments.py](src/assistments/filter_assistments.py) | Shows what the exposure filter would keep: drops traces with any timestep above `--max-exposures` and prints statistics on the rest. Writes nothing. | `--data`, `--keep-scaffolding`, `--max-exposures N` (10) |
| [assistments_length_stats.py](src/assistments/assistments_length_stats.py) | Counts training-split traces by length bucket (<50, 50–100, 100–150, >150). | `--num-students`, `--traces-path` |

#### Training

**[assistments_train.py](src/assistments/assistments_train.py)**: trains the xKTGNN base model
(mastery prediction).
Options: §4.1 (all), §4.3 (*A train* column and the graph options), §4.4 (`--balance`, `--beta`,
`--focal`, `--focal-gamma`). It has no options of its own beyond these. Default save path is
`data/models/assistments/assistments_base.pt`; `--with-concepts`, `--gru-only` and `--ood` change
it.

**[assistments_answer_train.py](src/assistments/assistments_answer_train.py)**: trains an
answer-scoring head on a pretrained `assistments_train.py` model, optionally fine-tuning or
training the base too.
Options: §4.1, §4.3 (*A ans*), §4.4 (all except `--proportion` and `--l-plus`), §4.5. Its own
options:

| Option | Meaning | Default |
|---|---|---|
| `--scorer-type {gnn,deepset,copy}` | Head type: two-layer GCN, two-layer Deep Set, or a zero-parameter baseline that copies the queried topic's logit. | `gnn` |
| `--norm-input` | After clipping at 20 and log1p, divide exposure and hints by their training-split nonzero standard deviation. | off |
| `--max-seq-len N` | Note: here it caps **validation** traces only; training uses whole traces and test is uncapped. | 200 |

**[assistments_dkt_plus.py](src/assistments/assistments_dkt_plus.py)**: trains the DKT+ baseline (an LSTM).
Options: §4.1, plus `--hidden-size N` (100), `--dropout X` (0.2) and `--lambda-r/-w1/-w2` (§4.4).

**[gkt.py](src/assistments/gkt.py)**: trains the GKT baseline on `gkt_traces.pt`.
Options: §4.1, `--prerequisite-path` and `--transition-threshold` (§4.3), plus:

| Option | Meaning | Default |
|---|---|---|
| `--embed-size N` / `--hidden-size N` / `--mlp-hidden-size N` | GKT layer sizes. | 16 / 16 / 16 |
| `--dropout X` | Dropout. | 0.5 |
| `--adjacency-source {transition,prerequisite}` | `transition`: GKT's statistics-based transition graph, built from the training split only. `prerequisite`: the same graph the base model uses (external if `--prerequisite-path` is given, otherwise thresholded transitions). | `transition` |

**[assistments_saint_plus.py](src/assistments/assistments_saint_plus.py)**: trains SAINT
(SAINT+ without its temporal features) on `saint_plus_traces.pt`.
Options: §4.1 (`--max-seq-len` is the window size, default 100), plus:

| Option | Meaning | Default |
|---|---|---|
| `--split {shared,recency}` | `shared`: the same split as every other model here (comparable results). `recency`: the paper's protocol, where the most recent students are the test set. Not allowed with `--ood`. | `shared` |
| `--num-test-students N` | Test-set size under `--split recency`. | 400 |
| `--stride N` | Step between one student's windows. | `--max-seq-len` (no overlap) |
| `--warmup-steps N` | LR warm-up steps. | 4000 |
| `--d-model N` (alias `--hidden-size`) | Model width. | 512 |
| `--num-heads N` / `--num-layers N` | Attention heads / encoder-decoder layers. | 8 / 4 |
| `--d-ff N` | Feed-forward width (`0` = 4 × d-model). | 0 |
| `--dropout X` | Dropout. | 0.0 |

#### Hyperparameter search

| Script | Purpose | Options |
|---|---|---|
| [gkt_optuna.py](src/assistments/gkt_optuna.py) | Optuna search over `gkt.py`: lr, l2, batch size, the three layer sizes ∈ {8,16,32} and dropout. Saves only the study results; retrain with `gkt.py` afterwards. | every `gkt.py` option (fixed for the whole study) + §4.8 |
| [assistments_answer_optuna.py](src/assistments/assistments_answer_optuna.py) | Optuna search over `assistments_answer_train.py`: lr, l2 and batch size; dropout under `--train-base/--full-train/--scratch`; hidden size and layer counts under `--scratch`; the λs under `--steadiness`. Maximizes AUC under `--maximize`. | every `assistments_answer_train.py` option + §4.8 |

#### Evaluation

**[assistments_test.py](src/assistments/assistments_test.py)**: evaluates the answer model, GKT,
DKT+ and SAINT+ side by side on one shared test split, and checks that every model's split is the
same one.
Options: §4.6 and its per-model groups, `--num-students`, `--traces-path`, `--gkt-traces-path`,
`--saint-traces-path`, the graph options of §4.3, and in the answer-model group the *A test*
column of §4.3, `--scorer-type`, and `--balance`, `--beta`, `--focal`, `--focal-gamma`,
`--logit-lambda`, `--eps` (to reproduce the training loss). Its own options:

| Option | Meaning | Default |
|---|---|---|
| `--max-seq-len N` | Cap test traces (`0` = uncapped, as the training scripts test; makes GKT slow). | 0 |
| `--all-steps` | Also score the t=0 predictions of the answer model and SAINT+ (GKT/DKT+ have none, so this breaks cross-model comparability). | off |
| `--half` | For `--half` checkpoints: score only the latter half of each test trace. | off |
| `--clamp-max X` | Clamp inputs to at most X before log1p, as answer training does (`0` disables it). | 20.0 |
| `--train-max-seq-len N` | The `--max-seq-len` the answer model was trained with, used only to reproduce `--balance` weights. | 200 |

---

### 5.3 `src/junyi/`

The Junyi Academy pipeline. Junyi has a real topic prerequisite graph (`prerequisite.pt`) and a
time feature (dt, the hours since the previous interaction).

#### Library modules (no command line)

| File | Purpose |
|---|---|
| [junyi_model.py](src/junyi/junyi_model.py) | Base models (`xKTGNNModel`, `GRUModel`, `xKTGNNWithConcepts`, `GRUModelWithRGCN`), RGCN layers, logit soft-cap. Per-topic input is `[exposure, hints, correct, dt]`. |
| [junyi_answer.py](src/junyi/junyi_answer.py) | Answer heads (`AnswerScorerGNN`, `AnswerScorerDeepSet`, `AnswerScorerCopy`, `AnswerScorerSoftmin`) and `QuizRankingWrapper`. |

#### Preprocessing

| Script | Purpose | Options |
|---|---|---|
| [preprocess_junyi.py](src/junyi/preprocess_junyi.py) | Raw tables → `traces.pt`, `matching.pt`, `prerequisite.pt`. | §4.9: `--exercise-table`, `--problem-log`, `--output-dir`, `--filter` |
| [gkt_preprocess.py](src/junyi/gkt_preprocess.py) | Raw tables → `gkt_traces.pt` (topic, correct) sequences. | same as above |
| [preprocess_saint_plus.py](src/junyi/preprocess_saint_plus.py) | Raw tables → `saint_plus_traces.pt` (exercise, category, correctness, elapsed time, lag time) and prints time statistics. | same as above |
| [preprocess_junyi_ood.py](src/junyi/preprocess_junyi_ood.py) | Writes the `--ood` split `ood_split.pt`. | `--exercise-table`, `--problem-log`, `--filter`; `--num-students N` **(required)**; `--output PATH` (`data/junyi/ood_split.pt`); `--seed N` (42) |
| [filter_junyi.py](src/junyi/filter_junyi.py) | Shows what the exposure filter would keep and prints statistics (including inter-interaction gaps). | `--exercise-table`, `--problem-log`, `--max-exposures N` (10) |
| [junyi_length_stats.py](src/junyi/junyi_length_stats.py) | Counts training-split traces by length bucket. | `--num-students`, `--traces-path` |
| [junyi_baselines.py](src/junyi/junyi_baselines.py) | Non-neural ceiling check straight from `problem_log.csv` (majority class, topic/exercise marginals, logistic regression), to see how much AUC topic-level vs. exercise-level information can give. | `--exercise-table`, `--problem-log`, `--max-seq-len N` (200), `--max-users N` (random subsample; all), `--seed N` (1234) |

#### Training

**[junyi_train.py](src/junyi/junyi_train.py)**: trains the xKTGNN base model on the
ground-truth prerequisite graph.
Options: §4.1, §4.3 (*J train* column and the graph options), §4.4 (`--balance`, `--beta`,
`--focal`, `--focal-gamma`). It has no options of its own.

**[junyi_answer_train.py](src/junyi/junyi_answer_train.py)**: trains an answer head on a
pretrained `junyi_train.py` model.
Options: §4.1, §4.3 (*J ans*), §4.4 (all), §4.5. Its own options:

| Option | Meaning | Default |
|---|---|---|
| `--scorer-type {gnn,deepset,copy,softmin}` | Head type; `softmin` = a learned bias plus n × (soft minimum of the concept logits). | `gnn` |
| `--tau X` | log τ of the softmin head. | 0.0 |
| `--propagate` | With `softmin`: take the soft minimum over the queried topic **and** all its transitive prerequisites. Saved to a separate path. | off |
| `--min-steps N` | Drop training students with fewer than N interactions (`0` = off). | 0 |
| `--to-ones` | Binarize exposure and hint counts to 0/1. | off |
| `--log-vals` | log(1+x) of exposure and hints (after clipping at 20). | off |
| `--norm-time` | log(1+dt) of the time feature. | off |
| `--norm-input` | Divide exposure, hints and dt by their training-split nonzero standard deviation. | off |

Use the same input-transform flags (`--to-ones`, `--log-vals`, `--norm-time`, `--norm-input`,
`--half`) as the base checkpoint was trained with.

**[junyi_dkt_plus.py](src/junyi/junyi_dkt_plus.py)**: trains the DKT+ baseline. Options: §4.1
(no `--patience`), `--hidden-size` (100), `--dropout` (0.2), `--lambda-r/-w1/-w2`.

**[gkt.py](src/junyi/gkt.py)**: trains the GKT baseline. Options: §4.1, `--prerequisite-path`,
`--embed-size/--hidden-size/--mlp-hidden-size` (16), `--dropout` (0.5),
`--adjacency-source {transition,prerequisite}` (`prerequisite` = the ground-truth graph), plus:

| Option | Meaning | Default |
|---|---|---|
| `--norm {batch,layer,none}` | Normalization in GKT's MLPs. `batch` is the paper's; `layer`/`none` are faster. | `batch` |
| `--no-length-buckets` | Random training batches instead of length-bucketed ones (slower). | bucketed |

**[junyi_saint_plus.py](src/junyi/junyi_saint_plus.py)**: trains SAINT+ with both temporal
features. Options: the same as `assistments_saint_plus.py` (`--num-test-students` default
10000; `--d-model` has no `--hidden-size` alias here), plus:

| Option | Meaning | Default |
|---|---|---|
| `--elapsed-embedding {continuous,categorical}` | Elapsed-time embedding (paper §4.2.1). | `continuous` |
| `--lag-embedding {continuous,categorical}` | Lag-time embedding (paper §4.2.2). | `categorical` |

#### Evaluation

**[junyi_test.py](src/junyi/junyi_test.py)**: evaluates the answer model, GKT, DKT+ and SAINT+
on one shared Junyi test split. Its options are those of `assistments_test.py`, minus
`--transition-threshold`, `--forget-gate`, `--no-correct`, `--no-global` and
`--base-hidden-size`, plus the Junyi answer-model options (`--scorer-type` including `softmin`,
`--propagate`, `--hidden-size`, `--gru-layers`, `--gnn-layers`, `--mlp-layers`, `--gnn-out`,
`--no-layernorm`, `--no-gnn-bias`, `--logit-softcap`, `--gkt-edge`, `--to-ones`, `--log-vals`,
`--norm-time`, `--norm-input`, `--proportion`), and:

| Option | Meaning | Default |
|---|---|---|
| `--min-steps N` | Also report metrics separately for cold-start (step < N) and warm-start interactions. Doesn't filter any students. | off |

---

### 5.4 `src/ednet/`

The EdNet-KT3 pipeline, ported from `xktsim/`. Concepts are tags; there are no misconceptions, no
student profile and no ground-truth knowledge state, so the only task is predicting quiz answers.

#### Library modules (no command line)

| File | Purpose |
|---|---|
| [ednet_model.py](src/ednet/ednet_model.py) | `xKTGNNModel` / `GRUModelWithRGCN` for a single node type (tags), and the §4.7 option group. |
| [ednet_answer.py](src/ednet/ednet_answer.py) | `SoftminScorer` and `QuizRankingWrapper`. Only the softmin head is ported. |

#### Scripts

| Script | Purpose | Options |
|---|---|---|
| [preprocess_ednet.py](src/ednet/preprocess_ednet.py) | KT3 logs + Contents → `data/ednet/*.pkl` (students, tag co-occurrence graph, quiz bank). | `--kt3-dir` (`data/ednet/KT3`), `--contents-dir` (`data/ednet/contents`), `--num-students N` (1000; `0` = all), `--max-steps N` (keep only the first N steps; whole trace), `--cooc-min-count N` (questions two tags must share to be joined; 1), `--seed N` (42) |
| [preprocess_ednet_ood.py](src/ednet/preprocess_ednet_ood.py) | Builds the 70/20/10 OOD split (test students quiz tags train/valid never see) → `students_ood.pkl`, `ood_split.pkl`. | Same as above, plus `--pool-factor N` (read N × `--num-students` candidates to choose from; raise it if the split can't be made; 3) |
| [ednet_answer_train.py](src/ednet/ednet_answer_train.py) | Trains a xKTGNN base **and** its softmin head together from scratch (there is no ground truth to pretrain on). | §4.7; `--ood`, `--num-students`, `--min-steps`, `--max-steps`, `--no-length-buckets`, `--tau` (§4.2); `--model-type {xKTGNN}`, `--head {softmin}`, `--lr` (head, 0.01), `--base-lr` (default = `--lr`), `--l2` (0.0), `--epochs` (500), `--batch-size`/`--eval-batch-size` (5), `--patience` (10), `--dropout` (0.2), `--l-plus` (§4.4), `--model-path` |
| [gkt.py](src/ednet/gkt.py) | GKT baseline. Also the home of `add_shared_args` and the data helpers the other EdNet scripts import. | §4.2 (EdNet column); `--embed-size/--hidden-size/--mlp-hidden-size` (16), `--dropout` (0.5), `--compile` (`torch.compile` the per-timestep body) |
| [dkt_plus.py](src/ednet/dkt_plus.py) | DKT+ baseline. | §4.2; `--hidden-size` (100), `--dropout` (0.2), `--lambda-r/-w1/-w2` |
| [saint_plus.py](src/ednet/saint_plus.py) | SAINT+ baseline with both temporal features. Runs on whole traces. | §4.2; `--d-model`/`--hidden-size` (64), `--num-heads` (4), `--num-layers` (2), `--d-ff` (0 = 4 × d-model), `--dropout` (0.1), `--elapsed-embedding` (`continuous`), `--lag-embedding` (`categorical`) |
| [ednet_test.py](src/ednet/ednet_test.py) | Evaluates the four models on one shared split (quiz-answer pick accuracy, cross-entropy, AUC). | §4.6 (no `--diagnostic-threshold`) and its groups; §4.7 for the answer model; `--train-frac/--valid-frac` (must match training), `--ood`, `--num-students`, `--max-steps`, `--min-steps` (cold/warm-start breakdown), `--model-type`, `--head`, `--answer-model-path`; SAINT+ group without `--saint-stride` |

---

### 5.5 `src/xktsim/`

The synthetic dataset. Simulated students over the CS1 Compendium concept graph (misconceptions
and "spheres") get exposures, feedback, forgetting and quizzes. Because the true knowledge state
is known, models are scored on both the **knowledge state** and the **quiz answers**.

#### Library modules (no command line)

| File | Purpose |
|---|---|
| [concept_space.py](src/xktsim/concept_space.py) | The concept space every xktsim script shares: which CS1 Compendium matrices are used, the concept ordering (misconceptions first, then spheres in prerequisite order), and the data/checkpoint directories. Defines `--cs1c`, which it reads from `sys.argv` **at import time** because other modules build constants from it. |
| [xktsim_model.py](src/xktsim/xktsim_model.py) | Every base architecture: `GRUModel`, `GRUHMMModel`, `TransformerModel`, `TransformerHMMModel`, `RGCNOnlyModel`, `RGCNLSTMModel`, `xKTGNNOutModel`, `xKTGNNModel`, plus `ConstraintCRF`/`CRFWrapper` and the §4.7 option group. |
| [xktsim_answer.py](src/xktsim/xktsim_answer.py) | Answer heads (`QuizAnswerScorer`, `ProductScorer`, `SoftminScorer`, `GCNScorer`) and wrappers (`QuizRankingWrapper`, `QuizRankingWrapperGNN`, `QuizRankingWrapperGNNGroundTruth`). |

#### Data generation

| Script | Purpose | Options |
|---|---|---|
| [generate_xktsim.py](src/xktsim/generate_xktsim.py) | Generates the synthetic dataset (100 students × 32 timesteps) into `data/xktsim/` (`*_post.pkl` inputs and labels, an in-distribution and an OOD quiz bank, `concept_space.pkl`). | `--cs1c`: use the full (unsuffixed) matrices and draw each quiz's questions from the real CS1C question/answer matrices (only questions whose answers match spheres the students have seen by then); writes to `data/xktsim_cs1c/`. |
| [generate_decay.py](src/xktsim/generate_decay.py) | An older generator variant with exponential forgetting decay (half-life of 3 timesteps), without the quiz-answer simulation. Writes `*_decay.pkl` files to `data/xktsim/`. | none |
| [diagnose_quiz.py](src/xktsim/diagnose_quiz.py) | Reruns `generate_xktsim`'s pipeline up to the quiz simulation and reports, per quiz, why simulated answers are rarely correct: structurally impossible answers, eligibility rates, "I don't know" rates, and which concepts block the correct answer. | none |

#### Training

| Script | Purpose | Options |
|---|---|---|
| [xktsim_train.py](src/xktsim/xktsim_train.py) | Pretrains the xKTGNN base model on the knowledge-state labels. | §4.7, `--cs1c`; `--no-profile` (save to `xktsim_no_profile.pt`), `--model-path` (`data/models/xktsim/xktsim.pt`), `--dropout` (0.2), `--batch-size` (5), `--lr` (0.01), `--l2` (0.0), `--epochs` (200) |
| [xktsim_answer_train.py](src/xktsim/xktsim_answer_train.py) | Trains an answer head on a frozen pretrained base model (optionally unfreezing it). | §4.7, `--cs1c`, and the options below |
| [xktsim_crf.py](src/xktsim/xktsim_crf.py) | Trains a `CRFWrapper`'s pairwise constraint potentials on top of a frozen pretrained GRU model (fixed config: 100 epochs, lr 0.001). | `--cs1c` |
| [gkt.py](src/xktsim/gkt.py) | GKT baseline; also defines `add_shared_args` and the data helpers the other baselines import. | §4.2 (xktsim column); `--embed-size/--hidden-size/--mlp-hidden-size` (16), `--dropout` (0.5), `--compile` |
| [dkt_plus.py](src/xktsim/dkt_plus.py) | DKT+ baseline. | §4.2; `--hidden-size` (100), `--dropout` (0.2), `--lambda-r` (0.1), `--lambda-w1` (0.003), `--lambda-w2` (3.0) |
| [saint_plus.py](src/xktsim/saint_plus.py) | SAINT baseline (no temporal features, which the generator can't supply). | §4.2 (lr 0.001); `--d-model`/`--hidden-size` (64), `--num-heads` (4), `--num-layers` (2), `--d-ff` (0 = 4 × d-model), `--dropout` (0.1) |

**`xktsim_answer_train.py` options**

| Option | Meaning | Default |
|---|---|---|
| `--model-type {GRU,RGCNOnly,xKTGNN,RGCNLSTM,xKTGNNOut,Transformer,TransformerHMM}` | Architecture of the pretrained base (must match how it was trained). | `xKTGNN` |
| `--head {scorer,gnn,gnn-gt,product,softmin}` | `scorer`: closed-form `QuizAnswerScorer`. `gnn`: learned GCN fed the base model's predicted knowledge state. `gnn-gt`: the same GCN fed the **true** labels, with no base model. `product`: soft product of probabilities with a learned "I don't know" bias. `softmin`: soft minimum of an answer's concept logits × concept count. | `scorer` |
| `--tau X` | log τ for `softmin`. | 0.0 |
| `--lr X` / `--base-lr X` | AdamW learning rate for the head / for the base model. | 0.01 / = `--lr` |
| `--l2 X` | Weight decay. | 0.0 |
| `--epochs N` / `--batch-size N` / `--patience N` | Training loop. | 500 / 5 / 10 |
| `--unfreeze-base` | Train the base model with the head (`gnn`, `product`, `softmin`; `scorer` only with `--base-loss`). Saves the base as `*_base.pt`. | off |
| `--base-loss` | Also train the base model on `xktsim_train`'s masked BCE (implies `--unfreeze-base`; not with `gnn-gt`). | off |
| `--no-profile` | Drop the student profile; loads `xktsim_no_profile.pt` and saves with `_no_profile`. | off |
| `--scratch` | Train the base model from random initialization (implies `--unfreeze-base`); saves with `_scratch`. | off |
| `--dropout X` | Base-model dropout (only matters when the base model trains). | 0.0 |
| `--base-model-path PATH` | Pretrained base checkpoint (never written to). | `data/models/xktsim/xktsim.pt` |
| `--model-path PATH` | Head save path. | per head: `xktsim_answer{,_gnn,_gnn_gt,_product,_softmin}.pt` |

#### Evaluation

**[xktsim_test.py](src/xktsim/xktsim_test.py)**: evaluates the answer model, GKT, DKT+, SAINT+
and the **`prod-gt`** oracle (which scores answers from the ground-truth labels) on one shared
test split, on both the knowledge state (per concept, split into misconceptions and spheres) and
the quiz answers.
Options: §4.6 and its per-model groups (`--gkt/--dkt/--saint-answer-head {product,softmin}`,
`--saint-num-heads`), §4.7 for the answer model, `--cs1c`, `--train-frac/--valid-frac`
(must match training), `--diagnostic-threshold`, plus:

| Option | Meaning | Default |
|---|---|---|
| `--no-profile` | Test the `_no_profile` checkpoints of every model. | off |
| `--ood` | Score quizzes on the **out-of-distribution question bank** (unseen questions, same rules) instead of the training bank. Knowledge-state results don't change. | off |
| `--roc-path PATH` | Base path for the two plots: `_knowledge` (knowledge state) and `_answers` (quiz picks) are inserted before the extension. | `plots/xktsim_test_roc.png` (`_cs1c` / `_ood` inserted under those flags) |
| `--model-type`, `--head` | Answer-model architecture and head (as in `xktsim_answer_train.py`). | `xKTGNN`, `scorer` |
| `--base-source {pretrained,fine-tuned}` | Use `xktsim_train.py`'s checkpoint, or the `*_base.pt` saved under `--unfreeze-base/--base-loss`. | `pretrained` |
| `--scratch` | The answer model was trained with `--scratch`: load its `_scratch` head and base. | off |
| `--answer-model-path`, `--base-model-path` | Override the checkpoint paths. | from `--head` / `--base-source` |
| `--prod-gt-idk-bias X` | The oracle's fixed "I don't know" score. Any value in (0, 1) reproduces the simulator's eligibility rule exactly. | 0.5 |
