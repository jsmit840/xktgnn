"""Evaluate the four Junyi knowledge-tracing models on one shared test set.

Loads and tests, side by side:
  - the answer-scoring model of junyi_answer_train.py (a QuizRankingWrapper's
    scorer head on top of a junyi_train.py xKTGNNModel base),
  - the GKT model of gkt.py (GKTModel),
  - the DKT+ model of junyi_dkt_plus.py (DKTPlusModel),
  - the SAINT+ model of junyi_saint_plus.py (SaintPlus).

WHY THE FOUR SPLITS ARE THE SAME
--------------------------------
All four training scripts derive their split with the same call,
junyi_train.select_and_split_students(students, num_students), which sorts
students.keys(), shuffles with the fixed SEED, truncates to num_students, and
cuts at TRAIN_FRAC/VALID_FRAC. It therefore depends on nothing but the *set*
of student ids (not their insertion order) and --num-students.
(junyi_saint_plus.py can also be run with the paper's own recency split,
--split recency; a checkpoint trained that way is NOT comparable here and this
script assumes the default shared split.)

junyi_answer_train.py and junyi_dkt_plus.py both read that set from
traces.pt (preprocess_junyi.build_traces); gkt.py reads it from gkt_traces.pt
(gkt_preprocess.build_sequences); junyi_saint_plus.py reads it from
saint_plus_traces.pt (preprocess_saint_plus.build_sequences). Those three are
built by different scripts but from the *same* rows: each loads the problem
log against the same exercise table, drops exactly the rows whose exercise is
not in it, sorts by (user_id, time_done) with the same stable sort, then
groups the result with groupby("user_id"), and none applies any student-level
filter by default (no minimum trace length, no subsampling). So the three
files' student id sets are identical, their per-student rows are in the same
order, and the four models' train/valid/test splits coincide for any given
--num-students. (preprocess_saint_plus.py's --filter would break this; the
check below catches it.)

verify_shared_split() re-checks this at runtime rather than trusting the
argument above, and aborts if the id sets or the derived splits ever
diverge (e.g. because one of the .pt files was regenerated from a different
problem log).

WHY THE PREDICTIONS ARE MADE COMPARABLE
---------------------------------------
Same students is necessary but not sufficient -- the four models are scored
against slightly different sets of interactions:

  - GKT and DKT+ both predict the *next* interaction: their output at step t
    is scored against interaction t+1, so per student with T interactions
    they produce predictions for interactions 1 .. T-1.
  - The answer model is scored against interaction t itself, but
    xKTGNNModel.hidden_states shifts its output first ("predictions at t use
    the hidden state from t-1"), so it also predicts an interaction from
    strictly earlier ones -- it just additionally covers interaction 0, from
    the learned initial hidden state alone.
  - SAINT+ is likewise scored against interaction t itself, and is causal by
    construction: its decoder input is the *shifted* response sequence
    [S^e, R_1, ..., R_{T-1}], so the prediction at t sees exercise t but only
    responses strictly before it. Like the answer model it therefore also
    covers interaction 0, there from the start token S^e alone.

Those extra t=0 predictions are a genuinely different (history-free) problem,
and including them would score the answer model and SAINT+ on instances the
other two never see. By default this script therefore drops them, so all four
models are measured on exactly the interactions 1 .. T-1 of exactly the same
students. Pass --all-steps to keep them (the answer model and SAINT+ then have
more instances than GKT/DKT+, and the cross-model agreement section is
skipped; --all-steps with *only* those two selected stays aligned).

THE ONE ASYMMETRY --all-steps DOES NOT COVER
--------------------------------------------
SAINT+ has a fixed attention window (100 steps in the paper, and whatever the
checkpoint's positional embedding table says here), so
junyi_saint_plus.build_windows cuts each student into consecutive windows and
restarts the shifted response sequence from S^e in every one of them. The
first interaction of the *second* window is therefore predicted with no
history at all, even though it sits at step 100 of the student's trace and the
recurrent models reach it carrying everything before it. Those positions stay
in the comparison -- they are real predictions the model makes, on the same
interactions -- but SAINT+'s numbers on long traces are held back by them, and
the per-step error breakdown will show it. Pass --saint-stride < the window to
score each interaction from the window that gives it the most history instead
(the collector keeps, per interaction, the copy with the deepest in-window
context); that departs from the training script's own protocol, so the native
loss it reports is no longer the one that script prints.

After collection every model's instances are sorted into a canonical
(student_id, step) order and the label vectors are compared across models;
a mismatch aborts rather than silently reporting incomparable numbers.

INPUT NORMALIZATION
-------------------
The answer model is fed through junyi_answer_train.main()'s exact
preprocessing, through the same junyi_answer_train.preprocess_students:
--to-ones, then exposure/hints (not dt) clipped to --clamp-max, then
--log-vals/--norm-time, then every NORMALIZED_FIELDS tensor (exposure/hints/dt)
max-normalized by the *training* split's maximum
(junyi_train.compute_column_scales/normalize_students), uniformly across all
splits, then --norm-input. Those flags do not change the state_dict, so they
must be passed to match training or the inputs differ silently. Note that junyi_train.py's own main() normalizes
but does *not* clamp; this script follows junyi_answer_train.py, since that is
what the checkpoint being loaded was trained under.

GKT, DKT+ and SAINT+ read no normalized field -- GKT reads gkt_traces.pt's raw
(concept, correct) sequences, SAINT+ reads saint_plus_traces.pt's own
(exercise, correct, elapsed, lag) sequences, and DKT+ reads only
exposure.argmax (invariant to the positive rescaling) and labels_correct
(never normalized). They are nevertheless collected *before* the in-place
normalization, so the ordering is not load-bearing.

LOSSES REPORTED
---------------
Two per model, because the four train against different objectives:

  - "native": exactly the loss that model's own training script prints for
    the test split (answer_cross_entropy_loss with its --balance/--focal/
    --logit-lambda/--eps weighting; gkt.loss_func; junyi_dkt_plus.loss_func
    with its four terms), accumulated over that script's own mask -- i.e.
    including the answer model's t=0 instances, whatever --all-steps says, so
    the number stays directly comparable to the training log.
  - "comparable BCE": plain unweighted binary cross-entropy of P(correct) on
    the shared, aligned instance set. This is the one to compare across
    models; accuracy/AUC/F1 are computed on that same set.

SAINT+'s native loss is already a plain BCE (junyi_saint_plus.loss_func), so
its two numbers differ only by which instances they cover: the native one is
over every non-padded window position, including the per-window t=0 the
comparable set drops.

A caveat inherited from the preprocessing, affecting ~0.24% of rows: a log row
with count_attempts == 0 produces an all-zero exposure row, so the
exposure.argmax used by the answer model and DKT+ resolves it to topic 0
rather than the true topic. GKT reads gkt_traces.pt's concept index directly,
and SAINT+ saint_plus_traces.pt's per-row topic, so both are unaffected.
Labels come from the log's `correct` column in every file and are identical
regardless, so the metrics are still scored against the same targets.

--half
------
For checkpoints trained with --half (on the first junyi_train.half_point
interactions of each training trace). Every model still reads each test
student's whole trace, but only interactions at step >= half_point(full trace
length) are scored, by every metric, diagnostic and native loss. The training
students' traces are cut to their first halves before the graphs, column
scales and class weights are rebuilt, as the training scripts did.

--min-steps (cold start vs. warm start)
---------------------------------------
Splits the scored instances by how much of the student's history precedes
them. An interaction at (0-based) step t has t earlier interactions; it is
"cold start" when t < --min-steps and "warm start" (the usual term in the
knowledge-tracing / recommender literature for predictions made once the
learner has an established history) when t >= --min-steps. Metrics are then
reported for three tasks on the same aligned instances:
  1. full trace -- every scored interaction (the headline numbers),
  2. cold start -- steps [0, min_steps),
  3. warm start -- steps [min_steps, T).
Steps that are never scored (t=0 without --all-steps, the first half under
--half) belong to neither subset, so the two always partition the full set.
"""

import argparse
import os
from collections import OrderedDict

import torch
import torch.nn.functional as F

torch.set_float32_matmul_precision('high')

from . import gkt as gkt_mod
from . import junyi_dkt_plus as dkt_mod
from . import junyi_saint_plus as saint_mod
from .gkt_preprocess import build_transition_graph
from .junyi_answer import (
    QuizRankingWrapper, SCORER_TYPES, build_answer_graph, CORRECT_SLOT,
)
from .junyi_answer_train import (
    default_answer_model_path,
    FINE_TUNED_MODEL_PATH, FINE_TUNED_MODEL_PATH_WITH_CONCEPTS,
    SCRATCH_MODEL_PATH, SCRATCH_MODEL_PATH_WITH_CONCEPTS,
    FINE_TUNED_MODEL_PATH_GRU_ONLY, SCRATCH_MODEL_PATH_GRU_ONLY,
    HIDDEN_SHAPE, BATCH_SIZE, GKT_TRACES_PATH,
    build_answer_tensors, compute_class_weights, compute_proportion_weights, answer_cross_entropy_loss, compute_auc,
    LOGIT_LAMBDA, EPS, gnn_out_path, preprocess_students, INPUT_CLAMP_MAX,
)
from . import junyi_model as junyi_model_mod
from .junyi_model import (
    xKTGNNModel, xKTGNNWithConcepts, GRUModel, GRUModelWithRGCN, TRUNCATED_BPTT_STEPS, LOGIT_SOFTCAP,
)
from .junyi_train import (
    build_graph, prerequisite_closure, select_and_split_students,
    NORMALIZED_FIELDS, NUM_RELATIONS, NUM_BASES, DROPOUT, MAX_SEQ_LEN,
    EFFECTIVE_NUM_BETA, FOCAL_GAMMA,
    MODEL_PATH as BASE_MODEL_PATH,
    MODEL_PATH_WITH_CONCEPTS as BASE_MODEL_PATH_WITH_CONCEPTS,
    MODEL_PATH_GRU_ONLY as BASE_MODEL_PATH_GRU_ONLY,
    TRACES_PATH, PREREQUISITE_PATH,
    GKT_EDGE_THRESHOLD, TRANSITION_MASS, TRANSITION_MIN_COUNT, gkt_edge_adjacency,
    half_point, halve_students, latter_half_mask, load_ood_split, ood_path,
)
from ..roc_plot import plot_roc_curves, suffixed

MODEL_NAMES = ("answer", "gkt", "dkt", "saint")

# The models whose output at step t is scored against interaction t, so that
# they also produce a (history-free) prediction for interaction 0. Every other
# model predicts the *next* interaction and starts at 1. Interaction 0 is
# dropped from all of them unless --all-steps -- see the module docstring.
FIRST_STEP_MODELS = ("answer", "saint")

# Models that read their own preprocessed traces file rather than traces.pt,
# mapped to (that file, the script that writes it) for verify_shared_split's
# error messages.
COMPANION_TRACES = {
    "gkt": ("gkt_traces.pt", "gkt_preprocess.py"),
    "saint": ("saint_plus_traces.pt", "preprocess_saint_plus.py"),
}

# Decision thresholds on P(correct) at which accuracy/precision/recall/F1 are
# reported. 0.5 is the threshold the training scripts themselves use
# implicitly (their `logit > 0` predictions); 0.25/0.75 bracket it to expose
# how much of the reported accuracy is threshold placement rather than
# ranking quality -- Junyi is heavily skewed towards correct answers, so a
# model can post a high accuracy at 0.5 purely by rarely predicting
# "incorrect".
THRESHOLDS = (0.25, 0.5, 0.75)

# Equal-width bins over P(correct) for the reliability/ECE table.
CALIBRATION_BINS = 10

# How many topics/students to list in the per-group error breakdowns.
TOP_K = 10

# Groups with fewer instances than this are excluded from the "worst error
# rate" listings -- a topic seen three times in the test split can trivially
# post a 100% error rate and would otherwise crowd out the real offenders.
MIN_GROUP_SUPPORT = 30


# ---------------------------------------------------------------------------
# Split verification
# ---------------------------------------------------------------------------

def verify_shared_split(traces_students, companions, num_students, ood=False):
    """Confirms the answer/DKT+ split (derived from traces.pt's students) and
    every companion file's split (gkt_traces.pt's, saint_plus_traces.pt's) are
    the same, and returns (train_ids, valid_ids, test_ids).

    `companions` maps a model name in COMPANION_TRACES to the student dict
    loaded from that model's own traces file; models not being evaluated are
    simply left out of it.

    select_and_split_students sorts the ids before shuffling with the fixed
    SEED, so the split is a pure function of the id *set* and num_students --
    it suffices to check that the files agree on that set, but the derived
    splits are compared element-wise anyway, since that is the property
    actually being relied on.

    Raises RuntimeError (rather than warning) on any divergence: every metric
    this script prints is a cross-model comparison that would be meaningless
    if the models had been trained and tested on different students.
    """
    train_ids, valid_ids, test_ids = select_and_split_students(traces_students, num_students, ood)
    traces_keys = set(traces_students.keys())

    for name, companion_students in companions.items():
        companion_file, builder = COMPANION_TRACES[name]
        companion_keys = set(companion_students.keys())

        if traces_keys != companion_keys:
            only_traces = len(traces_keys - companion_keys)
            only_companion = len(companion_keys - traces_keys)
            raise RuntimeError(
                f"traces.pt and {companion_file} disagree on the student population "
                f"({len(traces_keys)} vs {len(companion_keys)} students; {only_traces} only in "
                f"traces.pt, {only_companion} only in {companion_file}), so the answer/DKT+ "
                f"models and the '{name}' model were NOT trained on the same train/valid/test "
                f"split. Regenerate both with preprocess_junyi.py and {builder} from the "
                "same problem log before comparing them."
            )
        #end if

        if select_and_split_students(companion_students, num_students, ood) != \
                (train_ids, valid_ids, test_ids):
            raise RuntimeError(
                f"traces.pt and {companion_file} yield different train/valid/test splits despite "
                "identical student id sets -- select_and_split_students is no longer "
                "deterministic across the two, so the models are not comparable."
            )
        #end if
    #end for

    return train_ids, valid_ids, test_ids
#end verify_shared_split


# ---------------------------------------------------------------------------
# Instance bookkeeping
# ---------------------------------------------------------------------------
#
# Every collector returns an "instances" dict of parallel 1-D CPU tensors, one
# entry per scored (student, interaction) pair:
#   logit   float  -- the model's logit for P(this interaction is correct)
#   label   float  -- 0/1, whether the student actually answered it correctly
#   topic   long   -- the topic index the model was asked about
#   step    long   -- index of the *target* interaction within the student's
#                     (possibly truncated) trace
#   student long   -- the student's user_id
#   seq_len long   -- that student's full, untruncated trace length
# plus a scalar native loss.

INSTANCE_FIELDS = ("logit", "label", "topic", "step", "student", "seq_len")


def stack_instances(parts):
    """Concatenates a list of per-chunk instance dicts into one dict of 1-D
    tensors."""
    if not parts:
        return {field: torch.empty(0) for field in INSTANCE_FIELDS}
    #end if
    return {field: torch.cat([p[field] for p in parts]) for field in INSTANCE_FIELDS}
#end stack_instances


def canonicalize(instances):
    """Sorts instances into a deterministic (student_id, step) order so two
    models' instance arrays can be compared and aligned element-wise, despite
    each collector visiting students in its own length-sorted chunk order.

    Sorts on the single composite key student * stride + step (stride chosen
    to exceed every step index), which keeps the whole thing one int64
    torch.sort rather than a Python-level lexicographic sort over millions of
    pairs.
    """
    if instances["label"].numel() == 0:
        return instances
    #end if
    stride = int(instances["step"].max().item()) + 1
    key = instances["student"] * stride + instances["step"]
    order = torch.argsort(key)
    return {field: instances[field][order] for field in INSTANCE_FIELDS}
#end canonicalize


def unseen_step_instances(instances, unseen_steps):
    """The instances whose target interaction preprocess_junyi_ood.py marked
    as on a topic no train/valid student answers. unseen_steps: {user_id:
    (T,) bool}, from the OOD split. Matched on canonicalize's student * stride
    + step key."""
    stride = max([int(instances["step"].max()) + 1 if instances["step"].numel() else 0]
                 + [flags.shape[0] for flags in unseen_steps.values()])
    unseen_keys = torch.cat([sid * stride + flags.nonzero(as_tuple=True)[0] for sid, flags in unseen_steps.items()]
                            + [torch.empty(0, dtype=torch.long)])
    mask = torch.isin(instances["student"] * stride + instances["step"], unseen_keys)
    return {field: instances[field][mask] for field in INSTANCE_FIELDS}
#end unseen_step_instances


def cold_warm_instances(instances, min_steps):
    """Splits instances into (cold start, warm start): those whose target
    interaction has fewer than min_steps earlier interactions in the
    student's trace (step < min_steps), and the rest. See --min-steps in the
    module docstring."""
    cold = instances["step"] < min_steps
    return ({field: instances[field][cold] for field in INSTANCE_FIELDS},
            {field: instances[field][~cold] for field in INSTANCE_FIELDS})
#end cold_warm_instances


def assert_aligned(collected):
    """Checks that every collected model scored the exact same instances --
    same count, same (student, step) keys, same labels.

    This is the runtime counterpart to verify_shared_split: the split can be
    identical while the scored instance sets still differ (a different
    --max-seq-len, or one model's padding/validity convention shifting by a
    step), and averaging metrics over different instance sets would quietly
    produce incomparable numbers.
    """
    names = list(collected.keys())
    if len(names) < 2:
        return
    #end if

    reference = names[0]
    ref = collected[reference]["instances"]
    for name in names[1:]:
        other = collected[name]["instances"]
        if other["label"].numel() != ref["label"].numel():
            raise RuntimeError(
                f"Model '{name}' scored {other['label'].numel()} instances but '{reference}' "
                f"scored {ref['label'].numel()}. The models are not being evaluated on the "
                "same interactions -- check --max-seq-len and --all-steps."
            )
        #end if
        if not torch.equal(other["student"], ref["student"]) or not torch.equal(other["step"], ref["step"]):
            raise RuntimeError(
                f"Model '{name}' and '{reference}' scored a different set of "
                "(student, interaction) pairs."
            )
        #end if
        mismatch = int((other["label"] != ref["label"]).sum().item())
        if mismatch:
            raise RuntimeError(
                f"Model '{name}' and '{reference}' disagree on the ground-truth label for "
                f"{mismatch} instance(s), so their traces files were built from different "
                "problem logs."
            )
        #end if
    #end for
#end assert_aligned


def instances_aligned(collected, all_steps):
    """Whether the collected models are all scoring the same instance set.

    Without --all-steps they always are: interaction 0 is dropped from the
    FIRST_STEP_MODELS, leaving every model on interactions 1 .. T-1. With it,
    those models keep interaction 0 and the next-step models have no
    counterpart to it -- so the sets diverge only when both kinds are present.
    """
    if not all_steps:
        return True
    #end if
    has_first = any(name in collected for name in FIRST_STEP_MODELS)
    has_next = any(name in collected for name in MODEL_NAMES if name not in FIRST_STEP_MODELS)
    return not (has_first and has_next)
#end instances_aligned


def chunk_ranges(n, size):
    return [(start, min(start + size, n)) for start in range(0, n, size)]
#end chunk_ranges


def release_cuda_cache():
    """Returns a finished model's freed blocks to the CUDA allocator. Callers
    must drop their own references (`del model`) first -- this only reclaims
    what is already unreferenced. All four models are loaded in a single run
    here, unlike in the training scripts, so without this the earlier ones stay
    resident in the caching allocator while the next allocates."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    #end if
#end release_cuda_cache


def sort_ids_by_length(students, student_ids, length_key):
    """sort_by_trace_length, but parameterized by which field carries the
    sequence length -- traces.pt's students are keyed on "exposure",
    gkt_traces.pt's on "concept". Sorting before chunking means each chunk
    pads only to its own (similar) longest member; see
    junyi_train.sort_by_trace_length."""
    return sorted(student_ids, key=lambda sid: students[sid][length_key].shape[0])
#end sort_ids_by_length


def instance_metadata(chunk_ids, students, length_key, T, device, step_offset):
    """Per-(t, b) student / full-trace-length / target-step tensors matching a
    chunk's (T, B) prediction grid.

    step_offset is 0 when the model's output at t is scored against
    interaction t (the answer model) and 1 when it is scored against
    interaction t+1 (GKT, DKT+), so `step` always names the interaction being
    predicted regardless of the model's output convention.
    """
    B = len(chunk_ids)
    student = torch.tensor([int(sid) for sid in chunk_ids], dtype=torch.long, device=device)
    seq_len = torch.tensor(
        [students[sid][length_key].shape[0] for sid in chunk_ids], dtype=torch.long, device=device)
    step = torch.arange(T, device=device, dtype=torch.long).unsqueeze(1) + step_offset
    return student.unsqueeze(0).expand(T, B), seq_len.unsqueeze(0).expand(T, B), step.expand(T, B)
#end instance_metadata


# ---------------------------------------------------------------------------
# Per-model collectors
# ---------------------------------------------------------------------------

def collect_answer_model(wrapper, students, test_ids, num_topics, max_seq_len, edge_index,
                         edge_type, batch_size, device, drop_first_step=True,
                         class_weights=None, focal_gamma=None, logit_lambda=LOGIT_LAMBDA, eps=EPS,
                         half=False):
    """Runs junyi_answer_train.py's QuizRankingWrapper over the test split.

    Mirrors junyi_answer_train.evaluate_in_batches' chunking (length-sorted
    ids, per-chunk padding, one chunk on the GPU at a time), but keeps every
    per-instance prediction instead of only the aggregate.

    The scored quantity is answer_scores[..., CORRECT_SLOT]. INCORRECT_SLOT's
    score is a hardcoded 0 (see AnswerScorerGNN), so the two-slot softmax
    reduces to sigmoid of that value -- exactly the P(correct) the other two
    models produce, and exactly what answer_cross_entropy_loss puts through
    BCE-with-logits.

    drop_first_step masks out t=0, whose prediction comes from the learned
    initial hidden state alone and has no counterpart in GKT/DKT+ (see the
    module docstring). The native loss is accumulated over the *unmasked*
    mask either way, so it reproduces what junyi_answer_train.py prints.

    half: --half -- only latter-half steps are scored, native loss included
    (see the module docstring).
    """
    wrapper.eval()
    parts = []
    native_sum = 0.0
    native_weight = 0.0

    sorted_ids = sort_ids_by_length(students, test_ids, "exposure")

    with torch.no_grad():
        for start, end in chunk_ranges(len(sorted_ids), batch_size):
            chunk_ids = sorted_ids[start:end]
            sphere_b, question_b, chosen_b = build_answer_tensors(
                students, chunk_ids, num_topics, max_seq_len)
            if device.type == "cuda":
                sphere_b = sphere_b.pin_memory()
                question_b = question_b.pin_memory()
                chosen_b = chosen_b.pin_memory()
            #end if
            sphere_b = sphere_b.to(device, non_blocking=True)
            question_b = question_b.to(device, non_blocking=True)
            chosen_b = chosen_b.to(device, non_blocking=True)

            answer_edge_index = build_answer_graph(edge_index, question_b, num_topics)
            _, answer_scores, valid = wrapper(
                sphere_b, edge_index, edge_type, answer_edge_index, question_b)
            if half:
                valid = valid & latter_half_mask(
                    students, chunk_ids, "exposure", valid.shape[0]).to(device)
            #end if

            # Native loss over the model's own validity mask, weighted by
            # valid-step count exactly as evaluate_in_batches does.
            weight = valid.sum().item()
            if weight:
                native_sum += answer_cross_entropy_loss(
                    answer_scores, chosen_b, valid, class_weights=class_weights,
                    focal_gamma=focal_gamma, logit_lambda=logit_lambda, eps=eps).item() * weight
                native_weight += weight
            #end if

            scored = valid.clone()
            if drop_first_step and scored.shape[0] > 0:
                scored[0] = False
            #end if
            if not bool(scored.any()):
                continue
            #end if

            T = question_b.shape[0]
            student_g, seq_len_g, step_g = instance_metadata(
                chunk_ids, students, "exposure", T, device, step_offset=0)

            parts.append({
                "logit": answer_scores[..., CORRECT_SLOT][scored].float().cpu(),
                "label": chosen_b[scored].float().cpu(),
                "topic": question_b[scored].cpu(),
                "step": step_g[scored].cpu(),
                "student": student_g[scored].cpu(),
                "seq_len": seq_len_g[scored].cpu(),
            })
        #end for
    #end with

    return stack_instances(parts), native_sum / (native_weight + 1e-8)
#end collect_answer_model


def collect_dkt_plus(model, students, test_ids, max_seq_len, batch_size, device, lambdas, half=False):
    """Runs junyi_dkt_plus.py's DKTPlusModel over the test split, mirroring
    its evaluate_in_batches (length-sorted ids, per-chunk padding).

    The scored quantity is the l-loss's next-step prediction -- logits[t]
    gathered at concept[t+1] -- i.e. the actual knowledge-tracing task, not
    the r-loss reconstruction or the waviness terms. Its target is
    interaction t+1, hence step_offset=1.

    The native loss is junyi_dkt_plus.loss_func's full four-term objective,
    weighted by next_valid count exactly as that script's evaluate_in_batches
    does.

    half: --half -- only latter-half targets are scored, native loss included.
    """
    model.eval()
    parts = []
    native_sum = 0.0
    native_weight = 0.0

    sorted_ids = sort_ids_by_length(students, test_ids, "exposure")
    lambda_r, lambda_w1, lambda_w2 = lambdas

    with torch.no_grad():
        for start, end in chunk_ranges(len(sorted_ids), batch_size):
            chunk_ids = sorted_ids[start:end]
            concept_b, correct_b, valid_b = dkt_mod.build_padded_tensors(
                students, chunk_ids, max_seq_len)
            if device.type == "cuda":
                concept_b = concept_b.pin_memory()
                correct_b = correct_b.pin_memory()
                valid_b = valid_b.pin_memory()
            #end if
            concept_b = concept_b.to(device, non_blocking=True)
            correct_b = correct_b.to(device, non_blocking=True)
            valid_b = valid_b.to(device, non_blocking=True)

            scored = None
            if half:
                scored = latter_half_mask(students, chunk_ids, "exposure", concept_b.shape[0]).to(device)
            #end if

            logits = model(concept_b, correct_b)
            total, _, _, _, _ = dkt_mod.loss_func(
                logits, concept_b, correct_b, valid_b, lambda_r, lambda_w1, lambda_w2, scored=scored)

            next_concept, next_correct, next_valid = dkt_mod.next_step_targets(
                concept_b, correct_b, valid_b)
            if scored is not None:
                next_valid = next_valid & scored[1:]
            #end if
            next_logit = dkt_mod.gather_topic_logit(logits[:-1], next_concept)

            weight = next_valid.float().sum().item()
            if weight:
                native_sum += total.item() * weight
                native_weight += weight
            #end if
            if not bool(next_valid.any()):
                continue
            #end if

            T = next_concept.shape[0]
            student_g, seq_len_g, step_g = instance_metadata(
                chunk_ids, students, "exposure", T, device, step_offset=1)

            parts.append({
                "logit": next_logit[next_valid].float().cpu(),
                "label": next_correct[next_valid].float().cpu(),
                "topic": next_concept[next_valid].cpu(),
                "step": step_g[next_valid].cpu(),
                "student": student_g[next_valid].cpu(),
                "seq_len": seq_len_g[next_valid].cpu(),
            })
        #end for
    #end with

    return stack_instances(parts), native_sum / (native_weight + 1e-8)
#end collect_dkt_plus


def collect_gkt(model, students, test_ids, adjacency, max_seq_len, batch_size, device, half=False):
    """Runs gkt.py's GKTModel over the test split.

    Sorts by length and pads each chunk independently (the convention the
    other two scripts use; gkt.py's evaluate_in_batches gets the same effect
    by length-bucketing and trimming a pre-padded split). The predictions
    are identical -- padded steps are excluded by `valid` either way -- but
    GKTModel.forward runs one Python-level timestep per padded step, so
    padding an entire uncapped split up to its 20,000-interaction outlier
    costs an enormous amount of wasted compute.

    The scored quantity is the model's logit for target_concept[t] == the
    concept answered at t+1, hence step_offset=1.

    half: --half -- only latter-half targets are scored, native loss included.
    """
    model.eval()
    parts = []
    native_sum = 0.0
    native_weight = 0.0

    sorted_ids = sort_ids_by_length(students, test_ids, "concept")

    with torch.no_grad():
        for start, end in chunk_ranges(len(sorted_ids), batch_size):
            chunk_ids = sorted_ids[start:end]
            concept_b, correct_b, tgt_c_b, tgt_r_b, valid_b = gkt_mod.build_padded_tensors(
                students, chunk_ids, max_seq_len)
            if half:
                valid_b &= latter_half_mask(students, chunk_ids, "concept", valid_b.shape[0], step_offset=1)
            #end if
            if device.type == "cuda":
                concept_b = concept_b.pin_memory()
                correct_b = correct_b.pin_memory()
                tgt_c_b = tgt_c_b.pin_memory()
                tgt_r_b = tgt_r_b.pin_memory()
                valid_b = valid_b.pin_memory()
            #end if
            concept_b = concept_b.to(device, non_blocking=True)
            correct_b = correct_b.to(device, non_blocking=True)
            tgt_c_b = tgt_c_b.to(device, non_blocking=True)
            tgt_r_b = tgt_r_b.to(device, non_blocking=True)
            valid_b = valid_b.to(device, non_blocking=True)

            pred = model(concept_b, correct_b, tgt_c_b, adjacency)
            loss = gkt_mod.loss_func(pred, tgt_r_b, valid_b)
            target = tgt_r_b.float()

            weight = valid_b.float().sum().item()
            if weight:
                native_sum += loss.item() * weight
                native_weight += weight
            #end if
            if not bool(valid_b.any()):
                continue
            #end if

            T = concept_b.shape[0]
            student_g, seq_len_g, step_g = instance_metadata(
                chunk_ids, students, "concept", T, device, step_offset=1)

            parts.append({
                "logit": pred[valid_b].float().cpu(),
                "label": target[valid_b].float().cpu(),
                "topic": tgt_c_b[valid_b].cpu(),
                "step": step_g[valid_b].cpu(),
                "student": student_g[valid_b].cpu(),
                "seq_len": seq_len_g[valid_b].cpu(),
            })
        #end for
    #end with

    return stack_instances(parts), native_sum / (native_weight + 1e-8)
#end collect_gkt


def truncate_saint_students(students, student_ids, max_seq_len):
    """saint_plus_traces.pt's sequences capped to each student's earliest
    `max_seq_len` interactions -- the cap the other three collectors get for
    free from their build_padded_tensors/build_answer_tensors.

    junyi_saint_plus.build_windows reads the trace length off the tensors it
    is handed rather than taking a cap argument (its own --max-seq-len is the
    attention window, a different quantity), so the cap has to be applied to
    the sequences themselves. Returns a view-only dict restricted to
    `student_ids`; slicing shares storage, so nothing is copied.
    """
    if max_seq_len is None:
        return students
    #end if
    fields = ("exercise", "topic", "correct", "elapsed", "lag")
    return {
        sid: {field: students[sid][field][:max_seq_len] for field in fields}
        for sid in student_ids
    }
#end truncate_saint_students


def keep_deepest_context(instances, depth):
    """Drops duplicate (student, step) instances, keeping the one predicted
    from the most in-window history.

    Only overlapping windows (--saint-stride below the attention window) can
    produce duplicates: an interaction covered by several windows is scored
    once per window, at a different offset from that window's start token each
    time. `depth` is that offset, so the largest one is the copy with the most
    responses behind it -- and it is the only one worth reporting, since the
    shallower copies are the same model answering the same question with part
    of the history withheld.

    Returns (instances, num_dropped).
    """
    n = instances["label"].numel()
    if n == 0:
        return instances, 0
    #end if

    step_stride = int(instances["step"].max().item()) + 1
    depth_stride = int(depth.max().item()) + 1
    # Sort by (student, step, depth) via one composite int64 key, so each
    # (student, step) run is contiguous and ends on its deepest copy.
    key = instances["student"] * step_stride + instances["step"]
    order = torch.argsort(key * depth_stride + depth)
    sorted_key = key[order]

    last_of_run = torch.ones(n, dtype=torch.bool)
    last_of_run[:-1] = sorted_key[1:] != sorted_key[:-1]
    selected = order[last_of_run]

    return ({field: instances[field][selected] for field in INSTANCE_FIELDS},
            n - int(selected.numel()))
#end keep_deepest_context


def collect_saint_plus(model, students, test_ids, window, stride, max_seq_len, batch_size,
                       device, drop_first_step=True, half=False):
    """Runs junyi_saint_plus.py's SaintPlus over the test split.

    Mirrors that script's own evaluate(): the same build_windows cut of the
    split (so the native loss it reports is the "Test loss" that script
    prints) and the same run_model call, one batch of windows on the GPU at a
    time, but keeping every per-instance prediction rather than only the
    pooled score vector.

    Unlike the other three collectors the batch axis is *windows*, not
    students -- a student with 350 interactions and a 100-step window occupies
    four rows -- so the (student, step) of each prediction is recovered from
    plan_windows' spans rather than from the chunk's student list.
    plan_windows is called with exactly the arguments build_windows is given,
    which is what guarantees the spans line up with the rows.

    Scores interaction t from exercise t and responses 1..t-1 (the decoder's
    shifted input), so step_offset is 0 and drop_first_step masks the
    student's interaction 0 -- predicted from the start token S^e alone, with
    no counterpart in GKT/DKT+. Note that this drops only *global* step 0, not
    every window's first position; see the module docstring.

    half: --half -- only interactions in the latter half of the student's
    full trace are scored, native loss included (as
    junyi_saint_plus.latter_half_windows does for that script).
    """
    model.eval()
    parts = []
    native_sum = 0.0
    native_weight = 0.0

    scored_students = truncate_saint_students(students, test_ids, max_seq_len)
    spans = saint_mod.plan_windows(scored_students, test_ids, window, stride)
    windows = saint_mod.build_windows(
        scored_students, test_ids, model.num_exercises, window, stride)
    is_pad = windows[5]
    label = windows[6]

    num_windows = len(spans)
    begin = torch.tensor([span[1] for span in spans], dtype=torch.long)
    student = torch.tensor([int(span[0]) for span in spans], dtype=torch.long)
    # The student's full, untruncated trace length, as the other collectors
    # report it -- so it is read off `students`, not the capped view.
    seq_len = torch.tensor(
        [students[span[0]]["exercise"].numel() for span in spans], dtype=torch.long)

    # Per-row topic indices, sliced from the same spans; padded positions keep
    # a placeholder 0 and are never scored.
    topic = torch.zeros((num_windows, window), dtype=torch.long)
    for row, (student_id, span_begin, span_end) in enumerate(spans):
        topic[row, :span_end - span_begin] = scored_students[student_id]["topic"][span_begin:span_end]
    #end for

    position = torch.arange(window, dtype=torch.long).unsqueeze(0)
    depth_parts = []

    with torch.no_grad():
        for start, end in chunk_ranges(num_windows, batch_size):
            batch = tuple(t[start:end] for t in windows)
            if device.type == "cuda":
                batch = tuple(t.pin_memory() for t in batch)
            #end if
            logits, label_d, pad_d = saint_mod.run_model(model, batch, device)

            # Metadata stays on the CPU; only the mask crosses back to the GPU
            # to select the logits, so the two indexings walk the same (row,
            # position) order.
            step_b = begin[start:end].unsqueeze(1) + position
            valid_b = ~is_pad[start:end]
            if half:
                valid_b &= step_b >= half_point(seq_len[start:end]).unsqueeze(1)
            #end if

            valid = valid_b.to(device)
            weight = valid.sum().item()
            if weight:
                native_sum += saint_mod.loss_func(logits, label_d, ~valid).item() * weight
                native_weight += weight
            #end if

            scored = valid_b.clone()
            if drop_first_step:
                scored &= step_b > 0
            #end if
            if not bool(scored.any()):
                continue
            #end if

            rows = end - start
            parts.append({
                "logit": logits[scored.to(device)].float().cpu(),
                "label": label[start:end][scored].float(),
                "topic": topic[start:end][scored],
                "step": step_b[scored],
                "student": student[start:end].unsqueeze(1).expand(rows, window)[scored],
                "seq_len": seq_len[start:end].unsqueeze(1).expand(rows, window)[scored],
            })
            depth_parts.append(position.expand(rows, window)[scored])
        #end for
    #end with

    instances = stack_instances(parts)
    if stride < window and depth_parts:
        instances, dropped = keep_deepest_context(instances, torch.cat(depth_parts))
        if dropped:
            print(f"          NOTE overlapping SAINT+ windows (stride {stride} < window "
                  f"{window}) scored {dropped} interaction(s) more than once; kept the copy "
                  "with the deepest in-window history for each.", flush=True)
        #end if
    #end if

    return instances, native_sum / (native_weight + 1e-8)
#end collect_saint_plus


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def confusion(prob, label, threshold):
    """(TP, FP, FN, TN) counts of `prob >= threshold` against `label`, with
    "answered correctly" as the positive class."""
    pred = prob >= threshold
    gold = label.bool()
    return (
        float((pred & gold).sum()),
        float((pred & ~gold).sum()),
        float((~pred & gold).sum()),
        float((~pred & ~gold).sum()),
    )
#end confusion


def threshold_metrics(prob, label, threshold):
    """Accuracy/precision/recall/F1 and the raw confusion counts at one
    decision threshold. Precision/recall/F1 are for the minority gold class
    (junyi_train.minority_f1's rule; "f1_class" names it), while the raw
    counts stay positive-class ("answered correctly"). Undefined ratios (a
    threshold at which the model never predicts the minority class, say)
    come back as nan rather than raising, matching the 0/0 -> nan convention
    of gkt.evaluation / junyi_dkt_plus.evaluation."""
    tp, fp, fn, tn = confusion(prob, label, threshold)
    total = tp + fp + fn + tn
    acc = (tp + tn) / total if total else float("nan")
    m_tp, m_fp, m_fn = tp, fp, fn
    f1_class = "correct"
    if tp + fn > fp + tn:
        m_tp, m_fp, m_fn = tn, fn, fp
        f1_class = "incorrect"
    #end if
    p = m_tp / (m_tp + m_fp) if (m_tp + m_fp) else float("nan")
    r = m_tp / (m_tp + m_fn) if (m_tp + m_fn) else float("nan")
    f1 = 2 * p * r / (p + r) if (p + r) and p == p and r == r else float("nan")
    return {
        "threshold": threshold, "acc": acc, "precision": p, "recall": r, "f1": f1,
        "f1_class": f1_class,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "predicted_positive_rate": (tp + fp) / total if total else float("nan"),
    }
#end threshold_metrics


def evaluate_predictions(instances, thresholds=THRESHOLDS):
    """Test loss / accuracy / AUC / F1 for one model's aligned instances.

    `bce` is plain, unweighted binary cross-entropy on P(correct) -- the
    cross-model-comparable loss (see the module docstring); each model's own
    weighted objective is reported separately as its native loss.

    AUC is computed on the logits rather than the probabilities: sigmoid is
    strictly monotone, so the rank statistic is identical, and this avoids
    saturating distinct large logits to the same float32 1.0.
    """
    logit = instances["logit"]
    label = instances["label"]
    prob = torch.sigmoid(logit)

    return {
        "n": int(label.numel()),
        "positive_rate": float(label.mean()) if label.numel() else float("nan"),
        "bce": float(F.binary_cross_entropy_with_logits(logit, label)) if label.numel() else float("nan"),
        "auc": compute_auc(logit, label) if label.numel() else float("nan"),
        "thresholds": [threshold_metrics(prob, label, t) for t in thresholds],
    }
#end evaluate_predictions


# ---------------------------------------------------------------------------
# Misclassification diagnostics
# ---------------------------------------------------------------------------

def mean_std(values):
    if values.numel() == 0:
        return float("nan"), float("nan")
    #end if
    if values.numel() == 1:
        return float(values.mean()), 0.0
    #end if
    return float(values.mean()), float(values.std(unbiased=False))
#end mean_std


def outcome_logit_stats(instances, threshold):
    """Logit and P(correct) mean/std broken out by confusion cell (TP / TN /
    FP / FN) at one threshold.

    The headline diagnostic. Reading it:
      - FP/FN logit means sitting close to 0 (P near 0.5) mean the errors are
        low-confidence -- the model is uncertain where it is wrong, which is
        the benign case, fixable by threshold or calibration.
      - FP/FN logit means far from 0 with small std mean the model is
        confidently wrong on a systematic sub-population; look at the
        per-topic/per-step breakdowns below to find which.
      - A large FN logit std with a mean near the TP mean means the errors are
        the tail of an otherwise well-ordered score, i.e. mostly threshold
        placement rather than a modelling failure.
    """
    logit = instances["logit"]
    prob = torch.sigmoid(logit)
    pred = prob >= threshold
    gold = instances["label"].bool()

    cells = OrderedDict([
        ("TP (pred correct, was correct)", pred & gold),
        ("TN (pred incorrect, was incorrect)", ~pred & ~gold),
        ("FP (pred correct, was incorrect)", pred & ~gold),
        ("FN (pred incorrect, was correct)", ~pred & gold),
    ])

    rows = []
    total = logit.numel()
    for name, mask in cells.items():
        n = int(mask.sum())
        l_mean, l_std = mean_std(logit[mask])
        p_mean, p_std = mean_std(prob[mask])
        rows.append({
            "cell": name, "n": n, "share": n / total if total else float("nan"),
            "logit_mean": l_mean, "logit_std": l_std, "prob_mean": p_mean, "prob_std": p_std,
        })
    #end for

    wrong = pred != gold
    conf_all, _ = mean_std((prob - 0.5).abs())
    conf_wrong, _ = mean_std((prob[wrong] - 0.5).abs())
    return rows, {"confidence_all": conf_all, "confidence_wrong": conf_wrong}
#end outcome_logit_stats


def calibration_table(instances, bins=CALIBRATION_BINS):
    """Reliability table plus expected calibration error.

    Splits P(correct) into equal-width bins and compares each bin's mean
    predicted probability against the empirical fraction correct in it. A
    model whose AUC is healthy but whose bins sit systematically above the
    diagonal is overconfident rather than uninformative -- its errors are a
    calibration problem (temperature scaling, or the --eps/--logit-lambda
    knobs the answer model already exposes), not a ranking one.
    """
    prob = torch.sigmoid(instances["logit"])
    label = instances["label"]
    if prob.numel() == 0:
        return [], float("nan")
    #end if

    edges = torch.linspace(0.0, 1.0, bins + 1)
    # right=True gives half-open [lo, hi) bins (boundaries[i-1] <= p < boundaries[i]);
    # the default right=False would put an exact bin edge in the bin below it.
    idx = torch.clamp(torch.bucketize(prob, edges[1:-1].contiguous(), right=True), max=bins - 1)

    rows = []
    ece = 0.0
    n = prob.numel()
    for b in range(bins):
        mask = idx == b
        count = int(mask.sum())
        if count == 0:
            continue
        #end if
        mean_p = float(prob[mask].mean())
        frac_pos = float(label[mask].mean())
        ece += (count / n) * abs(mean_p - frac_pos)
        rows.append({
            "lo": float(edges[b]), "hi": float(edges[b + 1]), "n": count,
            "mean_prob": mean_p, "frac_correct": frac_pos, "gap": mean_p - frac_pos,
        })
    #end for
    return rows, ece
#end calibration_table


def best_threshold(instances, grid=199):
    """The accuracy-maximizing threshold on a uniform grid, and the accuracy
    there.

    If it sits far from 0.5 while AUC is high, the model's scores are ordered
    well but centred wrongly -- the error is a prior/threshold artefact of
    Junyi's correct-heavy class balance, not a failure to learn.
    """
    prob = torch.sigmoid(instances["logit"])
    label = instances["label"]
    if prob.numel() == 0:
        return float("nan"), float("nan")
    #end if
    best_t, best_acc = 0.5, -1.0
    for i in range(1, grid + 1):
        t = i / (grid + 1)
        tp, fp, fn, tn = confusion(prob, label, t)
        acc = (tp + tn) / (tp + fp + fn + tn)
        if acc > best_acc:
            best_acc, best_t = acc, t
        #end if
    #end for
    return best_t, best_acc
#end best_threshold


def error_rate_by_bucket(instances, values, edges, threshold):
    """Error rate within each half-open bucket of some per-instance covariate.

    Used for position-in-sequence (is the model failing at cold start, before
    it has any history for the student?) and trace length (is it failing on
    long traces, where a recurrent state can drift or saturate?). Either
    pattern points at the recurrence rather than at the graph or the head.
    """
    prob = torch.sigmoid(instances["logit"])
    wrong = (prob >= threshold) != instances["label"].bool()
    values = values.float()

    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (values >= lo) & (values < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        #end if
        rows.append({
            "lo": lo, "hi": hi, "n": count,
            "error_rate": float(wrong[mask].float().mean()),
            "positive_rate": float(instances["label"][mask].mean()),
            "mean_logit": float(instances["logit"][mask].mean()),
        })
    #end for
    return rows
#end error_rate_by_bucket


def group_error_rates(instances, group, threshold, top_k=TOP_K, min_support=MIN_GROUP_SUPPORT):
    """Per-group (per-topic or per-student) error counts and rates.

    Returns (worst_by_rate, worst_by_count, spread), where spread carries the
    support-weighted std of the per-group error rate.

    Errors concentrated in a handful of groups mean something identifiable is
    wrong -- a topic the model never saw enough of, a student whose behaviour
    is off-distribution. Errors spread evenly across every group at roughly
    the base rate mean the model is simply near the noise floor of the task,
    and no amount of per-group fixing will help.
    """
    prob = torch.sigmoid(instances["logit"])
    wrong = ((prob >= threshold) != instances["label"].bool()).float()

    uniques, inverse = torch.unique(group, return_inverse=True)
    counts = torch.zeros(uniques.numel()).scatter_add_(0, inverse, torch.ones_like(wrong))
    errors = torch.zeros(uniques.numel()).scatter_add_(0, inverse, wrong)
    rates = errors / counts.clamp(min=1)

    overall = float(wrong.mean()) if wrong.numel() else float("nan")
    weighted_var = float(((rates - overall) ** 2 * counts).sum() / counts.sum()) if counts.sum() else float("nan")

    eligible = counts >= min_support
    rows_by_rate = []
    if bool(eligible.any()):
        idx = torch.argsort(torch.where(eligible, rates, torch.full_like(rates, -1.0)), descending=True)
        for i in idx[:top_k].tolist():
            if not bool(eligible[i]):
                break
            #end if
            rows_by_rate.append({"group": int(uniques[i]), "n": int(counts[i]), "error_rate": float(rates[i])})
        #end for
    #end if

    rows_by_count = []
    for i in torch.argsort(errors, descending=True)[:top_k].tolist():
        rows_by_count.append({
            "group": int(uniques[i]), "n": int(counts[i]),
            "errors": int(errors[i]), "error_rate": float(rates[i]),
        })
    #end for

    return rows_by_rate, rows_by_count, {
        "num_groups": int(uniques.numel()),
        "overall_error_rate": overall,
        "weighted_std": weighted_var ** 0.5 if weighted_var == weighted_var else float("nan"),
        "groups_above_support": int(eligible.sum()),
    }
#end group_error_rates


def build_context(instances, students):
    """Per-instance behavioural context, computed from the traces alone (so it
    is identical for every model): was the student's previous answer correct,
    and does this interaction's outcome *flip* their previous outcome on this
    same topic.

    Knowledge-tracing models lean heavily on persistence -- a student who has
    been answering correctly is predicted to keep doing so. Splitting the error
    rate by "flip" vs "repeat" separates the errors that are genuinely hard
    (the student's behaviour changed, which is exactly what a KT model is
    supposed to catch) from the errors that are just the model's momentum
    being wrong. If almost all errors are flips, the model has learned little
    beyond "predict the last outcome"; if errors are spread across both, the
    problem is elsewhere.

    Expects `instances` already in canonical (student, step) order.
    """
    student = instances["student"]
    step = instances["step"]
    n = student.numel()

    prev_correct = torch.full((n,), -1, dtype=torch.long)
    same_topic_prev = torch.full((n,), -1, dtype=torch.long)
    topic_seen = torch.zeros(n, dtype=torch.long)

    if n == 0:
        return {"prev_correct": prev_correct, "same_topic_prev": same_topic_prev, "topic_seen": topic_seen}
    #end if

    # Canonical order groups each student's instances contiguously, so one
    # pass over the boundaries avoids rebuilding a per-student trace view for
    # every instance.
    boundaries = (student[1:] != student[:-1]).nonzero(as_tuple=True)[0] + 1
    starts = [0] + boundaries.tolist()
    ends = boundaries.tolist() + [n]

    for start, end in zip(starts, ends):
        sid = int(student[start])
        trace = students[sid]
        # .tolist() once per student, rather than indexing the tensors inside
        # the scan below -- a per-element tensor __getitem__ dominates the
        # runtime of this loop, which runs once per scored interaction.
        # .float().argmax(-1) matches how build_answer_tensors and
        # junyi_dkt_plus.build_padded_tensors recover the step's topic.
        labels = trace["labels_correct"].long().tolist()
        topics = trace["exposure"].float().argmax(dim=-1).tolist()

        # Most recent earlier occurrence of each topic, and its outcome.
        last_outcome = {}
        seen_count = {}
        steps = step[start:end].tolist()
        prev_out = []
        same_out = []
        seen_out = []
        cursor = 0
        for t in steps:
            while cursor < t:
                topic_c = topics[cursor]
                last_outcome[topic_c] = labels[cursor]
                seen_count[topic_c] = seen_count.get(topic_c, 0) + 1
                cursor += 1
            #end while
            prev_out.append(labels[t - 1] if t > 0 else -1)
            topic_t = topics[t]
            same_out.append(last_outcome.get(topic_t, -1))
            seen_out.append(seen_count.get(topic_t, 0))
        #end for

        prev_correct[start:end] = torch.tensor(prev_out, dtype=torch.long)
        same_topic_prev[start:end] = torch.tensor(same_out, dtype=torch.long)
        topic_seen[start:end] = torch.tensor(seen_out, dtype=torch.long)
    #end for

    return {"prev_correct": prev_correct, "same_topic_prev": same_topic_prev, "topic_seen": topic_seen}
#end build_context


def persistence_stats(instances, context, threshold):
    """Error rate split by whether this interaction repeats or flips the
    student's previous outcome on the same topic (and, as a baseline, the
    accuracy of the trivial "predict the previous same-topic outcome"
    rule)."""
    prob = torch.sigmoid(instances["logit"])
    wrong = (prob >= threshold) != instances["label"].bool()
    label = instances["label"].long()
    prev = context["same_topic_prev"]

    seen = prev >= 0
    flip = seen & (prev != label)
    repeat = seen & (prev == label)
    unseen = ~seen

    rows = []
    for name, mask in (("first attempt at this topic", unseen),
                       ("repeats previous same-topic outcome", repeat),
                       ("flips previous same-topic outcome", flip)):
        count = int(mask.sum())
        rows.append({
            "case": name, "n": count,
            "share": count / label.numel() if label.numel() else float("nan"),
            "error_rate": float(wrong[mask].float().mean()) if count else float("nan"),
            "mean_logit": float(instances["logit"][mask].mean()) if count else float("nan"),
        })
    #end for

    baseline = float((prev[seen] == label[seen]).float().mean()) if bool(seen.any()) else float("nan")
    return rows, baseline
#end persistence_stats


def cross_model_agreement(collected, threshold):
    """How the models' errors overlap on the shared instance set.

    Instances every model gets wrong are the irreducible floor of the task --
    label noise, or a student decision no history could have predicted -- and
    chasing them is wasted effort. Instances only one model gets wrong isolate
    that model's own weakness, and are the population worth inspecting with
    the per-topic/per-step breakdowns above.
    """
    names = list(collected.keys())
    wrong = {}
    for name in names:
        inst = collected[name]["instances"]
        wrong[name] = (torch.sigmoid(inst["logit"]) >= threshold) != inst["label"].bool()
    #end for

    stacked = torch.stack([wrong[name] for name in names])  # (M, n)
    num_wrong = stacked.long().sum(dim=0)
    n = stacked.shape[1]

    histogram = [
        {"models_wrong": k, "n": int((num_wrong == k).sum()), "share": float((num_wrong == k).float().mean())}
        for k in range(len(names) + 1)
    ]

    exclusive = []
    for i, name in enumerate(names):
        only = stacked[i] & (num_wrong == 1)
        exclusive.append({
            "model": name, "n": int(only.sum()),
            "share_of_own_errors": float(only.sum() / stacked[i].sum()) if int(stacked[i].sum()) else float("nan"),
        })
    #end for

    pairwise = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            both = int((stacked[i] & stacked[j]).sum())
            either = int((stacked[i] | stacked[j]).sum())
            pairwise.append({
                "pair": f"{names[i]} & {names[j]}", "both_wrong": both,
                "jaccard": both / either if either else float("nan"),
            })
        #end for
    #end for

    return {"n": n, "histogram": histogram, "exclusive": exclusive, "pairwise": pairwise}
#end cross_model_agreement


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def fmt(value, width=8, places=4):
    if value != value:  # nan
        return f"{'nan':>{width}}"
    #end if
    return f"{value:>{width}.{places}f}"
#end fmt


def print_header(title):
    print("")
    print("=" * 78)
    print(title)
    print("=" * 78, flush=True)
#end print_header


def print_model_metrics(name, metrics, native_loss=None, native_label=None, title="test metrics"):
    """native_loss None: no native loss line (a subset of the test split)."""
    print_header(f"{name}: {title}")
    print(f"  instances scored          : {metrics['n']}")
    print(f"  base rate P(correct)      : {fmt(metrics['positive_rate'])}")
    print(f"  test loss (comparable BCE): {fmt(metrics['bce'])}")
    if native_loss is not None:
        print(f"  test loss ({native_label}): {fmt(native_loss)}")
    #end if
    print(f"  test AUC                  : {fmt(metrics['auc'])}")
    if metrics["thresholds"]:
        print(f"  F1/precision/recall class : {metrics['thresholds'][0]['f1_class']} (minority)")
    #end if
    print("")
    print(f"  {'threshold':>9}{'acc':>8}{'F1':>8}{'precision':>11}{'recall':>9}"
          f"{'pred-pos-rate':>16}{'TP':>10}{'FP':>10}{'FN':>10}{'TN':>10}")
    for row in metrics["thresholds"]:
        print(
            f"  {row['threshold']:>9.2f}"
            f"{fmt(row['acc'])}{fmt(row['f1'])}"
            f"{fmt(row['precision'], width=11)}{fmt(row['recall'], width=9)}"
            f"{fmt(row['predicted_positive_rate'], width=16)}"
            f"{int(row['tp']):>10d}{int(row['fp']):>10d}"
            f"{int(row['fn']):>10d}{int(row['tn']):>10d}"
        )
    #end for
    print("", flush=True)
#end print_model_metrics


def print_summary(collected, report_order, thresholds, key="metrics",
                  title="Summary (comparable BCE / AUC / accuracy at each threshold)"):
    print_header(title)
    header = f"  {'model':<7}{'n':>9}{'BCE':>8}{'AUC':>10}"
    for t in thresholds:
        header += f"{'acc@' + format(t, '.2f'):>11}{'F1@' + format(t, '.2f'):>11}"
    #end for
    print(header)
    for name in report_order:
        metrics = collected[name][key]
        line = f"  {name:<7}{metrics['n']:>9d}{fmt(metrics['bce'])}{fmt(metrics['auc'], width=10)}"
        for row in metrics["thresholds"]:
            line += f"{fmt(row['acc'], width=11)}{fmt(row['f1'], width=11)}"
        #end for
        print(line)
    #end for
    print("", flush=True)
#end print_summary


COLD_WARM_TASKS = (("full trace", "metrics"), ("cold start", "cold_metrics"), ("warm start", "warm_metrics"))


def print_cold_warm_accuracy(collected, report_order, thresholds, min_steps):
    """One accuracy table over the three --min-steps tasks: full trace, cold
    start (step < min_steps) and warm start (step >= min_steps)."""
    print_header(f"Accuracy by task (cold start = step < {min_steps}, warm start = step >= {min_steps})")
    header = f"  {'model':<7}{'task':<12}{'n':>10}{'share':>8}{'AUC':>8}"
    for t in thresholds:
        header += f"{'acc@' + format(t, '.2f'):>11}"
    #end for
    print(header)
    for name in report_order:
        total = collected[name]["metrics"]["n"]
        for task, key in COLD_WARM_TASKS:
            metrics = collected[name][key]
            share = metrics["n"] / total if total else float("nan")
            line = (f"  {name:<7}{task:<12}{metrics['n']:>10d}{fmt(share)}"
                    f"{fmt(metrics['auc'])}")
            for row in metrics["thresholds"]:
                line += fmt(row["acc"], width=11)
            #end for
            print(line)
        #end for
    #end for
    print("", flush=True)
#end print_cold_warm_accuracy


def print_diagnostics(name, instances, context, threshold):
    print_header(f"{name}: misclassification diagnostics (threshold {threshold})")

    rows, confidence = outcome_logit_stats(instances, threshold)
    print("  Logit / probability distribution by confusion cell")
    print(f"    {'cell':<40}{'n':>9}{'share':>10}{'logit mean':>12}{'logit std':>12}"
          f"{'prob mean':>12}{'prob std':>12}")
    for row in rows:
        print(
            f"    {row['cell']:<40}{row['n']:>9d}{fmt(row['share'], width=10, places=4)}"
            f"{fmt(row['logit_mean'], width=12)}{fmt(row['logit_std'], width=12)}"
            f"{fmt(row['prob_mean'], width=12)}{fmt(row['prob_std'], width=12)}"
        )
    #end for
    print(f"    mean |p - 0.5| over all instances : {fmt(confidence['confidence_all'])}")
    print(f"    mean |p - 0.5| over errors only   : {fmt(confidence['confidence_wrong'])}"
          "   (>> the row above means confidently wrong)")

    best_t, best_acc = best_threshold(instances)
    print("")
    print(f"  Accuracy-optimal threshold        : {fmt(best_t)} (accuracy {fmt(best_acc)})")

    cal_rows, ece = calibration_table(instances)
    print("")
    print(f"  Calibration (expected calibration error {fmt(ece)})")
    print(f"    {'bin':<9}{'n':>12}{'mean pred':>12}{'frac correct':>15}{'gap':>12}")
    for row in cal_rows:
        span = f"[{row['lo']:.1f},{row['hi']:.1f})"
        print(
            f"    {span:<9}{row['n']:>12d}"
            f"{fmt(row['mean_prob'], width=12)}{fmt(row['frac_correct'], width=15)}"
            f"{fmt(row['gap'], width=12)}"
        )
    #end for

    print("")
    print("  Error rate by position in the student's trace (cold start?)")
    step_edges = [0, 1, 2, 5, 10, 25, 50, 100, 250, 1000, float("inf")]
    for row in error_rate_by_bucket(instances, instances["step"], step_edges, threshold):
        print(f"    step [{row['lo']:>6}, {row['hi']:>6}){row['n']:>12d}"
              f"   error {fmt(row['error_rate'])}   P(correct) {fmt(row['positive_rate'])}"
              f"   mean logit {fmt(row['mean_logit'])}")
    #end for

    print("")
    print("  Error rate by the student's total trace length (state drift?)")
    len_edges = [0, 10, 25, 50, 100, 250, 500, 1000, 5000, float("inf")]
    for row in error_rate_by_bucket(instances, instances["seq_len"], len_edges, threshold):
        print(f"    len  [{row['lo']:>6}, {row['hi']:>6}){row['n']:>12d}"
              f"   error {fmt(row['error_rate'])}   P(correct) {fmt(row['positive_rate'])}"
              f"   mean logit {fmt(row['mean_logit'])}")
    #end for

    for label, key in (("topic", "topic"), ("student", "student")):
        by_rate, by_count, spread = group_error_rates(instances, instances[key], threshold)
        print("")
        print(f"  Per-{label} errors ({spread['num_groups']} {label}s, "
              f"{spread['groups_above_support']} with >= {MIN_GROUP_SUPPORT} instances; "
              f"support-weighted std of error rate {fmt(spread['weighted_std'])} "
              f"vs overall {fmt(spread['overall_error_rate'])})")
        print(f"    worst error rate (support >= {MIN_GROUP_SUPPORT}):")
        for row in by_rate:
            print(f"      {label} {row['group']:>10}   n {row['n']:>8}   error rate {fmt(row['error_rate'])}")
        #end for
        print("    largest absolute error counts:")
        for row in by_count:
            print(f"      {label} {row['group']:>10}   n {row['n']:>8}   errors {row['errors']:>8}"
                  f"   error rate {fmt(row['error_rate'])}")
        #end for
    #end for

    if context is not None:
        rows, baseline = persistence_stats(instances, context, threshold)
        print("")
        print("  Error rate by persistence of the student's own behaviour")
        print(f"    {'case':<40}{'n':>10}{'share':>10}{'error rate':>12}{'mean logit':>12}")
        for row in rows:
            print(f"    {row['case']:<40}{row['n']:>10d}{fmt(row['share'], width=10)}"
                  f"{fmt(row['error_rate'], width=12)}{fmt(row['mean_logit'], width=12)}")
        #end for
        print(f"    trivial 'repeat the previous same-topic outcome' accuracy: {fmt(baseline)}")
    #end if
    print("", flush=True)
#end print_diagnostics


def print_agreement(agreement, threshold):
    print_header(f"Cross-model error agreement (threshold {threshold})")
    print(f"  shared instances: {agreement['n']}")
    print("")
    print("  models wrong simultaneously:")
    for row in agreement["histogram"]:
        print(f"    {row['models_wrong']} model(s) wrong: {row['n']:>12d}   ({fmt(row['share'])})")
    #end for
    print("")
    print("  errors made by one model alone (that model's own weakness):")
    for row in agreement["exclusive"]:
        print(f"    {row['model']:<10}{row['n']:>12d}   "
              f"({fmt(row['share_of_own_errors'])} of its errors)")
    #end for
    print("")
    print("  pairwise error overlap:")
    for row in agreement["pairwise"]:
        print(f"    {row['pair']:<24}both wrong {row['both_wrong']:>12d}   Jaccard {fmt(row['jaccard'])}")
    #end for
    print("", flush=True)
#end print_agreement


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------

def require_checkpoint(path, what):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{what} checkpoint not found at {path}. Train it first, or point this script at "
            "the right path (see --help)."
        )
    #end if
    return path
#end require_checkpoint


def load_checkpoint(path, what, device):
    """require_checkpoint + torch.load, returning the raw state_dict so its
    shapes can be inspected before a model is constructed to receive them."""
    require_checkpoint(path, what)
    return torch.load(path, map_location=device)
#end load_checkpoint


def load_state_dict_or_explain(module, state_dict, what, path, hint=""):
    """load_state_dict, but turning PyTorch's mismatch exception into a report
    that names the offending keys and both shapes.

    The architectural constants in this directory move around between runs
    (gkt.py's EMBED_SIZE/HIDDEN_SIZE/MLP_HIDDEN_SIZE were changed to 8 and back
    to 16 within five minutes on 2026-09-08, for instance), so a checkpoint on
    disk can easily predate the current source. The bare
    "size mismatch for ..." traceback does not say which side is which, so
    print the comparison explicitly.
    """
    try:
        module.load_state_dict(state_dict)
        return
    except RuntimeError as error:
        model_state = module.state_dict()
        missing = [k for k in model_state if k not in state_dict]
        unexpected = [k for k in state_dict if k not in model_state]
        mismatched = [
            (k, tuple(state_dict[k].shape), tuple(model_state[k].shape))
            for k in model_state
            if k in state_dict and hasattr(state_dict[k], "shape")
            and tuple(state_dict[k].shape) != tuple(model_state[k].shape)
        ]

        lines = [f"Failed to load the {what} checkpoint at {path}."]
        if mismatched:
            lines.append("  shape mismatches (checkpoint -> model as constructed here):")
            for key, ckpt_shape, model_shape in mismatched:
                lines.append(f"    {key:<40} {str(ckpt_shape):>18} -> {str(model_shape)}")
            #end for
        #end if
        if missing:
            lines.append(f"  keys the model expects but the checkpoint lacks: {missing}")
        #end if
        if unexpected:
            lines.append(f"  keys in the checkpoint the model has no slot for: {unexpected}")
        #end if
        if hint:
            lines.append(f"  {hint}")
        #end if
        lines.append(f"  original error: {error}")
        raise RuntimeError("\n".join(lines)) from error
    #end try/except
#end load_state_dict_or_explain


def infer_gkt_dims(state_dict):
    """Recovers (num_concepts, embed_size, hidden_size, mlp_hidden_size) from a
    GKTModel checkpoint's own tensor shapes, so the model is rebuilt to match
    whatever it was trained with rather than to gkt.py's current constants.

    From GKTModel.__init__:
      concept_embed.weight  (num_concepts, embed_size)
      h_init                (hidden_size,)
      f_self.fc1.weight     (mlp_hidden_size, hidden_size + embed_size)
    """
    required = ("concept_embed.weight", "h_init", "f_self.fc1.weight")
    missing = [k for k in required if k not in state_dict]
    if missing:
        raise RuntimeError(
            f"GKT checkpoint is missing {missing}, so its layer sizes cannot be inferred. "
            "Pass --gkt-embed-size/--gkt-hidden-size/--gkt-mlp-hidden-size explicitly."
        )
    #end if
    num_concepts, embed_size = state_dict["concept_embed.weight"].shape
    hidden_size = state_dict["h_init"].shape[0]
    mlp_hidden_size = state_dict["f_self.fc1.weight"].shape[0]
    return int(num_concepts), int(embed_size), int(hidden_size), int(mlp_hidden_size)
#end infer_gkt_dims


def infer_dkt_dims(state_dict):
    """Recovers (num_topics, hidden_size) from a DKTPlusModel checkpoint:
    out_proj.weight is (num_topics, hidden_size)."""
    if "out_proj.weight" not in state_dict:
        raise RuntimeError(
            "DKT+ checkpoint is missing out_proj.weight, so its hidden size cannot be "
            "inferred. Pass --dkt-hidden-size explicitly."
        )
    #end if
    num_topics, hidden_size = state_dict["out_proj.weight"].shape
    return int(num_topics), int(hidden_size)
#end infer_dkt_dims


def infer_saint_dims(state_dict):
    """Recovers (num_exercises, num_topics, window, d_model, d_ff, num_layers)
    from a SaintPlus checkpoint's own tensor shapes -- same motivation as
    infer_gkt_dims.

    From SaintPlus.__init__ (note the +1 row each embedding table carries for
    its padding index):
      exercise_embedding.weight          (num_exercises + 1, d_model)
      topic_embedding.weight             (num_topics + 1, d_model)
      encoder_position.weight            (window, d_model)
      encoder_layers.{i}.ffn.fc1.weight  (d_ff, d_model)

    The head count is *not* recoverable: nn.MultiheadAttention packs its
    projections into one (3 * d_model, d_model) in_proj_weight whatever the
    head count is. A checkpoint trained with a non-default --num-heads must be
    loaded with a matching --saint-num-heads here; nothing will complain if it
    is wrong, the attention will just be split differently than it was
    trained.
    """
    required = ("exercise_embedding.weight", "topic_embedding.weight",
                "encoder_position.weight", "encoder_layers.0.ffn.fc1.weight")
    missing = [k for k in required if k not in state_dict]
    if missing:
        raise RuntimeError(
            f"SAINT+ checkpoint is missing {missing}, so its layer sizes cannot be inferred. "
            "Pass --saint-d-model/--saint-d-ff/--saint-num-layers/--saint-window explicitly."
        )
    #end if

    num_exercises, d_model = state_dict["exercise_embedding.weight"].shape
    num_topics = state_dict["topic_embedding.weight"].shape[0]
    window = state_dict["encoder_position.weight"].shape[0]
    d_ff = state_dict["encoder_layers.0.ffn.fc1.weight"].shape[0]
    num_layers = len({
        key.split(".")[1] for key in state_dict if key.startswith("encoder_layers.")
    })

    return (int(num_exercises) - 1, int(num_topics) - 1, int(window),
            int(d_model), int(d_ff), num_layers)
#end infer_saint_dims


def infer_temporal_mode(state_dict, prefix):
    """junyi_saint_plus.py's --elapsed-embedding/--lag-embedding, read off the
    checkpoint's keys: a categorical TemporalEmbedding holds an
    `{prefix}.embedding.weight` table, a continuous one a bare
    `{prefix}.weight` vector."""
    if f"{prefix}.embedding.weight" in state_dict:
        return "categorical"
    #end if
    if f"{prefix}.weight" in state_dict:
        return "continuous"
    #end if
    raise RuntimeError(
        f"SAINT+ checkpoint has neither {prefix}.embedding.weight nor {prefix}.weight, so "
        "its temporal embedding mode cannot be inferred.")
#end infer_temporal_mode


def check_base_hidden_shape(state_dict, path, hidden_size=None):
    """Fails fast when a base xKTGNNModel checkpoint was trained under a
    different junyi_model.HIDDEN_SHAPE than the current source declares.

    Unlike gkt.py's sizes, HIDDEN_SHAPE is a module-level constant read
    directly by xKTGNNModel's __init__ *and* its forward methods, not a
    constructor argument -- so it cannot be overridden per-load, and a
    mismatch makes every single tensor in the model the wrong size. Detecting
    it here turns a screenful of "size mismatch for ..." lines into one
    actionable message.

    s_l1_init is the last GRU layer's learned initial hidden state, shape
    (HIDDEN_SHAPE,).
    """
    key = "s_l1_init"
    if key not in state_dict or not hasattr(state_dict[key], "shape"):
        return
    #end if
    trained = int(state_dict[key].shape[0])
    current = junyi_model_mod.HIDDEN_SHAPE
    if hidden_size is not None:
        if trained != hidden_size:
            raise RuntimeError(
                f"The base model checkpoint at {path} has hidden size {trained} (its {key} is "
                f"{tuple(state_dict[key].shape)}), but --hidden-size is {hidden_size}. Pass "
                f"--hidden-size {trained}, or drop it if {trained} is the default.")
        #end if
        return
    #end if
    if trained == current:
        return
    #end if
    raise RuntimeError(
        f"The base model checkpoint at {path} was trained with "
        f"junyi_model.HIDDEN_SHAPE = {trained}, but junyi_model.py currently declares "
        f"{current} (its {key} is {tuple(state_dict[key].shape)}, the model builds "
        f"{(current,)}).\n"
        "  HIDDEN_SHAPE is a module-level constant, not a constructor argument, so this "
        "cannot be overridden from the command line -- every tensor in the model is sized by "
        "it.\n"
        "  This checkpoint predates the current architecture. Retrain it "
        "(python -m src.junyi.junyi_train ...), then retrain the answer head on top of the "
        "new base (python -m src.junyi.junyi_answer_train ...).\n"
        "  See: git log -- src/junyi/junyi_model.py"
    )
#end check_base_hidden_shape


def resolve_dim(override, inferred, default, label, notes):
    """Picks a layer size: an explicit CLI override wins, else the value
    inferred from the checkpoint. Records a note whenever the checkpoint
    disagrees with the module's current constant, since that means the source
    has drifted since the checkpoint was trained."""
    if override is not None:
        if override != inferred:
            notes.append(
                f"{label}: using {override} from the command line, but the checkpoint's "
                f"tensors say {inferred} -- this will fail to load unless you meant it")
        #end if
        return override
    #end if
    if inferred != default:
        notes.append(
            f"{label}: checkpoint was trained with {inferred}, current source default is "
            f"{default}; using {inferred}")
    #end if
    return inferred
#end resolve_dim


BASE_MODEL_PATHS = {
    # (base_source, variant) -> the path junyi_answer_train.py would have
    # written / junyi_train.py would have written. Mirrors that script's own
    # save logic in main(): --scratch writes SCRATCH_MODEL_PATH*, plain
    # --train-base/--full-train writes FINE_TUNED_MODEL_PATH*, and a run that
    # left the base frozen used junyi_train.py's pretrained checkpoint
    # untouched.
    ("pretrained", "plain"): BASE_MODEL_PATH,
    ("pretrained", "concepts"): BASE_MODEL_PATH_WITH_CONCEPTS,
    ("pretrained", "gru-only"): BASE_MODEL_PATH_GRU_ONLY,
    ("fine-tuned", "plain"): FINE_TUNED_MODEL_PATH,
    ("fine-tuned", "concepts"): FINE_TUNED_MODEL_PATH_WITH_CONCEPTS,
    ("fine-tuned", "gru-only"): FINE_TUNED_MODEL_PATH_GRU_ONLY,
    ("scratch", "plain"): SCRATCH_MODEL_PATH,
    ("scratch", "concepts"): SCRATCH_MODEL_PATH_WITH_CONCEPTS,
    ("scratch", "gru-only"): SCRATCH_MODEL_PATH_GRU_ONLY,
}


def resolve_base_model_path(base_source, with_concepts, gnn_out=False, gru_only=False):
    """Which base checkpoint the scorer sits on, given how it was trained.

    junyi_answer_train.py writes the base model to a *different* path depending
    on its flags -- --scratch to SCRATCH_MODEL_PATH*, --train-base/--full-train
    to FINE_TUNED_MODEL_PATH*, and neither (frozen base) to nothing at all,
    leaving junyi_train.py's pretrained checkpoint as the one to load. Getting
    this wrong loads a different model than the scorer was trained against, so
    it is selected explicitly rather than defaulted to the pretrained path.

    gnn_out: junyi_answer_train.py's --gnn-out reads and writes a _gnn_out
    variant (gnn_out_path) of whichever of those paths applies.
    """
    variant = "gru-only" if gru_only else ("concepts" if with_concepts else "plain")
    path = BASE_MODEL_PATHS[(base_source, variant)]
    return gnn_out_path(path) if gnn_out else path
#end resolve_base_model_path


def load_answer_model(args, num_topics, device):
    """Rebuilds junyi_answer_train.py's QuizRankingWrapper: the base
    xKTGNNModel from --base-model-path plus the scorer head saved by that
    script.

    --base-model-path must point at whichever base checkpoint the scorer was
    actually trained against -- junyi_train.py's pretrained model (the
    default), or junyi_answer_train.py's own --fine-tuned-model-path /
    --scratch-model-path output if it was run with --train-base / --full-train
    / --scratch. The architecture flags must likewise match: most change the
    state_dict's shape (and fail loudly), but --out-global/--in-global/
    --local/--logit-softcap/--gkt-edge change only the computation, so a
    mismatch there loads silently and scores a different model.

    --gnn-out rebuilds GRUModelWithRGCN instead (with concepts=--with-concepts),
    exactly as junyi_answer_train.py's --gnn-out does.
    """
    # Exactly junyi_answer_train.main()'s construction. --gru-layers unset
    # leaves each class at its own default depth.
    gru_layers_kwargs = {"gru_layers": args.gru_layers} if args.gru_layers is not None else {}
    hidden_size = args.hidden_size if args.hidden_size is not None else junyi_model_mod.HIDDEN_SHAPE
    if args.gru_only:
        base_model = GRUModel(
            args.dropout, bptt_steps=args.bptt, multiple_gru=args.multiple_gru,
            num_topics=num_topics, out_bias=args.out_bias, hidden_size=hidden_size,
            mlp_layers=args.mlp_layers, layernorm=not args.no_layernorm, **gru_layers_kwargs)
    elif args.gnn_out:
        base_model = GRUModelWithRGCN(
            NUM_RELATIONS, NUM_BASES, args.dropout, bptt_steps=args.bptt,
            multiple_gru=args.multiple_gru, num_topics=num_topics, out_bias=args.out_bias,
            full_gnn=args.full_gnn, out_global=args.out_global, in_global=args.in_global,
            hidden_size=hidden_size, gnn_layers=args.gnn_layers, mlp_layers=args.mlp_layers,
            layernorm=not args.no_layernorm, gnn_bias=not args.no_gnn_bias,
            concepts=args.with_concepts, logit_softcap=args.logit_softcap, **gru_layers_kwargs)
    elif args.with_concepts:
        base_model = xKTGNNWithConcepts(
            NUM_RELATIONS, NUM_BASES, num_spheres=num_topics, num_misconceptions=0,
            dropout=args.dropout, bptt_steps=args.bptt, multiple_gru=args.multiple_gru,
            out_bias=args.out_bias, full_gnn=args.full_gnn,
            out_global=args.out_global, in_global=args.in_global, hidden_size=hidden_size,
            gnn_layers=args.gnn_layers, mlp_layers=args.mlp_layers,
            layernorm=not args.no_layernorm, gnn_bias=not args.no_gnn_bias, **gru_layers_kwargs)
    else:
        base_model = xKTGNNModel(
            NUM_RELATIONS, NUM_BASES, args.dropout, bptt_steps=args.bptt,
            multiple_gru=args.multiple_gru, num_topics=num_topics, out_bias=args.out_bias,
            full_gnn=args.full_gnn, out_global=args.out_global, in_global=args.in_global,
            hidden_size=hidden_size, gnn_layers=args.gnn_layers, mlp_layers=args.mlp_layers,
            layernorm=not args.no_layernorm, gnn_bias=not args.no_gnn_bias,
            logit_softcap=args.logit_softcap, **gru_layers_kwargs)
    #end if/elif/elif/else
    base_name = f"base {type(base_model).__name__}"

    base_path = args.base_model_path or ood_path(
        resolve_base_model_path(args.base_source, args.with_concepts, args.gnn_out, args.gru_only),
        args.ood)
    base_state = load_checkpoint(base_path, f"Answer model's {base_name}", device)
    check_base_hidden_shape(base_state, base_path, args.hidden_size)
    load_state_dict_or_explain(
        base_model, base_state,
        f"answer model's {base_name}", base_path,
        hint="Check that the architecture flags (--gru-only/--gnn-out/--with-concepts/--hidden-size/"
             "--gru-layers/--gnn-layers/--mlp-layers/--no-layernorm/--no-gnn-bias/--multiple-gru/"
             "--out-bias/--full-gnn) match how this "
             "checkpoint was trained, and that junyi_model.py's architecture has not changed "
             "since (see git log -- src/junyi/junyi_model.py).")

    # --propagate: the same true-prerequisite closure junyi_answer_train.py
    # hands the softmin head (not --gkt-edge's overlay).
    prereq_closure = None
    if args.propagate:
        prereq_closure = prerequisite_closure(torch.load(args.prerequisite_path)["adjacency"])
    #end if
    wrapper = QuizRankingWrapper(
        base_model, HIDDEN_SHAPE, scorer_type=args.scorer_type,
        freeze_base=True, full_train=False, local=args.local, prereq_closure=prereq_closure)

    scorer_path = args.answer_model_path or ood_path(
        default_answer_model_path(args.scorer_type, args.propagate), args.ood)
    # AnswerScorerCopy has no parameters of its own, so junyi_answer_train.py
    # writes it an empty state_dict; that file is still expected to exist, as
    # evidence the configuration was actually trained.
    load_state_dict_or_explain(
        wrapper.scorer, load_checkpoint(scorer_path, "Answer model's scorer head", device),
        "answer model's scorer head", scorer_path,
        hint=f"Check that --scorer-type {args.scorer_type} is the head this checkpoint holds.")
    # A softmin head's state_dict is the same with or without --propagate, so
    # the log line is the only record of which input set it was evaluated with.
    scorer_desc = f"--scorer-type {args.scorer_type}" + (" --propagate" if args.propagate else "")

    wrapper.to(device)
    print(f"  answer: base {base_path}, scorer {scorer_path} ({scorer_desc})",
          flush=True)
    return wrapper
#end load_answer_model


def load_gkt_model(args, num_topics, device):
    """Rebuilds gkt.py's GKTModel sized from the checkpoint's own tensors
    rather than from gkt.py's current EMBED_SIZE/HIDDEN_SIZE/MLP_HIDDEN_SIZE.

    Those three constants are edited between runs, so a checkpoint on disk
    frequently predates the current source; and because all three feed the same
    layers (f_self.fc1 is (mlp_hidden, hidden + embed)), correcting only one of
    them by hand still fails to load. --gkt-embed-size/--gkt-hidden-size/
    --gkt-mlp-hidden-size still override, for a checkpoint whose shapes are
    genuinely ambiguous.
    """
    state_dict = load_checkpoint(args.gkt_model_path, "GKT model", device)
    ckpt_concepts, embed, hidden, mlp_hidden = infer_gkt_dims(state_dict)

    notes = []
    embed = resolve_dim(args.gkt_embed_size, embed, gkt_mod.EMBED_SIZE, "GKT embed size", notes)
    hidden = resolve_dim(args.gkt_hidden_size, hidden, gkt_mod.HIDDEN_SIZE, "GKT hidden size", notes)
    mlp_hidden = resolve_dim(
        args.gkt_mlp_hidden_size, mlp_hidden, gkt_mod.MLP_HIDDEN_SIZE, "GKT MLP hidden size", notes)

    if ckpt_concepts != num_topics:
        raise RuntimeError(
            f"GKT checkpoint at {args.gkt_model_path} was trained on {ckpt_concepts} concepts, "
            f"but the loaded traces have {num_topics} topics. The checkpoint predates the "
            "current preprocessing -- rerun gkt.py, or point --gkt-model-path at the matching "
            "checkpoint."
        )
    #end if

    norm = gkt_mod.infer_gkt_norm(state_dict)  # gkt.py --norm, read off the checkpoint's keys
    model = gkt_mod.GKTModel(
        num_topics, embed, hidden, mlp_hidden, args.gkt_dropout,
        use_compile=not args.no_compile, norm=norm)
    load_state_dict_or_explain(
        model, state_dict, "GKT model", args.gkt_model_path,
        hint="Sizes were taken from the checkpoint itself; a remaining mismatch means gkt.py's "
             "GKTModel architecture changed since it was trained (see git log -- src/junyi/gkt.py).")
    model.to(device)

    print(f"  gkt   : {args.gkt_model_path} "
          f"(embed {embed}, hidden {hidden}, mlp {mlp_hidden}, norm {norm}, dropout {args.gkt_dropout})",
          flush=True)
    for note in notes:
        print(f"          NOTE {note}", flush=True)
    #end for
    return model
#end load_gkt_model


def load_dkt_model(args, num_topics, device):
    """Rebuilds junyi_dkt_plus.py's DKTPlusModel, sized from the checkpoint --
    see load_gkt_model for why."""
    state_dict = load_checkpoint(args.dkt_model_path, "DKT+ model", device)
    ckpt_topics, hidden = infer_dkt_dims(state_dict)

    notes = []
    hidden = resolve_dim(args.dkt_hidden_size, hidden, dkt_mod.HIDDEN_SIZE, "DKT+ hidden size", notes)

    if ckpt_topics != num_topics:
        raise RuntimeError(
            f"DKT+ checkpoint at {args.dkt_model_path} was trained on {ckpt_topics} topics, but "
            f"the loaded traces have {num_topics}. The checkpoint predates the current "
            "preprocessing -- rerun junyi_dkt_plus.py, or point --dkt-model-path at the "
            "matching checkpoint."
        )
    #end if

    model = dkt_mod.DKTPlusModel(num_topics, hidden, args.dkt_dropout)
    load_state_dict_or_explain(
        model, state_dict, "DKT+ model", args.dkt_model_path,
        hint="Sizes were taken from the checkpoint itself; a remaining mismatch means "
             "junyi_dkt_plus.py's DKTPlusModel architecture changed since it was trained.")
    model.to(device)

    print(f"  dkt   : {args.dkt_model_path} (hidden {hidden}, dropout {args.dkt_dropout})",
          flush=True)
    for note in notes:
        print(f"          NOTE {note}", flush=True)
    #end for
    return model
#end load_dkt_model


def load_saint_model(args, saint_traces, num_topics, device):
    """Rebuilds junyi_saint_plus.py's SaintPlus, sized from the checkpoint's
    own tensors -- see load_gkt_model for why. The elapsed/lag embedding modes
    are read off the checkpoint too (infer_temporal_mode), since they change
    the state_dict's keys.

    Returns (model, window): the attention window comes from the checkpoint's
    positional embedding table, since that table's height is a hard limit on
    the window the model can be run at, not a preference.
    """
    state_dict = load_checkpoint(args.saint_model_path, "SAINT+ model", device)
    ckpt_exercises, ckpt_topics, window, d_model, d_ff, num_layers = infer_saint_dims(state_dict)
    elapsed_mode = infer_temporal_mode(state_dict, "elapsed_embedding")
    lag_mode = infer_temporal_mode(state_dict, "lag_embedding")

    num_exercises = len(saint_traces["exercises"])
    if ckpt_exercises != num_exercises:
        raise RuntimeError(
            f"SAINT+ checkpoint at {args.saint_model_path} was trained on {ckpt_exercises} "
            f"exercises, but {args.saint_traces_path} has {num_exercises}. The checkpoint "
            "predates the current preprocessing -- rerun junyi_saint_plus.py, or point "
            "--saint-model-path at the matching checkpoint."
        )
    #end if
    if ckpt_topics != num_topics:
        raise RuntimeError(
            f"SAINT+ checkpoint at {args.saint_model_path} was trained on {ckpt_topics} topics, "
            f"but the loaded traces have {num_topics}. The checkpoint predates the current "
            "preprocessing -- rerun junyi_saint_plus.py, or point --saint-model-path at the "
            "matching checkpoint."
        )
    #end if

    notes = []
    d_model = resolve_dim(args.saint_d_model, d_model, saint_mod.D_MODEL, "SAINT+ d_model", notes)
    d_ff = resolve_dim(args.saint_d_ff, d_ff, saint_mod.D_FF, "SAINT+ feed-forward width", notes)
    num_layers = resolve_dim(
        args.saint_num_layers, num_layers, saint_mod.NUM_LAYERS, "SAINT+ layer count", notes)
    window = resolve_dim(
        args.saint_window, window, saint_mod.MAX_SEQ_LEN, "SAINT+ attention window", notes)

    if d_model % args.saint_num_heads:
        raise RuntimeError(
            f"--saint-num-heads {args.saint_num_heads} does not divide the checkpoint's d_model "
            f"{d_model}. The head count cannot be read back from a checkpoint (see "
            "infer_saint_dims), so it has to be given here as it was at training time.")
    #end if

    model = saint_mod.SaintPlus(
        num_exercises, num_topics, saint_traces["exercise_to_topic"], window,
        d_model=d_model, num_heads=args.saint_num_heads, num_layers=num_layers,
        d_ff=d_ff, dropout=args.saint_dropout,
        elapsed_mode=elapsed_mode, lag_mode=lag_mode)
    load_state_dict_or_explain(
        model, state_dict, "SAINT+ model", args.saint_model_path,
        hint="Sizes were taken from the checkpoint itself; a remaining mismatch means "
             "junyi_saint_plus.py's SaintPlus architecture changed since it was trained.")
    model.to(device)

    print(f"  saint : {args.saint_model_path} "
          f"(d_model {d_model}, heads {args.saint_num_heads}, layers {num_layers}, "
          f"d_ff {d_ff}, window {window}, elapsed {elapsed_mode}, lag {lag_mode}, "
          f"dropout {args.saint_dropout})", flush=True)
    for note in notes:
        print(f"          NOTE {note}", flush=True)
    #end for
    return model, window
#end load_saint_model


def build_gkt_adjacency(args, gkt_students, train_ids, num_topics, device):
    """The fixed graph GKTModel conditions on, rebuilt exactly as gkt.py's
    main() does -- including building the transition graph from the *training*
    split alone, after the split, so no validation/test transition statistics
    leak into it. --gkt-adjacency-source must match whatever the checkpoint
    was trained with."""
    if args.gkt_adjacency_source == "prerequisite":
        graph = torch.load(args.prerequisite_path)
        return gkt_mod.build_graph_tensor(graph["adjacency"]).to(device)
    #end if
    train_students = {sid: gkt_students[sid] for sid in train_ids}
    return gkt_mod.build_graph_tensor(build_transition_graph(train_students, num_topics)).to(device)
#end build_gkt_adjacency


# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"TESTING WITH CUDA: {torch.cuda.is_available()}", flush=True)

    selected = [name for name in MODEL_NAMES if name in args.models]
    if not selected:
        raise SystemExit(f"--models selected nothing; choose from {MODEL_NAMES}.")
    #end if

    traces = torch.load(args.traces_path)
    students = traces["students"]
    num_topics = len(traces["topics"])

    need_gkt = "gkt" in selected
    gkt_traces = torch.load(args.gkt_traces_path) if need_gkt else None
    gkt_students = gkt_traces["students"] if need_gkt else None

    need_saint = "saint" in selected
    saint_traces = torch.load(args.saint_traces_path) if need_saint else None
    saint_students = saint_traces["students"] if need_saint else None

    # Every traces file indexes topics through the same load_exercise_table
    # topic list, so a differing count means one of them was built from a
    # different exercise table and their topic indices name different topics.
    companion_topics = {}
    if need_gkt:
        companion_topics["gkt_traces.pt"] = len(gkt_traces["topics"])
    #end if
    if need_saint:
        companion_topics["saint_plus_traces.pt"] = len(saint_traces["topics"])
    #end if
    for companion_file, count in companion_topics.items():
        if count != num_topics:
            raise RuntimeError(
                f"traces.pt has {num_topics} topics but {companion_file} has {count}; the two "
                "were built from different exercise tables and their topic indices are not "
                "comparable."
            )
        #end if
    #end for

    companions = {}
    if need_gkt:
        companions["gkt"] = gkt_students
    #end if
    if need_saint:
        companions["saint"] = saint_students
    #end if

    train_ids, valid_ids, test_ids = verify_shared_split(students, companions, args.num_students, args.ood)
    verified_over = ", ".join(["traces.pt"] + [COMPANION_TRACES[n][0] for n in companions])
    print(f"{len(train_ids)} train / {len(valid_ids)} valid / {len(test_ids)} test students "
          f"(shared split verified across {verified_over})", flush=True)

    # --half: the training scripts derived their graphs, column scales and
    # (--balance's) class weights from the training students' first halves,
    # so the same prefixes are rebuilt here. Test students keep their whole
    # traces; the collectors score only the latter half.
    if args.half:
        halve_students(students, train_ids, "exposure")
        if need_gkt:
            halve_students(gkt_students, train_ids, "concept")
        #end if
        print("--half: scoring only the latter half of each test trace.", flush=True)
    #end if

    max_seq_len = args.max_seq_len if args.max_seq_len > 0 else None
    train_max_seq_len = args.train_max_seq_len if args.train_max_seq_len > 0 else None
    if max_seq_len is None:
        print("Evaluating on uncapped traces (--max-seq-len 0), matching all four training "
              "scripts' own final test evaluation.", flush=True)
    #end if

    print("Loading checkpoints:", flush=True)
    collected = OrderedDict()

    # DKT+, GKT and SAINT+ are collected before the in-place normalization
    # below. None reads a normalized field (see the module docstring), but
    # keeping the raw traces until the answer model needs them removes the
    # question.

    if "dkt" in selected:
        dkt_model = load_dkt_model(args, num_topics, device)
        instances, native = collect_dkt_plus(
            dkt_model, students, test_ids, max_seq_len, args.eval_batch_size, device,
            (args.lambda_r, args.lambda_w1, args.lambda_w2), half=args.half)
        collected["dkt"] = {
            "instances": canonicalize(instances), "native_loss": native,
            "native_label": "DKT+ 4-term    ",
        }
        del dkt_model
        release_cuda_cache()
    #end if

    if "gkt" in selected:
        gkt_model = load_gkt_model(args, num_topics, device)
        adjacency = build_gkt_adjacency(args, gkt_students, train_ids, num_topics, device)
        instances, native = collect_gkt(
            gkt_model, gkt_students, test_ids, adjacency, max_seq_len, args.eval_batch_size, device,
            half=args.half)
        collected["gkt"] = {
            "instances": canonicalize(instances), "native_loss": native,
            "native_label": "GKT next-step  ",
        }
        del gkt_model, adjacency
        release_cuda_cache()
    #end if

    if "saint" in selected:
        saint_model, window = load_saint_model(args, saint_traces, num_topics, device)
        # Default: non-overlapping windows, exactly as
        # junyi_saint_plus.build_windows is called by its own main().
        stride = args.saint_stride if args.saint_stride > 0 else window
        if stride > window:
            raise SystemExit(
                f"--saint-stride {stride} exceeds the checkpoint's attention window {window}, "
                "which would skip interactions entirely.")
        #end if
        instances, native = collect_saint_plus(
            saint_model, saint_students, test_ids, window, stride, max_seq_len,
            args.saint_batch_size, device, drop_first_step=not args.all_steps, half=args.half)
        collected["saint"] = {
            "instances": canonicalize(instances), "native_loss": native,
            "native_label": "SAINT+ BCE     ",
        }
        del saint_model
        release_cuda_cache()
    #end if

    if "answer" in selected:
        prerequisite = torch.load(args.prerequisite_path)
        graph_adjacency = prerequisite["adjacency"]
        if args.gkt_edge:
            # The exact training-split-only overlay junyi_answer_train.py
            # applies under --gkt-edge (halving the training traces itself
            # under --half); must match what the checkpoint saw.
            graph_adjacency = gkt_edge_adjacency(
                graph_adjacency, args.gkt_traces_path, train_ids, num_topics,
                args.transition_mass, args.transition_min_count, half=args.half)
        #end if
        edge_index, edge_type = build_graph(graph_adjacency)
        edge_index = edge_index.to(device)
        edge_type = edge_type.to(device)

        wrapper = load_answer_model(args, num_topics, device)

        # junyi_answer_train.main()'s exact preprocessing, via the same
        # function: --to-ones, clip exposure/hints (not dt) at --clamp-max,
        # --log-vals, --norm-time, max-normalize by the *training* split's
        # maximum, then --norm-input.
        preprocess_students(
            students, train_ids, to_ones=args.to_ones, clamp_max=args.clamp_max,
            log_vals=args.log_vals, norm_time=args.norm_time, norm_input=args.norm_input)

        class_weights = None
        if args.balance:
            # Computed over the training split with the *training*
            # --max-seq-len, so the native loss matches the training log
            # rather than being recomputed against the uncapped test cap.
            class_weights = compute_class_weights(
                students, train_ids, train_max_seq_len, beta=args.beta).to(device)
        elif args.proportion:
            class_weights = compute_proportion_weights(students, train_ids, train_max_seq_len).to(device)
        #end if/elif
        if class_weights is not None:
            print(f"Class weights (incorrect, correct): {class_weights.tolist()}", flush=True)
        #end if
        focal_gamma = args.focal_gamma if args.focal else None

        instances, native = collect_answer_model(
            wrapper, students, test_ids, num_topics, max_seq_len, edge_index, edge_type,
            args.eval_batch_size, device, drop_first_step=not args.all_steps,
            class_weights=class_weights, focal_gamma=focal_gamma,
            logit_lambda=args.logit_lambda, eps=args.eps, half=args.half)
        collected["answer"] = {
            "instances": canonicalize(instances), "native_loss": native,
            "native_label": "answer CE      ",
        }
        del wrapper
        release_cuda_cache()
    #end if

    aligned = instances_aligned(collected, args.all_steps)
    if not aligned:
        kept = ", ".join(name for name in FIRST_STEP_MODELS if name in collected)
        print("")
        print(f"WARNING: --all-steps keeps the t=0 predictions of {kept}, which GKT and "
              "DKT+ never make. The models are no longer scored on the same instances, so the "
              "alignment check and the cross-model agreement section are skipped.", flush=True)
    else:
        assert_aligned(collected)
    #end if/else

    # Behavioural context is model-independent, so build it once against the
    # first model's (canonically ordered) instances and reuse it -- valid only
    # while the instance sets are aligned.
    context = None
    if aligned and collected:
        first = next(iter(collected.values()))["instances"]
        context = build_context(first, students)
    #end if

    # Collection order is dictated by the normalization ordering (the answer
    # model must run last); report in the stable MODEL_NAMES order instead.
    report_order = [name for name in MODEL_NAMES if name in collected]

    for name in report_order:
        entry = collected[name]
        metrics = evaluate_predictions(entry["instances"], args.thresholds)
        entry["metrics"] = metrics
        print_model_metrics(name, metrics, entry["native_loss"], entry["native_label"])
    #end for

    print_summary(collected, report_order, args.thresholds)

    if args.min_steps is not None:
        # Comparable metrics only: the native losses are whole-split objectives.
        for name in report_order:
            entry = collected[name]
            cold, warm = cold_warm_instances(entry["instances"], args.min_steps)
            entry["cold_metrics"] = evaluate_predictions(cold, args.thresholds)
            entry["warm_metrics"] = evaluate_predictions(warm, args.thresholds)
        #end for
        print_summary(collected, report_order, args.thresholds, key="cold_metrics",
                      title=f"Summary on cold-start interactions (step < {args.min_steps})")
        print_summary(collected, report_order, args.thresholds, key="warm_metrics",
                      title=f"Summary on warm-start interactions (step >= {args.min_steps})")
        print_cold_warm_accuracy(collected, report_order, args.thresholds, args.min_steps)
    #end if

    if args.ood:
        # Native losses are each training script's whole-split objective, so
        # only the comparable metrics are recomputed on this subset.
        unseen_steps = load_ood_split(students)["unseen_steps"]
        for name in report_order:
            entry = collected[name]
            entry["unseen_instances"] = unseen_step_instances(entry["instances"], unseen_steps)
            entry["unseen_metrics"] = evaluate_predictions(entry["unseen_instances"], args.thresholds)
            print_model_metrics(name, entry["unseen_metrics"], title="test metrics on unseen-topic interactions")
        #end for
        print_summary(collected, report_order, args.thresholds, key="unseen_metrics",
                      title="Summary on unseen-topic interactions (comparable BCE / AUC / accuracy at each threshold)")
    #end if

    # One curve per model, of the same logits/labels its AUC above ranks.
    if not args.no_roc:
        roc_path = args.roc_path or os.path.join(
            "plots", f"junyi_test_roc{'_ood' if args.ood else ''}.png")
        plot_roc_curves(
            [(name, collected[name]["instances"]["logit"], collected[name]["instances"]["label"],
              collected[name]["metrics"]["auc"]) for name in report_order],
            roc_path, "Junyi test: P(correct) ROC")
        if args.ood:
            plot_roc_curves(
                [(name, collected[name]["unseen_instances"]["logit"],
                  collected[name]["unseen_instances"]["label"],
                  collected[name]["unseen_metrics"]["auc"]) for name in report_order],
                suffixed(roc_path, "_unseen"), "Junyi test, unseen-topic interactions: P(correct) ROC")
        #end if
    #end if

    if not args.no_diagnostics:
        for name in report_order:
            entry = collected[name]
            per_model_context = context if aligned else None
            if per_model_context is not None and \
                    per_model_context["prev_correct"].numel() != entry["instances"]["label"].numel():
                per_model_context = None
            #end if
            print_diagnostics(name, entry["instances"], per_model_context,
                              args.diagnostic_threshold)
        #end for

        if aligned and len(collected) > 1:
            print_agreement(cross_model_agreement(collected, args.diagnostic_threshold),
                            args.diagnostic_threshold)
        #end if
    #end if

    if args.dump_dir:
        os.makedirs(args.dump_dir, exist_ok=True)
        for name in report_order:
            path = os.path.join(args.dump_dir, f"junyi_test_{name}.pt")
            torch.save(collected[name]["instances"], path)
            print(f"Wrote per-instance predictions for '{name}' to {path}", flush=True)
        #end for
    #end if
#end main


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate junyi_answer_train.py's answer model, gkt.py's GKT model, "
                    "junyi_dkt_plus.py's DKT+ model and junyi_saint_plus.py's SAINT+ model on "
                    "one shared Junyi test split.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--num-students", type=int, default=None,
        help="Number of students to load, split into train/valid/test with the same "
             "reproducible selection/split (junyi_train.select_and_split_students) all four "
             "training scripts use. Must match the value the checkpoints were trained with. "
             "Default: the entire dataset.",
    )
    parser.add_argument(
        "--ood", action="store_true",
        help="Test on preprocess_junyi_ood.py's split (test students quizzing topics no train/valid "
             "student does), loading by default the _ood checkpoints the training scripts' --ood saved; "
             "--num-students is ignored. Also reports every model's metrics on the test interactions "
             "on those unseen topics.",
    )
    parser.add_argument(
        "--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES),
        help="Which models to evaluate.",
    )
    parser.add_argument(
        "--max-seq-len", type=int, default=0,
        help="Cap each student's trace to this many of their earliest interactions before "
             "padding. 0 disables capping, which is what all four training scripts do for "
             "their own final test evaluation -- note this makes GKT very slow, since "
             "GKTModel.forward runs one Python-level step per timestep. This is unrelated to "
             "SAINT+'s attention window (--saint-window), which caps how far back one of its "
             "predictions can see, not how much of the trace is evaluated.",
    )
    parser.add_argument(
        "--all-steps", action="store_true",
        help="Also score the t=0 predictions of the answer model (made from the learned initial "
             "hidden state alone) and SAINT+ (made from the start token alone). GKT and DKT+ "
             "have no counterpart to them, so this breaks cross-model comparability unless they "
             "are the only models selected -- see the module docstring.",
    )
    parser.add_argument(
        "--half", action="store_true",
        help="For checkpoints trained with --half: every model still reads each test "
             "student's whole trace, but only predictions on the latter half "
             "(junyi_train.half_point onwards) are scored -- metrics, diagnostics and native "
             "losses alike. The training students' first halves are used to rebuild the "
             "graphs, column scales and class weights, as the training scripts did.",
    )
    parser.add_argument(
        "--min-steps", type=int, default=None,
        help="Minimum number of earlier interactions in the student's trace for a prediction "
             "to not count as cold start. When set, metrics are also reported separately for "
             "the cold-start (step < MIN_STEPS) and warm-start (step >= MIN_STEPS) "
             "interactions, alongside the full trace -- see the module docstring.",
    )
    parser.add_argument("--eval-batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--thresholds", type=float, nargs="+", default=list(THRESHOLDS),
        help="Decision thresholds on P(correct) at which accuracy/precision/recall/F1 are "
             "reported. Precision/recall/F1 are for the minority gold class.",
    )
    parser.add_argument(
        "--diagnostic-threshold", type=float, default=0.5,
        help="Threshold used to define a 'misclassified' example in the diagnostics section.",
    )
    parser.add_argument("--no-diagnostics", action="store_true",
                        help="Skip the misclassification diagnostics and print metrics only.")
    parser.add_argument(
        "--dump-dir", default=None,
        help="If set, write each model's per-instance predictions (logit/label/topic/step/"
             "student/seq_len) there as a .pt for further analysis.",
    )
    parser.add_argument(
        "--roc-path", default=None,
        help="Where to save the plot of every model's ROC curve on one set of axes (format from "
             "the extension). Under --ood a second plot of the unseen-topic interactions is saved "
             "next to it with an _unseen suffix. Default: plots/junyi_test_roc.png "
             "(_ood.png under --ood).",
    )
    parser.add_argument("--no-roc", action="store_true", help="Skip the ROC plot.")

    parser.add_argument("--traces-path", default=TRACES_PATH)
    parser.add_argument("--gkt-traces-path", default=GKT_TRACES_PATH)
    parser.add_argument("--saint-traces-path", default=saint_mod.SAINT_TRACES_PATH)
    parser.add_argument("--prerequisite-path", default=PREREQUISITE_PATH)

    answer = parser.add_argument_group(
        "answer model (junyi_answer_train.py)",
        "The architecture flags must match the checkpoint being loaded -- they change the "
        "state_dict's shape or the graph the model conditions on.")
    answer.add_argument("--scorer-type", choices=SCORER_TYPES, default="gnn")
    answer.add_argument(
        "--propagate", action="store_true",
        help="--scorer-type softmin only: the head soft-mins over the queried topic's "
             "transitive prerequisites too (junyi_answer_train.py --propagate).")
    answer.add_argument(
        "--answer-model-path", default=None,
        help="Scorer head state_dict. Default: the --scorer-type's path from "
             "junyi_answer_train.py.")
    answer.add_argument(
        "--base-model-path", default=None,
        help="Base xKTGNNModel state_dict the scorer sits on. Point this at "
             "junyi_answer_train.py's --fine-tuned-model-path/--scratch-model-path output if "
             "the scorer was trained with --train-base/--full-train/--scratch. Default: "
             f"{BASE_MODEL_PATH} (or {BASE_MODEL_PATH_WITH_CONCEPTS} under --with-concepts; "
             "the _gnn_out variant of either under --gnn-out, the gru-only one under --gru-only).")
    answer.add_argument(
        "--base-source", choices=["pretrained", "fine-tuned", "scratch"], default="pretrained",
        help="Which base checkpoint the scorer was trained on top of, which decides the default "
             "--base-model-path: 'pretrained' is junyi_train.py's output (the scorer was trained "
             "with the base frozen), 'fine-tuned' is junyi_answer_train.py's --train-base/"
             "--full-train output, 'scratch' is its --scratch output. Combined with "
             "--with-concepts to pick the exact file.")
    answer.add_argument(
        "--with-concepts", action="store_true",
        help="Use xKTGNNWithConcepts as the base model instead of xKTGNNModel. Must match how "
             "the checkpoint was trained -- the two state_dicts are not interchangeable.")
    answer.add_argument(
        "--gnn-out", action="store_true",
        help="Use GRUModelWithRGCN as the base model, as junyi_answer_train.py's --gnn-out does: "
             "the GRU stack runs over the whole sequence first and the RGCN is applied to its "
             "output at each step. Combines with --with-concepts (its concepts variant). "
             "Switches the default --base-model-path to the _gnn_out variant of the one "
             "--base-source/--with-concepts select; the scorer head's default path is unchanged, "
             "since the training script does not suffix it. Must match training.")
    answer.add_argument(
        "--gru-only", action="store_true",
        help="Use GRUModel (no RGCN) as the base model, as junyi_answer_train.py's --gru-only "
             "does, and switch the default --base-model-path to its gru-only counterpart. "
             "Mutually exclusive with --with-concepts and --gnn-out.")
    answer.add_argument(
        "--hidden-size", type=int, default=None,
        help="The base model's hidden size, for checkpoints trained with "
             "junyi_answer_train.py --scratch --hidden-size. Default: junyi_model.HIDDEN_SHAPE.")
    answer.add_argument(
        "--gru-layers", type=int, default=None,
        help="Depth of the base model's per-topic GRU stack. Default: the base model class's "
             "own (3, or 2 for xKTGNNWithConcepts).")
    answer.add_argument("--gnn-layers", type=int, default=2,
                        help="Number of RGCN layers in the base model. Ignored under --gru-only.")
    answer.add_argument("--mlp-layers", type=int, default=2,
                        help="Number of linear layers in the base model's prediction head.")
    answer.add_argument("--no-layernorm", action="store_true",
                        help="Base model built with every LayerNorm replaced by the identity.")
    answer.add_argument("--no-gnn-bias", action="store_true",
                        help="Base model's RGCN layers built without their additive bias.")
    answer.add_argument(
        "--logit-softcap", type=float, default=LOGIT_SOFTCAP,
        help="Soft-cap on the base model's per-topic logits, C * tanh(x / C); 0 disables it. "
             "Used by xKTGNNModel and by --gnn-out's GRUModelWithRGCN only. Does not change the "
             "state_dict, so a mismatch loads silently.")
    answer.add_argument(
        "--out-global", action="store_true",
        help="Give the base model's global node outgoing RGCN edges (global -> topic). Does "
             "not change the state_dict, so a mismatch loads silently.")
    answer.add_argument(
        "--in-global", action="store_true",
        help="Give the base model's global node incoming RGCN edges (topic -> global). Does "
             "not change the state_dict, so a mismatch loads silently.")
    answer.add_argument("--multiple-gru", action="store_true")
    answer.add_argument("--out-bias", action="store_true")
    answer.add_argument(
        "--full-gnn", action="store_true",
        help="Build the base model's RGCN with a full weight matrix per relation instead of "
             "RGCN's basis decomposition (junyi_model.py's RGCNConv). Must match how the "
             "checkpoint was trained -- basis/att are replaced by a single weight, so the two "
             "state_dicts are not interchangeable.")
    answer.add_argument("--local", action="store_true")
    answer.add_argument("--dropout", type=float, default=DROPOUT)
    answer.add_argument("--bptt", type=int, default=TRUNCATED_BPTT_STEPS)
    answer.add_argument(
        "--gkt-edge", action="store_true",
        help="Overlay gkt_preprocess.py's training-split transition edges onto the base RGCN's "
             "graph, as junyi_answer_train.py's --gkt-edge does. Must match training.")
    answer.add_argument(
        "--transition-mass", type=float, default=TRANSITION_MASS,
        help="Under --gkt-edge, keep each topic's smallest successor set covering this fraction "
             "of its outgoing transitions instead of thresholding transition strength at "
             f"{GKT_EDGE_THRESHOLD}. Must match training.")
    answer.add_argument(
        "--transition-min-count", type=int, default=TRANSITION_MIN_COUNT,
        help="Under --gkt-edge --transition-mass, the fewest observed transitions an edge needs. "
             "Must match training.")
    answer.add_argument(
        "--clamp-max", type=float, default=INPUT_CLAMP_MAX,
        help="Clip exposure and hints (not dt) to at most this before computing the "
             "training-max column scales, as junyi_answer_train.main() does. 0 disables the "
             "clip (junyi_train.py's own main() normalizes without clipping).")
    answer.add_argument(
        "--to-ones", action="store_true",
        help="Reproduce junyi_answer_train.py's --to-ones input binarization. Does not change "
             "the state_dict, so a mismatch loads silently. Must match training.")
    answer.add_argument(
        "--log-vals", action="store_true",
        help="Reproduce junyi_answer_train.py's --log-vals (log1p of exposure/hints). Does not "
             "change the state_dict, so a mismatch loads silently. Must match training.")
    answer.add_argument(
        "--norm-time", action="store_true",
        help="Reproduce junyi_answer_train.py's --norm-time (log1p of dt). Does not change the "
             "state_dict, so a mismatch loads silently. Must match training.")
    answer.add_argument(
        "--norm-input", action="store_true",
        help="Reproduce junyi_answer_train.py's --norm-input (divide by the training split's "
             "nonzero std). Does not change the state_dict, so a mismatch loads silently. "
             "Must match training.")
    answer.add_argument(
        "--train-max-seq-len", type=int, default=MAX_SEQ_LEN,
        help="The --max-seq-len the answer model was TRAINED with, used only to reproduce "
             "--balance's/--proportion's class weights. 0 means uncapped.")
    balance_group = answer.add_mutually_exclusive_group()
    balance_group.add_argument("--balance", action="store_true",
                               help="Reproduce junyi_answer_train.py's --balance weighting in the "
                                    "reported native loss. Must match training.")
    balance_group.add_argument("--proportion", action="store_true",
                               help="Reproduce junyi_answer_train.py's --proportion weighting in the "
                                    "reported native loss. Must match training.")
    answer.add_argument("--beta", type=float, default=EFFECTIVE_NUM_BETA)
    answer.add_argument("--focal", action="store_true",
                        help="Reproduce junyi_answer_train.py's --focal loss in the reported "
                             "native loss. Must match training.")
    answer.add_argument("--focal-gamma", type=float, default=FOCAL_GAMMA)
    answer.add_argument("--logit-lambda", type=float, default=LOGIT_LAMBDA)
    answer.add_argument("--eps", type=float, default=EPS)

    gkt_group = parser.add_argument_group("GKT model (gkt.py)")
    gkt_group.add_argument("--gkt-model-path", default=None,
                             help=f"Default: {gkt_mod.MODEL_PATH} ({ood_path(gkt_mod.MODEL_PATH)} under --ood).")
    gkt_group.add_argument(
        "--gkt-embed-size", type=int, default=None,
        help="Override the embedding size. Default: inferred from the checkpoint's own tensor "
             f"shapes (gkt.py currently declares {gkt_mod.EMBED_SIZE}).")
    gkt_group.add_argument(
        "--gkt-hidden-size", type=int, default=None,
        help="Override the hidden size. Default: inferred from the checkpoint "
             f"(gkt.py currently declares {gkt_mod.HIDDEN_SIZE}).")
    gkt_group.add_argument(
        "--gkt-mlp-hidden-size", type=int, default=None,
        help="Override the MLP hidden size. Default: inferred from the checkpoint "
             f"(gkt.py currently declares {gkt_mod.MLP_HIDDEN_SIZE}).")
    gkt_group.add_argument("--gkt-dropout", type=float, default=gkt_mod.DROPOUT)
    gkt_group.add_argument(
        "--gkt-adjacency-source", choices=["transition", "prerequisite"], default="transition",
        help="Graph GKTModel conditions on, rebuilt as gkt.py's main() does. Must match "
             "training.")
    gkt_group.add_argument("--no-compile", action="store_true",
                           help="Construct GKTModel without torch.compile on its per-timestep "
                                "body (avoids compile warm-up for a short eval-only run).")

    dkt_group = parser.add_argument_group("DKT+ model (junyi_dkt_plus.py)")
    dkt_group.add_argument("--dkt-model-path", default=None,
                             help=f"Default: {dkt_mod.MODEL_PATH} ({ood_path(dkt_mod.MODEL_PATH)} under --ood).")
    dkt_group.add_argument(
        "--dkt-hidden-size", type=int, default=None,
        help="Override the LSTM hidden size. Default: inferred from the checkpoint "
             f"(junyi_dkt_plus.py currently declares {dkt_mod.HIDDEN_SIZE}).")
    dkt_group.add_argument("--dkt-dropout", type=float, default=dkt_mod.DROPOUT)
    dkt_group.add_argument("--lambda-r", type=float, default=dkt_mod.LAMBDA_R)
    dkt_group.add_argument("--lambda-w1", type=float, default=dkt_mod.LAMBDA_W1)
    dkt_group.add_argument("--lambda-w2", type=float, default=dkt_mod.LAMBDA_W2)

    saint_group = parser.add_argument_group(
        "SAINT+ model (junyi_saint_plus.py)",
        "The elapsed/lag embedding modes are inferred from the checkpoint's keys.")
    saint_group.add_argument("--saint-model-path", default=None,
                             help=f"Default: {saint_mod.MODEL_PATH} ({ood_path(saint_mod.MODEL_PATH)} under --ood).")
    saint_group.add_argument(
        "--saint-window", type=int, default=None,
        help="Override the attention/window size. Default: inferred from the checkpoint's "
             "positional embedding table, which is a hard limit on it "
             f"(junyi_saint_plus.py currently declares {saint_mod.MAX_SEQ_LEN}).")
    saint_group.add_argument(
        "--saint-stride", type=int, default=0,
        help="Step between consecutive windows of one student. 0 (the default) means "
             "--saint-window, i.e. the non-overlapping windows junyi_saint_plus.py's own "
             "main() evaluates with by default. A smaller value re-scores each interaction from "
             "every window covering it and keeps the copy with the deepest history, which "
             "removes the per-window cold start at the cost of no longer reproducing that "
             "script's reported test loss -- see the module docstring.")
    saint_group.add_argument(
        "--saint-d-model", type=int, default=None,
        help="Override the model width. Default: inferred from the checkpoint "
             f"(junyi_saint_plus.py currently declares {saint_mod.D_MODEL}).")
    saint_group.add_argument(
        "--saint-d-ff", type=int, default=None,
        help="Override the feed-forward width. Default: inferred from the checkpoint "
             f"(junyi_saint_plus.py currently declares {saint_mod.D_FF}).")
    saint_group.add_argument(
        "--saint-num-layers", type=int, default=None,
        help="Override the encoder/decoder layer count. Default: inferred from the checkpoint "
             f"(junyi_saint_plus.py currently declares {saint_mod.NUM_LAYERS}).")
    saint_group.add_argument(
        "--saint-num-heads", type=int, default=saint_mod.NUM_HEADS,
        help="Attention head count. Unlike the other sizes this CANNOT be inferred from the "
             "checkpoint (nn.MultiheadAttention's packed in_proj_weight has the same shape for "
             "every head count), so it must be set here to whatever junyi_saint_plus.py was "
             "run with -- a wrong value loads silently and splits the attention differently "
             "than it was trained.")
    saint_group.add_argument("--saint-dropout", type=float, default=saint_mod.DROPOUT)
    saint_group.add_argument(
        "--saint-batch-size", type=int, default=saint_mod.BATCH_SIZE,
        help="Evaluation batch size for SAINT+ only. Its batch axis is windows rather than "
             "students, so --eval-batch-size (a student count) does not apply.")

    args = parser.parse_args()
    if args.gru_only and args.with_concepts:
        parser.error("--gru-only and --with-concepts are mutually exclusive.")
    #end if
    if args.gru_only and args.gnn_out:
        parser.error("--gru-only and --gnn-out are mutually exclusive.")
    #end if
    if args.propagate and args.scorer_type != "softmin":
        parser.error("--propagate requires --scorer-type softmin.")
    #end if
    if args.min_steps is not None and args.min_steps < 0:
        parser.error("--min-steps must be non-negative.")
    #end if
    # Resolved here rather than as argparse defaults, since they depend on --ood.
    for attr, path in (("gkt_model_path", gkt_mod.MODEL_PATH), ("dkt_model_path", dkt_mod.MODEL_PATH),
                       ("saint_model_path", saint_mod.MODEL_PATH)):
        if getattr(args, attr) is None:
            setattr(args, attr, ood_path(path, args.ood))
        #end if
    #end for
    return args
#end parse_args


if __name__ == "__main__":
    main()
#end if
