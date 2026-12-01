import argparse
import copy
import os
import random
from typing import Optional

import torch
import torch.nn.functional as F
from torch import optim
from torch.utils.data import TensorDataset, DataLoader

torch.set_float32_matmul_precision('high')

from .assistments_model import xKTGNNModel, xKTGNNWithConcepts, GRUModel, CONCEPT_MODES, HIDDEN_SHAPE, TOPIC_INPUT_LENGTH, TRUNCATED_BPTT_STEPS
from .gkt_preprocess import build_transition_graph, build_binary_transition_graph
from .preprocess_assistments_ood import OOD_SPLIT_PATH

print(f"TRAINING WITH CUDA: {torch.cuda.is_available()}", flush=True)

# One relation type: the topic prerequisite graph, both directions sharing it
# (see build_graph). The RGCN adds GLOBAL_RELATIONS more for the global node.
# ASSISTments has no misconception/derived-relation data, unlike CS1's REQUIRED +
# DERIVED (4 relations) -- see xktsim_train.py.
NUM_RELATIONS = 1
NUM_BASES = 2

DROPOUT = 0.2
EPOCHS = 200
LR = 0.01
L2 = 0.0
BATCH_SIZE = 32

# Early stopping: training stops once this many consecutive epochs pass
# without a new best (lowest) validation loss.
PATIENCE = 10

# Default beta for compute_class_weights' effective-number-of-samples class
# weighting (Cui et al. 2019, https://arxiv.org/pdf/1901.05555). The paper
# sweeps beta in {0.9, 0.99, 0.999, 0.9999} and notes it should sit close to
# 1, larger for larger datasets -- 0.9999 is its largest/most aggressive
# tested value.
EFFECTIVE_NUM_BETA = 0.9999

# Default focusing parameter for loss_func's focal-loss option (Lin et al.
# 2017, https://arxiv.org/pdf/1708.02002) -- 2.0 is the value that paper
# found worked best across its experiments.
FOCAL_GAMMA = 2.0

# Raw logits are clamped to +/- this bound immediately before every
# binary_cross_entropy_with_logits call (loss_func here, and
# assistments_answer_train.py's answer_cross_entropy_loss/prerequisite_answer_loss).
# sigmoid(30) is within 1e-13 of 1, so this leaves well-calibrated predictions
# untouched -- it only matters once a logit has already grown past the point
# where the sigmoid is saturated anyway. Without it, an unregularized BCE
# loss (L2=0.0 by default) trained against real, often near-separable
# correct/incorrect labels has no finite minimizer: gradients keep pushing
# the logit further from 0 epoch after epoch (fastest under --full-train/
# --scratch --no-base-loss, where there's no auxiliary mastery loss pulling
# it back toward a calibrated probability), until it eventually overflows
# float32 and binary_cross_entropy_with_logits's internal max(x,0) - x*z
# term hits an inf - inf -> NaN. Clamping the logit gives it zero gradient
# past the bound, capping the drift before it can reach that point.
LOGIT_CLAMP = 30.0

# Caps each student's trace to at most this many of their earliest
# interactions. ASSISTments' per-student sequence lengths are extremely
# long-tailed (median ~19, 90th percentile ~150, but the longest students run
# to ~1,000 interactions). build_padded_tensors pads every sequence in a split
# to its single longest member, and CausalDotProductAttention
# (assistments_model.py) costs O(seq^2) per topic node, so one such outlier
# balloons memory for the whole batch.
MAX_SEQ_LEN = 200

# Fixed so that student selection/splitting is reproducible across runs, and
# so assistments_answer_train.py (which imports select_and_split_students from
# here) reconstructs the exact same split.
SEED = 1234
TRAIN_FRAC = 0.7
VALID_FRAC = 0.2
# Remainder (1 - TRAIN_FRAC - VALID_FRAC) = test fraction.

MODEL_PATH = os.path.join("data", "models", "assistments", "assistments_base.pt")
# Separate default output path for --with-concepts (xKTGNNWithConcepts):
# its state_dict has an extra concept_embedding parameter xKTGNNModel
# doesn't, and its RGCN's conv1 is shaped for a 2*HIDDEN_SHAPE input rather
# than HIDDEN_SHAPE, so the two architectures' state_dicts aren't
# interchangeable -- saving both to MODEL_PATH would let one silently
# clobber (and fail to load into) the other.
MODEL_PATH_WITH_CONCEPTS = os.path.join("data", "models", "assistments", "assistments_base_with_concepts.pt")
# Separate default output path for --gru-only (GRUModel): it has no rgcn.*
# parameters, so its state_dict isn't interchangeable with xKTGNNModel's.
MODEL_PATH_GRU_ONLY = os.path.join("data", "models", "assistments", "assistments_base_gru_only.pt")


def with_concepts_path(path, with_concepts):
    """Default model path for --with-concepts gru/mlp: `path` (the plain or
    --gru-only default) with a _with_concepts_<mode> suffix, since each
    mode's state_dict differs from the others'. Returns `path` unchanged
    when with_concepts is None. Not for "gnn", which has its own
    *_WITH_CONCEPTS defaults."""
    if with_concepts is None:
        return path
    #end if
    root, ext = os.path.splitext(path)
    return f"{root}_with_concepts_{with_concepts}{ext}"
#end with_concepts_path


def check_concept_flags(args):
    """--gru-only has no RGCN for --with-concepts gnn to feed."""
    if args.gru_only and args.with_concepts == "gnn":
        raise ValueError("--gru-only can't be combined with --with-concepts gnn (only gru or mlp)")
    #end if
#end check_concept_flags
TRACES_PATH = os.path.join("data", "assistments", "traces.pt")
# Unlike the Junyi pipeline there is no prerequisite.pt on disk by default:
# ASSISTments ships no prerequisite relations, so the graph is derived from
# the training split (build_prerequisite_adjacency). --prerequisite-path
# stays available for a hand-authored or externally sourced skill graph, in
# the same {"topics", "adjacency"} format preprocess_junyi.py wrote.
PREREQUISITE_PATH = None

# Threshold on gkt_preprocess.build_transition_graph's row-normalized
# transition strength above which an edge is kept by
# build_prerequisite_adjacency. Matches the threshold Junyi's
# junyi_answer_train.py --gkt-edge overlay used. Because each row of the
# transition matrix is a distribution summing to 1, a threshold above 0.5
# admits at most one outgoing edge per topic, so the derived graph stays
# sparse and its transitive closure stays shallow.
TRANSITION_THRESHOLD = 0.5

# --transition-mass: if set, the RGCN's graph is instead
# gkt_preprocess.build_binary_transition_graph's -- each topic keeps the
# smallest set of successors covering this much of its outgoing transitions
# -- rather than the > TRANSITION_THRESHOLD cut. None (default) keeps the
# threshold graph, so checkpoints trained before this option existed still
# rebuild the graph they were trained on. TRANSITION_MIN_COUNT is the
# minimum number of observed transitions an edge needs under that mode.
TRANSITION_MASS = None
TRANSITION_MIN_COUNT = 5


def build_prerequisite_adjacency(students, train_ids, num_topics, threshold=TRANSITION_THRESHOLD):
    """The (num_topics, num_topics) bool adjacency the RGCN conditions on,
    in build_graph's convention: adjacency[i, j] = True means topic i
    "requires" topic j.

    ASSISTments has no prerequisite annotations of any kind -- the Junyi
    pipeline read them out of exercise_table.csv's `prerequisites` column,
    which has no counterpart here. This derives a stand-in from how students
    actually move between skills: gkt_preprocess.build_transition_graph's
    statistics-based transition graph (GKT, Nakagawa et al. 2019, section
    2.2), thresholded at `threshold`. An edge j -> i in that graph means
    skill i was frequently answered immediately after skill j, which is read
    here as "i tends to follow j", i.e. i requires j.

    Built from `train_ids` only, and therefore only callable *after* the
    train/valid/test split: computing it over the whole population would leak
    validation/test students' own transition statistics into the fixed graph
    the model conditions on at eval time.

    students: dict[user_id -> trace dict], as loaded from traces.pt -- only
    the "concept" field is read (see build_transition_graph).
    """
    transition = build_transition_graph({sid: students[sid] for sid in train_ids}, num_topics)
    # transition[j, i] is "i follows j"; adjacency[i, j] is "i requires j".
    adjacency = (transition > threshold).t().clone()
    adjacency.fill_diagonal_(False)
    return adjacency
#end build_prerequisite_adjacency


def load_prerequisite_adjacency(students, train_ids, num_topics, path=None,
                                threshold=TRANSITION_THRESHOLD):
    """build_prerequisite_adjacency, unless `path` names an external
    prerequisite graph file ({"topics", "adjacency"}, the format
    preprocess_junyi.py wrote) to use instead. Shared by every training/eval
    script here so they all condition on the same graph."""
    if path:
        adjacency = torch.load(path)["adjacency"].bool()
        if adjacency.shape != (num_topics, num_topics):
            raise RuntimeError(
                f"The prerequisite graph at {path} is {tuple(adjacency.shape)} but the loaded "
                f"traces have {num_topics} topics."
            )
        #end if
        print(f"Prerequisite graph: {int(adjacency.sum())} edge(s) loaded from {path}.", flush=True)
        return adjacency
    #end if

    adjacency = build_prerequisite_adjacency(students, train_ids, num_topics, threshold)
    print(f"Prerequisite graph: {int(adjacency.sum())} edge(s) derived from the training "
          f"split's skill transitions (strength > {threshold}).", flush=True)
    return adjacency
#end load_prerequisite_adjacency


def build_mass_transition_adjacency(students, train_ids, num_topics, mass, min_count):
    """build_prerequisite_adjacency's counterpart for --transition-mass: the
    training split's gkt_preprocess.build_binary_transition_graph, in
    build_graph's "i requires j" convention. Same leakage rule -- train_ids
    only, after the split."""
    transition = build_binary_transition_graph(
        {sid: students[sid] for sid in train_ids}, num_topics, mass, min_count)
    # transition[j, i] is "i follows j"; adjacency[i, j] is "i requires j".
    adjacency = transition.t().clone()
    adjacency.fill_diagonal_(False)
    return adjacency
#end build_mass_transition_adjacency


def load_graph_adjacencies(students, train_ids, num_topics, path=None,
                           threshold=TRANSITION_THRESHOLD, mass=TRANSITION_MASS,
                           min_count=TRANSITION_MIN_COUNT):
    """Returns (graph_adjacency, closure_adjacency): the graph the RGCN
    conditions on (build_graph), and the graph prerequisite_closure
    propagates mastery labels along. Shared by assistments_train.py and
    assistments_answer_train.py so both build the same pair.

    Both are load_prerequisite_adjacency's graph unless `mass` is set
    (--transition-mass) and no external `path` is given. Then the RGCN's
    graph becomes build_mass_transition_adjacency's, while label propagation
    stays on the thresholded graph -- the same split junyi_answer_train.py's
    --gkt-edge makes. A denser transition graph has cycles (topics that
    students move between in both directions), and a transitive closure
    over a cycle makes every topic on it a prerequisite of every other, so
    one correct answer would mark the whole cycle mastered.
    """
    closure_adjacency = load_prerequisite_adjacency(
        students, train_ids, num_topics, path, threshold)
    if path or mass is None:
        return closure_adjacency, closure_adjacency
    #end if

    graph_adjacency = build_mass_transition_adjacency(
        students, train_ids, num_topics, mass, min_count)
    print(f"RGCN graph: {int(graph_adjacency.sum())} edge(s) from the training split's "
          f"skill transitions (top-{mass} mass, >= {min_count} transitions); label "
          f"propagation stays on the strength > {threshold} graph.", flush=True)
    return graph_adjacency, closure_adjacency
#end load_graph_adjacencies


def build_graph(adjacency):
    """adjacency: (num_topics, num_topics) bool tensor, adjacency[i, j] =
    True means topic i requires topic j as a prerequisite (matches the
    "child requires parent" convention of build_prerequisite_adjacency
    above). Returns edge_index (2, E) and edge_type
    (E,) with a single relation type, 0, used for both directions: every
    "requires" edge i -> j and its transpose j -> i, so the RGCN learns one
    shared topic-topic transform regardless of direction. A pair linked both
    ways in `adjacency` yields each directed edge once."""
    adjacency = adjacency.bool()
    sources, targets = (adjacency | adjacency.t()).nonzero(as_tuple=True)

    edge_index = torch.stack([sources, targets], dim=0).long()
    edge_type = torch.zeros_like(sources).long()
    return edge_index, edge_type
#end build_graph


def prerequisite_closure(adjacency):
    """Transitive closure of the "requires" relation in `adjacency` (same
    convention as build_graph: adjacency[i, j] = True means topic i requires
    topic j). closure[i, j] = True iff topic j is a prerequisite of topic i,
    either directly or through a chain of intermediate topics -- used by
    build_padded_tensors to propagate a positive label on topic i to every
    topic i (transitively) requires. Relaxed to a fixed point since
    prerequisite chains can run several levels deep."""
    closure = adjacency.clone()
    changed = True
    while changed:
        reachable = closure | (closure.float() @ adjacency.float() > 0)
        changed = not torch.equal(reachable, closure)
        closure = reachable
    #end while
    return closure
#end prerequisite_closure


def select_and_split_students(students, num_students, ood=False):
    """Deterministically select up to `num_students` students (all, if None)
    from `students` and split them TRAIN_FRAC / VALID_FRAC / remainder into
    train/valid/test. Both the subset chosen and the split are reproducible
    via the fixed SEED, so assistments_answer_train.py can recreate the exact same
    split by calling this same function.

    ood: --ood -- return preprocess_assistments_ood.py's split instead
    (load_ood_split); num_students is then ignored, since that script chose
    the students.

    students: dict[user_id -> trace dict], as loaded from traces.pt.
    Returns (train_ids, valid_ids, test_ids), lists of user_id.
    """
    if ood:
        split = load_ood_split(students)
        return split["train_ids"], split["valid_ids"], split["test_ids"]
    #end if

    all_ids = sorted(students.keys())
    rng = random.Random(SEED)
    rng.shuffle(all_ids)

    if num_students is not None:
        all_ids = all_ids[:num_students]
    #end if

    n = len(all_ids)
    n_train = int(TRAIN_FRAC * n)
    n_valid = int(VALID_FRAC * n)

    train_ids = all_ids[:n_train]
    valid_ids = all_ids[n_train:n_train + n_valid]
    test_ids = all_ids[n_train + n_valid:]

    return train_ids, valid_ids, test_ids
#end select_and_split_students


def load_ood_split(students, path=OOD_SPLIT_PATH):
    """preprocess_assistments_ood.py's split (see that file for its fields),
    after checking every student it names is in `students` -- i.e. that the
    traces were built from the same rows."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"No OOD split at {path}; run preprocess_assistments_ood.py first.")
    #end if
    split = torch.load(path)
    missing = [sid for sid in split["train_ids"] + split["valid_ids"] + split["test_ids"] if sid not in students]
    if missing:
        raise RuntimeError(
            f"{len(missing)} student(s) of the OOD split at {path} are missing from the loaded traces. Run "
            "preprocess_assistments_ood.py with the --data/--keep-scaffolding/--filter the traces were built with.")
    #end if
    return split
#end load_ood_split


# --ood's help text, shared by every training script here.
OOD_HELP = (
    "Train/validate/test on preprocess_assistments_ood.py's split (70/20/10, test students quizzing "
    "skills no train/valid student does) instead of select_and_split_students'. --num-students is "
    "ignored. Checkpoints are saved to, and loaded from, the defaults with an _ood suffix "
    "(see ood_path). Default: the in-distribution split."
)


def ood_path(path, ood=True):
    """A default checkpoint path's --ood counterpart: `path` with an _ood
    suffix (always the last one), so a model trained on
    preprocess_assistments_ood.py's split never overwrites its
    in-distribution checkpoint, and every script's --ood loads it by default.
    `path` itself when ood is False. Explicitly given paths are used as-is."""
    if not ood:
        return path
    #end if
    root, ext = os.path.splitext(path)
    return f"{root}_ood{ext}"
#end ood_path


# --half's help text, shared by every training script here.
HALF_HELP = (
    "Train on only the first half of each training student's trace (see half_point), "
    "including the transition graph and class weights derived from it. Validation and "
    "test students keep their whole traces as input, but loss and metrics count only "
    "predictions on the latter half. Default: whole traces throughout."
)


def half_point(length):
    """--half's boundary for a trace of `length` interactions (an int or a
    long tensor of lengths): interactions [0, half_point) are the first half
    the model trains on, [half_point, length) the latter half validation and
    test are scored on. Rounds up, so a one-interaction trace keeps that
    interaction for training rather than becoming empty."""
    return (length + 1) // 2
#end half_point


def halve_students(students, student_ids, length_key):
    """--half: replaces each of student_ids' traces in `students` with its
    first half_point(T) interactions, so everything built from them
    afterwards (training tensors, class weights, the transition graph) sees
    only that prefix. Every tensor field is sliced along its step axis;
    anything else (e.g. saint_plus_traces.pt's scalar "start") is kept.
    Call this on the training split only -- validation/test keep their
    whole traces as input and are scored on the latter half instead (see
    latter_half_mask)."""
    for sid in student_ids:
        s = students[sid]
        h = half_point(s[length_key].shape[0])
        students[sid] = {
            field: value[:h] if torch.is_tensor(value) and value.dim() > 0 else value
            for field, value in s.items()
        }
    #end for
#end halve_students


def latter_half_mask(students, student_ids, length_key, max_len, step_offset=0):
    """(max_len, len(student_ids)) bool, True at (t, b) iff the interaction
    that grid step t is scored against -- t + step_offset, with step_offset
    1 for next-step models (GKT/DKT+) -- lies in student b's latter half
    (>= half_point of their full trace length). ANDed into an evaluation's
    validity mask under --half, so the model still reads the whole trace
    but only latter-half predictions count towards loss and metrics."""
    lengths = torch.tensor([students[sid][length_key].shape[0] for sid in student_ids], dtype=torch.long)
    step = torch.arange(max_len, dtype=torch.long).unsqueeze(1) + step_offset
    return step >= half_point(lengths).unsqueeze(0)
#end latter_half_mask


def minority_f1(TP, FP, FN, TN):
    """(precision, recall, F1) with whichever gold class is rarer as the
    "positive" class: positive-class counts are used as-is when positives
    are the minority, and swapped (TP <-> TN, FP <-> FN) otherwise. Ties
    keep the positive class. Takes 0-d tensors, so undefined ratios come
    out as nan rather than raising (see evaluate_in_batches)."""
    if TP + FN > FP + TN:
        TP, FP, FN, TN = TN, FN, FP, TP
    #end if
    p = TP / (TP + FP)
    r = TP / (TP + FN)
    f1 = 2 * p * r / (p + r)
    return p, r, f1
#end minority_f1


# Sphere-input fields (see assistments_model.TOPIC_INPUT_LENGTH) that get
# log-transformed by log_transform_students. "correct" is deliberately
# excluded: it's already bool-valued and build_padded_tensors indexes labels
# with s["correct"] directly as a boolean mask -- casting it to float there
# would break that indexing.
NORMALIZED_FIELDS = ("exposure", "hints")


def log_transform_students(students):
    """Replaces every student's NORMALIZED_FIELDS tensors with log1p of
    themselves -- in place, converted to float32 -- to compress their long
    right tail. This is the only scaling applied to them (no max-
    normalization), so it needs no training-split statistics. log1p rather
    than log: 0 maps to 0 and positive counts stay positive, so every
    exposure > 0 / == 0 test downstream (e.g. assistments_model.MultiGRUCell's
    update/maintain dispatch) is unchanged."""
    for s in students.values():
        for field in NORMALIZED_FIELDS:
            s[field] = torch.log1p(s[field].float())
        #end for
    #end for
#end log_transform_students


def build_padded_tensors(students, student_ids, num_topics, prereq_closure, max_seq_len: Optional[int] = MAX_SEQ_LEN):
    """Builds a right-padded (max_len, batch, num_topics, TOPIC_INPUT_LENGTH)
    input tensor and a matching (max_len, batch, num_topics) label tensor
    for the given student_ids.

    Per-topic input features are [exposure, hints, correct], all three from
    traces.pt already laid out per (step, topic) -- nonzero only at the topic
    touched at that step. The Junyi pipeline has a fourth, dt; ASSISTments
    carries no timestamp, so there is none here (see
    assistments_model.TOPIC_INPUT_LENGTH).

    Labels (calc_labels convention: -1 = unknown/skip, 0 = negative, 1 =
    positive):
      - 1 where labels_mastery is True (the student earned proficiency on
        that topic at that exact step).
      - 1 where the student answered correctly on that topic at the
        *previous* step -- carrying the positive label forward one
        timestep on the assumption that a student doesn't instantly forget
        a sphere they just answered correctly.
      - 0 where the student has not yet been exposed to that topic as of
        this step (cumulative exposure through this step is zero) -- an
        unseen topic is assumed unmastered.
      - -1 (skip) everywhere else -- e.g. a topic seen earlier but not
        mastered at this exact step, where we have no continuous mastery
        signal -- and for padded (beyond that student's real length) steps.
      - 1 for every (transitive) prerequisite of a topic labeled 1 by the
        rules above -- overriding whatever that prerequisite's label would
        otherwise have been, since a topic can't genuinely be mastered
        without also knowing what it depends on. See prerequisite_closure.

    prereq_closure: (num_topics, num_topics) bool tensor from
    prerequisite_closure(adjacency) -- prereq_closure[i, j] = True iff topic
    j is a (possibly transitive) prerequisite of topic i.

    max_seq_len: if not None, each student's trace is truncated to at most
    this many of their *earliest* interactions before padding, bounding
    max_len regardless of student_ids. Truncating from the start (rather
    than a sliding window) keeps the cumulative-exposure label logic below
    correct without needing to carry forward any state from before the
    window.
    """
    seqs = [students[sid] for sid in student_ids]
    batch = len(seqs)
    max_len = max((s["exposure"].shape[0] for s in seqs), default=0)
    if max_seq_len is not None:
        max_len = min(max_len, max_seq_len)
    #end if

    sphere = torch.zeros(max_len, batch, num_topics, TOPIC_INPUT_LENGTH)
    calc_labels = torch.full((max_len, batch, num_topics), -1.0)

    for i, s in enumerate(seqs):
        T = min(s["exposure"].shape[0], max_len)

        sphere[:T, i, :, 0] = s["exposure"][:T].float()
        sphere[:T, i, :, 1] = s["hints"][:T].float()
        sphere[:T, i, :, 2] = s["correct"][:T].float()

        # .float(), not .long(): log_transform_students maps an exposure of 1
        # to log(2) ~= 0.69, which .long() would truncate to 0 and make a
        # touched topic look untouched.
        cum_exposure = s["exposure"][:T].float().cumsum(dim=0)
        not_yet_exposed = cum_exposure == 0

        labels = torch.full((T, num_topics), -1.0)
        labels[not_yet_exposed] = 0.0
        labels[s["correct"][:T]] = 1.0

        # A correct answer persists as a positive label into the next
        # timestep too -- a student who just answered correctly on a
        # sphere isn't assumed to instantly forget it one step later.
        if T > 1:
            labels[1:][s["correct"][:T - 1]] = 1.0
        #end if

        # Propagate positive labels up the prerequisite chain: mastering a
        # topic implies its prerequisites are also mastered.
        positive = labels == 1.0
        implied = (positive.float() @ prereq_closure.float()) > 0
        labels[implied] = 1.0

        calc_labels[:T, i] = labels
    #end for

    return sphere, calc_labels
#end build_padded_tensors


def sort_by_trace_length(students, student_ids):
    """Sort student_ids ascending by trace length. Used before chunking a
    split for evaluation (see evaluate_in_batches): since each chunk is
    padded only to its own longest member rather than the whole split's,
    grouping similar-length students into the same chunk minimizes the
    total padding evaluated across all chunks. ASSISTments' per-student lengths
    are extremely long-tailed, so leaving chunk order random would mean any
    chunk unlucky enough to contain a long outlier pads every other member
    in it up to that outlier's length."""
    return sorted(student_ids, key=lambda sid: students[sid]["exposure"].shape[0])
#end sort_by_trace_length


# Fixed trace-length buckets (in timesteps) shared by training-batch
# bucketing (make_bucket_loaders) and assistments_length_stats.py, so the two stay
# in sync: (label, lo (inclusive), hi (exclusive, None = unbounded)).
BUCKETS = [("<50", 0, 50), ("50-100", 50, 100), ("100-150", 100, 150), (">150", 150, None)]


def group_by_length_bucket(students, student_ids):
    """Splits student_ids into BUCKETS by trace length
    (students[sid]["exposure"].shape[0]). Returns a dict {label: [sid, ...]}
    in BUCKETS order, including labels with no members (empty list)."""
    groups = {label: [] for label, _, _ in BUCKETS}
    for sid in student_ids:
        length = students[sid]["exposure"].shape[0]
        for label, lo, hi in BUCKETS:
            if length >= lo and (hi is None or length < hi):
                groups[label].append(sid)
                break
            #end if
        #end for
    #end for
    return groups
#end group_by_length_bucket


def make_bucket_loaders(students, student_ids, num_topics, max_seq_len, batch_size, device, build_tensors):
    """Splits student_ids into BUCKETS and returns a list of (label,
    DataLoader) pairs, one per non-empty bucket. Each bucket's tensors are
    built (via build_tensors, e.g. build_padded_tensors) and padded
    independently to that bucket's own max length, and every batch a loader
    yields is drawn only from within its bucket -- so a batch never mixes,
    say, a 20-step trace with a 900-step one and pay to pad the former up
    to the latter. shuffle=True on each loader means every epoch reshuffles
    that bucket's batch composition; see shuffled_epoch_batches for how to
    combine multiple buckets' batches into one epoch.

    build_tensors: callable(students, ids, num_topics, max_seq_len) -> tuple
    of (max_len, batch, ...) tensors, e.g. build_padded_tensors."""
    loaders = []
    for label, ids in group_by_length_bucket(students, student_ids).items():
        if not ids:
            continue
        #end if
        tensors = build_tensors(students, ids, num_topics, max_seq_len)
        dataset = TensorDataset(*(t.transpose(0, 1) for t in tensors))
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=True,
            pin_memory=(device.type == "cuda"), num_workers=0)
        loaders.append((label, loader))
    #end for
    return loaders
#end make_bucket_loaders


def shuffled_epoch_batches(loaders):
    """Flattens one epoch's worth of batches from all (label, DataLoader)
    pairs in `loaders` (as returned by make_bucket_loaders) into a single
    list, in randomized order across buckets -- so training still sees a
    randomized mix of short/medium/long batches over the course of an epoch
    rather than working through one bucket at a time. Re-iterating each
    DataLoader (shuffle=True) also reshuffles that bucket's own batch
    composition, so this gives a fresh combined ordering every epoch."""
    batches = []
    for _, loader in loaders:
        batches.extend(loader)
    #end for
    random.shuffle(batches)
    return batches
#end shuffled_epoch_batches


def effective_number_weights(counts, beta=EFFECTIVE_NUM_BETA):
    """Class-balanced weights from per-class sample counts, via the
    "effective number of samples" formula of Cui et al. 2019
    (https://arxiv.org/pdf/1901.05555): for a class with n samples, its
    effective number is E_n = (1 - beta^n) / (1 - beta) -- a geometric
    series modeling how much *new* information each additional sample of an
    already-large class contributes, as samples increasingly overlap
    (beta -> 0 collapses E_n to 1 regardless of n; beta -> 1 recovers plain
    n, i.e. every sample assumed independently informative). The
    class-balanced weight is then 1 / E_n, proportional to
    (1 - beta) / (1 - beta^n), and normalized here so its *sample*-weighted
    average (i.e. summed per-class weight * per-class count, divided by
    total count) is 1, so a weighted loss -- which is summed per-instance
    then divided by total instance count, not by summed weight -- stays on
    the same scale as its unweighted counterpart. Normalizing to a plain
    per-class mean of 1 instead (unweighted by count) would only preserve
    that scale for roughly balanced classes; under real imbalance the
    populous class's many instances would each keep a weight well below 1,
    dragging the overall loss magnitude down by roughly the imbalance ratio.

    counts: sequence/tensor of per-class sample counts (one entry per
    class, in class-index order)."""
    counts = torch.as_tensor(counts, dtype=torch.float)
    effective_num = 1.0 - torch.pow(torch.tensor(float(beta)), counts)
    weights = (1.0 - beta) / effective_num.clamp_min(1e-8)
    sample_weighted_mean = (weights * counts).sum() / counts.sum().clamp_min(1e-8)
    return weights / sample_weighted_mean
#end effective_number_weights


def compute_class_weights(students, student_ids, num_topics, prereq_closure, max_seq_len, beta=EFFECTIVE_NUM_BETA):
    """Effective-number class-balanced weights [w_negative, w_positive] (see
    effective_number_weights) for the binary mastery label (calc_labels ==
    0 / 1).

    n_negative/n_positive are counted from calc_labels built the same way
    training will actually see it (build_padded_tensors over student_ids,
    including the mastery-carries-forward and prerequisite-propagation
    label rules), ignoring -1 (skip) positions. Built one BATCH_SIZE chunk
    at a time (student_ids sorted by trace length first, as in
    evaluate_in_batches) rather than padding the whole split to one shared
    max length up front, for the same peak-memory reasons."""
    sorted_ids = sort_by_trace_length(students, student_ids)
    n_negative = 0
    n_positive = 0
    for start in range(0, len(sorted_ids), BATCH_SIZE):
        chunk_ids = sorted_ids[start:start + BATCH_SIZE]
        _, calc = build_padded_tensors(students, chunk_ids, num_topics, prereq_closure, max_seq_len)
        n_negative += (calc == 0.0).sum().item()
        n_positive += (calc == 1.0).sum().item()
    #end for

    return effective_number_weights([n_negative, n_positive], beta=beta)
#end compute_class_weights


def loss_func(preds, calc_labels, class_weights=None, focal_gamma=None):
    """class_weights: optional [w_negative, w_positive] tensor (see
    compute_class_weights) -- each instance's BCE term is scaled by
    class_weights[target], offsetting ASSISTments' class imbalance (--balance).
    None (default) leaves the loss unweighted.

    focal_gamma: optional focusing parameter (see FOCAL_GAMMA) for the focal
    loss of Lin et al. 2017 (https://arxiv.org/pdf/1708.02002, --focal):
    each instance's BCE term is scaled by (1 - p_t)^focal_gamma, where p_t
    is the model's predicted probability of the *true* class -- down-
    weighting already-easy, confidently-correct instances (p_t near 1) so
    training concentrates on hard/misclassified ones, rather than letting
    the many easy instances that dominate under class imbalance swamp the
    loss. None (default) is plain BCE (equivalent to focal_gamma=0).
    Combines with class_weights as alpha-balanced focal loss (same
    combination as Cui et al. 2019's class-balanced focal loss)."""
    mask = (calc_labels != -1).float()
    targets = torch.clamp(calc_labels, min=0.0)
    # See LOGIT_CLAMP: bounds preds away from the float32 overflow that would
    # otherwise eventually turn an unregularized BCE loss's logit-magnitude
    # drift into a NaN.
    preds = preds.clamp(-LOGIT_CLAMP, LOGIT_CLAMP)
    bce = F.binary_cross_entropy_with_logits(preds, targets, reduction='none')
    if focal_gamma is not None:
        p_t = torch.sigmoid(preds)
        p_t = torch.where(targets == 1, p_t, 1 - p_t)
        bce = bce * (1 - p_t).pow(focal_gamma)
    #end if
    if class_weights is not None:
        bce = bce * class_weights[targets.long()]
    #end if
    return (bce * mask).sum() / (mask.sum() + 1e-8)
#end loss_func


def evaluation(pred, calc_labels):
    mask = calc_labels != -1
    pred = pred[mask]
    gold = calc_labels[mask].bool()

    TP = ((pred == 1) & gold).sum()
    FP = ((pred == 1) & ~gold).sum()
    FN = ((pred == 0) & gold).sum()
    TN = ((pred == 0) & ~gold).sum()

    acc = (TP + TN) / (TP + FP + FN + TN)
    p, r, f1 = minority_f1(TP, FP, FN, TN)
    return acc, p, r, f1
#end evaluation


def evaluate_in_batches(model, students, student_ids, num_topics, prereq_closure, max_seq_len, edge_index, edge_type, batch_size, device, compute_metrics=True, half=False):
    """Runs model forward passes over student_ids in chunks, building each
    chunk's padded tensors independently (via build_padded_tensors) rather
    than pre-padding the whole split to one shared max length. student_ids
    is sorted by trace length first (sort_by_trace_length) so each chunk
    pads only to its own (similar) longest member instead of the split's
    longest overall.

    Also bounds peak memory to one chunk regardless of split size: a large
    valid/test split run as a single forward pass would otherwise
    materialize that whole split's activations (in particular the O(seq^2)
    causal-attention scores) in CUDA memory at once.

    compute_metrics: if False, skips accumulating TP/FP/FN/TN and returns
    (acc, p, r, f1) as None, for callers that only need the loss.

    half: --half's evaluation -- the model reads each whole trace, but only
    latter-half steps (latter_half_mask) are labeled; the rest are set to
    -1 (skip) and drop out of loss and metrics alike."""
    model.eval()
    loss_sum = 0.0
    mask_sum = 0.0
    TP = FP = FN = TN = 0.0

    sorted_ids = sort_by_trace_length(students, student_ids)

    with torch.no_grad():
        for start in range(0, len(sorted_ids), batch_size):
            chunk_ids = sorted_ids[start:start + batch_size]
            sphere_b, calc_b = build_padded_tensors(students, chunk_ids, num_topics, prereq_closure, max_seq_len)
            if half:
                calc_b[~latter_half_mask(students, chunk_ids, "exposure", calc_b.shape[0])] = -1.0
            #end if
            if device.type == "cuda":
                sphere_b = sphere_b.pin_memory()
                calc_b = calc_b.pin_memory()
            #end if
            sphere_b = sphere_b.to(device, non_blocking=True)
            calc_b = calc_b.to(device, non_blocking=True)

            preds = model(sphere_b, edge_index, edge_type)
            loss = loss_func(preds, calc_b)
            mask = (calc_b != -1).float().sum().item()
            loss_sum += loss.item() * mask
            mask_sum += mask

            if compute_metrics:
                mask_b = calc_b != -1
                gold_b = calc_b[mask_b].bool()
                pred_b = (preds > 0)[mask_b]
                TP += ((pred_b == 1) & gold_b).sum().item()
                FP += ((pred_b == 1) & ~gold_b).sum().item()
                FN += ((pred_b == 0) & gold_b).sum().item()
                TN += ((pred_b == 0) & ~gold_b).sum().item()
            #end if
        #end for
    #end with

    valid_loss = loss_sum / (mask_sum + 1e-8)

    if not compute_metrics:
        return valid_loss, None, None, None, None
    #end if

    # TP/FP/FN/TN were accumulated as plain Python floats (via .item(), so
    # per-batch GPU tensors don't pile up across the loop); bare Python
    # division raises ZeroDivisionError on 0/0, unlike torch tensor division.
    # Converting to tensors here reproduces evaluation()'s torch semantics
    # (0/0 -> nan) instead of either crashing or -- if this were smoothed
    # with an epsilon -- silently reporting a falsely-precise 0.00 for a
    # metric that's genuinely undefined (e.g. precision when the model made
    # no positive predictions at all, common early in training given how
    # sparse the "mastery" label is).
    TP, FP, FN, TN = (torch.tensor(x) for x in (TP, FP, FN, TN))
    acc = (TP + TN) / (TP + FP + FN + TN)
    p, r, f1 = minority_f1(TP, FP, FN, TN)
    return valid_loss, acc, p, r, f1
#end evaluate_in_batches


def train_one_epoch(model, train_loaders, optimizer, edge_index, edge_type, device, class_weights=None, focal_gamma=None):
    batches = shuffled_epoch_batches(train_loaders)

    total_loss = 0.0
    total_loss_weight = 0.0
    for sphere, calc_labels in batches:
        sphere = sphere.transpose(0, 1).to(device, non_blocking=True)
        calc_labels = calc_labels.transpose(0, 1).to(device, non_blocking=True)

        preds = model(sphere, edge_index, edge_type)
        loss = loss_func(preds, calc_labels, class_weights=class_weights, focal_gamma=focal_gamma)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()

        # Weighted by this batch's non-skip (calc_labels != -1) count, not
        # just averaged one-batch-one-vote, so the returned/printed value is
        # a proper per-instance average -- directly comparable to
        # evaluate_in_batches' valid_loss, which is weighted the same way.
        # Bucketed batches vary a lot in both size and label density (see
        # make_bucket_loaders/BUCKETS), so an unweighted per-batch mean would
        # otherwise over/under-count buckets relative to their actual share
        # of instances.
        loss_weight = (calc_labels != -1).float().sum().item()
        total_loss += loss.item() * loss_weight
        total_loss_weight += loss_weight
    #end for

    return total_loss / (total_loss_weight + 1e-8)
#end train_one_epoch


def train(model, students, train_ids, valid_ids, num_topics, prereq_closure, max_seq_len,
          edge_index, edge_type, config, device, class_weights=None, focal_gamma=None, patience=PATIENCE,
          half=False):
    """Early stopping: validation loss and accuracy/precision/recall/f1 are
    computed and printed every epoch, and the loss drives both the LR
    scheduler and early stopping. Training stops once
    `patience` consecutive epochs pass without a new best validation loss,
    and the returned state_dict is that best epoch's, not necessarily the
    last one run.

    half: validation is scored on the latter half only (see
    evaluate_in_batches); train_ids' traces are expected to have been
    halved by the caller already (halve_students)."""
    optimizer = optim.Adam(model.parameters(), weight_decay=config["l2"], lr=config["lr"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    ##########################
    # Initial Evaluation
    ##########################
    valid_loss, acc, p, r, f1 = evaluate_in_batches(
        model, students, valid_ids, num_topics, prereq_closure, max_seq_len, edge_index, edge_type, BATCH_SIZE, device,
        half=half)
    scheduler.step(valid_loss)

    print("Initial values")
    print(f"Validation acc: {acc:.4f}, P: {p:.4f}, R: {r:.4f}, F1: {f1:.4f}")
    print(f"Validation loss: {valid_loss}")
    print("", flush=True)

    best_valid_loss = valid_loss
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    ##########################
    # Training
    ##########################
    def build_tensors(students, ids, num_topics, max_seq_len):
        return build_padded_tensors(students, ids, num_topics, prereq_closure, max_seq_len)
    #end build_tensors

    train_loaders = make_bucket_loaders(
        students, train_ids, num_topics, max_seq_len, config["batch_size"], device, build_tensors)

    for epoch in range(config["epochs"]):
        model.train()
        train_loss = train_one_epoch(
            model, train_loaders, optimizer, edge_index, edge_type, device,
            class_weights=class_weights, focal_gamma=focal_gamma)

        valid_loss, acc, p, r, f1 = evaluate_in_batches(
            model, students, valid_ids, num_topics, prereq_closure, max_seq_len, edge_index, edge_type, BATCH_SIZE, device,
            half=half)
        scheduler.step(valid_loss)

        print(f"Finished Epoch {epoch + 1}")
        print(f"Training loss (avg): {train_loss}")
        print(f"Validation acc: {acc:.4f}, P: {p:.4f}, R: {r:.4f}, F1: {f1:.4f}")
        print(f"Validation loss: {valid_loss}")
        print("", flush=True)

        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(
                    f"Early stopping at epoch {epoch + 1}: no validation-loss "
                    f"improvement in {patience} epochs (best: {best_valid_loss:.4f}).",
                    flush=True,
                )
                break
            #end if
        #end if/else
    #end for

    return best_state
#end train


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    traces = torch.load(args.traces_path)

    students = traces["students"]
    num_topics = len(traces["topics"])

    # The split comes first here, unlike junyi_train.py's main(): the
    # prerequisite graph below is derived from the training students' own
    # skill transitions (ASSISTments ships none), so it cannot be built until
    # the split is known -- see build_prerequisite_adjacency.
    train_ids, valid_ids, test_ids = select_and_split_students(students, args.num_students, args.ood)
    print(f"{len(train_ids)} train / {len(valid_ids)} valid / {len(test_ids)} test students", flush=True)

    # Before the graph and class weights, so both come from the first halves
    # the model trains on.
    if args.half:
        halve_students(students, train_ids, "exposure")
    #end if

    adjacency, closure_adjacency = load_graph_adjacencies(
        students, train_ids, num_topics, args.prerequisite_path, args.transition_threshold,
        args.transition_mass, args.transition_min_count)

    edge_index, edge_type = build_graph(adjacency)
    edge_index = edge_index.to(device)
    edge_type = edge_type.to(device)

    prereq_closure = prerequisite_closure(closure_adjacency)

    # Log-transform (log1p) exposure/hints (see NORMALIZED_FIELDS) -- their
    # only scaling, applied uniformly across train/valid/test.
    log_transform_students(students)

    max_seq_len = args.max_seq_len if args.max_seq_len > 0 else None

    class_weights = None
    if args.balance:
        class_weights = compute_class_weights(
            students, train_ids, num_topics, prereq_closure, max_seq_len, beta=args.beta).to(device)
        print(f"Class weights (negative, positive): {class_weights.tolist()}", flush=True)
    #end if

    focal_gamma = args.focal_gamma if args.focal else None

    # Nothing is pre-padded here: train() buckets train_ids by length into
    # BUCKETS (make_bucket_loaders) so each batch is padded only to its own
    # bucket's max length, and evaluate_in_batches pads each eval chunk
    # independently after sorting student_ids by length (sort_by_trace_length)
    # -- rather than padding a whole split to one shared max length up front.
    # Everything stays on CPU and is moved to the GPU per minibatch, which
    # also avoids materializing a whole split's activations in CUDA memory
    # at once (a risk at large num_students).

    check_concept_flags(args)
    # "gru"/"mlp" are handled by GRUModel/xKTGNNModel themselves; "gnn" is
    # xKTGNNWithConcepts.
    concepts = args.with_concepts if args.with_concepts != "gnn" else None

    if args.gru_only:
        model = GRUModel(
            DROPOUT, bptt_steps=args.bptt, local=args.local, multiple_gru=args.multiple_gru,
            num_topics=num_topics, out_bias=args.out_bias, hidden_size=args.hidden_size,
            concepts=concepts, no_global=args.no_global).to(device)
    elif args.with_concepts == "gnn":
        # num_misconceptions=0: ASSISTments has no misconception data, so
        # xKTGNNWithConcepts' misconception branch stays unused here -- see
        # its docstring. Its concept-embedding table is sized to num_topics
        # (num_spheres), one trained embedding per topic.
        model = xKTGNNWithConcepts(
            NUM_RELATIONS, NUM_BASES, num_spheres=num_topics, num_misconceptions=0,
            dropout=DROPOUT, bptt_steps=args.bptt, local=args.local,
            multiple_gru=args.multiple_gru, out_bias=args.out_bias,
            full_gnn=args.full_gnn, hidden_size=args.hidden_size,
            forget_gate=args.forget_gate, no_global=args.no_global).to(device)
    else:
        model = xKTGNNModel(
            NUM_RELATIONS, NUM_BASES, DROPOUT, bptt_steps=args.bptt, local=args.local,
            multiple_gru=args.multiple_gru, num_topics=num_topics, out_bias=args.out_bias,
            full_gnn=args.full_gnn, hidden_size=args.hidden_size, concepts=concepts,
            no_global=args.no_global).to(device)
    #end if/else

    config = {
        "epochs": args.epochs, "lr": args.lr, "l2": args.l2,
        "batch_size": args.batch_size, "eval_batch_size": args.eval_batch_size,
    }
    state_dict = train(
        model, students, train_ids, valid_ids, num_topics, prereq_closure, max_seq_len,
        edge_index, edge_type, config, device, class_weights=class_weights, focal_gamma=focal_gamma,
        patience=args.patience, half=args.half)

    model.load_state_dict(state_dict)
    test_loss, acc, p, r, f1 = evaluate_in_batches(
        model, students, test_ids, num_topics, prereq_closure, None, edge_index, edge_type, config["eval_batch_size"], device,
        half=args.half)
    print(f"Test acc: {acc:.4f}, P: {p:.4f}, R: {r:.4f}, F1: {f1:.4f}")
    print(f"Test loss: {test_loss}", flush=True)

    if args.model_path:
        model_path = args.model_path
    elif args.with_concepts == "gnn":
        model_path = ood_path(MODEL_PATH_WITH_CONCEPTS, args.ood)
    else:
        model_path = ood_path(with_concepts_path(MODEL_PATH_GRU_ONLY if args.gru_only else MODEL_PATH, concepts), args.ood)
    #end if/else
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    torch.save(state_dict, model_path)
#end main


def parse_args():
    parser = argparse.ArgumentParser(description="Train a xKTGNNModel on the preprocessed ASSISTments dataset.")
    parser.add_argument(
        "--num-students", type=int, default=None,
        help="Number of students to load from the dataset, split "
             f"{int(TRAIN_FRAC * 100)}/{int(VALID_FRAC * 100)}/{int((1 - TRAIN_FRAC - VALID_FRAC) * 100)} "
             "into train/valid/test. Default: the entire dataset.",
    )
    parser.add_argument("--ood", action="store_true", help=OOD_HELP)
    parser.add_argument(
        "--max-seq-len", type=int, default=MAX_SEQ_LEN,
        help="Cap each student's trace to at most this many of their earliest "
             "interactions before padding. ASSISTments sequence lengths are extremely "
             "long-tailed (median ~19, but the longest students run to ~1,000 "
             "interactions); since every "
             "sequence in a split is padded to its longest member and the model's "
             "causal attention cost is quadratic in sequence length, a single "
             "uncapped outlier can exhaust CUDA memory for the whole batch. "
             f"Pass 0 to disable capping. Default: {MAX_SEQ_LEN}.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=BATCH_SIZE,
        help=f"Batch size used for training. Default: {BATCH_SIZE}.",
    )
    parser.add_argument(
        "--eval-batch-size", type=int, default=BATCH_SIZE,
        help="Batch size used when evaluating the validation/test splits. "
             "Evaluation is chunked (rather than run as one pass over the whole "
             "split) so a large split doesn't require materializing the entire "
             f"split's activations in CUDA memory at once. Default: {BATCH_SIZE}.",
    )
    parser.add_argument(
        "--bptt", type=int, default=TRUNCATED_BPTT_STEPS,
        help="Truncated BPTT window for the sequential GRUCell+RGCN recurrence "
             "(xKTGNNModel.hidden_states): the carried hidden state is detached "
             "every this-many timesteps, so a label at step t backpropagates "
             "through at most this many preceding steps of the recurrence, "
             "rather than the whole, possibly-thousands-of-steps-long trace. "
             f"Default: {TRUNCATED_BPTT_STEPS}.",
    )
    parser.add_argument(
        "--patience", type=int, default=PATIENCE,
        help="Early stopping: training stops once this many consecutive "
             "epochs pass without a new best (lowest) validation loss -- "
             "checked every epoch (see train()). The returned/saved model "
             f"is the best epoch's, not necessarily the last. Default: {PATIENCE}.",
    )
    parser.add_argument(
        "--balance", action="store_true",
        help="Apply class-balanced loss weighting based on the effective "
             "number of samples (Cui et al. 2019, "
             "https://arxiv.org/pdf/1901.05555 -- see compute_class_weights) "
             "to the mastery-prediction BCE loss, to offset ASSISTments' class "
             "imbalance. Not applied to validation/test evaluation. "
             "Default: unweighted.",
    )
    parser.add_argument(
        "--beta", type=float, default=EFFECTIVE_NUM_BETA,
        help="Beta for --balance's effective-number-of-samples class "
             "weighting: E_n = (1 - beta^n) / (1 - beta), so beta -> 1 "
             "weights classes by plain inverse frequency (every sample "
             "assumed independently informative) and beta -> 0 weights them "
             f"equally regardless of count. Default: {EFFECTIVE_NUM_BETA}.",
    )
    parser.add_argument(
        "--focal", action="store_true",
        help="Use focal loss (Lin et al. 2017, "
             "https://arxiv.org/pdf/1708.02002 -- see loss_func) instead of "
             "plain cross-entropy for the mastery-prediction loss: each "
             "instance's BCE term is scaled by (1 - p_t)^--focal-gamma, "
             "down-weighting easy/already-confident instances so training "
             "concentrates on hard ones. Stacks with --balance (alpha-"
             "balanced focal loss). Not applied to validation/test "
             "evaluation. Default: plain cross-entropy.",
    )
    parser.add_argument(
        "--focal-gamma", type=float, default=FOCAL_GAMMA,
        help="Focusing parameter for --focal: 0 reduces to plain "
             "cross-entropy, larger values concentrate the loss more "
             f"strongly on hard/misclassified instances. Default: {FOCAL_GAMMA}.",
    )
    parser.add_argument(
        "--local", action="store_true",
        help="Restrict each timestep's GNN update (assistments_model.py's "
             "xKTGNNModel/xKTGNNWithConcepts) to the neighborhood of the "
             "spheres exposed at that timestep: only the exposed spheres and "
             "the global node send RGCN messages; the exposed spheres, their "
             "graph neighbors, and the global node aggregate them and are "
             "updated; every other sphere's hidden state is held exactly at "
             "its previous-timestep value instead of being recomputed by the "
             "GRUCell+RGCN step. Default: every sphere sends, aggregates, "
             "and is updated every timestep.",
    )
    parser.add_argument(
        "--multiple-gru", action="store_true",
        help="Replace the base model's single sequential GRUCell (sgru_l1, "
             "assistments_model.py's xKTGNNModel/xKTGNNWithConcepts) with a "
             "MultiGRU: two separate GRUCells, dispatched per sphere/"
             "timestep on that sphere's raw exposure this timestep -- "
             "exposure > 0 routes through the 'update' cell, exposure == 0 "
             "through the 'maintain' cell. The layer-0 GRU (sgru_l0) gets "
             "the same per-layer update/maintain split (MultiGRUSeq). "
             "Default: a single shared GRUCell and an nn.GRU.",
    )
    parser.add_argument(
        "--full-gnn", action="store_true",
        help="Build the graph convolutions (assistments_model.py's RGCNConv, "
             "via xKTGNNModel/xKTGNNWithConcepts' RGCNBlock) with a full "
             "weight matrix per relation instead of RGCN's basis "
             f"decomposition, dropping the NUM_BASES (={NUM_BASES}) "
             "regularization: each relation's transform is then unconstrained "
             "rather than a num_bases-term combination of a basis shared "
             "across relations. Replaces each conv's basis/att parameters "
             "with a single weight parameter, so the state_dict's names and "
             "shapes change -- a checkpoint trained with --full-gnn can't be "
             "loaded by a run without it (or vice versa), e.g. by "
             "assistments_answer_train.py's --base-model-path. Default: "
             "basis-decomposed RGCN.",
    )
    parser.add_argument(
        "--with-concepts", nargs="?", const="gnn", default=None, choices=CONCEPT_MODES,
        help="Add trained per-topic concept/answer embeddings (size "
             "--hidden-size; a topic's correct/incorrect embedding at the "
             "step it's answered, its concept embedding otherwise). Where "
             "they go: 'gnn' (the default when the flag is given bare) "
             "trains xKTGNNWithConcepts (assistments_model.py), "
             "concatenating them onto each topic's GRU hidden state before "
             "the RGCN sees it; 'gru' concatenates them onto the per-topic "
             "GRU's (sgru_l0's) input; 'mlp' concatenates them (t-1 "
             "shifted) onto the prediction head's first layer's input. "
             "'gru'/'mlp' combine with --gru-only, 'gnn' doesn't. Saved, by "
             f"default, to {MODEL_PATH_WITH_CONCEPTS} under 'gnn', or the "
             "plain/--gru-only default with a _with_concepts_<mode> suffix "
             "otherwise, since the state_dicts aren't interchangeable. "
             "Default: no concept embeddings.",
    )
    parser.add_argument(
        "--forget-gate", action="store_true",
        help="Under --with-concepts gnn, blend each topic's RGCN output with its "
             "incoming GRU hidden state through a learned sigmoid forget gate "
             "(xKTGNNWithConcepts' forget_gru_gnn) before carrying it to the "
             "next timestep. Adds the gate's parameters to the state_dict, so "
             "a checkpoint trained with --forget-gate can't be loaded by a run "
             "without it (or vice versa). Ignored without --with-concepts gnn. "
             "Default: the RGCN output alone is carried.",
    )
    parser.add_argument(
        "--gru-only", action="store_true",
        help="Train GRUModel (assistments_model.py) instead of xKTGNNModel: "
             "the same architecture with the RGCN removed, so each topic's "
             "hidden state evolves independently -- an ablation of the graph. "
             "Under --local only exposed spheres are updated (there are no "
             "neighbors); --full-gnn has no effect. Saved, by default, to "
             f"{MODEL_PATH_GRU_ONLY}. Combines with --with-concepts gru/mlp, "
             "not gnn.",
    )
    parser.add_argument(
        "--no-global", action="store_true",
        help="Remove the per-example global/student sequence (student_gru, "
             "h_global_init): no global node in the RGCN graph, and no global "
             "vector concatenated onto the prediction head's input. Changes the "
             "state_dict, so a checkpoint trained with --no-global can't be "
             "loaded by a run without it (or vice versa). Default: the global "
             "sequence is used.",
    )
    parser.add_argument(
        "--model-path", default=None,
        help="Path to save the trained model's state_dict to. Default: "
             f"{MODEL_PATH} (or {MODEL_PATH_WITH_CONCEPTS} under --with-concepts gnn, "
             f"{MODEL_PATH_GRU_ONLY} under --gru-only; --with-concepts gru/mlp "
             "add a _with_concepts_<mode> suffix), with an _ood suffix under --ood.",
    )
    parser.add_argument(
        "--out-bias", action="store_true",
        help="Add a trained per-topic scalar bias (assistments_model.py's "
             "xKTGNNModel/xKTGNNWithConcepts out_bias), added directly to "
             "sout's output -- bypassing the RGCN/attention/sl1/sout layers "
             "that are otherwise shared across every topic. Gives each "
             "topic a short, direct gradient path to its own marginal "
             "correctness rate, mirroring gkt.GKTModel's out_bias. Changes "
             "the model's state_dict shape, so a checkpoint trained with "
             "--out-bias can't be loaded by a run without it (or vice "
             "versa) -- e.g. by assistments_answer_train.py loading --base-model-"
             "path. Default: no per-topic bias (matches the shared-sout-"
             "only behavior before this option existed).",
    )
    parser.add_argument(
        "--hidden-size", type=int, default=HIDDEN_SHAPE,
        help="Hidden width of the model (assistments_model.py's hidden_size): "
             "every GRU hidden state, RGCN layer, concept embedding, and the "
             "prediction head's hidden layer. Changes the state_dict's shapes, "
             "so pass the same value to assistments_answer_train.py when it "
             "loads the checkpoint. "
             f"Default: {HIDDEN_SHAPE}.",
    )
    parser.add_argument(
        "--half", action="store_true", help=HALF_HELP,
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--l2", type=float, default=0.00)
    parser.add_argument("--traces-path", default=TRACES_PATH)
    parser.add_argument(
        "--prerequisite-path", default=PREREQUISITE_PATH,
        help="An external topic prerequisite graph to condition the RGCN on, as a "
             "{\"topics\", \"adjacency\"} .pt (the format preprocess_junyi.py wrote for "
             "Junyi). ASSISTments ships no prerequisite relations, so by default none is "
             "loaded and the graph is derived from the training split's skill transitions "
             "instead -- see build_prerequisite_adjacency.",
    )
    parser.add_argument(
        "--transition-threshold", type=float, default=TRANSITION_THRESHOLD,
        help="Transition strength above which build_prerequisite_adjacency keeps an edge, "
             "when the prerequisite graph is derived from the training split (i.e. unless "
             f"--prerequisite-path is given). Default: {TRANSITION_THRESHOLD}.",
    )
    parser.add_argument(
        "--transition-mass", type=float, default=TRANSITION_MASS,
        help="If set, derive the RGCN's graph with gkt_preprocess.build_binary_transition_graph "
             "instead: each topic keeps the smallest set of successors covering this fraction "
             "of its outgoing transitions (e.g. 0.8). Mastery-label propagation still uses the "
             "--transition-threshold graph (see load_graph_adjacencies). Ignored under "
             "--prerequisite-path. Pass the same value to assistments_answer_train.py. "
             "Default: off (threshold graph).",
    )
    parser.add_argument(
        "--transition-min-count", type=int, default=TRANSITION_MIN_COUNT,
        help="Under --transition-mass, the fewest observed transitions an edge needs. "
             f"Default: {TRANSITION_MIN_COUNT}.",
    )
    return parser.parse_args()
#end parse_args

if __name__ == "__main__":
    main()
#end if
