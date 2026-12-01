import argparse
import copy
import os
import random
from typing import Optional

import torch
import torch.nn.functional as F
from torch import optim
from torch.utils.data import TensorDataset, DataLoader, default_collate

torch.set_float32_matmul_precision('high')

from .junyi_model import xKTGNNModel, xKTGNNWithConcepts, TOPIC_INPUT_LENGTH, TRUNCATED_BPTT_STEPS
from .gkt_preprocess import build_transition_graph, build_binary_transition_graph
from .preprocess_junyi_ood import OOD_SPLIT_PATH

print(f"TRAINING WITH CUDA: {torch.cuda.is_available()}", flush=True)

# Two relation types: the topic prerequisite graph, and its transpose.
# Junyi has no misconception/derived-relation data, unlike CS1's REQUIRED +
# DERIVED (4 relations) -- see xktsim_train.py.
NUM_RELATIONS = 2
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
# junyi_answer_train.py's answer_cross_entropy_loss/prerequisite_answer_loss).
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
# interactions. Junyi's per-student sequence lengths are extremely
# long-tailed (median ~10, but some students have 20,000+ interactions).
# build_padded_tensors pads every sequence in a split to its single longest
# member, and CausalDotProductAttention (junyi_model.py) costs O(seq^2) per
# topic node, so one such outlier balloons memory for the whole batch. Left
# uncapped, num_students=10000 makes sweeping in an outlier likely and
# reliably exhausts CUDA memory.
MAX_SEQ_LEN = 200

# Fixed so that student selection/splitting is reproducible across runs, and
# so junyi_answer_train.py (which imports select_and_split_students from
# here) reconstructs the exact same split.
SEED = 1234
TRAIN_FRAC = 0.7
VALID_FRAC = 0.2
# Remainder (1 - TRAIN_FRAC - VALID_FRAC) = test fraction.

MODEL_PATH = os.path.join("data", "models", "junyi", "junyi_base.pt")
# Separate default output path for --with-concepts (xKTGNNWithConcepts):
# its state_dict has an extra concept_embedding parameter xKTGNNModel
# doesn't, and its RGCN's conv1 is shaped for a 2*HIDDEN_SHAPE input rather
# than HIDDEN_SHAPE, so the two architectures' state_dicts aren't
# interchangeable -- saving both to MODEL_PATH would let one silently
# clobber (and fail to load into) the other.
MODEL_PATH_WITH_CONCEPTS = os.path.join("data", "models", "junyi", "junyi_base_with_concepts.pt")
# Separate default path for a GRU-only base model (junyi_model.GRUModel,
# junyi_answer_train.py's --gru-only): it has no rgcn.* parameters, so its
# state_dict isn't interchangeable with xKTGNNModel's.
MODEL_PATH_GRU_ONLY = os.path.join("data", "models", "junyi", "junyi_base_gru_only.pt")
TRACES_PATH = os.path.join("data", "junyi", "traces.pt")
PREREQUISITE_PATH = os.path.join("data", "junyi", "prerequisite.pt")
# gkt_preprocess.py's own (concept, correct)-sequence traces -- a different
# format from TRACES_PATH's per-topic [exposure, hints, correct, dt] traces,
# only needed for --gkt-edge's training-only transition graph.
GKT_TRACES_PATH = os.path.join("data", "junyi", "gkt_traces.pt")

# --gkt-edge overlays the training split's transition edges onto the
# ground-truth prerequisite graph. By default an edge is added wherever the
# row-normalized transition strength exceeds GKT_EDGE_THRESHOLD. With
# --transition-mass set, the overlay is instead
# gkt_preprocess.build_binary_transition_graph's -- each topic keeps the
# smallest set of successors covering that much of its outgoing transitions,
# each seen at least TRANSITION_MIN_COUNT times. See gkt_edge_adjacency.
GKT_EDGE_THRESHOLD = 0.5
TRANSITION_MASS = None
TRANSITION_MIN_COUNT = 5


def build_graph(adjacency):
    """adjacency: (num_topics, num_topics) bool tensor, adjacency[i, j] =
    True means topic i requires topic j as a prerequisite (matches the
    "child requires parent" convention of preprocess_junyi.py's
    build_prerequisite_adjacency). Returns edge_index (2, E) and edge_type
    (E,) with 2 relation types: 0 = "requires" (i -> j), 1 = its transpose
    ("is a prerequisite of", j -> i)."""
    adjacency = adjacency.bool()
    src_req, dst_req = adjacency.nonzero(as_tuple=True)
    src_rev, dst_rev = adjacency.t().nonzero(as_tuple=True)

    sources = torch.cat([src_req, src_rev])
    targets = torch.cat([dst_req, dst_rev])
    types = torch.cat([torch.zeros_like(src_req), torch.ones_like(src_rev)])

    edge_index = torch.stack([sources, targets], dim=0).long()
    edge_type = types.long()
    return edge_index, edge_type
#end build_graph


def gkt_edge_adjacency(prerequisite_adjacency, gkt_traces_path, train_ids, num_topics,
                       mass=TRANSITION_MASS, min_count=TRANSITION_MIN_COUNT, half=False):
    """--gkt-edge: the ground-truth prerequisite adjacency with
    gkt_preprocess.py's statistics-based transition edges overlaid, for the
    graph fed to the RGCN (build_graph). Shared by junyi_train.py and
    junyi_answer_train.py so the base model and the answer model condition
    on the same graph.

    Built only from the training-split students (train_ids), to avoid
    leaking validation/test students' transition statistics into the fixed
    graph the model conditions on at eval time. Callers keep
    prerequisite_closure on the ground-truth adjacency alone -- transition
    edges run both ways between topics, and a closure over those cycles would
    mark every topic on one a prerequisite of every other.

    mass None (default): an edge is added wherever the training-set
    transition strength exceeds GKT_EDGE_THRESHOLD, in the orientation
    --gkt-edge has always used (the transition matrix's [i, j] = "j follows
    i" OR'd in directly).

    mass set (--transition-mass): the overlay is
    build_binary_transition_graph's instead, transposed into build_graph's
    "i requires j" convention (j follows i -> j requires i) to match
    assistments_train.build_mass_transition_adjacency.

    half: --half -- built from the training students' first halves only.
    """
    gkt_students = torch.load(gkt_traces_path)["students"]
    if half:
        halve_students(gkt_students, train_ids, "concept")
    #end if
    train_gkt_students = {sid: gkt_students[sid] for sid in train_ids}

    if mass is None:
        transition = build_transition_graph(train_gkt_students, num_topics)
        overlay = transition > GKT_EDGE_THRESHOLD
        description = f"strength > {GKT_EDGE_THRESHOLD}"
    else:
        overlay = build_binary_transition_graph(
            train_gkt_students, num_topics, mass, min_count).t().clone()
        overlay.fill_diagonal_(False)
        description = f"top-{mass} mass, >= {min_count} transitions"
    #end if/else

    prerequisite_adjacency = prerequisite_adjacency.bool()
    adjacency = prerequisite_adjacency | overlay
    added = int(adjacency.sum()) - int(prerequisite_adjacency.sum())
    print(f"--gkt-edge: {added} transition edge(s) added ({description}) to "
          f"{int(prerequisite_adjacency.sum())} prerequisite edge(s).", flush=True)
    return adjacency
#end gkt_edge_adjacency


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
    via the fixed SEED, so junyi_answer_train.py can recreate the exact same
    split by calling this same function.

    ood: --ood -- return preprocess_junyi_ood.py's split instead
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
    """preprocess_junyi_ood.py's split (see that file for its fields), after
    checking every student it names is in `students` -- i.e. that the traces
    were built from the same rows."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"No OOD split at {path}; run preprocess_junyi_ood.py first.")
    #end if
    split = torch.load(path)
    missing = [sid for sid in split["train_ids"] + split["valid_ids"] + split["test_ids"] if sid not in students]
    if missing:
        raise RuntimeError(
            f"{len(missing)} student(s) of the OOD split at {path} are missing from the loaded traces. Run "
            "preprocess_junyi_ood.py with the --exercise-table/--problem-log/--filter the traces were built with.")
    #end if
    return split
#end load_ood_split


# --ood's help text, shared by every training script here.
OOD_HELP = (
    "Train/validate/test on preprocess_junyi_ood.py's split (70/20/10, test students quizzing "
    "topics no train/valid student does) instead of select_and_split_students'. --num-students is "
    "ignored. Checkpoints are saved to, and loaded from, the defaults with an _ood suffix "
    "(see ood_path). Default: the in-distribution split."
)


def ood_path(path, ood=True):
    """A default checkpoint path's --ood counterpart: `path` with an _ood
    suffix (always the last one), so a model trained on
    preprocess_junyi_ood.py's split never overwrites its in-distribution
    checkpoint, and every script's --ood loads it by default. `path` itself
    when ood is False. Explicitly given paths are used as-is."""
    if not ood:
        return path
    #end if
    root, ext = os.path.splitext(path)
    return f"{root}_ood{ext}"
#end ood_path


# --half's help text, shared by every training script here.
HALF_HELP = (
    "Train on only the first half of each training student's trace (see half_point), "
    "including the --gkt-edge/GKT transition graphs, normalization scales and class "
    "weights derived from it. Validation and test students keep their whole traces as "
    "input, but loss and metrics count only predictions on the latter half. Default: "
    "whole traces throughout."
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
    afterwards (training tensors, normalization scales, class weights,
    transition graphs) sees only that prefix. Every tensor field is sliced
    along its step axis; anything else (e.g. saint_plus_traces.pt's scalar
    "start") is kept. Call this on the training split only --
    validation/test keep their whole traces as input and are scored on the
    latter half instead (see latter_half_mask)."""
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


# Sphere-input fields (see junyi_model.TOPIC_INPUT_LENGTH) that get
# max-normalized by compute_column_scales/normalize_students. "correct" is
# deliberately excluded: it's already bool-valued (max 1, so max-normalizing
# it would be a no-op anyway) and build_padded_tensors indexes labels with
# s["correct"] directly as a boolean mask -- casting it to float there would
# break that indexing.
NORMALIZED_FIELDS = ("exposure", "hints", "dt")


def compute_column_scales(students, train_ids):
    """Largest value of each of NORMALIZED_FIELDS across only the training
    split (train_ids), pooled over every student and (for exposure/hints,
    which are per (step, topic)) every topic. Used by normalize_students to
    scale that field across the *entire* dataset (train, valid, and test)
    so that the training split's own maximum becomes exactly 1.0.
    """
    scales = {}
    for field in NORMALIZED_FIELDS:
        field_max = 0.0
        for sid in train_ids:
            value = students[sid][field]
            if value.numel() == 0:
                continue
            #end if
            field_max = max(field_max, value.float().max().item())
        #end for
        # Guard against an all-zero training column (e.g. no hints were ever
        # used): dividing by 1.0 leaves it untouched rather than raising a
        # divide-by-zero.
        scales[field] = field_max if field_max > 0 else 1.0
    #end for
    return scales
#end compute_column_scales


def normalize_students(students, scales):
    """Divides every student's NORMALIZED_FIELDS tensors, in every split, by
    `scales` (from compute_column_scales(students, train_ids)) -- in place,
    and converted to float32 in the process. Applying the *training* split's
    scale uniformly to validation/test too (rather than each split's own
    max) keeps all three splits on the same footing the model was trained
    on."""
    for s in students.values():
        for field, scale in scales.items():
            s[field] = s[field].float() / scale
        #end for
    #end for
#end normalize_students


def build_padded_tensors(students, student_ids, num_topics, prereq_closure, max_seq_len: Optional[int] = MAX_SEQ_LEN):
    """Builds a right-padded (max_len, batch, num_topics, TOPIC_INPUT_LENGTH)
    input tensor and a matching (max_len, batch, num_topics) label tensor
    for the given student_ids.

    Per-topic input features are [exposure, hints, correct, dt]: exposure,
    hints, and correct come from traces.pt already laid out per (step,
    topic) -- nonzero only at the topic touched at that step. dt is a
    per-step scalar (elapsed time since the student's previous interaction,
    regardless of topic) and is broadcast across every topic at that step.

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
        sphere[:T, i, :, 3] = s["dt"][:T].float().unsqueeze(-1).expand(-1, num_topics)

        # .float(), not .long(): normalize_students may have scaled exposure
        # down to a fraction in (0, 1], which .long() would truncate to 0 and
        # make every touched topic look untouched.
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
    total padding evaluated across all chunks. Junyi's per-student lengths
    are extremely long-tailed, so leaving chunk order random would mean any
    chunk unlucky enough to contain a long outlier pads every other member
    in it up to that outlier's length."""
    return sorted(student_ids, key=lambda sid: students[sid]["exposure"].shape[0])
#end sort_by_trace_length


# Fixed trace-length buckets (in timesteps) shared by training-batch
# bucketing (make_bucket_loaders) and junyi_length_stats.py, so the two stay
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


class LengthBucketSampler(torch.utils.data.Sampler):
    """Batch sampler that groups students of similar sequence length, so
    each batch can be trimmed to a short T (collate_trimmed here,
    gkt.trim_batch for gkt.py) instead of
    every batch running to the length of whichever long-tailed outlier it
    happened to draw. With shuffle, ties are broken randomly and the order
    of the batches themselves is shuffled each epoch; batch membership is
    still length-sorted, the usual bucketing trade-off.

    lengths: (n,) tensor, each dataset row's real (unpadded) length."""

    def __init__(self, lengths, batch_size, shuffle):
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
    #end __init__

    def __iter__(self):
        if self.shuffle:
            perm = torch.randperm(len(self.lengths))
            order = perm[torch.argsort(self.lengths[perm], stable=True)]
        else:
            order = torch.argsort(self.lengths, stable=True)
        #end if/else
        batches = list(torch.split(order, self.batch_size))
        if self.shuffle:
            batches = [batches[j] for j in torch.randperm(len(batches))]
        #end if
        return iter([b.tolist() for b in batches])
    #end __iter__

    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size
    #end __len__
#end LengthBucketSampler


def collate_trimmed(samples):
    """collate_fn for make_bucket_loaders' datasets, whose rows are
    (batch-first) time-major tensors followed by that row's real length.
    Stacks them, then trims the time axis to the batch's own longest member
    rather than its bucket's, dropping the length column. Every model in
    this directory is causal over time (GRUs, causal attention, the t-1
    shift), so cutting trailing padding changes no output at a real step --
    it only saves the per-timestep loop iterations."""
    *tensors, lengths = default_collate(samples)
    T = max(int(lengths.max()), 1)
    return [t[:, :T].contiguous() for t in tensors]
#end collate_trimmed


def make_bucket_loaders(students, student_ids, num_topics, max_seq_len, batch_size, device, build_tensors):
    """Splits student_ids into BUCKETS and returns a list of (label,
    DataLoader) pairs, one per non-empty bucket. Each bucket's tensors are
    built (via build_tensors, e.g. build_padded_tensors) and padded
    independently to that bucket's own max length, and every batch a loader
    yields is drawn only from within its bucket -- so a batch never mixes,
    say, a 20-step trace with a 20,000-step one and pay to pad the former up
    to the latter. Within a bucket, batches are further grouped by length
    (LengthBucketSampler) and trimmed to their own longest member
    (collate_trimmed): the buckets are wide (e.g. "<50" spans 1-49 steps,
    with a median length around 10), so without this most batches would
    still run the bucket's full max length. Each epoch reshuffles every
    bucket's batch order and length ties; see shuffled_epoch_batches for
    how to combine multiple buckets' batches into one epoch.

    build_tensors: callable(students, ids, num_topics, max_seq_len) -> tuple
    of (max_len, batch, ...) tensors, e.g. build_padded_tensors."""
    loaders = []
    for label, ids in group_by_length_bucket(students, student_ids).items():
        if not ids:
            continue
        #end if
        tensors = build_tensors(students, ids, num_topics, max_seq_len)
        # Same truncation build_padded_tensors/build_answer_tensors apply.
        lengths = torch.tensor([students[sid]["exposure"].shape[0] for sid in ids])
        if max_seq_len is not None:
            lengths = lengths.clamp(max=max_seq_len)
        #end if
        dataset = TensorDataset(*(t.transpose(0, 1) for t in tensors), lengths)
        loader = DataLoader(
            dataset, batch_sampler=LengthBucketSampler(lengths, batch_size, shuffle=True),
            collate_fn=collate_trimmed, pin_memory=(device.type == "cuda"), num_workers=0)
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
    DataLoader (LengthBucketSampler) also reshuffles that bucket's own
    length ties and batch order, so this gives a fresh combined ordering
    every epoch."""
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
    class_weights[target], offsetting Junyi's class imbalance (--balance).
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

    Loss and TP/FP/FN/TN accumulate on the device and are read back once at
    the end: a per-chunk .item() (or boolean-mask indexing, which has to
    sync to size its result) would stall the CPU until the GPU finished
    each chunk, instead of letting it build the next chunk's padded
    tensors while the current one runs.

    half: --half's evaluation -- the model reads each whole trace, but only
    latter-half steps (latter_half_mask) are labeled; the rest are set to
    -1 (skip) and drop out of loss and metrics alike."""
    model.eval()
    loss_sum = torch.zeros((), device=device)
    mask_sum = torch.zeros((), device=device)
    counts = torch.zeros(4, dtype=torch.long, device=device)  # TP, FP, FN, TN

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
            mask_b = calc_b != -1
            mask = mask_b.float().sum()
            loss_sum += loss_func(preds, calc_b) * mask
            mask_sum += mask

            if compute_metrics:
                # `& mask_b` rather than indexing by it -- see docstring.
                gold_b = calc_b == 1
                pred_b = preds > 0
                counts += torch.stack([
                    (pred_b & gold_b & mask_b).sum(),
                    (pred_b & ~gold_b & mask_b).sum(),
                    (~pred_b & gold_b & mask_b).sum(),
                    (~pred_b & ~gold_b & mask_b).sum(),
                ])
            #end if
        #end for
    #end with

    valid_loss = (loss_sum / (mask_sum + 1e-8)).item()

    if not compute_metrics:
        return valid_loss, None, None, None, None
    #end if

    # Kept as tensors (not Python numbers) so the divisions below follow
    # evaluation()'s torch semantics (0/0 -> nan) instead of either crashing
    # with ZeroDivisionError or -- if this were smoothed with an epsilon --
    # silently reporting a falsely-precise 0.00 for a metric that's
    # genuinely undefined (e.g. precision when the model made no positive
    # predictions at all, common early in training given how sparse the
    # "mastery" label is).
    TP, FP, FN, TN = counts.float().cpu().unbind()
    acc = (TP + TN) / (TP + FP + FN + TN)
    p, r, f1 = minority_f1(TP, FP, FN, TN)
    return valid_loss, acc, p, r, f1
#end evaluate_in_batches


def train_one_epoch(model, train_loaders, optimizer, edge_index, edge_type, device, class_weights=None, focal_gamma=None):
    batches = shuffled_epoch_batches(train_loaders)

    # Accumulated on the device and read back once after the loop, so no
    # batch has to wait for the GPU (see evaluate_in_batches).
    total_loss = torch.zeros((), device=device)
    total_loss_weight = torch.zeros((), device=device)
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
        loss_weight = (calc_labels != -1).float().sum()
        total_loss += loss.detach() * loss_weight
        total_loss_weight += loss_weight
    #end for

    return (total_loss / (total_loss_weight + 1e-8)).item()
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
    prerequisite = torch.load(args.prerequisite_path)

    students = traces["students"]
    num_topics = len(traces["topics"])

    # The split comes before the graph: --gkt-edge's overlay is built from
    # the training students only (see gkt_edge_adjacency).
    train_ids, valid_ids, test_ids = select_and_split_students(students, args.num_students, args.ood)
    print(f"{len(train_ids)} train / {len(valid_ids)} valid / {len(test_ids)} test students", flush=True)

    # Before the column scales and class weights, so both come from the
    # first halves the model trains on.
    if args.half:
        halve_students(students, train_ids, "exposure")
    #end if

    graph_adjacency = prerequisite["adjacency"]
    if args.gkt_edge:
        graph_adjacency = gkt_edge_adjacency(
            graph_adjacency, args.gkt_traces_path, train_ids, num_topics,
            args.transition_mass, args.transition_min_count, half=args.half)
    #end if

    edge_index, edge_type = build_graph(graph_adjacency)
    edge_index = edge_index.to(device)
    edge_type = edge_type.to(device)

    # Stays grounded in the true prerequisite relation only, with or without
    # --gkt-edge.
    prereq_closure = prerequisite_closure(prerequisite["adjacency"])

    # Max-normalize exposure/hints/dt (see NORMALIZED_FIELDS) by the training
    # split's own max, applied uniformly across train/valid/test, so the
    # training split's largest value for each is exactly 1.0.
    column_scales = compute_column_scales(students, train_ids)
    print(f"Column scales (training max, from {NORMALIZED_FIELDS}): {column_scales}", flush=True)
    normalize_students(students, column_scales)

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

    if args.with_concepts:
        # num_misconceptions=0: Junyi has no misconception data, so
        # xKTGNNWithConcepts' misconception branch stays unused here -- see
        # its docstring. Its concept-embedding table is sized to num_topics
        # (num_spheres), one trained embedding per topic.
        model = xKTGNNWithConcepts(
            NUM_RELATIONS, NUM_BASES, num_spheres=num_topics, num_misconceptions=0,
            dropout=DROPOUT, bptt_steps=args.bptt, local=args.local,
            multiple_gru=args.multiple_gru, out_bias=args.out_bias,
            full_gnn=args.full_gnn).to(device)
    else:
        model = xKTGNNModel(
            NUM_RELATIONS, NUM_BASES, DROPOUT, bptt_steps=args.bptt, local=args.local,
            multiple_gru=args.multiple_gru, num_topics=num_topics, out_bias=args.out_bias,
            full_gnn=args.full_gnn).to(device)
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

    model_path = args.model_path or ood_path(MODEL_PATH_WITH_CONCEPTS if args.with_concepts else MODEL_PATH, args.ood)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    torch.save(state_dict, model_path)
#end main


def parse_args():
    parser = argparse.ArgumentParser(description="Train a xKTGNNModel on the preprocessed Junyi dataset.")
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
             "interactions before padding. Junyi sequence lengths are extremely "
             "long-tailed (some students have 20,000+ interactions); since every "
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
             "to the mastery-prediction BCE loss, to offset Junyi's class "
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
        help="Restrict each timestep's GNN update (junyi_model.py's "
             "xKTGNNModel/xKTGNNWithConcepts) to the neighborhood of the "
             "spheres exposed at that timestep: only the exposed spheres and "
             "the global node send RGCN messages; the exposed spheres, their "
             "graph neighbors, and the global node aggregate them and are "
             "updated; every other sphere's hidden state is held exactly at "
             "its previous-timestep value instead of being recomputed by the "
             "GRUCell+RGCN step. Default: every sphere sends and is updated "
             "every timestep.",
    )
    parser.add_argument(
        "--multiple-gru", action="store_true",
        help="Replace the base model's single sequential GRUCell (sgru_l1, "
             "junyi_model.py's xKTGNNModel/xKTGNNWithConcepts) with a "
             "MultiGRU: two separate GRUCells, dispatched per sphere/"
             "timestep on that sphere's raw exposure this timestep -- "
             "exposure > 0 routes through the 'update' cell, exposure == 0 "
             "through the 'maintain' cell. Default: a single shared GRUCell.",
    )
    parser.add_argument(
        "--full-gnn", action="store_true",
        help="Build the graph convolutions (junyi_model.py's RGCNConv, via "
             "xKTGNNModel/xKTGNNWithConcepts' RGCNBlock) with a full "
             "weight matrix per relation instead of RGCN's basis "
             f"decomposition, dropping the NUM_BASES (={NUM_BASES}) "
             "regularization: each relation's transform is then unconstrained "
             "rather than a num_bases-term combination of a basis shared "
             "across relations. Replaces each conv's basis/att parameters "
             "with a single weight parameter, so the state_dict's names and "
             "shapes change -- a checkpoint trained with --full-gnn can't be "
             "loaded by a run without it (or vice versa), e.g. by "
             "junyi_answer_train.py's --base-model-path. Default: "
             "basis-decomposed RGCN.",
    )
    parser.add_argument(
        "--with-concepts", action="store_true",
        help="Train xKTGNNWithConcepts (junyi_model.py) instead of "
             "xKTGNNModel: adds a trained per-topic concept embedding "
             "(size HIDDEN_SHAPE), concatenated onto that topic's GRU "
             "hidden state before the RGCN sees it. Saved, by default, to "
             f"--model-path's with-concepts default ({MODEL_PATH_WITH_CONCEPTS}) "
             "rather than plain xKTGNNModel's, since the two architectures' "
             "state_dicts aren't interchangeable. Default: plain xKTGNNModel.",
    )
    parser.add_argument(
        "--model-path", default=None,
        help="Path to save the trained model's state_dict to. Default: "
             f"{MODEL_PATH} (or {MODEL_PATH_WITH_CONCEPTS} under --with-concepts), "
             "with an _ood suffix under --ood.",
    )
    parser.add_argument(
        "--out-bias", action="store_true",
        help="Add a trained per-topic scalar bias (junyi_model.py's "
             "xKTGNNModel/xKTGNNWithConcepts out_bias), added directly to "
             "sout's output -- bypassing the RGCN/attention/sl1/sout layers "
             "that are otherwise shared across every topic. Gives each "
             "topic a short, direct gradient path to its own marginal "
             "correctness rate, mirroring gkt.GKTModel's out_bias. Changes "
             "the model's state_dict shape, so a checkpoint trained with "
             "--out-bias can't be loaded by a run without it (or vice "
             "versa) -- e.g. by junyi_answer_train.py loading --base-model-"
             "path. Default: no per-topic bias (matches the shared-sout-"
             "only behavior before this option existed).",
    )
    parser.add_argument("--half", action="store_true", help=HALF_HELP)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--l2", type=float, default=0.00)
    parser.add_argument("--traces-path", default=TRACES_PATH)
    parser.add_argument("--prerequisite-path", default=PREREQUISITE_PATH)
    parser.add_argument(
        "--gkt-edge", action="store_true",
        help="Additionally add edges from gkt_preprocess.py's statistics-based transition "
             "graph (--gkt-traces-path), computed only from the training-split students, on "
             "top of the ground-truth prerequisite edges fed to the RGCN (see "
             f"gkt_edge_adjacency). By default an edge is added wherever the training-set "
             f"transition strength exceeds {GKT_EDGE_THRESHOLD}; see --transition-mass. Does "
             "not affect prereq_closure's mastery-label propagation, which stays grounded in "
             "the true prerequisite relation only. Pass the same graph flags to "
             "junyi_answer_train.py. Default: off.",
    )
    parser.add_argument(
        "--gkt-traces-path", default=GKT_TRACES_PATH,
        help="gkt_preprocess.py's (concept, correct)-sequence traces, used only by "
             f"--gkt-edge. Default: {GKT_TRACES_PATH}.",
    )
    parser.add_argument(
        "--transition-mass", type=float, default=TRANSITION_MASS,
        help="Under --gkt-edge, overlay gkt_preprocess.build_binary_transition_graph's edges "
             "instead of the strength threshold: each topic keeps the smallest set of successors "
             "covering this fraction of its outgoing transitions (e.g. 0.8). No effect without "
             "--gkt-edge. Default: off.",
    )
    parser.add_argument(
        "--transition-min-count", type=int, default=TRANSITION_MIN_COUNT,
        help="Under --gkt-edge --transition-mass, the fewest observed transitions an edge "
             f"needs. Default: {TRANSITION_MIN_COUNT}.",
    )
    return parser.parse_args()
#end parse_args

if __name__ == "__main__":
    main()
#end if
