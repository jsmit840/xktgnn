"""Evaluate the four xktsim knowledge-tracing models on one shared test set.

The xktsim counterpart of assistments/assistments_test.py. Loads and
tests, side by side:
  - the answer model of xktsim_answer_train.py (a QuizRankingWrapper: a
    xktsim_train.py base model plus an answer-scoring head),
  - the GKT model of gkt.py (GKTModel),
  - the DKT+ model of dkt_plus.py (DKTPlusModel),
  - the SAINT+ model of saint_plus.py (SaintPlus),
plus, as an oracle reference, "prod-gt": a real answer scores the sum of its
concepts' ground-truth labels, each unknown (0) label counted as
GT_UNKNOWN_SCORE (-100) instead, times the product of those 0/1 labels. An
answer whose concepts are all known so scores its concept count (>= 1,
larger answers higher), and any answer with an unknown concept scores 0. It
has no checkpoint: its only parameter, the
"I don't know" score, is fixed by --prod-gt-idk-bias. Its knowledge-state
predictions are the labels themselves (as +-100 logits), reported as the
ceiling.

WHY THE FOUR SPLITS ARE THE SAME
--------------------------------
Every model reads the same generate_xktsim.py pickles under data/xktsim
(data/xktsim_cs1c with --cs1c), in
the same (already shuffled) student order, and cuts them contiguously at
TRAIN_FRAC / VALID_FRAC: gkt.prepare_data (GKT, DKT+, SAINT+),
xktsim_answer_train.main and xktsim_train.train all compute
int(TRAIN_FRAC * S) and int(VALID_FRAC * S) the same way. So unlike
ASSISTments there is no per-model traces file to cross-check; the only way
the splits can diverge is a different --train-frac/--valid-frac, which
verify_split checks against xktsim_answer_train's constants.

WHY THE PREDICTIONS ARE COMPARABLE
----------------------------------
All four models output one logit per concept (misconceptions then spheres,
labels' order) at every step, and all four follow the same convention:
logits[t] predicts labels[t] from the student's steps 0..t-1 only (GKT/DKT+
from their state before step t, SAINT+ through its shifted decoder input,
the xktsim_model.py base models through their explicit t-1 shift). Every
student is one fixed T-step trace with no padding. So the concept-level
instance set -- every (student, step, concept) of the test split -- is
identical for all four by construction, and there is no first-step
asymmetry to drop: every model makes a history-free prediction at t = 0.
assert_aligned still re-checks it at runtime.

TWO TASKS
---------
  - Knowledge state: the per-concept logits against the ground-truth
    `labels`. This is what the training scripts' "full / sphere / mis
    acc, P, R, F1" lines report, and it is reported here for the same three
    concept subsets.
  - Quiz answers: at every quiz step, each question's answer scores (from
    gkt.answer_scores for GKT/DKT+/SAINT+, from the answer model's own head)
    against the answer the student picked. Every answer slot of every
    question is an instance, positive iff the student picked it and
    predicted positive iff the model picked it (its top score):
      TP -- the model picks the student's answer
      FP -- the model picks a different answer (that answer's slot)
      FN -- the student's answer, when the model does not pick it
      TN -- every slot picked by neither
    so P = TP + FN is one per question and N = TN + FP the other A slots.
    Reported are accuracy (TP + TN) / (TP + FP + FN + TN), recall = TPR =
    TP / P (which equals the top-1 pick accuracy,
    xktsim_answer_train.ranking_accuracy / gkt's "answer acc"), and the AUC
    of the ROC curve of TPR against FPR = FP / N as a threshold sweeps the
    slots' softmax log-probabilities.

The answer model's head is trained with a BPR ranking loss, so its scores are
only meaningful up to order. Accuracy and recall depend only on the top pick
and compare fairly; the AUC ranks slots across questions, so it is invariant
to shifting one question's scores but not to rescaling them, and so is a less
natural fit for the answer model than for the other three, whose scores are
trained under exactly that softmax. With --head scorer the scores are 0/1, so
most questions are ties and the AUC is coarse.

LOSSES REPORTED
---------------
  - "native": what each training script prints for its test split --
    gkt.evaluate_in_batches' answer cross-entropy and calc_labels BCE for
    GKT/DKT+/SAINT+, xktsim_answer_train's BPR ranking loss and base BCE for
    the answer model. (The two BCEs differ slightly: gkt.prepare_data also
    masks the never-exposed negatives, xktsim_answer_train does not.)
  - "comparable BCE": plain unweighted binary cross-entropy of the concept
    logits against `labels`, on the shared instance set. This is the one to
    compare across models; accuracy/AUC/F1 are computed on that same set.

Precision/recall/F1 are for the *negative* class (concept not known / question
answered wrongly), exactly as gkt.metrics computes them, so the 0.5-threshold
row reproduces the training scripts' own reported numbers.

PROFILE / ARCHITECTURE
----------------------
--no-profile tests every model's no-profile version: each training script
saves its --no-profile run under a _no_profile suffix, and this picks those
checkpoints (and removes the profile from the answer model's base input).
GKT/DKT+/SAINT+ sizes, including the profile width, are read off each
checkpoint's tensor shapes, and the profile width is checked against
--no-profile. The answer model's base xKTGNN options (--hidden-size, --no-global, ... from
xktsim_model.add_xktgnn_args) can't be inferred either and must repeat the
ones xktsim_train.py was run with. Answer-head flags
(--*-answer-head) and SAINT+'s head count change no tensor shape either, so
they must match training.
"""

import argparse
import os
from argparse import Namespace
from collections import OrderedDict

import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

torch.set_float32_matmul_precision('high')

from . import gkt as gkt_mod
from . import dkt_plus as dkt_mod
from . import saint_plus as saint_mod
from . import xktsim_answer_train as answer_mod
from .xktsim_answer import QuizRankingWrapperGNNGroundTruth
from .concept_space import add_cs1c_arg
from ..roc_plot import plot_roc_curves, suffixed


MODEL_NAMES = ("answer", "gkt", "dkt", "saint", "prod-gt")

# Concept subsets reported separately, as in the training scripts.
SUBSETS = ("full", "sphere", "mis")

# Decision thresholds on P at which accuracy/precision/recall/F1 are
# reported. 0.5 is the training scripts' own `logit > 0`.
THRESHOLDS = (0.25, 0.5, 0.75)

# Equal-width bins over P for the reliability/ECE table.
CALIBRATION_BINS = 10

# How many concepts/students/quizzes to list in the per-group breakdowns.
TOP_K = 10

# Groups with fewer instances than this are excluded from the "worst error
# rate" listings.
MIN_GROUP_SUPPORT = 30

# Step buckets for the error-by-position breakdown. generate_xktsim.py
# centres its six quizzes on steps 5, 10, ..., 30.
STEP_EDGES = [0, 1, 5, 10, 15, 20, 25, 30, float("inf")]

# Bound on the P(correct answer) logit, which is +-inf when the softmax puts
# all (or none) of its mass on the correct answer (e.g. --head scorer).
MAX_LOGIT = 50.0

# What prod-gt counts an unknown (0) concept label as when summing an
# answer's labels; low enough that one unknown concept outweighs any number
# of known ones.
GT_UNKNOWN_SCORE = -100.0

# The answer heads xktsim_answer_train.py saves, by --head.
ANSWER_HEAD_PATHS = {
    "scorer": answer_mod.ANSWER_MODEL_PATH,
    "gnn": answer_mod.ANSWER_MODEL_PATH_GNN,
    "gnn-gt": answer_mod.ANSWER_MODEL_PATH_GNN_GT,
    "product": answer_mod.ANSWER_MODEL_PATH_PRODUCT,
    "softmin": answer_mod.ANSWER_MODEL_PATH_SOFTMIN,
}


# ---------------------------------------------------------------------------
# Data and split
# ---------------------------------------------------------------------------

def verify_split(args, selected):
    """The answer model's split comes from xktsim_answer_train's own
    TRAIN_FRAC/VALID_FRAC constants rather than from flags, so a different
    --train-frac/--valid-frac here would test it on different students than
    the other three. Raises rather than warns: every number below is a
    cross-model comparison."""
    if "answer" in selected and (args.train_frac, args.valid_frac) != \
            (answer_mod.TRAIN_FRAC, answer_mod.VALID_FRAC):
        raise RuntimeError(
            f"--train-frac/--valid-frac ({args.train_frac}, {args.valid_frac}) differ from "
            f"xktsim_answer_train.py's fixed ({answer_mod.TRAIN_FRAC}, {answer_mod.VALID_FRAC}), "
            "so the answer model would be tested on different students."
        )
    #end if
    if gkt_mod.FILE_EXTEND != answer_mod.FT_EXTENSION:
        raise RuntimeError(
            f"gkt.py reads the '{gkt_mod.FILE_EXTEND}' pickles but xktsim_answer_train.py reads "
            f"'{answer_mod.FT_EXTENSION}' -- the models were trained on different data."
        )
    #end if
#end verify_split


def split_bounds(num_students, train_frac, valid_frac):
    """(test_start, num_students): the contiguous test slice every training
    script cuts."""
    n_train = int(train_frac * num_students)
    n_valid = int(valid_frac * num_students)
    return n_train + n_valid, num_students
#end split_bounds


def bank_suffix(args):
    """'_ood' under --ood: generate_xktsim.build_ood_quiz_bank's unseen quiz
    bank and the students' picks under it, in place of the training bank."""
    return "_ood" if args.ood else ""
#end bank_suffix


def load_answer_mask(args):
    return gkt_mod.load_pickle("quiz_answer_mask" + bank_suffix(args) + ".pkl")
#end load_answer_mask


def load_quiz_answers(args):
    """(S, T, Q) picks under the --ood-selected bank, every student."""
    return gkt_mod.load_pickle("quiz_answers" + bank_suffix(args) + gkt_mod.FILE_EXTEND + ".pkl")
#end load_quiz_answers


def load_shared_data(args):
    """Model-independent test-split tensors, time-major: labels (T, S, N),
    quiz_ids (T, S), quiz_answers (T, S, Q), plus the quiz bank's correct
    answers (NUM_QUIZZES, Q) and the global index of the first test student."""
    labels = gkt_mod.load_pickle("labels" + gkt_mod.FILE_EXTEND + ".pkl").float()
    quiz_ids = gkt_mod.load_pickle("quiz_ids" + gkt_mod.FILE_EXTEND + ".pkl")
    quiz_answers = load_quiz_answers(args)
    correct_answer = gkt_mod.load_pickle("quiz_correct_answer" + bank_suffix(args) + ".pkl").long()

    test_start, num_students = split_bounds(labels.shape[0], args.train_frac, args.valid_frac)
    test = slice(test_start, num_students)
    return {
        "labels": labels[test].transpose(0, 1),
        "quiz_ids": quiz_ids[test].transpose(0, 1),
        "quiz_answers": quiz_answers[test].transpose(0, 1),
        "correct_answer": correct_answer,
        "test_start": test_start,
        "num_students": num_students,
    }
#end load_shared_data


# ---------------------------------------------------------------------------
# Instance bookkeeping
# ---------------------------------------------------------------------------
#
# Concept instances: one per (student, step, concept) of the test split.
#   logit, label, concept, step, student
# Answer instances: one per (student, quiz step, question).
#   logit    -- logit of the softmax probability of the question's correct answer
#   label    -- 1 if the student picked the correct answer
#   pick_hit -- whether the top-scoring answer is the one the student picked
#   pick_nll -- -log softmax probability of the picked answer
#   slot_log_p -- (A+1,) log softmax probability of every answer slot, for the
#                 one-vs-all pick AUC
#   pred_pick, picked, correct, question, quiz, step, student

CONCEPT_FIELDS = ("logit", "label", "concept", "step", "student")
ANSWER_FIELDS = ("logit", "label", "pick_hit", "pick_nll", "slot_log_p", "pred_pick", "picked", "correct",
                 "question", "quiz", "step", "student")


def concept_instances(logits, labels, test_start):
    """(T, S, N) logits and labels -> flat concept instances in (student,
    step, concept) order, the same for every model."""
    T, S, N = labels.shape
    student = (torch.arange(S) + test_start).view(S, 1, 1).expand(S, T, N)
    step = torch.arange(T).view(1, T, 1).expand(S, T, N)
    concept = torch.arange(N).view(1, 1, N).expand(S, T, N)
    return {
        "logit": logits.permute(1, 0, 2).reshape(-1).float(),
        "label": labels.permute(1, 0, 2).reshape(-1).float(),
        "concept": concept.reshape(-1),
        "step": step.reshape(-1),
        "student": student.reshape(-1),
    }
#end concept_instances


def answer_instances(scores, shared):
    """(T, S, Q, A+1) answer scores -> flat answer instances over every quiz
    step, in (student, step, question) order."""
    quiz_ids = shared["quiz_ids"]
    valid = (quiz_ids >= 0).transpose(0, 1)  # (S, T): student-major order
    b, t = valid.nonzero(as_tuple=True)
    scores = scores.float()[t, b]  # (M, Q, A+1)
    picked = shared["quiz_answers"][t, b]  # (M, Q)
    quiz = quiz_ids[t, b]
    correct = shared["correct_answer"][quiz]  # (M, Q)
    if bool((picked < 0).any()):
        raise RuntimeError("quiz_answers has no pick at a step quiz_ids marks as a quiz.")
    #end if

    M, Q = picked.shape
    log_p = F.log_softmax(scores, dim=-1)
    log_correct = log_p.gather(-1, correct.unsqueeze(-1)).squeeze(-1)
    others = log_p.scatter(-1, correct.unsqueeze(-1), float("-inf"))
    logit = (log_correct - torch.logsumexp(others, dim=-1)).clamp(-MAX_LOGIT, MAX_LOGIT)
    pred_pick = scores.argmax(dim=-1)

    return {
        "logit": logit.reshape(-1),
        "label": (picked == correct).float().reshape(-1),
        "pick_hit": (pred_pick == picked).reshape(-1),
        "pick_nll": -log_p.gather(-1, picked.unsqueeze(-1)).squeeze(-1).reshape(-1),
        "slot_log_p": log_p.reshape(M * Q, -1),
        "pred_pick": pred_pick.reshape(-1),
        "picked": picked.reshape(-1),
        "correct": correct.reshape(-1),
        "question": torch.arange(Q).expand(M, Q).reshape(-1),
        "quiz": quiz.unsqueeze(1).expand(M, Q).reshape(-1),
        "step": t.unsqueeze(1).expand(M, Q).reshape(-1),
        "student": (b + shared["test_start"]).unsqueeze(1).expand(M, Q).reshape(-1),
    }
#end answer_instances


def assert_aligned(collected, key, keys, label_fields):
    """Checks every collected model scored the same instances of `key`
    ("concepts" or "answers") -- same count, same keys, same labels. Always
    true by construction (see the module docstring), so a failure means a
    loader or the data changed underneath this script."""
    names = [name for name in collected if collected[name][key] is not None]
    if len(names) < 2:
        return
    #end if
    reference = collected[names[0]][key]
    for name in names[1:]:
        other = collected[name][key]
        for field in keys + label_fields:
            if not torch.equal(other[field], reference[field]):
                raise RuntimeError(
                    f"Model '{name}' and '{names[0]}' disagree on the {key} instances' "
                    f"'{field}' -- they are not being scored on the same {key}.")
            #end if
        #end for
    #end for
#end assert_aligned


def subset_mask(instances, subset, num_mis):
    if subset == "sphere":
        return instances["concept"] >= num_mis
    #end if
    if subset == "mis":
        return instances["concept"] < num_mis
    #end if
    return torch.ones_like(instances["concept"], dtype=torch.bool)
#end subset_mask


def select(instances, mask):
    return {field: value[mask] for field, value in instances.items()}
#end select


def quiz_step_mask(instances, quiz_ids, test_start):
    """Concept instances at a quiz step, given time-major (T, S) quiz_ids.
    logits[t] predicts labels[t] from steps 0..t-1, so these are each model's
    knowledge-state predictions going into the quiz."""
    return quiz_ids[instances["step"], instances["student"] - test_start] >= 0
#end quiz_step_mask


# ---------------------------------------------------------------------------
# Per-model collectors
# ---------------------------------------------------------------------------

def collect_gkt_family(model, test_tensors, answer_mask, num_mis, batch_size, device, shared):
    """Runs a GKT/DKT+/SAINT+ model over gkt.prepare_data's test split.

    The native losses are gkt.evaluate_in_batches' own, so they are exactly
    the "Test loss" line fit_and_test prints. A second pass keeps the full
    (T, S, N) concept logits and (T, S, Q, A+1) answer scores. Returns those
    plus prepare_data's own (T, S, N) labels, so assert_aligned compares them
    against the other pipelines' rather than against a shared copy."""
    _, labels, quiz_ids, quiz_answers, _, _ = test_tensors
    if not (torch.equal(quiz_ids.transpose(0, 1), shared["quiz_ids"])
            and torch.equal(quiz_answers.transpose(0, 1), shared["quiz_answers"])):
        raise RuntimeError("gkt.prepare_data's test split has different quizzes than this script's, "
                           "so the splits disagree.")
    #end if

    _, losses, answer_acc, _ = gkt_mod.evaluate_in_batches(
        model, test_tensors, answer_mask, num_mis, batch_size, device)

    model.eval()
    loader = DataLoader(TensorDataset(*test_tensors), batch_size=batch_size, shuffle=False)
    logit_parts, score_parts = [], []
    with torch.no_grad():
        for batch in loader:
            interaction, _, quiz_ids, _, _, profile = gkt_mod.to_device(batch, device)
            logits = model(interaction, quiz_ids, profile)
            logit_parts.append(logits.float().cpu())
            score_parts.append(gkt_mod.answer_scores(logits, quiz_ids, answer_mask, model).float().cpu())
        #end for
    #end with

    native = OrderedDict([
        ("answer CE (gkt.loss_func)", losses["answer"]),
        ("base BCE (gkt.base_loss_func)", losses["base"]),
        ("answer acc", answer_acc),
    ])
    return torch.cat(logit_parts, dim=1), torch.cat(score_parts, dim=1), native, labels.transpose(0, 1)
#end collect_gkt_family


def collect_answer_model(args, wrapper, shared, device):
    """Runs xktsim_answer_train.py's wrapper over the test split, reproducing
    that script's main(): the same pickles, the same RGCN graph, and the whole split in one call, as its evaluate()
    does."""
    mis = answer_mod.load_pickle("mis" + answer_mod.FT_EXTENSION + ".pkl")
    sphere = answer_mod.load_pickle("sphere" + answer_mod.FT_EXTENSION + ".pkl")
    calc_labels = answer_mod.load_pickle("calc_labels" + answer_mod.FT_EXTENSION + ".pkl").float()
    quiz_answer_mask = load_answer_mask(args).bool().to(device)

    test = slice(shared["test_start"], shared["num_students"])
    mis = mis[test].transpose(0, 1).to(device)
    sphere = sphere[test].transpose(0, 1).to(device)
    calc_labels = calc_labels[test].transpose(0, 1).to(device)
    quiz_ids = shared["quiz_ids"].to(device)
    answer_idx = shared["quiz_answers"].clamp(min=0).to(device)
    knowledge = shared["labels"].to(device) if isinstance(wrapper, QuizRankingWrapperGNNGroundTruth) else None

    edge_index, edge_type = answer_mod.build_graph(
        [answer_mod.REQUIRED, answer_mod.REQUIRED.t(), answer_mod.DERIVED, answer_mod.DERIVED.t()])
    edge_index = edge_index.to(device)
    edge_type = edge_type.to(device)

    wrapper.eval()
    with torch.no_grad():
        concept_logits, scores, valid = answer_mod.call_wrapper(
            wrapper, mis, sphere, edge_index, edge_type, quiz_ids, quiz_answer_mask, knowledge)
    #end with

    native = OrderedDict([
        ("BPR (xktsim_answer_train)", answer_mod.bpr_ranking_loss(scores, answer_idx, valid).item()),
        ("base BCE (raw calc_labels)", answer_mod.base_loss_func(concept_logits, calc_labels).item()),
        ("answer acc", answer_mod.ranking_accuracy(scores, answer_idx, valid).item()),
    ])
    labels = answer_mod.load_pickle("labels" + answer_mod.FT_EXTENSION + ".pkl").float()[test].transpose(0, 1)
    return concept_logits.float().cpu(), scores.float().cpu(), native, labels
#end collect_answer_model


def ground_truth_answer_scores(knowledge, quiz_ids, answer_mask, idk_bias):
    """knowledge (T, B, N) 0/1 labels, quiz_ids (T, B), answer_mask
    (NUM_QUIZZES, Q, A+1, N) bool. Returns (T, B, Q, A+1) scores: for each
    real answer, the sum of its concepts' labels with 0 mapped to
    GT_UNKNOWN_SCORE, times the product of its concepts' 0/1 labels (so the
    concept count if all are known, else 0); the last ("I don't know") slot
    is idk_bias."""
    mask = answer_mask[quiz_ids.clamp(min=0)]  # (T, B, Q, A+1, N)
    values = torch.where(knowledge > 0, torch.ones_like(knowledge), torch.full_like(knowledge, GT_UNKNOWN_SCORE))
    sums = torch.einsum('tbn,tbqan->tbqa', values, mask.float())
    expanded = knowledge.unsqueeze(2).unsqueeze(2).expand(*mask.shape)
    products = torch.where(mask, expanded, torch.ones_like(expanded)).prod(dim=-1)
    scores = sums * products
    idk = torch.full_like(scores[..., -1:], idk_bias)
    return torch.cat([scores[..., :-1], idk], dim=-1)
#end ground_truth_answer_scores


def collect_ground_truth_product(args, shared, device):
    """ground_truth_answer_scores on the test split's true knowledge state:
    an answer with every concept known scores its concept count (>= 1), any
    other real answer 0, so an "I don't know" score in (0, 1)
    (--prod-gt-idk-bias) reproduces the simulator's eligibility rule, and
    among eligible answers the largest wins. The concept logits are the labels as +-100 (as
    QuizRankingWrapperGNNGroundTruth does), so the knowledge-state metrics
    see a fully confident, correct prediction."""
    quiz_answer_mask = load_answer_mask(args).bool().to(device)
    labels = shared["labels"]
    knowledge = labels.to(device)
    quiz_ids = shared["quiz_ids"].to(device)
    quiz_answers = shared["quiz_answers"].to(device)

    scores = ground_truth_answer_scores(knowledge, quiz_ids, quiz_answer_mask, args.prod_gt_idk_bias)
    valid = quiz_ids != -1

    answer_idx = quiz_answers.clamp(min=0)
    native = OrderedDict([
        ("answer CE (gkt.loss_func)", gkt_mod.loss_func(scores, quiz_answers).item()),
        ("BPR (xktsim_answer_train)", answer_mod.bpr_ranking_loss(scores, answer_idx, valid).item()),
        ("answer acc", answer_mod.ranking_accuracy(scores, answer_idx, valid).item()),
    ])
    print(f"  prod-gt: sum of the true labels (0 -> {GT_UNKNOWN_SCORE}) times their product, \"I don't know\" score "
          f"{args.prod_gt_idk_bias}", flush=True)
    return labels.float() * 200.0 - 100.0, scores.float().cpu(), native, labels
#end collect_ground_truth_product


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_auc(scores, labels):
    """Mann-Whitney AUC with tied scores sharing their average rank -- the
    same computation as assistments_answer_train.compute_auc."""
    n = labels.numel()
    n_pos = int(labels.sum().item())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    #end if

    order = scores.argsort()
    sorted_scores = scores[order]
    # Double: float32 ranks lose precision past 2^24 instances, which the
    # one-vs-all pick AUC (every answer slot an instance) can reach.
    dense_ranks = torch.arange(1, n + 1, dtype=torch.double)
    unique_scores, inverse, counts = torch.unique(sorted_scores, return_inverse=True, return_counts=True)
    tie_rank_sums = torch.zeros_like(unique_scores, dtype=torch.double).scatter_add_(0, inverse, dense_ranks)
    sorted_ranks = (tie_rank_sums / counts)[inverse]

    ranks = torch.empty(n, dtype=torch.double)
    ranks[order] = sorted_ranks
    u = ranks[labels.bool()].sum() - n_pos * (n_pos + 1) / 2
    return (u / (n_pos * n_neg)).item()
#end compute_auc


def confusion(prob, label, threshold):
    """(TP, FP, FN, TN) counts of `prob >= threshold` against `label`."""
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
    """Accuracy and negative-class precision/recall/F1 at one threshold, as
    gkt.metrics defines them, plus the raw confusion counts. Undefined ratios
    come back as nan."""
    tp, fp, fn, tn = confusion(prob, label, threshold)
    total = tp + fp + fn + tn
    acc = (tp + tn) / total if total else float("nan")
    p = tn / (tn + fn) if (tn + fn) else float("nan")
    r = tn / (tn + fp) if (tn + fp) else float("nan")
    f1 = 2 * p * r / (p + r) if (p + r) and p == p and r == r else float("nan")
    return {
        "threshold": threshold, "acc": acc, "precision": p, "recall": r, "f1": f1,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "predicted_positive_rate": (tp + fp) / total if total else float("nan"),
    }
#end threshold_metrics


def evaluate_predictions(instances, thresholds=THRESHOLDS):
    """Comparable BCE / AUC / per-threshold metrics of instances' logits
    against their labels. AUC is computed on the logits (same ranking as the
    probabilities, without float32 saturation)."""
    logit = instances["logit"]
    label = instances["label"]
    prob = torch.sigmoid(logit)
    n = label.numel()
    return {
        "n": int(n),
        "positive_rate": float(label.mean()) if n else float("nan"),
        "bce": float(F.binary_cross_entropy_with_logits(logit, label)) if n else float("nan"),
        "auc": compute_auc(logit, label) if n else float("nan"),
        "thresholds": [threshold_metrics(prob, label, t) for t in thresholds],
    }
#end evaluate_predictions


def pick_scores(instances):
    """The one-vs-all pick instances: every answer slot of every question,
    flat, scored by its softmax log-probability and labelled 1 iff it is the
    slot the student picked."""
    slot_log_p = instances["slot_log_p"]
    is_pick = F.one_hot(instances["picked"], num_classes=slot_log_p.shape[-1])
    return slot_log_p.reshape(-1), is_pick.reshape(-1).float()
#end pick_scores


def pick_auc(instances):
    """One-vs-all AUC of the pick (pick_scores). A slot ranked above the
    threshold is a TP if it is the student's answer and a FP if it is any
    other answer, so this is the area under TPR = TP / P against
    FPR = FP / N."""
    return compute_auc(*pick_scores(instances))
#end pick_auc


def pick_confusion(instances):
    """Slot-level (TP, FP, FN, TN) of the model's pick: every answer slot of
    every question is an instance, positive iff the student picked it,
    predicted positive iff the model picked it. A hit is one TP and A TNs; a
    miss is one FP (the model's slot), one FN (the student's) and A-1 TNs."""
    num_slots = instances["slot_log_p"].shape[-1]
    pred = F.one_hot(instances["pred_pick"], num_classes=num_slots).bool()
    gold = F.one_hot(instances["picked"], num_classes=num_slots).bool()
    return (
        float((pred & gold).sum()),
        float((pred & ~gold).sum()),
        float((~pred & gold).sum()),
        float((~pred & ~gold).sum()),
    )
#end pick_confusion


def evaluate_answers(instances):
    """Slot-level answer-prediction metrics (see pick_confusion): accuracy
    (TP + TN) / all slots, recall = TPR = TP / P, FPR = FP / N, and the AUC
    of the TPR-vs-FPR ROC curve (pick_auc)."""
    n = int(instances["pick_hit"].numel())
    tp, fp, fn, tn = pick_confusion(instances)
    total = tp + fp + fn + tn
    return {
        "n": n,
        "num_slots": int(instances["slot_log_p"].shape[-1]),
        "positive_rate": float(instances["label"].mean()) if n else float("nan"),
        "acc": (tp + tn) / total if total else float("nan"),
        "recall": tp / (tp + fn) if (tp + fn) else float("nan"),
        "fpr": fp / (fp + tn) if (fp + tn) else float("nan"),
        "auc": pick_auc(instances) if n else float("nan"),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }
#end evaluate_answers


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


def wrong_at(instances, threshold):
    return (torch.sigmoid(instances["logit"]) >= threshold) != instances["label"].bool()
#end wrong_at


def outcome_logit_stats(instances, threshold):
    """Logit and probability mean/std per confusion cell at one threshold.
    FP/FN means near 0 are uncertain (benign) errors; means far from 0 with
    small std are confident, systematic ones -- see the per-concept and
    per-step breakdowns for where."""
    logit = instances["logit"]
    prob = torch.sigmoid(logit)
    pred = prob >= threshold
    gold = instances["label"].bool()

    cells = OrderedDict([
        ("TP (pred known, was known)", pred & gold),
        ("TN (pred unknown, was unknown)", ~pred & ~gold),
        ("FP (pred known, was unknown)", pred & ~gold),
        ("FN (pred unknown, was known)", ~pred & gold),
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
    """Reliability table plus expected calibration error."""
    prob = torch.sigmoid(instances["logit"])
    label = instances["label"]
    if prob.numel() == 0:
        return [], float("nan")
    #end if

    edges = torch.linspace(0.0, 1.0, bins + 1)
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
            "mean_prob": mean_p, "frac_pos": frac_pos, "gap": mean_p - frac_pos,
        })
    #end for
    return rows, ece
#end calibration_table


def best_threshold(instances, grid=199):
    """The accuracy-maximizing threshold on a uniform grid, and the accuracy
    there. Far from 0.5 with a high AUC means well-ordered but mis-centred
    scores."""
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


def error_rate_by_bucket(instances, wrong, values, edges):
    """Error rate within each half-open bucket of a per-instance covariate."""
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


def group_error_rates(wrong, group, top_k=TOP_K, min_support=MIN_GROUP_SUPPORT):
    """Per-group error counts and rates: (worst_by_rate, worst_by_count,
    spread). Errors concentrated in a few groups point at something
    identifiable; errors spread evenly at the base rate mean the model is at
    the task's noise floor."""
    wrong = wrong.float()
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


def build_context(labels, test_start):
    """Per-concept-instance context from the ground truth alone (identical for
    every model): the same concept's true state at the previous step, -1 at
    t = 0. Concept instances are in (student, step, concept) order, matching
    concept_instances."""
    prev = torch.full_like(labels, -1.0)
    prev[1:] = labels[:-1]
    return {"prev_label": prev.permute(1, 0, 2).reshape(-1).long()}
#end build_context


def persistence_stats(instances, context, wrong):
    """Error rate split by whether the concept's true state changed at this
    step (learned or forgotten) or stayed the same. A model whose errors are
    almost all on changes tracks the state but lags it; errors on unchanged
    states mean it never got the state right. Also the accuracy of copying
    the previous step's *true* state -- an oracle reference, since the models
    never see `labels`. wrong: the per-instance error mask."""
    label = instances["label"].long()
    prev = context["prev_label"]

    first = prev < 0
    changed = ~first & (prev != label)
    unchanged = ~first & (prev == label)

    rows = []
    for name, mask in (("first step (t = 0)", first),
                       ("state unchanged since t-1", unchanged),
                       ("state changed at t", changed)):
        count = int(mask.sum())
        rows.append({
            "case": name, "n": count,
            "share": count / label.numel() if label.numel() else float("nan"),
            "error_rate": float(wrong[mask].float().mean()) if count else float("nan"),
            "mean_logit": float(instances["logit"][mask].mean()) if count else float("nan"),
        })
    #end for

    seen = ~first
    baseline = float((prev[seen] == label[seen]).float().mean()) if bool(seen.any()) else float("nan")
    return rows, baseline
#end persistence_stats


def cross_model_agreement(wrong):
    """How the models' errors overlap on a shared instance set, given
    {model: per-instance wrong mask}. Instances every model gets wrong are
    the task's floor; instances only one gets wrong isolate its weakness."""
    names = list(wrong.keys())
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


def print_threshold_table(metrics, indent="  "):
    print(f"{indent}{'threshold':>9}{'acc':>8}{'F1':>8}{'precision':>11}{'recall':>9}"
          f"{'pred-pos-rate':>16}{'TP':>10}{'FP':>10}{'FN':>10}{'TN':>10}")
    for row in metrics["thresholds"]:
        print(
            f"{indent}{row['threshold']:>9.2f}"
            f"{fmt(row['acc'])}{fmt(row['f1'])}"
            f"{fmt(row['precision'], width=11)}{fmt(row['recall'], width=9)}"
            f"{fmt(row['predicted_positive_rate'], width=16)}"
            f"{int(row['tp']):>10d}{int(row['fp']):>10d}"
            f"{int(row['fn']):>10d}{int(row['tn']):>10d}"
        )
    #end for
#end print_threshold_table


def print_model_metrics(name, entry):
    print_header(f"{name}: test metrics")
    print("  native losses (as the training script reports them):")
    for label, value in entry["native"].items():
        print(f"    {label:<32}: {fmt(value)}")
    #end for

    if entry["concept_metrics"] is not None:
        for subset in SUBSETS:
            metrics = entry["concept_metrics"][subset]
            print("")
            print(f"  knowledge state, {subset} ({metrics['n']} concept instances, "
                  f"base rate P(known) {fmt(metrics['positive_rate']).strip()})")
            print(f"    comparable BCE: {fmt(metrics['bce'])}   AUC: {fmt(metrics['auc'])}")
            print_threshold_table(metrics, indent="    ")
        #end for
    #end if

    metrics = entry["answer_metrics"]
    print("")
    print(f"  quiz answers ({metrics['n']} questions answered, "
          f"{fmt(metrics['positive_rate']).strip()} of them correctly; {metrics['num_slots']} answer slots each)")
    print(f"    accuracy: {fmt(metrics['acc'])}   recall (TPR): {fmt(metrics['recall'])}   "
          f"FPR: {fmt(metrics['fpr'])}   AUC (TPR vs FPR): {fmt(metrics['auc'])}")
    print(f"    TP {int(metrics['tp'])}   FP {int(metrics['fp'])}   FN {int(metrics['fn'])}   TN {int(metrics['tn'])}")
    print("", flush=True)
#end print_model_metrics


def print_concept_summary(collected, report_order, thresholds, key, scope):
    """The knowledge-state summary table of each model's entry[key], titled
    with `scope` ("all steps" or "quiz steps only")."""
    print_header(f"Summary: knowledge state, {scope} (comparable BCE / AUC / accuracy and F1 at each threshold)")
    for subset in SUBSETS:
        print(f"  {subset}")
        header = f"    {'model':<7}{'n':>9}{'BCE':>8}{'AUC':>10}"
        for t in thresholds:
            header += f"{'acc@' + format(t, '.2f'):>11}{'F1@' + format(t, '.2f'):>11}"
        #end for
        print(header)
        for name in report_order:
            if collected[name][key] is None:
                continue
            #end if
            metrics = collected[name][key][subset]
            line = f"    {name:<7}{metrics['n']:>9d}{fmt(metrics['bce'])}{fmt(metrics['auc'], width=10)}"
            for row in metrics["thresholds"]:
                line += f"{fmt(row['acc'], width=11)}{fmt(row['f1'], width=11)}"
            #end for
            print(line)
        #end for
    #end for
#end print_concept_summary


def print_summary(collected, report_order, thresholds):
    print_concept_summary(collected, report_order, thresholds, "concept_metrics", "all steps")
    print_concept_summary(collected, report_order, thresholds, "quiz_concept_metrics", "quiz steps only")

    print_header("Summary: quiz answers")
    print(f"  {'model':<7}{'n':>9}{'accuracy':>10}{'recall':>10}{'AUC':>10}")
    for name in report_order:
        metrics = collected[name]["answer_metrics"]
        print(f"  {name:<7}{metrics['n']:>9d}{fmt(metrics['acc'], width=10)}"
              f"{fmt(metrics['recall'], width=10)}{fmt(metrics['auc'], width=10)}")
    #end for
    print("", flush=True)
#end print_summary


def print_concept_diagnostics(name, instances, context, num_mis, threshold):
    print_header(f"{name}: knowledge-state diagnostics (threshold {threshold})")
    wrong = wrong_at(instances, threshold)
    print_logit_diagnostics(instances, threshold)

    print_error_diagnostics(instances, wrong, context, num_mis)
#end print_concept_diagnostics


def print_logit_diagnostics(instances, threshold):
    """The concept-logit sections of print_concept_diagnostics: confusion-cell
    logit statistics, the accuracy-optimal threshold and calibration."""
    rows, confidence = outcome_logit_stats(instances, threshold)
    print("  Logit / probability distribution by confusion cell")
    print(f"    {'cell':<40}{'n':>9}{'share':>10}{'logit mean':>12}{'logit std':>12}"
          f"{'prob mean':>12}{'prob std':>12}")
    for row in rows:
        print(
            f"    {row['cell']:<40}{row['n']:>9d}{fmt(row['share'], width=10)}"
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
    print(f"    {'bin':<9}{'n':>12}{'mean pred':>12}{'frac known':>13}{'gap':>12}")
    for row in cal_rows:
        span = f"[{row['lo']:.1f},{row['hi']:.1f})"
        print(f"    {span:<9}{row['n']:>12d}{fmt(row['mean_prob'], width=12)}"
              f"{fmt(row['frac_pos'], width=13)}{fmt(row['gap'], width=12)}")
    #end for
#end print_logit_diagnostics


def print_error_diagnostics(instances, wrong, context, num_mis):
    """The error-mask sections of print_concept_diagnostics: error rate by
    step, per concept and student, and by change in the true state."""
    print("")
    print("  Error rate by step (quizzes are centred on steps 5, 10, ..., 30)")
    for row in error_rate_by_bucket(instances, wrong, instances["step"], STEP_EDGES):
        print(f"    step [{row['lo']:>4}, {row['hi']:>4}){row['n']:>10d}"
              f"   error {fmt(row['error_rate'])}   P(known) {fmt(row['positive_rate'])}"
              f"   mean logit {fmt(row['mean_logit'])}")
    #end for

    for label, key in (("concept", "concept"), ("student", "student")):
        by_rate, by_count, spread = group_error_rates(wrong, instances[key])
        print("")
        print(f"  Per-{label} errors ({spread['num_groups']} {label}s, "
              f"{spread['groups_above_support']} with >= {MIN_GROUP_SUPPORT} instances; "
              f"support-weighted std of error rate {fmt(spread['weighted_std'])} "
              f"vs overall {fmt(spread['overall_error_rate'])})")
        kind = (lambda g: " (mis)" if g < num_mis else " (sph)") if key == "concept" else (lambda g: "")
        print(f"    worst error rate (support >= {MIN_GROUP_SUPPORT}):")
        for row in by_rate:
            print(f"      {label} {row['group']:>6}{kind(row['group'])}   n {row['n']:>7}"
                  f"   error rate {fmt(row['error_rate'])}")
        #end for
        print("    largest absolute error counts:")
        for row in by_count:
            print(f"      {label} {row['group']:>6}{kind(row['group'])}   n {row['n']:>7}"
                  f"   errors {row['errors']:>7}   error rate {fmt(row['error_rate'])}")
        #end for
    #end for

    rows, baseline = persistence_stats(instances, context, wrong)
    print("")
    print("  Error rate by change in the concept's true state")
    print(f"    {'case':<40}{'n':>10}{'share':>10}{'error rate':>12}{'mean logit':>12}")
    for row in rows:
        print(f"    {row['case']:<40}{row['n']:>10d}{fmt(row['share'], width=10)}"
              f"{fmt(row['error_rate'], width=12)}{fmt(row['mean_logit'], width=12)}")
    #end for
    print(f"    'copy the previous step's true state' accuracy (oracle reference): {fmt(baseline)}")
    print("", flush=True)
#end print_error_diagnostics


def print_answer_diagnostics(name, instances, num_answers):
    print_header(f"{name}: quiz-answer diagnostics")
    wrong = ~instances["pick_hit"]

    print("  Pick accuracy by the answer the student picked")
    idk = num_answers
    for label, mask in (("the correct answer", instances["picked"] == instances["correct"]),
                        ("a wrong real answer", (instances["picked"] != instances["correct"])
                         & (instances["picked"] != idk)),
                        ("\"I don't know\"", instances["picked"] == idk)):
        count = int(mask.sum())
        acc = float((~wrong[mask]).float().mean()) if count else float("nan")
        print(f"    picked {label:<22}{count:>8d}   pick acc {fmt(acc)}")
    #end for
    n = instances["picked"].numel()
    print(f"    predicted \"I don't know\" rate {fmt(float((instances['pred_pick'] == idk).float().mean()) if n else float('nan'))}"
          f"   vs actual {fmt(float((instances['picked'] == idk).float().mean()) if n else float('nan'))}")

    for label, key in (("quiz", "quiz"), ("student", "student")):
        _, by_count, spread = group_error_rates(wrong, instances[key], min_support=1)
        print("")
        print(f"  Per-{label} pick errors ({spread['num_groups']} {label}s; support-weighted std of "
              f"error rate {fmt(spread['weighted_std'])} vs overall {fmt(spread['overall_error_rate'])})")
        for row in sorted(by_count, key=lambda r: r["group"]) if key == "quiz" else by_count:
            print(f"      {label} {row['group']:>6}   n {row['n']:>7}   errors {row['errors']:>7}"
                  f"   error rate {fmt(row['error_rate'])}")
        #end for
    #end for
    print("", flush=True)
#end print_answer_diagnostics


def print_agreement(title, agreement):
    print_header(title)
    print(f"  shared instances: {agreement['n']}")
    print("")
    print("  models wrong simultaneously:")
    for row in agreement["histogram"]:
        print(f"    {row['models_wrong']} model(s) wrong: {row['n']:>12d}   ({fmt(row['share'])})")
    #end for
    print("")
    print("  errors made by one model alone (that model's own weakness):")
    for row in agreement["exclusive"]:
        print(f"    {row['model']:<10}{row['n']:>12d}   ({fmt(row['share_of_own_errors'])} of its errors)")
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

def load_checkpoint(path, what, device):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{what} checkpoint not found at {path}. Train it first, or point this script at "
            "the right path (see --help).")
    #end if
    return torch.load(path, map_location=device)
#end load_checkpoint


def load_state_dict_or_explain(module, state_dict, what, path, hint=""):
    """load_state_dict, but turning a mismatch into a report naming the
    offending keys and both shapes (checkpoint -> model as constructed)."""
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


def require_keys(state_dict, keys, what):
    missing = [k for k in keys if k not in state_dict]
    if missing:
        raise RuntimeError(f"{what} checkpoint is missing {missing}, so its layer sizes cannot be inferred.")
    #end if
#end require_keys


def check_profile_size(profile_size, what, no_profile, path):
    """The checkpoint's profile width must be gkt.py's PROFILE_SIZE, or 0
    under --no-profile, so a checkpoint given by an explicit --*-model-path
    can't be tested as the wrong profile setting."""
    if profile_size not in (0, gkt_mod.PROFILE_SIZE):
        raise RuntimeError(
            f"{what} checkpoint implies a student-profile width of {profile_size}, but gkt.py's "
            f"PROFILE_SIZE is {gkt_mod.PROFILE_SIZE} (or 0 with --no-profile). The checkpoint "
            "predates the current architecture.")
    #end if
    if (profile_size == 0) != no_profile:
        raise RuntimeError(
            f"{what} checkpoint at {path} was trained {'without' if profile_size == 0 else 'with'} the "
            f"student profile, but --no-profile is {'set' if no_profile else 'not set'}.")
    #end if
    return profile_size
#end check_profile_size


def check_num_concepts(found, expected, what, path):
    if found != expected:
        raise RuntimeError(
            f"{what} checkpoint at {path} has {found} concepts but the concept space has "
            f"{expected}. It was trained on a different CS1_Compendium graph.")
    #end if
#end check_num_concepts


def load_gkt_model(args, num_mis, num_sphere, adjacency, device):
    """GKTModel sized from the checkpoint: concept_embed (N, e), h_init (H,),
    f_self.fc1 (mlp, H + e + P)."""
    state = load_checkpoint(args.gkt_model_path, "GKT model", device)
    require_keys(state, ("concept_embed.weight", "h_init", "f_self.fc1.weight"), "GKT")
    num_concepts, embed = state["concept_embed.weight"].shape
    hidden = state["h_init"].shape[0]
    mlp_hidden, f_self_in = state["f_self.fc1.weight"].shape
    profile = check_profile_size(f_self_in - hidden - embed, "GKT", args.no_profile, args.gkt_model_path)
    check_num_concepts(num_concepts, num_mis + num_sphere, "GKT", args.gkt_model_path)

    model = gkt_mod.GKTModel(
        num_concepts, num_mis, adjacency, embed, hidden, mlp_hidden,
        answer_head=args.gkt_answer_head, profile_size=profile)
    load_state_dict_or_explain(model, state, "GKT model", args.gkt_model_path,
                               hint="gkt.py's GKTModel architecture changed since this checkpoint was trained.")
    model.to(device)
    print(f"  gkt   : {args.gkt_model_path} (embed {embed}, hidden {hidden}, mlp {mlp_hidden}, "
          f"profile {profile}, --answer-head {args.gkt_answer_head})", flush=True)
    return model, profile
#end load_gkt_model


def load_dkt_model(args, num_mis, num_sphere, device):
    """DKTPlusModel sized from the checkpoint: lstm.weight_hh_l0 (4H, H),
    out_proj (N, H + P)."""
    state = load_checkpoint(args.dkt_model_path, "DKT+ model", device)
    require_keys(state, ("lstm.weight_hh_l0", "out_proj.weight"), "DKT+")
    hidden = state["lstm.weight_hh_l0"].shape[1]
    num_concepts, out_in = state["out_proj.weight"].shape
    profile = check_profile_size(out_in - hidden, "DKT+", args.no_profile, args.dkt_model_path)
    check_num_concepts(num_concepts, num_mis + num_sphere, "DKT+", args.dkt_model_path)

    model = dkt_mod.DKTPlusModel(
        num_concepts, num_sphere, hidden, answer_head=args.dkt_answer_head, profile_size=profile)
    load_state_dict_or_explain(model, state, "DKT+ model", args.dkt_model_path,
                               hint="dkt_plus.py's DKTPlusModel architecture changed since this checkpoint was trained.")
    model.to(device)
    print(f"  dkt   : {args.dkt_model_path} (hidden {hidden}, profile {profile}, "
          f"--answer-head {args.dkt_answer_head})", flush=True)
    return model, profile
#end load_dkt_model


def load_saint_model(args, num_mis, num_sphere, num_steps, device):
    """SaintPlus sized from the checkpoint: quiz_embedding (num_quizzes + 1,
    d_model), encoder_position (max_seq_len, d_model),
    encoder_layers.0.ffn.fc1 (d_ff, d_model + P). The head count is not
    recoverable from the shapes and comes from --saint-num-heads."""
    state = load_checkpoint(args.saint_model_path, "SAINT+ model", device)
    require_keys(state, ("quiz_embedding.weight", "encoder_position.weight",
                         "encoder_layers.0.ffn.fc1.weight", "output.weight"), "SAINT+")
    num_quizzes, d_model = state["quiz_embedding.weight"].shape
    max_seq_len = state["encoder_position.weight"].shape[0]
    d_ff, ffn_in = state["encoder_layers.0.ffn.fc1.weight"].shape
    profile = check_profile_size(ffn_in - d_model, "SAINT+", args.no_profile, args.saint_model_path)
    num_layers = len({key.split(".")[1] for key in state if key.startswith("encoder_layers.")})
    num_concepts = state["output.weight"].shape[0]
    check_num_concepts(num_concepts, num_mis + num_sphere, "SAINT+", args.saint_model_path)
    if max_seq_len < num_steps:
        raise RuntimeError(
            f"SAINT+ checkpoint's positional table covers {max_seq_len} steps but the data has "
            f"{num_steps}; it was trained on differently generated data.")
    #end if
    if d_model % args.saint_num_heads:
        raise RuntimeError(
            f"--saint-num-heads {args.saint_num_heads} does not divide the checkpoint's d_model {d_model}.")
    #end if

    model = saint_mod.SaintPlus(
        num_concepts, num_quizzes - 1, max_seq_len, d_model=d_model, num_heads=args.saint_num_heads,
        num_layers=num_layers, d_ff=d_ff, answer_head=args.saint_answer_head, profile_size=profile)
    load_state_dict_or_explain(model, state, "SAINT+ model", args.saint_model_path,
                               hint="saint_plus.py's SaintPlus architecture changed since this checkpoint was trained.")
    model.to(device)
    print(f"  saint : {args.saint_model_path} (d_model {d_model}, heads {args.saint_num_heads}, "
          f"layers {num_layers}, d_ff {d_ff}, profile {profile}, --answer-head {args.saint_answer_head})",
          flush=True)
    return model, profile
#end load_saint_model


def answer_paths(args):
    """(head path, base path) as xktsim_answer_train.py writes / reads them:
    the head at its --head's path (with a _no_profile suffix under
    --no-profile); the base at xktsim_train.py's pretrained checkpoint, or,
    for a run with --unfreeze-base/--base-loss, the fine-tuned copy saved next
    to the head as *_base.pt. --scratch picks xktsim_answer_train.py
    --scratch's _scratch checkpoints, whose base is always that saved copy."""
    if args.scratch and args.head == "gnn-gt":
        raise RuntimeError("--scratch has no effect with --head gnn-gt, which has no base model.")
    #end if
    head_path = ANSWER_HEAD_PATHS[args.head]
    if args.no_profile:
        head_path = head_path.replace(".pt", "_no_profile.pt")
    #end if
    if args.scratch:
        head_path = head_path.replace(".pt", "_scratch.pt")
    #end if
    head_path = args.answer_model_path or head_path

    if args.base_model_path:
        base_path = args.base_model_path
    elif args.base_source == "fine-tuned" or args.scratch:
        base_path = head_path.replace(".pt", "_base.pt")
    else:
        base_path = answer_mod.MODEL_PATH_NO_PROFILE if args.no_profile else answer_mod.MODEL_PATH
    #end if/elif/else
    return head_path, base_path
#end answer_paths


def load_answer_model(args, device):
    """xktsim_answer_train.py's wrapper: build_base_model(--model-type) with
    its checkpoint, wrapped by build_wrapper(--head), plus the saved head."""
    head_path, base_path = answer_paths(args)
    quiz_answer_mask = answer_mod.load_pickle("quiz_answer_mask.pkl").bool()

    base_model = None
    if args.head != "gnn-gt":
        # The xKTGNN options (--hidden-size, --no-global, ...) must match
        # xktsim_train.py's; --no-profile drops the profile features.
        model_kwargs = answer_mod.xktgnn_kwargs(args)
        if args.no_profile:
            model_kwargs["no_profile"] = True
        #end if
        base_model = answer_mod.build_base_model(args.model_type, model_kwargs=model_kwargs)
        load_state_dict_or_explain(
            base_model, load_checkpoint(base_path, "Answer model's base model", device),
            "answer model's base model", base_path,
            hint="Check --model-type, --base-source, --no-profile and the xKTGNN options "
                 "(--hidden-size, --no-global, ...) match how it was trained.")
    #end if

    wrapper = answer_mod.build_wrapper(base_model, quiz_answer_mask, args.head, freeze_base=True)
    load_state_dict_or_explain(
        wrapper.scorer, load_checkpoint(head_path, "Answer model's head", device),
        "answer model's head", head_path,
        hint=f"Check that --head {args.head} is the head this checkpoint holds.")
    if args.ood and hasattr(wrapper.scorer, "answer_mask"):
        # The checkpoint restored the training bank into the scorer's buffers.
        ood_mask = load_answer_mask(args)
        wrapper.scorer.answer_mask = ood_mask.to(wrapper.scorer.answer_mask.dtype)
        wrapper.scorer.is_idk = ~ood_mask.bool().any(dim=-1)
    #end if
    wrapper.to(device)

    base_note = "none (gnn-gt reads the true labels)" if base_model is None else f"{base_path} ({args.model_type})"
    print(f"  answer: base {base_note}, head {head_path} (--head {args.head}"
          f"{', --no-profile' if args.no_profile else ''}{', --scratch' if args.scratch else ''})", flush=True)
    return wrapper
#end load_answer_model


# ---------------------------------------------------------------------------

def release_cuda_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    #end if
#end release_cuda_cache


def gkt_family_data(args, profile, device, build_input=gkt_mod.build_interactions):
    """gkt.prepare_data, with --no-profile set to match the checkpoint."""
    data_args = Namespace(train_frac=args.train_frac, valid_frac=args.valid_frac, no_profile=profile == 0)
    data = gkt_mod.prepare_data(data_args, device, build_input=build_input)
    if args.ood:
        # Swap in the --ood bank and the test students' picks under it.
        quiz_answers = load_quiz_answers(args)
        test_start, num_students = split_bounds(quiz_answers.shape[0], args.train_frac, args.valid_frac)
        test_tensors = list(data[6])
        test_tensors[3] = quiz_answers[test_start:num_students]
        data = data[:3] + (load_answer_mask(args).float().to(device),) + data[4:6] + (tuple(test_tensors),)
    #end if
    return data
#end gkt_family_data


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"TESTING WITH CUDA: {torch.cuda.is_available()}", flush=True)

    selected = [name for name in MODEL_NAMES if name in args.models]
    if not selected:
        raise SystemExit(f"--models selected nothing; choose from {MODEL_NAMES}.")
    #end if
    verify_split(args, selected)

    num_mis, num_sphere, adjacency = gkt_mod.load_concept_space()
    shared = load_shared_data(args)
    num_steps, num_test = shared["labels"].shape[:2]
    print(f"{num_test} test students (students {shared['test_start']}..{shared['num_students'] - 1}), "
          f"{num_steps} steps, {num_mis} misconceptions + {num_sphere} spheres", flush=True)

    print("Loading checkpoints:", flush=True)
    raw = OrderedDict()

    if "gkt" in selected:
        model, profile = load_gkt_model(args, num_mis, num_sphere, adjacency, device)
        data = gkt_family_data(args, profile, device)
        raw["gkt"] = collect_gkt_family(model, data[6], data[3], num_mis, args.eval_batch_size, device, shared)
        del model, data
        release_cuda_cache()
    #end if

    if "dkt" in selected:
        model, profile = load_dkt_model(args, num_mis, num_sphere, device)
        data = gkt_family_data(args, profile, device, build_input=dkt_mod.build_inputs)
        raw["dkt"] = collect_gkt_family(model, data[6], data[3], num_mis, args.eval_batch_size, device, shared)
        del model, data
        release_cuda_cache()
    #end if

    if "saint" in selected:
        model, profile = load_saint_model(args, num_mis, num_sphere, num_steps, device)
        data = gkt_family_data(args, profile, device)
        raw["saint"] = collect_gkt_family(model, data[6], data[3], num_mis, args.eval_batch_size, device, shared)
        del model, data
        release_cuda_cache()
    #end if

    if "answer" in selected:
        wrapper = load_answer_model(args, device)
        raw["answer"] = collect_answer_model(args, wrapper, shared, device)
        del wrapper
        release_cuda_cache()
    #end if

    if "prod-gt" in selected:
        raw["prod-gt"] = collect_ground_truth_product(args, shared, device)
        release_cuda_cache()
    #end if

    collected = OrderedDict()
    for name, (concept_logits, scores, native, labels) in raw.items():
        # 'gnn-gt' is fed the true labels, so its concept predictions are
        # trivially perfect and left out of the knowledge-state comparison
        # 'prod-gt' is likewise perfect, but is kept as the ceiling.
        oracle = name == "answer" and args.head == "gnn-gt"
        concepts = None if oracle else concept_instances(concept_logits, labels, shared["test_start"])
        collected[name] = {
            "native": native,
            "concepts": concepts,
            "answers": answer_instances(scores, shared),
        }
    #end for
    if "answer" in collected and collected["answer"]["concepts"] is None:
        print("NOTE --head gnn-gt reads the true labels, so the answer model is left out of the "
              "knowledge-state metrics.", flush=True)
    #end if

    assert_aligned(collected, "concepts", ("student", "step", "concept"), ("label",))
    assert_aligned(collected, "answers", ("student", "step", "question"), ("picked", "correct"))

    report_order = [name for name in MODEL_NAMES if name in collected]
    for name in report_order:
        entry = collected[name]
        concepts = entry["concepts"]
        evaluate_concepts = lambda i: evaluate_predictions(i, args.thresholds)

        def subset_metrics(instances):
            return {
                subset: evaluate_concepts(select(instances, subset_mask(instances, subset, num_mis)))
                for subset in SUBSETS
            }
        #end subset_metrics

        entry["concept_metrics"] = None if concepts is None else subset_metrics(concepts)
        entry["quiz_concept_metrics"] = None if concepts is None else subset_metrics(
            select(concepts, quiz_step_mask(concepts, shared["quiz_ids"], shared["test_start"])))
        entry["answer_metrics"] = evaluate_answers(entry["answers"])
        print_model_metrics(name, entry)
    #end for

    print_summary(collected, report_order, args.thresholds)

    # One plot per reported AUC: the knowledge state's ("full" subset, so
    # every concept instance) and the quiz
    # answers' one-vs-all pick.
    if not args.no_roc:
        roc_path = args.roc_path or os.path.join(
            "plots", f"xktsim_test_roc{'_cs1c' if args.cs1c else ''}{'_ood' if args.ood else ''}.png")
        concept_models = [name for name in report_order if collected[name]["concepts"] is not None]
        if concept_models:
            plot_roc_curves(
                [(name, collected[name]["concepts"]["logit"], collected[name]["concepts"]["label"],
                  collected[name]["concept_metrics"]["full"]["auc"]) for name in concept_models],
                suffixed(roc_path, "_knowledge"), "xktsim test: knowledge-state ROC")
        #end if
        plot_roc_curves(
            [(name, *pick_scores(collected[name]["answers"]), collected[name]["answer_metrics"]["auc"])
             for name in report_order],
            suffixed(roc_path, "_answers"), "xktsim test: one-vs-all quiz-answer pick ROC")
    #end if

    if not args.no_diagnostics:
        context = build_context(shared["labels"], shared["test_start"])
        num_answers = load_answer_mask(args).shape[2] - 1
        for name in report_order:
            if collected[name]["concepts"] is not None:
                print_concept_diagnostics(name, collected[name]["concepts"], context, num_mis,
                                          args.diagnostic_threshold)
            #end if
            print_answer_diagnostics(name, collected[name]["answers"], num_answers)
        #end for

        concept_models = [name for name in report_order if collected[name]["concepts"] is not None]
        if len(concept_models) > 1:
            def concept_wrong(instances):
                return wrong_at(instances, args.diagnostic_threshold)
            #end concept_wrong
            title = f"knowledge state (threshold {args.diagnostic_threshold})"
            print_agreement(
                f"Cross-model error agreement: {title}",
                cross_model_agreement(OrderedDict(
                    (name, concept_wrong(collected[name]["concepts"])) for name in concept_models)))
        #end if
        if len(report_order) > 1:
            print_agreement(
                "Cross-model error agreement: quiz-answer picks",
                cross_model_agreement(OrderedDict(
                    (name, ~collected[name]["answers"]["pick_hit"]) for name in report_order)))
        #end if
    #end if

    if args.dump_dir:
        os.makedirs(args.dump_dir, exist_ok=True)
        for name in report_order:
            path = os.path.join(args.dump_dir, f"xktsim_test_{name}.pt")
            torch.save({"concepts": collected[name]["concepts"], "answers": collected[name]["answers"]}, path)
            print(f"Wrote per-instance predictions for '{name}' to {path}", flush=True)
        #end for
    #end if
#end main


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate xktsim_answer_train.py's answer model, gkt.py's GKT model, dkt_plus.py's "
                    "DKT+ model and saint_plus.py's SAINT+ model on one shared xktsim test split.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES),
                        help="Which models to evaluate.")
    parser.add_argument("--train-frac", type=float, default=gkt_mod.TRAIN_FRAC,
                        help="Must match the GKT/DKT+/SAINT+ runs' --train-frac (and "
                             "xktsim_answer_train.py's fixed TRAIN_FRAC if the answer model is selected).")
    parser.add_argument("--valid-frac", type=float, default=gkt_mod.VALID_FRAC,
                        help="As --train-frac, for the validation fraction.")
    parser.add_argument("--eval-batch-size", type=int, default=gkt_mod.BATCH_SIZE)
    parser.add_argument("--thresholds", type=float, nargs="+", default=list(THRESHOLDS),
                        help="Decision thresholds at which accuracy/precision/recall/F1 are reported.")
    parser.add_argument("--diagnostic-threshold", type=float, default=0.5,
                        help="Threshold defining a misclassified concept in the diagnostics.")
    parser.add_argument("--no-diagnostics", action="store_true",
                        help="Skip the diagnostics and print metrics only.")
    add_cs1c_arg(parser)
    parser.add_argument(
        "--no-profile", action="store_true",
        help="Test the no-profile version of every model: the _no_profile checkpoints the training "
             "scripts save under their --no-profile, with the profile features removed from the answer "
             "model's base input. Each GKT/DKT+/SAINT+ checkpoint's profile width is checked against it.")
    parser.add_argument(
        "--ood", action="store_true",
        help="Score the test students' quizzes on generate_xktsim.py's out-of-distribution bank "
             "(quiz_answer_mask_ood.pkl: unseen questions, same rules) and their picks under it, "
             "instead of the bank the models were trained on. Knowledge-state results are unchanged.")
    parser.add_argument("--dump-dir", default=None,
                        help="If set, write each model's per-instance concept and answer predictions "
                             "there as a .pt for further analysis.")
    parser.add_argument("--roc-path", default=None,
                        help="Base path of the plots of every model's ROC curves on one set of axes (format "
                             "from the extension): _knowledge (knowledge state, full concept set) and _answers (one-vs-all quiz-answer pick) are inserted before the "
                             "extension. Default: plots/xktsim_test_roc.png (with _cs1c under --cs1c and "
                             "_ood under --ood inserted before .png).")
    parser.add_argument("--no-roc", action="store_true", help="Skip the ROC plots.")

    answer = parser.add_argument_group(
        "answer model (xktsim_answer_train.py)",
        "These must match how the checkpoint was trained.")
    answer.add_argument("--model-type", choices=answer_mod.MODEL_TYPES, default="xKTGNN",
                        help="Base model architecture (xktsim_train.py's model_type).")
    answer.add_argument("--head", choices=answer_mod.HEADS, default="scorer")
    answer.add_argument(
        "--base-source", choices=["pretrained", "fine-tuned"], default="pretrained",
        help="'pretrained': xktsim_train.py's checkpoint (the head was trained on a frozen base). "
             "'fine-tuned': the *_base.pt xktsim_answer_train.py saves under --unfreeze-base/--base-loss. "
             "Ignored with --scratch, whose base is always 'fine-tuned'.")
    answer.add_argument(
        "--scratch", action="store_true",
        help="The answer model was trained with xktsim_answer_train.py --scratch: loads its _scratch head "
             "and the *_scratch_base.pt base saved next to it.")
    answer.add_argument("--answer-model-path", default=None,
                        help="Head state_dict. Default: --head's path in xktsim_answer_train.py.")
    answer.add_argument("--base-model-path", default=None,
                        help="Base model state_dict. Default: chosen by --base-source.")
    # The answer model's base xKTGNNModel options; pass the ones xktsim_train.py was run with.
    answer_mod.add_xktgnn_args(parser)

    gkt_group = parser.add_argument_group("GKT model (gkt.py)")
    gkt_group.add_argument("--gkt-model-path", default=None,
                           help="Default: gkt.py's MODEL_PATH, or its _no_profile variant under --no-profile.")
    gkt_group.add_argument("--gkt-answer-head", choices=["product", "softmin"], default="product",
                           help="gkt.py's --answer-head. Changes no tensor shape, so must match training.")

    dkt_group = parser.add_argument_group("DKT+ model (dkt_plus.py)")
    dkt_group.add_argument("--dkt-model-path", default=None,
                           help="Default: dkt_plus.py's MODEL_PATH, or its _no_profile variant under --no-profile.")
    dkt_group.add_argument("--dkt-answer-head", choices=["product", "softmin"], default="product",
                           help="dkt_plus.py's --answer-head. Must match training.")

    saint_group = parser.add_argument_group("SAINT+ model (saint_plus.py)")
    saint_group.add_argument("--saint-model-path", default=None,
                             help="Default: saint_plus.py's MODEL_PATH, or its _no_profile variant under --no-profile.")
    saint_group.add_argument("--saint-answer-head", choices=["product", "softmin"], default="product",
                             help="saint_plus.py's --answer-head. Must match training.")
    saint_group.add_argument(
        "--saint-num-heads", type=int, default=saint_mod.NUM_HEADS,
        help="Attention head count. Cannot be inferred from the checkpoint, so must match "
             "saint_plus.py's --num-heads; a wrong value loads silently.")

    prod_gt_group = parser.add_argument_group("prod-gt (summed ground-truth labels)")
    prod_gt_group.add_argument(
        "--prod-gt-idk-bias", type=float, default=0.5,
        help="The fixed \"I don't know\" score. Real answers score their concept count (>= 1) if all "
             "their concepts are known and 0 otherwise, so any value in (0, 1) reproduces the "
             "simulator's eligibility rule exactly (at 0 it ties with the ineligible answers, and "
             "argmax picks the first real one).")

    args = parser.parse_args()
    # The training scripts' save paths for this --no-profile setting.
    args.gkt_model_path = args.gkt_model_path or gkt_mod.profile_model_path(gkt_mod.MODEL_PATH, args.no_profile)
    args.dkt_model_path = args.dkt_model_path or gkt_mod.profile_model_path(dkt_mod.MODEL_PATH, args.no_profile)
    args.saint_model_path = args.saint_model_path or gkt_mod.profile_model_path(saint_mod.MODEL_PATH, args.no_profile)
    return args
#end parse_args


if __name__ == "__main__":
    main()
#end if
