"""Evaluate the four EdNet knowledge-tracing models on one shared test set.

The EdNet counterpart of xktsim/xktsim_test.py. Loads and tests, side by
side:
  - the answer model of ednet_answer_train.py (a QuizRankingWrapper: a
    xKTGNN base model plus its softmin answer head, trained together),
  - the GKT model of gkt.py (GKTModel),
  - the DKT+ model of dkt_plus.py (DKTPlusModel),
  - the SAINT+ model of saint_plus.py (SaintPlus).

EdNet has no ground-truth knowledge state, so unlike xktsim_test.py there is
no knowledge-state task and no "prod-gt" oracle: the only task is
the quiz answers. At every submitted bundle, each answered question's two
answer scores (CORRECT_SLOT, INCORRECT_SLOT; from gkt.answer_scores for
GKT/DKT+/SAINT+, from the answer model's own head) are compared with whether
the student answered it correctly. Reported as pick accuracy (top score ==
the student's slot), the pick cross-entropy under a softmax over the scores,
the one-vs-all pick AUC (every slot of every answered question is an
instance, positive iff it is the student's slot, scored by its softmax
log-probability), and the probability that softmax gives the correct slot
against whether the student was correct (BCE and thresholded metrics). With
two slots, the last is the same prediction as the first, seen as a
probability.

WHY THE SPLITS ARE THE SAME
---------------------------
Every model reads gkt.prepare_data's split of the same students.pkl (already
shuffled by preprocess_ednet.py), cut contiguously at TRAIN_FRAC /
VALID_FRAC. The answer model's split comes from ednet_answer_train's fixed
constants, which verify_split checks against --train-frac/--valid-frac.

WHY THE PREDICTIONS ARE COMPARABLE
----------------------------------
All four models score step t's answers from steps 0..t-1 only (GKT/DKT+ from
their state before step t, SAINT+ through its shifted decoder input, the
xKTGNN base model through its explicit t-1 shift), and every one is scored
on the same (student, step, question) instances -- those preprocess_ednet.py
recorded an answer for. Padding never adds instances (its answers are -1).
assert_aligned re-checks this at runtime.

The answer model's head is trained with a BPR ranking loss, so its scores are
only meaningful up to order; the softmax-based numbers (pick cross-entropy,
P(correct)) are therefore a less natural fit for it than for the other three,
whose scores are trained under exactly that softmax. Pick accuracy is
order-only and compares fairly; the pick AUC ranks slots across questions, so
it is invariant to shifting one question's scores but not to rescaling them.

Precision/recall/F1 are for the *minority* gold class -- whichever of
"answered correctly"/"answered wrongly" is rarer among the scored instances
-- and the report names which one that was.

--min-steps (cold start vs. warm start)
---------------------------------------
Splits the scored answer instances by how much of the student's history
precedes them, as junyi_test.py's --min-steps does. A step is one submitted
bundle, so an answer at (0-based) step t has t earlier bundles behind it; it
is "cold start" when t < --min-steps and "warm start" when t >= --min-steps.
Every answered question of a bundle falls on the same side. Pick accuracy,
pick AUC, the correct-answer rate and the thresholded accuracies are then
reported for the full trace, cold start and warm start on the same aligned
instances; the two subsets always partition the full set. Unrelated to the
training scripts' --min-steps, which drops short training students: the test
split here is never filtered.

ARCHITECTURE
------------
GKT/DKT+/SAINT+ sizes (and SAINT+'s elapsed/lag embedding modes) are read off
each checkpoint's tensor shapes. The answer model's xKTGNN options
(--hidden-size, --no-global, ... from ednet_model.add_xktgnn_args) can't be
inferred and must repeat the ones ednet_answer_train.py was run with, as must
SAINT+'s head count.
"""

import argparse
import copy
import os
from argparse import Namespace
from collections import OrderedDict

import torch
import torch.nn.functional as F

torch.set_float32_matmul_precision('high')

from . import gkt as gkt_mod
from . import dkt_plus as dkt_mod
from . import saint_plus as saint_mod
from . import ednet_answer_train as answer_mod
from ..roc_plot import plot_roc_curves, suffixed


MODEL_NAMES = ("answer", "gkt", "dkt", "saint")

# Decision thresholds on P(correct) at which accuracy/precision/recall/F1 are
# reported.
THRESHOLDS = (0.25, 0.5, 0.75)

# Default students per evaluation batch. Larger than the training scripts'
# BATCH_SIZE: the step-by-step models (GKT, the answer model) cost about the
# same per step whatever the batch size, and evaluation results don't depend
# on it (BatchNorm uses running statistics, every model is causal).
EVAL_BATCH_SIZE = 64

# How many bundles/students to list in the per-group breakdowns.
TOP_K = 10

# Bound on the P(correct answer) logit, which is +-inf when the softmax puts
# all (or none) of its mass on the correct answer.
MAX_LOGIT = 50.0


# ---------------------------------------------------------------------------
# Data and split
# ---------------------------------------------------------------------------

def verify_split(args, selected):
    """The answer model's split comes from ednet_answer_train's own
    TRAIN_FRAC/VALID_FRAC constants rather than from flags, so a different
    --train-frac/--valid-frac here would test it on different students than
    the other three. Raises rather than warns: every number below is a
    cross-model comparison. Under --ood every model reads
    preprocess_ednet_ood.py's split, so there is nothing to check."""
    if not args.ood and "answer" in selected and (args.train_frac, args.valid_frac) != \
            (answer_mod.TRAIN_FRAC, answer_mod.VALID_FRAC):
        raise RuntimeError(
            f"--train-frac/--valid-frac ({args.train_frac}, {args.valid_frac}) differ from "
            f"ednet_answer_train.py's fixed ({answer_mod.TRAIN_FRAC}, {answer_mod.VALID_FRAC}), "
            "so the answer model would be tested on different students."
        )
    #end if
#end verify_split


def test_data(args, device):
    """gkt.prepare_data with this script's split, building only the test
    StudentSet. Returns (num_tags, adjacency, answer_mask, test_set). Built
    once and shared by every model: only build_input (applied per batch on
    the device, see with_input) differs between them."""
    data_args = Namespace(train_frac=args.train_frac, valid_frac=args.valid_frac, ood=args.ood,
                          num_students=args.num_students, max_steps=args.max_steps)
    num_tags, adjacency, answer_mask, _, _, test_set = gkt_mod.prepare_data(data_args, device, test_only=True)
    return num_tags, adjacency, answer_mask, test_set
#end test_data


def with_input(test_set, build_input):
    """A view of test_set (same students and features) whose batches carry
    build_input's encoding -- e.g. dkt_plus.build_inputs."""
    view = copy.copy(test_set)
    view.build_input = build_input
    return view
#end with_input


def unseen_step_instances(instances, unseen_steps):
    """The answer instances at steps preprocess_ednet_ood.py marked as
    answering a question with a tag no train/valid student is quizzed on.
    unseen_steps: ood_split.pkl's, one (T,) bool per students_ood.pkl
    student, so indexed by the instances' global student index."""
    padded = torch.nn.utils.rnn.pad_sequence(unseen_steps, batch_first=True)
    mask = padded[instances["student"], instances["step"]]
    return {field: instances[field][mask] for field in ANSWER_FIELDS}
#end unseen_step_instances


def cold_warm_instances(instances, min_steps):
    """Splits instances into (cold start, warm start): those whose step has
    fewer than min_steps earlier steps (step < min_steps), and the rest. See
    --min-steps in the module docstring."""
    cold = instances["step"] < min_steps
    return ({field: instances[field][cold] for field in ANSWER_FIELDS},
            {field: instances[field][~cold] for field in ANSWER_FIELDS})
#end cold_warm_instances


# ---------------------------------------------------------------------------
# Instance bookkeeping
# ---------------------------------------------------------------------------
#
# Answer instances: one per (student, step, answered question).
#   logit    -- logit of the softmax probability of the correct slot
#   label    -- 1 if the student answered correctly
#   pick_hit -- whether the top-scoring slot is the student's
#   pick_nll -- -log softmax probability of the student's slot
#   slot_log_p -- (2,) log softmax probability of every slot, for the
#                 one-vs-all pick AUC
#   pred_pick, picked, question, quiz, step, student

ANSWER_FIELDS = ("logit", "label", "pick_hit", "pick_nll", "slot_log_p", "pred_pick", "picked",
                 "question", "quiz", "step", "student")


def answer_instances(scores, quiz_ids, quiz_answers, students):
    """(T, B, Q, 2) answer scores, (T, B) quiz_ids and (T, B, Q) answers of
    one batch, whose students have the (B,) global indices students -> flat
    answer instances in (student, step, question) order."""
    valid = (quiz_answers != -1).permute(1, 0, 2)  # (B, T, Q): student-major order
    b, t, q = valid.nonzero(as_tuple=True)
    scores = scores.float()[t, b, q]  # (M, 2)
    picked = quiz_answers[t, b, q]

    log_p = F.log_softmax(scores, dim=-1)
    log_correct = log_p[:, gkt_mod.CORRECT_SLOT]
    others = log_p.clone()
    others[:, gkt_mod.CORRECT_SLOT] = float("-inf")
    logit = (log_correct - torch.logsumexp(others, dim=-1)).clamp(-MAX_LOGIT, MAX_LOGIT)
    pred_pick = scores.argmax(dim=-1)

    return {
        "logit": logit,
        "label": (picked == gkt_mod.CORRECT_SLOT).float(),
        "pick_hit": pred_pick == picked,
        "pick_nll": -log_p.gather(-1, picked.unsqueeze(-1)).squeeze(-1),
        "slot_log_p": log_p,
        "pred_pick": pred_pick,
        "picked": picked,
        "question": q,
        "quiz": quiz_ids[t, b],
        "step": t,
        "student": students[b],
    }
#end answer_instances


def cat_instances(parts):
    return {field: torch.cat([part[field] for part in parts]) for field in ANSWER_FIELDS}
#end cat_instances


class InstanceCollector:
    """The on_batch of gkt.evaluate_in_batches / ednet_answer_train.evaluate:
    keeps every batch's answer instances, so the evaluation pass that
    computes the native losses also yields them and no model runs twice."""

    def __init__(self, test_set):
        self.indices = test_set.indices
        self.parts = []
    #end __init__

    def __call__(self, rows, scores, quiz_ids, quiz_answers):
        # Keyed by dataset row for now; instances() maps rows to students.
        self.parts.append(answer_instances(scores.cpu(), quiz_ids.cpu(), quiz_answers.cpu(), rows))
    #end __call__

    def instances(self):
        """All instances in (student, step, question) order -- the test
        split's own, as if batched in row order. The batches come longest
        trace first; every metric is order-free, but --dump-dir's files and
        the diagnostics' tie-breaks keep the split's order this way."""
        if not self.parts:
            raise RuntimeError("The test split has no answered question.")
        #end if
        instances = cat_instances(self.parts)
        order = torch.arange(instances["student"].numel())
        for key in ("question", "step", "student"):  # least significant first, stable
            order = order[instances[key][order].argsort(stable=True)]
        #end for
        instances = {field: instances[field][order] for field in ANSWER_FIELDS}
        instances["student"] = self.indices[instances["student"]]
        return instances
    #end instances
#end InstanceCollector


def assert_aligned(collected, keys, label_fields):
    """Checks every collected model scored the same answer instances -- same
    count, same keys, same labels. Always true by construction (see the
    module docstring), so a failure means a loader or the data changed
    underneath this script."""
    names = list(collected)
    if len(names) < 2:
        return
    #end if
    reference = collected[names[0]]["answers"]
    for name in names[1:]:
        other = collected[name]["answers"]
        for field in keys + label_fields:
            if not torch.equal(other[field], reference[field]):
                raise RuntimeError(
                    f"Model '{name}' and '{names[0]}' disagree on the answer instances' "
                    f"'{field}' -- they are not being scored on the same answers.")
            #end if
        #end for
    #end for
#end assert_aligned


# ---------------------------------------------------------------------------
# Per-model collectors
# ---------------------------------------------------------------------------

def collect_gkt_family(model, test_set, answer_mask, batch_size, device):
    """Runs a GKT/DKT+/SAINT+ model over gkt.prepare_data's test split. The
    native losses are gkt.evaluate_in_batches' own, so they are exactly the
    "Test loss" line fit_and_test prints; the same pass keeps every batch's
    answer instances (InstanceCollector)."""
    collector = InstanceCollector(test_set)
    loss, answer_acc = gkt_mod.evaluate_in_batches(model, test_set, answer_mask, batch_size, device,
                                                   on_batch=collector)
    native = OrderedDict([
        ("answer CE (gkt.loss_func)", loss),
        ("answer acc", answer_acc),
    ])
    return collector.instances(), native
#end collect_gkt_family


def collect_answer_model(wrapper, test_set, adjacency, batch_size, device):
    """Runs ednet_answer_train.py's wrapper over the test split, with the
    same RGCN graph and loss as that script's evaluate()."""
    edge_index, edge_type = answer_mod.build_graph([adjacency])
    edge_index = edge_index.to(device)
    edge_type = edge_type.to(device)

    collector = InstanceCollector(test_set)
    bpr, answer_acc = answer_mod.evaluate(wrapper, test_set, edge_index, edge_type, batch_size, device,
                                          on_batch=collector)
    native = OrderedDict([
        ("BPR (ednet_answer_train)", bpr),
        ("answer acc", answer_acc),
    ])
    return collector.instances(), native
#end collect_answer_model


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_auc(scores, labels):
    """Mann-Whitney AUC with tied scores sharing their average rank -- the
    same computation as xktsim_test.compute_auc."""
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
    """Accuracy and minority-class precision/recall/F1 at one threshold, plus
    the raw confusion counts. The minority class is whichever gold class is
    rarer ("f1_class" names it; ties keep "correct"), while the raw counts
    stay positive-class ("answered correctly"). Undefined ratios come back
    as nan."""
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


def pick_scores(instances):
    """The one-vs-all pick instances: every slot of every answered question,
    flat, scored by its softmax log-probability and labelled 1 iff it is the
    student's slot."""
    slot_log_p = instances["slot_log_p"]
    is_pick = F.one_hot(instances["picked"], num_classes=slot_log_p.shape[-1])
    return slot_log_p.reshape(-1), is_pick.reshape(-1).float()
#end pick_scores


def pick_auc(instances):
    """One-vs-all AUC of the pick (pick_scores). A slot ranked above the
    threshold is a TP if it is the student's answer and a FP if it is the
    other one."""
    return compute_auc(*pick_scores(instances))
#end pick_auc


def evaluate_answers(instances, thresholds=THRESHOLDS):
    """Pick accuracy / pick cross-entropy / one-vs-all pick AUC, plus BCE /
    per-threshold metrics of the P(correct) logits against whether the
    student was correct."""
    logit = instances["logit"]
    label = instances["label"]
    prob = torch.sigmoid(logit)
    n = label.numel()
    return {
        "n": int(n),
        "positive_rate": float(label.mean()) if n else float("nan"),
        "bce": float(F.binary_cross_entropy_with_logits(logit, label)) if n else float("nan"),
        "auc": pick_auc(instances) if n else float("nan"),
        "thresholds": [threshold_metrics(prob, label, t) for t in thresholds],
        "pick_acc": float(instances["pick_hit"].float().mean()) if n else float("nan"),
        "pick_ce": float(instances["pick_nll"].mean()) if n else float("nan"),
    }
#end evaluate_answers


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def group_error_rates(wrong, group, top_k=TOP_K):
    """Per-group error counts and rates: (worst_by_count, spread). Errors
    concentrated in a few groups point at something identifiable; errors
    spread evenly at the base rate mean the model is at the task's noise
    floor."""
    wrong = wrong.float()
    uniques, inverse = torch.unique(group, return_inverse=True)
    counts = torch.zeros(uniques.numel()).scatter_add_(0, inverse, torch.ones_like(wrong))
    errors = torch.zeros(uniques.numel()).scatter_add_(0, inverse, wrong)
    rates = errors / counts.clamp(min=1)

    overall = float(wrong.mean()) if wrong.numel() else float("nan")
    weighted_var = float(((rates - overall) ** 2 * counts).sum() / counts.sum()) if counts.sum() else float("nan")

    rows_by_count = []
    for i in torch.argsort(errors, descending=True)[:top_k].tolist():
        rows_by_count.append({
            "group": int(uniques[i]), "n": int(counts[i]),
            "errors": int(errors[i]), "error_rate": float(rates[i]),
        })
    #end for

    return rows_by_count, {
        "num_groups": int(uniques.numel()),
        "overall_error_rate": overall,
        "weighted_std": weighted_var ** 0.5 if weighted_var == weighted_var else float("nan"),
    }
#end group_error_rates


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
    if metrics["thresholds"]:
        print(f"{indent}F1/precision/recall class: {metrics['thresholds'][0]['f1_class']} (minority)")
    #end if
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
    print("")
    print_answer_metrics(entry["answer_metrics"])
#end print_model_metrics


def print_answer_metrics(metrics):
    print(f"  quiz answers ({metrics['n']} questions answered, "
          f"{fmt(metrics['positive_rate']).strip()} of them correctly)")
    print(f"    pick accuracy: {fmt(metrics['pick_acc'])}   pick CE (softmax over scores): "
          f"{fmt(metrics['pick_ce'])}   pick AUC (one-vs-all): {fmt(metrics['auc'])}")
    print(f"    P(correct): BCE {fmt(metrics['bce'])}")
    print_threshold_table(metrics, indent="    ")
    print("", flush=True)
#end print_answer_metrics


def print_summary(collected, report_order, key="answer_metrics", title="Summary: quiz answers"):
    print_header(title)
    print(f"  {'model':<7}{'n':>9}{'pick acc':>10}{'pick CE':>10}{'pick AUC':>10}{'P(correct) BCE':>16}")
    for name in report_order:
        metrics = collected[name][key]
        print(f"  {name:<7}{metrics['n']:>9d}{fmt(metrics['pick_acc'], width=10)}"
              f"{fmt(metrics['pick_ce'], width=10)}{fmt(metrics['auc'], width=10)}{fmt(metrics['bce'], width=16)}")
    #end for
    print("", flush=True)
#end print_summary


COLD_WARM_TASKS = (("full trace", "answer_metrics"), ("cold start", "cold_metrics"),
                   ("warm start", "warm_metrics"))


def print_cold_warm(collected, report_order, thresholds, min_steps):
    """One accuracy/AUC table over the three --min-steps tasks: full trace,
    cold start (step < min_steps) and warm start (step >= min_steps).
    'correct' is the share of those answers the student got right, the
    accuracy of always predicting "correct"."""
    print_header(f"Accuracy / AUC by task (cold start = step < {min_steps}, warm start = step >= {min_steps})")
    header = f"  {'model':<7}{'task':<12}{'n':>10}{'share':>8}{'correct':>9}{'pick acc':>10}{'pick AUC':>10}"
    for t in thresholds:
        header += f"{'acc@' + format(t, '.2f'):>11}"
    #end for
    print(header)
    for name in report_order:
        total = collected[name]["answer_metrics"]["n"]
        for task, key in COLD_WARM_TASKS:
            metrics = collected[name][key]
            share = metrics["n"] / total if total else float("nan")
            line = (f"  {name:<7}{task:<12}{metrics['n']:>10d}{fmt(share)}{fmt(metrics['positive_rate'], width=9)}"
                    f"{fmt(metrics['pick_acc'], width=10)}{fmt(metrics['auc'], width=10)}")
            for row in metrics["thresholds"]:
                line += fmt(row["acc"], width=11)
            #end for
            print(line)
        #end for
    #end for
    print("", flush=True)
#end print_cold_warm


def print_answer_diagnostics(name, instances):
    print_header(f"{name}: quiz-answer diagnostics")
    wrong = ~instances["pick_hit"]

    print("  Pick accuracy by whether the student was correct")
    for label, mask in (("correct", instances["picked"] == gkt_mod.CORRECT_SLOT),
                        ("incorrect", instances["picked"] == gkt_mod.INCORRECT_SLOT)):
        count = int(mask.sum())
        acc = float((~wrong[mask]).float().mean()) if count else float("nan")
        print(f"    student {label:<12}{count:>8d}   pick acc {fmt(acc)}")
    #end for
    n = instances["picked"].numel()
    incorrect = gkt_mod.INCORRECT_SLOT
    print(f"    predicted incorrect rate {fmt(float((instances['pred_pick'] == incorrect).float().mean()) if n else float('nan'))}"
          f"   vs actual {fmt(float((instances['picked'] == incorrect).float().mean()) if n else float('nan'))}")

    for label, key in (("bundle", "quiz"), ("student", "student")):
        by_count, spread = group_error_rates(wrong, instances[key])
        print("")
        print(f"  Per-{label} pick errors ({spread['num_groups']} {label}s; support-weighted std of "
              f"error rate {fmt(spread['weighted_std'])} vs overall {fmt(spread['overall_error_rate'])})")
        print("    largest absolute error counts:")
        for row in by_count:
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


def check_num_concepts(found, expected, what, path):
    if found != expected:
        raise RuntimeError(
            f"{what} checkpoint at {path} has {found} tags but preprocess_ednet.py's tag index has "
            f"{expected}. It was trained on different contents data.")
    #end if
#end check_num_concepts


def resolve_dim(override, inferred, default, label, notes):
    """Picks a layer size: an explicit CLI override wins, else the value
    inferred from the checkpoint. Records a note whenever the checkpoint
    disagrees with the module's current constant, since that means the source
    has drifted since the checkpoint was trained -- as junyi_test.resolve_dim."""
    if override is not None:
        if override != inferred:
            notes.append(
                f"{label}: using {override} from the command line, but the checkpoint's "
                f"tensors say {inferred} -- this will fail to load unless you meant it")
        #end if
        return override
    #end if
    if default is not None and inferred != default:
        notes.append(
            f"{label}: checkpoint was trained with {inferred}, current source default is "
            f"{default}; using {inferred}")
    #end if
    return inferred
#end resolve_dim


def load_gkt_model(args, num_tags, adjacency, device):
    """GKTModel sized from the checkpoint: concept_embed (N, e), h_init (H,),
    f_self.fc1 (mlp, H + e)."""
    state = load_checkpoint(args.gkt_model_path, "GKT model", device)
    require_keys(state, ("concept_embed.weight", "h_init", "f_self.fc1.weight"), "GKT")
    num_concepts, embed = state["concept_embed.weight"].shape
    hidden = state["h_init"].shape[0]
    mlp_hidden = state["f_self.fc1.weight"].shape[0]
    check_num_concepts(num_concepts, num_tags, "GKT", args.gkt_model_path)

    model = gkt_mod.GKTModel(num_concepts, adjacency, embed, hidden, mlp_hidden)
    load_state_dict_or_explain(model, state, "GKT model", args.gkt_model_path,
                               hint="gkt.py's GKTModel architecture changed since this checkpoint was trained.")
    model.to(device)
    print(f"  gkt   : {args.gkt_model_path} (embed {embed}, hidden {hidden}, mlp {mlp_hidden})", flush=True)
    return model
#end load_gkt_model


def load_dkt_model(args, num_tags, device):
    """DKTPlusModel sized from the checkpoint: lstm.weight_hh_l0 (4H, H),
    out_proj (N, H)."""
    state = load_checkpoint(args.dkt_model_path, "DKT+ model", device)
    require_keys(state, ("lstm.weight_hh_l0", "out_proj.weight"), "DKT+")
    hidden = state["lstm.weight_hh_l0"].shape[1]
    num_concepts = state["out_proj.weight"].shape[0]
    check_num_concepts(num_concepts, num_tags, "DKT+", args.dkt_model_path)

    model = dkt_mod.DKTPlusModel(num_concepts, hidden)
    load_state_dict_or_explain(model, state, "DKT+ model", args.dkt_model_path,
                               hint="dkt_plus.py's DKTPlusModel architecture changed since this checkpoint was trained.")
    model.to(device)
    print(f"  dkt   : {args.dkt_model_path} (hidden {hidden})", flush=True)
    return model
#end load_dkt_model


def load_saint_model(args, num_tags, num_steps, device):
    """SaintPlus sized from the checkpoint: quiz_embedding (num_quizzes + 1,
    d_model), encoder_position (max_seq_len, d_model),
    encoder_layers.0.ffn.fc1 (d_ff, d_model); each temporal embedding is
    categorical iff it has an embedding table. The head count is not
    recoverable from the shapes and comes from --saint-num-heads.
    --saint-d-model/--saint-d-ff/--saint-num-layers/--saint-window override
    the inferred sizes (resolve_dim), for a checkpoint whose shapes are
    ambiguous."""
    state = load_checkpoint(args.saint_model_path, "SAINT+ model", device)
    require_keys(state, ("quiz_embedding.weight", "encoder_position.weight",
                         "encoder_layers.0.ffn.fc1.weight", "output.weight"), "SAINT+")
    num_quizzes, d_model = state["quiz_embedding.weight"].shape
    max_seq_len = state["encoder_position.weight"].shape[0]
    d_ff = state["encoder_layers.0.ffn.fc1.weight"].shape[0]
    num_layers = len({key.split(".")[1] for key in state if key.startswith("encoder_layers.")})
    num_concepts = state["output.weight"].shape[0]
    elapsed_mode = "categorical" if "elapsed_embedding.embedding.weight" in state else "continuous"
    lag_mode = "categorical" if "lag_embedding.embedding.weight" in state else "continuous"
    check_num_concepts(num_concepts, num_tags, "SAINT+", args.saint_model_path)

    notes = []
    d_model = resolve_dim(args.saint_d_model, int(d_model), saint_mod.D_MODEL, "SAINT+ d_model", notes)
    d_ff = resolve_dim(args.saint_d_ff, int(d_ff), saint_mod.D_FF, "SAINT+ feed-forward width", notes)
    num_layers = resolve_dim(args.saint_num_layers, num_layers, saint_mod.NUM_LAYERS, "SAINT+ layer count", notes)
    # saint_plus.py sizes its positional table from the data, so there is no source default to compare to.
    max_seq_len = resolve_dim(args.saint_window, int(max_seq_len), None, "SAINT+ attention window", notes)
    if max_seq_len < num_steps:
        raise RuntimeError(
            f"SAINT+ checkpoint's positional table covers {max_seq_len} steps but the test split's longest "
            f"trace has {num_steps}; it was trained on differently preprocessed data.")
    #end if
    if d_model % args.saint_num_heads:
        raise RuntimeError(
            f"--saint-num-heads {args.saint_num_heads} does not divide the checkpoint's d_model {d_model}.")
    #end if

    model = saint_mod.SaintPlus(
        num_concepts, num_quizzes - 1, gkt_mod.load_pickle("bundle_part.pkl"), max_seq_len, d_model=d_model,
        num_heads=args.saint_num_heads, num_layers=num_layers, d_ff=d_ff, dropout=args.saint_dropout,
        elapsed_mode=elapsed_mode, lag_mode=lag_mode)
    load_state_dict_or_explain(model, state, "SAINT+ model", args.saint_model_path,
                               hint="saint_plus.py's SaintPlus architecture changed since this checkpoint was trained.")
    model.to(device)
    print(f"  saint : {args.saint_model_path} (d_model {d_model}, heads {args.saint_num_heads}, "
          f"layers {num_layers}, d_ff {d_ff}, window {max_seq_len}, elapsed {elapsed_mode}, lag {lag_mode}, "
          f"dropout {args.saint_dropout})", flush=True)
    for note in notes:
        print(f"          NOTE {note}", flush=True)
    #end for
    return model
#end load_saint_model


def load_answer_model(args, num_tags, answer_mask, device):
    """ednet_answer_train.py's wrapper: build_base_model(--model-type) wrapped
    by build_wrapper(--head), loaded from the one state_dict that script
    saves for both."""
    path = args.answer_model_path or answer_mod.answer_model_path(args.gnn_out, args.ood)
    # The xKTGNN options (--hidden-size, --no-global, ...) must match
    # ednet_answer_train.py's.
    base_model = answer_mod.build_base_model(args.model_type, num_tags, model_kwargs=answer_mod.xktgnn_kwargs(args))
    wrapper = answer_mod.build_wrapper(base_model, answer_mask, args.head)
    load_state_dict_or_explain(
        wrapper, load_checkpoint(path, "Answer model", device), "answer model", path,
        hint="Check --model-type, --head and the xKTGNN options (--hidden-size, --no-global, ...) match "
             "how it was trained.")
    wrapper.to(device)
    print(f"  answer: {path} ({args.model_type}, --head {args.head})", flush=True)
    return wrapper
#end load_answer_model


# ---------------------------------------------------------------------------

def release_cuda_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    #end if
#end release_cuda_cache


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"TESTING WITH CUDA: {torch.cuda.is_available()}", flush=True)

    selected = [name for name in MODEL_NAMES if name in args.models]
    if not selected:
        raise SystemExit(f"--models selected nothing; choose from {MODEL_NAMES}.")
    #end if
    verify_split(args, selected)

    print("Loading checkpoints:", flush=True)
    raw = OrderedDict()

    num_tags, adjacency, answer_mask, test_set = test_data(args, device)

    if "gkt" in selected:
        model = load_gkt_model(args, num_tags, adjacency, device)
        raw["gkt"] = collect_gkt_family(model, with_input(test_set, gkt_mod.build_interactions), answer_mask,
                                        args.eval_batch_size, device)
        del model
        release_cuda_cache()
    #end if

    if "dkt" in selected:
        model = load_dkt_model(args, num_tags, device)
        raw["dkt"] = collect_gkt_family(model, with_input(test_set, dkt_mod.build_inputs), answer_mask,
                                        args.eval_batch_size, device)
        del model
        release_cuda_cache()
    #end if

    if "saint" in selected:
        num_steps = int(test_set.lengths.max())
        model = load_saint_model(args, num_tags, num_steps, device)
        saint_batch_size = args.saint_batch_size if args.saint_batch_size is not None else args.eval_batch_size
        raw["saint"] = collect_gkt_family(model, with_input(test_set, gkt_mod.build_interactions), answer_mask,
                                          saint_batch_size, device)
        del model
        release_cuda_cache()
    #end if

    if "answer" in selected:
        wrapper = load_answer_model(args, num_tags, answer_mask, device)
        raw["answer"] = collect_answer_model(wrapper, with_input(test_set, answer_mod.sphere_input), adjacency,
                                             args.eval_batch_size, device)
        del wrapper
        release_cuda_cache()
    #end if

    collected = OrderedDict(
        (name, {"answers": raw[name][0], "native": raw[name][1]}) for name in MODEL_NAMES if name in raw)
    assert_aligned(collected, ("student", "step", "question"), ("picked",))

    report_order = list(collected)
    for name in report_order:
        entry = collected[name]
        entry["answer_metrics"] = evaluate_answers(entry["answers"], args.thresholds)
        print_model_metrics(name, entry)
    #end for

    print_summary(collected, report_order)

    if args.min_steps is not None:
        # Comparable metrics only: the native losses are whole-split objectives.
        for name in report_order:
            entry = collected[name]
            cold, warm = cold_warm_instances(entry["answers"], args.min_steps)
            entry["cold_metrics"] = evaluate_answers(cold, args.thresholds)
            entry["warm_metrics"] = evaluate_answers(warm, args.thresholds)
        #end for
        print_summary(collected, report_order, key="cold_metrics",
                      title=f"Summary: quiz answers at cold-start steps (step < {args.min_steps})")
        print_summary(collected, report_order, key="warm_metrics",
                      title=f"Summary: quiz answers at warm-start steps (step >= {args.min_steps})")
        print_cold_warm(collected, report_order, args.thresholds, args.min_steps)
    #end if

    if args.ood:
        unseen_steps = gkt_mod.load_pickle(gkt_mod.OOD_SPLIT_FILE)["unseen_steps"]
        for name in report_order:
            entry = collected[name]
            entry["unseen_answers"] = unseen_step_instances(entry["answers"], unseen_steps)
            entry["unseen_metrics"] = evaluate_answers(entry["unseen_answers"], args.thresholds)
            print_header(f"{name}: test metrics on steps quizzing an unseen tag")
            print_answer_metrics(entry["unseen_metrics"])
        #end for
        print_summary(collected, report_order, key="unseen_metrics",
                      title="Summary: quiz answers on steps quizzing an unseen tag")
    #end if

    # One curve per model, of the one-vs-all pick instances its AUC above ranks.
    if not args.no_roc:
        roc_path = args.roc_path or os.path.join(
            "plots", f"ednet_test_roc{'_ood' if args.ood else ''}.png")
        plot_roc_curves(
            [(name, *pick_scores(collected[name]["answers"]), collected[name]["answer_metrics"]["auc"])
             for name in report_order],
            roc_path, "EdNet test: one-vs-all pick ROC")
        if args.ood:
            plot_roc_curves(
                [(name, *pick_scores(collected[name]["unseen_answers"]),
                  collected[name]["unseen_metrics"]["auc"]) for name in report_order],
                suffixed(roc_path, "_unseen"), "EdNet test, steps quizzing an unseen tag: one-vs-all pick ROC")
        #end if
    #end if

    if not args.no_diagnostics:
        for name in report_order:
            print_answer_diagnostics(name, collected[name]["answers"])
        #end for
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
            path = os.path.join(args.dump_dir, f"ednet_test_{name}.pt")
            torch.save({"answers": collected[name]["answers"]}, path)
            print(f"Wrote per-instance predictions for '{name}' to {path}", flush=True)
        #end for
    #end if
#end main


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate ednet_answer_train.py's answer model, gkt.py's GKT model, dkt_plus.py's "
                    "DKT+ model and saint_plus.py's SAINT+ model on one shared EdNet-KT3 test split.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES),
                        help="Which models to evaluate.")
    parser.add_argument("--train-frac", type=float, default=gkt_mod.TRAIN_FRAC,
                        help="Must match the GKT/DKT+/SAINT+ runs' --train-frac (and "
                             "ednet_answer_train.py's fixed TRAIN_FRAC if the answer model is selected).")
    parser.add_argument("--valid-frac", type=float, default=gkt_mod.VALID_FRAC,
                        help="As --train-frac, for the validation fraction.")
    parser.add_argument("--ood", action="store_true",
                        help=gkt_mod.OOD_HELP + " --train-frac/--valid-frac are ignored. Also reports every "
                             "model's metrics on the test steps answering a question with an unseen tag.")
    parser.add_argument("--num-students", type=int, default=None, help=gkt_mod.NUM_STUDENTS_HELP)
    parser.add_argument("--max-steps", type=int, default=None, help=gkt_mod.MAX_STEPS_HELP)
    parser.add_argument("--eval-batch-size", type=int, default=EVAL_BATCH_SIZE,
                        help="Students per evaluation batch. Results don't depend on it; batches run longest "
                             "trace first, so an out-of-memory error shows up at a model's first batch.")
    parser.add_argument(
        "--min-steps", type=int, default=None,
        help="Minimum number of earlier steps (submitted bundles) in the student's trace for an answer "
             "to count as warm start. When set, accuracy and AUC are also reported separately for the "
             "cold-start (step < MIN_STEPS) and warm-start (step >= MIN_STEPS) answers, alongside the "
             "full trace -- see the module docstring. Does not filter any students.")
    parser.add_argument("--thresholds", type=float, nargs="+", default=list(THRESHOLDS),
                        help="Decision thresholds on P(correct) at which accuracy/precision/recall/F1 are reported. "
                             "Precision/recall/F1 are for the minority gold class.")
    parser.add_argument("--no-diagnostics", action="store_true",
                        help="Skip the diagnostics and print metrics only.")
    parser.add_argument("--dump-dir", default=None,
                        help="If set, write each model's per-instance answer predictions there as a .pt for "
                             "further analysis.")
    parser.add_argument("--roc-path", default=None,
                        help="Where to save the plot of every model's one-vs-all pick ROC curve on one set of "
                             "axes (format from the extension). Under --ood a second plot of the steps quizzing "
                             "an unseen tag is saved next to it with an _unseen suffix. Default: "
                             "plots/ednet_test_roc.png (_ood.png under --ood).")
    parser.add_argument("--no-roc", action="store_true", help="Skip the ROC plot.")

    answer = parser.add_argument_group(
        "answer model (ednet_answer_train.py)",
        "These must match how the checkpoint was trained.")
    answer.add_argument("--model-type", choices=answer_mod.MODEL_TYPES, default="xKTGNN",
                        help="Base model architecture.")
    answer.add_argument("--head", choices=answer_mod.HEADS, default="softmin")
    answer.add_argument("--answer-model-path", default=None,
                        help="Wrapper state_dict. Default: ednet_answer_train.py's ANSWER_MODEL_PATH_SOFTMIN "
                             "(with a _gnn_out suffix under --gnn-out and an _ood suffix under --ood).")
    # The answer model's base xKTGNNModel options; pass the ones ednet_answer_train.py was run with.
    answer_mod.add_xktgnn_args(parser)

    gkt_group = parser.add_argument_group("GKT model (gkt.py)")
    gkt_group.add_argument("--gkt-model-path", default=None,
                             help=f"Default: {gkt_mod.MODEL_PATH} ({gkt_mod.ood_path(gkt_mod.MODEL_PATH)} under --ood).")
    gkt_group.add_argument("--gkt-answer-head", choices=["softmin"], default="softmin",
                           help="gkt.py's --answer-head; only softmin is ported.")

    dkt_group = parser.add_argument_group("DKT+ model (dkt_plus.py)")
    dkt_group.add_argument("--dkt-model-path", default=None,
                             help=f"Default: {dkt_mod.MODEL_PATH} ({gkt_mod.ood_path(dkt_mod.MODEL_PATH)} under --ood).")
    dkt_group.add_argument("--dkt-answer-head", choices=["softmin"], default="softmin",
                           help="dkt_plus.py's --answer-head; only softmin is ported.")

    saint_group = parser.add_argument_group(
        "SAINT+ model (saint_plus.py)",
        "The elapsed/lag embedding modes are inferred from the checkpoint's keys. SAINT+ runs on whole "
        "traces here, so there is no --saint-stride.")
    saint_group.add_argument("--saint-model-path", default=None,
                             help=f"Default: {saint_mod.MODEL_PATH} ({gkt_mod.ood_path(saint_mod.MODEL_PATH)} under --ood).")
    saint_group.add_argument("--saint-answer-head", choices=["softmin"], default="softmin",
                             help="saint_plus.py's --answer-head; only softmin is ported.")
    saint_group.add_argument(
        "--saint-window", type=int, default=None,
        help="Override the attention window (positional table height). Default: inferred from the "
             "checkpoint's positional embedding table, which is a hard limit on it; it must cover the "
             "test split's longest trace.")
    saint_group.add_argument(
        "--saint-d-model", type=int, default=None,
        help="Override the model width. Default: inferred from the checkpoint "
             f"(saint_plus.py currently declares {saint_mod.D_MODEL}).")
    saint_group.add_argument(
        "--saint-d-ff", type=int, default=None,
        help="Override the feed-forward width. Default: inferred from the checkpoint "
             f"(saint_plus.py currently declares {saint_mod.D_FF}).")
    saint_group.add_argument(
        "--saint-num-layers", type=int, default=None,
        help="Override the encoder/decoder layer count. Default: inferred from the checkpoint "
             f"(saint_plus.py currently declares {saint_mod.NUM_LAYERS}).")
    saint_group.add_argument(
        "--saint-num-heads", type=int, default=saint_mod.NUM_HEADS,
        help="Attention head count. Cannot be inferred from the checkpoint, so must match "
             "saint_plus.py's --num-heads; a wrong value loads silently.")
    saint_group.add_argument("--saint-dropout", type=float, default=saint_mod.DROPOUT)
    saint_group.add_argument(
        "--saint-batch-size", type=int, default=None,
        help="Students per evaluation batch for SAINT+ only (its attention memory grows with the "
             "square of the trace length). Default: --eval-batch-size.")

    args = parser.parse_args()
    if args.min_steps is not None and args.min_steps < 0:
        parser.error("--min-steps must be non-negative.")
    #end if
    # Resolved here rather than as argparse defaults, since they depend on --ood.
    for attr, path in (("gkt_model_path", gkt_mod.MODEL_PATH), ("dkt_model_path", dkt_mod.MODEL_PATH),
                       ("saint_model_path", saint_mod.MODEL_PATH)):
        if getattr(args, attr) is None:
            setattr(args, attr, gkt_mod.ood_path(path, args.ood))
        #end if
    #end for
    return args
#end parse_args


if __name__ == "__main__":
    main()
#end if
