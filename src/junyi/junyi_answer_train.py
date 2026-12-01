import argparse
import copy
import os

import torch
import torch.nn.functional as F
from torch import optim

torch.set_float32_matmul_precision('high')

from typing import Optional

from .junyi_model import xKTGNNModel, xKTGNNWithConcepts, GRUModel, GRUModelWithRGCN, GNN_HIDDEN_SHAPE, TOPIC_INPUT_LENGTH, TRUNCATED_BPTT_STEPS, LOGIT_SOFTCAP
from .junyi_model import HIDDEN_SHAPE as BASE_HIDDEN_SHAPE
from .junyi_answer import (
    QuizRankingWrapper, SCORER_TYPES, build_answer_graph, ANSWER_SLOTS, CORRECT_SLOT, INCORRECT_SLOT,
    LOG_TAU, TAU_HELP,
)
from .junyi_dkt_plus import LAMBDA_R, LAMBDA_W1, LAMBDA_W2, gather_topic_logit
from .gkt import GKTModel
from .junyi_train import (
    build_graph, prerequisite_closure, select_and_split_students, sort_by_trace_length,
    make_bucket_loaders, shuffled_epoch_batches, effective_number_weights, OOD_HELP, ood_path,
    compute_column_scales, normalize_students, NORMALIZED_FIELDS,
    build_padded_tensors as base_build_padded_tensors,
    loss_func as base_loss_func,
    NUM_RELATIONS, NUM_BASES, DROPOUT, MAX_SEQ_LEN,
    EFFECTIVE_NUM_BETA, FOCAL_GAMMA, PATIENCE, LOGIT_CLAMP,
    MODEL_PATH as BASE_MODEL_PATH,
    MODEL_PATH_WITH_CONCEPTS as BASE_MODEL_PATH_WITH_CONCEPTS,
    MODEL_PATH_GRU_ONLY as BASE_MODEL_PATH_GRU_ONLY,
    TRACES_PATH, PREREQUISITE_PATH,
    GKT_TRACES_PATH, GKT_EDGE_THRESHOLD, TRANSITION_MASS, TRANSITION_MIN_COUNT, gkt_edge_adjacency,
    halve_students, latter_half_mask, HALF_HELP,
)

ANSWER_MODEL_PATH = os.path.join("data", "models", "junyi", "junyi_answer.pt")
ANSWER_MODEL_PATH_DEEPSET = os.path.join("data", "models", "junyi", "junyi_answer_deepset.pt")
ANSWER_MODEL_PATH_COPY = os.path.join("data", "models", "junyi", "junyi_answer_copy.pt")
ANSWER_MODEL_PATH_SOFTMIN = os.path.join("data", "models", "junyi", "junyi_answer_softmin.pt")
# --scorer-type softmin --propagate: kept apart from ANSWER_MODEL_PATH_SOFTMIN
# since AnswerScorerSoftmin's state_dict is the same shape either way, so a
# mismatched load would otherwise succeed silently.
ANSWER_MODEL_PATH_SOFTMIN_PROPAGATE = os.path.join("data", "models", "junyi", "junyi_answer_softmin_propagate.pt")


def default_answer_model_path(scorer_type, propagate=False):
    """The scorer head's default checkpoint path for --scorer-type
    (and --propagate), before ood_path."""
    if scorer_type == "softmin" and propagate:
        return ANSWER_MODEL_PATH_SOFTMIN_PROPAGATE
    #end if
    return {
        "gnn": ANSWER_MODEL_PATH,
        "deepset": ANSWER_MODEL_PATH_DEEPSET,
        "copy": ANSWER_MODEL_PATH_COPY,
        "softmin": ANSWER_MODEL_PATH_SOFTMIN,
    }[scorer_type]
#end default_answer_model_path

# Where a fine-tuned base model (--train-base/--full-train) is saved --
# distinct from --base-model-path (BASE_MODEL_PATH, junyi_train.py's
# MODEL_PATH) so fine-tuning never overwrites the pretrained checkpoint that
# --base-model-path loads from, which other runs (including future
# fine-tuning runs starting fresh from the pretrained model) depend on.
FINE_TUNED_MODEL_PATH = os.path.join("data", "models", "junyi", "junyi_base_finetuned.pt")
# --with-concepts counterpart of FINE_TUNED_MODEL_PATH: xKTGNNWithConcepts'
# state_dict (extra concept_embedding, differently-shaped RGCN conv1) isn't
# interchangeable with xKTGNNModel's, so it needs its own default output
# path -- see MODEL_PATH_WITH_CONCEPTS in junyi_train.py.
FINE_TUNED_MODEL_PATH_WITH_CONCEPTS = os.path.join("data", "models", "junyi", "junyi_base_with_concepts_finetuned.pt")
# --gru-only counterpart of FINE_TUNED_MODEL_PATH: GRUModel has no rgcn.*
# parameters -- see MODEL_PATH_GRU_ONLY in junyi_train.py.
FINE_TUNED_MODEL_PATH_GRU_ONLY = os.path.join("data", "models", "junyi", "junyi_base_gru_only_finetuned.pt")

# Where a --scratch-trained base model is saved -- kept separate from
# FINE_TUNED_MODEL_PATH because a --scratch run never loads or adapts the
# pretrained checkpoint at --base-model-path, so its output is a wholly new
# model, not a fine-tuned one; labeling/saving it as "fine-tuned" would be
# misleading to whatever later loads it expecting a base-model derivative.
SCRATCH_MODEL_PATH = os.path.join("data", "models", "junyi", "junyi_base_scratch.pt")
# --with-concepts counterpart of SCRATCH_MODEL_PATH -- see
# FINE_TUNED_MODEL_PATH_WITH_CONCEPTS.
SCRATCH_MODEL_PATH_WITH_CONCEPTS = os.path.join("data", "models", "junyi", "junyi_base_with_concepts_scratch.pt")
# --gru-only counterpart of SCRATCH_MODEL_PATH -- see
# FINE_TUNED_MODEL_PATH_GRU_ONLY.
SCRATCH_MODEL_PATH_GRU_ONLY = os.path.join("data", "models", "junyi", "junyi_base_gru_only_scratch.pt")

def gnn_out_path(path):
    """Default model path under --gnn-out: `path` with a _gnn_out suffix,
    since GRUModelWithRGCN's state_dict matches none of the interleaved
    models'."""
    root, ext = os.path.splitext(path)
    return f"{root}_gnn_out{ext}"
#end gnn_out_path

BATCH_SIZE = 32
HIDDEN_SHAPE = 8
EPOCHS = 100
LR = 1e-2
L2 = 0.0
LR_PATIENCE = 5
LOGIT_LAMBDA = 0.01
EPS = 0.0


def build_answer_tensors(students, student_ids, num_topics, max_seq_len: Optional[int]=MAX_SEQ_LEN):
    """Builds a right-padded (max_len, batch, num_topics, TOPIC_INPUT_LENGTH)
    input tensor (identical convention to junyi_train.build_padded_tensors),
    a (max_len, batch) topic-index tensor giving the single question asked
    at each step (-1 where no question was asked, i.e. padding), and a
    (max_len, batch) tensor of which answer slot the student actually chose
    (junyi_answer.INCORRECT_SLOT / CORRECT_SLOT, per labels_correct).

    max_seq_len: if not None, each student's trace is truncated to at most
    this many of their *earliest* interactions before padding, bounding
    max_len regardless of student_ids -- see junyi_train.build_padded_tensors
    for why this is needed (Junyi's per-student sequence lengths are
    extremely long-tailed, and the frozen base model's causal attention costs
    O(seq^2), so one long outlier balloons memory for the whole batch)."""
    seqs = [students[sid] for sid in student_ids]
    batch = len(seqs)
    max_len = max((s["exposure"].shape[0] for s in seqs), default=0)
    if max_seq_len is not None:
        max_len = min(max_len, max_seq_len)
    #end if

    sphere = torch.zeros(max_len, batch, num_topics, TOPIC_INPUT_LENGTH)
    question_topic = torch.full((max_len, batch), -1, dtype=torch.long)
    chosen_slot = torch.zeros((max_len, batch), dtype=torch.long)

    for i, s in enumerate(seqs):
        T = min(s["exposure"].shape[0], max_len)

        sphere[:T, i, :, 0] = s["exposure"][:T].float()
        sphere[:T, i, :, 1] = s["hints"][:T].float()
        sphere[:T, i, :, 2] = s["correct"][:T].float()
        sphere[:T, i, :, 3] = s["dt"][:T].float().unsqueeze(-1).expand(-1, num_topics)

        # Exactly one topic is touched per real (non-padded) step, so this
        # recovers that step's question topic from the one-hot exposure row.
        question_topic[:T, i] = s["exposure"][:T].float().argmax(dim=-1)
        chosen_slot[:T, i] = s["labels_correct"][:T].long()
    #end for

    return sphere, question_topic, chosen_slot
#end build_answer_tensors


def count_classes(students, student_ids, max_seq_len):
    """(ANSWER_SLOTS,) long tensor of INCORRECT_SLOT/CORRECT_SLOT counts over
    student_ids' labels_correct -- truncated to max_seq_len the same way
    build_answer_tensors truncates each student's trace (earliest
    interactions first), so the counts match the class distribution
    training actually sees."""
    counts = torch.zeros(ANSWER_SLOTS, dtype=torch.long)
    for sid in student_ids:
        labels = students[sid]["labels_correct"]
        if max_seq_len is not None:
            labels = labels[:max_seq_len]
        #end if
        counts += torch.bincount(labels.long(), minlength=ANSWER_SLOTS)
    #end for
    return counts
#end count_classes


def compute_class_weights(students, student_ids, max_seq_len, beta=EFFECTIVE_NUM_BETA):
    """Effective-number class-balanced weights [w_incorrect, w_correct] (Cui
    et al. 2019, https://arxiv.org/pdf/1901.05555 -- see
    effective_number_weights) for INCORRECT_SLOT/CORRECT_SLOT, computed over
    student_ids' labels_correct (see count_classes).

    Junyi students answer correctly the vast majority of the time;
    class-balancing each instance's answer_cross_entropy_loss term by its
    chosen class's weight offsets that imbalance -- see --balance.
    """
    return effective_number_weights(count_classes(students, student_ids, max_seq_len), beta=beta)
#end compute_class_weights


def compute_proportion_weights(students, student_ids, max_seq_len):
    """Proportion class weights [w_incorrect, w_correct] for
    INCORRECT_SLOT/CORRECT_SLOT (--proportion): each class's loss is scaled
    in proportion to the *other* class's share of student_ids'
    labels_correct (see count_classes) -- w_incorrect : w_correct =
    n_correct : n_incorrect -- so the majority class is down-weighted
    relative to the minority class.

    The raw shares (n_correct / n, n_incorrect / n) average only
    2 n_incorrect n_correct / n^2 per example, which shrinks the weighted
    answer-scoring loss relative to the unweighted logit L2 term and
    auxiliary losses (--l-plus, --steadiness, ...) enough that early
    stopping tends to keep the untrained epoch-0 model. Dividing by that
    mean gives n / (2 n_incorrect) and n / (2 n_correct): the same ratio,
    but averaging exactly 1 per example, with each class contributing half
    the total weight. Used in place of compute_class_weights' weights, via
    the same class_weights argument."""
    counts = count_classes(students, student_ids, max_seq_len).float()
    return counts.sum() / (2 * counts)
#end compute_proportion_weights


def answer_cross_entropy_loss(answer_scores, chosen_slot, valid, class_weights=None, focal_gamma=None, logit_lambda=LOGIT_LAMBDA, eps=EPS):
    """Cross-entropy loss over the answer slots, with the student's actually
    chosen slot (junyi_answer.INCORRECT_SLOT/CORRECT_SLOT, from
    labels_correct) as the target class -- i.e. the loss is the negative log
    of the softmax probability the model assigns to the correct answer's
    logit.

    answer_scores:  (T, B, ANSWER_SLOTS)
    chosen_slot:    (T, B) long
    valid:          (T, B) bool -- True where a question was asked at that step
    class_weights:  optional (ANSWER_SLOTS,) tensor (see compute_class_weights)
                    -- each (t, b) instance's loss is scaled by
                    class_weights[chosen_slot[t, b]] (--balance, or
                    compute_proportion_weights' --proportion), offsetting
                    Junyi's class imbalance. None (default) leaves the loss
                    unweighted.
    focal_gamma:    optional focusing parameter (see FOCAL_GAMMA) for the
                    focal loss of Lin et al. 2017
                    (https://arxiv.org/pdf/1708.02002, --focal): each
                    instance's loss is scaled by (1 - p_t)^focal_gamma,
                    where p_t is the probability the model assigned the
                    chosen slot -- sigmoid(correct_logit) where the student
                    chose CORRECT_SLOT, its complement where they chose
                    INCORRECT_SLOT -- down-weighting easy, already-confident
                    instances so training concentrates on hard ones. None
                    (default) is plain cross-entropy. Combines with
                    class_weights as alpha-balanced focal loss.
    logit_lambda:   weight (--logit-lambda, default LOGIT_LAMBDA) of the
                    correct-slot logit's L2 regularization term, which keeps
                    it from drifting towards the float32 overflow LOGIT_CLAMP
                    otherwise only bounds after the fact.
    eps:            label smoothing factor (--eps, default EPS) for the
                    binary target: the chosen-slot target of 0/1 is replaced
                    by eps/2/(1 - eps/2) before the BCE call, so the loss
                    never asks the correct-slot logit to reach +-infinity to
                    hit a hard 0/1 target -- softening overconfidence the
                    same way logit_lambda's regularization does, but by
                    reshaping the target instead of penalizing the logit
                    directly. eps=0 (default) is plain, unsmoothed BCE.
    """
    num_slots = answer_scores.shape[-1]
    # See junyi_train.LOGIT_CLAMP: bounds the correct-slot logit away from
    # the float32 overflow that would otherwise eventually turn an
    # unregularized BCE loss's logit-magnitude drift into a NaN.
    correct_logit = answer_scores.reshape(-1, num_slots)[:, -1].clamp(-LOGIT_CLAMP, LOGIT_CLAMP)
    target = chosen_slot.reshape(-1).float()
    if eps:
        target = target * (1 - eps) + 0.5 * eps
    #end if
    per_step_loss = F.binary_cross_entropy_with_logits(
        correct_logit, target, reduction="none"
    ).reshape(chosen_slot.shape)

    if focal_gamma is not None:
        # p_t is the probability assigned to the *chosen* slot, so the
        # modulating factor is (1 - p)^focal_gamma on a chosen CORRECT_SLOT
        # and p^focal_gamma on a chosen INCORRECT_SLOT. Derived from the hard
        # chosen_slot rather than exp(-per_step_loss): the two agree only at
        # eps=0, since label smoothing pulls the target (and hence the loss
        # it is read back out of) away from 0/1.
        p = torch.sigmoid(correct_logit).reshape(chosen_slot.shape)
        p_t = torch.where(chosen_slot == 1, p, 1 - p)
        per_step_loss = per_step_loss * (1 - p_t).pow(focal_gamma)
    #end if
    if class_weights is not None:
        per_step_loss = per_step_loss * class_weights[chosen_slot]
    #end if

    valid = valid.float()
    return (per_step_loss * valid).sum() / (valid.sum() + 1e-8) + logit_lambda * correct_logit.pow(2).mean()
#end answer_cross_entropy_loss


def prerequisite_answer_loss(concept_logits, question_topic, chosen_slot, valid, prereq_closure):
    """Auxiliary loss for --scorer-type copy (AnswerScorerCopy): that scorer
    has no parameters of its own, so unlike AnswerScorerGNN/AnswerScorerDeepSet
    it can never learn the prerequisite structure through message passing --
    this loss injects it directly onto concept_logits instead. For each
    valid (t, b) step querying topic s = question_topic[t, b]:
      - if the student answered correctly (chosen_slot == CORRECT_SLOT),
        every (transitive) prerequisite of s is also pushed towards a
        positive logit -- the same "mastering a topic implies its
        prerequisites are mastered" assumption junyi_train.build_padded_tensors
        applies to calc_labels.
      - if the student answered incorrectly (chosen_slot == INCORRECT_SLOT),
        every topic that requires s as a (transitive) prerequisite -- the
        inverse relation -- is pushed towards a negative logit: not knowing
        a prerequisite means anything depending on it can't be known either.

    concept_logits: (T, B, N) -- the base model's per-topic mastery logits
    (QuizRankingWrapper's concept_logits; this is also exactly the score
    AnswerScorerCopy itself reads its answer from).
    question_topic: (T, B) long, values in [-1, N).
    chosen_slot:    (T, B) long, INCORRECT_SLOT/CORRECT_SLOT.
    valid:          (T, B) bool -- True where a question was asked.
    prereq_closure: (N, N) bool, prereq_closure[i, j] = True iff topic j is
    a (possibly transitive) prerequisite of topic i (junyi_train.prerequisite_closure's
    convention) -- so prereq_closure[s] is "prerequisites of s" and
    prereq_closure[:, s] (equivalently prereq_closure.t()[s]) is "topics
    that require s".
    """
    topic = question_topic.clamp(min=0)

    is_prereq_of_s = prereq_closure[topic]  # (T, B, N)
    requires_s = prereq_closure.t()[topic]  # (T, B, N)

    correct = (chosen_slot == CORRECT_SLOT) & valid
    incorrect = (chosen_slot == INCORRECT_SLOT) & valid

    pos_mask = is_prereq_of_s & correct.unsqueeze(-1)
    neg_mask = requires_s & incorrect.unsqueeze(-1)
    mask = pos_mask | neg_mask

    if not mask.any():
        return concept_logits.new_zeros(())
    #end if

    targets = pos_mask.float()
    # See junyi_train.LOGIT_CLAMP.
    return F.binary_cross_entropy_with_logits(concept_logits[mask].clamp(-LOGIT_CLAMP, LOGIT_CLAMP), targets[mask])
#end prerequisite_answer_loss


def l_plus_loss(concept_logits, question_topic, chosen_slot, valid, prereq_closure):
    """--l-plus: positive-only mastery loss. For each valid (t, b) step
    the student answered correctly (chosen_slot == CORRECT_SLOT), the logit
    of the question's own topic s = question_topic[t, b] (the "question
    sphere") and of every (transitive) prerequisite of s is pushed up.
    Incorrect answers contribute nothing, and every term is BCE-with-logits
    against a target of 1 (= softplus(-logit)), which is monotonically
    decreasing in the logit -- so no part of this loss ever pushes a logit
    down, unlike prerequisite_answer_loss's negative branch.

    Arguments as for prerequisite_answer_loss. Returns the mean over every
    selected (t, b, topic) entry, or 0 if the batch has no correct answers.
    """
    topic = question_topic.clamp(min=0)
    num_topics = concept_logits.shape[-1]

    # prereq_closure[s] need not contain s itself, so the question sphere is
    # added explicitly.
    question_sphere = F.one_hot(topic, num_topics).bool()  # (T, B, N)
    targets = question_sphere | prereq_closure[topic]  # (T, B, N)

    correct = (chosen_slot == CORRECT_SLOT) & valid
    mask = targets & correct.unsqueeze(-1)

    if not mask.any():
        return concept_logits.new_zeros(())
    #end if

    # See junyi_train.LOGIT_CLAMP.
    selected = concept_logits[mask].clamp(-LOGIT_CLAMP, LOGIT_CLAMP)
    return F.binary_cross_entropy_with_logits(selected, torch.ones_like(selected))
#end l_plus_loss


def prev_step_targets(concept, correct, valid):
    """Shifts (concept, correct, valid) one step into the past: element t of
    the returned tensors describes interaction t-1. prev_valid[t] is True
    only when both step t and step t-1 are real (non-padded) interactions.

    Mirrors junyi_dkt_plus.next_step_targets, but shifted backward instead
    of forward -- see steadiness_loss for why."""
    return concept[:-1], correct[:-1], valid[:-1] & valid[1:]
#end prev_step_targets


def steadiness_loss(logits, concept, correct, valid, lambda_r=LAMBDA_R, lambda_w1=LAMBDA_W1, lambda_w2=LAMBDA_W2):
    """DKT+'s (Yeung & Yeung 2018, https://arxiv.org/pdf/1806.02180 -- see
    junyi_dkt_plus.py's module docstring/loss_func) r-loss (reconstruction)
    and w1-loss/w2-loss (L1/L2 waviness) regularization terms, adapted to
    xKTGNNModel's already-shifted output convention (--steadiness).

    junyi_dkt_plus.py's DKTPlusModel produces y_t from the hidden state
    after consuming interaction t, so its r-loss pairs y_t with (q_t, a_t)
    directly (no shift) and its w1/w2-loss compares y_t against y_{t+1}.
    junyi_model.py's xKTGNNModel.hidden_states, by contrast, shifts its
    output by one step before the prediction head sees it ("predictions at
    t use the hidden state from t-1"), so logits[t] here is produced from
    the same hidden state that DKT+ would call y_{t-1} -- equivalently,
    logits[t] plays the role of DKT+'s y_{t+1}. Substituting that
    correspondence into DKT+'s r-loss turns "y_t reconstructs (q_t, a_t)"
    into "logits[t] reconstructs (q_{t-1}, a_{t-1})" (prev_step_targets,
    t and t-1 instead of t and t+1). The waviness terms are unaffected by
    the substitution (each is a symmetric difference between two adjacent
    steps' outputs), so they're computed over the same adjacent pairs,
    just expressed via prev_step_targets' mask instead of
    junyi_dkt_plus.next_step_targets'.

    logits: (T, B, N) -- concept_logits, the base model's per-topic mastery
    logits (QuizRankingWrapper's first return value).
    concept: (T, B) long -- question_topic (-1 = no question asked).
    correct: (T, B) long/bool -- chosen_slot (INCORRECT_SLOT/CORRECT_SLOT).
    valid: (T, B) bool -- True where a question was asked.

    Returns (total, r_loss, w1_loss, w2_loss); r_loss is the mean of
    per-step binary cross-entropy (via BCE-with-logits) over valid
    (t, t-1) pairs, w1_loss/w2_loss are means over valid consecutive-step
    pairs *and* topics.
    """
    prev_concept, prev_correct, prev_valid = prev_step_targets(concept, correct, valid)
    prev_valid_f = prev_valid.float()

    # r-loss: logits[t]^{q_{t-1}} vs a_{t-1}.
    prev_logit = gather_topic_logit(logits[1:], prev_concept)
    r_bce = F.binary_cross_entropy_with_logits(prev_logit, prev_correct.float(), reduction='none')
    r_loss = (r_bce * prev_valid_f).sum() / (prev_valid_f.sum() + 1e-8)

    # w1/w2-loss: frame-to-frame movement of the full predicted-mastery
    # vector, averaged over topics too (not just over valid t).
    y = torch.sigmoid(logits)
    diff = y[1:] - y[:-1]  # (T-1, B, N)
    wavy_mask = prev_valid_f.unsqueeze(-1)  # (T-1, B, 1)
    wavy_denom = wavy_mask.sum() * logits.shape[-1] + 1e-8
    w1_loss = (diff.abs() * wavy_mask).sum() / wavy_denom
    w2_loss = ((diff ** 2) * wavy_mask).sum() / wavy_denom

    total = lambda_r * r_loss + lambda_w1 * w1_loss + lambda_w2 * w2_loss
    # norm(dim=-1) already collapses the topic axis, so this is masked with
    # the (T-1, B) prev_valid_f rather than wavy_mask's (T-1, B, 1).
    # l2_loss = (diff.norm(p=2, dim=-1) * prev_valid_f).sum() / wavy_denom
    # total = lambda_r * l2_loss
    return total
#end steadiness_loss


def ranking_accuracy(answer_scores, chosen_slot, valid):
    """Fraction of valid (t, b) steps where the top-scoring answer slot
    matches the one the student actually chose."""
    pred_slot = answer_scores.argmax(dim=-1)
    hit = (pred_slot == chosen_slot) & valid
    return hit.sum().float() / (valid.sum().float() + 1e-8)
#end ranking_accuracy


def compute_auc(scores, labels):
    """AUC of `scores` as a predictor of binary `labels` -- the Mann-Whitney
    U statistic P(score of a random positive > score of a random negative),
    ties counting as a half-win -- computed via O(n log n) rank sums rather
    than an O(n_pos * n_neg) pairwise comparison, since a training epoch's
    pooled valid steps can run into the hundreds of thousands.

    Unlike ranking_accuracy, this doesn't depend on where the decision
    threshold (here, the gap between the trained CORRECT_SLOT score and
    INCORRECT_SLOT's fixed 0, after any logit adjustment) happens to sit --
    it only asks whether the score's relative ordering tracks the true
    label. A high AUC alongside low accuracy would mean the scorer has
    learned genuine, well-ordered signal that the current threshold is
    simply misplacing; an AUC near 0.5 would mean the score isn't actually
    informative regardless of threshold.

    scores/labels: 1-D tensors, labels in {0, 1}.
    """
    n = labels.numel()
    n_pos = int(labels.sum().item())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    #end if

    order = scores.argsort()
    sorted_scores = scores[order]
    dense_ranks = torch.arange(1, n + 1, dtype=torch.float, device=scores.device)

    # Average ranks across ties -- rank-sum/Mann-Whitney is only exactly
    # equivalent to AUC when ties are averaged, rather than broken
    # arbitrarily by argsort's order.
    unique_scores, inverse, counts = torch.unique(sorted_scores, return_inverse=True, return_counts=True)
    tie_rank_sums = torch.zeros_like(unique_scores).scatter_add_(0, inverse, dense_ranks)
    sorted_ranks = (tie_rank_sums / counts)[inverse]

    ranks = torch.empty(n, dtype=torch.float, device=scores.device)
    ranks[order] = sorted_ranks

    rank_sum_pos = ranks[labels.bool()].sum()
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2
    return (u / (n_pos * n_neg)).item()
#end compute_auc


def grad_norm(parameters):
    """Total L2 norm of .grad across parameters (0 for any with grad=None,
    e.g. unused or frozen) -- diagnostic for confirming gradients are
    actually flowing into a module, rather than it having collapsed to
    ignoring its input (grad ~ 0 every step would mean that module's output
    can't be changing in response to training)."""
    total_sq = 0.0
    for p in parameters:
        if p.grad is not None:
            total_sq += p.grad.detach().float().norm().item() ** 2
        #end if
    #end for
    return total_sq ** 0.5
#end grad_norm


def count_parameters(module, trainable_only=False):
    """Number of scalar parameters in module -- only those with
    requires_grad=True if trainable_only (e.g. excluding a frozen base model;
    see QuizRankingWrapper's freeze_base/full_train)."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)
#end count_parameters


def train_one_epoch(wrapper, train_loaders, optimizer, edge_index, edge_type, num_topics, device, use_base_loss=False, class_weights=None, focal_gamma=None, logit_lambda=LOGIT_LAMBDA, eps=EPS, verbose=False, prereq_closure=None, steadiness_lambdas=None, l_plus_closure=None):
    """train_loaders: (label, DataLoader) pairs from make_bucket_loaders,
    one per trace-length bucket -- see shuffled_epoch_batches for how a
    single epoch's batches are drawn from them. use_base_loss: if True (set
    for --train-base and/or --full-train, unless --no-base-loss is also
    passed), each batch additionally yields a calc_labels tensor (built by
    junyi_train.build_padded_tensors over the same student_ids/max_seq_len,
    so it lines up batch-for-batch with sphere/question_topic/chosen_slot),
    and the base model's own mastery-prediction loss (junyi_train.loss_func,
    applied to the wrapper's concept_logits -- the base model's raw
    per-topic output for this same sphere) is added to the answer-scoring
    loss. This is independent of which base-model parameters are actually
    unfrozen (that's controlled by QuizRankingWrapper's freeze_base/
    full_train, set from --train-base/--full-train regardless of
    --no-base-loss) -- under --train-base --no-base-loss, for instance, the
    MLP head (see QuizRankingWrapper's freeze_base / xKTGNNModel.mlp_parameters)
    still trains, just driven purely by gradients from the answer-scoring
    loss rather than also this auxiliary mastery loss.
    class_weights: optional (ANSWER_SLOTS,) tensor (see compute_class_weights),
    focal_gamma: optional focal-loss focusing parameter (see FOCAL_GAMMA),
    logit_lambda: correct-slot logit L2 regularization weight (--logit-lambda,
    see LOGIT_LAMBDA), eps: label smoothing factor (--eps, see EPS) -- all
    four passed through to answer_cross_entropy_loss for
    --balance/--focal/--logit-lambda/--eps; none is applied to the
    use_base_loss mastery loss, which is a separate target.
    prereq_closure: optional (N, N) bool tensor (see prerequisite_answer_loss)
    -- set (to junyi_train.prerequisite_closure(adjacency)) only for
    --scorer-type copy, where it adds prerequisite_answer_loss to the
    answer-scoring loss each batch. None (default, and always for
    gnn/deepset) skips it.
    steadiness_lambdas: optional (lambda_r, lambda_w1, lambda_w2) tuple
    (--steadiness) -- when set, adds steadiness_loss's r-loss/w1-loss/
    w2-loss (computed over this same batch's concept_logits/question_topic/
    chosen_slot/valid) to the answer-scoring loss each batch. None (default)
    skips it.
    l_plus_closure: optional (N, N) bool tensor, same convention as
    prereq_closure (--l-plus) -- when set, adds l_plus_loss to the
    answer-scoring loss each batch, for any --scorer-type. None (default)
    skips it.

    verbose: if True, additionally tracks and returns per-epoch diagnostics
    (correct-slot score mean/std, scorer/base grad norm, AUC) as the second
    return value; these aren't needed for training itself and have a real
    per-batch cost (grad_norm's .item() calls force a GPU sync every batch;
    compute_auc re-sorts the whole epoch's pooled scores), so they're
    skipped -- and the second return value is None -- by default."""

    batches = shuffled_epoch_batches(train_loaders)

    # Accumulated on the device and read back once after the loop, so no
    # batch has to wait for the GPU (see evaluate_in_batches).
    total_loss = torch.zeros((), device=device)
    total_loss_weight = torch.zeros((), device=device)
    score_sum = 0.0
    score_sq_sum = 0.0
    score_count = 0
    scorer_grad_norm_sum = 0.0
    base_grad_norm_sum = 0.0
    epoch_scores = []
    epoch_labels = []

    for batch in batches:
        if use_base_loss:
            sphere, question_topic, chosen_slot, calc_labels = batch
        else:
            sphere, question_topic, chosen_slot = batch
        #end if/else

        # Built from the CPU copy of question_topic: build_answer_graph's
        # nonzero() would otherwise force a GPU sync every batch.
        question_topic = question_topic.transpose(0, 1)
        answer_edge_index = build_answer_graph(edge_index, question_topic, num_topics)

        sphere = sphere.transpose(0, 1).to(device, non_blocking=True)
        question_topic = question_topic.to(device, non_blocking=True)
        chosen_slot = chosen_slot.transpose(0, 1).to(device, non_blocking=True)

        concept_logits, answer_scores, valid = wrapper(sphere, edge_index, edge_type, answer_edge_index, question_topic)

        if verbose:
            with torch.no_grad():
                correct_scores = answer_scores[..., CORRECT_SLOT][valid]
                if correct_scores.numel() > 0:
                    score_sum += correct_scores.sum().item()
                    score_sq_sum += (correct_scores ** 2).sum().item()
                    score_count += correct_scores.numel()
                    # CORRECT_SLOT == 1, so chosen_slot's value already is the
                    # binary "answered correctly" label compute_auc expects.
                    epoch_scores.append(correct_scores.detach().cpu())
                    epoch_labels.append(chosen_slot[valid].detach().float().cpu())
                #end if
            #end with
        #end if

        # answer_loss is tracked separately from the combined loss actually
        # backpropagated below, so the returned/printed training loss stays
        # scoped to exactly what evaluate_in_batches' v_loss measures (the
        # answer-scoring loss alone) even when use_base_loss/prereq_closure
        # add the mastery-prediction/prerequisite terms to the loss that's
        # actually optimized -- otherwise the two wouldn't be comparable
        # even after weighting them the same way.
        answer_loss = answer_cross_entropy_loss(
            answer_scores, chosen_slot, valid, class_weights=class_weights, focal_gamma=focal_gamma,
            logit_lambda=logit_lambda, eps=eps)
        loss = answer_loss
        if use_base_loss:
            calc_labels = calc_labels.transpose(0, 1).to(device, non_blocking=True)
            loss = loss + base_loss_func(concept_logits, calc_labels)
        #end if
        if prereq_closure is not None:
            loss = loss + prerequisite_answer_loss(concept_logits, question_topic, chosen_slot, valid, prereq_closure)
        #end if
        if steadiness_lambdas is not None:
            lambda_r, lambda_w1, lambda_w2 = steadiness_lambdas
            steady_total = steadiness_loss(
                concept_logits, question_topic, chosen_slot, valid, lambda_r, lambda_w1, lambda_w2)
            loss = loss + steady_total
        #end if
        if l_plus_closure is not None:
            loss = loss + l_plus_loss(concept_logits, question_topic, chosen_slot, valid, l_plus_closure)
        #end if

        optimizer.zero_grad()
        loss.backward()

        if verbose:
            scorer_grad_norm_sum += grad_norm(wrapper.scorer.parameters())
            # wrapper.scorer.parameters() is empty for --scorer-type copy
            # (AnswerScorerCopy has no parameters of its own), so
            # scorer_grad_norm is always exactly 0 in that configuration --
            # uninformative about whether the base model (the thing actually
            # being trained under --train-base/--full-train/--scratch) is
            # receiving gradient at all. grad_norm already returns 0 for any
            # frozen (grad=None) parameter, so this is safe to call
            # unconditionally regardless of freeze_base/full_train.
            base_grad_norm_sum += grad_norm(wrapper.base_model.parameters())
        #end if

        torch.nn.utils.clip_grad_norm_(wrapper.parameters(), 1)
        optimizer.step()

        # Weighted by this batch's valid (question-asked) step count, not
        # just averaged one-batch-one-vote, so the returned/printed value is
        # a proper per-instance average -- directly comparable to
        # evaluate_in_batches' v_loss, which is weighted the same way.
        # Bucketed batches vary a lot in both size and valid-step density
        # (see make_bucket_loaders/BUCKETS), so an unweighted per-batch mean
        # would otherwise over/under-count buckets relative to their actual
        # share of instances.
        loss_weight = valid.sum()
        total_loss += answer_loss.detach() * loss_weight
        total_loss_weight += loss_weight
    #end for

    diagnostics = None
    if verbose:
        score_mean = score_sum / max(score_count, 1)
        score_var = max(score_sq_sum / max(score_count, 1) - score_mean ** 2, 0.0)
        auc = compute_auc(torch.cat(epoch_scores), torch.cat(epoch_labels)) if epoch_scores else float("nan")
        diagnostics = {
            "score_mean": score_mean,
            "score_std": score_var ** 0.5,
            "scorer_grad_norm": scorer_grad_norm_sum / len(batches),
            "base_grad_norm": base_grad_norm_sum / len(batches),
            "auc": auc,
        }
    #end if

    return (total_loss / (total_loss_weight + 1e-8)).item(), diagnostics
#end train_one_epoch


def evaluate_in_batches(wrapper, students, student_ids, num_topics, max_seq_len, edge_index, edge_type, batch_size, device, compute_metrics=True, class_weights=None, focal_gamma=None, logit_lambda=LOGIT_LAMBDA, eps=EPS, half=False):
    """Runs wrapper forward passes over student_ids in chunks, building each
    chunk's padded tensors independently (via build_answer_tensors) rather
    than pre-padding the whole split to one shared max length. student_ids
    is sorted by trace length first (sort_by_trace_length) so each chunk
    pads only to its own (similar) longest member instead of the split's
    longest overall.

    Also bounds peak memory to one chunk regardless of split size: a large
    valid/test split run as a single forward pass would otherwise
    materialize that whole split's activations -- including the frozen base
    model's O(seq^2) causal-attention scores -- in CUDA memory at once.

    Per-chunk answer_cross_entropy_loss/ranking_accuracy means are reweighted
    by each chunk's own valid-step count before combining, so the aggregate
    matches what a single unbatched pass over the whole split would have
    produced. AUC is not a per-chunk mean like loss/accuracy -- it's a rank
    statistic that isn't chunk-decomposable, so correct-slot scores/labels
    are instead pooled across every chunk and compute_auc is run once over
    the whole split at the end (matching what a single unbatched pass would
    have produced).

    AUC is always computed (unlike accuracy) and returned alongside
    loss/acc as a diagnostic -- printed every epoch -- but it does not
    drive early stopping; see junyi_answer_train's early-stopping comment
    in main(), which stops on validation loss instead.

    compute_metrics: if False, skips ranking_accuracy and returns acc as
    None, for callers that only need the loss and AUC.

    class_weights/focal_gamma/logit_lambda/eps: optional (see
    compute_class_weights/FOCAL_GAMMA/LOGIT_LAMBDA/EPS), passed through to
    answer_cross_entropy_loss so validation/test loss reflects the same
    --balance/--focal/--logit-lambda/--eps weighting used in training, rather
    than plain cross-entropy.

    Nothing in the loop reads a value back from the GPU: loss/accuracy sums
    accumulate on the device, AUC's scores/labels/valid masks are kept
    unmasked on the device and masked once after the loop, and the answer
    graph is built from question_topic's CPU copy. A per-chunk sync would
    stall the CPU until the GPU finished each chunk, instead of letting it
    build the next chunk's padded tensors while the current one runs.

    half: --half's evaluation -- whole traces in, but only latter-half steps
    (junyi_train.latter_half_mask) count towards loss, accuracy and AUC."""

    wrapper.eval()
    loss_sum = torch.zeros((), device=device)
    loss_weight_sum = torch.zeros((), device=device)
    acc_sum = torch.zeros((), device=device)
    epoch_scores = []
    epoch_labels = []
    epoch_valid = []

    sorted_ids = sort_by_trace_length(students, student_ids)

    with torch.no_grad():
        for start in range(0, len(sorted_ids), batch_size):
            chunk_ids = sorted_ids[start:start + batch_size]
            sphere_b, question_b, chosen_b = build_answer_tensors(students, chunk_ids, num_topics, max_seq_len)
            # From the CPU copy -- see the docstring.
            answer_edge_index = build_answer_graph(edge_index, question_b, num_topics)
            if device.type == "cuda":
                sphere_b = sphere_b.pin_memory()
                question_b = question_b.pin_memory()
                chosen_b = chosen_b.pin_memory()
            #end if
            sphere_b = sphere_b.to(device, non_blocking=True)
            question_b = question_b.to(device, non_blocking=True)
            chosen_b = chosen_b.to(device, non_blocking=True)

            _, answer_scores, valid = wrapper(sphere_b, edge_index, edge_type, answer_edge_index, question_b)
            if half:
                valid = valid & latter_half_mask(
                    students, chunk_ids, "exposure", valid.shape[0]).to(device, non_blocking=True)
            #end if

            loss_weight = valid.sum()
            loss_sum += answer_cross_entropy_loss(
                answer_scores, chosen_b, valid, class_weights=class_weights,
                focal_gamma=focal_gamma, logit_lambda=logit_lambda, eps=eps) * loss_weight
            loss_weight_sum += loss_weight

            # CORRECT_SLOT == 1, so chosen_b's value already is the binary
            # "answered correctly" label compute_auc expects (see
            # train_one_epoch's verbose block, same convention).
            epoch_scores.append(answer_scores[..., CORRECT_SLOT].reshape(-1))
            epoch_labels.append(chosen_b.reshape(-1))
            epoch_valid.append(valid.reshape(-1))

            if compute_metrics:
                acc_sum += ranking_accuracy(answer_scores, chosen_b, valid) * loss_weight
            #end if
        #end for
    #end with

    loss = (loss_sum / (loss_weight_sum + 1e-8)).item()
    auc = float("nan")
    if epoch_scores:
        all_valid = torch.cat(epoch_valid)
        scores = torch.cat(epoch_scores)[all_valid].cpu()
        if scores.numel() > 0:
            auc = compute_auc(scores, torch.cat(epoch_labels)[all_valid].float().cpu())
        #end if
    #end if
    if not compute_metrics:
        return loss, None, auc
    #end if
    acc = (acc_sum / (loss_weight_sum + 1e-8)).item()
    return loss, acc, auc
#end evaluate_in_batches


def std_normalize_students(students, train_ids):
    """--norm-input: divides every student's NORMALIZED_FIELDS tensors, in
    every split, by that field's standard deviation over the *training*
    split's nonzero entries -- in place, as float32 -- so the nonzero inputs
    the model sees have unit variance. Run after all other preprocessing
    (clip/log1p/max-normalization), so it rescales whatever those produced.

    Scale-only, no mean subtraction: the models dispatch on exposure > 0 /
    == 0 (e.g. MultiGRUCell's update/maintain cells), so zeros must stay
    exactly zero and positives positive. Zeros are also excluded from the
    statistics, since exposure/hints are per (step, topic) and almost
    entirely zero -- including them would collapse the std toward 0.
    Accumulated as running float64 sums rather than one concatenated tensor,
    to avoid materializing every training (step, topic) value at once.
    Returns the per-field scales."""
    scales = {}
    for field in NORMALIZED_FIELDS:
        count, total, total_sq = 0, 0.0, 0.0
        for sid in train_ids:
            values = students[sid][field].double()
            values = values[values != 0]
            count += values.numel()
            total += values.sum().item()
            total_sq += (values * values).sum().item()
        #end for
        std = 0.0
        if count > 1:
            mean = total / count
            std = max(total_sq / count - mean * mean, 0.0) ** 0.5
        #end if
        # A constant (e.g. --to-ones) or empty column has std 0: leave it
        # untouched rather than divide by zero.
        scales[field] = std if std > 0 else 1.0
    #end for
    for s in students.values():
        for field, scale in scales.items():
            s[field] = s[field].float() / scale
        #end for
    #end for
    return scales
#end std_normalize_students


INPUT_CLAMP_MAX = 20.0


def preprocess_students(students, train_ids, to_ones=False, clamp_max=INPUT_CLAMP_MAX,
                        log_vals=False, norm_time=False, norm_input=False):
    """Every input-preprocessing step main() applies to exposure/hints/dt,
    in place and in order, so junyi_test.py can reproduce it exactly instead
    of keeping its own copy:

      1. --to-ones: exposure/hints -> 1 where nonzero, 0 otherwise (kept as
         long tensors, like the raw counts).
      2. Clip exposure/hints at clamp_max (0 disables), so a single extreme
         outlier can't inflate the training-max scale below. dt is
         deliberately left unclipped -- --norm-time compresses its tail.
      3. --log-vals: exposure/hints -> log(1 + x). Zeros stay 0.
      4. --norm-time: dt -> log(1 + dt).
      5. Max-normalize every NORMALIZED_FIELDS tensor by the *training*
         split's own max, uniformly across all splits.
      6. --norm-input: divide by the training split's nonzero std (see
         std_normalize_students).

    Prints the scales it derives and returns (column_scales, input_scales),
    input_scales being None without norm_input."""
    if to_ones:
        for s in students.values():
            for field in ("exposure", "hints"):
                s[field] = (s[field] != 0).long()
            #end for
        #end for
    #end if

    if clamp_max > 0:
        for s in students.values():
            for field in NORMALIZED_FIELDS:
                if field != "dt":
                    s[field] = s[field].clamp(max=clamp_max)
                #end if
            #end for
        #end for
    #end if

    if log_vals:
        for s in students.values():
            for field in ("exposure", "hints"):
                s[field] = torch.log1p(s[field].float())
            #end for
        #end for
    #end if

    if norm_time:
        for s in students.values():
            s["dt"] = torch.log1p(s["dt"].float())
        #end for
    #end if

    column_scales = compute_column_scales(students, train_ids)
    print(f"Column scales (training max, from {NORMALIZED_FIELDS}): {column_scales}", flush=True)
    normalize_students(students, column_scales)

    input_scales = None
    if norm_input:
        input_scales = std_normalize_students(students, train_ids)
        print(f"Input std scales (training nonzero std, from {NORMALIZED_FIELDS}): {input_scales}", flush=True)
    #end if
    return column_scales, input_scales
#end preprocess_students


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    traces = torch.load(args.traces_path)
    prerequisite = torch.load(args.prerequisite_path)

    students = traces["students"]
    num_topics = len(traces["topics"])

    # The split comes before the graph: --gkt-edge's overlay is built from
    # the training students only (see junyi_train.gkt_edge_adjacency).
    train_ids, valid_ids, test_ids = select_and_split_students(students, args.num_students, args.ood)
    # --min-steps: drop short training traces right after the split, so
    # everything derived from train_ids below (--gkt-edge's overlay, column
    # scales, class weights) only sees the students actually trained on.
    # Measured on the full trace, before --half/--max-seq-len shorten it.
    # Valid/test are left untouched.
    if args.min_steps > 0:
        num_before = len(train_ids)
        train_ids = [sid for sid in train_ids if students[sid]["exposure"].shape[0] >= args.min_steps]
        print(f"--min-steps {args.min_steps}: removed {num_before - len(train_ids)} of {num_before} train students", flush=True)
    #end if
    print(f"{len(train_ids)} train / {len(valid_ids)} valid / {len(test_ids)} test students", flush=True)

    # Before the column scales and class weights, so both come from the
    # first halves the model trains on -- as in junyi_train.py's main().
    if args.half:
        halve_students(students, train_ids, "exposure")
    #end if

    graph_adjacency = prerequisite["adjacency"]
    if args.gkt_edge:
        # Overlay the training split's transition edges onto the ground-truth
        # prerequisite edges fed to the base RGCN (edge_index/edge_type
        # below) -- see junyi_train.gkt_edge_adjacency. Does not affect
        # prereq_closure below, which stays grounded in the true prerequisite
        # relation only.
        graph_adjacency = gkt_edge_adjacency(
            graph_adjacency, args.gkt_traces_path, train_ids, num_topics,
            args.transition_mass, args.transition_min_count, half=args.half)
    #end if

    edge_index, edge_type = build_graph(graph_adjacency)
    edge_index = edge_index.to(device)
    edge_type = edge_type.to(device)

    prereq_closure = prerequisite_closure(prerequisite["adjacency"])
    # A separate on-device copy for prerequisite_answer_loss (--scorer-type
    # copy only -- see train_one_epoch's prereq_closure arg) and l_plus_loss
    # (--l-plus -- see train_one_epoch's l_plus_closure arg), which run
    # against concept_logits/question_topic/etc. after those are moved to
    # device. prereq_closure itself must stay on CPU -- it's also indexed by
    # build_train_tensors' base_build_padded_tensors call, which builds
    # calc_labels entirely on CPU before the training loop moves it to device.
    needs_closure_device = args.scorer_type == "copy" or args.l_plus
    closure_device = prereq_closure.to(device) if needs_closure_device else None
    prereq_closure_device = closure_device if args.scorer_type == "copy" else None
    l_plus_closure = closure_device if args.l_plus else None

    # --to-ones/clip/--log-vals/--norm-time/max-normalization/--norm-input,
    # in that order -- see preprocess_students, which junyi_test.py shares
    # so evaluation sees exactly the inputs training did.
    preprocess_students(
        students, train_ids, to_ones=args.to_ones, log_vals=args.log_vals,
        norm_time=args.norm_time, norm_input=args.norm_input)

    max_seq_len = args.max_seq_len if args.max_seq_len > 0 else None

    # --full-train fine-tunes the entire base model (trunk included), which
    # is a strict superset of --train-base's MLP-head-only fine-tuning --
    # it implies --train-base's unfreezing/saving machinery too, without
    # needing --train-base also passed explicitly. --scratch uses that same
    # full-train unfreezing/saving setup, just starting from a randomly
    # initialized base model instead of a pretrained one.
    full_train = args.full_train or args.scratch
    train_base = args.train_base or full_train
    # use_base_loss gates only the mastery-prediction loss/calc_labels
    # machinery, separately from train_base's unfreezing/saving: --no-base-loss
    # still lets --train-base/--full-train's unfrozen base-model parameters
    # train, just driven purely by gradients from the answer-scoring loss
    # (e.g. through concept_logits feeding the scorer) instead of also this
    # auxiliary supervised loss.
    use_base_loss = train_base and not args.no_base_loss

    class_weights = None
    if args.balance:
        class_weights = compute_class_weights(students, train_ids, max_seq_len, beta=args.beta).to(device)
    elif args.proportion:
        class_weights = compute_proportion_weights(students, train_ids, max_seq_len).to(device)
    #end if/elif
    if class_weights is not None:
        print(f"Class weights (incorrect, correct): {class_weights.tolist()}", flush=True)
    #end if

    focal_gamma = args.focal_gamma if args.focal else None

    # --steadiness: (lambda_r, lambda_w1, lambda_w2) for steadiness_loss's
    # DKT+-derived r-loss/w1-loss/w2-loss terms, or None to skip them
    # entirely (see train_one_epoch's steadiness_lambdas arg).
    steadiness_lambdas = (args.lambda_r, args.lambda_w1, args.lambda_w2) if args.steadiness else None

    def build_train_tensors(students, ids, num_topics, max_seq_len):
        """(sphere, question_topic, chosen_slot)[, calc_labels] for one
        bucket's ids -- see make_bucket_loaders. calc_labels is only
        appended when use_base_loss is set (base_build_padded_tensors called
        over the same ids/max_seq_len as build_answer_tensors above, so it
        lines up batch-for-batch with sphere/question_topic/chosen_slot)."""
        tensors = build_answer_tensors(students, ids, num_topics, max_seq_len)
        if use_base_loss:
            _, calc = base_build_padded_tensors(students, ids, num_topics, prereq_closure, max_seq_len)
            tensors = tensors + (calc,)
        #end if
        return tensors
    #end build_train_tensors

    # Nothing is pre-padded here: train_loaders buckets train_ids by length
    # into BUCKETS (make_bucket_loaders) so each batch is padded only to its
    # own bucket's max length, and evaluate_in_batches pads each eval chunk
    # independently after sorting student_ids by length (sort_by_trace_length)
    # -- rather than padding a whole split to one shared max length up front.
    # Everything stays on CPU and is moved to the GPU per minibatch, which
    # also avoids materializing a whole split's activations in CUDA memory
    # at once (a risk at large num_students).

    if args.gru_only and args.with_concepts:
        raise ValueError("--gru-only and --with-concepts are mutually exclusive")
    #end if
    if args.gru_only and args.gnn_out:
        raise ValueError("--gru-only and --gnn-out are mutually exclusive")
    #end if
    # A pretrained checkpoint's parameter shapes fix its hidden size, so a
    # different one only makes sense for a randomly initialized base model.
    if args.hidden_size is not None and not args.scratch:
        raise ValueError("--hidden-size requires --scratch")
    #end if
    hidden_size = args.hidden_size if args.hidden_size is not None else BASE_HIDDEN_SHAPE

    # --gru-layers: unset leaves each base model class at its own default
    # depth (xKTGNNModel's/GRUModel's is one deeper than
    # xKTGNNWithConcepts').
    gru_layers_kwargs = {"gru_layers": args.gru_layers} if args.gru_layers is not None else {}

    if args.gru_only:
        # --local isn't passed here for any of the three: QuizRankingWrapper
        # sets base_model.local itself. --gnn-layers doesn't apply: GRUModel
        # has no RGCN.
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
        # num_misconceptions=0: Junyi has no misconception data, so
        # xKTGNNWithConcepts' misconception branch stays unused here -- see
        # its docstring.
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
    #end if/else

    if args.gru_only:
        default_base, default_fine_tuned, default_scratch = (
            BASE_MODEL_PATH_GRU_ONLY, FINE_TUNED_MODEL_PATH_GRU_ONLY, SCRATCH_MODEL_PATH_GRU_ONLY)
    elif args.with_concepts:
        default_base, default_fine_tuned, default_scratch = (
            BASE_MODEL_PATH_WITH_CONCEPTS, FINE_TUNED_MODEL_PATH_WITH_CONCEPTS, SCRATCH_MODEL_PATH_WITH_CONCEPTS)
    else:
        default_base, default_fine_tuned, default_scratch = (
            BASE_MODEL_PATH, FINE_TUNED_MODEL_PATH, SCRATCH_MODEL_PATH)
    #end if/else
    # --gnn-out: a _gnn_out variant of whichever of the above applies.
    if args.gnn_out:
        default_base, default_fine_tuned, default_scratch = (
            gnn_out_path(p) for p in (default_base, default_fine_tuned, default_scratch))
    #end if
    # --ood: the base checkpoint junyi_train.py --ood saved, and outputs that
    # don't overwrite the in-distribution ones.
    default_base, default_fine_tuned, default_scratch = (
        ood_path(p, args.ood) for p in (default_base, default_fine_tuned, default_scratch))

    base_model_path = args.base_model_path or default_base
    if not args.scratch:
        base_model.load_state_dict(torch.load(base_model_path, map_location=device))
    #end if

    # --propagate: the softmin head also reads every (transitive)
    # prerequisite of the queried topic -- the true prerequisite relation,
    # like prereq_closure's other uses, not --gkt-edge's overlay.
    wrapper = QuizRankingWrapper(
        base_model, HIDDEN_SHAPE, scorer_type=args.scorer_type,
        freeze_base=not train_base, full_train=full_train, local=args.local,
        prereq_closure=prereq_closure if args.propagate else None, log_tau=args.tau)
    wrapper.to(device)

    # Compared against the standard GKT baseline (gkt.py) with its default
    # sizes over the same num_topics -- built on CPU without torch.compile
    # purely to count its parameters, then discarded.
    gkt_params = count_parameters(GKTModel(num_topics, use_compile=False))
    base_params = count_parameters(wrapper.base_model)
    scorer_params = count_parameters(wrapper.scorer)
    total_params = count_parameters(wrapper)
    trainable_params = count_parameters(wrapper, trainable_only=True)
    print(
        f"Parameters: {total_params:,} total (base model {base_params:,}, scorer {scorer_params:,}), "
        f"{trainable_params:,} trainable", flush=True)
    print(
        f"Standard GKT (gkt.py defaults): {gkt_params:,} parameters -- "
        f"this model has {total_params / gkt_params:.2f}x as many "
        f"({trainable_params / gkt_params:.2f}x counting only trainable)", flush=True)

    init_loss, init_acc, init_auc = evaluate_in_batches(
        wrapper, students, valid_ids, num_topics, max_seq_len,
        edge_index, edge_type, BATCH_SIZE, device, class_weights=class_weights,
        focal_gamma=None, logit_lambda=args.logit_lambda, eps=args.eps, half=args.half)
    print(f"Initial validation loss: {init_loss:.4f}, accuracy: {init_acc:.4f}, AUC: {init_auc:.4f}", flush=True)

    train_loaders = make_bucket_loaders(
        students, train_ids, num_topics, max_seq_len, args.batch_size, device, build_train_tensors)

    # wrapper.parameters() covers the base model too; whichever of its
    # parameters are frozen (all of it by default, or everything but its MLP
    # head when --train-base is set -- see QuizRankingWrapper) have
    # requires_grad=False, and the optimizer skips those.
    optimizer = optim.AdamW(wrapper.parameters(), lr=args.lr, weight_decay=args.l2)
    # Same factor as gkt.py's scheduler -- halves the LR after
    # args.lr_patience consecutive epochs without a new best validation
    # loss/AUC (independent of, and by default shorter than, args.patience's
    # early-stopping window below). mode="max" under --maximize, since
    # ReduceLROnPlateau otherwise assumes the tracked quantity should
    # decrease.
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max" if args.maximize else "min", patience=args.lr_patience, factor=0.5)

    # Early stopping: validation loss (same --balance/--focal-weighted
    # objective as training -- see evaluate_in_batches) is checked every
    # epoch and drives early stopping. Validation accuracy and AUC are also
    # computed and printed every epoch as diagnostics (see
    # evaluate_in_batches), but they do not affect the stopping decision.
    # Training stops once
    # args.patience consecutive epochs pass without a new best (lowest)
    # validation loss, and the state loaded back into wrapper below is that
    # best epoch's, not necessarily the last one run.

    best_valid_metric = init_auc if args.maximize else init_loss
    scheduler.step(best_valid_metric)

    best_scorer_state = copy.deepcopy(wrapper.scorer.state_dict())
    best_base_state = copy.deepcopy(wrapper.base_model.state_dict()) if train_base else None
    epochs_without_improvement = 0

    for epoch in range(args.epochs):
        wrapper.train()
        train_loss, diagnostics = train_one_epoch(
            wrapper, train_loaders, optimizer, edge_index, edge_type, num_topics, device,
            use_base_loss=use_base_loss, class_weights=class_weights, focal_gamma=focal_gamma,
            logit_lambda=args.logit_lambda, eps=args.eps, verbose=args.verbose,
            prereq_closure=prereq_closure_device, steadiness_lambdas=steadiness_lambdas,
            l_plus_closure=l_plus_closure)

        v_loss, v_acc, v_auc = evaluate_in_batches(
            wrapper, students, valid_ids, num_topics, max_seq_len,
            edge_index, edge_type, BATCH_SIZE, device,
            class_weights=class_weights, focal_gamma=None, logit_lambda=args.logit_lambda, eps=args.eps,
            half=args.half)
        v_metric = v_auc if args.maximize else v_loss
        scheduler.step(v_metric)

        if args.verbose:
            # Collapse-investigation instrumentation (see train_one_epoch).
            print(
                f"Epoch {epoch + 1}: train loss {train_loss:.4f}, "
                f"correct-slot score mean/std {diagnostics['score_mean']:.4f}/{diagnostics['score_std']:.4f}, "
                f"scorer grad norm {diagnostics['scorer_grad_norm']:.4f}, "
                f"base grad norm {diagnostics['base_grad_norm']:.4f}, "
                f"AUC {diagnostics['auc']:.4f}, v_loss {v_loss:.4f}, v_acc {v_acc:.4f}, v_auc {v_auc:.4f}",
                flush=True,
            )
        else:
            print(f"Epoch {epoch + 1}: train loss {train_loss:.4f}, v_loss {v_loss:.4f}, v_acc {v_acc:.4f}, v_auc {v_auc:.4f}", flush=True)
        #end if/else

        improved = v_metric > best_valid_metric if args.maximize else v_metric < best_valid_metric
        if improved:
            best_valid_metric = v_metric
            best_scorer_state = copy.deepcopy(wrapper.scorer.state_dict())
            if train_base:
                best_base_state = copy.deepcopy(wrapper.base_model.state_dict())
            #end if
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                metric_name = "AUC" if args.maximize else "loss"
                print(
                    f"Early stopping at epoch {epoch + 1}: no validation {metric_name} "
                    f"improvement in {args.patience} epochs (best: {best_valid_metric:.4f}).",
                    flush=True,
                )
                break
            #end if
        #end if/else
    #end for

    wrapper.scorer.load_state_dict(best_scorer_state)
    if train_base:
        wrapper.base_model.load_state_dict(best_base_state)
    #end if

    # Same max_seq_len cap as training/validation: the recurrence was never
    # trained past max_seq_len steps, and uncapped, the few 1,000+-step
    # students would dominate the test step count.
    test_loss, test_acc, test_auc = evaluate_in_batches(
        wrapper, students, test_ids, num_topics, max_seq_len,
        edge_index, edge_type, args.eval_batch_size, device, class_weights=class_weights,
        focal_gamma=None, logit_lambda=args.logit_lambda, eps=args.eps, half=args.half)
    print(f"Test loss: {test_loss:.4f}, accuracy: {test_acc:.4f}, AUC: {test_auc:.4f}", flush=True)

    answer_model_path = args.model_path or ood_path(default_answer_model_path(args.scorer_type, args.propagate), args.ood)
    os.makedirs(os.path.dirname(answer_model_path), exist_ok=True)
    torch.save(wrapper.scorer.state_dict(), answer_model_path)

    if train_base:
        # --scratch never loaded/adapted the pretrained checkpoint, so its
        # output is a new model, not a fine-tuned one -- save it separately
        # rather than under the fine-tuned path. Each also has separate
        # --with-concepts/--gru-only defaults, since the three base
        # architectures' state_dicts aren't interchangeable.
        if args.scratch:
            base_model_output_path = args.scratch_model_path or default_scratch
        else:
            base_model_output_path = args.fine_tuned_model_path or default_fine_tuned
        #end if/else
        os.makedirs(os.path.dirname(base_model_output_path), exist_ok=True)
        torch.save(wrapper.base_model.state_dict(), base_model_output_path)
    #end if
#end main


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a QuizRankingWrapper's answer-scoring head on top of a frozen, "
                     "pretrained junyi_train.py model."
    )
    parser.add_argument(
        "--scorer-type", choices=SCORER_TYPES, default="gnn",
        help="Answer-scoring head to train: 'gnn' (AnswerScorerGNN, a two-layer GCN), "
             "'deepset' (AnswerScorerDeepSet, a two-layer Deep Set graph update), "
             "'copy' (AnswerScorerCopy, a zero-parameter baseline that copies the queried "
             "topic's own sphere logit), or 'softmin' (AnswerScorerSoftmin, adapted from "
             "xktsim_answer.py's SoftminScorer: BCE logit n * m + bias, where m is a "
             "fixed-temperature (--tau) soft minimum of the n concept sphere logits and bias "
             "is learned -- see junyi_answer.py). "
             "Default: %(default)s",
    )
    parser.add_argument("--tau", type=float, default=LOG_TAU, help=TAU_HELP)
    parser.add_argument(
        "--propagate", action="store_true",
        help="With --scorer-type softmin only: the soft minimum runs over the queried "
             "topic plus every topic it (transitively) requires, per the prerequisite "
             "closure, instead of the queried topic alone. Saved to "
             f"{ANSWER_MODEL_PATH_SOFTMIN_PROPAGATE} instead of {ANSWER_MODEL_PATH_SOFTMIN}.",
    )
    parser.add_argument(
        "--train-base", action="store_true",
        help="Also fine-tune the pretrained base xKTGNNModel's MLP "
             "prediction head (sl1/slayernorm/sout -- see "
             "xKTGNNModel.mlp_parameters) jointly with the answer-scoring "
             "head, instead of keeping the whole base model frozen; the "
             "GRU+RGCN+attention trunk stays frozen (see --full-train to "
             "also unfreeze it). Adds junyi_train.py's mastery-prediction "
             "loss (junyi_train.loss_func, over calc_labels built the same "
             "way as junyi_train.py's build_padded_tensors) to the "
             "answer-scoring loss each training step, and saves the "
             "fine-tuned base model to --fine-tuned-model-path afterwards "
             "(the pretrained checkpoint at --base-model-path is left "
             "untouched). Default: frozen (scorer-only training).",
    )
    parser.add_argument(
        "--full-train", action="store_true",
        help="Fine-tune the entire pretrained base xKTGNNModel -- the "
             "GRU+RGCN+attention trunk (which stays frozen even under "
             "--train-base) as well as its MLP prediction head -- jointly "
             "with the answer-scoring head, instead of just that head or "
             "keeping the whole base model frozen. Implies --train-base's "
             "behavior: junyi_train.py's mastery-prediction loss "
             "(junyi_train.loss_func, over calc_labels built the same way "
             "as junyi_train.py's build_padded_tensors) is added to the "
             "answer-scoring loss each training step, and the fine-tuned "
             "base model is saved to --fine-tuned-model-path afterwards "
             "(the pretrained checkpoint at --base-model-path is left "
             "untouched) -- --train-base does not also need to be passed. "
             "Default: trunk stays frozen.",
    )
    parser.add_argument(
        "--scratch", action="store_true",
        help="Train the base xKTGNNModel from scratch (randomly "
             "initialized) instead of loading the pretrained checkpoint at "
             "--base-model-path -- this is not fine-tuning, since no "
             "pretrained weights are loaded or adapted. Uses the exact same "
             "labels/losses as --full-train -- the mastery-prediction loss "
             "(junyi_train.py's loss_func, over calc_labels built the same "
             "way as junyi_train.py's build_padded_tensors) is added to the "
             "answer-scoring loss each training step, and the whole base "
             "model (trunk included) is trained jointly with the "
             "answer-scoring head and saved to --scratch-model-path "
             "afterwards (not --fine-tuned-model-path, since this is a new "
             "model rather than a fine-tuned derivative of the pretrained "
             "checkpoint). Default: load the pretrained checkpoint.",
    )
    parser.add_argument(
        "--hidden-size", type=int, default=None,
        help="Under --scratch, the base model's hidden size (junyi_model.py's "
             "hidden_size: the width of its GRU/RGCN/attention hidden states "
             "and embeddings). Requires --scratch, since a pretrained "
             "checkpoint's parameter shapes fix its hidden size. Not the "
             "answer-scoring head's width, which stays "
             f"{HIDDEN_SHAPE}. Default: {BASE_HIDDEN_SHAPE}.",
    )
    parser.add_argument(
        "--gru-layers", type=int, default=None,
        help="Total depth of the base model's per-topic GRU stack (>= 1). "
             "All layers but the last run up front over the whole sequence "
             "as one batched GRU (sgru_l0); the last is the sequential cell "
             "inside the timestep loop (sgru_l1). With 1, there is no "
             "sgru_l0 and sgru_l1 reads the per-topic input directly. "
             "Changes the state_dict, so it must match what "
             "--base-model-path's checkpoint was trained with. Default: the "
             "base model's own (3, or 2 under --with-concepts without "
             "--gnn-out).",
    )
    parser.add_argument(
        "--gnn-layers", type=int, default=2,
        help="Number of RGCN layers in the base model's RGCNBlock (>= 1). "
             "Ignored under --gru-only. Changes the state_dict, so it must "
             "match what --base-model-path's checkpoint was trained with. "
             "Default: %(default)s.",
    )
    parser.add_argument(
        "--mlp-layers", type=int, default=2,
        help="Number of linear layers in the base model's prediction head "
             "(>= 1): mlp-layers - 1 hidden layers (Linear -> relu -> "
             "dropout -> LayerNorm), then the scalar output layer (sout); "
             "1 is sout alone. All of them are what --train-base unfreezes. "
             "Changes the state_dict, so it must match what "
             "--base-model-path's checkpoint was trained with. "
             "Default: %(default)s.",
    )
    parser.add_argument(
        "--no-layernorm", action="store_true",
        help="Replace every LayerNorm in the base model (RGCNBlock's "
             "per-layer norms and the prediction head's slayernorm{i}) "
             "with the identity. Changes the state_dict "
             "(Identity has no weight/bias), so it must match what "
             "--base-model-path's checkpoint was trained with.",
    )
    parser.add_argument(
        "--no-gnn-bias", action="store_true",
        help="Build every RGCN layer in the base model's RGCNBlock without "
             "its additive bias. Ignored under --gru-only. Changes the "
             "state_dict (no convN.bias), so it must match what "
             "--base-model-path's checkpoint was trained with.",
    )
    parser.add_argument(
        "--logit-softcap", type=float, default=LOGIT_SOFTCAP,
        help="Soft-cap the base xKTGNNModel's per-topic logits to "
             "(-C, C) via C * tanh(x / C). 0 disables it. Ignored under "
             "--gru-only/--with-concepts, except that --gnn-out applies it "
             "under --with-concepts too. Default: %(default)s.",
    )
    parser.add_argument(
        "--no-base-loss", action="store_true",
        help="Under --train-base/--full-train/--scratch, skip adding "
             "junyi_train.py's mastery-prediction loss (junyi_train.loss_func, "
             "over calc_labels) to the answer-scoring loss each training "
             "step -- the base model's unfrozen parameters (its MLP head "
             "under --train-base, or the entire model under --full-train/"
             "--scratch) still train, driven purely by gradients from the "
             "answer-scoring loss instead of also this auxiliary supervised "
             "loss. No effect if none of --train-base/--full-train/--scratch "
             "is set, since the base model is fully frozen either way. "
             "Default: mastery-prediction loss included.",
    )
    parser.add_argument(
        "--steadiness", action="store_true",
        help="Add DKT+'s (Yeung & Yeung 2018, see junyi_dkt_plus.py) "
             "reconstruction (r-loss) and waviness (w1-loss/w2-loss) "
             "regularization terms to the training loss each step, adapted "
             "to xKTGNNModel's already-shifted output convention (see "
             "steadiness_loss for the resulting t/t-1 index pairing, in "
             "place of DKT+'s original t/t+1). Uses this same batch's "
             "concept_logits/question_topic/chosen_slot/valid -- no extra "
             "tensors needed. Like --train-base's mastery-prediction loss, "
             "this only affects the loss actually backpropagated, not the "
             "reported/early-stopping validation loss (see "
             "evaluate_in_batches). Default: off.",
    )
    parser.add_argument(
        "--l-plus", action="store_true",
        help="Add l_plus_loss to the training loss each step: on every "
             "correct answer, push up the concept logit of the question's "
             "own topic and of each of its (transitive) prerequisites. "
             "Positive-only -- it never pushes a logit down. Like "
             "--steadiness, this only affects the loss actually "
             "backpropagated, not the reported/early-stopping validation "
             "loss. Default: off.",
    )
    parser.add_argument(
        "--lambda-r", type=float, default=LAMBDA_R,
        help=f"--steadiness: weight of the reconstruction regularization term (r-loss). Default: {LAMBDA_R}.",
    )
    parser.add_argument(
        "--lambda-w1", type=float, default=LAMBDA_W1,
        help=f"--steadiness: weight of the L1 waviness regularization term (w1-loss). Default: {LAMBDA_W1}.",
    )
    parser.add_argument(
        "--lambda-w2", type=float, default=LAMBDA_W2,
        help=f"--steadiness: weight of the L2 waviness regularization term (w2-loss). Default: {LAMBDA_W2}.",
    )
    parser.add_argument(
        "--patience", type=int, default=PATIENCE,
        help="Early stopping: training stops once this many consecutive "
             "epochs pass without a new best (lowest, or highest under "
             "--maximize) validation loss/AUC -- checked every epoch (see "
             "main()). The scorer (and, under --train-base/--full-train, "
             "the base model) loaded before test evaluation/saving is the "
             f"best epoch's. Default: {PATIENCE}.",
    )
    parser.add_argument(
        "--lr-patience", type=int, default=LR_PATIENCE,
        help="LR scheduler: halve the learning rate once this many "
             "consecutive epochs pass without a new best (lowest, or "
             "highest under --maximize) validation loss/AUC -- checked "
             "every epoch (see main()'s ReduceLROnPlateau). Independent of "
             "--patience's early-stopping window; typically set shorter so "
             "the LR drops before training stops outright. "
             f"Default: {LR_PATIENCE}.",
    )
    parser.add_argument(
        "--maximize", action="store_true",
        help="Drive the LR scheduler and early stopping off validation AUC "
             "(maximize) instead of validation loss (minimize, the "
             "default). AUC is always computed regardless (see "
             "evaluate_in_batches) and printed every epoch either way -- "
             "this only changes which of the two decides 'best epoch' and "
             "'no improvement'. Useful under --focal/--balance, where the "
             "raw validation loss can stay flat/misleading even as the "
             "model's correct-vs-incorrect ranking keeps improving. "
             "Default: minimize validation loss.",
    )
    balance_group = parser.add_mutually_exclusive_group()
    balance_group.add_argument(
        "--proportion", action="store_true",
        help="Apply proportion class weighting (see "
             "compute_proportion_weights) to the answer-scoring "
             "cross-entropy loss: incorrect and correct answers' losses are "
             "weighted in the ratio n_correct : n_incorrect (over the "
             "training split), normalized so the weight averages 1 per "
             "example -- i.e. n / (2 n_incorrect) and n / (2 n_correct). Applied to "
             "validation/test loss exactly as --balance is. Mutually "
             "exclusive with --balance. Default: unweighted.",
    )
    balance_group.add_argument(
        "--balance", action="store_true",
        help="Apply class-balanced loss weighting based on the effective "
             "number of samples (Cui et al. 2019, "
             "https://arxiv.org/pdf/1901.05555, computed over the training "
             "split's labels_correct -- see compute_class_weights) to the "
             "answer-scoring cross-entropy loss, to offset Junyi's class "
             "imbalance (students answer correctly the vast majority of the "
             "time). Also applied to the reported/early-stopping validation "
             "loss and the final test loss (see evaluate_in_batches), so "
             "they track the same objective as training. Not applied to the "
             "--train-base/--full-train mastery-prediction loss. "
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
             "https://arxiv.org/pdf/1708.02002 -- see "
             "answer_cross_entropy_loss) instead of plain cross-entropy for "
             "the answer-scoring loss: each instance's loss is scaled by "
             "(1 - p_t)^--focal-gamma, down-weighting easy/already-confident "
             "instances so training concentrates on hard ones. Stacks with "
             "--balance (alpha-balanced focal loss). Also applied to the "
             "reported/early-stopping validation loss and the final test "
             "loss (see evaluate_in_batches), so they track the same "
             "objective as training. Not applied to the "
             "--train-base/--full-train mastery-prediction loss. "
             "Default: plain cross-entropy.",
    )
    parser.add_argument(
        "--focal-gamma", type=float, default=FOCAL_GAMMA,
        help="Focusing parameter for --focal: 0 reduces to plain "
             "cross-entropy, larger values concentrate the loss more "
             f"strongly on hard/misclassified instances. Default: {FOCAL_GAMMA}.",
    )
    parser.add_argument(
        "--logit-lambda", type=float, default=LOGIT_LAMBDA,
        help="Weight of the correct-slot logit's L2 regularization term "
             "(answer_cross_entropy_loss), which discourages that logit "
             "from drifting towards the float32 overflow LOGIT_CLAMP "
             f"otherwise only bounds after the fact. Default: {LOGIT_LAMBDA}.",
    )
    parser.add_argument(
        "--eps", type=float, default=EPS,
        help="Label smoothing factor for the answer-scoring loss "
             "(answer_cross_entropy_loss): the chosen-slot 0/1 target is "
             "replaced by eps/2 (incorrect) or 1 - eps/2 (correct) before "
             "the BCE call, so the correct-slot logit is never pushed "
             "towards +-infinity to satisfy a hard target. Also applied to "
             "the reported/early-stopping validation loss and the final "
             "test loss (see evaluate_in_batches), so they track the same "
             "objective as training. 0 (default) is plain, unsmoothed BCE.",
    )
    parser.add_argument(
        "--bptt", type=int, default=TRUNCATED_BPTT_STEPS,
        help="Truncated BPTT window for the base xKTGNNModel's sequential "
             "GRUCell+RGCN recurrence (xKTGNNModel.hidden_states): the carried "
             "hidden state is detached every this-many timesteps, so a label at "
             "step t backpropagates through at most this many preceding steps "
             "of the recurrence, rather than the whole, "
             "possibly-thousands-of-steps-long trace. Only matters when the "
             "trunk is actually being backpropagated through, i.e. under "
             "--full-train or --scratch -- --train-base only trains the MLP "
             "head, so hidden_states still runs under no_grad and this is a "
             f"no-op there. Default: {TRUNCATED_BPTT_STEPS}.",
    )
    parser.add_argument(
        "--lr", type=float, default=LR,
        help="Learning rate for the optimizer, applied to the scorer's "
             "parameters and -- if --train-base or --full-train is set -- "
             "the base model's MLP head parameters (--train-base) or its "
             f"entire parameter set (--full-train) too. Default: {LR}.",
    )
    parser.add_argument(
        "--dropout", type=float, default=DROPOUT,
        help="Dropout ratio for the base xKTGNNModel (shared by its GRU, "
             "RGCNBlock, causal self-attention, and MLP head). Only has an "
             "effect where QuizRankingWrapper.train() actually puts the "
             "corresponding submodule in train() mode: the whole trunk under "
             "--full-train/--scratch, or just the MLP head's dropout under "
             f"--train-base -- a no-op otherwise. Default: {DROPOUT}.",
    )
    parser.add_argument(
        "--num-students", type=int, default=None,
        help="Number of students to load from the dataset, split into train/valid/test using "
             "the exact same reproducible selection/split as junyi_train.py. "
             "Default: the entire dataset.",
    )
    parser.add_argument("--ood", action="store_true", help=OOD_HELP)
    parser.add_argument(
        "--min-steps", type=int, default=0,
        help="Remove every training-split student with fewer than this many "
             "interactions (their full trace length, before --half/"
             "--max-seq-len truncation). Validation and test splits are "
             "unaffected. 0 disables filtering. Default: %(default)s.",
    )
    parser.add_argument(
        "--max-seq-len", type=int, default=MAX_SEQ_LEN,
        help="Cap each student's trace to at most this many of their earliest "
             "interactions before padding. Junyi sequence lengths are extremely "
             "long-tailed (some students have 20,000+ interactions); since every "
             "sequence in a split is padded to its longest member and the frozen "
             "base model's causal attention cost is quadratic in sequence length, "
             "a single uncapped outlier can exhaust CUDA memory for the whole "
             f"batch. Pass 0 to disable capping. Default: {MAX_SEQ_LEN}.",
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
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--l2", type=float, default=L2)
    parser.add_argument(
        "--half", action="store_true",
        help=HALF_HELP + " Under --base-model-path, pair it with a base checkpoint trained "
             "with --half too, so the normalization scales match.",
    )
    parser.add_argument(
        "--to-ones", action="store_true",
        help="Binarize the exposure (attempt count) and feedback (hint count) "
             "inputs: 1 where the count is nonzero, 0 where it is zero. "
             "Applied before clipping and max-normalization, so both fields "
             "stay exactly 0/1. Under --base-model-path, pair it with a base "
             "checkpoint trained on the same kind of input.",
    )
    parser.add_argument(
        "--log-vals", action="store_true",
        help="Log-scale the exposure (attempt count) and feedback (hint "
             "count) inputs as log(1 + x), after clipping them at 20 and "
             "before max-normalization, to compress their long tails. Has no "
             "effect combined with --to-ones (0/1 values stay 0/1 after "
             "normalization). Under --base-model-path, pair it with a base "
             "checkpoint trained on the same kind of input.",
    )
    parser.add_argument(
        "--norm-time", action="store_true",
        help="Log-scale the delta-t input (hours since the previous "
             "interaction) as log(1 + dt), before max-normalization, to compress its long tail. Under "
             "--base-model-path, pair it with a base checkpoint trained on "
             "the same kind of input.",
    )
    parser.add_argument(
        "--norm-input", action="store_true",
        help="After all other input preprocessing (--to-ones/clip/--log-vals/"
             "--norm-time/max-normalization), divide exposure, hints and dt "
             "by their standard deviation over the training split's nonzero "
             "entries, so the nonzero inputs have unit variance. Scale-only "
             "(no mean subtraction), so zeros stay zero for the models' "
             "exposure > 0 dispatch. Under --base-model-path, pair it with a "
             "base checkpoint trained on the same kind of input.",
    )
    parser.add_argument("--traces-path", default=TRACES_PATH)
    parser.add_argument("--prerequisite-path", default=PREREQUISITE_PATH)
    parser.add_argument(
        "--gkt-edge", action="store_true",
        help="Additionally add edges from gkt_preprocess.py's statistics-based transition "
             "graph (--gkt-traces-path), computed only from the training-split students (see "
             "junyi_train.gkt_edge_adjacency), on top of the ground-truth prerequisite edges fed "
             "to the base RGCN. By default an edge is added wherever the training-set transition "
             f"strength exceeds {GKT_EDGE_THRESHOLD}; see --transition-mass. Does not affect "
             "prereq_closure's mastery-label propagation, which stays grounded in the true "
             "prerequisite relation only. Must match what --base-model-path's checkpoint was "
             "trained with (junyi_train.py's --gkt-edge). Default: off.",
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
             "--gkt-edge. Must match --base-model-path's checkpoint. Default: off.",
    )
    parser.add_argument(
        "--transition-min-count", type=int, default=TRANSITION_MIN_COUNT,
        help="Under --gkt-edge --transition-mass, the fewest observed transitions an edge "
             f"needs. Must match --base-model-path's checkpoint. Default: {TRANSITION_MIN_COUNT}.",
    )
    parser.add_argument(
        "--local", action="store_true",
        help="Restrict each timestep's GNN update in the base model "
             "(junyi_model.py's xKTGNNModel/xKTGNNWithConcepts) to the "
             "neighborhood of the spheres exposed at that timestep: only "
             "the exposed spheres and the global node send RGCN messages; "
             "the exposed spheres and their graph neighbors are updated; "
             "every other sphere's hidden state is held exactly at its "
             "previous-timestep value instead of being recomputed by the "
             "GRUCell+RGCN step. Passed through to the wrapped base model "
             "via QuizRankingWrapper. Default: every sphere sends and is "
             "updated every timestep.",
    )
    parser.add_argument(
        "--multiple-gru", action="store_true",
        help="Construct the base model (junyi_model.py's xKTGNNModel/"
             "xKTGNNWithConcepts) with a MultiGRU in place of its single "
             "sequential GRUCell (sgru_l1): two separate GRUCells, "
             "dispatched per sphere/timestep on that sphere's raw exposure "
             "this timestep -- exposure > 0 routes through the 'update' "
             "cell, exposure == 0 through the 'maintain' cell. Unlike "
             "--local this changes the base model's parameters, so a "
             "pretrained checkpoint must itself have been trained with "
             "--multiple-gru to load correctly under --base-model-path -- "
             "it cannot be toggled after construction. Default: a single "
             "shared GRUCell.",
    )
    parser.add_argument(
        "--full-gnn", action="store_true",
        help="Construct the base model's graph convolutions (junyi_model.py's "
             "RGCNConv, via xKTGNNModel/xKTGNNWithConcepts' RGCNBlock) with "
             "a full weight matrix per relation instead of RGCN's basis "
             "decomposition, dropping the "
             f"NUM_BASES (={NUM_BASES}) regularization: each relation's "
             "transform is then unconstrained rather than a num_bases-term "
             "combination of a basis shared across relations. Like "
             "--multiple-gru this changes the base model's parameters (each "
             "conv's basis/att are replaced by a single weight), so a "
             "pretrained checkpoint must itself have been trained with "
             "--full-gnn to load correctly under --base-model-path. Default: "
             "basis-decomposed RGCN.",
    )
    parser.add_argument(
        "--with-concepts", action="store_true",
        help="Use xKTGNNWithConcepts (junyi_model.py) as the base model "
             "instead of xKTGNNModel: adds a trained per-topic concept "
             "embedding, concatenated onto that topic's GRU hidden state "
             "before the RGCN sees it. Also switches --base-model-path/"
             "--fine-tuned-model-path/--scratch-model-path's defaults to "
             "their with-concepts counterparts, since the two "
             "architectures' state_dicts aren't interchangeable. Default: "
             "plain xKTGNNModel.",
    )
    parser.add_argument(
        "--gru-only", action="store_true",
        help="Use GRUModel (junyi_model.py) as the base model instead of "
             "xKTGNNModel: the same architecture with the RGCN removed, so "
             "each topic's hidden state evolves independently (the "
             "per-example student GRU is kept). --full-gnn has no effect. "
             "Also switches --base-model-path/--fine-tuned-model-path/"
             "--scratch-model-path's defaults to their gru-only "
             "counterparts. Mutually exclusive with --with-concepts.",
    )
    parser.add_argument(
        "--gnn-out", action="store_true",
        help="Use GRUModelWithRGCN (junyi_model.py) as the base model: "
             "instead of interleaving the GRU and RGCN at every timestep, "
             "the whole GRU stack runs over the full sequence first and the "
             "RGCN is then applied to its output at each timestep, feeding "
             "the MLP head. Takes every option xKTGNNModel/"
             "xKTGNNWithConcepts do (--with-concepts included, which also "
             "adds xKTGNNWithConcepts' forget gate, here blending each RGCN "
             "output with that step's GRU output); --bptt truncates sgru_l1 "
             "and the student GRU (there's no GRU+RGCN recurrence). Not "
             "combinable with --gru-only. Switches the default model paths "
             "to _gnn_out variants of the plain/--with-concepts ones.",
    )
    parser.add_argument(
        "--out-bias", action="store_true",
        help="Add a trained per-topic scalar bias (junyi_model.py's "
             "xKTGNNModel/xKTGNNWithConcepts out_bias) to the base model, "
             "added directly to sout's output -- bypassing the RGCN/"
             "attention/sl1/sout layers that are otherwise shared across "
             "every topic. Under --scratch this trains jointly with the "
             "rest of the (unfrozen) base model; without --scratch, it must "
             "match whatever --base-model-path's checkpoint was trained "
             "with (--out-bias changes the base model's state_dict shape, "
             "so a mismatched checkpoint fails to load). Default: no "
             "per-topic bias.",
    )
    parser.add_argument(
        "--out-global", action="store_true",
        help="Give the base model's per-example global node outgoing edges: "
             "it sends an RGCN message to every topic node (global -> topic). "
             "Combinable with --in-global. Ignored under --gru-only. Only the "
             "edge pattern changes, not the state_dict, so any checkpoint "
             "still loads. Default: no outgoing global edges.",
    )
    parser.add_argument(
        "--in-global", action="store_true",
        help="Give the base model's per-example global node incoming edges: "
             "every topic node sends it an RGCN message (topic -> global). "
             "Combinable with --out-global. Ignored under --gru-only. "
             "Default: no incoming global edges.",
    )
    parser.add_argument(
        "--base-model-path", default=None,
        help="Path to the pretrained base model's state_dict, loaded from "
             "unless --scratch is set. Never written to by this script -- "
             "see --fine-tuned-model-path/--scratch-model-path. Default: "
             f"{BASE_MODEL_PATH} (or {BASE_MODEL_PATH_WITH_CONCEPTS} under "
             f"--with-concepts, {BASE_MODEL_PATH_GRU_ONLY} under --gru-only), with an "
             "_ood suffix under --ood.",
    )
    parser.add_argument(
        "--model-path", default=None,
        help="Path the trained answer-scoring head's state_dict is saved to. "
             "The base model's save path is set separately by "
             "--fine-tuned-model-path/--scratch-model-path. Default: "
             f"{ANSWER_MODEL_PATH} (or {ANSWER_MODEL_PATH_DEEPSET} under "
             f"--scorer-type deepset, {ANSWER_MODEL_PATH_COPY} under --scorer-type copy, "
             f"{ANSWER_MODEL_PATH_SOFTMIN} under --scorer-type softmin, "
             f"{ANSWER_MODEL_PATH_SOFTMIN_PROPAGATE} under --scorer-type softmin "
             "--propagate), with an _ood suffix under --ood.",
    )
    parser.add_argument(
        "--fine-tuned-model-path", default=None,
        help="Path the fine-tuned base model is saved to under "
             "--train-base/--full-train, instead of overwriting "
             f"--base-model-path. Default: {FINE_TUNED_MODEL_PATH} (or "
             f"{FINE_TUNED_MODEL_PATH_WITH_CONCEPTS} under --with-concepts, "
             f"{FINE_TUNED_MODEL_PATH_GRU_ONLY} under --gru-only), with an _ood suffix "
             "under --ood.",
    )
    parser.add_argument(
        "--scratch-model-path", default=None,
        help="Path the base model trained under --scratch is saved to, "
             "instead of --fine-tuned-model-path -- a --scratch run never "
             "loads or adapts the pretrained checkpoint, so its output is a "
             f"new model rather than a fine-tuned one. Default: {SCRATCH_MODEL_PATH} "
             f"(or {SCRATCH_MODEL_PATH_WITH_CONCEPTS} under --with-concepts, "
             f"{SCRATCH_MODEL_PATH_GRU_ONLY} under --gru-only), with an _ood suffix "
             "under --ood.",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Track and print per-epoch diagnostics (correct-slot score "
             "mean/std, scorer/base grad norm, AUC -- see "
             "train_one_epoch) alongside the training loss. These have a "
             "real per-batch cost (grad norm's .item() calls force a GPU "
             "sync every batch; AUC re-sorts the whole epoch's pooled "
             "scores), so they're skipped by default -- only the training "
             "loss is printed each epoch.",
    )
    args = parser.parse_args()
    if args.propagate and args.scorer_type != "softmin":
        parser.error("--propagate requires --scorer-type softmin")
    #end if
    return args
#end parse_args

if __name__ == "__main__":
    main()
#end if
