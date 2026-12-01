import argparse
import copy
import os
import random

import torch
import torch.nn.functional as F
from torch import optim

torch.set_float32_matmul_precision('high')

from typing import Optional

from .assistments_model import HIDDEN_SHAPE as BASE_HIDDEN_SHAPE
from .assistments_model import xKTGNNModel, xKTGNNWithConcepts, GRUModel, GRUModelWithRGCN, GRUModelWithRGCNIn, CONCEPT_MODES, GNN_HIDDEN_SHAPE, TOPIC_INPUT_LENGTH, TRUNCATED_BPTT_STEPS
from .assistments_answer import (
    QuizRankingWrapper, SCORER_TYPES, build_answer_graph, ANSWER_SLOTS, CORRECT_SLOT, INCORRECT_SLOT,
)
from .assistments_dkt_plus import LAMBDA_R, LAMBDA_W1, LAMBDA_W2, gather_topic_logit
from .gkt import GKTModel
from .assistments_train import (
    build_graph, prerequisite_closure, select_and_split_students, sort_by_trace_length,
    effective_number_weights, OOD_HELP, ood_path,
    log_transform_students, NORMALIZED_FIELDS,
    build_padded_tensors as base_build_padded_tensors,
    loss_func as base_loss_func,
    NUM_RELATIONS, NUM_BASES, DROPOUT, MAX_SEQ_LEN,
    EFFECTIVE_NUM_BETA, FOCAL_GAMMA, PATIENCE, LOGIT_CLAMP,
    MODEL_PATH as BASE_MODEL_PATH,
    MODEL_PATH_WITH_CONCEPTS as BASE_MODEL_PATH_WITH_CONCEPTS,
    MODEL_PATH_GRU_ONLY as BASE_MODEL_PATH_GRU_ONLY,
    with_concepts_path, check_concept_flags,
    load_graph_adjacencies, TRANSITION_THRESHOLD, TRANSITION_MASS, TRANSITION_MIN_COUNT,
    TRACES_PATH, PREREQUISITE_PATH,
    halve_students, latter_half_mask, HALF_HELP,
)

# junyi_answer_train.py has a --gkt-edge flag that overlays gkt_preprocess.py's
# statistics-based transition edges onto the ground-truth prerequisite graph
# the base RGCN conditions on. There is no counterpart here, and nothing to
# overlay: ASSISTments ships no prerequisite relations, so those same
# training-split transition statistics already *are* the base graph -- see
# assistments_train.build_prerequisite_adjacency, whose --transition-threshold
# is the knob --gkt-edge's hardcoded 0.5 used to be, and
# assistments_train.load_graph_adjacencies for --transition-mass.

ANSWER_MODEL_PATH = os.path.join("data", "models", "assistments", "assistments_answer.pt")
ANSWER_MODEL_PATH_DEEPSET = os.path.join("data", "models", "assistments", "assistments_answer_deepset.pt")
ANSWER_MODEL_PATH_COPY = os.path.join("data", "models", "assistments", "assistments_answer_copy.pt")

# Where a fine-tuned base model (--train-base/--full-train) is saved --
# distinct from --base-model-path (BASE_MODEL_PATH, assistments_train.py's
# MODEL_PATH) so fine-tuning never overwrites the pretrained checkpoint that
# --base-model-path loads from, which other runs (including future
# fine-tuning runs starting fresh from the pretrained model) depend on.
FINE_TUNED_MODEL_PATH = os.path.join("data", "models", "assistments", "assistments_base_finetuned.pt")
# --with-concepts counterpart of FINE_TUNED_MODEL_PATH: xKTGNNWithConcepts'
# state_dict (extra concept_embedding, differently-shaped RGCN conv1) isn't
# interchangeable with xKTGNNModel's, so it needs its own default output
# path -- see MODEL_PATH_WITH_CONCEPTS in assistments_train.py.
FINE_TUNED_MODEL_PATH_WITH_CONCEPTS = os.path.join("data", "models", "assistments", "assistments_base_with_concepts_finetuned.pt")
# --gru-only counterpart of FINE_TUNED_MODEL_PATH: GRUModel has no rgcn.*
# parameters -- see MODEL_PATH_GRU_ONLY in assistments_train.py.
FINE_TUNED_MODEL_PATH_GRU_ONLY = os.path.join("data", "models", "assistments", "assistments_base_gru_only_finetuned.pt")

# Where a --scratch-trained base model is saved -- kept separate from
# FINE_TUNED_MODEL_PATH because a --scratch run never loads or adapts the
# pretrained checkpoint at --base-model-path, so its output is a wholly new
# model, not a fine-tuned one; labeling/saving it as "fine-tuned" would be
# misleading to whatever later loads it expecting a base-model derivative.
SCRATCH_MODEL_PATH = os.path.join("data", "models", "assistments", "assistments_base_scratch.pt")
# --with-concepts counterpart of SCRATCH_MODEL_PATH -- see
# FINE_TUNED_MODEL_PATH_WITH_CONCEPTS.
SCRATCH_MODEL_PATH_WITH_CONCEPTS = os.path.join("data", "models", "assistments", "assistments_base_with_concepts_scratch.pt")
# --gru-only counterpart of SCRATCH_MODEL_PATH -- see
# FINE_TUNED_MODEL_PATH_GRU_ONLY.
SCRATCH_MODEL_PATH_GRU_ONLY = os.path.join("data", "models", "assistments", "assistments_base_gru_only_scratch.pt")

def gnn_position_path(path, position):
    """Default model path under --gnn-out/--gnn-in (position "out"/"in"):
    `path` with a _gnn_<position> suffix, since GRUModelWithRGCN's and
    GRUModelWithRGCNIn's state_dicts match none of the interleaved models'
    (nor each other's)."""
    root, ext = os.path.splitext(path)
    return f"{root}_gnn_{position}{ext}"
#end gnn_position_path


def check_model_flags(args):
    """--gnn-out/--gnn-in and --add-first only apply to the RGCN models,
    --gnn-out and --gnn-in are mutually exclusive, and --add-first needs an
    sgru_l0 (at least two GRU layers; unset --gru-layers means the RGCN
    models' default of 2)."""
    if args.gnn_out and args.gnn_in:
        raise ValueError("--gnn-out can't be combined with --gnn-in")
    #end if
    for flag, value in (("--gnn-out", args.gnn_out), ("--gnn-in", args.gnn_in)):
        if value and args.gru_only:
            raise ValueError(f"{flag} can't be combined with --gru-only")
        #end if
    #end for
    if args.add_first:
        if args.gru_only:
            raise ValueError("--add-first can't be combined with --gru-only")
        #end if
        if args.gru_layers is not None and args.gru_layers < 2:
            raise ValueError(f"--add-first requires --gru-layers >= 2, got {args.gru_layers}")
        #end if
    #end if
#end check_model_flags


BATCH_SIZE = 32
HIDDEN_SHAPE = 8
EPOCHS = 100
LR = 1e-2
L2 = 0.0
LR_PATIENCE = 5
LOGIT_LAMBDA = 0.00
EPS = 0.0
# See training_batches: relative noise on trace length when grouping
# training students into batches.
LENGTH_JITTER = 0.1


def build_answer_tensors(students, student_ids, num_topics, max_seq_len: Optional[int]=MAX_SEQ_LEN):
    """Builds a right-padded (max_len, batch, num_topics, TOPIC_INPUT_LENGTH)
    input tensor (identical convention to assistments_train.build_padded_tensors),
    a (max_len, batch) topic-index tensor giving the single question asked
    at each step (-1 where no question was asked, i.e. padding), and a
    (max_len, batch) tensor of which answer slot the student actually chose
    (assistments_answer.INCORRECT_SLOT / CORRECT_SLOT, per labels_correct).

    max_seq_len: if not None, each student's trace is truncated to at most
    this many of their *earliest* interactions before padding, bounding
    max_len regardless of student_ids -- see assistments_train.build_padded_tensors
    for why this is needed (ASSISTments' per-student sequence lengths are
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
        sphere[:T, i, :, 3] = s["incorrect"][:T].float()

        # Exactly one topic is asked about per real (non-padded) step;
        # traces.pt records it directly. (junyi_answer_train.py recovers it as
        # exposure.argmax(-1) instead, which silently resolves a step whose
        # attempt count was 0 -- and whose exposure row is therefore all
        # zeros -- to topic 0; see preprocess_assistments.build_traces.)
        question_topic[:T, i] = s["concept"][:T]
        chosen_slot[:T, i] = s["labels_correct"][:T].long()
    #end for

    return sphere, question_topic, chosen_slot
#end build_answer_tensors


def training_batches(students, student_ids, batch_size, jitter=LENGTH_JITTER):
    """One epoch's training batches, as lists of student ids: student_ids
    sorted by trace length (each length scaled by a random factor in
    [1 - jitter, 1 + jitter], so similar-length students land in different
    batches from epoch to epoch), cut into batch_size chunks, and returned
    in random order.

    Training runs on whole, uncapped traces (up to thousands of steps), so
    each batch is padded only to its own longest member -- grouping similar
    lengths keeps that padding small. This replaces
    assistments_train.make_bucket_loaders here, whose last bucket (>150
    steps) would pad every member to the longest trace in the training set."""
    ids = list(student_ids)
    random.shuffle(ids)
    ids.sort(key=lambda sid: students[sid]["exposure"].shape[0] * random.uniform(1 - jitter, 1 + jitter))
    batches = [ids[i:i + batch_size] for i in range(0, len(ids), batch_size)]
    random.shuffle(batches)
    return batches
#end training_batches


def compute_class_weights(students, student_ids, max_seq_len, beta=EFFECTIVE_NUM_BETA):
    """Effective-number class-balanced weights [w_incorrect, w_correct] (Cui
    et al. 2019, https://arxiv.org/pdf/1901.05555 -- see
    effective_number_weights) for INCORRECT_SLOT/CORRECT_SLOT, computed over
    student_ids' labels_correct -- truncated to max_seq_len the same way
    build_answer_tensors truncates each student's trace (earliest
    interactions first), so the weights match the class distribution
    training actually sees.

    ASSISTments students answer correctly about two thirds of the time;
    class-balancing each instance's answer_cross_entropy_loss term by its
    chosen class's weight offsets that imbalance -- see --balance.
    """
    counts = torch.zeros(ANSWER_SLOTS, dtype=torch.long)
    for sid in student_ids:
        labels = students[sid]["labels_correct"]
        if max_seq_len is not None:
            labels = labels[:max_seq_len]
        #end if
        counts += torch.bincount(labels.long(), minlength=ANSWER_SLOTS)
    #end for
    return effective_number_weights(counts, beta=beta)
#end compute_class_weights


def answer_cross_entropy_loss(answer_scores, chosen_slot, valid, class_weights=None, focal_gamma=None, logit_lambda=LOGIT_LAMBDA, eps=EPS):
    """Cross-entropy loss over the answer slots, with the student's actually
    chosen slot (assistments_answer.INCORRECT_SLOT/CORRECT_SLOT, from
    labels_correct) as the target class -- i.e. the loss is the negative log
    of the softmax probability the model assigns to the correct answer's
    logit.

    answer_scores:  (T, B, ANSWER_SLOTS)
    chosen_slot:    (T, B) long
    valid:          (T, B) bool -- True where a question was asked at that step
    class_weights:  optional (ANSWER_SLOTS,) tensor (see compute_class_weights)
                    -- each (t, b) instance's loss is scaled by
                    class_weights[chosen_slot[t, b]] (--balance), offsetting
                    ASSISTments' class imbalance. None (default) leaves the loss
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
    # See assistments_train.LOGIT_CLAMP: bounds the correct-slot logit away from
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
        prerequisites are mastered" assumption assistments_train.build_padded_tensors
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
    a (possibly transitive) prerequisite of topic i (assistments_train.prerequisite_closure's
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
    # See assistments_train.LOGIT_CLAMP.
    return F.binary_cross_entropy_with_logits(concept_logits[mask].clamp(-LOGIT_CLAMP, LOGIT_CLAMP), targets[mask])
#end prerequisite_answer_loss


def prev_step_targets(concept, correct, valid):
    """Shifts (concept, correct, valid) one step into the past: element t of
    the returned tensors describes interaction t-1. prev_valid[t] is True
    only when both step t and step t-1 are real (non-padded) interactions.

    Mirrors assistments_dkt_plus.next_step_targets, but shifted backward instead
    of forward -- see steadiness_loss for why."""
    return concept[:-1], correct[:-1], valid[:-1] & valid[1:]
#end prev_step_targets


def steadiness_loss(logits, concept, correct, valid, lambda_r=LAMBDA_R, lambda_w1=LAMBDA_W1, lambda_w2=LAMBDA_W2):
    """DKT+'s (Yeung & Yeung 2018, https://arxiv.org/pdf/1806.02180 -- see
    assistments_dkt_plus.py's module docstring/loss_func) r-loss (reconstruction)
    and w1-loss/w2-loss (L1/L2 waviness) regularization terms, adapted to
    xKTGNNModel's already-shifted output convention (--steadiness).

    assistments_dkt_plus.py's DKTPlusModel produces y_t from the hidden state
    after consuming interaction t, so its r-loss pairs y_t with (q_t, a_t)
    directly (no shift) and its w1/w2-loss compares y_t against y_{t+1}.
    assistments_model.py's xKTGNNModel.hidden_states, by contrast, shifts its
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
    assistments_dkt_plus.next_step_targets'.

    logits: (T, B, N) -- concept_logits, the base model's per-topic mastery
    logits (QuizRankingWrapper's first return value).
    concept: (T, B) long -- question_topic (-1 = no question asked).
    correct: (T, B) long/bool -- chosen_slot (INCORRECT_SLOT/CORRECT_SLOT).
    valid: (T, B) bool -- True where a question was asked.

    Returns the weighted total lambda_r * r_loss + lambda_w1 * w1_loss +
    lambda_w2 * w2_loss, where r_loss is the mean of per-step binary
    cross-entropy (via BCE-with-logits) over valid (t, t-1) pairs and
    w1_loss/w2_loss are means over valid consecutive-step pairs *and* topics.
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


def train_one_epoch(wrapper, students, train_ids, build_tensors, batch_size, optimizer, edge_index, edge_type, num_topics, device, use_base_loss=False, class_weights=None, focal_gamma=None, logit_lambda=LOGIT_LAMBDA, eps=EPS, verbose=False, prereq_closure=None, steadiness_lambdas=None):
    """One epoch over train_ids' whole, uncapped traces, in batches from
    training_batches, each built on the fly by build_tensors(students, ids,
    num_topics, None) as seq-first tensors.

    Each batch's full traces go through one forward and one backward pass,
    then one optimizer step. Truncated BPTT happens inside the base model,
    which detaches its recurrent state every --bptt timesteps (its
    bptt_steps -- see xKTGNNModel.hidden_states), so gradients reach at
    most that many steps back while every step of every trace is trained
    on. Activations for the whole trace are still held until the backward
    pass, so memory grows with the batch's longest trace.

    use_base_loss: if True (set
    for --train-base and/or --full-train, unless --no-base-loss is also
    passed), each batch additionally yields a calc_labels tensor (built by
    assistments_train.build_padded_tensors over the same student_ids,
    so it lines up batch-for-batch with sphere/question_topic/chosen_slot),
    and the base model's own mastery-prediction loss (assistments_train.loss_func,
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
    -- set (to assistments_train.prerequisite_closure(adjacency)) only for
    --scorer-type copy, where it adds prerequisite_answer_loss to the
    answer-scoring loss each batch. None (default, and always for
    gnn/deepset) skips it.
    steadiness_lambdas: optional (lambda_r, lambda_w1, lambda_w2) tuple
    (--steadiness) -- when set, adds steadiness_loss's r-loss/w1-loss/
    w2-loss (computed over this same batch's concept_logits/question_topic/
    chosen_slot/valid) to the answer-scoring loss each batch. None (default)
    skips it.

    verbose: if True, additionally tracks and returns per-epoch diagnostics
    (correct-slot score mean/std, scorer/base grad norm, AUC) as the second
    return value; these aren't needed for training itself and have a real
    per-batch cost (grad_norm's .item() calls force a GPU sync every batch;
    compute_auc re-sorts the whole epoch's pooled scores), so they're
    skipped -- and the second return value is None -- by default."""

    batches = training_batches(students, train_ids, batch_size)

    total_loss = 0.0
    total_loss_weight = 0.0
    score_sum = 0.0
    score_sq_sum = 0.0
    score_count = 0
    scorer_grad_norm_sum = 0.0
    base_grad_norm_sum = 0.0
    epoch_scores = []
    epoch_labels = []

    for batch_ids in batches:
        tensors = build_tensors(students, batch_ids, num_topics, None)
        if device.type == "cuda":
            tensors = tuple(t.pin_memory() for t in tensors)
        #end if
        tensors = tuple(t.to(device, non_blocking=True) for t in tensors)
        sphere, question_topic, chosen_slot = tensors[:3]
        calc_labels = tensors[3] if use_base_loss else None

        answer_edge_index = build_answer_graph(edge_index, question_topic, num_topics)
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
        # Batches vary a lot in both trace length and valid-step count, so
        # an unweighted per-batch mean would over/under-count them relative
        # to their actual share of instances.
        loss_weight = valid.sum().item()
        total_loss += answer_loss.item() * loss_weight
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

    return total_loss / (total_loss_weight + 1e-8), diagnostics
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
    drive early stopping; see assistments_answer_train's early-stopping comment
    in main(), which stops on validation loss instead.

    compute_metrics: if False, skips ranking_accuracy and returns acc as
    None, for callers that only need the loss and AUC.

    class_weights/focal_gamma/logit_lambda/eps: optional (see
    compute_class_weights/FOCAL_GAMMA/LOGIT_LAMBDA/EPS), passed through to
    answer_cross_entropy_loss so validation/test loss reflects the same
    --balance/--focal/--logit-lambda/--eps weighting used in training, rather
    than plain cross-entropy.

    half: --half's evaluation -- whole traces in, but only latter-half steps
    (assistments_train.latter_half_mask) count towards loss, accuracy and
    AUC."""

    wrapper.eval()
    loss_sum = 0.0
    loss_weight_sum = 0.0
    acc_sum = 0.0
    acc_weight_sum = 0.0
    epoch_scores = []
    epoch_labels = []

    sorted_ids = sort_by_trace_length(students, student_ids)

    with torch.no_grad():
        for start in range(0, len(sorted_ids), batch_size):
            chunk_ids = sorted_ids[start:start + batch_size]
            sphere_b, question_b, chosen_b = build_answer_tensors(students, chunk_ids, num_topics, max_seq_len)
            if device.type == "cuda":
                sphere_b = sphere_b.pin_memory()
                question_b = question_b.pin_memory()
                chosen_b = chosen_b.pin_memory()
            #end if
            sphere_b = sphere_b.to(device, non_blocking=True)
            question_b = question_b.to(device, non_blocking=True)
            chosen_b = chosen_b.to(device, non_blocking=True)

            answer_edge_index = build_answer_graph(edge_index, question_b, num_topics)
            _, answer_scores, valid = wrapper(sphere_b, edge_index, edge_type, answer_edge_index, question_b)
            if half:
                valid = valid & latter_half_mask(
                    students, chunk_ids, "exposure", valid.shape[0]).to(device)
            #end if

            loss_weight = valid.sum().item()
            loss_sum += answer_cross_entropy_loss(
                answer_scores, chosen_b, valid, class_weights=class_weights,
                focal_gamma=focal_gamma, logit_lambda=logit_lambda, eps=eps).item() * loss_weight
            loss_weight_sum += loss_weight

            # CORRECT_SLOT == 1, so chosen_b's value already is the binary
            # "answered correctly" label compute_auc expects (see
            # train_one_epoch's verbose block, same convention).
            correct_scores = answer_scores[..., CORRECT_SLOT][valid]
            if correct_scores.numel() > 0:
                epoch_scores.append(correct_scores.cpu())
                epoch_labels.append(chosen_b[valid].float().cpu())
            #end if

            if compute_metrics:
                acc_weight = valid.sum().item()
                acc_sum += ranking_accuracy(answer_scores, chosen_b, valid).item() * acc_weight
                acc_weight_sum += acc_weight
            #end if
        #end for
    #end with

    loss = loss_sum / (loss_weight_sum + 1e-8)
    auc = compute_auc(torch.cat(epoch_scores), torch.cat(epoch_labels)) if epoch_scores else float("nan")
    if not compute_metrics:
        return loss, None, auc
    #end if
    acc = acc_sum / (acc_weight_sum + 1e-8)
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


def prepare_data(args, device):
    """Loads traces.pt, splits it, builds the base RGCN's graph and
    preprocesses the students' inputs -- everything train_model needs that
    doesn't depend on the model or its training hyperparameters, so
    assistments_answer_optuna.py can build it once per worker process and
    reuse it across runs. Returns a dict of the pieces train_model/main use."""
    traces = torch.load(args.traces_path)

    students = traces["students"]
    num_topics = len(traces["topics"])

    # The split comes first, as in assistments_train.py's main(): the graph
    # below is derived from the training students' own skill transitions
    # (ASSISTments ships no prerequisite relations), so it cannot be built
    # until the split is known -- see
    # assistments_train.build_prerequisite_adjacency. Same reproducible,
    # SEED-based split that script uses, so the graph and the student
    # partition both match what the base checkpoint was
    # trained under.
    train_ids, valid_ids, test_ids = select_and_split_students(students, args.num_students, args.ood)
    print(f"{len(train_ids)} train / {len(valid_ids)} valid / {len(test_ids)} test students", flush=True)

    # Before the graph and class weights, so both come from the first halves
    # the model trains on -- as in assistments_train.py's main().
    if args.half:
        halve_students(students, train_ids, "exposure")
    #end if

    graph_adjacency, closure_adjacency = load_graph_adjacencies(
        students, train_ids, num_topics, args.prerequisite_path, args.transition_threshold,
        args.transition_mass, args.transition_min_count)

    edge_index, edge_type = build_graph(graph_adjacency)
    edge_index = edge_index.to(device)
    edge_type = edge_type.to(device)

    prereq_closure = prerequisite_closure(closure_adjacency)
    # A separate on-device copy for prerequisite_answer_loss (--scorer-type
    # copy only -- see train_one_epoch's prereq_closure arg), which runs
    # against concept_logits/question_topic/etc. after those are moved to
    # device. prereq_closure itself must stay on CPU -- it's also indexed by
    # build_train_tensors' base_build_padded_tensors call, which builds
    # calc_labels entirely on CPU before the training loop moves it to device.
    prereq_closure_device = prereq_closure.to(device) if args.scorer_type == "copy" else None

    # Clip each NORMALIZED_FIELDS value to at most 20 before the log
    # transform, so a single extreme outlier can't produce an outsized input.
    for s in students.values():
        for field in NORMALIZED_FIELDS:
            s[field] = s[field].clamp(max=20)
        #end for
    #end for

    # Log-transform (log1p) exposure/hints (see NORMALIZED_FIELDS) -- their
    # only scaling, applied uniformly across train/valid/test -- the same
    # transform assistments_train.py's own main() applies.
    log_transform_students(students)

    # --norm-input: after the clip/log1p above, rescale each field to unit
    # variance over the training split's nonzero entries (see
    # std_normalize_students).
    if args.norm_input:
        input_scales = std_normalize_students(students, train_ids)
        print(f"Input std scales (training nonzero std, from {NORMALIZED_FIELDS}): {input_scales}", flush=True)
    #end if

    # Caps validation traces only (see --max-seq-len): training always runs
    # on whole traces (see train_one_epoch), and test is always uncapped.
    max_seq_len = args.max_seq_len if args.max_seq_len > 0 else None

    class_weights = None
    if args.balance:
        # Over whole traces, matching what training sees.
        class_weights = compute_class_weights(students, train_ids, None, beta=args.beta).to(device)
        print(f"Class weights (incorrect, correct): {class_weights.tolist()}", flush=True)
    #end if

    return {
        "students": students, "num_topics": num_topics,
        "train_ids": train_ids, "valid_ids": valid_ids, "test_ids": test_ids,
        "edge_index": edge_index, "edge_type": edge_type,
        "prereq_closure": prereq_closure, "prereq_closure_device": prereq_closure_device,
        "max_seq_len": max_seq_len, "class_weights": class_weights,
    }
#end prepare_data


def train_model(args, data, device):
    """Builds the base model and QuizRankingWrapper from args, trains it on
    data (from prepare_data) with early stopping on validation loss (AUC
    under --maximize), and loads the best epoch's state back into it.
    Saves nothing and doesn't touch the test split -- see main().

    Returns a dict: "wrapper", "best_valid_metric" (the best epoch's
    validation loss, or AUC under --maximize), "train_base", and the
    "default_fine_tuned"/"default_scratch" output paths main() saves to."""
    students = data["students"]
    num_topics = data["num_topics"]
    train_ids = data["train_ids"]
    valid_ids = data["valid_ids"]
    edge_index = data["edge_index"]
    edge_type = data["edge_type"]
    prereq_closure = data["prereq_closure"]
    prereq_closure_device = data["prereq_closure_device"]
    max_seq_len = data["max_seq_len"]
    class_weights = data["class_weights"]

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

    focal_gamma = args.focal_gamma if args.focal else None

    # --steadiness: (lambda_r, lambda_w1, lambda_w2) for steadiness_loss's
    # DKT+-derived r-loss/w1-loss/w2-loss terms, or None to skip them
    # entirely (see train_one_epoch's steadiness_lambdas arg).
    steadiness_lambdas = (args.lambda_r, args.lambda_w1, args.lambda_w2) if args.steadiness else None

    def build_train_tensors(students, ids, num_topics, max_seq_len):
        """(sphere, question_topic, chosen_slot)[, calc_labels] for one
        training batch's ids -- see train_one_epoch. calc_labels is only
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

    # Nothing is pre-padded here: each epoch train_one_epoch groups
    # train_ids into similar-length batches (training_batches) and builds
    # each one only when it is used, padded to its own longest trace, and
    # evaluate_in_batches pads each eval chunk independently after sorting
    # student_ids by length (sort_by_trace_length) -- rather than padding a
    # whole split to one shared max length up front. Everything stays on CPU
    # and is moved to the GPU per minibatch, which also avoids materializing
    # a whole split's activations in CUDA memory at once (a risk at large
    # num_students).

    # "gru"/"mlp" are handled by GRUModel/xKTGNNModel themselves; "gnn" is
    # xKTGNNWithConcepts. GRUModelWithRGCN/GRUModelWithRGCNIn
    # (--gnn-out/--gnn-in) take all three.
    concepts = args.with_concepts if args.with_concepts != "gnn" else None

    # --gru-layers: unset leaves each base model class at its own default
    # depth (GRUModel's is one deeper than the RGCN models').
    gru_layers_kwargs = {"gru_layers": args.gru_layers} if args.gru_layers is not None else {}

    if args.gru_only:
        # --local isn't passed here for any of the three: QuizRankingWrapper
        # sets base_model.local itself. --gnn-layers doesn't apply: GRUModel
        # has no RGCN.
        base_model = GRUModel(
            args.dropout, bptt_steps=args.bptt, multiple_gru=args.multiple_gru,
            num_topics=num_topics, out_bias=args.out_bias, hidden_size=args.hidden_size,
            no_correct=args.no_correct, concepts=concepts,
            mlp_layers=args.mlp_layers, no_global=args.no_global, **gru_layers_kwargs)
    elif args.gnn_out or args.gnn_in:
        base_model = (GRUModelWithRGCN if args.gnn_out else GRUModelWithRGCNIn)(
            NUM_RELATIONS, NUM_BASES, args.dropout, bptt_steps=args.bptt,
            multiple_gru=args.multiple_gru, num_topics=num_topics, out_bias=args.out_bias,
            full_gnn=args.full_gnn, hidden_size=args.hidden_size,
            out_global=args.out_global, in_global=args.in_global,
            no_correct=args.no_correct, concepts=args.with_concepts,
            forget_gate=args.forget_gate, add_first=args.add_first,
            gnn_layers=args.gnn_layers, mlp_layers=args.mlp_layers,
            no_global=args.no_global, **gru_layers_kwargs)
    elif args.with_concepts == "gnn":
        # num_misconceptions=0: ASSISTments has no misconception data, so
        # xKTGNNWithConcepts' misconception branch stays unused here -- see
        # its docstring.
        base_model = xKTGNNWithConcepts(
            NUM_RELATIONS, NUM_BASES, num_spheres=num_topics, num_misconceptions=0,
            dropout=args.dropout, bptt_steps=args.bptt, multiple_gru=args.multiple_gru,
            out_bias=args.out_bias, full_gnn=args.full_gnn, hidden_size=args.hidden_size,
            out_global=args.out_global, in_global=args.in_global,
            forget_gate=args.forget_gate, no_correct=args.no_correct,
            gnn_layers=args.gnn_layers, mlp_layers=args.mlp_layers,
            add_first=args.add_first, no_global=args.no_global, **gru_layers_kwargs)
    else:
        base_model = xKTGNNModel(
            NUM_RELATIONS, NUM_BASES, args.dropout, bptt_steps=args.bptt,
            multiple_gru=args.multiple_gru, num_topics=num_topics, out_bias=args.out_bias,
            full_gnn=args.full_gnn, hidden_size=args.hidden_size,
            out_global=args.out_global, in_global=args.in_global,
            no_correct=args.no_correct, concepts=concepts,
            gnn_layers=args.gnn_layers, mlp_layers=args.mlp_layers,
            add_first=args.add_first, no_global=args.no_global, **gru_layers_kwargs)
    #end if/else

    # Concept mode baked into the default paths' _with_concepts_<mode>
    # suffix -- every mode under --gnn-out/--gnn-in, which have no
    # *_WITH_CONCEPTS defaults of their own.
    path_concepts = concepts
    if args.gnn_out or args.gnn_in:
        position = "out" if args.gnn_out else "in"
        default_paths = tuple(gnn_position_path(p, position) for p in (
            BASE_MODEL_PATH, FINE_TUNED_MODEL_PATH, SCRATCH_MODEL_PATH))
        path_concepts = args.with_concepts
    elif args.with_concepts == "gnn":
        default_paths = (
            BASE_MODEL_PATH_WITH_CONCEPTS, FINE_TUNED_MODEL_PATH_WITH_CONCEPTS, SCRATCH_MODEL_PATH_WITH_CONCEPTS)
    elif args.gru_only:
        default_paths = (
            BASE_MODEL_PATH_GRU_ONLY, FINE_TUNED_MODEL_PATH_GRU_ONLY, SCRATCH_MODEL_PATH_GRU_ONLY)
    else:
        default_paths = (
            BASE_MODEL_PATH, FINE_TUNED_MODEL_PATH, SCRATCH_MODEL_PATH)
    #end if/else
    # --with-concepts gru/mlp: see assistments_train.with_concepts_path.
    # --ood: the base checkpoint assistments_train.py --ood saved, and
    # outputs that don't overwrite the in-distribution ones.
    default_base, default_fine_tuned, default_scratch = (
        ood_path(with_concepts_path(p, path_concepts), args.ood) for p in default_paths)

    base_model_path = args.base_model_path or default_base
    if not args.scratch:
        base_model.load_state_dict(torch.load(base_model_path, map_location=device))
    #end if

    wrapper = QuizRankingWrapper(
        base_model, HIDDEN_SHAPE, scorer_type=args.scorer_type,
        freeze_base=not train_base, full_train=full_train, local=args.local)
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

    longest_train = max(students[sid]["exposure"].shape[0] for sid in train_ids)
    print(
        f"Training on whole traces (longest {longest_train} steps), truncated BPTT every {args.bptt} steps; "
        f"validation capped at {max_seq_len} steps, test uncapped.", flush=True)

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
            wrapper, students, train_ids, build_train_tensors, args.batch_size,
            optimizer, edge_index, edge_type, num_topics, device,
            use_base_loss=use_base_loss, class_weights=class_weights, focal_gamma=focal_gamma,
            logit_lambda=args.logit_lambda, eps=args.eps, verbose=args.verbose,
            prereq_closure=prereq_closure_device, steadiness_lambdas=steadiness_lambdas)

        v_loss, v_acc, v_auc = evaluate_in_batches(
            wrapper, students, valid_ids, num_topics, max_seq_len,
            edge_index, edge_type, BATCH_SIZE, device,
            class_weights=class_weights, focal_gamma=None, logit_lambda=0.0, eps=args.eps, half=args.half)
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

    return {
        "wrapper": wrapper, "best_valid_metric": best_valid_metric, "train_base": train_base,
        "default_fine_tuned": default_fine_tuned, "default_scratch": default_scratch,
    }
#end train_model


def main():
    args = parse_args()
    # Before any data is loaded, so a bad flag combination fails fast.
    check_concept_flags(args)
    check_model_flags(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = prepare_data(args, device)
    result = train_model(args, data, device)

    wrapper = result["wrapper"]
    train_base = result["train_base"]
    default_fine_tuned = result["default_fine_tuned"]
    default_scratch = result["default_scratch"]
    students = data["students"]
    num_topics = data["num_topics"]
    test_ids = data["test_ids"]
    edge_index = data["edge_index"]
    edge_type = data["edge_type"]
    class_weights = data["class_weights"]

    test_loss, test_acc, test_auc = evaluate_in_batches(
        wrapper, students, test_ids, num_topics, None,
        edge_index, edge_type, args.eval_batch_size, device, class_weights=class_weights,
        focal_gamma=None, logit_lambda=0.0, eps=args.eps, half=args.half)
    print(f"Test loss: {test_loss:.4f}, accuracy: {test_acc:.4f}, AUC: {test_auc:.4f}", flush=True)

    answer_model_paths = {
        "gnn": ANSWER_MODEL_PATH,
        "deepset": ANSWER_MODEL_PATH_DEEPSET,
        "copy": ANSWER_MODEL_PATH_COPY,
    }
    answer_model_path = args.model_path or ood_path(answer_model_paths[args.scorer_type], args.ood)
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
    return build_parser().parse_args()
#end parse_args


def build_parser():
    """parse_args' parser, exposed so assistments_answer_optuna.py can add its
    own flags on top of these."""
    parser = argparse.ArgumentParser(
        description="Train a QuizRankingWrapper's answer-scoring head on top of a frozen, "
                     "pretrained assistments_train.py model."
    )
    parser.add_argument(
        "--scorer-type", choices=SCORER_TYPES, default="gnn",
        help="Answer-scoring head to train: 'gnn' (AnswerScorerGNN, a two-layer GCN), "
             "'deepset' (AnswerScorerDeepSet, a two-layer Deep Set graph update), or "
             "'copy' (AnswerScorerCopy, a zero-parameter baseline that copies the queried "
             "topic's own sphere logit -- see assistments_answer.py). Default: %(default)s",
    )
    parser.add_argument(
        "--train-base", action="store_true",
        help="Also fine-tune the pretrained base xKTGNNModel's MLP "
             "prediction head (sl1/slayernorm/sout -- see "
             "xKTGNNModel.mlp_parameters) jointly with the answer-scoring "
             "head, instead of keeping the whole base model frozen; the "
             "GRU+RGCN+attention trunk stays frozen (see --full-train to "
             "also unfreeze it). Adds assistments_train.py's mastery-prediction "
             "loss (assistments_train.loss_func, over calc_labels built the same "
             "way as assistments_train.py's build_padded_tensors) to the "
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
             "behavior: assistments_train.py's mastery-prediction loss "
             "(assistments_train.loss_func, over calc_labels built the same way "
             "as assistments_train.py's build_padded_tensors) is added to the "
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
             "(assistments_train.py's loss_func, over calc_labels built the same "
             "way as assistments_train.py's build_padded_tensors) is added to the "
             "answer-scoring loss each training step, and the whole base "
             "model (trunk included) is trained jointly with the "
             "answer-scoring head and saved to --scratch-model-path "
             "afterwards (not --fine-tuned-model-path, since this is a new "
             "model rather than a fine-tuned derivative of the pretrained "
             "checkpoint). Default: load the pretrained checkpoint.",
    )
    parser.add_argument(
        "--no-base-loss", action="store_true",
        help="Under --train-base/--full-train/--scratch, skip adding "
             "assistments_train.py's mastery-prediction loss (assistments_train.loss_func, "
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
        help="Add DKT+'s (Yeung & Yeung 2018, see assistments_dkt_plus.py) "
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
    parser.add_argument(
        "--balance", action="store_true",
        help="Apply class-balanced loss weighting based on the effective "
             "number of samples (Cui et al. 2019, "
             "https://arxiv.org/pdf/1901.05555, computed over the training "
             "split's labels_correct -- see compute_class_weights) to the "
             "answer-scoring cross-entropy loss, to offset ASSISTments' class "
             "imbalance (students answer correctly about two thirds of the "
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
        help="Truncated BPTT window. Training runs each batch's whole traces in "
             "one forward/backward pass; the base model detaches its recurrent "
             "state (every GRU layer, the topic and global states) every this-many "
             "timesteps (xKTGNNModel.hidden_states), so a label at step t "
             "backpropagates through at most this many preceding steps rather than "
             "the whole, possibly-thousands-of-steps-long trace. Gradient "
             "truncation only matters when the trunk is actually being "
             "backpropagated through, i.e. under --full-train or --scratch. "
             f"Default: {TRUNCATED_BPTT_STEPS}.",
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
             "the exact same reproducible selection/split as assistments_train.py. "
             "Default: the entire dataset.",
    )
    parser.add_argument("--ood", action="store_true", help=OOD_HELP)
    parser.add_argument(
        "--max-seq-len", type=int, default=MAX_SEQ_LEN,
        help="Cap each validation student's trace to at most this many of their "
             "earliest interactions before padding. Validation only: training always "
             "runs on whole traces (see train_one_epoch) and "
             "test is always uncapped. ASSISTments sequence lengths are extremely "
             "long-tailed (median ~23, but the longest students run past 6,000 "
             "interactions). Pass 0 to disable capping. "
             f"Default: {MAX_SEQ_LEN}.",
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
             "with --half too, so the base graph matches.",
    )
    parser.add_argument(
        "--norm-input", action="store_true",
        help="After all other input preprocessing (clip at 20, then log1p), "
             "divide exposure and hints by their standard deviation over the "
             "training split's nonzero entries, so the nonzero inputs have "
             "unit variance. Scale-only (no mean subtraction), so zeros stay "
             "zero for the models' exposure > 0 dispatch. Under "
             "--base-model-path, pair it with a base checkpoint trained on "
             "the same kind of input.",
    )
    parser.add_argument("--traces-path", default=TRACES_PATH)
    parser.add_argument(
        "--prerequisite-path", default=PREREQUISITE_PATH,
        help="An external topic prerequisite graph to condition the base RGCN on, as a "
             "{\"topics\", \"adjacency\"} .pt. ASSISTments ships no prerequisite "
             "relations, so by default none is loaded and the graph is derived from the "
             "training split's skill transitions instead (see "
             "assistments_train.build_prerequisite_adjacency). Must match whatever "
             "--base-model-path's checkpoint was trained with.",
    )
    parser.add_argument(
        "--transition-threshold", type=float, default=TRANSITION_THRESHOLD,
        help="Transition strength above which the derived prerequisite graph keeps an edge "
             "(ignored under --prerequisite-path). Must match what --base-model-path's "
             f"checkpoint was trained with. Default: {TRANSITION_THRESHOLD}.",
    )
    parser.add_argument(
        "--transition-mass", type=float, default=TRANSITION_MASS,
        help="If set, the base RGCN's graph keeps, per topic, the smallest set of successors "
             "covering this fraction of its outgoing transitions (see "
             "assistments_train.load_graph_adjacencies); mastery-label propagation stays on "
             "the --transition-threshold graph. Ignored under --prerequisite-path. Must match "
             "what --base-model-path's checkpoint was trained with. Default: off.",
    )
    parser.add_argument(
        "--transition-min-count", type=int, default=TRANSITION_MIN_COUNT,
        help="Under --transition-mass, the fewest observed transitions an edge needs. Must "
             f"match --base-model-path's checkpoint. Default: {TRANSITION_MIN_COUNT}.",
    )
    parser.add_argument(
        "--local", action="store_true",
        help="Restrict each timestep's GNN update in the base model "
             "(assistments_model.py's xKTGNNModel/xKTGNNWithConcepts) to the "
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
        help="Construct the base model (assistments_model.py's xKTGNNModel/"
             "xKTGNNWithConcepts) with a MultiGRU in place of its single "
             "sequential GRUCell (sgru_l1): two separate GRUCells, "
             "dispatched per sphere/timestep on that sphere's raw exposure "
             "this timestep -- exposure > 0 routes through the 'update' "
             "cell, exposure == 0 through the 'maintain' cell. The layer-0 "
             "GRU (sgru_l0) gets the same per-layer split (MultiGRUSeq). "
             "Unlike --local this changes the base model's parameters, so a "
             "pretrained checkpoint must itself have been trained with "
             "--multiple-gru to load correctly under --base-model-path -- "
             "it cannot be toggled after construction. Default: a single "
             "shared GRUCell.",
    )
    parser.add_argument(
        "--full-gnn", action="store_true",
        help="Construct the base model's graph convolutions "
             "(assistments_model.py's RGCNConv, via xKTGNNModel/"
             "xKTGNNWithConcepts' RGCNBlock) with a full weight matrix per "
             "relation instead of RGCN's basis decomposition, dropping the "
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
        "--with-concepts", nargs="?", const="gnn", default=None, choices=CONCEPT_MODES,
        help="Add trained per-topic concept/answer embeddings to the base "
             "model. 'gnn' (the default when the flag is given bare) uses "
             "xKTGNNWithConcepts (assistments_model.py), concatenating them "
             "onto each topic's GRU hidden state before the RGCN sees it; "
             "'gru' concatenates them onto the per-topic GRU's (sgru_l0's) "
             "input; 'mlp' concatenates them (t-1 shifted) onto the "
             "prediction head's first layer's input. 'gru'/'mlp' combine "
             "with --gru-only, 'gnn' doesn't; all three combine with "
             "--gnn-out/--gnn-in. Must match how "
             "--base-model-path's checkpoint was trained. Also switches "
             "--base-model-path/--fine-tuned-model-path/--scratch-model-"
             "path's defaults to their with-concepts counterparts, since the "
             "state_dicts aren't interchangeable. Default: no concept "
             "embeddings.",
    )
    parser.add_argument(
        "--forget-gate", action="store_true",
        help="Under --with-concepts gnn, blend each topic's RGCN output with its "
             "incoming GRU hidden state through a learned sigmoid forget gate "
             "(xKTGNNWithConcepts' forget_gru_gnn) before carrying it to the "
             "next timestep. Adds the gate's parameters to the state_dict, so "
             "it must match what --base-model-path's checkpoint was trained "
             "with (assistments_train.py's --forget-gate), or it fails to "
             "load. Ignored without --with-concepts gnn, except under "
             "--gnn-out, where it blends each RGCN output with that step's "
             "GRU output under any --with-concepts mode, and --gnn-in, where "
             "it blends each RGCN output with that topic's RGCN input before "
             "the GRU stack. Default: the RGCN "
             "output alone is carried.",
    )
    parser.add_argument(
        "--no-correct", action="store_true",
        help="Zero the correct/incorrect features in the per-topic GRU's "
             "(sgru_l0's) input, so the GRU sees only exposure/hints (see "
             "assistments_model.gru_input). The GNN side keeps correctness: "
             "--with-concepts' correct/incorrect embeddings and the global "
             "node's student_gru input are unaffected (so under "
             "--with-concepts gru the GRU still sees correctness through "
             "the answer embeddings). Doesn't change the "
             "state_dict, so any checkpoint still loads. Default: the GRU "
             "sees correctness.",
    )
    parser.add_argument(
        "--hidden-size", type=int, default=BASE_HIDDEN_SHAPE,
        help="Hidden width of the base model (assistments_model.py's "
             "hidden_size). Must match what --base-model-path's checkpoint "
             "was trained with (assistments_train.py's --hidden-size), or it "
             "fails to load; under --scratch it sets the new base model's "
             f"width. Doesn't affect the answer scorer's own width "
             f"({HIDDEN_SHAPE}). Default: {BASE_HIDDEN_SHAPE}.",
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
             "base model's own (2, or 3 under --gru-only).",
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
        "--gru-only", action="store_true",
        help="Use GRUModel (assistments_model.py) as the base model instead "
             "of xKTGNNModel: the same architecture with the RGCN removed, "
             "so each topic's hidden state evolves independently. --full-gnn "
             "has no effect. Also switches --base-model-path/"
             "--fine-tuned-model-path/--scratch-model-path's defaults to "
             "their gru-only counterparts. Combines with --with-concepts "
             "gru/mlp, not gnn.",
    )
    parser.add_argument(
        "--gnn-out", action="store_true",
        help="Use GRUModelWithRGCN (assistments_model.py) as the base model: "
             "instead of interleaving the GRU and RGCN at every timestep, "
             "the whole GRU stack runs over the full sequence first and the "
             "RGCN is then applied to its output at each timestep, feeding "
             "the MLP head. Takes every option xKTGNNModel/"
             "xKTGNNWithConcepts do (--with-concepts gru/gnn/mlp included); "
             "--bptt truncates every one of its GRUs (there's no GRU+RGCN "
             "recurrence). Not combinable with --gru-only. Switches the default "
             "model paths to _gnn_out variants (plus _with_concepts_<mode> "
             "for every --with-concepts mode).",
    )
    parser.add_argument(
        "--gnn-in", action="store_true",
        help="Use GRUModelWithRGCNIn (assistments_model.py) as the base "
             "model: the mirror image of --gnn-out, with the RGCN at the "
             "input. The RGCN is applied to each timestep's (projected) "
             "per-topic input first, and the whole GRU stack then runs over "
             "its output, feeding the MLP head. Takes the same options as "
             "--gnn-out (--with-concepts gnn feeds the RGCN, gru the GRU "
             "stack, mlp the head). Not combinable with --gru-only or "
             "--gnn-out. Switches the default model paths to _gnn_in "
             "variants (plus _with_concepts_<mode> for every --with-concepts "
             "mode).",
    )
    parser.add_argument(
        "--add-first", action="store_true",
        help="Add the first GRU layer's (sgru_l0's) hidden state for each "
             "topic to the GNN output state that, concatenated with the "
             "global vector, forms the MLP head's input -- taken at the same "
             "(t-1 shifted) timestep as that GNN state. Requires --gru-layers "
             ">= 2 (errors otherwise) and an RGCN base model (not "
             "--gru-only). Parameter-free, so any checkpoint still loads. "
             "Default: off.",
    )
    parser.add_argument(
        "--out-bias", action="store_true",
        help="Add a trained per-topic scalar bias (assistments_model.py's "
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
        "--no-global", action="store_true",
        help="Remove the base model's per-example global/student sequence "
             "(student_gru, h_global_init): no global node in the RGCN graph "
             "(so --out-global/--in-global have no effect), and no global "
             "vector concatenated onto the prediction head's input. Changes "
             "the state_dict, so it must match whatever --base-model-path's "
             "checkpoint was trained with. Default: the global sequence is used.",
    )
    parser.add_argument(
        "--base-model-path", default=None,
        help="Path to the pretrained base model's state_dict, loaded from "
             "unless --scratch is set. Never written to by this script -- "
             "see --fine-tuned-model-path/--scratch-model-path. Default: "
             f"{BASE_MODEL_PATH} (or {BASE_MODEL_PATH_WITH_CONCEPTS} under "
             f"--with-concepts gnn, {BASE_MODEL_PATH_GRU_ONLY} under --gru-only; "
             "--with-concepts gru/mlp add a _with_concepts_<mode> suffix), with an "
             "_ood suffix under --ood.",
    )
    parser.add_argument(
        "--model-path", default=None,
        help="Path the trained answer-scoring head's state_dict is saved to. "
             "The base model's save path is set separately by "
             "--fine-tuned-model-path/--scratch-model-path. Default: "
             f"{ANSWER_MODEL_PATH} (or {ANSWER_MODEL_PATH_DEEPSET} under "
             f"--scorer-type deepset, {ANSWER_MODEL_PATH_COPY} under --scorer-type copy), "
             "with an _ood suffix under --ood.",
    )
    parser.add_argument(
        "--fine-tuned-model-path", default=None,
        help="Path the fine-tuned base model is saved to under "
             "--train-base/--full-train, instead of overwriting "
             f"--base-model-path. Default: {FINE_TUNED_MODEL_PATH} (or "
             f"{FINE_TUNED_MODEL_PATH_WITH_CONCEPTS} under --with-concepts gnn, "
             f"{FINE_TUNED_MODEL_PATH_GRU_ONLY} under --gru-only; "
             "--with-concepts gru/mlp add a _with_concepts_<mode> suffix), with an "
             "_ood suffix under --ood.",
    )
    parser.add_argument(
        "--scratch-model-path", default=None,
        help="Path the base model trained under --scratch is saved to, "
             "instead of --fine-tuned-model-path -- a --scratch run never "
             "loads or adapts the pretrained checkpoint, so its output is a "
             f"new model rather than a fine-tuned one. Default: {SCRATCH_MODEL_PATH} "
             f"(or {SCRATCH_MODEL_PATH_WITH_CONCEPTS} under --with-concepts gnn, "
             f"{SCRATCH_MODEL_PATH_GRU_ONLY} under --gru-only; "
             "--with-concepts gru/mlp add a _with_concepts_<mode> suffix), with an "
             "_ood suffix under --ood.",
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
    return parser
#end build_parser

if __name__ == "__main__":
    main()
#end if
