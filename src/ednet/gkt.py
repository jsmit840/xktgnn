import argparse
import copy
import os
import pickle

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.utils.data import Dataset, DataLoader, Sampler

torch.set_float32_matmul_precision('high')

# Graph-based Knowledge Tracing (Nakagawa, Iwasawa & Matsuo, "Graph-based
# Knowledge Tracing: Modeling Student Proficiency Using Graph Neural
# Network", RLGM @ ICLR 2019), adapted from xktsim/gkt.py to EdNet-KT3 as
# preprocessed by preprocess_ednet.py. Like xktsim/gkt.py, this file also
# holds the data loading, objective and training loop dkt_plus.py and
# saint_plus.py share.
#
# Differences from xktsim/gkt.py:
#   * Nodes are EdNet's tags. There are no misconceptions, so f_self_mis,
#     mis_out_proj and the DERIVED relation's f_outgo_derived /
#     f_income_derived are gone, and the one relation is the symmetric tag
#     co-occurrence graph (preprocess_ednet.build_tag_graph).
#   * A step is one submitted bundle plus the lectures and explanations that
#     follow it (see preprocess_ednet.py), so -- unlike in generate_xktsim's
#     data -- a tag can be quizzed, studied and given feedback in the same
#     step. A tag's interaction is therefore a set of bits (CORRECT_BIT or
#     INCORRECT_BIT, STUDIED_BIT, FEEDBACK_BIT; see build_interactions) and
#     its embedding the sum of the parts present, generalizing xktsim/gkt.py's
#     STUDIED_FEEDBACK (its studied and feedback embeddings summed).
#   * Answers are binary. Each question's CORRECT_SLOT is tied to its tags and
#     scores softmin_log_eligible; INCORRECT_SLOT, in the position xktsim's
#     "I don't know" held, scores a learned bias (incorrect_bias). A softmax
#     over the two gives P(pick), trained by cross-entropy against the
#     student's actual (in)correctness. Only --answer-head softmin is kept.
#   * There is no ground-truth knowledge state, so there are no labels,
#     calc_labels, --base-loss or per-concept metrics: the reported
#     metrics are the answer loss and accuracy.
#   * There is no student profile. Model calls take `timing` (elapsed and lag
#     seconds per step, which only saint_plus.py reads) in its place.
#   * Students have traces of different lengths. Each batch is built from the
#     sparse per-student records (sphere_features, collate_students),
#     bit-packed on the CPU and turned into the model's input on the device
#     (StudentSet.to_device), and right-padded to its longest trace with
#     quiz_ids / quiz_answers -1, which every loss already skips; all
#     models are causal, so padding after a trace never changes a real
#     step's prediction. Training batches are length-bucketed
#     (LengthBucketSampler, BUCKETS as in junyi_train.py / assistments_train.py)
#     so a batch's traces are of similar length and pad little.

print(f"TRAINING WITH CUDA: {torch.cuda.is_available()}", flush=True)

EMBED_SIZE = 16
HIDDEN_SIZE = 16
MLP_HIDDEN_SIZE = 16
DROPOUT = 0.5

EPOCHS = 200
LR = 0.01
BATCH_SIZE = 5
PATIENCE = 10

# Default soft-min temperature, as log tau (0: tau = 1). Fixed, not learned.
LOG_TAU = 0.0
TAU_HELP = ("log tau, the fixed (untrained) soft-min temperature of the softmin answer head: "
            "tau = exp(TAU); tau -> 0 approaches the hard min. Saved in the checkpoint's log_tau, "
            "so ednet_test.py reads it from there. Default: %(default)s (tau = 1)")

TRAIN_FRAC = 0.7
VALID_FRAC = 0.2

# Answer slots of every question in quiz_answer_mask.pkl. Must match
# preprocess_ednet.py.
CORRECT_SLOT = 0
INCORRECT_SLOT = 1

# Per-tag, per-step features built by sphere_features: the EdNet counterpart
# of generate_xktsim.build_inputs' sphere input (rol and cre_om have no
# counterpart). Must match ednet_model.py's layout.
EXPOSURE_FEATURE = 0
FEEDBACK_FEATURE = 1
DISPLAYED_FEATURE = 2
ASKED_FEATURE = 3
NUM_FEATURES = 4

# Columns of the per-step timing tensor, in seconds.
ELAPSED = 0
LAG = 1

# interaction_embed rows, as in xktsim/gkt.py.
NUM_INTERACTIONS = 3
CORRECT, INCORRECT, STUDIED = 0, 1, 2
# Interaction bits, see build_interactions. A tag with none set is inactive.
INACTIVE = 0
CORRECT_BIT, INCORRECT_BIT, STUDIED_BIT, FEEDBACK_BIT = 1, 2, 4, 8
# Number of distinct interaction codes (0 .. all bits set).
NUM_CODES = (CORRECT_BIT | INCORRECT_BIT | STUDIED_BIT | FEEDBACK_BIT) + 1

DATA_STEM = os.path.join("data", "ednet")
MODEL_PATH = os.path.join("data", "models", "ednet", "gkt.pt")

# preprocess_ednet_ood.py's output, read under --ood. Must match the names
# there.
OOD_STUDENTS_FILE = "students_ood.pkl"
OOD_SPLIT_FILE = "ood_split.pkl"
OOD_HELP = ("Use preprocess_ednet_ood.py's students and split (70/20/10, test students quizzing tags no "
            "train/valid student does) in place of students.pkl and its split. Checkpoints are saved "
            "to, and loaded from, the defaults with an _ood suffix (see ood_path).")

NUM_STUDENTS_HELP = ("Use only the first this many students of students.pkl (already shuffled by "
                     "preprocess_ednet.py), split by --train-frac/--valid-frac as usual. Ignored under --ood, "
                     "whose students and split preprocess_ednet_ood.py chose. Default: all of them.")

NO_LENGTH_BUCKETS_HELP = ("Draw training batches uniformly at random instead of from BUCKETS by trace length "
                          "(LengthBucketSampler). Slower: each batch then runs as many steps as its longest "
                          "student. Evaluation is always length-sorted. Default: bucketed.")

MIN_STEPS_HELP = ("Drop every training-split student whose trace has fewer than this many steps (applied "
                  "after splitting, as --max-steps). The valid and test splits are unaffected. 0 disables "
                  "it. Default: %(default)s.")

MAX_STEPS_HELP = ("Drop every student whose trace has more than this many steps from the train, valid and "
                  "test splits (applied after splitting, so the other students keep their split). "
                  "Default: keep all.")


def ood_path(path, ood=True):
    """A default checkpoint path's --ood counterpart: `path` with an _ood
    suffix, so a model trained on preprocess_ednet_ood.py's data never
    overwrites its in-distribution checkpoint, and ednet_test.py --ood loads
    it by default. `path` itself when ood is False."""
    if not ood:
        return path
    #end if
    root, ext = os.path.splitext(path)
    return f"{root}_ood{ext}"
#end ood_path


def load_pickle(name):
    with open(os.path.join(DATA_STEM, name), "rb") as f:
        return pickle.load(f)
    #end with
#end load_pickle


def load_concept_space():
    """The tag co-occurrence graph preprocess_ednet.py saved. Done in a
    function rather than at import time so the models can be imported
    without the data present.

    Returns (num_tags, adjacency), adjacency (N, N) float, symmetric with a
    zero diagonal."""
    adjacency = load_pickle("tag_graph.pkl").float()
    adjacency.fill_diagonal_(0)
    return adjacency.shape[0], adjacency
#end load_concept_space


class MLP(nn.Module):
    """Linear -> ReLU -> dropout -> Linear -> BatchNorm, as in
    assistments/gkt.py (paper Appendix B)."""

    def __init__(self, in_size, hidden_size, out_size, dropout):
        super().__init__()
        self.fc1 = nn.Linear(in_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, out_size)
        self.dropout = nn.Dropout(dropout)
        self.bn = nn.BatchNorm1d(out_size)
    #end __init__

    def forward(self, x):
        h = self.dropout(F.relu(self.fc1(x)))
        return self.bn(self.fc2(h))
    #end forward
#end MLP


class EraseAddGate(nn.Module):
    """DKVMN-style erase-add gate applied to the aggregated message, as in
    assistments/gkt.py."""

    def __init__(self, hidden_size):
        super().__init__()
        self.erase = nn.Linear(hidden_size, hidden_size)
        self.add = nn.Linear(hidden_size, hidden_size)
    #end __init__

    def forward(self, m):
        e = torch.sigmoid(self.erase(m))
        a = torch.tanh(self.add(m))
        return m * (1 - e) + a
    #end forward
#end EraseAddGate


class GKTModel(nn.Module):
    def __init__(self, num_concepts, adjacency, embed_size=EMBED_SIZE, hidden_size=HIDDEN_SIZE,
                 mlp_hidden_size=MLP_HIDDEN_SIZE, dropout=DROPOUT, use_compile=False, log_tau=LOG_TAU):
        super().__init__()
        self.num_concepts = num_concepts
        self.embed_size = embed_size
        self.hidden_size = hidden_size

        self.concept_embed = nn.Embedding(num_concepts, embed_size)  # E_c
        # E_x: row type * N + k is tag k's {correct, incorrect, studied}
        # embedding.
        self.interaction_embed = nn.Embedding(NUM_INTERACTIONS * num_concepts, embed_size)
        # Tag k's explanation-feedback embedding, used like its studied
        # (lecture) row of E_x.
        self.feedback_embed = nn.Embedding(num_concepts, embed_size)

        self_in = hidden_size + embed_size
        pair_in = 2 * (hidden_size + embed_size)
        self.f_self = MLP(self_in, mlp_hidden_size, hidden_size, dropout)
        self.f_outgo = MLP(pair_in, mlp_hidden_size, hidden_size, dropout)
        self.f_income = MLP(pair_in, mlp_hidden_size, hidden_size, dropout)

        self.erase_add = EraseAddGate(hidden_size)
        self.gru_cell = nn.GRUCell(hidden_size, hidden_size)

        self.h_init = nn.Parameter(torch.randn(hidden_size))

        self.out_proj = nn.Linear(hidden_size, 1, bias=False)
        self.out_bias = nn.Parameter(torch.zeros(num_concepts))
        # Score of the INCORRECT_SLOT answer and soft-min temperature, see
        # answer_scores.
        self.incorrect_bias = nn.Parameter(torch.zeros(1))
        # log tau, fixed at --tau rather than learned. A buffer so it
        # still follows the model's device and is saved in its state_dict.
        self.register_buffer("log_tau", torch.full((1,), float(log_tau)))

        # The graph is fixed, so store it as an edge list: edge e is
        # src[e] -> dst[e] with weight A[src[e], dst[e]]. Non-persistent so
        # the saved state_dict holds only learned parameters.
        src, dst = adjacency.nonzero(as_tuple=True)
        self.register_buffer("edge_src", src, persistent=False)
        self.register_buffer("edge_dst", dst, persistent=False)
        self.register_buffer("edge_weight", adjacency[src, dst].float(), persistent=False)
        # adj_sum[i, k]: the total weight with which an active i messages k --
        # outgoing along A[i, k] plus incoming along A[k, i] -- for
        # _message_denominators. Double so active @ adj_sum sums the weights
        # exactly, as _step's per-edge index_add did (and is never TF32).
        self.register_buffer("adj_sum", (adjacency.double() + adjacency.double().t()), persistent=False)

        # See assistments/gkt.py: compile only the per-step body. Off by
        # default since Inductor needs a working C++/Triton toolchain.
        self._step = torch.compile(self._step, dynamic=True) if use_compile else self._step
    #end __init__

    def _predict(self, h):
        """h (..., N, H) -> logits (..., N)."""
        return self.out_proj(h).squeeze(-1) + self.out_bias
    #end _predict

    def _interaction_embeddings(self, interaction):
        """interaction (..., N) long bits -> (..., N, e): h'_k's embedding
        half, the sum of tag k's E_x rows and E_f for the bits set for active
        k, else E_c(k).

        The bits take only NUM_CODES values, so every code's embedding is
        built once into a (NUM_CODES, N, e) table (summed in the same order
        as the per-bit masks it replaces, so it is bitwise the same) and
        looked up for all steps at once, instead of being rebuilt from four
        masks every step."""
        N = self.num_concepts
        x = self.interaction_embed.weight.view(NUM_INTERACTIONS, N, -1)  # (3, N, e)
        codes = torch.arange(NUM_CODES, device=interaction.device)

        def has(bit):
            return ((codes & bit) != 0).to(x.dtype).view(-1, 1, 1)  # (NUM_CODES, 1, 1)
        #end has

        table = (
            x[CORRECT] * has(CORRECT_BIT)
            + x[INCORRECT] * has(INCORRECT_BIT)
            + x[STUDIED] * has(STUDIED_BIT)
            + self.feedback_embed.weight * has(FEEDBACK_BIT)
        )  # (NUM_CODES, N, e)
        table = torch.cat([self.concept_embed.weight.unsqueeze(0), table[INACTIVE + 1:]], dim=0)
        return table[interaction, torch.arange(N, device=interaction.device)]
    #end _interaction_embeddings

    def _message_denominators(self, active_f):
        """active_f (..., N) float -> (..., N): the number (total weight) of
        messages each node receives -- weighted edge messages from active
        neighbours plus its own self message when active -- or 1 where that
        is 0 (such nodes keep m = 0, as in the original GKT). Depends only on
        which tags are active, so forward computes it for all steps at
        once."""
        count = (active_f.double() @ self.adj_sum).to(active_f.dtype) + active_f
        return torch.where(count > 0, count, torch.ones_like(count))
    #end _message_denominators

    def _fc1_weights(self):
        """f_outgo / f_income / f_self's fc1, rearranged so one matmul per
        step projects every node, after which the edge pre-activations are
        gathers and adds rather than per-edge matmuls.

        fc1([a, b]) = W[:, :D] a + W[:, D:] b + bias, D = H+e. On edge e,
        f_outgo sees [h'_src, h'_dst] and f_income [h'_dst, h'_src], so the
        node projection's columns are, M = mlp_hidden_size:
          [:2M]   gathered at src: f_outgo's W[:, :D], f_income's W[:, D:]
          [2M:4M] gathered at dst: f_outgo's W[:, D:], f_income's W[:, :D]
          [4M:]   f_self's whole W (its input is h'_k itself).
        Returns (weight (5M, D), edge bias (2M,): f_outgo's then f_income's)."""
        D = self.hidden_size + self.embed_size
        w_out, w_inc = self.f_outgo.fc1.weight, self.f_income.fc1.weight
        weight = torch.cat([w_out[:, :D], w_inc[:, D:], w_out[:, D:], w_inc[:, :D], self.f_self.fc1.weight], dim=0)
        return weight, torch.cat([self.f_outgo.fc1.bias, self.f_income.fc1.bias])
    #end _fc1_weights

    @staticmethod
    def _mlp_tail(mlp, pre):
        """The rest of MLP.forward after fc1: pre (B, R, M) pre-activation ->
        (B, R, H)."""
        B, R = pre.shape[:2]
        out = mlp.fc2(mlp.dropout(F.relu(pre)))
        return mlp.bn(out.reshape(B * R, -1)).reshape(B, R, -1)
    #end _mlp_tail

    def _step(self, emb_t, active_f, denom_t, h, fc1_weight, edge_bias):
        """emb_t (B, N, e): this step's _interaction_embeddings. active_f
        (B, N) float: 1 for the tags active this step. denom_t (B, N): its
        _message_denominators. h (B, N, H) is the hidden state entering the
        step. fc1_weight, edge_bias: _fc1_weights(). Returns the updated
        hidden state."""
        B, N, H = h.shape[0], self.num_concepts, self.hidden_size
        M = edge_bias.shape[0] // 2
        src, dst, w = self.edge_src, self.edge_dst, self.edge_weight

        h_prime = torch.cat([h, emb_t], dim=-1)  # (B, N, H+e)
        proj = F.linear(h_prime, fc1_weight)  # (B, N, 5M), see _fc1_weights

        # fc1 of both edge MLPs on every edge: [:M] f_outgo's, [M:] f_income's.
        pre = proj[:, src, :2 * M] + proj[:, dst, 2 * M:4 * M] + edge_bias  # (B, E, 2M)

        # Outgoing: active i = src sends to k = dst along A[i, k].
        out_msg = self._mlp_tail(self.f_outgo, pre[..., :M])  # (B, E, H)
        # Incoming: active i = dst sends to k = src along A[k, i].
        inc_msg = self._mlp_tail(self.f_income, pre[..., M:])

        m = h.new_zeros(B, N, H)
        m = m.index_add(1, dst, (w * active_f[:, src]).unsqueeze(-1) * out_msg)
        m = m.index_add(1, src, (w * active_f[:, dst]).unsqueeze(-1) * inc_msg)

        # Each active node also receives its own self message, counted as
        # one more message in the average (see _message_denominators).
        m_self = self._mlp_tail(self.f_self, proj[..., 4 * M:] + self.f_self.fc1.bias)  # (B, N, H)
        m = (m + active_f.unsqueeze(-1) * m_self) / denom_t.unsqueeze(-1)

        m_tilde = self.erase_add(m.reshape(B * N, H))
        return self.gru_cell(m_tilde, h.reshape(B * N, H)).reshape(B, N, H)
    #end _step

    def forward(self, interaction, quiz_ids, timing):
        """interaction: (T, B, N) long, see build_interactions. quiz_ids and
        timing are unused; they are accepted so every EdNet model (see
        saint_plus.py) shares one call. Returns logits (T, B, N) where
        logits[t] is computed from the state after steps 0..t-1.

        Everything that doesn't depend on the hidden state -- each step's
        embeddings, active tags and message denominators, and the
        rearranged fc1 weights -- is computed once, before the loop, and the
        logits once, after it."""
        T, B, N = interaction.shape
        H = self.hidden_size

        h = self.h_init.view(1, 1, H).expand(B, N, H).contiguous()
        states = [h]

        # Step T - 1's interaction only feeds a state no logit reads.
        steps = interaction[:-1]
        emb_all = self._interaction_embeddings(steps)  # (T-1, B, N, e)
        active_all = (steps != INACTIVE).to(h.dtype)  # (T-1, B, N)
        denom_all = self._message_denominators(active_all)
        fc1_weight, edge_bias = self._fc1_weights()

        for t in range(T - 1):
            h = self._step(emb_all[t], active_all[t], denom_all[t], h, fc1_weight, edge_bias)
            states.append(h)
        #end for

        return self._predict(torch.stack(states, dim=0))
    #end forward
#end GKTModel


def build_interactions(sphere):
    """sphere: (..., N, NUM_FEATURES) from sphere_features. Returns (..., N)
    long interaction bits: a quizzed (asked) tag gets CORRECT_BIT if it is
    displayed (some question on it answered correctly) and INCORRECT_BIT
    otherwise; a lecture on it adds STUDIED_BIT and an explanation
    FEEDBACK_BIT. INACTIVE (0) if none apply."""
    asked = sphere[..., ASKED_FEATURE] > 0
    displayed = sphere[..., DISPLAYED_FEATURE] > 0
    return (
        (asked & displayed).long() * CORRECT_BIT
        + (asked & ~displayed).long() * INCORRECT_BIT
        + (sphere[..., EXPOSURE_FEATURE] > 0).long() * STUDIED_BIT
        + (sphere[..., FEEDBACK_FEATURE] > 0).long() * FEEDBACK_BIT
    )
#end build_interactions


def softmin_log_eligible(logits, mask, log_tau):
    """logits (T, B, N), mask (T, B, Q, N) float, the tags of each question's
    CORRECT_SLOT. Returns (T, B, Q) logsigmoid(m), where m = -tau *
    log(sum_k exp(-logit_k / tau)) is a soft minimum over the question's tags
    -- xktsim/gkt.softmin_log_eligible, for one real answer per question,
    without its multiplication by the tag count n: that scaling is for
    xktsim's multi-answer quizzes, and here it would only penalize questions
    with more tags. One unknown tag drags m down to about its logit, known
    tags barely move it, m never exceeds the hard min (equal logits give
    m = logit - tau * log(n)), and tau -> 0 is the hard min."""
    tau = log_tau.exp()
    neg = (-logits / tau).unsqueeze(2).expand_as(mask)
    # Finite fill (not -inf) so the empty rows (questions past a bundle's
    # last) don't produce NaN gradients through logsumexp; their answers are
    # -1, so no loss reads them.
    neg = neg.masked_fill(mask == 0, -1e9)
    m = -tau * torch.logsumexp(neg, dim=-1)
    return F.logsigmoid(m)
#end softmin_log_eligible


def answer_scores(logits, quiz_ids, answer_mask, model):
    """logits (T, B, N), quiz_ids (T, B), answer_mask (NUM_BUNDLES, Q, 2, N)
    from preprocess_ednet's quiz bank. Returns (T, B, Q, 2) scores:
    CORRECT_SLOT is softmin_log_eligible over the question's tags,
    INCORRECT_SLOT is model.incorrect_bias."""
    mask = answer_mask[quiz_ids.clamp(min=0), :, CORRECT_SLOT].float()  # (T, B, Q, N)
    correct = softmin_log_eligible(logits, mask, model.log_tau)
    incorrect = model.incorrect_bias.expand_as(correct)
    return torch.stack([correct, incorrect], dim=-1)  # CORRECT_SLOT, INCORRECT_SLOT
#end answer_scores


def loss_func(scores, quiz_answers):
    """Cross-entropy of softmax(scores) against the picked answer slot
    (-1 = no question / no response), averaged over the answered ones.
    ignore_index rather than boolean indexing, which would make the host
    wait for the device to learn how many answers there are."""
    return F.cross_entropy(scores.reshape(-1, scores.shape[-1]), quiz_answers.reshape(-1), ignore_index=-1)
#end loss_func


def sphere_features(student, answer_mask):
    """One student's (T, N, NUM_FEATURES) per-step tag features from
    preprocess_ednet's sparse record: exposure (a lecture on the tag),
    feedback (an explanation of a bundle with a question on it), displayed
    (some question on it answered correctly at the step's quiz) and asked
    (some question on it answered at all). answer_mask: the quiz bank, on the
    CPU."""
    quiz_ids, answers = student["quiz_ids"], student["quiz_answers"]
    T, N = quiz_ids.shape[0], answer_mask.shape[-1]
    x = torch.zeros(T, N, NUM_FEATURES)
    for feature, pairs in ((EXPOSURE_FEATURE, student["exposure"]), (FEEDBACK_FEATURE, student["feedback"])):
        if pairs.numel():
            x[pairs[:, 0], pairs[:, 1], feature] = 1.0
        #end if
    #end for

    tags = answer_mask[quiz_ids.clamp(min=0), :, CORRECT_SLOT]  # (T, Q, N)
    answered = (answers != -1) & (quiz_ids != -1).unsqueeze(-1)  # (T, Q)
    correct = answered & (answers == CORRECT_SLOT)
    x[..., ASKED_FEATURE] = (tags & answered.unsqueeze(-1)).any(dim=1).float()
    x[..., DISPLAYED_FEATURE] = (tags & correct.unsqueeze(-1)).any(dim=1).float()
    return x
#end sphere_features


def pack_sphere(sphere):
    """(..., N, NUM_FEATURES) 0/1 sphere_features -> (..., N) uint8, feature
    f in bit f. unpack_sphere inverts it exactly."""
    bits = torch.arange(NUM_FEATURES, dtype=torch.uint8)
    return ((sphere > 0).to(torch.uint8) << bits).sum(dim=-1).to(torch.uint8)
#end pack_sphere


def unpack_sphere(packed):
    """pack_sphere's (..., N) uint8 -> (..., N, NUM_FEATURES) uint8 0/1, on
    packed's device."""
    bits = torch.arange(NUM_FEATURES, dtype=torch.uint8, device=packed.device)
    return (packed.unsqueeze(-1) >> bits) & 1
#end unpack_sphere


def collate_students(items):
    """Batch of StudentSet items (preprocess_ednet student record,
    pack_sphere'd sphere_features) -> (packed, quiz_ids, quiz_answers,
    timing, step_mask), student-major (B, T, ...) and right-padded to the
    longest trace: packed is the (B, T, N) pack_sphere'd sphere_features
    (0, i.e. no features, past a trace's end), quiz_ids / quiz_answers are
    -1 past a trace's end, timing (B, T, 2) holds elapsed and lag seconds,
    and step_mask (B, T) is True on a trace's own steps. The sphere stays
    packed (1 byte per tag, against 16 as float features) until
    StudentSet.to_device unpacks it and applies build_input on the device."""
    B = len(items)
    T = max(s["quiz_ids"].shape[0] for s, _ in items)
    Q, N = items[0][0]["quiz_answers"].shape[1], items[0][1].shape[-1]

    sphere = torch.zeros(B, T, N, dtype=torch.uint8)
    quiz_ids = torch.full((B, T), -1, dtype=torch.long)
    quiz_answers = torch.full((B, T, Q), -1, dtype=torch.long)
    timing = torch.zeros(B, T, 2)
    step_mask = torch.zeros(B, T, dtype=torch.bool)
    for b, (student, packed) in enumerate(items):
        n = student["quiz_ids"].shape[0]
        sphere[b, :n] = packed
        quiz_ids[b, :n] = student["quiz_ids"]
        quiz_answers[b, :n] = student["quiz_answers"]
        timing[b, :n, ELAPSED] = student["elapsed"]
        timing[b, :n, LAG] = student["lag"]
        step_mask[b, :n] = True
    #end for
    return sphere, quiz_ids, quiz_answers, timing, step_mask
#end collate_students


# Fixed trace-length buckets (in steps, i.e. submitted bundles), as
# junyi_train.BUCKETS / assistments_train.BUCKETS: (label, lo (inclusive),
# hi (exclusive, None = unbounded)).
BUCKETS = [("<50", 0, 50), ("50-100", 50, 100), ("100-150", 100, 150), (">150", 150, None)]


def trace_length(student):
    """A preprocess_ednet student record's number of steps."""
    return student["quiz_ids"].shape[0]
#end trace_length


def bucket_index(length):
    """The index into BUCKETS of the bucket holding a trace of this length."""
    for i, (_, lo, hi) in enumerate(BUCKETS):
        if length >= lo and (hi is None or length < hi):
            return i
        #end if
    #end for
    raise ValueError(f"No bucket for trace length {length}")
#end bucket_index


class LengthBucketSampler(Sampler):
    """Batch sampler combining junyi_train's make_bucket_loaders,
    LengthBucketSampler and shuffled_epoch_batches in one: students are
    split into BUCKETS by trace length, each bucket is sorted by length and
    cut into batches -- so a batch never mixes buckets, and within one holds
    students of similar length, which collate_students then pads only to
    its own longest -- and, with shuffle, length ties are broken randomly and
    the batches of all buckets are shuffled together every epoch, so training
    sees a random mix of short and long batches rather than one bucket at a
    time. Batch membership is still length-sorted, the usual bucketing
    trade-off.

    lengths: (n,) tensor, each dataset row's trace length."""

    def __init__(self, lengths, batch_size, shuffle):
        self.lengths = torch.as_tensor(lengths)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.buckets = torch.tensor([bucket_index(int(n)) for n in self.lengths], dtype=torch.long)
    #end __init__

    def _bucket_batches(self):
        batches = []
        for b in range(len(BUCKETS)):
            members = (self.buckets == b).nonzero(as_tuple=True)[0]
            if self.shuffle:
                members = members[torch.randperm(len(members))]
            #end if
            members = members[torch.argsort(self.lengths[members], stable=True)]
            batches.extend(torch.split(members, self.batch_size))
        #end for
        return batches
    #end _bucket_batches

    def __iter__(self):
        batches = self._bucket_batches()
        if self.shuffle:
            batches = [batches[j] for j in torch.randperm(len(batches))]
        #end if
        return iter([b.tolist() for b in batches])
    #end __iter__

    def __len__(self):
        counts = torch.bincount(self.buckets, minlength=len(BUCKETS))
        return int(((counts + self.batch_size - 1) // self.batch_size).sum())
    #end __len__
#end LengthBucketSampler


class StudentSet(Dataset):
    """One split's student records, batched by collate_students; to_device
    then applies the split's build_input to each batch on the device. indices holds each student's global index
    (students.pkl order), which is not contiguous once --max-steps drops
    students. answer_mask: the quiz bank, on the CPU."""

    def __init__(self, students, answer_mask, build_input, indices):
        self.students = students
        self.build_input = build_input
        self.indices = torch.as_tensor(indices, dtype=torch.long)
        self.lengths = torch.tensor([trace_length(s) for s in students], dtype=torch.long)
        # Each student's sphere_features, built once here rather than every
        # epoch in collate_students, and bit-packed (pack_sphere) to keep
        # them small.
        self.packed_spheres = [pack_sphere(sphere_features(s, answer_mask)) for s in students]
    #end __init__

    def __len__(self):
        return len(self.students)
    #end __len__

    def __getitem__(self, i):
        return self.students[i], self.packed_spheres[i]
    #end __getitem__

    def length_order(self):
        """(n,) long: the dataset rows longest trace first (ties in row
        order) -- the order loader(by_length=True) batches them in."""
        return self.lengths.argsort(descending=True, stable=True)
    #end length_order

    def loader(self, batch_size, shuffle=False, pin_memory=False, by_length=False, bucket=False):
        """by_length: batch the students longest trace first rather than in
        order, so each batch pads its traces as little as possible. Only for
        passes whose result doesn't depend on which students share a batch,
        e.g. evaluation. bucket: batch by LengthBucketSampler (BUCKETS),
        shuffled each epoch under shuffle -- for training."""
        if bucket:
            return DataLoader(
                self, batch_sampler=LengthBucketSampler(self.lengths, batch_size, shuffle), pin_memory=pin_memory,
                num_workers=0, collate_fn=collate_students)
        #end if
        sampler = None
        if by_length:
            sampler = self.length_order().tolist()
        #end if
        return DataLoader(
            self, batch_size=batch_size, shuffle=shuffle, sampler=sampler, pin_memory=pin_memory, num_workers=0,
            collate_fn=collate_students)
    #end loader

    def to_device(self, batch, device):
        """A loader batch, time-major (T, B, ...) on device: (interaction,
        quiz_ids, quiz_answers, timing, step_mask), interaction being
        build_input applied to the (T, B, N, NUM_FEATURES) uint8 0/1
        sphere_features, unpacked there."""
        # Loader tensors are (B, T, ...); the models are time-major.
        packed, *rest = (t.transpose(0, 1).to(device, non_blocking=True) for t in batch)
        return [self.build_input(unpack_sphere(packed)), *rest]
    #end to_device
#end StudentSet


def evaluate_in_batches(model, dataset, answer_mask, batch_size, device, on_batch=None):
    """(answer loss, answer accuracy) over every answered question of
    dataset -- the shared objective, and the training objective. Students
    are batched longest trace first (StudentSet.loader's by_length) to pad
    as little as possible; the totals don't depend on the batching. The
    sums stay on the device until the end, so the host never waits on it
    mid-pass.

    on_batch (optional): called as on_batch(rows, scores, quiz_ids,
    quiz_answers) for every batch with an answered question, rows being the
    (B,) dataset rows of its students, so a caller (ednet_test.py) can keep
    per-answer results from this same pass rather than running the model
    again."""
    model.eval()
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    answer_hits = torch.zeros((), dtype=torch.long, device=device)
    count = 0
    order = dataset.length_order()
    first = 0

    with torch.no_grad():
        for batch in dataset.loader(batch_size, pin_memory=(device.type == "cuda"), by_length=True):
            rows = order[first:first + batch[1].shape[0]]
            first += rows.shape[0]
            n = int((batch[2] != -1).sum())  # CPU quiz_answers: no sync.
            if n == 0:
                continue
            #end if
            interaction, quiz_ids, quiz_answers, timing, _ = dataset.to_device(batch, device)
            logits = model(interaction, quiz_ids, timing)
            scores = answer_scores(logits, quiz_ids, answer_mask, model)

            loss_sum += loss_func(scores, quiz_answers).double() * n
            count += n
            # Unanswered entries are -1, which argmax never equals.
            answer_hits += (scores.argmax(-1) == quiz_answers).sum()
            if on_batch is not None:
                on_batch(rows, scores, quiz_ids, quiz_answers)
            #end if
        #end for
    #end with

    return loss_sum.item() / (count + 1e-8), answer_hits.item() / (count + 1e-8)
#end evaluate_in_batches


def print_metrics(prefix, loss, answer_acc):
    print(f"{prefix} answer acc: {answer_acc:.4f}")
    print(f"{prefix} loss: {loss}", flush=True)
#end print_metrics


def train_one_epoch(model, loader, optimizer, answer_mask, device):
    """Returns the epoch's mean training loss, each batch weighted by its
    answered-question count: length-bucketed batches vary a lot in how many
    questions they hold, so a one-batch-one-vote mean would over/under-count
    buckets. As in junyi_train.train_one_epoch. The sum stays on the device
    until the end, so the host never waits on it mid-epoch."""
    total_loss = torch.zeros((), dtype=torch.float64, device=device)
    total_weight = 0
    for batch in loader:
        n = int((batch[2] != -1).sum())  # CPU quiz_answers: no sync.
        if n == 0:
            continue
        #end if
        interaction, quiz_ids, quiz_answers, timing, step_mask = loader.dataset.to_device(batch, device)

        logits = model(interaction, quiz_ids, timing)
        loss = loss_func(answer_scores(logits, quiz_ids, answer_mask, model), quiz_answers)
        # Training-only terms a model can add on top of the shared objective,
        # e.g. DKT+'s reconstruction and waviness regularizers (dkt_plus.py).
        # Not part of the validation loss, so every model early-stops on the
        # same objective.
        if hasattr(model, "regularization"):
            loss = loss + model.regularization(logits, interaction, step_mask)
        #end if

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()

        total_loss += loss.detach().double() * n
        total_weight += n
    #end for
    return total_loss.item() / (total_weight + 1e-8)
#end train_one_epoch


def train(model, train_set, valid_set, answer_mask, config, device, patience=PATIENCE):
    """Early stopping on validation loss, returning the best epoch's
    state_dict -- same convention as xktsim/gkt.train."""
    optimizer = optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["l2"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    valid_loss, answer_acc = evaluate_in_batches(model, valid_set, answer_mask, config["eval_batch_size"], device)
    scheduler.step(valid_loss)
    print("Initial values")
    print_metrics("Validation", valid_loss, answer_acc)
    print("", flush=True)

    best_valid_loss = valid_loss
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    loader = train_set.loader(config["batch_size"], shuffle=True, pin_memory=(device.type == "cuda"),
                              bucket=config.get("length_buckets", True))

    for epoch in range(config["epochs"]):
        model.train()
        train_loss = train_one_epoch(model, loader, optimizer, answer_mask, device)

        valid_loss, answer_acc = evaluate_in_batches(model, valid_set, answer_mask, config["eval_batch_size"], device)
        scheduler.step(valid_loss)

        print(f"Finished Epoch {epoch + 1}")
        print(f"Training loss (avg): {train_loss}")
        print_metrics("Validation", valid_loss, answer_acc)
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


def prepare_data(args, device, build_input=build_interactions, test_only=False):
    """Loads preprocess_ednet.py's output and splits it -- everything main()
    (and dkt_plus.py / saint_plus.py / ednet_answer_train.py) need that
    doesn't depend on the model. Returns (num_tags, adjacency, answer_mask,
    train_set, valid_set, test_set): answer_mask is the quiz bank on device,
    each split a StudentSet whose batches carry build_input(sphere_features)
    as their interaction -- build_interactions by default, or a model's own
    encoding (e.g. dkt_plus.build_inputs). args.ood: preprocess_ednet_ood.py's
    students and split instead. args.num_students (optional, ignored under
    args.ood): keep only the first this many students before splitting.
    args.max_steps (optional): drop every student
    whose trace has more steps than this, from all three splits.
    args.min_steps (optional, 0 = off): drop every training student whose
    trace has fewer steps than this; valid and test are left untouched, as
    junyi_answer_train.py's --min-steps. The split itself is made first, so
    the remaining students stay in the same split as without either flag.
    test_only: build only the test StudentSet (its per-student features are
    the costly part); train_set and valid_set are then None."""
    num_tags, adjacency = load_concept_space()
    students = load_pickle(OOD_STUDENTS_FILE if args.ood else "students.pkl")
    answer_mask = load_pickle("quiz_answer_mask.pkl").bool()

    num_students = getattr(args, "num_students", None)
    if num_students is not None and not args.ood:
        # preprocess_ednet.py already shuffled them, so a prefix is a random
        # sample.
        students = students[:num_students]
    #end if

    S = len(students)
    if args.ood:
        # preprocess_ednet_ood.py wrote the students train, valid, test.
        split = load_pickle(OOD_SPLIT_FILE)
        n_train, n_valid = split["num_train"], split["num_valid"]
    else:
        # preprocess_ednet.py already shuffles students, so contiguous splits
        # are random.
        n_train = int(args.train_frac * S)
        n_valid = int(args.valid_frac * S)
    #end if/else
    splits = [range(0, n_train), range(n_train, n_train + n_valid), range(n_train + n_valid, S)]
    max_steps = getattr(args, "max_steps", None)
    if max_steps is not None:
        kept = [[i for i in s if students[i]["quiz_ids"].shape[0] <= max_steps] for s in splits]
        dropped = [len(s) - len(k) for s, k in zip(splits, kept)]
        print(f"--max-steps {max_steps}: dropped {dropped[0]} train / {dropped[1]} valid / {dropped[2]} test "
              "students with longer traces", flush=True)
        splits = kept
    #end if
    min_steps = getattr(args, "min_steps", 0) or 0
    if min_steps > 0:
        num_before = len(splits[0])
        splits[0] = [i for i in splits[0] if trace_length(students[i]) >= min_steps]
        print(f"--min-steps {min_steps}: removed {num_before - len(splits[0])} of {num_before} train students",
              flush=True)
    #end if
    train_set, valid_set, test_set = (
        StudentSet([students[i] for i in s], answer_mask, build_input, list(s))
        if not test_only or k == 2 else None for k, s in enumerate(splits))
    print(f"{len(splits[0])} train / {len(splits[1])} valid / {len(splits[2])} test students", flush=True)

    return num_tags, adjacency, answer_mask.to(device), train_set, valid_set, test_set
#end prepare_data


def fit_and_test(model, data, args, device, model_path):
    """Trains with early stopping, reports test metrics for the best epoch
    and saves its state_dict to --model-path if given, else to model_path
    (ood_path(model_path) under --ood). data is prepare_data's output."""
    model_path = args.model_path or ood_path(model_path, args.ood)
    _, _, answer_mask, train_set, valid_set, test_set = data

    config = {
        "epochs": args.epochs, "lr": args.lr, "l2": args.l2,
        "batch_size": args.batch_size, "eval_batch_size": args.eval_batch_size,
        "length_buckets": not args.no_length_buckets,
    }
    state_dict = train(model, train_set, valid_set, answer_mask, config, device, patience=args.patience)

    model.load_state_dict(state_dict)
    test_loss, answer_acc = evaluate_in_batches(model, test_set, answer_mask, config["eval_batch_size"], device)
    print_metrics("Test", test_loss, answer_acc)

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    torch.save(state_dict, model_path)
#end fit_and_test


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = prepare_data(args, device)
    num_tags, adjacency = data[:2]

    model = GKTModel(
        num_tags, adjacency, args.embed_size, args.hidden_size, args.mlp_hidden_size,
        args.dropout, use_compile=args.compile, log_tau=args.tau).to(device)

    fit_and_test(model, data, args, device, MODEL_PATH)
#end main


def add_shared_args(parser, model_path):
    """Data-split, training and answer-head flags shared with dkt_plus.py
    and saint_plus.py, so all three train on the same objective. model_path
    is the calling script's default save path, shown in --model-path's help."""
    parser.add_argument(
        "--model-path", default=None,
        help=f"Path to save the trained model's state_dict to. Default: {model_path} "
             f"({ood_path(model_path)} under --ood).",
    )
    parser.add_argument("--train-frac", type=float, default=TRAIN_FRAC)
    parser.add_argument("--valid-frac", type=float, default=VALID_FRAC)
    parser.add_argument("--ood", action="store_true", help=OOD_HELP + " --train-frac/--valid-frac are ignored.")
    parser.add_argument("--num-students", type=int, default=None, help=NUM_STUDENTS_HELP)
    parser.add_argument("--min-steps", type=int, default=0, help=MIN_STEPS_HELP)
    parser.add_argument("--max-steps", type=int, default=None, help=MAX_STEPS_HELP)
    parser.add_argument("--eval-batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--no-length-buckets", action="store_true", help=NO_LENGTH_BUCKETS_HELP)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--l2", type=float, default=0.00)
    parser.add_argument("--answer-head", choices=["softmin"], default="softmin",
                        help="How a question's tags combine into its correct answer's score; only softmin is "
                             "ported. Default: %(default)s")
    parser.add_argument("--tau", type=float, default=LOG_TAU, help=TAU_HELP)
#end add_shared_args


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a GKTModel (Graph-based Knowledge Tracing) on preprocess_ednet.py's EdNet-KT3 data.")
    add_shared_args(parser, MODEL_PATH)
    parser.add_argument("--embed-size", type=int, default=EMBED_SIZE)
    parser.add_argument("--hidden-size", type=int, default=HIDDEN_SIZE)
    parser.add_argument("--mlp-hidden-size", type=int, default=MLP_HIDDEN_SIZE)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--compile", action="store_true", help="torch.compile the per-timestep body.")
    return parser.parse_args()
#end parse_args


if __name__ == "__main__":
    main()
#end if
