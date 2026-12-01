import argparse
import copy
import os
import pickle

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.utils.data import TensorDataset, DataLoader

from . import concept_space as cs

# Graph-based Knowledge Tracing (Nakagawa, Iwasawa & Matsuo, "Graph-based
# Knowledge Tracing: Modeling Student Proficiency Using Graph Neural
# Network", RLGM @ ICLR 2019), adapted from assistments/gkt.py to the
# synthetic data produced by generate_xktsim.py.
#
# Differences from assistments/gkt.py:
#   * Nodes are every misconception and sphere (NUM_MIS + NUM_SPHERE, in the
#     same mis-then-sphere order as `labels`), connected by the REQUIRED and
#     DERIVED relations rather than a statistics-based transition graph.
#   * Each sphere has three interaction embeddings -- correct, incorrect,
#     studied -- instead of two. A sphere quizzed at step t uses its correct
#     or incorrect embedding (per `displayed`); a sphere that was exposed but
#     not quizzed uses its studied embedding. Quiz feedback has its own
#     per-concept embedding, used the same way, and summed with the studied
#     embedding when a sphere gets both in one step.
#     A misconception assessed at a quiz uses its correct or incorrect
#     embedding (per its own `displayed`); otherwise it uses its concept
#     embedding and learns only from propagated messages.
#   * Any number of spheres can be active in one step. Every active sphere i
#     sends an outgoing message to each k with A[i, k] > 0 and an incoming
#     message to each k with A[k, i] > 0 (plus a self message to itself).
#     Each node's aggregated message is the adjacency-weighted sum of the
#     messages it receives, divided by the sum of those weights -- e.g. one
#     incoming and one outgoing message are averaged by dividing by 2.
#     REQUIRED and DERIVED edges use separate f_outgo / f_income MLPs, and
#     misconceptions a separate f_self from spheres.
#   * Messages are computed per edge of the (fixed, sparse) adjacency rather
#     than for every (i, k) pair, so a step costs O(E) regardless of how many
#     spheres are active.
#   * logits[t] predicts labels[t] from the hidden state *before* step t's
#     interactions are folded in (matching xktsim_model.py's t-1 shift and
#     generate_xktsim's labels, which only count exposures before t).
#   * Training targets are the quiz answers students picked, not calc_labels.
#     Each real answer's score is log P(eligible): the log of the product of
#     its concepts' predicted probabilities at the quiz step (spheres and
#     misconceptions alike), or with --answer-head softmin, the log-sigmoid
#     of a soft minimum of its concept logits times its concept count (see
#     softmin_log_eligible). "I don't know" scores a learned bias. A softmax
#     over the scores gives P(pick). With --base-loss, the original masked
#     BCE against calc_labels (minus the negatives for never-exposed
#     spheres and their misconceptions, see prepare_data) is added to that answer loss. The ground-truth
#     labels are still used for the reported per-concept metrics.
#   * Every message MLP (f_self, f_outgo, f_income and their _mis / _derived
#     variants) also takes the student profile -- generate_xktsim's static
#     rol and cre_om one-hots, see prepare_data -- appended to its input
#     once. --no-profile drops it.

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
            "so tests read it from there. Default: %(default)s (tau = 1)")

TRAIN_FRAC = 0.7
VALID_FRAC = 0.2

NUM_INTERACTIONS = 3
INACTIVE, CORRECT, INCORRECT, STUDIED = -1, 0, 1, 2
# Codes past the interaction_embed rows: FEEDBACK uses only feedback_embed,
# STUDIED_FEEDBACK (exposure and feedback in one step) the sum of the
# STUDIED row and feedback_embed. See GKTModel._step.
FEEDBACK, STUDIED_FEEDBACK = 3, 4

# Per-sphere feature layout of sphere<FILE_EXTEND>.pkl -- see
# generate_xktsim.build_inputs: rol (2), cre_om (2), exposure, feedback,
# displayed.
EXPOSURE_FEATURE = 4
FEEDBACK_FEATURE = 5
DISPLAYED_FEATURE = 6

# The leading rol (2) and cre_om (2) features, shared by sphere and mis
# inputs, are the student profile: constant over time and concepts.
PROFILE_SIZE = 4

# Per-misconception feature layout of mis<FILE_EXTEND>.pkl -- see
# generate_xktsim.build_inputs: rol (2), cre_om (2), its sphere's feedback,
# displayed, asked.
MIS_DISPLAYED_FEATURE = 5
MIS_ASKED_FEATURE = 6

FILE_EXTEND = "_post"
DATA_STEM = cs.DATA_DIR
MODEL_PATH = cs.model_path("gkt.pt")


def load_concept_space():
    """The shared concept space (concept_space.py), the same REQUIRED /
    DERIVED and concept order xktsim_train.py and generate_xktsim.py use.

    Returns (num_mis, num_sphere, adjacency) where adjacency is (2, N, N)
    float over the mis-then-sphere space: adjacency[0] holds the
    REQUIRED edges (prerequisite -> dependent), adjacency[1] the DERIVED
    edges (misconception -> sphere). A pair in both is kept only as DERIVED."""
    num_mis, num_sphere = cs.NUM_MIS, cs.NUM_SPHERE
    required = cs.REQUIRED.float()
    derived = cs.DERIVED.float()

    derived = derived.clamp(max = 1)
    required = required.clamp(max = 1) * (derived == 0)
    adjacency = torch.stack([required, derived])
    adjacency[:, torch.arange(adjacency.shape[1]), torch.arange(adjacency.shape[1])] = 0
    return num_mis, num_sphere, adjacency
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
    def __init__(self, num_concepts, num_mis, adjacency, embed_size=EMBED_SIZE, hidden_size=HIDDEN_SIZE,
                 mlp_hidden_size=MLP_HIDDEN_SIZE, dropout=DROPOUT, use_compile=False,
                 answer_head="product", profile_size=PROFILE_SIZE, log_tau=LOG_TAU):
        super().__init__()
        self.num_concepts = num_concepts
        self.num_mis = num_mis
        self.answer_head = answer_head
        self.embed_size = embed_size
        self.hidden_size = hidden_size

        self.concept_embed = nn.Embedding(num_concepts, embed_size)  # E_c
        # E_x: row type * N + k is concept k's {correct, incorrect, studied}
        # embedding. Misconceptions are never STUDIED, so those rows go unused.
        self.interaction_embed = nn.Embedding(NUM_INTERACTIONS * num_concepts, embed_size)
        # Concept k's quiz-feedback embedding, used like its studied
        # (exposure) row of E_x. Misconceptions never get feedback.
        self.feedback_embed = nn.Embedding(num_concepts, embed_size)

        # f_self / f_outgo / f_income are for spheres and REQUIRED edges; the
        # _mis / _derived variants for misconceptions and DERIVED edges. Each
        # also takes the student profile, appended once to its input.
        self_in = hidden_size + embed_size + profile_size
        pair_in = 2 * (hidden_size + embed_size) + profile_size
        self.f_self = MLP(self_in, mlp_hidden_size, hidden_size, dropout)
        self.f_self_mis = MLP(self_in, mlp_hidden_size, hidden_size, dropout)
        self.f_outgo = MLP(pair_in, mlp_hidden_size, hidden_size, dropout)
        self.f_income = MLP(pair_in, mlp_hidden_size, hidden_size, dropout)
        self.f_outgo_derived = MLP(pair_in, mlp_hidden_size, hidden_size, dropout)
        self.f_income_derived = MLP(pair_in, mlp_hidden_size, hidden_size, dropout)

        self.erase_add = EraseAddGate(hidden_size)
        self.gru_cell = nn.GRUCell(hidden_size, hidden_size)

        self.h_init = nn.Parameter(torch.randn(hidden_size))

        # Separate prediction heads for the first num_mis nodes
        # (misconceptions) and the rest (spheres).
        self.mis_out_proj = nn.Linear(hidden_size, 1, bias=False)
        self.sphere_out_proj = nn.Linear(hidden_size, 1, bias=False)
        self.out_bias = nn.Parameter(torch.zeros(num_concepts))
        # Score of the "I don't know" answer slot, see answer_scores.
        self.idk_bias = nn.Parameter(torch.zeros(1))
        # Soft-min temperature (log tau) for answer_head == "softmin", fixed
        # at --tau. A buffer, not a parameter: it follows the model's device
        # and is saved in its state_dict, but is never trained.
        self.register_buffer("log_tau", torch.full((1,), float(log_tau)))

        # The graph is fixed, so store each relation as an edge list: edge e
        # is src[e] -> dst[e] with weight A[src[e], dst[e]]. Non-persistent
        # so the saved state_dict holds only learned parameters.
        for name, adj in (("required", adjacency[0]), ("derived", adjacency[1])):
            src, dst = adj.nonzero(as_tuple=True)
            self.register_buffer(f"{name}_src", src, persistent=False)
            self.register_buffer(f"{name}_dst", dst, persistent=False)
            self.register_buffer(f"{name}_weight", adj[src, dst].float(), persistent=False)
        #end for

        # See assistments/gkt.py: compile only the per-step body. Off by
        # default since Inductor needs a working C++/Triton toolchain.
        self._step = torch.compile(self._step, dynamic=True) if use_compile else self._step
    #end __init__

    def _predict(self, h):
        logits = torch.cat([
            self.mis_out_proj(h[:, :self.num_mis]),
            self.sphere_out_proj(h[:, self.num_mis:]),
        ], dim=1).squeeze(-1)
        return logits + self.out_bias.unsqueeze(0)  # (B, N)
    #end _predict

    def _edge_messages(self, h_prime, profile, active_f, src, dst, w, f_outgo, f_income, m, count):
        """Adds one relation's outgoing and incoming messages (and their
        weights) into m (B, N, H) and count (B, N); returns both. profile is
        (B, P)."""
        B, E, H = h_prime.shape[0], src.shape[0], self.hidden_size

        h_src = h_prime[:, src]  # (B, E, H+e)
        h_dst = h_prime[:, dst]
        p_edge = profile.unsqueeze(1).expand(B, E, -1)  # (B, E, P)

        # Outgoing: active i = src sends to k = dst along A[i, k].
        out_msg = f_outgo(torch.cat([h_src, h_dst, p_edge], dim=-1).reshape(B * E, -1)).reshape(B, E, H)
        out_w = w * active_f[:, src]  # (B, E)

        # Incoming: active i = dst sends to k = src along A[k, i].
        inc_msg = f_income(torch.cat([h_dst, h_src, p_edge], dim=-1).reshape(B * E, -1)).reshape(B, E, H)
        inc_w = w * active_f[:, dst]

        m = m.index_add(1, dst, out_w.unsqueeze(-1) * out_msg)
        m = m.index_add(1, src, inc_w.unsqueeze(-1) * inc_msg)
        count = count.index_add(1, dst, out_w).index_add(1, src, inc_w)
        return m, count
    #end _edge_messages

    def _step(self, interaction_t, profile, c_embed_all, x_embed_all, f_embed_all, h, node_idx):
        """interaction_t (B, N) long: INACTIVE, or the CORRECT / INCORRECT /
        STUDIED / FEEDBACK / STUDIED_FEEDBACK interaction each node had this
        step. profile (B, P) is the student profile. h (B, N, H) is the
        hidden state entering the step; returns the updated hidden state."""
        B, N, H = h.shape[0], self.num_concepts, self.hidden_size

        active = interaction_t >= 0  # (B, N)
        active_f = active.float()

        # h'_k = [h_k, E_x(k, type)] for active k, else [h_k, E_c(k)]. Feedback
        # adds E_f(k) on top of the E_x row, which is dropped for FEEDBACK
        # alone (no exposure).
        has_feedback = (interaction_t == FEEDBACK) | (interaction_t == STUDIED_FEEDBACK)
        x_type = torch.where(interaction_t == STUDIED_FEEDBACK, STUDIED, interaction_t)
        has_x = active & (x_type != FEEDBACK)
        x_embed = (
            x_embed_all[x_type.clamp(0, NUM_INTERACTIONS - 1), node_idx] * has_x.unsqueeze(-1)
            + f_embed_all.unsqueeze(0) * has_feedback.unsqueeze(-1)
        )  # (B, N, e)
        emb = torch.where(active.unsqueeze(-1), x_embed, c_embed_all.unsqueeze(0))
        h_prime = torch.cat([h, emb], dim=-1)  # (B, N, H+e)

        m = h.new_zeros(B, N, H)
        count = h.new_zeros(B, N)
        m, count = self._edge_messages(
            h_prime, profile, active_f, self.required_src, self.required_dst, self.required_weight,
            self.f_outgo, self.f_income, m, count)
        m, count = self._edge_messages(
            h_prime, profile, active_f, self.derived_src, self.derived_dst, self.derived_weight,
            self.f_outgo_derived, self.f_income_derived, m, count)

        # Each active node also receives its own self message, counted as
        # one more message in the average.
        M = self.num_mis
        self_in = torch.cat([h_prime, profile.unsqueeze(1).expand(B, N, -1)], dim=-1)  # (B, N, H+e+P)
        m_self = torch.cat([
            self.f_self_mis(self_in[:, :M].reshape(B * M, -1)).reshape(B, M, H),
            self.f_self(self_in[:, M:].reshape(B * (N - M), -1)).reshape(B, N - M, H),
        ], dim=1)
        m = m + active_f.unsqueeze(-1) * m_self
        count = count + active_f

        # Nodes that receive nothing keep m = 0, as in the original GKT.
        m = m / torch.where(count > 0, count, torch.ones_like(count)).unsqueeze(-1)

        m_tilde = self.erase_add(m.reshape(B * N, H))
        return self.gru_cell(m_tilde, h.reshape(B * N, H)).reshape(B, N, H)
    #end _step

    def forward(self, interaction, quiz_ids, profile):
        """interaction: (T, B, N) long, see _step. quiz_ids is unused; it is
        accepted so every xktsim model (see saint_plus.py) shares one
        call. profile: (T, B, P) float, constant over T (see prepare_data).
        Returns logits (T, B, N) where logits[t] is computed from the state
        after steps 0..t-1."""
        T, B, N = interaction.shape
        H = self.hidden_size
        node_idx = torch.arange(N, device=interaction.device)

        h = self.h_init.view(1, 1, H).expand(B, N, H).contiguous()

        c_embed_all = self.concept_embed.weight  # (N, e)
        x_embed_all = self.interaction_embed.weight.view(NUM_INTERACTIONS, N, -1)  # (3, N, e)
        f_embed_all = self.feedback_embed.weight  # (N, e)

        outputs = []
        for t in range(T):
            outputs.append(self._predict(h))
            if t < T - 1:
                h = self._step(interaction[t], profile[t], c_embed_all, x_embed_all, f_embed_all, h, node_idx)
            #end if
        #end for

        return torch.stack(outputs, dim=0)
    #end forward
#end GKTModel


def build_interactions(sphere_input, mis_input, asked):
    """sphere_input: (S, T, NUM_SPHERE, F) and mis_input (S, T, NUM_MIS, F')
    from generate_xktsim.build_inputs; asked: (S, T, NUM_SPHERE) from
    generate_xktsim.compute_asked.

    Returns (S, T, NUM_MIS + NUM_SPHERE) long: quizzed spheres are CORRECT or
    INCORRECT per `displayed`; otherwise spheres with an exposure are STUDIED,
    with quiz feedback FEEDBACK, and with both STUDIED_FEEDBACK.
    Misconceptions assessed at a quiz (per their `asked` feature) are likewise
    CORRECT or INCORRECT per `displayed`. Everything else is INACTIVE."""
    exposed = sphere_input[..., EXPOSURE_FEATURE] > 0
    feedback = sphere_input[..., FEEDBACK_FEATURE] > 0
    displayed = sphere_input[..., DISPLAYED_FEATURE] > 0
    asked = asked > 0

    sphere_inter = torch.full(asked.shape, INACTIVE, dtype=torch.long)
    sphere_inter[exposed] = STUDIED
    sphere_inter[feedback] = FEEDBACK
    sphere_inter[exposed & feedback] = STUDIED_FEEDBACK
    sphere_inter[asked & displayed] = CORRECT
    sphere_inter[asked & ~displayed] = INCORRECT

    mis_displayed = mis_input[..., MIS_DISPLAYED_FEATURE] > 0
    mis_asked = mis_input[..., MIS_ASKED_FEATURE] > 0

    mis_inter = torch.full(mis_displayed.shape, INACTIVE, dtype=torch.long)
    mis_inter[mis_asked & mis_displayed] = CORRECT
    mis_inter[mis_asked & ~mis_displayed] = INCORRECT

    return torch.cat([mis_inter, sphere_inter], dim=2)
#end build_interactions


def softmin_log_eligible(logits, mask, log_tau):
    """logits (T, B, N), mask (T, B, Q, A+1, N) float. Returns (T, B, Q, A+1)
    logsigmoid(n * m), where m = -tau * log(sum_k exp(-logit_k / tau)) is a
    soft minimum over each answer's concepts and n is their count. One
    unknown concept drags m down to about its logit, known concepts barely
    move it, and m never exceeds the hard min (equal logits give
    m = logit - tau * log(n)); scaling by n then favours larger answers when
    m > 0 (all known) and penalises them more when m < 0. tau -> 0 is the
    hard min of xktsim_answer.QuizAnswerScorer."""
    tau = log_tau.exp()
    neg = (-logits / tau).unsqueeze(2).unsqueeze(2).expand_as(mask)
    # Finite fill (not -inf) so the empty "I don't know" rows don't produce
    # NaN gradients through logsumexp; they're replaced by idk_bias anyway.
    neg = neg.masked_fill(mask == 0, -1e9)
    n = mask.sum(-1).clamp(min=1)
    m = -tau * torch.logsumexp(neg, dim=-1)
    return F.logsigmoid(n * m)
#end softmin_log_eligible


def answer_scores(logits, quiz_ids, answer_mask, model):
    """logits (T, B, N), quiz_ids (T, B), answer_mask (NUM_QUIZZES, Q, A+1, N)
    from generate_xktsim's quiz bank. Returns (T, B, Q, A+1) scores: for each
    real answer, log P(eligible) -- per model.answer_head, either the sum of
    its concepts' log-sigmoids (the log of the product of their
    probabilities) or softmin_log_eligible; the last ("I don't know") slot is
    model.idk_bias."""
    mask = answer_mask[quiz_ids.clamp(min=0)]  # (T, B, Q, A+1, N)
    if model.answer_head == "softmin":
        scores = softmin_log_eligible(logits, mask, model.log_tau)
    else:
        scores = torch.einsum('tbn,tbqan->tbqa', F.logsigmoid(logits), mask)
    #end if/else
    idk = model.idk_bias.expand_as(scores[..., -1:])
    return torch.cat([scores[..., :-1], idk], dim=-1)
#end answer_scores


def loss_func(scores, quiz_answers):
    """Cross-entropy of softmax(scores) against the picked answer index
    (-1 = no quiz)."""
    valid = quiz_answers != -1
    return F.cross_entropy(scores[valid], quiz_answers[valid])
#end loss_func


def base_loss_func(logits, calc_labels):
    """Masked BCE against calc_labels (-1 = unknown, 0.5 = seen, both
    skipped), matching xktsim_train.loss_func with its default unweighted
    setting."""
    mask = ((calc_labels != -1) & (calc_labels != 0.5)).float()
    targets = calc_labels.clamp(min=0.0)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    return (bce * mask).sum() / (mask.sum() + 1e-8)
#end base_loss_func


def confusion(pred, gold):
    return torch.stack([
        (pred & gold).sum(), (pred & ~gold).sum(),
        (~pred & gold).sum(), (~pred & ~gold).sum(),
    ]).double()
#end confusion


def metrics(counts):
    TP, FP, FN, TN = counts
    acc = (TP + TN) / (TP + FP + FN + TN)
    p = TN / (TN + FN)
    r = TN / (TN + FP)
    f1 = 2 * p * r / (p + r)
    return acc, p, r, f1
#end metrics


def to_device(batch, device):
    # Loader tensors are (B, T, ...); the model is time-major.
    return [t.transpose(0, 1).to(device, non_blocking=True) for t in batch]
#end to_device


def evaluate_in_batches(model, tensors, answer_mask, num_mis, batch_size, device, use_base_loss=False):
    """Answer loss and accuracy are against the picked quiz answers; base
    loss is against calc_labels. The returned total loss is the training
    objective: the answer loss, plus the base loss if use_base_loss. The
    other metrics are against the ground-truth labels, overall and per
    sphere/mis -- mirroring xktsim_train.train's reporting: (acc, P, R, F1)
    per subset."""
    model.eval()
    loss_sum = 0.0
    mask_sum = 0.0
    base_sum = 0.0
    base_mask_sum = 0.0
    answer_hits = 0.0
    counts = {k: torch.zeros(4, dtype=torch.double) for k in ("full", "sphere", "mis")}

    loader = DataLoader(
        TensorDataset(*tensors), batch_size=batch_size, shuffle=False,
        pin_memory=(device.type == "cuda"), num_workers=0)

    with torch.no_grad():
        for batch in loader:
            interaction, labels, quiz_ids, quiz_answers, calc_labels, profile = to_device(batch, device)
            logits = model(interaction, quiz_ids, profile)
            scores = answer_scores(logits, quiz_ids, answer_mask, model)

            base_mask = ((calc_labels != -1) & (calc_labels != 0.5)).float().sum().item()
            base_sum += base_loss_func(logits, calc_labels).item() * base_mask
            base_mask_sum += base_mask

            valid = quiz_answers != -1
            mask = valid.float().sum().item()
            loss_sum += loss_func(scores, quiz_answers).item() * mask
            mask_sum += mask
            answer_hits += (scores[valid].argmax(-1) == quiz_answers[valid]).sum().item()

            pred = logits > 0
            gold = labels > 0
            counts["full"] += confusion(pred, gold).cpu()
            counts["sphere"] += confusion(pred[..., num_mis:], gold[..., num_mis:]).cpu()
            counts["mis"] += confusion(pred[..., :num_mis], gold[..., :num_mis]).cpu()
        #end for
    #end with

    losses = {"answer": loss_sum / (mask_sum + 1e-8), "base": base_sum / (base_mask_sum + 1e-8)}
    total = losses["answer"] + (losses["base"] if use_base_loss else 0.0)
    results = {k: metrics(v) for k, v in counts.items()}
    return total, losses, answer_hits / (mask_sum + 1e-8), results
#end evaluate_in_batches


def print_metrics(prefix, loss, losses, answer_acc, results):
    print(f"{prefix} answer acc: {answer_acc:.4f}")
    for k, (acc, p, r, f1) in results.items():
        print(f"{prefix} {k} acc: {acc:.4f}, P: {p:.4f}, R: {r:.4f}, F1: {f1:.4f}")
    #end for
    print(f"{prefix} loss: {loss} (answer: {losses['answer']:.4f}, base: {losses['base']:.4f})", flush=True)
#end print_metrics


def train_one_epoch(model, loader, optimizer, answer_mask, device, use_base_loss=False):
    total_loss = 0
    for batch in loader:
        interaction, _, quiz_ids, quiz_answers, calc_labels, profile = to_device(batch, device)

        logits = model(interaction, quiz_ids, profile)
        loss = loss_func(answer_scores(logits, quiz_ids, answer_mask, model), quiz_answers)
        if use_base_loss:
            loss = loss + base_loss_func(logits, calc_labels)
        #end if
        # Training-only terms a model can add on top of the shared objective,
        # e.g. DKT+'s reconstruction and waviness regularizers (dkt_plus.py).
        # Not part of the validation loss, so every model early-stops on the
        # same objective.
        if hasattr(model, "regularization"):
            loss = loss + model.regularization(logits, interaction)
        #end if

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()

        total_loss += loss.item()
    #end for
    return total_loss / len(loader)
#end train_one_epoch


def train(model, train_tensors, valid_tensors, answer_mask, num_mis, config, device, patience=PATIENCE):
    """Early stopping on validation loss, returning the best epoch's
    state_dict -- same convention as assistments/gkt.train."""
    optimizer = optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["l2"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    use_base_loss = config["base_loss"]
    valid_loss, losses, answer_acc, results = evaluate_in_batches(
        model, valid_tensors, answer_mask, num_mis, config["eval_batch_size"], device, use_base_loss)
    scheduler.step(valid_loss)
    print("Initial values")
    print_metrics("Validation", valid_loss, losses, answer_acc, results)
    print("", flush=True)

    best_valid_loss = valid_loss
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    loader = DataLoader(
        TensorDataset(*train_tensors), batch_size=config["batch_size"], shuffle=True,
        pin_memory=(device.type == "cuda"), num_workers=0)

    for epoch in range(config["epochs"]):
        model.train()
        train_loss = train_one_epoch(model, loader, optimizer, answer_mask, device, use_base_loss)

        valid_loss, losses, answer_acc, results = evaluate_in_batches(
            model, valid_tensors, answer_mask, num_mis, config["eval_batch_size"], device, use_base_loss)
        scheduler.step(valid_loss)

        if (epoch + 1) % 10 == 0:
            print(f"Finished Epoch {epoch + 1}")
            print(f"Training loss (avg): {train_loss}")
            print_metrics("Validation", valid_loss, losses, answer_acc, results)
            print("", flush=True)
        #end if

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


load_pickle = cs.load_data_pickle


def prepare_data(args, device, build_input=build_interactions):
    """Loads generate_xktsim.py's output and splits it -- everything main()
    (and dkt_plus.py / saint_plus.py) need that doesn't depend on the model.
    Returns (num_mis, num_sphere, adjacency, answer_mask, train_tensors,
    valid_tensors, test_tensors); each split is (interaction, labels,
    quiz_ids, quiz_answers, calc_labels, profile), student-major. `interaction`
    is build_input(sphere_input, mis_input, asked) -- build_interactions by
    default, or a model's own encoding (e.g. dkt_plus.build_inputs).
    `profile` is (S, T, PROFILE_SIZE) float, the student profile repeated
    over time so to_device can transpose it like the rest; with
    args.no_profile it is (S, T, 0) and the models ignore it."""
    num_mis, num_sphere, adjacency = load_concept_space()

    sphere_input = load_pickle("sphere" + FILE_EXTEND + ".pkl")
    mis_input = load_pickle("mis" + FILE_EXTEND + ".pkl")
    asked = load_pickle("asked" + FILE_EXTEND + ".pkl")
    labels = load_pickle("labels" + FILE_EXTEND + ".pkl").float()
    quiz_ids = load_pickle("quiz_ids" + FILE_EXTEND + ".pkl")
    quiz_answers = load_pickle("quiz_answers" + FILE_EXTEND + ".pkl")
    calc_labels = load_pickle("calc_labels" + FILE_EXTEND + ".pkl").float()
    answer_mask = load_pickle("quiz_answer_mask.pkl").float().to(device)

    # Drop the negative labels generate_xktsim.compute_calc_labels gives
    # spheres -- and misconceptions of spheres -- never exposed before t
    # (no_exp), unless incompatibility also rules the concept out. The saved
    # no_exp is sphere-then-mis (each mis column is its sphere's no_exp), so
    # reorder it to calc_labels' mis-then-sphere.
    no_exp = load_pickle("no_exp" + FILE_EXTEND + ".pkl")
    no_exp = torch.cat([no_exp[..., num_sphere:], no_exp[..., :num_sphere]], dim=-1)
    incompat = load_pickle("incompat" + FILE_EXTEND + ".pkl")
    unseen = (no_exp > 0) & (incompat == 0) & (calc_labels == 0)
    calc_labels = calc_labels.masked_fill(unseen, -1)

    interaction = build_input(sphere_input, mis_input, asked)
    profile_size = 0 if args.no_profile else PROFILE_SIZE
    profile = sphere_input[:, :, 0, :profile_size].float()

    # generate_xktsim.main already shuffles students, so contiguous splits
    # are random.
    S = interaction.shape[0]
    n_train = int(args.train_frac * S)
    n_valid = int(args.valid_frac * S)
    splits = [slice(0, n_train), slice(n_train, n_train + n_valid), slice(n_train + n_valid, S)]
    train_tensors, valid_tensors, test_tensors = (
        (interaction[s], labels[s], quiz_ids[s], quiz_answers[s], calc_labels[s], profile[s]) for s in splits)
    print(f"{n_train} train / {n_valid} valid / {S - n_train - n_valid} test students", flush=True)

    return num_mis, num_sphere, adjacency, answer_mask, train_tensors, valid_tensors, test_tensors
#end prepare_data


def profile_model_path(model_path, no_profile):
    """model_path, or under --no-profile its _no_profile variant (the same
    naming as xktsim_train.py's and xktsim_answer_train.py's), so the two
    versions don't overwrite each other."""
    return model_path.replace(".pt", "_no_profile.pt") if no_profile else model_path
#end profile_model_path


def fit_and_test(model, data, args, device, model_path):
    """Trains with early stopping, reports test metrics for the best epoch
    and saves its state_dict to --model-path if given, else to model_path
    (its _no_profile variant under --no-profile, see profile_model_path).
    data is prepare_data's output."""
    num_mis, _, _, answer_mask, train_tensors, valid_tensors, test_tensors = data

    config = {
        "epochs": args.epochs, "lr": args.lr, "l2": args.l2,
        "batch_size": args.batch_size, "eval_batch_size": args.eval_batch_size,
        "base_loss": args.base_loss,
    }
    state_dict = train(model, train_tensors, valid_tensors, answer_mask, num_mis, config, device, patience=args.patience)

    model.load_state_dict(state_dict)
    test_loss, losses, answer_acc, results = evaluate_in_batches(
        model, test_tensors, answer_mask, num_mis, config["eval_batch_size"], device, args.base_loss)
    print_metrics("Test", test_loss, losses, answer_acc, results)

    model_path = args.model_path or profile_model_path(model_path, args.no_profile)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    torch.save(state_dict, model_path)
#end fit_and_test


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = prepare_data(args, device)
    num_mis, num_sphere, adjacency, _, train_tensors = data[:5]

    model = GKTModel(
        num_mis + num_sphere, num_mis, adjacency, args.embed_size, args.hidden_size, args.mlp_hidden_size,
        args.dropout, use_compile=args.compile, answer_head=args.answer_head,
        profile_size=train_tensors[-1].shape[-1], log_tau=args.tau).to(device)

    fit_and_test(model, data, args, device, MODEL_PATH)
#end main


def add_shared_args(parser, model_path):
    """Data-split, training and answer-head flags shared with dkt_plus.py
    and saint_plus.py, so all three train on the same objective. model_path
    is the calling script's default save path, shown in --model-path's help."""
    parser.add_argument(
        "--model-path", default=None,
        help=f"Path to save the trained model's state_dict to. Default: {model_path} "
             f"({profile_model_path(model_path, True)} under --no-profile).",
    )
    parser.add_argument("--train-frac", type=float, default=TRAIN_FRAC)
    parser.add_argument("--valid-frac", type=float, default=VALID_FRAC)
    parser.add_argument("--eval-batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--l2", type=float, default=0.00)
    parser.add_argument("--answer-head", choices=["product", "softmin"], default="product",
                        help="How a real answer's concepts combine into its score. Default: %(default)s")
    parser.add_argument("--tau", type=float, default=LOG_TAU, help=TAU_HELP)
    parser.add_argument("--base-loss", action="store_true",
                        help="Also train on (and early-stop on) the masked BCE against calc_labels, "
                             "added to the answer loss.")
    parser.add_argument("--no-profile", action="store_true",
                        help="Don't feed the student profile (rol, cre_om) to the model's MLPs. "
                             "Saves with a _no_profile suffix.")
    cs.add_cs1c_arg(parser)
#end add_shared_args


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a GKTModel (Graph-based Knowledge Tracing) on generate_xktsim.py's synthetic data.")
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
