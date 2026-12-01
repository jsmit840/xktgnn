import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

from .junyi_model import HIDDEN_SHAPE

# Junyi's quiz setup is much simpler than CS1's (xktsim_answer.py):
# at most one question per timestep, and only two possible answers per
# question -- there is no analogue of QUESTIONS_PER_QUIZ/ANSWERS_PER_QUESTION.
#
# Slot 0 = incorrect answer (matches no topic -- the "I don't know" analogue
#          from xktsim_answer.py).
# Slot 1 = correct answer (matches the same topic as the question).
# This ordering mirrors the task's own convention for labels_correct: "0
# (incorrect) or answer 1 (correct)".
#
# INCORRECT_SLOT's score is hardcoded to 0 rather than computed (see
# AnswerScorerGNN/AnswerScorerDeepSet below) -- it has no incoming topic
# edges in build_answer_graph, so a learned embedding for it could only ever
# reach a single value shared by every (t, b) instance in the whole dataset
# regardless of scorer depth/width; fixing it at 0 makes that explicit
# instead of spending a parameter to relearn a constant. With the negative
# slot pinned at 0, junyi_answer_train.answer_cross_entropy_loss's two-class
# softmax cross-entropy reduces exactly to binary cross-entropy on the
# correct slot's score as a logit for "did the student answer correctly" --
# so this is still a plain BCE classifier on the queried topic's estimated
# mastery, just phrased as a two-slot softmax with one side fixed.
ANSWER_SLOTS = 2
INCORRECT_SLOT = 0
CORRECT_SLOT = 1

# Default soft-min temperature of AnswerScorerSoftmin, as log tau (0: tau = 1).
LOG_TAU = 0.0
TAU_HELP = ("--scorer-type softmin only: log tau, the fixed (untrained) soft-min temperature, "
            "tau = exp(TAU); tau -> 0 approaches the hard min. Saved in the checkpoint's log_tau, "
            "so junyi_test.py reads it from there. Default: %(default)s (tau = 1)")


def batch_edge_index(edge_index, B, stride):
    """Repeat edge_index for a batch of B identical graphs, offsetting node
    indices by `stride` per instance. `stride` is the *total* node count of
    one instance's slice of the flattened node tensor (topics + answer
    slots), not just the node count edge_index itself ranges over -- so that
    the returned indices line up with AnswerScorerGNN/AnswerScorerDeepSet's
    forward's (T*B*total_nodes, ...) flattening."""
    E = edge_index.shape[1]
    offsets = torch.arange(B, device=edge_index.device) * stride  # (B,)
    batched = edge_index.unsqueeze(2) + offsets.view(1, 1, B)  # (2, E, B)
    return batched.permute(0, 2, 1).reshape(2, B * E)  # (2, B*E)
#end batch_edge_index


def build_answer_graph(edge_index, question_topic, N):
    """Build the batched graph AnswerScorerGNN/AnswerScorerDeepSet's forward
    expects: N topic nodes plus a single correct-answer node, per (t, b)
    instance in `question_topic` (flattened in the same row-major T*B order
    those scorers use). Per instance, node indices [0, N) are topics
    (matching edge_index/concept_logits' last axis); index N is the
    correct-answer node.

    There is no node for INCORRECT_SLOT at all: its score is a hardcoded 0
    (see AnswerScorerGNN), not something the graph needs to compute.

    edge_index: (2, E) topic-topic prerequisite graph -- GCNConv has no
    notion of relation type, so this must already be untyped, unlike the
    RGCN edge_index/edge_type pair used by the frozen base model.
    question_topic: (T, B) long, values in [-1, N) -- topic index of the
    single question asked at that (t, b) step, or -1 if none. Steps with -1
    get no answer edge (their correct-answer node ends up isolated);
    harmless since QuizRankingWrapper's `valid` mask excludes those steps
    from the loss.

    The correct-answer node gets a single edge from the question's topic
    node (mirroring how a real answer's concepts are wired in
    xktsim_answer.py's build_answer_graph).

    Returns edge_index of shape (2, E'), covering T*B instances of N + 1
    nodes each.
    """
    T, B = question_topic.shape
    num_instances = T * B
    per_instance = N + 1

    concept_edges = batch_edge_index(edge_index, num_instances, per_instance)

    flat_topic = question_topic.reshape(-1)
    valid = flat_topic != -1
    instance_idx = valid.nonzero(as_tuple=True)[0]

    base = instance_idx * per_instance
    srcs = base + flat_topic[instance_idx]
    dsts = base + N  # the correct-answer node

    if srcs.numel() > 0:
        answer_edges = torch.stack([srcs, dsts], dim=0).to(edge_index.device)
    else:
        answer_edges = torch.empty(2, 0, dtype=torch.long, device=edge_index.device)
    #end if/else

    return torch.cat([concept_edges, answer_edges], dim=1)
#end build_answer_graph


class AnswerScorerGNN(nn.Module):
    """Two-layer GCN scorer: N topic nodes + a single correct-answer node
    per instance, batched over (T, B). A specialisation of xktsim_answer.py's
    GCNScorer to Junyi's single-question-per-timestep, two-answer-slot setup
    (see ANSWER_SLOTS / build_answer_graph above).

    INCORRECT_SLOT is not represented in the graph at all -- its score is
    hardcoded to 0 (see forward) rather than computed, since it has no
    incoming topic edges and a learned embedding for it could only ever
    reach a single dataset-wide constant regardless of scorer depth/width
    (see ANSWER_SLOTS's module-level comment). Only CORRECT_SLOT's node is
    built and run through the GCN layers.
    """

    def __init__(self, hidden_shape):
        super().__init__()
        self.hidden_shape = hidden_shape
        # Parallel skip connection lifting the raw scalar logit to hidden_shape,
        # since conv1 (in_channels=1) can't be added directly to its own output.
        self.skip_proj = nn.Linear(1, hidden_shape)
        self.conv1 = GCNConv(1, hidden_shape)
        self.conv2 = GCNConv(hidden_shape, hidden_shape)
        self.scorer = nn.Linear(hidden_shape, 1)
    #end __init__

    def forward(self, x, edge_index):
        """
        x: (T, B, N) -- QuizRankingWrapper's learned projection of the frozen
        base model's pre-MLP per-topic hidden state (see concept_proj)
        edge_index: (2, E) -- pre-batched graph from `build_answer_graph`,
        covering all T*B instances of N + 1 nodes each (topics + the single
        correct-answer node).
        """
        T, B, N = x.shape
        total_nodes = N + 1

        correct_slot_input = torch.zeros(T, B, 1, device=x.device, dtype=x.dtype)
        x = torch.cat([x, correct_slot_input], dim=-1)
        x_flat = x.reshape(T * B * total_nodes, 1)

        z_1 = torch.relu(self.conv1(x_flat, edge_index))
        h = self.skip_proj(x_flat) + z_1
        z_2 = torch.relu(self.conv2(h, edge_index))
        h = h + z_2

        h = h.reshape(T, B, total_nodes, self.hidden_shape)
        correct_node = h[:, :, -1, :]  # (T, B, H)
        correct_score = self.scorer(correct_node).squeeze(-1)  # (T, B)

        incorrect_score = torch.zeros_like(correct_score)
        scores = [None, None]
        scores[INCORRECT_SLOT] = incorrect_score
        scores[CORRECT_SLOT] = correct_score
        return torch.stack(scores, dim=-1)  # (T, B, ANSWER_SLOTS)
    #end forward
#end AnswerScorerGNN


class DeepSetLayer(nn.Module):
    """One layer of the "Deep Set" graph update used by AnswerScorerDeepSet.

    For a vertex v with hidden state h_v^{(l-1)} and N(v) the set of
    vertices with an edge INTO v:
        z_v^{(l)} = W_0^{(l)} h_v^{(l-1)} + sum_{u in N(v)} W_n^{(l)} h_u^{(l-1)} + b^{(l)}

    Unlike GCNConv, there are no self-loops and no degree normalization --
    the neighbor term is a raw sum over N(v), i.e. the permutation-invariant
    pooling operation Deep Sets is named for.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.self_proj = nn.Linear(in_channels, out_channels, bias=False)
        self.neighbor_proj = nn.Linear(in_channels, out_channels, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_channels))
    #end __init__

    def forward(self, h, edge_index):
        """
        h: (num_nodes, in_channels)
        edge_index: (2, E) -- edge_index[0] are sources, edge_index[1] are
        destinations, i.e. an edge (a, b) means R(a, b), so b's neighbor set
        N(b) includes a.
        """
        src, dst = edge_index[0], edge_index[1]
        messages = self.neighbor_proj(h[src])  # (E, out_channels)
        agg = torch.zeros(h.shape[0], messages.shape[-1], device=h.device, dtype=h.dtype)
        agg.index_add_(0, dst, messages)
        return self.self_proj(h) + agg + self.bias
    #end forward
#end DeepSetLayer


class AnswerScorerDeepSet(nn.Module):
    """Two-layer "Deep Set" scorer (see DeepSetLayer): N topic nodes + a
    single correct-answer node per instance, batched over (T, B). Same node
    layout and extraction convention as AnswerScorerGNN, but each layer
    aggregates neighbors via a plain sum of a separately-learned neighbor
    projection, rather than GCNConv's degree-normalized, self-loop
    aggregation.

    Like AnswerScorerGNN, INCORRECT_SLOT is not represented in the graph at
    all -- its score is hardcoded to 0 (see forward) instead of computed.
    """

    def __init__(self, hidden_shape):
        super().__init__()
        self.hidden_shape = hidden_shape
        self.layer1 = DeepSetLayer(1, hidden_shape)
        # self.layer2 = DeepSetLayer(hidden_shape, hidden_shape)
        self.scorer = nn.Linear(hidden_shape, 1)
    #end __init__

    def forward(self, x, edge_index):
        """
        x: (T, B, N) -- QuizRankingWrapper's learned projection of the frozen
        base model's pre-MLP per-topic hidden state (see concept_proj)
        edge_index: (2, E) -- pre-batched graph from `build_answer_graph`,
        covering all T*B instances of N + 1 nodes each (topics + the single
        correct-answer node).
        """
        T, B, N = x.shape
        total_nodes = N + 1

        correct_slot_input = torch.zeros(T, B, 1, device=x.device, dtype=x.dtype)
        x = torch.cat([x, correct_slot_input], dim=-1)
        x_flat = x.reshape(T * B * total_nodes, 1)

        h = torch.tanh(self.layer1(x_flat, edge_index))
        # h = torch.relu(self.layer2(h, edge_index))

        h = h.reshape(T, B, total_nodes, self.hidden_shape)
        correct_node = h[:, :, -1, :]  # (T, B, H)
        correct_score = self.scorer(correct_node).squeeze(-1)  # (T, B)

        incorrect_score = torch.zeros_like(correct_score)
        scores = [None, None]
        scores[INCORRECT_SLOT] = incorrect_score
        scores[CORRECT_SLOT] = correct_score
        return torch.stack(scores, dim=-1)  # (T, B, ANSWER_SLOTS)
    #end forward
#end AnswerScorerDeepSet


class AnswerScorerCopy(nn.Module):
    """Zero-parameter scorer: the correct-answer score is just the queried
    topic's own sphere logit, copied straight out of `x` via the adjacency
    built by build_answer_graph -- no aggregation, no learned weights. This
    is Junyi's analogue of xktsim_answer.py's QuizAnswerScorer: a
    closed-form "copy the matching sphere logit" baseline, contrasted with
    AnswerScorerGNN/AnswerScorerDeepSet's learned aggregation over the same
    graph.

    Like AnswerScorerGNN/AnswerScorerDeepSet, INCORRECT_SLOT is not derived
    from the graph at all -- its score is hardcoded to 0 (see forward).
    """

    def __init__(self):
        super().__init__()
    #end __init__

    def forward(self, x, edge_index):
        """
        x: (T, B, N) -- sphere/topic logits.
        edge_index: (2, E) -- pre-batched graph from `build_answer_graph`,
        covering all T*B instances of N + 1 nodes each (topics + the single
        correct-answer node). Each valid instance's correct-answer node
        (the last node, index N, within that instance) has exactly one
        incoming edge, from its question's topic node; instances whose
        question_topic was -1 have no such edge, and keep the 0 default
        below (harmless -- QuizRankingWrapper's `valid` mask excludes them).
        """
        T, B, N = x.shape
        total_nodes = N + 1
        num_instances = T * B
        # Unlike AnswerScorerGNN/AnswerScorerDeepSet, there's no need to pad
        # x with a placeholder input for the correct-answer node itself (we
        # only ever read from topic nodes) -- so x_flat stays sized for N
        # topics per instance, not total_nodes.
        x_flat = x.reshape(num_instances * N)

        src, dst = edge_index[0], edge_index[1]
        is_answer_edge = (dst % total_nodes) == N
        answer_src = src[is_answer_edge]
        answer_instance = dst[is_answer_edge] // total_nodes
        # answer_src = answer_instance * total_nodes + topic_local (see
        # build_answer_graph); recover topic_local via % total_nodes, since
        # it's always < N < total_nodes.
        topic_local = answer_src % total_nodes

        correct_score = torch.zeros(num_instances, device=x.device, dtype=x.dtype)
        correct_score[answer_instance] = x_flat[answer_instance * N + topic_local]
        correct_score = correct_score.reshape(T, B)

        incorrect_score = torch.zeros_like(correct_score)
        scores = [None, None]
        scores[INCORRECT_SLOT] = incorrect_score
        scores[CORRECT_SLOT] = correct_score
        return torch.stack(scores, dim=-1)  # (T, B, ANSWER_SLOTS)
    #end forward
#end AnswerScorerCopy


def decode_question_topic(edge_index, num_instances, N):
    """Inverse of build_answer_graph's answer edges: (num_instances,) long,
    the topic feeding each instance's correct-answer node, or -1 where the
    instance has no answer edge (question_topic was -1). Same decoding as
    AnswerScorerCopy.forward."""
    total_nodes = N + 1
    src, dst = edge_index[0], edge_index[1]
    is_answer_edge = (dst % total_nodes) == N
    answer_instance = dst[is_answer_edge] // total_nodes
    topic = torch.full((num_instances,), -1, dtype=torch.long, device=edge_index.device)
    topic[answer_instance] = src[is_answer_edge] % total_nodes
    return topic
#end decode_question_topic


class AnswerScorerSoftmin(nn.Module):
    """Adapted from xktsim_answer.SoftminScorer (--scorer-type softmin).
    The correct slot's BCE logit is n * m + bias, where
    m = -tau * log(sum_k exp(-logit_k / tau)) is a soft minimum of the
    answer's concepts' sphere logits, n is their count, and bias is
    learned. tau = exp(log_tau) is fixed (junyi_answer_train.py's --tau; a
    buffer rather than a parameter); tau -> 0 would be a hard min.

    SoftminScorer instead scores logsigmoid(n * m), a log-probability, and
    compares it to an "I don't know" bias under BPR. Fed to BCE, which
    applies its own sigmoid, that form caps P(correct) at
    1 / (1 + exp(idk_bias)) and saturates (zero gradient) once n * m is
    large, so here n * m is used as the logit directly:
    P(correct) = sigmoid(n * m + bias). INCORRECT_SLOT is pinned at 0, as
    junyi_answer_train.answer_cross_entropy_loss expects.

    The concepts are the queried topic alone, or with prereq_closure
    (--propagate) the queried topic plus every topic it (transitively)
    requires -- prereq_closure[s] in junyi_train.prerequisite_closure's
    convention. The closure is a non-persistent buffer, so the state_dict is
    just log_tau/bias either way.
    """

    def __init__(self, prereq_closure=None, log_tau=LOG_TAU):
        super().__init__()
        # Fixed temperature: a persistent buffer, so it keeps the log_tau
        # state_dict key SoftminScorer's learned parameter had.
        self.register_buffer("log_tau", torch.full((1,), float(log_tau)))
        self.bias = nn.Parameter(torch.zeros(1))
        self.register_buffer(
            "prereq_closure", None if prereq_closure is None else prereq_closure.bool(),
            persistent=False)
    #end __init__

    def forward(self, x, edge_index):
        """x: (T, B, N) sphere logits; edge_index: build_answer_graph's
        output. Returns (T, B, ANSWER_SLOTS)."""
        T, B, N = x.shape
        topic = decode_question_topic(edge_index, T * B, N)
        valid = topic != -1
        safe = topic.clamp(min=0)

        mask = F.one_hot(safe, N).bool()  # (T*B, N)
        if self.prereq_closure is not None:
            mask = mask | self.prereq_closure[safe]
        #end if

        tau = self.log_tau.exp()
        neg = (-x.reshape(T * B, N) / tau).masked_fill(~mask, -1e9)
        n = mask.sum(-1).to(x.dtype)
        m = -tau * torch.logsumexp(neg, dim=-1)
        correct_score = n * m + self.bias
        correct_score = torch.where(valid, correct_score, torch.zeros_like(correct_score)).reshape(T, B)

        scores = [None, None]
        scores[INCORRECT_SLOT] = torch.zeros_like(correct_score)
        scores[CORRECT_SLOT] = correct_score
        return torch.stack(scores, dim=-1)  # (T, B, ANSWER_SLOTS)
    #end forward
#end AnswerScorerSoftmin


SCORER_TYPES = ["gnn", "deepset", "copy", "softmin"]


class QuizRankingWrapper(nn.Module):
    """Wraps a pretrained xKTGNNModel (junyi_model.py) with a GNN
    answer-scoring head. By default (freeze_base=True) the entire base
    model's parameters are frozen on construction -- only the scorer's
    weights are trained. Passing freeze_base=False leaves just the base
    model's MLP prediction head (xKTGNNModel.mlp_parameters(): sl1,
    slayernorm, sout) trainable, for joint fine-tuning of that head
    alongside the scorer (see junyi_answer_train.py's --train-base); the
    GRU+RGCN+attention trunk stays frozen. Passing full_train=True (implies
    freeze_base=False) instead unfreezes the *entire* base model, trunk
    included, for full joint fine-tuning (see junyi_answer_train.py's
    --full-train).

    concept_proj is a learned nn.Linear(2 * HIDDEN_SHAPE, 1) that projects
    the base model's pre-MLP per-topic hidden state (xKTGNNModel.hidden_states,
    the attention-augmented RGCN state that the frozen/fine-tuned MLP head
    would otherwise collapse to a scalar mastery logit) down to the scalar
    per-topic input the scorer expects. It is always trained regardless of
    freeze_base/full_train, like the scorer itself -- unlike concept_logits
    (the base model's own scalar MLP output, still computed for
    junyi_answer_train.py's --train-base/--full-train mastery loss), it isn't
    bottlenecked by whatever the base model's MLP head already collapsed the
    topic embedding to.
    """

    def __init__(self, base_model, hidden_shape, scorer_type="gnn", freeze_base=True, full_train=False, local=False, prereq_closure=None,
                 log_tau=LOG_TAU):
        super().__init__()
        self.base_model = base_model
        # Pass-through for the base model's --local behavior (see
        # xKTGNNModel/xKTGNNWithConcepts in junyi_model.py): only spheres
        # exposed at a timestep and their graph neighbors are updated by the
        # GNN that step, so callers can set this here rather than needing to
        # have constructed base_model with local=True themselves.
        self.base_model.local = local
        self.freeze_base = freeze_base
        self.full_train = full_train and not freeze_base
        for p in self.base_model.parameters():
            p.requires_grad_(False)
        #end for
        if not freeze_base:
            if self.full_train:
                for p in self.base_model.parameters():
                    p.requires_grad_(True)
                #end for
            else:
                for p in self.base_model.mlp_parameters():
                    p.requires_grad_(True)
                #end for
            #end if/else
        #end if
        self.base_model.eval()

        if scorer_type == "gnn":
            self.scorer = AnswerScorerGNN(hidden_shape)
        elif scorer_type == "deepset":
            self.scorer = AnswerScorerDeepSet(hidden_shape)
        elif scorer_type == "copy":
            self.scorer = AnswerScorerCopy()
        elif scorer_type == "softmin":
            # prereq_closure (--propagate): soft-min over the queried topic's
            # transitive prerequisites too -- see AnswerScorerSoftmin.
            self.scorer = AnswerScorerSoftmin(prereq_closure, log_tau)
        else:
            raise ValueError(f"Unknown scorer_type: {scorer_type}")
        #end if/elif/else
        if prereq_closure is not None and scorer_type != "softmin":
            raise ValueError("prereq_closure (--propagate) is only supported with scorer_type='softmin'")
        #end if
    #end __init__

    def train(self, mode=True):
        # Keep the base model in eval() regardless of the wrapper's mode, so
        # its dropout/etc. stay off while training the scorer -- except for
        # whichever of its submodules are unfrozen, which follow the
        # wrapper's mode like any other trained submodule: just the MLP head
        # (mlp_modules) under --train-base, or the entire base model under
        # full_train.
        super().train(mode)
        if self.full_train:
            self.base_model.train(mode)
        else:
            self.base_model.eval()
            if not self.freeze_base:
                for m in self.base_model.mlp_modules():
                    m.train(mode)
                #end for
            #end if
        #end if/else
        return self
    #end train

    def forward(self, spheres, edge_index, edge_type, answer_edge_index, question_topic):
        # The GRU+RGCN+attention trunk producing concept_hidden only needs a
        # backward graph under full_train (the only mode that ever unfreezes
        # it -- see __init__); otherwise it stays under no_grad even if the
        # MLP head above it is being trained (--train-base).
        if self.full_train:
            concept_hidden = self.base_model.hidden_states(spheres, edge_index, edge_type)
        else:
            with torch.no_grad():
                concept_hidden = self.base_model.hidden_states(spheres, edge_index, edge_type)
            #end with
        #end if/else

        if self.freeze_base:
            with torch.no_grad():
                concept_logits = self.base_model.logits_from_hidden(concept_hidden)
            #end with
        else:
            concept_logits = self.base_model.logits_from_hidden(concept_hidden)
        #end if/else

        answer_scores = self.scorer(concept_logits, answer_edge_index)
        valid = question_topic != -1
        return concept_logits, answer_scores, valid
    #end forward
#end QuizRankingWrapper
