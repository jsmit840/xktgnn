import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

from .xktsim_model import GRUModel, GRUHMMModel, TransformerModel, TransformerHMMModel
from .concept_space import QUESTIONS_PER_QUIZ  # 2 under --cs1c, else 10

# Must match the constant of the same name in generate_xktsim.py.
ANSWERS_PER_QUESTION = 4
ANSWER_SLOTS_PER_QUESTION = ANSWERS_PER_QUESTION + 1  # + "I don't know"
ANSWERS_PER_QUIZ = QUESTIONS_PER_QUIZ * ANSWER_SLOTS_PER_QUESTION

# Initial ProductScorer "I don't know" score, in log-probability units.
IDK_BIAS_INIT = -10.0


def _base_model_forward(base_model, mis, spheres, edge_index, edge_type):
    """Same dispatch as xktsim_train.model_forward: GRU/Transformer branches
    take no graph, RGCN-based branches need edge_index/edge_type."""
    if isinstance(base_model, (GRUModel, GRUHMMModel, TransformerModel, TransformerHMMModel)):
        return base_model(mis, spheres)
    return base_model(mis, spheres, edge_index, edge_type)


def _maybe_freeze(base_model, freeze):
    """Freeze base_model's parameters and put it in eval() if `freeze`."""
    if freeze:
        for p in base_model.parameters():
            p.requires_grad_(False)
        base_model.eval()


def _answer_bank(scorer, answer_mask):
    """(answer_mask, is_idk) a scorer scores: its own buffers, or answer_mask
    (a quiz bank of the same layout) cast to the buffer's dtype."""
    if answer_mask is None:
        return scorer.answer_mask, scorer.is_idk
    return answer_mask.to(scorer.answer_mask.dtype), ~answer_mask.bool().any(dim=-1)


class QuizAnswerScorer(nn.Module):
    """Non-trainable head: per-concept logits from a frozen sequence model ->
    per-answer 0/1 scores, implementing generate_xktsim.py's
    compute_quiz_eligibility + simulate_quiz_answers exactly, under the
    assumption that `concept_logits >= 0` is an accurate stand-in for the
    "displayed" (known) ground truth those functions use.

    A real answer scores 1 iff every concept it's tied to is known (mirrors
    compute_quiz_eligibility's `uncovered == 0`), else 0. "I don't know"
    scores 1 iff none of the real answers are eligible (mirrors
    simulate_quiz_answers's `any_eligible` fallback), else 0. There's no
    learnable parameter: given an accurate knowledge state this reproduces the
    simulator's answer-generation rule exactly rather than approximating or
    training toward it. When multiple real answers are simultaneously
    eligible, simulate_quiz_answers picks the one with the most spheres (at
    random among equally large ones); this head ignores that preference, so
    every eligible answer scores 1 (a tie).
    """

    def __init__(self, quiz_answer_mask):
        super().__init__()
        # (NUM_QUIZZES, QUESTIONS_PER_QUIZ, ANSWERS_PER_QUESTION + 1, N)
        mask = quiz_answer_mask.bool()
        self.register_buffer("answer_mask", mask)
        self.register_buffer("is_idk", ~mask.any(dim=-1))  # (NUM_QUIZZES, QUESTIONS_PER_QUIZ, ANSWERS_PER_QUESTION + 1)

    def forward(self, concept_logits, quiz_ids, answer_mask = None):
        """
        concept_logits: (T, B, N) -- frozen base model output
        quiz_ids: (T, B) long, values in [-1, NUM_QUIZZES)
        answer_mask: optional quiz bank of quiz_answer_mask's layout to score
            instead of the one given at construction

        Returns:
            answer_scores: (T, B, QUESTIONS_PER_QUIZ, ANSWERS_PER_QUESTION + 1)
            valid: (T, B) bool -- True where a quiz actually occurred
        """
        valid = quiz_ids != -1
        safe_ids = quiz_ids.clamp(min=0)

        bank, bank_idk = _answer_bank(self, answer_mask)
        mask = bank[safe_ids]           # (T, B, Q, A+1, N) bool
        is_idk = bank_idk[safe_ids]     # (T, B, Q, A+1) bool

        expanded_logits = concept_logits.unsqueeze(2).unsqueeze(2).expand(*mask.shape)
        # Masked-out concepts are set to +inf so they can never be the
        # minimum; IDK's mask is all-False, so its "worst concept" is +inf
        # (eligible trivially, harmlessly -- overridden by no_real_eligible below).
        masked_logits = expanded_logits.masked_fill(~mask, float('inf'))
        worst_concept, _ = masked_logits.min(dim = -1)  # (T, B, Q, A+1)

        # Same eligibility rule as generate_xktsim.compute_quiz_eligibility's
        # `uncovered == 0`: an answer is eligible only if every concept it
        # touches has a non-negative (known) logit.
        eligible = worst_concept >= 0  # (T, B, Q, A+1) bool

        # Same fallback rule as generate_xktsim.simulate_quiz_answers's
        # `any_eligible`: "I don't know" is the answer iff no real answer
        # (i.e. excluding IDK's own trivially-eligible slot) is eligible.
        real_eligible = eligible & ~is_idk
        no_real_eligible = ~real_eligible.any(dim = -1, keepdim = True)  # (T, B, Q, 1)

        answer_scores = torch.where(is_idk, no_real_eligible.expand_as(eligible), eligible).float()

        return answer_scores, valid


class ProductScorer(nn.Module):
    """Soft version of QuizAnswerScorer, matching gkt.answer_scores: a real
    answer scores log P(eligible), the sum of its concepts' log-sigmoids
    (i.e. the log of the product of their probabilities). "I don't know"
    scores a learned bias, its only parameter. As the concept logits go to
    +-inf, exp(score) for a real answer becomes QuizAnswerScorer's 0/1.
    """

    def __init__(self, quiz_answer_mask):
        super().__init__()
        # (NUM_QUIZZES, QUESTIONS_PER_QUIZ, ANSWERS_PER_QUESTION + 1, N)
        mask = quiz_answer_mask.float()
        self.register_buffer("answer_mask", mask)
        self.register_buffer("is_idk", ~mask.bool().any(dim=-1))  # (NUM_QUIZZES, QUESTIONS_PER_QUIZ, ANSWERS_PER_QUESTION + 1)
        # Start "I don't know" below typical real-answer scores (which are
        # always < 0); at 0 it would outscore every real answer.
        self.idk_bias = nn.Parameter(torch.full((1,), 0.0))

    def forward(self, concept_logits, quiz_ids, answer_mask = None):
        """Same inputs and outputs as QuizAnswerScorer.forward."""
        valid = quiz_ids != -1
        safe_ids = quiz_ids.clamp(min=0)

        bank, bank_idk = _answer_bank(self, answer_mask)
        mask = bank[safe_ids]          # (T, B, Q, A+1, N)
        is_idk = bank_idk[safe_ids]    # (T, B, Q, A+1) bool

        log_eligible = self.log_eligible(concept_logits, mask)
        answer_scores = torch.where(is_idk, self.idk_bias.expand_as(log_eligible), log_eligible)

        return answer_scores, valid

    def log_eligible(self, concept_logits, mask):
        """(T, B, N) logits, (T, B, Q, A+1, N) float mask -> (T, B, Q, A+1)
        log of the product of each answer's concept probabilities."""
        return torch.einsum('tbn,tbqan->tbqa', F.logsigmoid(concept_logits), mask)


class SoftminScorer(ProductScorer):
    """ProductScorer, but a real answer scores logsigmoid(n * m) where
    m = -tau * log(sum_k exp(-logit_k / tau)) is a soft minimum of its
    concept logits and n is its concept count (same as
    gkt.softmin_log_eligible). One unknown concept drags m down to about its
    logit, known concepts barely move it, and m never exceeds the hard min
    (equal logits give m = logit - tau * log(n)); scaling by n then favours
    larger answers when m > 0 (all known) and penalises them more when m < 0.
    tau = exp(log_tau) is fixed (xktsim_answer_train.py's --tau), not
    learned; tau -> 0 is QuizAnswerScorer's hard min.
    """

    def __init__(self, quiz_answer_mask, log_tau = 0.0):
        super().__init__(quiz_answer_mask)
        # A buffer, not a parameter: saved in the state_dict under the same
        # log_tau key the learned temperature had, but never trained.
        self.register_buffer("log_tau", torch.full((1,), float(log_tau)))

    def log_eligible(self, concept_logits, mask):
        tau = self.log_tau.exp()
        neg = (-concept_logits / tau).unsqueeze(2).unsqueeze(2).expand_as(mask)
        # Finite fill (not -inf) so the empty "I don't know" rows don't produce
        # NaN gradients through logsumexp; they're replaced by idk_bias anyway.
        neg = neg.masked_fill(mask == 0, -1e9)
        n = mask.sum(-1).clamp(min=1)
        m = -tau * torch.logsumexp(neg, dim=-1)
        return F.logsigmoid(n * m)


class QuizRankingWrapper(nn.Module):
    """Wraps a pretrained sequence model (GRUModel / TransformerModel /
    RGCNOnlyModel / xKTGNNModel / etc. from xktsim_model.py) with a
    QuizAnswerScorer head, or `scorer` if given (e.g. ProductScorer or
    SoftminScorer). Unless freeze_base is False, the base model's
    parameters are frozen on construction; QuizAnswerScorer itself has no
    learnable parameters either -- it's a fixed formula, not something this
    module trains.
    """

    def __init__(self, base_model, quiz_answer_mask, scorer = None, freeze_base = True):
        super().__init__()
        self.base_model = base_model
        self.freeze_base = freeze_base
        _maybe_freeze(base_model, freeze_base)

        self.scorer = scorer if scorer is not None else QuizAnswerScorer(quiz_answer_mask)

    def train(self, mode = True):
        # Keep a frozen base model in eval() regardless of the wrapper's
        # mode, so its dropout/etc. stay off while training the scorer.
        super().train(mode)
        if self.freeze_base:
            self.base_model.eval()
        return self

    def forward(self, mis, spheres, edge_index, edge_type, quiz_ids):
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_base):
            concept_logits = _base_model_forward(self.base_model, mis, spheres, edge_index, edge_type)
        answer_scores, valid = self.scorer(concept_logits, quiz_ids)
        return concept_logits, answer_scores, valid

def batch_edge_index(edge_index, B, N):
    """Repeat edge_index for a batch of B identical graphs, each with N nodes."""
    E = edge_index.shape[1]
    offsets = torch.arange(B, device=edge_index.device) * N  # (B,)
    batched = edge_index.unsqueeze(2) + offsets.view(1, 1, B)  # (2, E, B)
    return batched.permute(0, 2, 1).reshape(2, B * E) # (2, B*E)


def build_answer_graph(edge_index, quiz_answer_mask, quiz_ids, N):
    """Build the batched graph GCNScorer.forward expects: N concept nodes plus
    ANSWERS_PER_QUIZ answer-slot nodes, per (t, b) instance in `quiz_ids`
    (flattened in the same row-major T*B order GCNScorer uses). Per instance,
    node indices [0, N) are concepts (matching edge_index/concept_logits'
    last axis); indices [N, N + ANSWERS_PER_QUIZ) are answer slots in
    (question, answer) row-major order, i.e. slot q * ANSWER_SLOTS_PER_QUESTION + a.

    edge_index: (2, E) concept-concept graph (e.g. REQUIRED/DERIVED with
    directions merged) -- GCNConv has no notion of relation type, so this
    must already be untyped, unlike the RGCN edge_index/edge_type pair used
    by the frozen base model.
    quiz_answer_mask: (NUM_QUIZZES, QUESTIONS_PER_QUIZ, ANSWER_SLOTS_PER_QUESTION, N) bool
    quiz_ids: (T, B) long, values in [-1, NUM_QUIZZES) -- instances with -1
    get no answer edges (their answer nodes end up isolated); harmless since
    QuizRankingWrapperGNN's `valid` mask excludes those steps from the loss.

    Returns edge_index of shape (2, E'), covering T*B instances of
    N + ANSWERS_PER_QUIZ nodes each. A quiz bank with another number of
    questions or slots gets that many answer nodes per instance instead,
    Q * (A+1) for its (Q, A+1).
    """
    T, B = quiz_ids.shape
    num_instances = T * B
    answers_per_quiz = quiz_answer_mask.shape[1] * quiz_answer_mask.shape[2]
    per_instance = N + answers_per_quiz

    concept_edges = batch_edge_index(edge_index, num_instances, N)

    flat_quiz_ids = quiz_ids.reshape(-1)
    srcs, dsts = [], []
    for k in range(num_instances):
        qid = flat_quiz_ids[k].item()
        if qid == -1:
            continue
        #end if
        mask = quiz_answer_mask[qid].reshape(answers_per_quiz, N)  # (QA, N) bool
        slot_idx, concept_idx = mask.nonzero(as_tuple=True)
        base = k * per_instance
        srcs.append(concept_idx + base)
        dsts.append(slot_idx + base + N)
    #end for

    if srcs:
        answer_edges = torch.stack([torch.cat(srcs), torch.cat(dsts)], dim=0).to(edge_index.device)
    else:
        answer_edges = torch.empty(2, 0, dtype=torch.long, device=edge_index.device)
    #end if/else

    return torch.cat([concept_edges, answer_edges], dim=1)
#end build_answer_graph


class GCNScorer(nn.Module):
    """Takes as input logits representing the student's knowledge state, batched
    per timestep (dimension 0, T) and per student (dimension 1, B) -- matching
    the (T, B, N) layout the frozen base model produces. From this, it inserts
    'answer' nodes that represent every answer slot (ANSWERS_PER_QUIZ =
    QUESTIONS_PER_QUIZ * ANSWER_SLOTS_PER_QUESTION of them) for every instance,
    runs two GCN layers over the graph supplied by `build_answer_graph`, and
    reads the answer nodes' embeddings back out through a linear scorer.
    The output has shape (T, B, QUESTIONS_PER_QUIZ, ANSWER_SLOTS_PER_QUESTION),
    matching the (T, B, Q, A+1) layout `bpr_ranking_loss` expects.

    Unlike QuizAnswerScorer, there's no explicit "I don't know" handling: the
    graph built by `build_answer_graph` gives IDK answer slots no incoming
    concept edges, so their embedding after both GCN layers is driven purely
    by `skip_proj`'s and both convs' bias terms (via GCNConv's self-loops) --
    a constant across every IDK slot that `scorer` can learn to calibrate,
    without special-casing (QuizAnswerScorer instead derives its IDK score
    directly from whether any real answer is eligible -- see its docstring).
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

    def add_answers(self, nodes, num_answers = ANSWERS_PER_QUIZ):
        """Given input of shape (T, B, N), append zeros to make the output
        (T, B, N + num_answers)."""
        zeros = torch.zeros(*nodes.shape[:-1], num_answers, device=nodes.device, dtype=nodes.dtype)
        return torch.cat([nodes, zeros], dim=-1)

    def select_answers(self, nodes, answer_shape = (QUESTIONS_PER_QUIZ, ANSWER_SLOTS_PER_QUESTION)):
        """Given input of shape (T, B, N + Q * (A+1), H), extract the
        answer-slot embeddings such that the output shape is
        (T, B, Q, A+1, H), for answer_shape (Q, A+1).
        """
        T, B = nodes.shape[0], nodes.shape[1]
        answer_nodes = nodes[..., -(answer_shape[0] * answer_shape[1]):, :]
        return answer_nodes.reshape(T, B, *answer_shape, self.hidden_shape)

    def forward(self, x, edge_index, answer_shape = (QUESTIONS_PER_QUIZ, ANSWER_SLOTS_PER_QUESTION)):
        """
        x: (T, B, N) -- frozen base model's per-concept logits
        edge_index: (2, E) -- pre-batched graph from `build_answer_graph`,
        covering all T*B instances of N + ANSWERS_PER_QUIZ nodes each.
        answer_shape: (Q, A+1) of the quiz bank edge_index was built from;
        the default is generate_xktsim's.
        """
        T, B, N = x.shape
        num_answers = answer_shape[0] * answer_shape[1]
        total_nodes = N + num_answers

        x = self.add_answers(x, num_answers)  # (T, B, N + num_answers)
        x_flat = x.reshape(T * B * total_nodes, 1)

        z_1 = torch.relu(self.conv1(x_flat, edge_index))
        h = self.skip_proj(x_flat) + z_1
        z_2 = torch.relu(self.conv2(h, edge_index))
        h = h + z_2

        h = h.reshape(T, B, total_nodes, self.hidden_shape)
        return self.scorer(self.select_answers(h, answer_shape)).squeeze(-1)



class QuizRankingWrapperGNN(nn.Module):
    """Wraps a pretrained sequence model (GRUModel / TransformerModel /
    RGCNOnlyModel / xKTGNNModel / etc. from xktsim_model.py) with a
    GNN answer prediction head. Unless freeze_base is False, the base
    model's parameters are frozen on construction -- only the GNN weights
    are trained.
    """

    def __init__(self, base_model, hidden_shape, freeze_base = True):
        super().__init__()
        self.base_model = base_model
        self.freeze_base = freeze_base
        _maybe_freeze(base_model, freeze_base)

        self.scorer = GCNScorer(hidden_shape)


    def train(self, mode = True):
        # Keep a frozen base model in eval() regardless of the wrapper's
        # mode, so its dropout/etc. stay off while training the scorer.
        super().train(mode)
        if self.freeze_base:
            self.base_model.eval()
        return self

    def forward(self, mis, spheres, edge_index, edge_type, answer_edge_index, quiz_ids):
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_base):
            concept_logits = _base_model_forward(self.base_model, mis, spheres, edge_index, edge_type)
        answer_scores = self.scorer(concept_logits, answer_edge_index)
        valid = quiz_ids != -1
        return concept_logits, answer_scores, valid


class QuizRankingWrapperGNNGroundTruth(nn.Module):
    """Ground-truth variant of QuizRankingWrapperGNN: instead of running a
    frozen base model to *predict* per-concept knowledge-state logits, this
    takes the true knowledge-state labels (e.g. xktsim_train's "labels" pkl)
    -- 0/1 per concept -- rescales them to +-100 (an extreme logit, standing
    in for a base model that's fully confident and correct) and feeds that
    directly to GCNScorer. There's no base model to freeze here -- only the
    GNN head's weights are trained. Serves as an oracle upper bound on the
    GNN head's ranking accuracy, decoupled from any noise a base model's
    predictions would otherwise introduce.
    """

    def __init__(self, hidden_shape):
        super().__init__()
        self.scorer = GCNScorer(hidden_shape)

    def forward(self, knowledge_state, answer_edge_index, quiz_ids):
        # Treat the true 0/1 label as an extreme ("definitely known" /
        # "definitely unknown") logit, on the same large-magnitude scale
        # concept_logits would take on if the base model were fully
        # confident and correct: 0 -> -100, 1 -> +100.
        knowledge_logits = knowledge_state * 200.0 - 100.0
        answer_scores = self.scorer(knowledge_logits, answer_edge_index)
        valid = quiz_ids != -1
        return knowledge_logits, answer_scores, valid
