import torch
import torch.nn as nn

from .gkt import LOG_TAU, answer_scores

# The EdNet counterpart of xktsim/xktsim_answer.py. Only the softmin head is
# ported: 'scorer' has no gradient and, with no pretrained base model to
# freeze (there is no ground-truth knowledge state to pretrain on), nothing to
# train; 'gnn-gt' needs ground-truth labels; 'product' and 'gnn' were not
# carried over.


class SoftminScorer(nn.Module):
    """xktsim_answer.SoftminScorer for EdNet's binary answers: each question's
    CORRECT_SLOT is tied to its tags and scores logsigmoid(m), m a soft
    minimum of their logits (gkt.softmin_log_eligible; unlike xktsim's,
    not multiplied by the tag count); INCORRECT_SLOT is
    tied to nothing and scores a learned bias, incorrect_bias -- the slot
    xktsim's "I don't know" held, with the same role: it wins when some tag
    of the question is predicted unknown. tau = exp(log_tau) is fixed
    (ednet_answer_train.py's --tau; a buffer, not trained); tau -> 0 would
    be the hard min of
    xktsim_answer.QuizAnswerScorer.

    Scores are computed by gkt.answer_scores, the same function GKT/DKT+/
    SAINT+ use, from this module's incorrect_bias and log_tau."""

    def __init__(self, quiz_answer_mask, log_tau=LOG_TAU):
        super().__init__()
        # (NUM_BUNDLES, Q, 2, N). Non-persistent: it is preprocess_ednet's
        # quiz bank, not a learned parameter, and large.
        self.register_buffer("answer_mask", quiz_answer_mask.bool(), persistent=False)
        self.incorrect_bias = nn.Parameter(torch.zeros(1))
        # log tau, fixed at --tau rather than learned. A buffer so it still
        # follows the model's device and is saved in its state_dict.
        self.register_buffer("log_tau", torch.full((1,), float(log_tau)))
    #end __init__

    def forward(self, concept_logits, quiz_ids):
        """concept_logits: (T, B, N), quiz_ids: (T, B) long, -1 where no
        bundle was submitted. Returns answer_scores (T, B, Q, 2)."""
        return answer_scores(concept_logits, quiz_ids, self.answer_mask, self)
    #end forward
#end SoftminScorer


class QuizRankingWrapper(nn.Module):
    """A xKTGNNModel (ednet_model.py) with a SoftminScorer head. Unlike
    xktsim_answer.QuizRankingWrapper the base model is never frozen: there
    is no pretrained one, so it is trained from scratch together with the
    head."""

    def __init__(self, base_model, quiz_answer_mask, log_tau=LOG_TAU):
        super().__init__()
        self.base_model = base_model
        self.scorer = SoftminScorer(quiz_answer_mask, log_tau)
    #end __init__

    def forward(self, spheres, edge_index, edge_type, quiz_ids):
        concept_logits = self.base_model(spheres, edge_index, edge_type)
        return concept_logits, self.scorer(concept_logits, quiz_ids)
    #end forward
#end QuizRankingWrapper
