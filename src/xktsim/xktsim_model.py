import argparse
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn.conv import MessagePassing

from .concept_space import REQUIRED, DERIVED, NUM_MIS, NUM_SPHERE

HIDDEN_SHAPE = 16
GNN_HIDDEN_SHAPE = 8

# Constraint matrices over the predicted items (misconceptions, then spheres)
REQUIREDT_OUT = REQUIRED.t().float()  # REQUIRED_OUT[i,j]=1: item i requires item j
DERIVEDT_OUT = DERIVED.t().float()    # DERIVED_OUT[j,i]=1: item j implies item i
REQUIRED_OUT = REQUIRED.float()  # REQUIRED_OUT[i,j]=1: item i requires item j
DERIVED_OUT = DERIVED.float()    # DERIVED_OUT[j,i]=1: item j implies item i
PROFILE_LENGTH = 0
MIS_INPUT_LENGTH = 7
SPHERE_INPUT_LENGTH = 7
# sphere<FT_EXTENSION>.pkl carries one extra feature after the
# SPHERE_INPUT_LENGTH the models see: asked, read only by xKTGNNModel's
# student_gru. Every model strips it with model_spheres.
SPHERE_ASKED_FEATURE = SPHERE_INPUT_LENGTH
NUM_OUTPUTS = NUM_MIS + NUM_SPHERE


def model_spheres(spheres):
    """The SPHERE_INPUT_LENGTH features the models take, dropping the
    trailing SPHERE_ASKED_FEATURE."""
    return spheres[..., :SPHERE_INPUT_LENGTH]
#end model_spheres

class CausalDotProductAttention(nn.Module):
    """Causal scaled dot-product attention over the sequence axis with learned
    Q/K/V projections.

    Input/output shape: (seq, N, hidden_size).
    Position t can attend only to positions 0..t.
    """

    def __init__(self, hidden_size, dropout=0.0):
        super().__init__()
        self.scale = hidden_size ** -0.5
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.attn_drop = nn.Dropout(dropout)
    #end __init__

    def forward(self, x):
        seq = x.shape[0]

        xT = x.permute(1, 0, 2)  # (N, seq, H)

        q = self.q_proj(xT)
        k = self.k_proj(xT)
        v = self.v_proj(xT)

        scores = torch.bmm(q, k.transpose(1, 2)) * self.scale  # (N, seq, seq)

        causal_mask = torch.triu(
            torch.ones(seq, seq, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask, float('-inf'))

        attn = F.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)

        out = torch.bmm(attn, v).permute(1, 0, 2)  # (seq, N, H)
        return out
    #end forward
#end CausalDotProductAttention


def sinusoidal_positional_encoding(seq_len, hidden_size, device):
    """Standard sinusoidal positional encoding, shape (seq_len, hidden_size)."""
    position = torch.arange(seq_len, device=device, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, hidden_size, 2, device=device, dtype=torch.float)
        * (-math.log(10000.0) / hidden_size)
    )
    pe = torch.zeros(seq_len, hidden_size, device=device)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe
#end sinusoidal_positional_encoding


class TransformerEncoderBlock(nn.Module):
    """Single causal Transformer encoder layer: causal self-attention followed
    by a position-wise feedforward network, each wrapped in a residual
    connection and post-norm LayerNorm (matching the post-norm style used
    elsewhere in this file)."""

    def __init__(self, hidden_size, dropout=0.0, ff_mult=4):
        super().__init__()
        self.attn = CausalDotProductAttention(hidden_size, dropout)
        self.attn_drop = nn.Dropout(dropout)
        self.attn_norm = nn.LayerNorm(hidden_size)

        self.ff = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * ff_mult),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * ff_mult, hidden_size),
        )
        self.ff_drop = nn.Dropout(dropout)
        self.ff_norm = nn.LayerNorm(hidden_size)
    #end __init__

    def forward(self, x):
        x = self.attn_norm(x + self.attn_drop(self.attn(x)))
        x = self.ff_norm(x + self.ff_drop(self.ff(x)))
        return x
    #end forward
#end TransformerEncoderBlock


class TransformerEncoder(nn.Module):
    """Stack of causal Transformer encoder blocks with sinusoidal positional
    encoding added to the input.  Operates on (seq, N, hidden_size) tensors —
    the same (seq, batch*items, hidden) layout used by the GRU/LSTM branches —
    so it can be substituted for an LSTM with no other changes downstream."""

    def __init__(self, hidden_size, num_layers, dropout=0.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.blocks = nn.ModuleList([
            TransformerEncoderBlock(hidden_size, dropout) for _ in range(num_layers)
        ])
    #end __init__

    def forward(self, x):
        seq = x.shape[0]
        x = x + sinusoidal_positional_encoding(seq, self.hidden_size, x.device).unsqueeze(1)
        for block in self.blocks:
            x = block(x)
        #end for
        return x
    #end forward
#end TransformerEncoder



class GRUModel(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        mis_dynamic_size = MIS_INPUT_LENGTH - PROFILE_LENGTH
        sphere_dynamic_size = SPHERE_INPUT_LENGTH - PROFILE_LENGTH
        profile_size = PROFILE_LENGTH

        self.mgru = nn.GRU(mis_dynamic_size, HIDDEN_SHAPE, num_layers=2,
                          dropout=dropout if dropout > 0 else 0.0)
        self.sgru = nn.GRU(sphere_dynamic_size, HIDDEN_SHAPE, num_layers=2,
                          dropout=dropout if dropout > 0 else 0.0)

        # self.hm0 = nn.Parameter(torch.randn(2, HIDDEN_SHAPE))
        # self.hs0 = nn.Parameter(torch.randn(2, HIDDEN_SHAPE))

        self.m_attn = CausalDotProductAttention(HIDDEN_SHAPE, dropout)
        self.s_attn = CausalDotProductAttention(HIDDEN_SHAPE, dropout)

        self.ml1 = nn.Linear(2 * HIDDEN_SHAPE + profile_size, HIDDEN_SHAPE)
        self.dropout_layer = nn.Dropout(dropout)
        self.mlayernorm = nn.LayerNorm(HIDDEN_SHAPE)
        self.mout = nn.Linear(HIDDEN_SHAPE, 1)

        self.sl1 = nn.Linear(2 * HIDDEN_SHAPE + profile_size, HIDDEN_SHAPE)
        self.dropout_layer = nn.Dropout(dropout)
        self.slayernorm = nn.LayerNorm(HIDDEN_SHAPE)
        self.sout = nn.Linear(HIDDEN_SHAPE, 1)
    #end __init__

    def forward(self, mis, spheres, edge_index=None, edge_type=None):
        spheres = model_spheres(spheres)
        seq, batch = mis.shape[0], mis.shape[1]

        # Separate profile (static) and dynamic features, flatten items into features
        mis_profile = mis[:, :, :, :PROFILE_LENGTH].reshape(seq, batch * NUM_MIS, -1)
        mis_dynamic = mis[:, :, :, PROFILE_LENGTH:].reshape(seq, batch * NUM_MIS, -1)
        sphere_profile = spheres[:, :, :, :PROFILE_LENGTH].reshape(seq, batch * NUM_SPHERE, -1)
        sphere_dynamic = spheres[:, :, :, PROFILE_LENGTH:].reshape(seq, batch * NUM_SPHERE, -1)

        mis_hidden, _ = self.mgru(mis_dynamic)
        sphere_hidden, _ = self.sgru(sphere_dynamic)

        mis_hidden = torch.cat([mis_hidden, self.m_attn(mis_hidden)], dim=-1)
        sphere_hidden = torch.cat([sphere_hidden, self.s_attn(sphere_hidden)], dim=-1)

        # Predictions require only information from t-1
        mis_hidden = torch.concat([
            torch.zeros((1, mis_hidden.shape[1], mis_hidden.shape[2]), device = mis_hidden.device),
            mis_hidden[:-1]],
            dim = 0
        )
        sphere_hidden = torch.concat([
            torch.zeros((1, sphere_hidden.shape[1], sphere_hidden.shape[2]), device = sphere_hidden.device),
            sphere_hidden[:-1]],
            dim = 0
        )
        
        mis_aug = torch.cat([mis_profile, mis_hidden], dim=2)
        sphere_aug = torch.cat([sphere_profile, sphere_hidden], dim=2)

        mis_out = self.mout(self.mlayernorm(self.dropout_layer(torch.relu(self.ml1(mis_aug)))))
        sphere_out = self.sout(self.slayernorm(self.dropout_layer(torch.relu(self.sl1(sphere_aug)))))

        return torch.cat([mis_out.reshape(seq, batch, NUM_MIS), sphere_out.reshape(seq, batch, NUM_SPHERE)], dim = 2)
    #end forward
#end GRUModel

class GRUHMMModel(nn.Module):
    """GRUModel with an HMM output layer replacing the MLP head.

    The GRU hidden state at each timestep determines a posterior over K discrete
    latent states (soft state assignment via softmax).  Each state has a shared
    learned emission logit for the binary observation.  The prediction is the
    mixture probability
        P(y=1 | h) = sum_k alpha_k * sigmoid(e_k),
    which is then converted to a logit for BCEWithLogits compatibility.

    Has the same call signature as GRUModel — no edge_index/edge_type needed.
    Dispatching in the trainer should treat it the same as GRUModel.
    """

    def __init__(self, dropout, num_states=2):
        super().__init__()
        mis_dynamic_size = MIS_INPUT_LENGTH - PROFILE_LENGTH
        sphere_dynamic_size = SPHERE_INPUT_LENGTH - PROFILE_LENGTH
        profile_size = PROFILE_LENGTH

        self.mgru = nn.GRU(mis_dynamic_size, HIDDEN_SHAPE, num_layers=2,
                            dropout=dropout if dropout > 0 else 0.0)
        self.sgru = nn.GRU(sphere_dynamic_size, HIDDEN_SHAPE, num_layers=2,
                            dropout=dropout if dropout > 0 else 0.0)

        self.m_attn = CausalDotProductAttention(HIDDEN_SHAPE, dropout)
        self.s_attn = CausalDotProductAttention(HIDDEN_SHAPE, dropout)

        # Project hidden state to K soft state weights
        self.m_state_proj = nn.Linear(2 * HIDDEN_SHAPE + profile_size, num_states)
        self.s_state_proj = nn.Linear(2 * HIDDEN_SHAPE + profile_size, num_states)

        # Emission logit per HMM state, shared across all items of the same type
        self.m_emissions = nn.Parameter(torch.randn(num_states))
        self.s_emissions = nn.Parameter(torch.randn(num_states))

        self.dropout_layer = nn.Dropout(dropout)
    #end __init__

    def forward(self, mis, spheres):
        spheres = model_spheres(spheres)
        seq, batch = mis.shape[0], mis.shape[1]

        mis_profile = mis[:, :, :, :PROFILE_LENGTH].reshape(seq, batch * NUM_MIS, -1)
        mis_dynamic = mis[:, :, :, PROFILE_LENGTH:].reshape(seq, batch * NUM_MIS, -1)
        sphere_profile = spheres[:, :, :, :PROFILE_LENGTH].reshape(seq, batch * NUM_SPHERE, -1)
        sphere_dynamic = spheres[:, :, :, PROFILE_LENGTH:].reshape(seq, batch * NUM_SPHERE, -1)

        mis_hidden, _ = self.mgru(mis_dynamic)
        sphere_hidden, _ = self.sgru(sphere_dynamic)

        mis_hidden = torch.cat([mis_hidden, self.m_attn(mis_hidden)], dim=-1)
        sphere_hidden = torch.cat([sphere_hidden, self.s_attn(sphere_hidden)], dim=-1)

        # Predictions at t use the hidden state from t-1
        mis_hidden = torch.cat([
            torch.zeros(1, mis_hidden.shape[1], mis_hidden.shape[2], device=mis_hidden.device),
            mis_hidden[:-1]], dim=0)
        sphere_hidden = torch.cat([
            torch.zeros(1, sphere_hidden.shape[1], sphere_hidden.shape[2], device=sphere_hidden.device),
            sphere_hidden[:-1]], dim=0)

        mis_aug = torch.cat([mis_profile, mis_hidden], dim=2)
        sphere_aug = torch.cat([sphere_profile, sphere_hidden], dim=2)

        # Soft state posterior: alpha_k = P(state=k | hidden)
        mis_alpha = F.softmax(self.m_state_proj(self.dropout_layer(mis_aug)), dim=-1)
        sphere_alpha = F.softmax(self.s_state_proj(self.dropout_layer(sphere_aug)), dim=-1)

        # Mixture probability P(y=1|h) = sum_k alpha_k * sigmoid(e_k)
        mis_prob = (mis_alpha * torch.sigmoid(self.m_emissions)).sum(-1, keepdim=True)
        sphere_prob = (sphere_alpha * torch.sigmoid(self.s_emissions)).sum(-1, keepdim=True)

        # Convert mixture probability back to logit for BCEWithLogits
        mis_logit = torch.log(mis_prob + 1e-7) - torch.log(1.0 - mis_prob + 1e-7)
        sphere_logit = torch.log(sphere_prob + 1e-7) - torch.log(1.0 - sphere_prob + 1e-7)

        return torch.cat([mis_logit.reshape(seq, batch, NUM_MIS),
                       sphere_logit.reshape(seq, batch, NUM_SPHERE)], dim=2)
        
    #end forward
#end GRUHMMModel

class TransformerModel(nn.Module):
    """Transformer-based analogue of GRUModel: the LSTM branches are replaced
    by causal Transformer encoders (dynamic features are linearly projected to
    HIDDEN_SHAPE before encoding).  The causal-attention pooling, t-1 shift,
    and MLP head are identical to GRUModel so the two architectures are
    directly comparable.

    Has the same call signature as GRUModel — no edge_index/edge_type needed.
    """

    def __init__(self, dropout, num_layers=2):
        super().__init__()
        mis_dynamic_size = MIS_INPUT_LENGTH - PROFILE_LENGTH
        sphere_dynamic_size = SPHERE_INPUT_LENGTH - PROFILE_LENGTH
        profile_size = PROFILE_LENGTH

        self.m_input_proj = nn.Linear(mis_dynamic_size, HIDDEN_SHAPE)
        self.s_input_proj = nn.Linear(sphere_dynamic_size, HIDDEN_SHAPE)

        self.m_encoder = TransformerEncoder(HIDDEN_SHAPE, num_layers, dropout)
        self.s_encoder = TransformerEncoder(HIDDEN_SHAPE, num_layers, dropout)

        self.ml1 = nn.Linear(HIDDEN_SHAPE + profile_size, HIDDEN_SHAPE)
        self.dropout_layer = nn.Dropout(dropout)
        self.mlayernorm = nn.LayerNorm(HIDDEN_SHAPE)
        self.mout = nn.Linear(HIDDEN_SHAPE, 1)

        self.sl1 = nn.Linear(HIDDEN_SHAPE + profile_size, HIDDEN_SHAPE)
        self.slayernorm = nn.LayerNorm(HIDDEN_SHAPE)
        self.sout = nn.Linear(HIDDEN_SHAPE, 1)
    #end __init__

    def forward(self, mis, spheres, edge_index=None, edge_type=None):
        spheres = model_spheres(spheres)
        seq, batch = mis.shape[0], mis.shape[1]

        mis_profile = mis[:, :, :, :PROFILE_LENGTH].reshape(seq, batch * NUM_MIS, -1)
        mis_dynamic = mis[:, :, :, PROFILE_LENGTH:].reshape(seq, batch * NUM_MIS, -1)
        sphere_profile = spheres[:, :, :, :PROFILE_LENGTH].reshape(seq, batch * NUM_SPHERE, -1)
        sphere_dynamic = spheres[:, :, :, PROFILE_LENGTH:].reshape(seq, batch * NUM_SPHERE, -1)

        mis_hidden = self.m_encoder(self.m_input_proj(mis_dynamic))
        sphere_hidden = self.s_encoder(self.s_input_proj(sphere_dynamic))

        # Predictions require only information from t-1
        mis_hidden = torch.concat([
            torch.zeros((1, mis_hidden.shape[1], mis_hidden.shape[2]), device = mis_hidden.device),
            mis_hidden[:-1]],
            dim = 0
        )
        sphere_hidden = torch.concat([
            torch.zeros((1, sphere_hidden.shape[1], sphere_hidden.shape[2]), device = sphere_hidden.device),
            sphere_hidden[:-1]],
            dim = 0
        )

        mis_aug = torch.cat([mis_profile, mis_hidden], dim=2)
        sphere_aug = torch.cat([sphere_profile, sphere_hidden], dim=2)

        mis_out = self.mout(self.mlayernorm(self.dropout_layer(torch.relu(self.ml1(mis_aug)))))
        sphere_out = self.sout(self.slayernorm(self.dropout_layer(torch.relu(self.sl1(sphere_aug)))))

        return torch.cat([mis_out.reshape(seq, batch, NUM_MIS), sphere_out.reshape(seq, batch, NUM_SPHERE)], dim = 2)
    #end forward
#end TransformerModel

class TransformerHMMModel(nn.Module):
    """TransformerModel with an HMM output layer replacing the MLP head — the
    Transformer analogue of GRUHMMModel.  See GRUHMMModel for a description of
    the soft-state mixture-of-emissions output mechanism; everything besides
    the sequence encoder (LSTM -> causal Transformer) is identical.

    Has the same call signature as GRUModel — no edge_index/edge_type needed.
    """

    def __init__(self, dropout, num_states=3, num_layers=4):
        super().__init__()
        mis_dynamic_size = MIS_INPUT_LENGTH - PROFILE_LENGTH
        sphere_dynamic_size = SPHERE_INPUT_LENGTH - PROFILE_LENGTH
        profile_size = PROFILE_LENGTH

        self.m_input_proj = nn.Linear(mis_dynamic_size, HIDDEN_SHAPE)
        self.s_input_proj = nn.Linear(sphere_dynamic_size, HIDDEN_SHAPE)

        self.m_encoder = TransformerEncoder(HIDDEN_SHAPE, num_layers, dropout)
        self.s_encoder = TransformerEncoder(HIDDEN_SHAPE, num_layers, dropout)

        # Project hidden state to K soft state weights
        self.m_state_proj = nn.Linear(HIDDEN_SHAPE + profile_size, num_states)
        self.s_state_proj = nn.Linear(HIDDEN_SHAPE + profile_size, num_states)

        # Emission logit per HMM state, shared across all items of the same type
        self.m_emissions = nn.Parameter(torch.randn(num_states))
        self.s_emissions = nn.Parameter(torch.randn(num_states))

        self.dropout_layer = nn.Dropout(dropout)
    #end __init__

    def forward(self, mis, spheres):
        spheres = model_spheres(spheres)
        seq, batch = mis.shape[0], mis.shape[1]

        mis_profile = mis[:, :, :, :PROFILE_LENGTH].reshape(seq, batch * NUM_MIS, -1)
        mis_dynamic = mis[:, :, :, PROFILE_LENGTH:].reshape(seq, batch * NUM_MIS, -1)
        sphere_profile = spheres[:, :, :, :PROFILE_LENGTH].reshape(seq, batch * NUM_SPHERE, -1)
        sphere_dynamic = spheres[:, :, :, PROFILE_LENGTH:].reshape(seq, batch * NUM_SPHERE, -1)

        mis_hidden = self.m_encoder(self.m_input_proj(mis_dynamic))
        sphere_hidden = self.s_encoder(self.s_input_proj(sphere_dynamic))

        # Predictions at t use the hidden state from t-1
        mis_hidden = torch.cat([
            torch.zeros(1, mis_hidden.shape[1], mis_hidden.shape[2], device=mis_hidden.device),
            mis_hidden[:-1]], dim=0)
        sphere_hidden = torch.cat([
            torch.zeros(1, sphere_hidden.shape[1], sphere_hidden.shape[2], device=sphere_hidden.device),
            sphere_hidden[:-1]], dim=0)

        mis_aug = torch.cat([mis_profile, mis_hidden], dim=2)
        sphere_aug = torch.cat([sphere_profile, sphere_hidden], dim=2)

        # Soft state posterior: alpha_k = P(state=k | hidden)
        mis_alpha = F.softmax(self.m_state_proj(self.dropout_layer(mis_aug)), dim=-1)
        sphere_alpha = F.softmax(self.s_state_proj(self.dropout_layer(sphere_aug)), dim=-1)

        # Mixture probability P(y=1|h) = sum_k alpha_k * sigmoid(e_k)
        mis_prob = (mis_alpha * torch.sigmoid(self.m_emissions)).sum(-1, keepdim=True)
        sphere_prob = (sphere_alpha * torch.sigmoid(self.s_emissions)).sum(-1, keepdim=True)

        # Convert mixture probability back to logit for BCEWithLogits
        mis_logit = torch.log(mis_prob + 1e-7) - torch.log(1.0 - mis_prob + 1e-7)
        sphere_logit = torch.log(sphere_prob + 1e-7) - torch.log(1.0 - sphere_prob + 1e-7)

        return torch.cat([mis_logit.reshape(seq, batch, NUM_MIS),
                       sphere_logit.reshape(seq, batch, NUM_SPHERE)], dim=2)
    #end forward
#end TransformerHMMModel

def _build_junction_tree(num_nodes, edges):
    """Build a junction tree for a pairwise MRF via min-fill variable
    elimination.

    `edges` is an iterable of unordered (i, j) pairs (i != j) -- the
    "interaction graph" in which two nodes are connected if any relation
    links them, in either direction.

    Returns:
        cliques: list of sorted tuples of global node indices, one per
            eliminated variable -- cliques[i] is the clique formed when
            elim_order[i] is eliminated.
        parent: list of clique indices (or None for roots) -- parent[i] is
            the clique that absorbs cliques[i]'s remaining variables.
        elim_order: the variable eliminated at each step.

    Each individual relation in this project (REQUIRED/DERIVED, and their
    transposes) forms a DAG, so although the combined interaction graph has
    cycles, its treewidth stays small and exact inference via this junction
    tree remains tractable.
    """
    adj = [set() for _ in range(num_nodes)]
    for i, j in edges:
        if i != j:
            adj[i].add(j)
            adj[j].add(i)
        #end if
    #end for

    remaining = set(range(num_nodes))
    cliques, elim_order = [], []

    while remaining:
        best_v, best_fill = None, None
        for v in sorted(remaining):
            nb = sorted(adj[v] & remaining)
            fill = sum(
                1 for a in range(len(nb)) for b in range(a + 1, len(nb))
                if nb[b] not in adj[nb[a]]
            )
            if best_fill is None or fill < best_fill:
                best_fill, best_v = fill, v
            #end if
        #end for

        v = best_v
        nb = sorted(adj[v] & remaining)
        cliques.append(tuple(sorted([v] + nb)))
        elim_order.append(v)

        # Triangulation: connect v's remaining neighbours to each other.
        for a in range(len(nb)):
            for b in range(a + 1, len(nb)):
                adj[nb[a]].add(nb[b])
                adj[nb[b]].add(nb[a])
            #end for
        #end for

        remaining.discard(v)
    #end while

    # Each clique's "separator" (its variables other than the one it owns)
    # is absorbed by the clique formed when the earliest-eliminated of those
    # variables is itself eliminated -- the standard elimination-tree parent.
    pos = {v: i for i, v in enumerate(elim_order)}
    parent = [None] * num_nodes
    for i, v in enumerate(elim_order):
        rest = [x for x in cliques[i] if x != v]
        if rest:
            parent[i] = pos[min(rest, key=lambda x: pos[x])]
        #end if
    #end for

    return cliques, parent, elim_order
#end _build_junction_tree

def _jt_logsumexp(tensor, k, keep_axes):
    """Sum out all but `keep_axes` (in log-space) from a (T, B, 2, ..., 2)
    tensor with `k` trailing binary axes. `keep_axes` must be given in
    ascending order; the kept axes stay in that same relative order."""
    sum_dims = [2 + a for a in range(k) if a not in keep_axes]
    if sum_dims:
        tensor = torch.logsumexp(tensor, dim=sum_dims)
    #end if
    return tensor
#end _jt_logsumexp

def _jt_embed(tensor, k, axes):
    """Inverse of `_jt_logsumexp`: reshape a (T, B, 2, ..., 2) tensor whose
    trailing axes correspond (in ascending order) to `axes` into a
    (T, B, 1-or-2, ..., 1-or-2) tensor with `k` trailing axes, ready to
    broadcast against a clique potential over `k` binary variables."""
    shape = list(tensor.shape[:2]) + [1] * k
    for idx, a in enumerate(axes):
        shape[2 + a] = tensor.shape[2 + idx]
    #end for
    return tensor.reshape(*shape)
#end _jt_embed

class ConstraintCRF(nn.Module):
    """Pairwise binary CRF over the S+M item nodes, with `num_relations`
    separate learned pairwise-potential matrices and exact marginal
    inference via the sum-product (belief propagation) algorithm.

    The joint distribution over y in {0,1}^N is

        P(y) ~ exp( sum_i unary_i * y_i
                    + sum_r sum_{(i,j) in E_r} W_r[i,j] * y_i * y_j )

    where E_r is the edge set of relation r (from `edge_index`/`edge_type`,
    in the same (2, E) / (E,) layout used by torch_geometric) and
    W_r = self.pairwise[r]. Every forward pass masks each W_r down to the
    pairs actually connected by relation r, so an entry only ever
    contributes to the energy above -- and only ever receives gradient --
    if i and j are related by relation r; all other entries stay at their
    initial value (0) and are inert.

    Each relation graph (REQUIRED, DERIVED, and their transposes) is a DAG,
    but merging all relations into one undirected "interaction graph"
    produces cycles. Exact marginals over that loopy graph are still
    obtained via a junction tree built by min-fill variable elimination
    (kept small by the DAG structure of each relation): clique potentials
    are combined with two passes of sum-product message passing -- collect
    toward, then distribute away from, the elimination roots -- after which
    each node's marginal is read off the clique that owns it.

    Everything is computed in log-space (clique potentials are
    log-potentials; "multiply" is addition, "marginalize" is logsumexp,
    "divide" is subtraction), which is numerically stable and makes W_r = 0
    reduce this layer to the identity -- inference starts out identical to
    the unary input.

    The graph is assumed constant across calls (as in this project, where
    edge_index/edge_type always encode the same REQUIRED/DERIVED relations),
    so the junction tree topology is built once and cached.
    """

    def __init__(self, num_nodes, num_relations):
        super().__init__()
        self.num_nodes = num_nodes
        self.num_relations = num_relations
        self.pairwise = nn.Parameter(torch.zeros(num_relations, num_nodes, num_nodes))
        self._jt = None
    #end __init__

    def _get_junction_tree(self, edge_index, edge_type):
        if self._jt is None:
            edges = set()
            src, dst = edge_index[0].tolist(), edge_index[1].tolist()
            for s, d in zip(src, dst):
                if s != d:
                    edges.add((min(s, d), max(s, d)))
                #end if
            #end for

            cliques, parent, elim_order = _build_junction_tree(self.num_nodes, edges)

            children = [[] for _ in cliques]
            for i, p in enumerate(parent):
                if p is not None:
                    children[p].append(i)
                #end if
            #end for

            pos = {v: i for i, v in enumerate(elim_order)}

            # Separator variables, located within both the child clique and
            # the parent clique, for message embedding/marginalisation.
            sep_in_child = [None] * len(cliques)
            sep_in_parent = [None] * len(cliques)
            for i, p in enumerate(parent):
                if p is None:
                    continue
                #end if
                sep_vars = [x for x in cliques[i] if x != elim_order[i]]
                sep_in_child[i] = [cliques[i].index(x) for x in sep_vars]
                sep_in_parent[i] = [cliques[p].index(x) for x in sep_vars]
            #end for

            mask = torch.zeros(self.num_relations, self.num_nodes, self.num_nodes)
            mask[edge_type, edge_index[0], edge_index[1]] = 1.0

            self._jt = dict(cliques=cliques, parent=parent, elim_order=elim_order,
                             children=children, pos=pos,
                             sep_in_child=sep_in_child, sep_in_parent=sep_in_parent,
                             mask=mask)
        #end if
        return self._jt
    #end _get_junction_tree

    def forward(self, unary, edge_index, edge_type):
        T, B, N = unary.shape
        device, dtype = unary.device, unary.dtype

        jt = self._get_junction_tree(edge_index, edge_type)
        cliques, parent, elim_order = jt['cliques'], jt['parent'], jt['elim_order']
        children, pos = jt['children'], jt['pos']
        sep_in_child, sep_in_parent = jt['sep_in_child'], jt['sep_in_parent']
        mask = jt['mask'].to(device=device, dtype=dtype)

        # Combined symmetric pairwise potential: an edge from relation r in
        # either direction contributes to the (single, undirected) coupling
        # between i and j.
        combined = (self.pairwise * mask).sum(0)
        combined = combined + combined.t()

        num_cliques = len(cliques)

        # Log-potential for each clique: unary_v * y_v
        # + sum_j combined[v,j] * y_v * y_j, for the variable v this clique
        # was created to eliminate and its remaining neighbours j. By
        # construction every original unary/pairwise factor is assigned to
        # exactly one clique.
        log_phi = []
        for i in range(num_cliques):
            sorted_vars = cliques[i]
            k = len(sorted_vars)
            v = elim_order[i]
            pos_v = sorted_vars.index(v)

            shape_v = [1] * k
            shape_v[pos_v] = 2
            bit_v = torch.arange(2, device=device, dtype=dtype).view(1, 1, *shape_v)

            energy = unary[..., v].view(T, B, *([1] * k)) * bit_v

            for m in range(k):
                if m == pos_v:
                    continue
                #end if
                j = sorted_vars[m]
                shape_m = [1] * k
                shape_m[m] = 2
                bit_m = torch.arange(2, device=device, dtype=dtype).view(1, 1, *shape_m)
                energy = energy + combined[v, j] * bit_v * bit_m
            #end for

            log_phi.append(energy)
        #end for

        # Collect pass: children before parents (parent index > child index
        # by construction of the elimination order).
        up_belief = [None] * num_cliques
        up_msg = [None] * num_cliques
        for i in range(num_cliques):
            k = len(cliques[i])
            belief = log_phi[i]
            for c in children[i]:
                belief = belief + _jt_embed(up_msg[c], k, sep_in_parent[c])
            #end for
            up_belief[i] = belief
            if parent[i] is not None:
                up_msg[i] = _jt_logsumexp(belief, k, sep_in_child[i])
            #end if
        #end for

        # Distribute pass: parents before children.
        full_belief = [None] * num_cliques
        for i in reversed(range(num_cliques)):
            p = parent[i]
            if p is None:
                full_belief[i] = up_belief[i]
                continue
            #end if
            kp = len(cliques[p])
            msg_up = _jt_embed(up_msg[i], kp, sep_in_parent[i])
            down = _jt_logsumexp(full_belief[p] - msg_up, kp, sep_in_parent[i])
            ki = len(cliques[i])
            full_belief[i] = up_belief[i] + _jt_embed(down, ki, sep_in_child[i])
        #end for

        # Read each variable's marginal off the clique that owns it.
        logits = torch.empty(T, B, N, device=device, dtype=dtype)
        for var in range(N):
            i = pos[var]
            sorted_vars = cliques[i]
            pos_v = sorted_vars.index(var)
            marg = _jt_logsumexp(full_belief[i], len(sorted_vars), [pos_v])
            logits[..., var] = marg[..., 1] - marg[..., 0]
        #end for

        return logits
    #end forward
#end ConstraintCRF

class CRFWrapper(nn.Module):
    """Wraps a frozen sequence model's per-node logits with a
    constraint-aware `ConstraintCRF` output layer.

    `seq_model_cls` is instantiated with `dropout=0.0` and then frozen (all
    of its parameters get `requires_grad_(False)`), so only the CRF's
    pairwise potentials are trained. All four forward inputs (`mis`,
    `spheres`, `edge_index`, `edge_type`) are passed straight through to
    `seq_model`, whose (T, B, S+M) output is treated as the CRF's unary
    potentials -- S+M (`num_nodes`) and the number of relation types
    (`num_relations`) are the CRF's hyperparameters.
    """

    def __init__(self, seq_model_cls, num_nodes, num_relations, **seq_model_kwargs):
        super().__init__()
        self.seq_model = seq_model_cls(dropout=0.0, **seq_model_kwargs)
        for p in self.seq_model.parameters():
            p.requires_grad_(False)
        #end for

        self.crf = ConstraintCRF(num_nodes, num_relations)
    #end __init__

    def forward(self, mis, spheres, edge_index, edge_type):
        unary = self.seq_model(mis, spheres, edge_index, edge_type)
        return self.crf(unary, edge_index, edge_type)
    #end forward
#end CRFWrapper

class RGCNConv(MessagePassing):
    r"""The relational graph convolutional operator from the `"Modeling
    Relational Data with Graph Convolutional Networks"
    <https://arxiv.org/abs/1703.06103>`_ paper

    .. math::
        \mathbf{x}^{\prime}_i = \mathbf{\Theta}_{\textrm{root}} \cdot
        \mathbf{x}_i + \sum_{r \in \mathcal{R}} \sum_{j \in \mathcal{N}_r(i)}
        \frac{1}{|\mathcal{N}_r(i)|} \mathbf{\Theta}_r \cdot \mathbf{x}_j,

    where :math:`\mathcal{R}` denotes the set of relations, *i.e.* edge types.
    Edge type needs to be a one-dimensional :obj:`torch.long` tensor which
    stores a relation identifier
    :math:`\in \{ 0, \ldots, |\mathcal{R}| - 1\}` for each edge.

    Args:
        in_channels (int): Size of each input sample.
        out_channels (int): Size of each output sample.
        num_relations (int): Number of relations.
        num_bases (int): Number of bases used for basis-decomposition.
        root_weight (bool, optional): If set to :obj:`False`, the layer will
            not add transformed root node features to the output.
            (default: :obj:`True`)
        bias (bool, optional): If set to :obj:`False`, the layer will not learn
            an additive bias. (default: :obj:`True`)
        **kwargs (optional): Additional arguments of
            :class:`torch_geometric.nn.conv.MessagePassing`.


    Credits:
    https://github.com/JinheonBaek/RGCN/tree/master
    """

    def __init__(self, in_channels, out_channels, num_relations, num_bases,
                 root_weight=True, bias=True, **kwargs):
        super(RGCNConv, self).__init__(aggr='mean', **kwargs)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_relations = num_relations
        self.num_bases = num_bases

        self.basis = nn.Parameter(torch.empty(num_bases, in_channels, out_channels))
        self.att = nn.Parameter(torch.empty(num_relations, num_bases))
        nn.init.xavier_uniform_(self.basis)
        nn.init.xavier_uniform_(self.att)

        if root_weight:
            self.root = nn.Parameter(torch.empty(in_channels, out_channels))
            nn.init.xavier_uniform_(self.root)
        else:
            self.register_parameter('root', None)
        #end if/else

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias', None)
        #end if/else
    #end __init__

    def forward(self, x, edge_index, edge_type, size=None):
        return self.propagate(edge_index, size=size, x=x, edge_type=edge_type)
    #end forward

    def message(self, x_j, edge_index_j, edge_type):
        w = torch.matmul(self.att, self.basis.view(self.num_bases, -1))

        w = w.view(self.num_relations, self.in_channels, self.out_channels)
        w = torch.index_select(w, 0, edge_type)
        out = torch.bmm(x_j.unsqueeze(1), w).squeeze(-2)

        return out 
    #end message

    def update(self, aggr_out, x):
        out = aggr_out
        if self.root is not None:
            out = out + torch.matmul(x, self.root)
        #end if

        if self.bias is not None:
            out = out + self.bias
        #end if

        return out
    #end update

    def __repr__(self):
        return '{}({}, {}, num_relations={})'.format(
            self.__class__.__name__, self.in_channels, self.out_channels,
            self.num_relations)
    #end __repr__
#end RGCNConv

class RGCN(torch.nn.Module):
    """
    Credits:
    https://github.com/JinheonBaek/RGCN/tree/master
    """
    # start_answers, matching_mask
    def __init__(self, num_relations, num_bases, input_size, dropout):
        super(RGCN, self).__init__()

        self.conv1 = RGCNConv(input_size, hidden_size, num_relations, num_bases=num_bases)
        self.conv2 = RGCNConv(hidden_size, input_size, num_relations, num_bases=num_bases)

        self.dropout_ratio = dropout
    #end __init__

    def forward(self, mis, spheres, edge_index, edge_type):
        spheres = model_spheres(spheres)
        entities = torch.concat([mis, spheres], dim = 0)
        x = torch.relu(self.conv1(entities, edge_index, edge_type))
        x = F.dropout(x, p = self.dropout_ratio, training = self.training)
        x = torch.relu(self.conv2(x, edge_index, edge_type))
        
        return x
    #end forward
#end RGCN

def batch_edge_graph(edge_index, edge_type, num_nodes, num_graphs):
    """Replicate a single graph's edge_index/edge_type for num_graphs batched
    graphs, offsetting node indices so that no cross-graph edges exist."""
    offsets = torch.arange(num_graphs, device=edge_index.device) * num_nodes
    # edge_index: (2, E), offsets: (num_graphs,)
    edge_indices = edge_index.unsqueeze(2) + offsets.view(1, 1, -1)  # (2, E, num_graphs)
    edge_indices = edge_indices.permute(0, 2, 1).reshape(2, -1)      # (2, num_graphs*E)
    edge_types = edge_type.unsqueeze(0).expand(num_graphs, -1).reshape(-1)
    return edge_indices, edge_types
#end batch_edge_graph

class RGCNBlock(nn.Module):
    """Two-layer RGCN building block with relu activations and dropout."""
    def __init__(self, num_relations, num_bases, in_size, hidden_size, out_size, dropout):
        super().__init__()
        self.layernorm1 = nn.LayerNorm((hidden_size,))
        self.conv1 = RGCNConv(in_size, hidden_size, num_relations, num_bases=num_bases)
        self.layernorm2 = nn.LayerNorm((hidden_size,))
        self.conv2 = RGCNConv(hidden_size, out_size, num_relations, num_bases=num_bases)
        self.dropout_ratio = dropout
    #end __init__

    def forward(self, x, edge_index, edge_type):
        z_1 = torch.tanh(self.conv1(x, edge_index, edge_type))
        z_1 = F.dropout(z_1, p=self.dropout_ratio, training=self.training)
        z_1 = self.layernorm1(z_1)
        x = z_1 + x

        z_2 = torch.tanh(self.conv2(x, edge_index, edge_type))
        z_2 = F.dropout(z_2, p=self.dropout_ratio, training=self.training)
        z_2 = self.layernorm2(z_2)
        x = z_2 + x

        return x
    #end forward
#end RGCNBlock

class RGCNOnlyModel(nn.Module):
    """Model 1: Replaces GRU with RGCN.  At each timestep the input is
    projected through a linear layer (separate for misconceptions and spheres),
    added to the previous hidden state, and the result is passed through a
    two-layer RGCN.  Predictions at timestep t are produced by an MLP applied
    to the hidden state from timestep t-1."""
    def __init__(self, num_relations, num_bases, dropout):
        super().__init__()
        mis_dynamic_size = MIS_INPUT_LENGTH - PROFILE_LENGTH
        sphere_dynamic_size = SPHERE_INPUT_LENGTH - PROFILE_LENGTH
        profile_size = PROFILE_LENGTH

        # Input projections (analogous to mGRU / sGRU)
        self.mis_linear = nn.Linear(mis_dynamic_size, HIDDEN_SHAPE)
        self.sphere_linear = nn.Linear(sphere_dynamic_size, HIDDEN_SHAPE)

        # Learned initial hidden state for all nodes
        self.h0 = nn.Parameter(torch.randn(NUM_MIS + NUM_SPHERE, HIDDEN_SHAPE))

        # Graph convolution
        self.rgcn = RGCNBlock(num_relations, num_bases, HIDDEN_SHAPE, HIDDEN_SHAPE, HIDDEN_SHAPE, dropout)

        # Misconception MLP head
        self.ml1 = nn.Linear(HIDDEN_SHAPE + profile_size, HIDDEN_SHAPE)
        self.mdropout = nn.Dropout(dropout)
        self.mlayernorm = nn.LayerNorm(HIDDEN_SHAPE)
        self.mout = nn.Linear(HIDDEN_SHAPE, 1)

        # Sphere MLP head
        self.sl1 = nn.Linear(HIDDEN_SHAPE + profile_size, HIDDEN_SHAPE)
        self.sdropout = nn.Dropout(dropout)
        self.slayernorm = nn.LayerNorm(HIDDEN_SHAPE)
        self.sout = nn.Linear(HIDDEN_SHAPE, 1)
    #end __init__

    def forward(self, mis, spheres, edge_index, edge_type):
        spheres = model_spheres(spheres)
        seq, batch = mis.shape[0], mis.shape[1]
        num_nodes = NUM_MIS + NUM_SPHERE

        # Separate profile / dynamic features
        mis_profile = mis[:, :, :, :PROFILE_LENGTH]       # (seq, batch, NUM_MIS, P)
        mis_dynamic = mis[:, :, :, PROFILE_LENGTH:]       # (seq, batch, NUM_MIS, D)
        sphere_profile = spheres[:, :, :, :PROFILE_LENGTH]
        sphere_dynamic = spheres[:, :, :, PROFILE_LENGTH:]

        # Batched graph edges (one copy per batch element)
        b_edge_index, b_edge_type = batch_edge_graph(
            edge_index, edge_type, num_nodes, batch)

        # Initial hidden state expanded to batch
        h = self.h0.unsqueeze(0).expand(batch, -1, -1)  # (batch, N, H)

        all_h = []  # collect hidden states for later prediction

        for t in range(seq):
            # Project inputs
            mis_inp = self.mis_linear(mis_dynamic[t])          # (batch, NUM_MIS, H)
            sphere_inp = self.sphere_linear(sphere_dynamic[t]) # (batch, NUM_SPHERE, H)

            # Add to previous hidden state
            h_in = torch.cat([
                h[:, :NUM_MIS] + mis_inp,
                h[:, NUM_MIS:] + sphere_inp
            ], dim=1)  # (batch, N, H)

            # RGCN update
            h = self.rgcn(
                h_in.reshape(batch * num_nodes, HIDDEN_SHAPE),
                b_edge_index, b_edge_type
            ).reshape(batch, num_nodes, HIDDEN_SHAPE)

            h = h + h_in

            all_h.append(h)
        #end for

        # (seq, batch, N, H)
        all_h = torch.stack(all_h, dim=0)

        # Predictions at t use hidden state from t-1; at t=0 use zeros
        h_shifted = torch.cat([
            torch.zeros(1, batch, num_nodes, HIDDEN_SHAPE, device=h.device),
            all_h[:-1]
        ], dim=0)

        h_mis = h_shifted[:, :, :NUM_MIS].reshape(seq, batch * NUM_MIS, HIDDEN_SHAPE)
        h_sphere = h_shifted[:, :, NUM_MIS:].reshape(seq, batch * NUM_SPHERE, HIDDEN_SHAPE)

        mis_profile_flat = mis_profile.reshape(seq, batch * NUM_MIS, PROFILE_LENGTH)
        sphere_profile_flat = sphere_profile.reshape(seq, batch * NUM_SPHERE, PROFILE_LENGTH)

        mis_aug = torch.cat([mis_profile_flat, h_mis], dim=2)
        sphere_aug = torch.cat([sphere_profile_flat, h_sphere], dim=2)

        mis_out = self.mout(self.mlayernorm(self.mdropout(torch.relu(self.ml1(mis_aug)))))
        sphere_out = self.sout(self.slayernorm(self.sdropout(torch.relu(self.sl1(sphere_aug)))))

        return torch.cat([
            mis_out.reshape(seq, batch, NUM_MIS),
            sphere_out.reshape(seq, batch, NUM_SPHERE)
        ], dim=2)
    #end forward
#end RGCNOnlyModel

class RGCNLSTMModel(nn.Module):
    """RGCN applied to raw inputs at every timestep, followed by a single LSTM
    over the resulting sequence.

    For each timestep the dynamic features are projected to HIDDEN_SHAPE and
    passed through a two-layer RGCN (mixing information across the item graph).
    The RGCN outputs for all timesteps are stacked into a (seq, batch*items, H)
    sequence and fed to a two-layer LSTM in one batched (cuDNN-fused) call.
    Predictions are produced by an MLP on the LSTM hidden states shifted one
    step into the past, augmented with causal self-attention (same pattern as
    GRUModel)."""

    def __init__(self, num_relations, num_bases, dropout):
        super().__init__()
        mis_dynamic_size = MIS_INPUT_LENGTH - PROFILE_LENGTH
        sphere_dynamic_size = SPHERE_INPUT_LENGTH - PROFILE_LENGTH
        profile_size = PROFILE_LENGTH

        self.mis_linear = nn.Linear(mis_dynamic_size, HIDDEN_SHAPE)
        self.sphere_linear = nn.Linear(sphere_dynamic_size, HIDDEN_SHAPE)

        self.rgcn = RGCNBlock(num_relations, num_bases, HIDDEN_SHAPE, HIDDEN_SHAPE, HIDDEN_SHAPE, dropout)

        self.mlstm = nn.GRU(HIDDEN_SHAPE, HIDDEN_SHAPE, num_layers=2,
                             dropout=dropout if dropout > 0 else 0.0)
        self.slstm = nn.GRU(HIDDEN_SHAPE, HIDDEN_SHAPE, num_layers=2,
                             dropout=dropout if dropout > 0 else 0.0)

        # Learned h0 for each GRU; shape (num_layers, H)
        self.m_lstm_h0 = nn.Parameter(torch.randn(2, HIDDEN_SHAPE))
        self.s_lstm_h0 = nn.Parameter(torch.randn(2, HIDDEN_SHAPE))

        self.m_attn = CausalDotProductAttention(HIDDEN_SHAPE, dropout)
        self.s_attn = CausalDotProductAttention(HIDDEN_SHAPE, dropout)

        self.ml1 = nn.Linear(2 * HIDDEN_SHAPE + profile_size, HIDDEN_SHAPE)
        self.mdropout = nn.Dropout(dropout)
        self.mlayernorm = nn.LayerNorm(HIDDEN_SHAPE)
        self.mout = nn.Linear(HIDDEN_SHAPE, 1)

        self.sl1 = nn.Linear(2 * HIDDEN_SHAPE + profile_size, HIDDEN_SHAPE)
        self.sdropout = nn.Dropout(dropout)
        self.slayernorm = nn.LayerNorm(HIDDEN_SHAPE)
        self.sout = nn.Linear(HIDDEN_SHAPE, 1)
    #end __init__

    def forward(self, mis, spheres, edge_index, edge_type):
        spheres = model_spheres(spheres)
        seq, batch = mis.shape[0], mis.shape[1]
        num_nodes = NUM_MIS + NUM_SPHERE

        mis_profile = mis[:, :, :, :PROFILE_LENGTH].reshape(seq, batch * NUM_MIS, -1)
        mis_dynamic = mis[:, :, :, PROFILE_LENGTH:]
        sphere_profile = spheres[:, :, :, :PROFILE_LENGTH].reshape(seq, batch * NUM_SPHERE, -1)
        sphere_dynamic = spheres[:, :, :, PROFILE_LENGTH:]

        b_edge_index, b_edge_type = batch_edge_graph(
            edge_index, edge_type, num_nodes, batch)

        # Apply RGCN to projected inputs at every timestep
        rgcn_seq = []
        for t in range(seq):
            mis_inp = self.mis_linear(mis_dynamic[t])           # (batch, NUM_MIS, H)
            sphere_inp = self.sphere_linear(sphere_dynamic[t])  # (batch, NUM_SPHERE, H)
            combined = torch.cat([mis_inp, sphere_inp], dim=1)  # (batch, N, H)

            rgcn_out = self.rgcn(
                combined.reshape(batch * num_nodes, HIDDEN_SHAPE),
                b_edge_index, b_edge_type
            ).reshape(batch, num_nodes, HIDDEN_SHAPE)

            rgcn_seq.append(rgcn_out)
        #end for

        rgcn_seq = torch.stack(rgcn_seq, dim=0)  # (seq, batch, N, H)
        mis_rgcn = rgcn_seq[:, :, :NUM_MIS].reshape(seq, batch * NUM_MIS, HIDDEN_SHAPE)
        sphere_rgcn = rgcn_seq[:, :, NUM_MIS:].reshape(seq, batch * NUM_SPHERE, HIDDEN_SHAPE)

        # Feed full RGCN-encoded sequence to GRU in one batched call
        m_h0 = self.m_lstm_h0.unsqueeze(1).expand(-1, batch * NUM_MIS, -1).contiguous()
        s_h0 = self.s_lstm_h0.unsqueeze(1).expand(-1, batch * NUM_SPHERE, -1).contiguous()

        mis_hidden, _ = self.mlstm(mis_rgcn, m_h0)
        sphere_hidden, _ = self.slstm(sphere_rgcn, s_h0)

        # Shift: predictions at t use hidden state from t-1; t=0 uses last-layer init
        mis_hidden = torch.cat([m_h0[-1:], mis_hidden[:-1]], dim=0)
        sphere_hidden = torch.cat([s_h0[-1:], sphere_hidden[:-1]], dim=0)

        mis_hidden = torch.cat([mis_hidden, self.m_attn(mis_hidden)], dim=-1)
        sphere_hidden = torch.cat([sphere_hidden, self.s_attn(sphere_hidden)], dim=-1)

        mis_aug = torch.cat([mis_profile, mis_hidden], dim=2)
        sphere_aug = torch.cat([sphere_profile, sphere_hidden], dim=2)

        mis_out = self.mout(self.mlayernorm(self.mdropout(torch.relu(self.ml1(mis_aug)))))
        sphere_out = self.sout(self.slayernorm(self.sdropout(torch.relu(self.sl1(sphere_aug)))))

        return torch.cat([
            mis_out.reshape(seq, batch, NUM_MIS),
            sphere_out.reshape(seq, batch, NUM_SPHERE)
        ], dim=2)
    #end forward
#end RGCNLSTMModel

class xKTGNNOutModel(nn.Module):
    """Model 3: GRU followed by RGCN at the output stage (replacing the MLP).
    The GRU processes the full sequence as in GRUModel.  Instead of the MLP,
    the shifted hidden states are passed through a two-layer RGCN, and separate
    logistic-regression heads produce misconception / sphere predictions."""
    def __init__(self, num_relations, num_bases, dropout):
        super().__init__()
        mis_dynamic_size = MIS_INPUT_LENGTH - PROFILE_LENGTH
        sphere_dynamic_size = SPHERE_INPUT_LENGTH - PROFILE_LENGTH

        self.mgru = nn.GRU(mis_dynamic_size, HIDDEN_SHAPE, num_layers=2,
                           dropout=dropout if dropout > 0 else 0.0)
        self.sgru = nn.GRU(sphere_dynamic_size, HIDDEN_SHAPE, num_layers=2,
                           dropout=dropout if dropout > 0 else 0.0)

        self.hm0 = nn.Parameter(torch.randn(2, HIDDEN_SHAPE))
        self.hs0 = nn.Parameter(torch.randn(2, HIDDEN_SHAPE))

        self.rgcn = RGCNConv(HIDDEN_SHAPE, HIDDEN_SHAPE, num_relations, num_bases = num_bases)

        self.dropout = nn.Dropout(dropout)

        # Logistic-regression heads (one linear layer each)
        self.mout = nn.Linear(HIDDEN_SHAPE, 1)
        self.sout = nn.Linear(HIDDEN_SHAPE, 1)
    #end __init__

    def forward(self, mis, spheres, edge_index, edge_type):
        spheres = model_spheres(spheres)
        seq, batch = mis.shape[0], mis.shape[1]
        num_nodes = NUM_MIS + NUM_SPHERE

        # Dynamic features only (no profile needed -- MLP is replaced)
        mis_dynamic = mis[:, :, :, PROFILE_LENGTH:].reshape(seq, batch * NUM_MIS, -1)
        sphere_dynamic = spheres[:, :, :, PROFILE_LENGTH:].reshape(seq, batch * NUM_SPHERE, -1)

        # Run GRUs over the full sequence
        mis_hidden, _ = self.mgru(
            mis_dynamic,
            self.hm0.unsqueeze(1).expand(-1, batch * NUM_MIS, -1).contiguous())
        sphere_hidden, _ = self.sgru(
            sphere_dynamic,
            self.hs0.unsqueeze(1).expand(-1, batch * NUM_SPHERE, -1).contiguous())

        # Shift: predictions at t use hidden from t-1
        mis_hidden = torch.cat([
            torch.zeros(1, mis_hidden.shape[1], HIDDEN_SHAPE, device=mis.device),
            mis_hidden[:-1]
        ], dim=0)
        sphere_hidden = torch.cat([
            torch.zeros(1, sphere_hidden.shape[1], HIDDEN_SHAPE, device=mis.device),
            sphere_hidden[:-1]
        ], dim=0)

        # Reshape to (seq, batch, NUM, H) then combine for RGCN
        mis_r = mis_hidden.reshape(seq, batch, NUM_MIS, HIDDEN_SHAPE)
        sphere_r = sphere_hidden.reshape(seq, batch, NUM_SPHERE, HIDDEN_SHAPE)
        combined = torch.cat([mis_r, sphere_r], dim=2)  # (seq, batch, N, H)

        # Batch the graph for all seq*batch independent graphs
        b_edge_index, b_edge_type = batch_edge_graph(
            edge_index, edge_type, num_nodes, seq * batch)

        rgcn_out = torch.relu(self.rgcn(
            combined.reshape(seq * batch * num_nodes, HIDDEN_SHAPE),
            b_edge_index, b_edge_type
        ))
        
        rgcn_out = self.dropout(rgcn_out).reshape(seq, batch, num_nodes, HIDDEN_SHAPE)

        # Logistic regression on RGCN output
        mis_out = self.mout(rgcn_out[:, :, :NUM_MIS])        # (seq, batch, NUM_MIS, 1)
        sphere_out = self.sout(rgcn_out[:, :, NUM_MIS:])     # (seq, batch, NUM_SPHERE, 1)

        return torch.cat([
            mis_out.squeeze(-1),
            sphere_out.squeeze(-1)
        ], dim=2)
    #end forward
#end xKTGNNOutModel

# ---------------------------------------------------------------------------
# xKTGNNModel and its building blocks: assistments_model.xKTGNNModel (dense
# RGCN, per-example global student node, truncated BPTT, and all of its
# options) ported to this dataset's two node types. Copied rather than
# imported, like assistments_model.py/junyi_model.py, so each dataset's model
# module stays self-contained. The dense RGCN classes are prefixed Dense so
# they don't clash with the PyG RGCNConv/RGCNBlock above, which
# RGCNOnlyModel/RGCNLSTMModel/xKTGNNOutModel still use.
# ---------------------------------------------------------------------------

# Per-node feature layout of mis/sphere<FT_EXTENSION>.pkl (see
# generate_xktsim.build_inputs and gkt.py's *_FEATURE constants): both start
# with the STUDENT_PROFILE_SIZE student profile features (rol (2), cre_om
# (2)), constant over time and nodes. After them, a sphere has [exposure,
# feedback, displayed, asked (SPHERE_ASKED_FEATURE, student_gru only)] and
# a misconception [its sphere's feedback,
# displayed, asked]. xKTGNNModel never feeds the profile to its GRUs;
# PROFILE_LENGTH is how many of the profile features are concatenated onto
# the MLP head's input.
STUDENT_PROFILE_SIZE = 4
MIS_FEEDBACK_FEATURE = 4
SPHERE_FEEDBACK_FEATURE = 5

# Features student_gru sees per node: displayed and asked. A sphere's asked
# is SPHERE_ASKED_FEATURE, which no other part of the model sees.
STUDENT_MIS_FEATURES = [5, 6]
STUDENT_SPHERE_FEATURES = [6, SPHERE_ASKED_FEATURE]

# Width of student_gru's per-step input: every node's STUDENT_*_FEATURES,
# flattened (see xKTGNNModel.hidden_states).
STUDENT_INPUT_SIZE = NUM_MIS * len(STUDENT_MIS_FEATURES) \
    + NUM_SPHERE * len(STUDENT_SPHERE_FEATURES)

# Default truncated BPTT window for xKTGNNModel's sequential GRUCell+RGCN
# recurrence (bptt_steps, see --bptt): the carried hidden state is detached
# every this-many timesteps.
TRUNCATED_BPTT_STEPS = 10

# Relation types the RGCN adds on top of the input graph's for the
# per-example global node: topic -> global (the read-out) and global -> topic
# (the broadcast). See build_relation_adjacency_with_global_node.
GLOBAL_RELATIONS = 2

# xKTGNNModel's concepts modes (--with-concepts): "gru" concatenates the
# per-node embeddings onto the GRU input, "mlp" a feedback embedding onto the
# prediction head's input. See xKTGNNModel's docstring.
CONCEPT_MODES = ("gru", "mlp")


def build_relation_adjacency(edge_index, edge_type, num_nodes, num_relations, dtype):
    """Dense (num_relations, num_nodes, num_nodes) adjacency built from a
    static edge list: relation_adjacency[r, i, u] = 1 iff there is an edge
    u -> i of relation r. The graph is small and identical for every batch
    element and timestep, so one dense adjacency shared by the whole batch is
    far cheaper than replicating the edge list per batch element
    (batch_edge_graph)."""
    relation_adjacency = torch.zeros(num_relations, num_nodes, num_nodes,
                                      dtype=dtype, device=edge_index.device)
    src, dst = edge_index[0], edge_index[1]
    relation_adjacency[edge_type, dst, src] = 1
    return relation_adjacency
#end build_relation_adjacency


def build_relation_adjacency_with_global_node(edge_index, edge_type, num_nodes,
                                              num_relations, dtype, out_global=True,
                                              in_global=False):
    """build_relation_adjacency plus one extra "global" node, index
    num_nodes, joined to every other node by GLOBAL_RELATIONS new relation
    types: num_relations for node -> global (the read-out, present under
    in_global) and num_relations + 1 for global -> node (the broadcast,
    present under out_global). The relation count is the same either way; a
    disabled direction's relation just has no edges.

    The adjacency is applied to each batch element separately, so batch
    element b's global node only ever exchanges messages with batch element
    b's nodes."""
    relation_adjacency = torch.zeros(num_relations + GLOBAL_RELATIONS, num_nodes + 1, num_nodes + 1,
                                      dtype=dtype, device=edge_index.device)
    src, dst = edge_index[0], edge_index[1]
    relation_adjacency[edge_type, dst, src] = 1

    global_node = num_nodes
    if in_global:
        relation_adjacency[num_relations, global_node, :num_nodes] = 1
    #end if
    if out_global:
        relation_adjacency[num_relations + 1, :num_nodes, global_node] = 1
    #end if

    return relation_adjacency
#end build_relation_adjacency_with_global_node


class DenseRGCNConv(nn.Module):
    r"""The relational graph convolutional operator from the `"Modeling
    Relational Data with Graph Convolutional Networks"
    <https://arxiv.org/abs/1703.06103>`_ paper, computed densely: each
    relation's neighbor features are aggregated first via a dense adjacency
    matmul, then that relation's weight matrix is applied once to the
    aggregate -- mathematically identical to the per-edge formulation of
    RGCNConv above, but far cheaper on a small graph shared by the batch.

    full_gnn (see --full-gnn) drops the basis decomposition: each relation
    gets its own unconstrained (in_channels, out_channels) matrix instead of
    a num_bases-term combination of a shared basis (num_bases is ignored).
    """

    def __init__(self, in_channels, out_channels, num_relations, num_bases,
                 root_weight=True, bias=True, full_gnn=False):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_relations = num_relations
        self.num_bases = num_bases
        self.full_gnn = full_gnn

        if full_gnn:
            self.weight = nn.Parameter(torch.empty(num_relations, in_channels, out_channels))
            nn.init.xavier_uniform_(self.weight)
            self.register_parameter('basis', None)
            self.register_parameter('att', None)
        else:
            self.register_parameter('weight', None)
            self.basis = nn.Parameter(torch.empty(num_bases, in_channels, out_channels))
            self.att = nn.Parameter(torch.empty(num_relations, num_bases))
            nn.init.xavier_uniform_(self.basis)
            nn.init.xavier_uniform_(self.att)
        #end if/else

        if root_weight:
            self.root = nn.Parameter(torch.empty(in_channels, out_channels))
            nn.init.xavier_uniform_(self.root)
        else:
            self.register_parameter('root', None)
        #end if/else

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias', None)
        #end if/else
    #end __init__

    def forward(self, x, relation_adjacency, send_mask=None):
        """x: (batch, num_nodes, in_channels). relation_adjacency:
        (num_relations, num_nodes, num_nodes), shared by the whole batch.

        send_mask: optional (batch, num_nodes, 1) 0/1 tensor (see --local).
        Where 0, that node sends no message to any neighbor, but it still
        aggregates what it is sent, and its root term uses its unmasked x.

        Incoming messages are averaged over each relation's (sending)
        neighbors, then over the relations that sent the node anything, so
        each relation type carries equal weight into a node however many
        edges it has."""
        batch, num_nodes, _ = x.shape

        x_send = x if send_mask is None else x * send_mask

        X = x_send.transpose(0, 1).reshape(num_nodes, batch * self.in_channels)

        C = torch.matmul(relation_adjacency, X)  # (num_relations, num_nodes, batch * in_channels)
        C = C.view(self.num_relations, num_nodes, batch, self.in_channels)

        if send_mask is None:
            in_degree = relation_adjacency.sum(dim=-1, keepdim=True)
        else:
            in_degree = torch.matmul(relation_adjacency, send_mask.squeeze(-1).t())
        #end if/else

        C = C / in_degree.clamp(min=1).unsqueeze(-1)
        active_relations = (in_degree > 0).sum(dim=0).clamp(min=1).unsqueeze(-1).to(C.dtype)

        if self.full_gnn:
            w = self.weight
        else:
            w = torch.matmul(self.att, self.basis.view(self.num_bases, -1))
            w = w.view(self.num_relations, self.in_channels, self.out_channels)
        #end if/else

        messages = torch.bmm(
            C.reshape(self.num_relations, num_nodes * batch, self.in_channels), w
        )  # (num_relations, num_nodes * batch, out_channels)
        messages = messages.view(self.num_relations, num_nodes, batch, self.out_channels).sum(dim=0) / active_relations

        out = messages.transpose(0, 1)  # (batch, num_nodes, out_channels)

        if self.root is not None:
            out = out + torch.matmul(x, self.root)
        #end if

        if self.bias is not None:
            out = out + self.bias
        #end if

        return out
    #end forward

    def __repr__(self):
        return '{}({}, {}, num_relations={}, {})'.format(
            self.__class__.__name__, self.in_channels, self.out_channels,
            self.num_relations,
            'full_gnn=True' if self.full_gnn else 'num_bases={}'.format(self.num_bases))
    #end __repr__
#end DenseRGCNConv


class DenseRGCNBlock(nn.Module):
    """num_layers-layer (see --gnn-layers) DenseRGCNConv block with tanh
    activations, dropout, residual connections (skipped where a layer's
    input and output widths differ) and post-norm LayerNorm."""

    def __init__(self, num_relations, num_bases, in_size, hidden_size, out_size, dropout,
                 full_gnn=False, num_layers=2):
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"DenseRGCNBlock needs at least one layer, got num_layers={num_layers}")
        #end if
        self.num_layers = num_layers
        for i in range(num_layers):
            layer_in = in_size if i == 0 else hidden_size
            layer_out = out_size if i == num_layers - 1 else hidden_size
            setattr(self, f"layernorm{i + 1}", nn.LayerNorm(layer_out))
            setattr(self, f"conv{i + 1}", DenseRGCNConv(layer_in, layer_out, num_relations, num_bases=num_bases,
                                                        full_gnn=full_gnn))
        #end for
        self.dropout_ratio = dropout
    #end __init__

    def forward(self, x, relation_adjacency, send_mask=None):
        """send_mask: optional (batch, num_nodes, 1), applied to every conv
        -- see DenseRGCNConv.forward."""
        for i in range(self.num_layers):
            z = torch.tanh(getattr(self, f"conv{i + 1}")(x, relation_adjacency, send_mask))
            z = F.dropout(z, p=self.dropout_ratio, training=self.training)
            if z.shape == x.shape:
                z = z + x
            #end if
            x = getattr(self, f"layernorm{i + 1}")(z)
        #end for

        return x
    #end forward
#end DenseRGCNBlock


class MultiGRU(nn.Module):
    """Drop-in replacement for nn.GRUCell holding two GRUCells, "update" and
    "maintain", dispatched per node on whether that node was active this
    timestep (activity > 0 -> update cell, else maintain cell). See
    --multiple-gru."""

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.update_cell = nn.GRUCell(input_size, hidden_size)
        self.maintain_cell = nn.GRUCell(input_size, hidden_size)
    #end __init__

    def forward(self, x, h, activity):
        """x: (N, input_size), h: (N, hidden_size), activity: (N, 1)."""
        update_mask = activity > 0

        update_out = self.update_cell(x, h)
        maintain_out = self.maintain_cell(x, h)

        return torch.where(update_mask, update_out, maintain_out)
    #end forward
#end MultiGRU


class MultiGRUSeq(nn.Module):
    """Drop-in replacement for a (seq-first) nn.GRU built from MultiGRU
    cells, one per layer, stepped in Python since the cell used changes per
    node and timestep. Matches nn.GRU's num_layers/dropout semantics."""

    def __init__(self, input_size, hidden_size, num_layers=1, dropout=0.0):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        self.layers = nn.ModuleList([
            MultiGRU(input_size if i == 0 else hidden_size, hidden_size) for i in range(num_layers)
        ])
    #end __init__

    def forward(self, x, h0, activity):
        """x: (seq, N, input_size). h0: (num_layers, N, hidden_size).
        activity: (seq, N, 1). Returns (output, h_n) like nn.GRU."""
        layer_in = x
        h_n = []
        for i, cell in enumerate(self.layers):
            h = h0[i]
            outs = []
            for t in range(x.shape[0]):
                h = cell(layer_in[t], h, activity[t])
                outs.append(h)
            #end for
            layer_in = torch.stack(outs, dim=0)
            h_n.append(h)

            if i < self.num_layers - 1:
                layer_in = F.dropout(layer_in, p=self.dropout, training=self.training)
            #end if
        #end for
        return layer_in, torch.stack(h_n, dim=0)
    #end forward
#end MultiGRUSeq


def _run_truncated(rnn, x, h, bptt_steps, activity=None):
    """Runs the seq-first rnn (nn.GRU, or MultiGRUSeq when activity is
    given) over x from initial state h in segments of bptt_steps timesteps,
    detaching the hidden state between them, so no gradient reaches further
    back than bptt_steps through it. Returns (out, h_n) like nn.GRU."""
    seq = x.shape[0]
    outs = []
    for start in range(0, seq, bptt_steps):
        steps = slice(start, start + bptt_steps)
        if activity is not None:
            out, h = rnn(x[steps], h, activity[steps])
        else:
            out, h = rnn(x[steps], h)
        #end if/else
        outs.append(out)
        if start + bptt_steps < seq:
            h = h.detach()
        #end if
    #end for
    return torch.cat(outs, dim=0), h
#end _run_truncated


def node_activity(mis, spheres):
    """(..., NUM_MIS + NUM_SPHERE) bool, misconceptions first: whether each
    node had any interaction at that timestep, i.e. any of its post-profile
    features is nonzero. This data's analogue of ASSISTments' exposure > 0
    (a sphere's exposure feature alone would never mark a misconception
    active), used by --multiple-gru, --local and --with-concepts."""
    return torch.cat([
        (mis[..., STUDENT_PROFILE_SIZE:] != 0).any(dim=-1),
        (spheres[..., STUDENT_PROFILE_SIZE:] != 0).any(dim=-1),
    ], dim=-1)
#end node_activity


def node_feedback(mis, spheres):
    """(..., NUM_MIS + NUM_SPHERE) bool, misconceptions first: whether each
    node's feedback feature is set at that timestep. This data has no
    correctness feature, so feedback stands in for ASSISTments' `correct`
    under --no-feedback and --with-concepts."""
    return torch.cat([
        mis[..., MIS_FEEDBACK_FEATURE] > 0,
        spheres[..., SPHERE_FEEDBACK_FEATURE] > 0,
    ], dim=-1)
#end node_feedback


def last_feedback(active, feedback):
    """(seq, batch, num_nodes) bool: element t is whether the node's most
    recent active step over 0..t had feedback, carried forward until it is
    next active (False before its first active step). active/feedback:
    (seq, batch, num_nodes) bool."""
    steps = torch.arange(active.shape[0], device=active.device).view(-1, 1, 1)
    # Index of the latest active step at or before each step, -1 if none yet.
    last_step = torch.where(active, steps, -1).cummax(dim=0).values
    filled = feedback.gather(0, last_step.clamp(min=0))
    return filled & (last_step >= 0)
#end last_feedback


class _NodeBranch(nn.Module):
    """One node type's (misconceptions' or spheres') half of xKTGNNModel:
    its per-node GRU stack and its MLP prediction head. Kept separate per
    type, as in the original mgru/sgru and ml1/sl1 split, since the two
    types' input features mean different things.

    The GRU stack is gru_layers (--gru-layers) deep in total: every layer
    but the last never sees the RGCN feedback, so they are one batched
    gru_l0 (gru_layers - 1 layers) run over the whole sequence up front; the
    last is gru_l1, the sequential cell inside xKTGNNModel's timestep loop.
    With gru_layers == 1 there is no gru_l0 and gru_l1 reads the input
    directly. Under multiple_gru (--multiple-gru) the cells are MultiGRUs.

    The head is mlp_layers (--mlp-layers) deep: mlp_layers - 1 hidden layers
    (Linear -> relu -> dropout -> LayerNorm), then `out`'s collapse to a
    scalar logit."""

    def __init__(self, input_size, hidden_size, head_input_size, gru_layers, mlp_layers,
                 multiple_gru, dropout):
        super().__init__()
        if gru_layers < 1:
            raise ValueError(f"gru_layers must be at least 1, got {gru_layers}")
        #end if
        if mlp_layers < 1:
            raise ValueError(f"mlp_layers must be at least 1, got {mlp_layers}")
        #end if
        self.multiple_gru = multiple_gru

        if gru_layers > 1:
            l0_layers = gru_layers - 1
            # nn.GRU's dropout only acts between its own layers.
            l0_dropout = dropout if l0_layers > 1 else 0.0
            self.gru_l0 = (MultiGRUSeq if multiple_gru else nn.GRU)(
                input_size, hidden_size, num_layers=l0_layers, dropout=l0_dropout)
            self.l0_init = nn.Parameter(torch.randn(l0_layers, hidden_size))
            l1_input_size = hidden_size
        else:
            self.register_module("gru_l0", None)
            self.register_parameter("l0_init", None)
            l1_input_size = input_size
        #end if/else
        self.inter_dropout = nn.Dropout(dropout)  # applied between l0 output and l1 cell

        self.gru_l1 = MultiGRU(l1_input_size, hidden_size) if multiple_gru \
            else nn.GRUCell(l1_input_size, hidden_size)
        self.l1_init = nn.Parameter(torch.randn(hidden_size))

        self.head_dropout = nn.Dropout(dropout)
        self.head_linears = nn.ModuleList()
        self.head_layernorms = nn.ModuleList()
        in_size = head_input_size
        for _ in range(mlp_layers - 1):
            self.head_linears.append(nn.Linear(in_size, hidden_size))
            self.head_layernorms.append(nn.LayerNorm(hidden_size))
            in_size = hidden_size
        #end for
        self.out = nn.Linear(in_size, 1)
    #end __init__

    def run_l0(self, l0_in, activity, bptt_steps):
        """l0_in: (seq, N, input_size), activity: (seq, N, 1). Returns (out,
        raw): gru_l1's per-step input (gru_l0's output after inter_dropout,
        or l0_in itself without gru_l0) and gru_l0's output before
        inter_dropout (--add-first's addend). gru_l0 is run with truncated
        BPTT on the same schedule as the sequential layer."""
        if self.gru_l0 is None:
            return l0_in, l0_in
        #end if
        h0 = self.l0_init.unsqueeze(1).expand(-1, l0_in.shape[1], -1).contiguous()
        raw, _ = _run_truncated(self.gru_l0, l0_in, h0, bptt_steps,
                                activity if self.multiple_gru else None)
        return self.inter_dropout(raw), raw
    #end run_l0

    def step(self, x, h, activity):
        """One gru_l1 step. x: (N, l1_input_size), h: (N, H), activity: (N, 1)."""
        if self.multiple_gru:
            return self.gru_l1(x, h, activity)
        #end if
        return self.gru_l1(x, h)
    #end step

    def head(self, x):
        """(..., head_input_size) -> (..., 1) logits."""
        for linear, layernorm in zip(self.head_linears, self.head_layernorms):
            x = layernorm(self.head_dropout(torch.relu(linear(x))))
        #end for
        return self.out(x)
    #end head
#end _NodeBranch


class xKTGNNModel(nn.Module):
    """Model 2: GRU with an RGCN interleaved at every timestep -- the
    two-node-type (misconception + sphere) counterpart of
    assistments_model.xKTGNNModel, with all of its options.

    Each node type has its own GRU stack and MLP head (_NodeBranch). The
    layers below the last never receive RGCN feedback, so they run up front
    over the whole sequence in one batched call; only the last layer
    (GRUCell) runs inside the sequential loop. At each step the last cells
    update the misconception and sphere hidden states, the RGCN processes
    all nodes jointly (plus the global node, below), and its output becomes
    the cells' hidden state for the next step. The carried state is detached
    every bptt_steps (--bptt) steps.

    A per-example "global" student node is joined to every node by its own
    relation types, one per direction (out_global/in_global, see
    build_relation_adjacency_with_global_node). Its RGCN input row is
    student_gru's update of its previous RGCN output (h_global_init at t=0)
    on that step's flattened displayed/asked features of every node
    (STUDENT_MIS_FEATURES/STUDENT_SPHERE_FEATURES). no_global
    (--no-global) removes it entirely, and the head reads the student
    profile vector (all STUDENT_PROFILE_SIZE features, none under
    no_profile) in the global vector's place.

    Predictions at t are produced by each type's MLP head from step t-1's
    state; the head's input per node is
        [student profile (PROFILE_LENGTH features) | RGCN hidden state |
         global vector, or under no_global the student profile vector |
         feedback embedding (concepts="mlp")].
    The GRUs never see the profile: it is always split off their input.

    Options (see the matching command-line flags in add_xktgnn_args):
      - local: each step, only active nodes (node_activity) and the global
        node send RGCN messages; active nodes, their graph neighbors and the
        global node are updated; every other node's state is held.
      - multiple_gru: the GRUs dispatch per node between an update and a
        maintain cell on its activity (MultiGRU/MultiGRUSeq).
      - out_bias: a per-node scalar added to the head's output.
      - full_gnn: an unconstrained weight per relation instead of the basis
        decomposition (DenseRGCNConv).
      - no_feedback: zero the feedback feature in the GRU input (this data's
        analogue of ASSISTments' --no-correct; see node_feedback).
        The concept embeddings still see it (student_gru never does).
      - concepts: "gru" concatenates a per-node embedding onto the GRU
        input each step -- the node's feedback embedding if it was active
        with feedback, its active embedding if active without, its concept
        embedding otherwise. "mlp" concatenates its feedback embedding onto
        the head's input where its most recent active step before t had
        feedback, zeros elsewhere (last_feedback).
      - gru_layers/gnn_layers/mlp_layers: depths of the GRU stack, RGCN
        block and head.
      - add_first: add the (t-1 shifted) first GRU stage's raw output to the
        RGCN state the head reads. Needs gru_layers >= 2.
      - no_profile: drop the STUDENT_PROFILE_SIZE student profile features
        from the head's input too, so the model sees no profile at all. Set
        by the scripts' --no-profile, not add_xktgnn_args.
    """

    def __init__(self, num_relations, num_bases, dropout, use_compile=True,
                 bptt_steps=TRUNCATED_BPTT_STEPS, local=False, multiple_gru=False,
                 out_bias=False, full_gnn=False, hidden_size=HIDDEN_SHAPE,
                 out_global=True, in_global=False, no_feedback=False,
                 concepts=None, gru_layers=2, gnn_layers=2, mlp_layers=2,
                 add_first=False, no_global=False, no_profile=False):
        super().__init__()

        if concepts not in (None,) + CONCEPT_MODES:
            raise ValueError(f"concepts must be one of {(None,) + CONCEPT_MODES}, got {concepts!r}")
        #end if
        if add_first and gru_layers < 2:
            raise ValueError(f"add_first requires gru_layers >= 2, got {gru_layers}")
        #end if

        num_nodes = NUM_MIS + NUM_SPHERE
        self.num_relations = num_relations
        self.bptt_steps = bptt_steps
        self.local = local
        self.multiple_gru = multiple_gru
        self.hidden_size = hidden_size
        self.out_global = out_global
        self.in_global = in_global
        self.no_feedback = no_feedback
        self.concepts = concepts
        self.add_first = add_first
        self.no_global = no_global
        self.no_profile = no_profile

        # The STUDENT_PROFILE_SIZE profile features never reach the GRU
        # input. The first PROFILE_LENGTH go to the head (none under
        # no_profile).
        self.head_profile_length = 0 if no_profile else PROFILE_LENGTH
        self.gru_input_start = STUDENT_PROFILE_SIZE

        # The global vector's slot in the head input: the student profile
        # vector under no_global (empty if no_profile too).
        self.head_global_size = (0 if no_profile else STUDENT_PROFILE_SIZE) if no_global else hidden_size

        # [profile | RGCN state | global vector or profile vector | feedback embedding], see the docstring.
        self.head_input_size = self.head_profile_length + self.head_global_size \
            + (1 + (1 if concepts == "mlp" else 0)) * hidden_size
        concept_input_size = hidden_size if concepts == "gru" else 0

        self.mis_branch = _NodeBranch(
            MIS_INPUT_LENGTH - self.gru_input_start + concept_input_size, hidden_size, self.head_input_size,
            gru_layers, mlp_layers, multiple_gru, dropout)
        self.sphere_branch = _NodeBranch(
            SPHERE_INPUT_LENGTH - self.gru_input_start + concept_input_size, hidden_size, self.head_input_size,
            gru_layers, mlp_layers, multiple_gru, dropout)

        # Per-node embedding tables, misconceptions first (see concepts).
        if concepts == "gru":
            self.concept_embedding = nn.Embedding(num_nodes, hidden_size)
            self.active_embedding = nn.Embedding(num_nodes, hidden_size)
        #end if
        if concepts is not None:
            self.feedback_embedding = nn.Embedding(num_nodes, hidden_size)
        #end if

        if no_global:
            self.register_parameter("h_global_init", None)
            self.register_module("student_gru", None)
        else:
            self.h_global_init = nn.Parameter(torch.randn(hidden_size))
            self.student_gru = nn.GRUCell(STUDENT_INPUT_SIZE, hidden_size)
        #end if/else

        self.rgcn = DenseRGCNBlock(num_relations + (0 if no_global else GLOBAL_RELATIONS), num_bases,
                                   hidden_size, hidden_size, hidden_size, dropout,
                                   full_gnn=full_gnn, num_layers=gnn_layers)

        if out_bias:
            self.out_bias = nn.Parameter(torch.zeros(num_nodes))
        else:
            self.register_parameter("out_bias", None)
        #end if/else

        # Compile only the per-timestep step, not the whole forward: the
        # timestep loop is plain Python, so compiling forward would unroll
        # it into one huge graph. _step's graph is reused every timestep.
        self._step = torch.compile(self._step, dynamic=True) if use_compile else self._step
    #end __init__

    def _step(self, l0_mis_t, l0_sphere_t, h_nodes, h_global, student_in_t, activity_t,
              relation_adjacency, update_mask=None, send_mask=None):
        """One sequential timestep. h_nodes: (batch, num_nodes, H), the
        previous step's node states, misconceptions first. h_global: (batch,
        H) or None under no_global. student_in_t: (batch,
        STUDENT_INPUT_SIZE) or None. activity_t: (batch, num_nodes, 1) float
        (MultiGRU's dispatch). update_mask: optional (batch, num_nodes, 1)
        bool, where False the node keeps its h_nodes state (--local).
        send_mask: optional (batch, num_nodes [+ 1], 1), see DenseRGCNConv.
        Returns (h_nodes_new, h_global_new)."""
        batch = h_nodes.shape[0]
        num_nodes = NUM_MIS + NUM_SPHERE
        H = self.hidden_size

        h_mis = self.mis_branch.step(
            l0_mis_t, h_nodes[:, :NUM_MIS].reshape(batch * NUM_MIS, H),
            activity_t[:, :NUM_MIS].reshape(batch * NUM_MIS, 1))
        h_sphere = self.sphere_branch.step(
            l0_sphere_t, h_nodes[:, NUM_MIS:].reshape(batch * NUM_SPHERE, H),
            activity_t[:, NUM_MIS:].reshape(batch * NUM_SPHERE, 1))

        rgcn_in = torch.cat([h_mis.view(batch, NUM_MIS, H), h_sphere.view(batch, NUM_SPHERE, H)], dim=1)
        if not self.no_global:
            h_student = self.student_gru(student_in_t, h_global)  # (batch, H)
            rgcn_in = torch.cat([rgcn_in, h_student.unsqueeze(1)], dim=1)  # (batch, num_nodes + 1, H)
        #end if

        rgcn_all = self.rgcn(rgcn_in, relation_adjacency, send_mask)
        h_global_new = None if self.no_global else rgcn_all[:, num_nodes]
        h_new = rgcn_all[:, :num_nodes]

        if update_mask is not None:
            h_new = torch.where(update_mask, h_new, h_nodes)
        #end if

        return h_new, h_global_new
    #end _step

    def _relation_adjacency(self, edge_index, edge_type, num_nodes, dtype):
        """The RGCN's dense adjacency: with the global node, or the plain
        node graph under no_global. Either way
        [:num_relations, :num_nodes, :num_nodes] is the node-node block."""
        if self.no_global:
            return build_relation_adjacency(edge_index, edge_type, num_nodes, self.num_relations, dtype)
        #end if
        return build_relation_adjacency_with_global_node(
            edge_index, edge_type, num_nodes, self.num_relations, dtype,
            out_global=self.out_global, in_global=self.in_global)
    #end _relation_adjacency

    def _step_concept_emb(self, activity, feedback):
        """concepts="gru"'s (seq, batch, num_nodes, H) per-step embedding
        (see the class docstring), else None."""
        if self.concepts != "gru":
            return None
        #end if
        node_ids = torch.arange(activity.shape[-1], device=activity.device)
        active_emb = torch.where(feedback.unsqueeze(-1), self.feedback_embedding(node_ids),
                                 self.active_embedding(node_ids))
        return torch.where(activity.unsqueeze(-1), active_emb, self.concept_embedding(node_ids))
    #end _step_concept_emb

    def _l0_input(self, x, feedback_feature, step_emb):
        """A branch's (seq, batch * n, *) GRU input from its (seq, batch, n,
        features) data: the features from gru_input_start on (after the
        whole student profile, which only the head sees),
        feedback zeroed under no_feedback, with step_emb (seq, batch, n, H)
        concatenated on under concepts="gru"."""
        seq, batch, n = x.shape[:3]
        x = x[..., self.gru_input_start:]
        if self.no_feedback:
            x = x.clone()
            x[..., feedback_feature - self.gru_input_start] = 0
        #end if
        if step_emb is not None:
            x = torch.cat([x, step_emb], dim=-1)
        #end if
        return x.reshape(seq, batch * n, -1)
    #end _l0_input

    def _node_init(self, batch):
        """The learned initial node states, (batch, num_nodes, H)."""
        H = self.hidden_size
        init = torch.cat([self.mis_branch.l1_init.expand(NUM_MIS, H),
                          self.sphere_branch.l1_init.expand(NUM_SPHERE, H)], dim=0)
        return init.unsqueeze(0).expand(batch, -1, -1).contiguous()
    #end _node_init

    def hidden_states(self, mis, spheres, edge_index, edge_type):
        """mis: (seq, batch, NUM_MIS, MIS_INPUT_LENGTH), spheres: (seq,
        batch, NUM_SPHERE, SPHERE_INPUT_LENGTH + 1), the last feature being
        SPHERE_ASKED_FEATURE. Returns the MLP heads'
        input, (seq, batch, NUM_MIS + NUM_SPHERE, head_input_size),
        misconceptions first -- see the class docstring."""
        seq, batch = mis.shape[0], mis.shape[1]
        num_nodes = NUM_MIS + NUM_SPHERE
        H = self.hidden_size
        dtype = spheres.dtype

        # student_gru's input: every node's displayed/asked features,
        # flattened. Built before model_spheres drops the sphere asked
        # feature, which nothing else here sees.
        student_in = None
        if not self.no_global:
            student_in = torch.cat([
                mis[..., STUDENT_MIS_FEATURES].reshape(seq, batch, -1),
                spheres[..., STUDENT_SPHERE_FEATURES].reshape(seq, batch, -1),
            ], dim=-1)
        #end if
        spheres = model_spheres(spheres)

        activity = node_activity(mis, spheres)  # (seq, batch, num_nodes)
        feedback = node_feedback(mis, spheres)
        activity_f = activity.unsqueeze(-1).to(dtype)  # (seq, batch, num_nodes, 1)

        relation_adjacency = self._relation_adjacency(edge_index, edge_type, num_nodes, dtype)

        # --local: symmetric node-node adjacency (any relation, either
        # direction) to find each step's active nodes' neighbors. The global
        # node is left out, since it is adjacent to everything.
        neighbor_adjacency = None
        if self.local:
            node_block = relation_adjacency[:self.num_relations, :num_nodes, :num_nodes]
            any_relation = node_block.sum(dim=0) > 0
            neighbor_adjacency = (any_relation | any_relation.t()).to(dtype)
        #end if

        step_emb = self._step_concept_emb(activity, feedback)
        mis_emb = None if step_emb is None else step_emb[:, :, :NUM_MIS]
        sphere_emb = None if step_emb is None else step_emb[:, :, NUM_MIS:]

        # The layers below the last run over the full sequence up front.
        mis_l0_out, mis_l0_raw = self.mis_branch.run_l0(
            self._l0_input(mis, MIS_FEEDBACK_FEATURE, mis_emb),
            activity_f[:, :, :NUM_MIS].reshape(seq, batch * NUM_MIS, 1), self.bptt_steps)
        sphere_l0_out, sphere_l0_raw = self.sphere_branch.run_l0(
            self._l0_input(spheres, SPHERE_FEEDBACK_FEATURE, sphere_emb),
            activity_f[:, :, NUM_MIS:].reshape(seq, batch * NUM_SPHERE, 1), self.bptt_steps)


        # Last layer + RGCN: inherently sequential.
        h_nodes = self._node_init(batch)
        h_global = None if self.no_global else self.h_global_init.unsqueeze(0).expand(batch, -1).contiguous()
        node_init, global_init = h_nodes, h_global

        all_h = []
        all_global = []
        for t in range(seq):
            update_mask = None
            send_mask = None
            if self.local:
                active_t = activity[t]  # (batch, num_nodes)
                neighbor_active_t = torch.matmul(active_t.to(dtype), neighbor_adjacency) > 0
                update_mask = (active_t | neighbor_active_t).unsqueeze(-1)
                # Only the active nodes and the global node send messages.
                if not self.no_global:
                    active_t = torch.cat([active_t, active_t.new_ones(batch, 1)], dim=-1)
                #end if
                send_mask = active_t.unsqueeze(-1).to(dtype)
            #end if

            h_nodes, h_global = self._step(
                mis_l0_out[t], sphere_l0_out[t], h_nodes, h_global,
                None if student_in is None else student_in[t], activity_f[t],
                relation_adjacency, update_mask, send_mask)
            all_h.append(h_nodes)
            all_global.append(h_global)

            if (t + 1) % self.bptt_steps == 0:
                h_nodes = h_nodes.detach()
                if h_global is not None:
                    h_global = h_global.detach()
                #end if
            #end if
        #end for

        # Shift: predictions at t use the state from t-1; t=0 uses the
        # learned initial state.
        all_h = torch.stack(all_h, dim=0)  # (seq, batch, num_nodes, H)
        h_pred = torch.cat([node_init.unsqueeze(0), all_h[:-1]], dim=0)

        if self.add_first:
            l0_raw = torch.cat([mis_l0_raw.reshape(seq, batch, NUM_MIS, H),
                                sphere_l0_raw.reshape(seq, batch, NUM_SPHERE, H)], dim=2)
            l0_init = torch.cat([self.mis_branch.l0_init[-1].expand(NUM_MIS, H),
                                 self.sphere_branch.l0_init[-1].expand(NUM_SPHERE, H)], dim=0)
            h_pred = h_pred + torch.cat([l0_init.expand(1, batch, num_nodes, H), l0_raw[:-1]], dim=0)
        #end if

        profile = torch.cat([mis[..., :self.head_profile_length], spheres[..., :self.head_profile_length]], dim=2)
        parts = [profile, h_pred]

        if not self.no_global:
            global_seq = torch.stack(all_global, dim=0)  # (seq, batch, H)
            global_pred = torch.cat([global_init.unsqueeze(0), global_seq[:-1]], dim=0)
            parts.append(global_pred.unsqueeze(2).expand(seq, batch, num_nodes, H))
        else:
            # The student profile vector in the global vector's place. It is
            # constant over time, so needs no t-1 shift.
            parts.append(torch.cat([mis[..., :self.head_global_size],
                                    spheres[..., :self.head_global_size]], dim=2))
        #end if/else

        if self.concepts == "mlp":
            # Step t's own feedback isn't known when predicting t, so the
            # last-feedback mask is shifted by one step.
            filled = last_feedback(activity, feedback)
            before_t = torch.cat([torch.zeros_like(filled[:1]), filled[:-1]], dim=0)
            node_ids = torch.arange(num_nodes, device=spheres.device)
            parts.append(self.feedback_embedding(node_ids) * before_t.unsqueeze(-1).to(dtype))
        #end if

        return torch.cat(parts, dim=-1)
    #end hidden_states

    def logits_from_hidden(self, head_in):
        """Applies each type's MLP head to hidden_states' output, giving
        (seq, batch, NUM_MIS + NUM_SPHERE) logits, plus out_bias if set."""
        mis_out = self.mis_branch.head(head_in[:, :, :NUM_MIS]).squeeze(-1)
        sphere_out = self.sphere_branch.head(head_in[:, :, NUM_MIS:]).squeeze(-1)
        out = torch.cat([mis_out, sphere_out], dim=2)
        if self.out_bias is not None:
            out = out + self.out_bias
        #end if
        return out
    #end logits_from_hidden

    def forward(self, mis, spheres, edge_index, edge_type):
        return self.logits_from_hidden(self.hidden_states(mis, spheres, edge_index, edge_type))
    #end forward
#end xKTGNNModel


def add_xktgnn_args(parser):
    """Adds xKTGNNModel's options to parser, shared by xktsim_train.py and
    xktsim_answer_train.py; xktgnn_kwargs turns the parsed args back into
    constructor kwargs. A checkpoint only loads into a model built with the
    same state_dict-changing options, so pass xktsim_answer_train.py the
    ones xktsim_train.py was run with."""
    group = parser.add_argument_group("xKTGNN model options (xktsim_model.xKTGNNModel)")
    group.add_argument(
        "--no-compile", action = "store_true",
        help = "Don't torch.compile the per-timestep step. Default: compiled.",
    )
    group.add_argument(
        "--bptt", type = int, default = TRUNCATED_BPTT_STEPS,
        help = "Truncated BPTT window: the carried hidden state is detached every this-many "
               "timesteps. Default: %(default)s",
    )
    group.add_argument(
        "--local", action = "store_true",
        help = "Each timestep, only active nodes (any non-profile feature set) and the global node "
               "send RGCN messages; active nodes, their graph neighbors and the global node are "
               "updated; every other node's state is held at its previous value.",
    )
    group.add_argument(
        "--multiple-gru", action = "store_true",
        help = "Use separate 'update' and 'maintain' GRU cells, chosen per node and timestep by "
               "whether the node was active (MultiGRU/MultiGRUSeq).",
    )
    group.add_argument(
        "--out-bias", action = "store_true",
        help = "Add a trained per-node scalar bias to the head's output. Changes the state_dict.",
    )
    group.add_argument(
        "--full-gnn", action = "store_true",
        help = "Give each RGCN relation a full weight matrix instead of the basis decomposition. "
               "Changes the state_dict.",
    )
    group.add_argument(
        "--hidden-size", type = int, default = HIDDEN_SHAPE,
        help = "Width of every GRU hidden state, RGCN layer, embedding and head hidden layer. "
               "Changes the state_dict. Default: %(default)s",
    )
    group.add_argument(
        "--out-global", action = argparse.BooleanOptionalAction, default = True,
        help = "Global node -> node RGCN edges (the broadcast). Default: on",
    )
    group.add_argument(
        "--in-global", action = "store_true",
        help = "Node -> global node RGCN edges (the read-out). Default: off",
    )
    group.add_argument(
        "--no-feedback", action = "store_true",
        help = "Zero the feedback feature in the GRU input (the xktsim data's analogue of "
               "ASSISTments' --no-correct); the concept embeddings still see it.",
    )
    group.add_argument(
        "--with-concepts", choices = CONCEPT_MODES, default = None,
        help = "Add trained per-node embeddings: 'gru' onto the GRU input (feedback/active/concept "
               "embedding by the node's state that step), 'mlp' a feedback embedding onto the "
               "head's input (where the node's last active step had feedback). Changes the "
               "state_dict. Default: none",
    )
    group.add_argument(
        "--gru-layers", type = int, default = 2,
        help = "Total depth of each node type's GRU stack (>= 1). Changes the state_dict. "
               "Default: %(default)s",
    )
    group.add_argument(
        "--gnn-layers", type = int, default = 2,
        help = "Number of RGCN layers (>= 1). Changes the state_dict. Default: %(default)s",
    )
    group.add_argument(
        "--mlp-layers", type = int, default = 2,
        help = "Number of linear layers in each head (>= 1). Changes the state_dict. "
               "Default: %(default)s",
    )
    group.add_argument(
        "--add-first", action = "store_true",
        help = "Add the first GRU stage's (t-1 shifted) output to the RGCN state the head reads. "
               "Requires --gru-layers >= 2.",
    )
    group.add_argument(
        "--no-global", action = "store_true",
        help = "Remove the per-example global student node; the head's input gets the student profile "
               "vector (rol, cre_om; nothing under --no-profile) in place of its vector. "
               "Changes the state_dict.",
    )
#end add_xktgnn_args


def xktgnn_kwargs(args):
    """xKTGNNModel constructor kwargs (besides num_relations, num_bases and
    dropout) from args parsed by a parser given add_xktgnn_args."""
    return dict(
        use_compile = not args.no_compile, bptt_steps = args.bptt, local = args.local,
        multiple_gru = args.multiple_gru, out_bias = args.out_bias, full_gnn = args.full_gnn,
        hidden_size = args.hidden_size, out_global = args.out_global, in_global = args.in_global,
        no_feedback = args.no_feedback, concepts = args.with_concepts, gru_layers = args.gru_layers,
        gnn_layers = args.gnn_layers, mlp_layers = args.mlp_layers, add_first = args.add_first,
        no_global = args.no_global,
    )
#end xktgnn_kwargs
