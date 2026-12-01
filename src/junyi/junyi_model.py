from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Self-contained (unlike xktsim_model.py) -- Junyi has no misconceptions and
# no CS1 adjacency data, so this module deliberately avoids importing
# anything from xktsim_model.py, which loads CS1-specific pickle files as a
# module-level side effect.

HIDDEN_SHAPE = 16
GNN_HIDDEN_SHAPE = 16
TOPIC_INPUT_LENGTH = 4  # [exposure, hints, correct, dt]

# Default truncated BPTT window for the sequential GRUCell+RGCN recurrence
# (xKTGNNModel's bptt_steps): the carried hidden state is detached every
# this-many timesteps, so a label at step t backpropagates through at most
# this many preceding steps of the recurrence (not the whole,
# possibly-thousands-of-steps-long trace). See junyi_train.py's --bptt.
TRUNCATED_BPTT_STEPS = 10

# Default bound for xKTGNNModel's logit soft-cap (see
# xKTGNNModel.logits_from_hidden): logits are mapped through
# LOGIT_SOFTCAP * tanh(x / LOGIT_SOFTCAP).
LOGIT_SOFTCAP = 15.0


def build_relation_adjacency(edge_index, edge_type, num_nodes, num_relations, dtype):
    """Dense (num_relations, num_nodes, num_nodes) adjacency built from a
    static edge list: relation_adjacency[r, i, u] = 1 iff there is an edge
    u -> i of relation r.

    The topic prerequisite graph is tiny (num_nodes is small) and identical
    for every batch element, student, and timestep, so a dense per-relation
    adjacency shared by the whole batch is far cheaper than PyG's sparse
    MessagePassing path, which had to replicate the edge list once per batch
    element (see the old batch_edge_graph) and re-scatter per edge at every
    sequential timestep.
    """
    relation_adjacency = torch.zeros(num_relations, num_nodes, num_nodes,
                                      dtype=dtype, device=edge_index.device)
    src, dst = edge_index[0], edge_index[1]
    relation_adjacency[edge_type, dst, src] = 1
    return relation_adjacency
#end build_relation_adjacency


def build_relation_adjacency_with_global_node(edge_index, edge_type, num_topics,
                                              num_relations, dtype, out_global=True,
                                              in_global=True):
    """build_relation_adjacency plus one extra "global" node, index
    num_topics, joined to every topic node by a brand-new relation type
    (index num_relations, unused by any edge of the topic prerequisite
    graph). The returned adjacency has num_relations + 1 relations and
    num_topics + 1 nodes.

    Both directions are added under that single new relation type: every
    topic sends a message to the global node (so the global node's output is
    a learned read-out over that example's whole topic state), and the global
    node sends one back to every topic. Because the new type is distinct from
    the prerequisite relations, RGCNConv gives these edges their own weight
    matrix -- the global node's read-out never reuses the "requires" /
    "is a prerequisite of" transforms.

    Per-example isolation: this dense adjacency is indexed [relation, dst,
    src] over the nodes of *one* graph and is applied by RGCNConv to each
    batch element separately (x is (batch, num_nodes, channels), and the
    adjacency matmul contracts only over the node axis). So the batch shares
    the edge *pattern*, never features: batch element b's global node
    aggregates only batch element b's topic nodes. There is exactly one
    global node per (example, timestep) and no edge anywhere in this
    adjacency can carry information between two examples.

    out_global/in_global (--out-global/--in-global) pick which of those two
    directions are actually present, independently: out_global adds the
    global -> topic broadcast, in_global the topic -> global read-out.
    Both default to True, the original both-directions pattern
    junyi_train.py's checkpoints were trained with.
    """
    relation_adjacency = torch.zeros(num_relations + 1, num_topics + 1, num_topics + 1,
                                      dtype=dtype, device=edge_index.device)
    src, dst = edge_index[0], edge_index[1]
    relation_adjacency[edge_type, dst, src] = 1

    global_node = num_topics
    # topic -> global (the read-out) and global -> topic (the broadcast back).
    if in_global:
        relation_adjacency[num_relations, global_node, :num_topics] = 1
    #end if
    if out_global:
        relation_adjacency[num_relations, :num_topics, global_node] = 1
    #end if

    return relation_adjacency
#end build_relation_adjacency_with_global_node


def _cached_relation_adjacency(model, edge_index, edge_type, num_topics, dtype):
    """(relation_adjacency, in_degree) for model's forward:
    build_relation_adjacency_with_global_node (with model's num_relations/
    out_global/in_global) and its clamped per-node in-degree,
    (num_topics + 1,).

    Both depend only on the static graph, so they are built once and reused
    on later calls instead of being rebuilt (a zeros + scatter + reduction)
    every forward. The cache is keyed on the identity of the edge_index/
    edge_type tensors (the callers build them once and pass the same tensors
    on every call) plus num_topics/dtype and the out_global/in_global flags.
    Holding references to the keyed tensors keeps them alive, so a freed
    tensor's id can never be reused for a different graph. Passing new
    tensors (e.g. after moving the graph to another device) rebuilds the
    cache. Editing edge_index/edge_type in place is not detected. The cache
    is a plain attribute, not a buffer, so it never enters the state_dict.
    """
    key = (num_topics, dtype, model.out_global, model.in_global)
    cache = getattr(model, "_adjacency_cache", None)
    if cache is not None and cache[0] is edge_index and cache[1] is edge_type and cache[2] == key:
        return cache[3], cache[4]
    #end if

    relation_adjacency = build_relation_adjacency_with_global_node(
        edge_index, edge_type, num_topics, model.num_relations, dtype=dtype,
        out_global=model.out_global, in_global=model.in_global
    )
    in_degree = relation_adjacency.sum(dim=(0, 2)).clamp_min(1.0)  # (num_topics + 1,)
    model._adjacency_cache = (edge_index, edge_type, key, relation_adjacency, in_degree)
    return relation_adjacency, in_degree
#end _cached_relation_adjacency


class RGCNConv(nn.Module):
    r"""The relational graph convolutional operator from the `"Modeling
    Relational Data with Graph Convolutional Networks"
    <https://arxiv.org/abs/1703.06103>`_ paper, computed densely.

    Rather than transforming each edge's message individually (PyG's
    MessagePassing approach, O(edges) with a per-edge weight-matrix gather),
    this aggregates each relation's neighbor features first via a dense
    adjacency matmul, then applies that relation's (small) weight matrix
    once to the aggregated result. Matrix multiplication distributes over
    sums, so for relation r this is exactly
        w_r^T (sum_{u in N_r(i)} x_u) == sum_{u in N_r(i)} (w_r^T x_u)
    i.e. mathematically identical to the per-edge formulation, just far
    cheaper when the graph is small and shared across the whole batch.

    full_gnn (see --full-gnn) drops the paper's basis decomposition: instead
    of the num_relations weight matrices being built as num_bases-term linear
    combinations of a shared basis (w_r = sum_b att[r, b] * basis[b], the
    regularization the "R" in RGCN buys), each relation gets its own
    unconstrained (in_channels, out_channels) matrix. num_bases is then
    ignored, and the layer's parameter count goes from
    num_bases * in * out + num_relations * num_bases to
    num_relations * in * out.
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
            # One full weight matrix per relation, nothing shared between
            # them. `basis`/`att` are not registered at all, so a full_gnn
            # state_dict is not interchangeable with a basis one.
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

    def forward(self, x, relation_adjacency, in_degree, send_mask=None):
        """x: (batch, num_nodes, in_channels).
        relation_adjacency: (num_relations, num_nodes, num_nodes), shared by
        every element of the batch -- relation_adjacency[r, i, u] = 1 iff
        there is an edge u -> i of relation r.
        in_degree: (num_nodes,) total incoming-edge count per node across all
        relations (clamped to >= 1), for mean aggregation.

        send_mask: optional (batch, num_nodes, 1) 0/1 tensor (see --local).
        Where 0, that node sends no message to any neighbor -- its features
        are zeroed before the adjacency matmul -- but it still aggregates
        whatever the sending nodes pass it, and its own root term uses its
        unmasked x. in_degree is then ignored: the mean is taken over each
        node's sending in-neighbors only (per batch element), so masked-out
        senders don't dilute it with zeros.
        """
        batch, num_nodes, _ = x.shape

        x_send = x if send_mask is None else x * send_mask

        # X: (num_nodes, batch * in_channels), node-major so a single dense
        # matmul with the adjacency aggregates every batch element's
        # neighbor features at once.
        X = x_send.transpose(0, 1).reshape(num_nodes, batch * self.in_channels)

        # AX = C: C[r, i, b*in_channels + j] = sum_{u in N_r(i)} x[b, u, j].
        C = torch.matmul(relation_adjacency, X)  # (num_relations, num_nodes, batch * in_channels)
        C = C.view(self.num_relations, num_nodes, batch, self.in_channels)

        if self.full_gnn:
            w = self.weight  # (num_relations, in_channels, out_channels)
        else:
            w = torch.matmul(self.att, self.basis.view(self.num_bases, -1))
            w = w.view(self.num_relations, self.in_channels, self.out_channels)
        #end if/else

        # Apply each relation's weight matrix directly to C -- since C is
        # already the pre-aggregated neighbor sum, this is equivalent to
        # summing w_r-transformed per-edge messages, without ever forming a
        # per-edge tensor.
        messages = torch.bmm(
            C.reshape(self.num_relations, num_nodes * batch, self.in_channels), w
        )  # (num_relations, num_nodes * batch, out_channels)
        messages = messages.view(self.num_relations, num_nodes, batch, self.out_channels).sum(dim=0)

        if send_mask is None:
            in_degree = in_degree.view(num_nodes, 1, 1)
        else:
            # Incoming edges from this call's senders only: (num_nodes, batch, 1).
            in_degree = torch.matmul(relation_adjacency.sum(dim=0), send_mask.squeeze(-1).t())
            in_degree = in_degree.clamp_min(1.0).unsqueeze(-1)
        #end if/else
        aggr_out = messages / in_degree
        out = aggr_out.transpose(0, 1)  # (batch, num_nodes, out_channels)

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
#end RGCNConv


def _make_norm(size, layernorm=True):
    """nn.LayerNorm(size), or nn.Identity() when layernorm is False (see
    --no-layernorm). Used for every normalization layer in this file
    (RGCNBlock's layernorm{i}, the head's slayernorm{i});
    the attribute names don't change, but Identity has no weight/bias, so
    checkpoints are only interchangeable between models built with the same
    setting."""
    return nn.LayerNorm(size) if layernorm else nn.Identity()
#end _make_norm


class RGCNBlock(nn.Module):
    """num_layers-layer (two by default, see --gnn-layers) RGCN building
    block with tanh activations, dropout, and residual connections.

    Each layer's residual connection (its conv's output added back to that
    layer's input) requires the two to be the same width. Callers that feed
    a wider input than the hidden size (e.g. xKTGNNWithConcepts, which
    concatenates a concept embedding onto the GRU hidden state before the
    RGCN) have no well-defined input-to-layer-1 residual, so it's skipped
    whenever the shapes don't match rather than raising a shape error.

    Layer i's conv/layernorm are registered as conv{i+1}/layernorm{i+1}, so
    a default two-layer block keeps the conv1/conv2 names pre-existing
    checkpoints were saved under.

    full_gnn (see --full-gnn) is passed through to every conv: each relation
    gets its own full weight matrix instead of a basis-decomposed one -- see
    RGCNConv's docstring.

    layernorm=False (see --no-layernorm) replaces every layer's LayerNorm
    with the identity -- see _make_norm.

    gnn_bias=False (see --no-gnn-bias) builds every conv without its
    additive bias (RGCNConv's bias=False), which drops convN.bias from the
    state_dict."""

    def __init__(self, num_relations, num_bases, in_size, hidden_size, out_size, dropout,
                 full_gnn=False, num_layers=2, layernorm=True, gnn_bias=True):
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"RGCNBlock needs at least one layer, got num_layers={num_layers}")
        #end if
        self.num_layers = num_layers
        for i in range(num_layers):
            layer_in = in_size if i == 0 else hidden_size
            layer_out = out_size if i == num_layers - 1 else hidden_size
            setattr(self, f"layernorm{i + 1}", _make_norm(layer_out, layernorm))
            setattr(self, f"conv{i + 1}", RGCNConv(layer_in, layer_out, num_relations, num_bases=num_bases,
                                                   bias=gnn_bias, full_gnn=full_gnn))
        #end for
        self.dropout_ratio = dropout
    #end __init__

    def forward(self, x, relation_adjacency, in_degree, send_mask=None):
        """send_mask: optional (batch, num_nodes, 1), applied to every conv
        (see RGCNConv.forward / --local)."""
        for i in range(self.num_layers):
            z = torch.tanh(getattr(self, f"conv{i + 1}")(x, relation_adjacency, in_degree, send_mask))
            z = F.dropout(z, p=self.dropout_ratio, training=self.training)
            if z.shape == x.shape:
                z = z + x
            #end if
            x = getattr(self, f"layernorm{i + 1}")(z)
        #end for

        return x
    #end forward
#end RGCNBlock


class MultiGRU(nn.Module):
    """Drop-in replacement for nn.GRUCell that holds two separate GRUCells
    -- "update" and "maintain" -- and dispatches per node between them based
    on that node's exposure this timestep: exposure > 0 (a real
    interaction happened at this node this step) routes through the update
    cell, exposure == 0 (nothing happened here this step) routes through
    the maintain cell, instead of a single GRUCell's weights being shared
    across both very different situations. See --multiple-gru."""

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.update_cell = nn.GRUCell(input_size, hidden_size)
        self.maintain_cell = nn.GRUCell(input_size, hidden_size)
    #end __init__

    def forward(self, x, h, exposure):
        """x: (N, input_size), h: (N, hidden_size). exposure: (N,) or
        (N, 1) -- each node's raw exposure count/value this timestep (same
        convention as the sphere input's exposure feature, TOPIC_INPUT_LENGTH
        index 0). exposure > 0 selects update_cell's output for that node,
        otherwise maintain_cell's. ">0" rather than ">=1" since
        junyi_train.normalize_students may have scaled exposure down to a
        fraction in (0, 1]."""
        update_mask = exposure > 0
        if update_mask.dim() == 1:
            update_mask = update_mask.unsqueeze(-1)
        #end if

        update_out = self.update_cell(x, h)
        maintain_out = self.maintain_cell(x, h)

        return torch.where(update_mask, update_out, maintain_out)
    #end forward
#end MultiGRU


def _init_gru_layers(model, input_size, hidden_size, gru_layers, multiple_gru, dropout, seq_l1=False):
    """Shared by xKTGNNModel/GRUModel/xKTGNNWithConcepts.__init__: builds
    the per-topic GRU stack, gru_layers (--gru-layers) deep in total. Every
    layer but the last never sees the RGCN feedback, so they're one batched
    nn.GRU (sgru_l0, gru_layers - 1 layers deep) run over the whole sequence
    up front; the last is sgru_l1, the sequential cell inside the timestep
    loop. With gru_layers == 1 there is no sgru_l0 (nor s_l0_init) at all,
    and sgru_l1 reads the per-topic input directly -- see _run_sgru_l0.

    seq_l1 (GRUModelWithRGCN): sgru_l1 is a one-layer sequence nn.GRU run
    over the whole sequence rather than a cell. Under multiple_gru it stays
    a MultiGRU cell (there is no sequence counterpart), stepped in a loop --
    see GRUModelWithRGCN._run_l1.

    Registration order matches the pre---gru-layers code, so a given seed
    still initializes a default-depth model identically."""
    if gru_layers < 1:
        raise ValueError(f"gru_layers must be at least 1, got {gru_layers}")
    #end if
    model.gru_layers = gru_layers

    if gru_layers > 1:
        model.sgru_l0 = nn.GRU(input_size, hidden_size, num_layers=gru_layers - 1,
                               dropout=dropout if dropout > 0 and gru_layers > 2 else 0.0)
        l1_input_size = hidden_size
    else:
        model.register_module("sgru_l0", None)
        l1_input_size = input_size
    #end if/else
    model.inter_dropout = nn.Dropout(dropout)  # applied between l0 output and l1 cell

    if multiple_gru:
        model.sgru_l1 = MultiGRU(l1_input_size, hidden_size)
    elif seq_l1:
        model.sgru_l1 = nn.GRU(l1_input_size, hidden_size)
    else:
        model.sgru_l1 = nn.GRUCell(l1_input_size, hidden_size)
    #end if/else

    # Learned initial hidden states.
    # l0: shape (num_layers, H) for nn.GRU. l1: shape (H,) for nn.GRUCell.
    if gru_layers > 1:
        model.s_l0_init = nn.Parameter(torch.randn(gru_layers - 1, hidden_size))
    else:
        model.register_parameter("s_l0_init", None)
    #end if/else
    model.s_l1_init = nn.Parameter(torch.randn(hidden_size))
#end _init_gru_layers


def _run_sgru_l0(model, sphere_dynamic):
    """sgru_l1's per-timestep input, (seq, batch * num_topics, *):
    sphere_dynamic run through model.sgru_l0 over the full sequence, then
    inter_dropout -- or, with a single GRU layer (gru_layers == 1, no
    sgru_l0), sphere_dynamic itself, unchanged."""
    if model.sgru_l0 is None:
        return sphere_dynamic
    #end if
    s_l0_h0 = model._expand_seq_init(model.s_l0_init, sphere_dynamic.shape[1])
    s_l0_out, _ = model.sgru_l0(sphere_dynamic, s_l0_h0)
    return model.inter_dropout(s_l0_out)
#end _run_sgru_l0


def _head_layer_names(i):
    """(linear, layernorm) attribute names of the MLP head's i-th (0-based)
    hidden layer. The first keeps the original sl1/slayernorm names, so a
    default two-layer head still loads pre---mlp-layers checkpoints."""
    return f"sl{i + 1}", ("slayernorm" if i == 0 else f"slayernorm{i + 1}")
#end _head_layer_names


def _init_head(model, input_size, hidden_size, mlp_layers, dropout, layernorm=True):
    """Shared by xKTGNNModel/GRUModel/xKTGNNWithConcepts.__init__: builds
    the mlp_layers-deep (--mlp-layers) prediction head -- mlp_layers - 1
    hidden layers (Linear -> relu -> sdropout -> LayerNorm), then sout's
    collapse to a scalar logit. mlp_layers == 1 is sout alone, reading
    input_size directly. layernorm=False (--no-layernorm) makes each hidden
    layer's LayerNorm the identity -- see _make_norm."""
    if mlp_layers < 1:
        raise ValueError(f"mlp_layers must be at least 1, got {mlp_layers}")
    #end if
    model.mlp_layers = mlp_layers

    # Parameter-free, so one instance is shared by every hidden layer.
    model.sdropout = nn.Dropout(dropout)
    in_size = input_size
    for i in range(mlp_layers - 1):
        linear_name, layernorm_name = _head_layer_names(i)
        setattr(model, linear_name, nn.Linear(in_size, hidden_size))
        setattr(model, layernorm_name, _make_norm(hidden_size, layernorm))
        in_size = hidden_size
    #end for
    model.sout = nn.Linear(in_size, 1)
#end _init_head


def _head_hidden_layers(model):
    """[(linear, layernorm)] for each of the head's mlp_layers - 1 hidden
    layers, in order -- see _init_head."""
    return [
        tuple(getattr(model, name) for name in _head_layer_names(i))
        for i in range(model.mlp_layers - 1)
    ]
#end _head_hidden_layers


def _head_modules(model):
    """mlp_modules for xKTGNNModel/GRUModel/xKTGNNWithConcepts: every
    hidden layer's linear/layernorm, sdropout, and sout."""
    modules = [m for layer in _head_hidden_layers(model) for m in layer]
    return modules + [model.sdropout, model.sout]
#end _head_modules


def _apply_head(model, h_flat):
    """Runs h_flat (..., input_size) through the head built by _init_head,
    returning (..., 1) logits (out_bias not yet added)."""
    for linear, layernorm in _head_hidden_layers(model):
        h_flat = layernorm(model.sdropout(torch.relu(linear(h_flat))))
    #end for
    return model.sout(h_flat)
#end _apply_head


def student_interaction_input(spheres_t):
    """The student GRU's (batch, 2 * num_topics) input for one timestep,
    built from that timestep's sphere input (batch, num_topics,
    TOPIC_INPUT_LENGTH): a 1 at topic k in the first half means the student
    answered a question on topic k correctly this step, a 1 at topic k in the
    second half means they answered it incorrectly. Same width as DKT+'s
    compressed one-hot (junyi_dkt_plus.DKTPlusModel), but correct-first.

    A topic counts as answered incorrectly only if it was exposed this step
    (exposure > 0) -- an all-zero row is an unexposed topic, not a wrong
    answer. Padded steps are all zeros in both halves."""
    correct = spheres_t[..., 2] > 0
    incorrect = (spheres_t[..., 0] > 0) & ~correct
    return torch.cat([correct, incorrect], dim=-1).to(spheres_t.dtype)
#end student_interaction_input


def _local_send_mask(exposed, dtype):
    """--local's RGCN send_mask: exposed (batch, num_topics) bool -- a
    sphere answered (correctly or incorrectly) this timestep is always
    exposed -- plus an always-sending global node column. Returns (batch,
    num_topics + 1, 1) in dtype."""
    exposed = torch.cat([exposed, exposed.new_ones(exposed.shape[0], 1)], dim=-1)
    return exposed.unsqueeze(-1).to(dtype)
#end _local_send_mask


class xKTGNNModel(nn.Module):
    """Topic-only analogue of xktsim_model.xKTGNNModel: a 2-layer GRU with
    RGCN interleaved at every timestep, applied to a single node type --
    Junyi "topics", used as this project's "spheres". There is no
    misconception branch: Junyi has no misconception annotations, only
    per-topic [exposure, hints, correct, dt] observations.

    Layer 0 of the GRU never receives RGCN feedback -- only the top GRUCell
    (layer 1) is augmented with the RGCN output -- so its hidden trajectory
    is identical to running a standalone 2-layer GRU over the whole sequence
    in one batched call. That batched pass is done up front (sgru_l0, via
    nn.GRU with num_layers=2) so cuDNN can fuse it; only layer 1 (sgru_l1,
    via nn.GRUCell) runs inside the sequential loop, since its hidden state
    at step t depends on the RGCN output from step t-1.

    At each step the top cell updates the topic hidden states (fed by the
    2-layer GRU output for that step), RGCN then processes all topic nodes
    jointly over the topic prerequisite graph, and its output is folded back
    into the top cell's hidden state for the next step. Predictions are
    produced by an MLP on the RGCN hidden state from the previous timestep.

    gru_layers (--gru-layers, default 3 here) generalizes this: sgru_l0
    holds the first gru_layers - 1 layers, and sgru_l1 is always the last.
    With gru_layers == 1 there is no sgru_l0 and sgru_l1 reads the per-topic
    input directly (see _init_gru_layers). gnn_layers/mlp_layers
    (--gnn-layers/--mlp-layers, default 2 each) set the RGCN block's and
    prediction head's depth (see RGCNBlock/_init_head).

    Like xKTGNNWithConcepts, it also carries a per-example "global" student
    node, joined to every topic node by its own relation type (see
    build_relation_adjacency_with_global_node). Its RGCN input row is
    student_gru's update of its previous RGCN output (h_global_init at t=0)
    on that step's student-level one-hot interaction
    (student_interaction_input). Topic rows here have no concept-embedding
    half, so neither does the global row. The (t-1 shifted) global vector is
    concatenated onto every topic's hidden state before the MLP head.
    """

    def __init__(self, num_relations, num_bases, dropout, use_compile=True,
                 bptt_steps=TRUNCATED_BPTT_STEPS, local=False, multiple_gru=False,
                 num_topics: Optional[int] = None, out_bias: bool = False,
                 full_gnn: bool = False, out_global: bool = True, in_global: bool = True,
                 hidden_size: int = HIDDEN_SHAPE, gru_layers: int = 3, gnn_layers: int = 2,
                 mlp_layers: int = 2, layernorm: bool = True, gnn_bias: bool = True,
                 logit_softcap: Optional[float] = LOGIT_SOFTCAP):
        super().__init__()

        if num_topics is None:
            raise ValueError("xKTGNNModel requires num_topics (student_gru's input is 2 * num_topics wide)")
        #end if

        # See logits_from_hidden. Not a parameter, so it never affects the
        # state_dict.
        self.logit_softcap = logit_softcap

        # Width of every hidden state/embedding (HIDDEN_SHAPE by default).
        # Changes every parameter's shape, so checkpoints trained with a
        # different hidden_size are not interchangeable.
        self.hidden_size = hidden_size

        # See xKTGNNWithConcepts.__init__: the RGCN has one relation more
        # than the input graph, reserved for the global node's edges.
        self.num_relations = num_relations
        self.global_relation = num_relations
        self.bptt_steps = bptt_steps
        # See RGCNConv/--full-gnn: if True, the RGCN block's convs give each
        # relation its own full weight matrix instead of a num_bases-term
        # combination of a shared basis. Changes the state_dict's parameter
        # names and shapes, so checkpoints are not interchangeable.
        self.full_gnn = full_gnn
        # See hidden_states/--local: if True, at each timestep only spheres
        # exposed at that timestep and their graph neighbors are updated by
        # the GRUCell+RGCN step -- every other sphere's hidden state is held
        # exactly at its previous-timestep value -- and only the exposed
        # spheres (and the global node) send RGCN messages.
        self.local = local
        # See MultiGRU/--multiple-gru: if True, sgru_l1 is a MultiGRU (two
        # GRUCells, dispatched per node/timestep on that node's exposure)
        # instead of a single shared GRUCell.
        self.multiple_gru = multiple_gru
        # See build_relation_adjacency_with_global_node/--out-global/
        # --in-global: which directions the global node's edges run. Not
        # parameters, so they never affect the state_dict.
        self.out_global = out_global
        self.in_global = in_global

        # sgru_l0 (gru_layers - 1 layers, run up front) + sgru_l1 (the
        # sequential cell), and their learned initial hidden states -- see
        # _init_gru_layers/--gru-layers.
        _init_gru_layers(self, TOPIC_INPUT_LENGTH, self.hidden_size, gru_layers, multiple_gru, dropout)

        # The per-example global student node -- see class docstring and
        # xKTGNNWithConcepts.__init__.
        self.h_global_init = nn.Parameter(torch.randn(self.hidden_size))
        self.student_gru = nn.GRUCell(2 * num_topics, self.hidden_size)

        # num_relations + 1: the extra relation type carries the global
        # node's edges (see global_relation above). gnn_layers: see
        # --gnn-layers.
        self.rgcn = RGCNBlock(num_relations + 1, num_bases, self.hidden_size, self.hidden_size, self.hidden_size, dropout,
                              full_gnn=full_gnn, num_layers=gnn_layers, layernorm=layernorm,
                              gnn_bias=gnn_bias)

        # The head's input is [RGCN hidden state | global-node vector] per
        # topic -- see hidden_states. mlp_layers: see _init_head/--mlp-layers.
        _init_head(self, 2 * self.hidden_size, self.hidden_size, mlp_layers, dropout, layernorm)

        # --out-bias: a per-topic scalar added directly to sout's output in
        # logits_from_hidden, bypassing every shared-across-topics layer
        # above (RGCN/sl1/sout itself) -- gives each topic its own
        # short, low-variance gradient path to its marginal correctness
        # rate, mirroring gkt.GKTModel's out_bias, rather than requiring
        # that per-topic signal survive the whole trunk and still funnel
        # through the one bias sout shares across every topic.
        if out_bias:
            if num_topics is None:
                raise ValueError("out_bias=True requires num_topics")
            #end if
            self.out_bias = nn.Parameter(torch.zeros(num_topics))
        else:
            self.register_parameter("out_bias", None)
        #end if/else

        # Compile only the per-timestep cell, not all of forward(): forward's
        # `for t in range(seq)` loop is a plain Python loop, so compiling the
        # whole method would make Dynamo trace and Inductor compile one huge
        # graph with the GRUCell+RGCN subgraph unrolled `seq` times -- with
        # Junyi sequences padded per-split to that split's max length (up to
        # tens of thousands of steps for outlier students, see max_seq_len in
        # junyi_train.py), that graph could take a very long time to compile
        # and use substantial memory just to build. Compiling _step instead
        # gives Dynamo a single fixed-shape graph (shape only depends on
        # batch * num_topics, not seq) that gets reused for every timestep
        # and recompiled only when batch size changes (e.g. the last,
        # smaller batch of an epoch).
        self._step = torch.compile(self._step, dynamic=True) if use_compile else self._step
    #end __init__

    def _step(self, l0_out_t, h_sphere, h_global, student_in_t, relation_adjacency, in_degree,
              batch, num_topics, update_mask=None, exposure=None, send_mask=None):
        """One sequential timestep: fold this step's layer-0 GRU output into
        layer 1's hidden state, step student_gru to build the global node's
        input row, then run RGCN over the (num_topics + 1)-node graph.
        Returns (rgcn_out, h_global_new):
          - rgcn_out: (batch * num_topics, H), the topic hidden state that
            both feeds the next timestep and is recorded for the
            prediction head.
          - h_global_new: (batch, H), the global node's RGCN output, carried
            to the next timestep and recorded for the prediction head.

        h_global: (batch, H) -- the global node's previous-timestep output
        (h_global_init at t=0). student_in_t: (batch, 2 * num_topics) --
        this timestep's student_interaction_input.

        update_mask: optional (batch * num_topics, 1) bool tensor (see
        hidden_states/--local). Where False, the GRUCell+RGCN update is
        discarded and the incoming h_sphere (this node's previous-timestep
        value) is kept instead -- so an unexposed sphere with no exposed
        neighbor this step is left completely untouched. It covers the topic
        nodes only: the global node is always updated.

        exposure: (batch * num_topics, 1) tensor of each node's raw exposure
        this timestep -- required (non-None) iff self.multiple_gru, see
        MultiGRU/--multiple-gru.

        send_mask: optional (batch, num_topics + 1, 1) 0/1 tensor (see
        hidden_states/--local and RGCNConv.forward): only nodes where it is 1
        send RGCN messages."""
        if self.multiple_gru:
            h_new = self.sgru_l1(l0_out_t, h_sphere, exposure)
        else:
            h_new = self.sgru_l1(l0_out_t, h_sphere)
        #end if/else

        sphere_last = h_new.reshape(batch, num_topics, self.hidden_size)

        # The global node's input row, the (num_topics)-th node of every
        # batch element's graph.
        h_student = self.student_gru(student_in_t, h_global)  # (batch, H)
        rgcn_in = torch.cat([sphere_last, h_student.unsqueeze(1)], dim=1)  # (batch, num_topics + 1, H)

        rgcn_all = self.rgcn(rgcn_in, relation_adjacency, in_degree, send_mask)  # (batch, num_topics + 1, H)
        h_global_new = rgcn_all[:, num_topics]  # (batch, H)
        rgcn_out = rgcn_all[:, :num_topics].reshape(batch * num_topics, self.hidden_size)

        if update_mask is not None:
            rgcn_out = torch.where(update_mask, rgcn_out, h_sphere)
        #end if

        return rgcn_out, h_global_new
    #end _step

    @staticmethod
    def _expand_seq_init(init, batch_nodes):
        """Learned h0 -> (num_layers, batch_nodes, H) for nn.GRU.
        init shape: (num_layers, H)."""
        return init.unsqueeze(1).expand(-1, batch_nodes, -1).contiguous()
    #end _expand_seq_init

    @staticmethod
    def _expand_cell_init(init, batch_nodes):
        """Learned h0 -> (batch_nodes, H) for nn.GRUCell. init shape: (H,)."""
        return init.unsqueeze(0).expand(batch_nodes, -1).contiguous()
    #end _expand_cell_init

    def mlp_modules(self):
        """The prediction head applied to the (global-augmented,
        previous-timestep) RGCN hidden state: (sl1 -> sdropout ->
        slayernorm) per hidden layer -> sout (see _init_head). Exposed so
        callers (e.g. junyi_answer_train.py's --train-base) can single out
        just this head to freeze/train, leaving the GRU+RGCN trunk
        untouched."""
        return _head_modules(self)
    #end mlp_modules

    def mlp_parameters(self):
        for m in self.mlp_modules():
            yield from m.parameters()
        #end for
        if self.out_bias is not None:
            yield self.out_bias
        #end if
    #end mlp_parameters

    def _with_global(self, h_sphere_pred, global_seq, batch, num_topics):
        """Builds the MLP head's input from the (already t-1 shifted) topic
        hidden state: [topic state | global/student vector].

        h_sphere_pred: (seq, batch * num_topics, H). global_seq: (seq, batch,
        H), the global vector recorded after consuming each timestep -- given
        the same t-1 shift here, since it has read that step's `correct`
        feature (the label the head predicts at t). Position 0 falls back to
        h_global_init. Returns (seq, batch, num_topics, 2 * H)."""
        seq = global_seq.shape[0]
        global_pred = torch.cat([
            self._expand_cell_init(self.h_global_init, batch).unsqueeze(0),
            global_seq[:-1]
        ], dim=0)  # (seq, batch, H)
        global_pred = global_pred.unsqueeze(2).expand(seq, batch, num_topics, self.hidden_size)
        global_pred = global_pred.reshape(seq, batch * num_topics, self.hidden_size)

        h = torch.cat([h_sphere_pred, global_pred], dim=-1)
        return h.reshape(seq, batch, num_topics, 2 * self.hidden_size)
    #end _with_global

    def hidden_states(self, spheres, edge_index, edge_type):
        """spheres: (seq, batch, num_topics, TOPIC_INPUT_LENGTH). Returns the
        hidden state that feeds the MLP head (mlp_modules) -- shape (seq,
        batch, num_topics, 2 * hidden_size), the per-topic concatenation of
        the t-1 shifted RGCN hidden state and the t-1 shifted global student
        vector (see _with_global) -- i.e. everything forward() computes up
        to but not including sl1/sout's collapse to a scalar mastery logit. Exposed for
        junyi_answer_train.py's answer-scoring wrapper (QuizRankingWrapper),
        which learns its own projection from this richer per-topic embedding
        rather than reusing the frozen scalar mastery output -- the scalar
        MLP output turned out to carry too little signal for the answer
        scorer to learn from.
        """
        seq, batch, num_topics = spheres.shape[0], spheres.shape[1], spheres.shape[2]

        sphere_dynamic = spheres.reshape(seq, batch * num_topics, TOPIC_INPUT_LENGTH)

        # Dense per-relation adjacency, shared by every batch element and
        # timestep -- built once and cached across forward calls (see
        # _cached_relation_adjacency) rather than replicated per-graph. Covers num_topics + 1 nodes and num_relations + 1
        # relations: the extra node is the per-example global student node
        # (see build_relation_adjacency_with_global_node).
        relation_adjacency, in_degree = _cached_relation_adjacency(
            self, edge_index, edge_type, num_topics, sphere_dynamic.dtype)

        # --local: symmetric (num_topics, num_topics) adjacency (any relation,
        # either direction) used to find each timestep's exposed spheres'
        # neighbors -- built once per forward call, same as relation_adjacency.
        # Topic-topic block only: the global node is adjacent to everything,
        # so including it would make --local a no-op.
        neighbor_adjacency = None
        if self.local:
            topic_block = relation_adjacency[:self.global_relation, :num_topics, :num_topics]
            any_relation = topic_block.sum(dim=0) > 0
            neighbor_adjacency = (any_relation | any_relation.t()).to(sphere_dynamic.dtype)
        #end if

        # The layers below the last are independent of the RGCN feedback
        # loop -- run them over the full sequence in one batched
        # (cuDNN-fused) call rather than stepping through them inside the
        # Python loop below (a no-op under gru_layers == 1).
        s_l0_out = _run_sgru_l0(self, sphere_dynamic)

        # Last layer + RGCN: inherently sequential -- the RGCN output at step t
        # feeds back into the last layer's hidden state for step t+1.
        h_sphere = self._expand_cell_init(self.s_l1_init, batch * num_topics)
        # The global node's state is carried the same way, one vector per
        # batch element (not per topic) -- see _step.
        h_global = self._expand_cell_init(self.h_global_init, batch)

        all_rgcn_out = []  # RGCN outputs per timestep
        all_global_out = []  # the one global-node vector per example, per timestep
        for t in range(seq):
            exposure_t = None
            if self.local or self.multiple_gru:
                exposure_t = spheres[t, :, :, 0]  # (batch, num_topics), raw exposure count
            #end if

            update_mask = None
            send_mask = None
            if self.local:
                # A sphere is updated this step iff it was itself exposed, or
                # a graph neighbor of it was exposed -- every other sphere's
                # hidden state is held at its previous-timestep value (see
                # _step's update_mask).
                exposed_t = exposure_t > 0  # (batch, num_topics)
                neighbor_exposed_t = torch.matmul(exposed_t.to(neighbor_adjacency.dtype), neighbor_adjacency) > 0
                update_mask = (exposed_t | neighbor_exposed_t).reshape(batch * num_topics, 1)
                # Only the exposed spheres and the global node send messages;
                # the neighbors aggregate but pass nothing on (see
                # RGCNConv.forward's send_mask).
                send_mask = _local_send_mask(exposed_t, sphere_dynamic.dtype)  # (batch, num_topics + 1, 1)
            #end if

            gru_exposure = exposure_t.reshape(batch * num_topics, 1) if self.multiple_gru else None
            student_in_t = student_interaction_input(spheres[t])  # (batch, 2 * num_topics)

            # Fold the RGCN output back into layer 1's hidden state for the
            # next step. _step returns a fresh tensor (not a view into a
            # larger buffer), so this is a plain rebind -- no clone needed.
            h_sphere, h_global = self._step(
                s_l0_out[t], h_sphere, h_global, student_in_t, relation_adjacency, in_degree,
                batch, num_topics, update_mask, gru_exposure, send_mask)
            all_rgcn_out.append(h_sphere.reshape(batch, num_topics, self.hidden_size))
            all_global_out.append(h_global)

            if (t + 1) % self.bptt_steps == 0:
                h_sphere = h_sphere.detach()
                h_global = h_global.detach()
            #end if
        #end for

        all_rgcn_out = torch.stack(all_rgcn_out, dim=0)  # (seq, batch, N, H)
        sphere_seq = all_rgcn_out.reshape(seq, batch * num_topics, self.hidden_size)

        # Shift: predictions at t use the hidden state from t-1; t=0 uses the
        # learned initial hidden state.
        h_sphere_pred = torch.cat([
            self._expand_cell_init(self.s_l1_init, batch * num_topics).unsqueeze(0),
            sphere_seq[:-1]
        ], dim=0)

        return self._with_global(h_sphere_pred, torch.stack(all_global_out, dim=0), batch, num_topics)
    #end hidden_states

    def _raw_logits_from_hidden(self, h_sphere_pred):
        """Applies mlp_modules (see _apply_head) to a hidden state from
        hidden_states(), producing the uncapped scalar per-topic mastery
        logit. If out_bias is set (--out-bias), each topic's own bias is
        added on top, unmediated by any of the shared layers above -- see
        __init__'s out_bias comment."""
        seq, batch, num_topics, _ = h_sphere_pred.shape
        h_flat = h_sphere_pred.reshape(seq, batch * num_topics, 2 * self.hidden_size)
        sphere_out = _apply_head(self, h_flat)
        sphere_out = sphere_out.reshape(seq, batch, num_topics)
        if self.out_bias is not None:
            sphere_out = sphere_out + self.out_bias
        #end if
        return sphere_out
    #end _raw_logits_from_hidden

    def logits_from_hidden(self, h_sphere_pred):
        """_raw_logits_from_hidden, soft-capped to (-logit_softcap,
        logit_softcap) as logit_softcap * tanh(x / logit_softcap). Applied
        here rather than in forward() so callers that go through
        hidden_states()/logits_from_hidden() directly (QuizRankingWrapper)
        get the cap too. logit_softcap None/0 disables it."""
        logits = self._raw_logits_from_hidden(h_sphere_pred)
        if self.logit_softcap:
            logits = self.logit_softcap * torch.tanh(logits / self.logit_softcap)
        #end if
        return logits
    #end logits_from_hidden

    def forward(self, spheres, edge_index, edge_type):
        """spheres: (seq, batch, num_topics, TOPIC_INPUT_LENGTH)."""
        return self.logits_from_hidden(self.hidden_states(spheres, edge_index, edge_type))
    #end forward
#end xKTGNNModel


class GRUModel(nn.Module):
    """GRU-only ablation of xKTGNNModel: identical except the RGCN is
    removed. Each topic's hidden state evolves independently from its own
    [exposure, hints, correct, dt] observations -- no information flows
    between topics through the topic states -- so comparing against
    xKTGNNModel isolates what the graph contributes.

    The only cross-topic path is the per-example student state: student_gru
    (h_global_init at t=0) consumes each step's student-level one-hot
    interaction (student_interaction_input), and its (t-1 shifted) state is
    concatenated onto every topic's hidden state before the MLP head. With no
    RGCN, it is carried directly from step to step rather than round-tripping
    through a global graph node as in xKTGNNModel.

    Everything else is kept the same so the comparison is apples to apples:
    the batched sgru_l0 (gru_layers - 1 layers, see --gru-layers), the sequential sgru_l1 cell (GRUCell or
    MultiGRU) with truncated BPTT, the learned initial hidden states, the
    prediction head, out_bias, and the t-1 shift.
    Parameter names match xKTGNNModel's (minus rgcn.*).

    --local: with no graph there are no neighbors, so only the spheres
    exposed at a timestep are updated; every other sphere's hidden state is
    held at its previous-timestep value.

    edge_index/edge_type are accepted by hidden_states/forward for interface
    parity with xKTGNNModel, but ignored.
    """

    def __init__(self, dropout, use_compile=True, bptt_steps=TRUNCATED_BPTT_STEPS, local=False,
                 multiple_gru=False, num_topics: Optional[int] = None, out_bias: bool = False,
                 hidden_size: int = HIDDEN_SHAPE, gru_layers: int = 3, mlp_layers: int = 2,
                 layernorm: bool = True):
        super().__init__()

        if num_topics is None:
            raise ValueError("GRUModel requires num_topics (student_gru's input is 2 * num_topics wide)")
        #end if

        # See xKTGNNModel.__init__.
        self.hidden_size = hidden_size

        self.bptt_steps = bptt_steps
        self.local = local
        self.multiple_gru = multiple_gru

        # See _init_gru_layers/--gru-layers.
        _init_gru_layers(self, TOPIC_INPUT_LENGTH, self.hidden_size, gru_layers, multiple_gru, dropout)

        # The per-example student state -- see class docstring.
        self.h_global_init = nn.Parameter(torch.randn(self.hidden_size))
        self.student_gru = nn.GRUCell(2 * num_topics, self.hidden_size)

        # The head's input is [topic hidden state | student state] per
        # topic. mlp_layers: see _init_head/--mlp-layers.
        _init_head(self, 2 * self.hidden_size, self.hidden_size, mlp_layers, dropout, layernorm)

        # See xKTGNNModel.__init__'s out_bias comment.
        if out_bias:
            self.out_bias = nn.Parameter(torch.zeros(num_topics))
        else:
            self.register_parameter("out_bias", None)
        #end if/else

        # See xKTGNNModel.__init__ for why only _step (not all of forward)
        # is compiled.
        self._step = torch.compile(self._step, dynamic=True) if use_compile else self._step
    #end __init__

    def _step(self, l0_out_t, h_sphere, h_global, student_in_t, update_mask=None, exposure=None):
        """One sequential timestep of layer 1 and of student_gru. Returns
        (h_new, h_global_new): the new (batch * num_topics, H) topic hidden
        state and the new (batch, H) student state. student_in_t: (batch,
        2 * num_topics), this timestep's student_interaction_input.
        update_mask/exposure: see xKTGNNModel._step -- update_mask covers
        the topic states only; the student state is always updated."""
        if self.multiple_gru:
            h_new = self.sgru_l1(l0_out_t, h_sphere, exposure)
        else:
            h_new = self.sgru_l1(l0_out_t, h_sphere)
        #end if/else

        if update_mask is not None:
            h_new = torch.where(update_mask, h_new, h_sphere)
        #end if

        h_global_new = self.student_gru(student_in_t, h_global)

        return h_new, h_global_new
    #end _step

    # Shared verbatim with xKTGNNModel (same head, same init expansion,
    # same student-state concatenation).
    _expand_seq_init = staticmethod(xKTGNNModel._expand_seq_init)
    _expand_cell_init = staticmethod(xKTGNNModel._expand_cell_init)
    _with_global = xKTGNNModel._with_global
    mlp_modules = xKTGNNModel.mlp_modules
    mlp_parameters = xKTGNNModel.mlp_parameters
    # Uncapped: the soft-cap is xKTGNNModel-only.
    logits_from_hidden = xKTGNNModel._raw_logits_from_hidden

    def hidden_states(self, spheres, edge_index=None, edge_type=None):
        """spheres: (seq, batch, num_topics, TOPIC_INPUT_LENGTH). Returns the
        hidden state that feeds the MLP head -- shape (seq, batch,
        num_topics, 2 * hidden_size), the per-topic concatenation of the
        t-1 shifted layer-1 GRU hidden state and the t-1 shifted student
        state (see xKTGNNModel._with_global). edge_index/edge_type are
        ignored."""
        seq, batch, num_topics = spheres.shape[0], spheres.shape[1], spheres.shape[2]

        sphere_dynamic = spheres.reshape(seq, batch * num_topics, TOPIC_INPUT_LENGTH)

        s_l0_out = _run_sgru_l0(self, sphere_dynamic)

        h_sphere = self._expand_cell_init(self.s_l1_init, batch * num_topics)
        h_global = self._expand_cell_init(self.h_global_init, batch)

        all_out = []
        all_global_out = []
        for t in range(seq):
            exposure_t = None
            if self.local or self.multiple_gru:
                exposure_t = spheres[t, :, :, 0].reshape(batch * num_topics, 1)  # raw exposure count
            #end if

            update_mask = (exposure_t > 0) if self.local else None
            gru_exposure = exposure_t if self.multiple_gru else None
            student_in_t = student_interaction_input(spheres[t])  # (batch, 2 * num_topics)

            h_sphere, h_global = self._step(s_l0_out[t], h_sphere, h_global, student_in_t, update_mask, gru_exposure)
            all_out.append(h_sphere)
            all_global_out.append(h_global)

            if (t + 1) % self.bptt_steps == 0:
                h_sphere = h_sphere.detach()
                h_global = h_global.detach()
            #end if
        #end for

        sphere_seq = torch.stack(all_out, dim=0)  # (seq, batch * N, H)

        # Shift: predictions at t use the hidden state from t-1; t=0 uses the
        # learned initial hidden state.
        h_sphere_pred = torch.cat([
            self._expand_cell_init(self.s_l1_init, batch * num_topics).unsqueeze(0),
            sphere_seq[:-1]
        ], dim=0)

        return self._with_global(h_sphere_pred, torch.stack(all_global_out, dim=0), batch, num_topics)
    #end hidden_states

    def forward(self, spheres, edge_index=None, edge_type=None):
        """spheres: (seq, batch, num_topics, TOPIC_INPUT_LENGTH)."""
        return self.logits_from_hidden(self.hidden_states(spheres, edge_index, edge_type))
    #end forward
#end GRUModel


class xKTGNNWithConcepts(nn.Module):
    """xKTGNNModel plus trained per-topic concept/answer embeddings.

    Each topic has three learned embedding vectors (size HIDDEN_SHAPE, same
    as the GRU hidden state): a "concept" embedding, a "correct" embedding,
    and an "incorrect" embedding. At each timestep, for each topic, one of
    these three is concatenated onto that topic's GRU hidden state before
    the RGCN sees it: the topic with nonzero exposure this timestep (there
    is at most one per batch element, per the input's construction) uses its
    "correct" embedding if the input's `correct` feature (TOPIC_INPUT_LENGTH
    index 2) is 1, else its "incorrect" embedding; every other topic (zero
    exposure this timestep) uses its plain "concept" embedding. This keeps
    the RGCN's input width at 2 * HIDDEN_SHAPE while its hidden/output width
    stays HIDDEN_SHAPE (needed so the RGCN output can still be fed back into
    sgru_l1's hidden state, and to keep the prediction head's input width
    unchanged). Because the RGCN's input and hidden widths now differ,
    RGCNBlock's first-layer residual connection is not well-defined -- see
    RGCNBlock's docstring -- so this is not a plain drop-in widening of
    xKTGNNModel's RGCN.

    It also carries a per-example "global" node: an extra node appended to
    the graph at every timestep, joined to every topic node of *that example*
    by its own relation type (see
    build_relation_adjacency_with_global_node), so the RGCN itself produces
    one HIDDEN_SHAPE vector per (example, timestep) summarizing that
    student's whole topic state -- rather than the BxTxN per-topic vectors a
    second GRU used to supply. That (t-1 shifted) vector is concatenated onto
    each topic's hidden state, broadcast across topics, so the head's input
    is two hidden_size-wide blocks. The global node is recurrent in the same sense the
    topic nodes are: its RGCN output at step t (h_global_init at t=0) is
    stepped by student_gru on step t+1's student-level one-hot interaction
    (student_interaction_input, DKT+'s 2 * num_topics encoding), and that
    becomes its input row at step t+1, with zeros in the half where a topic
    has its concept embedding.

    num_misconceptions is accepted for interface parity with the
    misconception+sphere models elsewhere in this project (e.g.
    xktsim_model.xKTGNNModel), but is otherwise unused here: Junyi has no
    misconception data, so -- like xKTGNNModel -- this model only has a
    topic/sphere branch.
    """

    def __init__(self, num_relations, num_bases, num_spheres, num_misconceptions,
                 dropout, use_compile=True, bptt_steps=TRUNCATED_BPTT_STEPS, local=False,
                 multiple_gru=False, out_bias: bool = False, full_gnn: bool = False,
                 out_global: bool = True, in_global: bool = True, hidden_size: int = HIDDEN_SHAPE,
                 gru_layers: int = 2, gnn_layers: int = 2, mlp_layers: int = 2,
                 layernorm: bool = True, gnn_bias: bool = True):
        super().__init__()

        # See xKTGNNModel.__init__.
        self.hidden_size = hidden_size

        # Relation count of the *input* graph (the topic prerequisite edges
        # the caller supplies via edge_index/edge_type). The RGCN itself is
        # built with one relation more than this: index `global_relation`
        # below is reserved for the per-example global node's edges and never
        # appears in the caller's edge_type.
        self.num_relations = num_relations
        self.global_relation = num_relations
        self.num_spheres = num_spheres
        self.num_misconceptions = num_misconceptions
        self.bptt_steps = bptt_steps
        # See xKTGNNModel.__init__/hidden_states for --local's semantics.
        self.local = local
        # See MultiGRU/--multiple-gru (xKTGNNModel.__init__).
        self.multiple_gru = multiple_gru
        # See --out-global/--in-global (xKTGNNModel.__init__).
        self.out_global = out_global
        self.in_global = in_global
        # See RGCNConv/--full-gnn (xKTGNNModel.__init__): each relation --
        # including the global node's own type -- gets its own full weight
        # matrix instead of a basis-decomposed one.
        self.full_gnn = full_gnn

        # See _init_gru_layers/--gru-layers. Defaults to one layer shallower
        # than xKTGNNModel (sgru_l0 is a single layer here).
        _init_gru_layers(self, TOPIC_INPUT_LENGTH, self.hidden_size, gru_layers, multiple_gru, dropout)

        # The per-example global node (see class docstring). Its RGCN input
        # row is [student_gru output | zeros], mirroring a topic's
        # [sgru_l1 output | concept embedding]:
        #   - h_global_init: the previous-timestep output at t=0, and the
        #     head's fallback at prediction step 0 (see hidden_states).
        #   - student_gru: steps the global node's previous-timestep RGCN
        #     output on this timestep's student-level one-hot interaction
        #     (student_interaction_input), the way sgru_l1 steps a topic's.
        #   - zeros: the global node's stand-in for a topic's concept/answer
        #     embedding. A concept or correctness embedding has no meaning
        #     for a representation of the student's behavior as a whole.
        self.h_global_init = nn.Parameter(torch.randn(self.hidden_size))
        self.student_gru = nn.GRUCell(2 * num_spheres, self.hidden_size)

        # Three trained embeddings per topic, one of which is concatenated to
        # that topic's GRU hidden state before the RGCN sees it each
        # timestep -- concept_embedding for a topic not exposed this
        # timestep, correct_embedding/incorrect_embedding for the (at most
        # one) topic exposed this timestep, selected by that timestep's
        # `correct` feature. See class docstring and _step.
        self.concept_embedding = nn.Embedding(num_spheres, self.hidden_size)
        self.correct_embedding = nn.Embedding(num_spheres, self.hidden_size)
        self.incorrect_embedding = nn.Embedding(num_spheres, self.hidden_size)

        # num_relations + 1: the extra relation type carries the global
        # node's edges (see global_relation above). gnn_layers: see
        # --gnn-layers.
        self.rgcn = RGCNBlock(num_relations + 1, num_bases, 2 * self.hidden_size, self.hidden_size, self.hidden_size, dropout,
                              full_gnn=full_gnn, num_layers=gnn_layers, layernorm=layernorm,
                              gnn_bias=gnn_bias)

        # The head's input is [RGCN hidden state | global-node vector] per
        # topic, each hidden_size wide -- see hidden_states. The second block
        # is the one per-example vector, identical for every topic of a given
        # (example, timestep). mlp_layers: see _init_head/--mlp-layers.
        _init_head(self, 2 * self.hidden_size, self.hidden_size, mlp_layers, dropout, layernorm)

        # --out-bias: see xKTGNNModel.__init__'s out_bias comment -- same
        # per-topic bypass bias, sized to num_spheres (this class's topic
        # count).
        if out_bias:
            self.out_bias = nn.Parameter(torch.zeros(num_spheres))
        else:
            self.register_parameter("out_bias", None)
        #end if/else

        self.forget_gru_gnn = nn.Linear(2 * self.hidden_size, 1)
        # Bias the gate toward carrying h_sphere (rather than a 50/50 blend)
        # at initialization, per the standard LSTM-forget-bias / Highway-Network
        # transform-gate-bias trick for stabilizing early training.
        # nn.init.constant_(self.forget_gru_gnn.bias, -1.0)
        # self.combine = nn.Linear(2 * HIDDEN_SHAPE, HIDDEN_SHAPE)

        # See xKTGNNModel.__init__ for why only _step (not all of forward)
        # is compiled.
        self._step = torch.compile(self._step, dynamic=True) if use_compile else self._step
    #end __init__

    def _step(self, l0_out_t, h_sphere, h_global, student_in_t, step_concept_emb, relation_adjacency,
              in_degree, batch, num_topics, update_mask=None, exposure=None, send_mask=None):
        """One sequential timestep: fold this step's layer-0 GRU output into
        layer 1's hidden state, concatenate this timestep's per-topic
        concept/answer embedding, step student_gru to build the per-example
        global node's input row, then run RGCN over the (num_topics + 1)-node
        graph. Returns (rgcn_out, h_global_new):
          - rgcn_out: (batch * num_topics, H), the topic hidden state that
            both feeds the next timestep and is recorded for the
            prediction head.
          - h_global_new: (batch, H), this step's one-vector-per-example
            global read-out, which student_gru steps into the global node's
            input row at the next timestep.

        step_concept_emb: (batch, num_topics, H) -- already resolved per
        topic to concept_embedding/correct_embedding/incorrect_embedding for
        this timestep (see hidden_states).

        h_global: (batch, H) -- the global node's previous-timestep output
        (h_global_init at t=0).

        student_in_t: (batch, 2 * num_topics) -- this timestep's
        student_interaction_input, the one-hot correct/incorrect interaction
        student_gru consumes.

        update_mask: optional (batch * num_topics, 1) bool tensor (see
        xKTGNNModel._step / hidden_states / --local). Where False, the
        GRUCell+RGCN update is discarded and the incoming h_sphere (this
        node's previous-timestep value) is kept instead. It covers the topic
        nodes only: the global node is a read-out over the whole example and
        is always updated.

        exposure: (batch * num_topics, 1) tensor of each node's raw exposure
        this timestep -- required (non-None) iff self.multiple_gru, see
        MultiGRU/--multiple-gru.

        send_mask: optional (batch, num_topics + 1, 1) 0/1 tensor (see
        xKTGNNModel._step / --local)."""
        if self.multiple_gru:
            h_new = self.sgru_l1(l0_out_t, h_sphere, exposure)
        else:
            h_new = self.sgru_l1(l0_out_t, h_sphere)
        #end if/else

        sphere_last = h_new.reshape(batch, num_topics, self.hidden_size)
        sphere_with_concept = torch.cat([sphere_last, step_concept_emb], dim=-1)  # (batch, num_topics, 2H)

        # The global node's input row, the (num_topics)-th node of every
        # batch element's graph: student_gru's update of its previous output,
        # then zeros where a topic has its concept/answer embedding.
        h_student = self.student_gru(student_in_t, h_global)  # (batch, H)
        global_row = torch.cat([
            h_student.unsqueeze(1),
            h_student.new_zeros(batch, 1, self.hidden_size),
        ], dim=-1)  # (batch, 1, 2H)

        rgcn_in = torch.cat([sphere_with_concept, global_row], dim=1)  # (batch, num_topics + 1, 2H)

        rgcn_all = self.rgcn(rgcn_in, relation_adjacency, in_degree, send_mask)  # (batch, num_topics + 1, H)
        h_global_new = rgcn_all[:, num_topics]  # (batch, H)
        rgcn_out = rgcn_all[:, :num_topics].reshape(batch * num_topics, self.hidden_size)

        if update_mask is not None:
            rgcn_out = torch.where(update_mask, rgcn_out, h_sphere)
        #end if

        forget = torch.sigmoid(self.forget_gru_gnn(torch.concat(
            [rgcn_out.detach(), h_sphere.detach()], dim = -1
        )))
        rgcn_out = forget * rgcn_out + (1 - forget) * h_sphere

        return rgcn_out, h_global_new
    #end _step

    @staticmethod
    def _expand_seq_init(init, batch_nodes):
        """Learned h0 -> (num_layers, batch_nodes, H) for nn.GRU.
        init shape: (num_layers, H)."""
        return init.unsqueeze(1).expand(-1, batch_nodes, -1).contiguous()
    #end _expand_seq_init

    @staticmethod
    def _expand_cell_init(init, batch_nodes):
        """Learned h0 -> (batch_nodes, H) for nn.GRUCell. init shape: (H,)."""
        return init.unsqueeze(0).expand(batch_nodes, -1).contiguous()
    #end _expand_cell_init

    def mlp_modules(self):
        """The prediction head applied to the (global-augmented,
        previous-timestep) RGCN hidden state: (sl1 -> sdropout ->
        slayernorm) per hidden layer -> sout (see _init_head). Exposed so
        callers can single out just this head to freeze/train, leaving the
        GRU+RGCN+concept-embedding trunk untouched."""
        return _head_modules(self)
    #end mlp_modules

    def mlp_parameters(self):
        for m in self.mlp_modules():
            yield from m.parameters()
        #end for
        if self.out_bias is not None:
            yield self.out_bias
        #end if
    #end mlp_parameters

    def hidden_states(self, spheres, edge_index, edge_type):
        """spheres: (seq, batch, num_topics, TOPIC_INPUT_LENGTH), where
        num_topics must equal num_spheres (the size the concept embedding
        table was constructed with). Returns the hidden state that feeds the
        MLP head (mlp_modules) -- shape (seq, batch, num_topics,
        2 * hidden_size), the per-topic concatenation of the shifted RGCN
        hidden state and the shifted per-example global-node vector
        (broadcast across topics), in that order."""
        seq, batch, num_topics = spheres.shape[0], spheres.shape[1], spheres.shape[2]

        sphere_dynamic = spheres.reshape(seq, batch * num_topics, TOPIC_INPUT_LENGTH)

        # Dense per-relation adjacency, shared by every batch element and
        # timestep -- built once and cached across forward calls (see
        # _cached_relation_adjacency) rather than replicated per-graph (see
        # build_relation_adjacency). It covers num_topics + 1
        # nodes and self.num_relations + 1 relations: the extra node is the
        # per-example global read-out node, joined to every topic by the
        # extra (otherwise unused) relation type. Sharing the adjacency
        # across the batch shares only the edge pattern -- RGCNConv keeps the
        # batch axis separate, so no example's features ever reach another's
        # global node (see build_relation_adjacency_with_global_node).
        relation_adjacency, in_degree = _cached_relation_adjacency(
            self, edge_index, edge_type, num_topics, sphere_dynamic.dtype)

        # --local: symmetric (num_topics, num_topics) adjacency (any relation,
        # either direction) used to find each timestep's exposed spheres'
        # neighbors -- built once per forward call, same as relation_adjacency.
        # Built from the topic-topic block only: the global node is adjacent
        # to everything, so including its relation type here would make every
        # sphere a neighbor of every other and turn --local into a no-op.
        neighbor_adjacency = None
        if self.local:
            topic_block = relation_adjacency[:self.global_relation, :num_topics, :num_topics]
            any_relation = topic_block.sum(dim=0) > 0
            neighbor_adjacency = (any_relation | any_relation.t()).to(sphere_dynamic.dtype)
        #end if

        # The layers below the last are independent of the RGCN feedback
        # loop -- run them over the full sequence in one batched
        # (cuDNN-fused) call rather than stepping through them inside the
        # Python loop below (a no-op under gru_layers == 1).
        s_l0_out = _run_sgru_l0(self, sphere_dynamic)

        # Last layer + RGCN: inherently sequential -- the RGCN output at step t
        # feeds back into the last layer's hidden state for step t+1.
        h_sphere = self._expand_cell_init(self.s_l1_init, batch * num_topics)
        # The global node's state is carried the same way, one vector per
        # batch element (not per topic) -- see _step.
        h_global = self._expand_cell_init(self.h_global_init, batch)

        # Per-topic concept/answer embeddings, looked up once and shared
        # across every batch element and timestep -- which one applies to a
        # given (batch, topic) is resolved per timestep below.
        topic_ids = torch.arange(num_topics, device=spheres.device)
        concept_emb = self.concept_embedding(topic_ids).unsqueeze(0)  # (1, num_topics, H)
        correct_emb = self.correct_embedding(topic_ids).unsqueeze(0)  # (1, num_topics, H)
        incorrect_emb = self.incorrect_embedding(topic_ids).unsqueeze(0)  # (1, num_topics, H)

        all_rgcn_out = []  # per-topic RGCN outputs per timestep
        all_global_out = []  # the one global-node vector per example, per timestep
        for t in range(seq):
            exposure_t = spheres[t, :, :, 0]  # (batch, num_topics), raw exposure count
            exposed_t = exposure_t > 0  # (batch, num_topics)

            # Per topic: correct_embedding/incorrect_embedding where exposed
            # this timestep (selected by the `correct` feature, index 2 --
            # see TOPIC_INPUT_LENGTH), concept_embedding elsewhere.
            correct_t = spheres[t, :, :, 2] > 0  # (batch, num_topics)
            answer_emb = torch.where(correct_t.unsqueeze(-1), correct_emb, incorrect_emb)  # (batch, num_topics, H)
            step_concept_emb = torch.where(exposed_t.unsqueeze(-1), answer_emb, concept_emb)  # (batch, num_topics, H)

            update_mask = None
            send_mask = None
            if self.local:
                # A sphere is updated this step iff it was itself exposed, or
                # a graph neighbor of it was exposed -- every other sphere's
                # hidden state is held at its previous-timestep value.
                neighbor_exposed_t = torch.matmul(exposed_t.to(neighbor_adjacency.dtype), neighbor_adjacency) > 0
                update_mask = (exposed_t | neighbor_exposed_t).reshape(batch * num_topics, 1)
                # Only the exposed spheres and the global node send messages.
                send_mask = _local_send_mask(exposed_t, sphere_dynamic.dtype)  # (batch, num_topics + 1, 1)
            #end if

            gru_exposure = exposure_t.reshape(batch * num_topics, 1) if self.multiple_gru else None
            student_in_t = student_interaction_input(spheres[t])  # (batch, 2 * num_topics)

            h_sphere, h_global = self._step(
                s_l0_out[t], h_sphere, h_global, student_in_t, step_concept_emb, relation_adjacency,
                in_degree, batch, num_topics, update_mask, gru_exposure, send_mask
            )
            all_rgcn_out.append(h_sphere.reshape(batch, num_topics, self.hidden_size))
            all_global_out.append(h_global)

            if (t + 1) % self.bptt_steps == 0:
                h_sphere = h_sphere.detach()
                # The global node's carried state is part of the same
                # recurrence, so it gets truncated on the same schedule.
                h_global = h_global.detach()
            #end if
        #end for

        all_rgcn_out = torch.stack(all_rgcn_out, dim=0)  # (seq, batch, N, H)
        sphere_seq = all_rgcn_out.reshape(seq, batch * num_topics, self.hidden_size)

        global_seq = torch.stack(all_global_out, dim=0)  # (seq, batch, H)

        # Shift: predictions at t use the hidden state from t-1; t=0 uses the
        # learned initial hidden state.
        h_sphere_pred = torch.cat([
            self._expand_cell_init(self.s_l1_init, batch * num_topics).unsqueeze(0),
            sphere_seq[:-1]
        ], dim=0)

        # The global-node vector gets the same t-1 shift, and for the same
        # reason: it read the topic states after they had consumed timestep
        # t's input -- which includes that step's `correct` feature, i.e. the
        # very label the head is asked to predict at t -- so feeding its
        # step-t output to the head at t would leak the answer. Position 0
        # falls back to the learned h_global_init, exactly as h_sphere_pred
        # falls back to s_l1_init.
        global_pred = torch.cat([
            self._expand_cell_init(self.h_global_init, batch).unsqueeze(0),
            global_seq[:-1]
        ], dim=0)  # (seq, batch, H)

        # One vector per example per timestep, so every topic of a given
        # (example, timestep) sees the same one: broadcast over the topic
        # axis to line up with the per-topic blocks it is concatenated with.
        global_pred = global_pred.unsqueeze(2).expand(seq, batch, num_topics, self.hidden_size)
        global_pred = global_pred.reshape(seq, batch * num_topics, self.hidden_size)

        h_sphere_pred = torch.cat([h_sphere_pred, global_pred], dim=-1)

        return h_sphere_pred.reshape(seq, batch, num_topics, 2 * self.hidden_size)
    #end hidden_states

    def logits_from_hidden(self, h_sphere_pred):
        """Applies mlp_modules (sl1 -> sdropout -> slayernorm -> sout) to a
        hidden state from hidden_states(), producing the scalar per-topic
        mastery logit forward() returns. If out_bias is set (--out-bias),
        each topic's own bias is added on top, unmediated by any of the
        shared layers above -- see __init__'s out_bias comment."""
        seq, batch, num_topics, _ = h_sphere_pred.shape
        h_flat = h_sphere_pred.reshape(seq, batch * num_topics, 2 * self.hidden_size)
        sphere_out = _apply_head(self, h_flat)
        sphere_out = sphere_out.reshape(seq, batch, num_topics)
        if self.out_bias is not None:
            sphere_out = sphere_out + self.out_bias
        #end if
        return sphere_out
    #end logits_from_hidden

    def forward(self, spheres, edge_index, edge_type):
        """spheres: (seq, batch, num_topics, TOPIC_INPUT_LENGTH)."""
        return self.logits_from_hidden(self.hidden_states(spheres, edge_index, edge_type))
    #end forward
#end xKTGNNWithConcepts


def _run_truncated(rnn, x, h, bptt_steps):
    """Runs the seq-first nn.GRU rnn over x from initial state h in segments
    of bptt_steps timesteps, detaching the hidden state between them -- so
    no gradient reaches further back than bptt_steps through it. Each
    segment is still one fused call. Returns (out, h_n) like nn.GRU."""
    seq = x.shape[0]
    outs = []
    for start in range(0, seq, bptt_steps):
        out, h = rnn(x[start:start + bptt_steps], h)
        outs.append(out)
        if start + bptt_steps < seq:
            h = h.detach()
        #end if
    #end for
    return torch.cat(outs, dim=0), h
#end _run_truncated


def _hold_unupdated(values, update_mask, init):
    """--local for GRUModelWithRGCN, which has no sequential loop to hold a
    state in: replaces values[t, m] wherever update_mask[t, m] is False by
    the most recent values[s, m] (s < t) whose update_mask was True, or by
    init[m] if there is none yet -- the same carry-forward the interleaved
    models get by keeping h_sphere in _step.

    values: (seq, M, H). update_mask: (seq, M) bool. init: (M, H)."""
    seq = values.shape[0]
    steps = torch.arange(seq, device=values.device).unsqueeze(1)  # (seq, 1)
    # Index of the latest updated step at or before t, -1 if none yet.
    last = torch.where(update_mask, steps, -1).cummax(dim=0).values  # (seq, M)
    gathered = values.gather(0, last.clamp(min=0).unsqueeze(-1).expand(-1, -1, values.shape[-1]))
    return torch.where((last >= 0).unsqueeze(-1), gathered, init.unsqueeze(0))
#end _hold_unupdated


class GRUModelWithRGCN(nn.Module):
    """Non-interleaved counterpart of xKTGNNModel/xKTGNNWithConcepts (see
    --gnn-out): the whole gru_layers-deep per-topic GRU stack runs over every
    timestep first, with no RGCN feedback into it, and the RGCN is then
    applied once per timestep to that step's GRU output. The RGCN output
    never feeds back into the GRU, so every timestep's graph is processed in
    one batched call (seq * batch graphs) instead of a sequential loop.

    The GRU stack keeps the interleaved models' split -- sgru_l0 (the first
    gru_layers - 1 layers) and sgru_l1 (the last) -- but here sgru_l1 is a
    one-layer sequence GRU rather than a cell (see _init_gru_layers'
    seq_l1).

    The per-example global node mirrors xKTGNNModel's: its RGCN input row at
    step t is student_gru's state after consuming steps 0..t's
    student_interaction_input. With no feedback, student_gru runs over the
    whole sequence too (from h_global_init), and the global node's RGCN
    output at t is what the head sees (t-1 shifted, see _with_global).

    Supports every xKTGNNModel/xKTGNNWithConcepts option:
      - concepts (--with-concepts): as in xKTGNNWithConcepts -- the step's
        concept/answer embedding is concatenated onto each topic's GRU
        output before the RGCN (whose input is then 2 * hidden_size wide),
        and zeros onto the global row; each topic's RGCN output is then
        blended with that step's GRU output through a learned sigmoid gate
        (forget_gru_gnn).
      - local: only the exposed spheres and the global node send messages
        (send_mask, as in xKTGNNModel); a sphere that is neither exposed nor
        a neighbor of an exposed sphere keeps its last updated RGCN output
        (s_l1_init before its first update) -- see _hold_unupdated. The GRU
        itself still steps every sphere every timestep.
      - multiple_gru, full_gnn, out_global/in_global, out_bias, hidden_size,
        gru_layers/gnn_layers/mlp_layers, layernorm, gnn_bias,
        logit_softcap: as in xKTGNNModel (the soft-cap applies under
        concepts too).
      - bptt_steps: there is no GRU+RGCN recurrence here, but sgru_l1 and
        student_gru are run in bptt_steps-long segments with their state
        detached between them (_run_truncated), so -- as in the interleaved
        models -- no gradient reaches further back than bptt_steps through
        them. sgru_l0 runs untruncated, as it does there.
    """

    def __init__(self, num_relations, num_bases, dropout, use_compile=True,
                 bptt_steps=TRUNCATED_BPTT_STEPS, local=False, multiple_gru=False,
                 num_topics: Optional[int] = None, out_bias: bool = False,
                 full_gnn: bool = False, out_global: bool = True, in_global: bool = True,
                 hidden_size: int = HIDDEN_SHAPE, gru_layers: int = 3, gnn_layers: int = 2,
                 mlp_layers: int = 2, layernorm: bool = True, gnn_bias: bool = True,
                 concepts: bool = False, logit_softcap: Optional[float] = LOGIT_SOFTCAP):
        super().__init__()

        if num_topics is None:
            raise ValueError("GRUModelWithRGCN requires num_topics (student_gru's input is 2 * num_topics wide)")
        #end if

        # See xKTGNNModel.__init__ for each of these.
        self.logit_softcap = logit_softcap
        self.hidden_size = hidden_size
        self.num_relations = num_relations
        self.global_relation = num_relations
        self.bptt_steps = bptt_steps
        self.full_gnn = full_gnn
        self.local = local
        self.multiple_gru = multiple_gru
        self.out_global = out_global
        self.in_global = in_global
        self.concepts = concepts

        _init_gru_layers(self, TOPIC_INPUT_LENGTH, self.hidden_size, gru_layers, multiple_gru, dropout, seq_l1=True)

        # The per-example global node -- see class docstring. A sequence GRU
        # rather than xKTGNNModel's GRUCell, since it runs over the whole
        # sequence up front.
        self.h_global_init = nn.Parameter(torch.randn(self.hidden_size))
        self.student_gru = nn.GRU(2 * num_topics, self.hidden_size)

        # See xKTGNNWithConcepts.__init__.
        if concepts:
            self.concept_embedding = nn.Embedding(num_topics, self.hidden_size)
            self.correct_embedding = nn.Embedding(num_topics, self.hidden_size)
            self.incorrect_embedding = nn.Embedding(num_topics, self.hidden_size)
        #end if

        # num_relations + 1: the extra relation type carries the global
        # node's edges. Under concepts each node's input is [GRU output |
        # concept/answer embedding] -- see xKTGNNWithConcepts.
        rgcn_in_size = (2 if concepts else 1) * self.hidden_size
        self.rgcn = RGCNBlock(num_relations + 1, num_bases, rgcn_in_size, self.hidden_size, self.hidden_size, dropout,
                              full_gnn=full_gnn, num_layers=gnn_layers, layernorm=layernorm,
                              gnn_bias=gnn_bias)

        _init_head(self, 2 * self.hidden_size, self.hidden_size, mlp_layers, dropout, layernorm)

        # See xKTGNNModel.__init__'s out_bias comment.
        if out_bias:
            self.out_bias = nn.Parameter(torch.zeros(num_topics))
        else:
            self.register_parameter("out_bias", None)
        #end if/else

        if concepts:
            self.forget_gru_gnn = nn.Linear(2 * self.hidden_size, 1)
        else:
            self.register_module("forget_gru_gnn", None)
        #end if/else

        # Only the graph step is compiled, as in xKTGNNModel; its leading
        # (seq * batch) axis varies per batch, hence dynamic=True.
        self._graph = torch.compile(self._graph, dynamic=True) if use_compile else self._graph
    #end __init__

    def _graph(self, gru_out, h_student, step_concept_emb, relation_adjacency, in_degree, send_mask=None):
        """The RGCN over every (timestep, example) graph at once. gru_out:
        (G, num_topics, H), sgru_l1's output, G = seq * batch. h_student:
        (G, H), student_gru's state. step_concept_emb: (G, num_topics, H)
        under concepts, else None. send_mask: optional (G, num_topics + 1,
        1), see --local. Returns (rgcn_out (G, num_topics, H), h_global
        (G, H))."""
        num_topics = gru_out.shape[1]

        topic_rows = gru_out
        global_row = h_student.unsqueeze(1)  # (G, 1, H)
        if self.concepts:
            topic_rows = torch.cat([topic_rows, step_concept_emb], dim=-1)
            global_row = torch.cat([global_row, torch.zeros_like(global_row)], dim=-1)
        #end if

        rgcn_all = self.rgcn(torch.cat([topic_rows, global_row], dim=1), relation_adjacency, in_degree, send_mask)
        rgcn_out = rgcn_all[:, :num_topics]

        if self.concepts:
            forget = torch.sigmoid(self.forget_gru_gnn(torch.cat(
                [rgcn_out.detach(), gru_out.detach()], dim=-1
            )))
            rgcn_out = forget * rgcn_out + (1 - forget) * gru_out
        #end if

        return rgcn_out, rgcn_all[:, num_topics]
    #end _graph

    # Shared verbatim with xKTGNNModel.
    _expand_seq_init = staticmethod(xKTGNNModel._expand_seq_init)
    _expand_cell_init = staticmethod(xKTGNNModel._expand_cell_init)
    _with_global = xKTGNNModel._with_global
    mlp_modules = xKTGNNModel.mlp_modules
    mlp_parameters = xKTGNNModel.mlp_parameters
    _raw_logits_from_hidden = xKTGNNModel._raw_logits_from_hidden
    logits_from_hidden = xKTGNNModel.logits_from_hidden

    def _step_concept_emb(self, spheres):
        """(seq, batch, num_topics, H): per topic, correct_embedding/
        incorrect_embedding where exposed at that step (selected by the
        `correct` feature), concept_embedding elsewhere -- see
        xKTGNNWithConcepts.hidden_states."""
        topic_ids = torch.arange(spheres.shape[2], device=spheres.device)
        exposed = (spheres[..., 0] > 0).unsqueeze(-1)
        correct = (spheres[..., 2] > 0).unsqueeze(-1)
        answer_emb = torch.where(correct, self.correct_embedding(topic_ids), self.incorrect_embedding(topic_ids))
        return torch.where(exposed, answer_emb, self.concept_embedding(topic_ids))
    #end _step_concept_emb

    def _run_l1(self, s_l0_out, sphere_dynamic):
        """sgru_l1 over the whole sequence from s_l1_init, truncated every
        bptt_steps: (seq, batch * num_topics, H). Under multiple_gru sgru_l1
        is a MultiGRU cell, stepped here on each node's raw exposure."""
        h = self._expand_cell_init(self.s_l1_init, s_l0_out.shape[1])
        if not self.multiple_gru:
            out, _ = _run_truncated(self.sgru_l1, s_l0_out, h.unsqueeze(0), self.bptt_steps)
            return out
        #end if
        exposure = sphere_dynamic[..., 0:1]
        outs = []
        for t in range(s_l0_out.shape[0]):
            h = self.sgru_l1(s_l0_out[t], h, exposure[t])
            outs.append(h)
            if (t + 1) % self.bptt_steps == 0:
                h = h.detach()
            #end if
        #end for
        return torch.stack(outs, dim=0)
    #end _run_l1

    def hidden_states(self, spheres, edge_index, edge_type):
        """spheres: (seq, batch, num_topics, TOPIC_INPUT_LENGTH). Returns the
        MLP head's input, (seq, batch, num_topics, 2 * hidden_size) -- laid
        out exactly as xKTGNNModel.hidden_states'."""
        seq, batch, num_topics = spheres.shape[0], spheres.shape[1], spheres.shape[2]
        nodes = batch * num_topics

        sphere_dynamic = spheres.reshape(seq, nodes, TOPIC_INPUT_LENGTH)

        relation_adjacency, in_degree = _cached_relation_adjacency(
            self, edge_index, edge_type, num_topics, sphere_dynamic.dtype)

        # The whole GRU stack, over the full sequence: sgru_l0, then sgru_l1.
        gru_out = self._run_l1(_run_sgru_l0(self, sphere_dynamic), sphere_dynamic)

        # The global node's input rows, one per (timestep, example).
        student_h0 = self._expand_cell_init(self.h_global_init, batch).unsqueeze(0)  # (1, batch, H)
        h_student, _ = _run_truncated(
            self.student_gru, student_interaction_input(spheres), student_h0, self.bptt_steps)  # (seq, batch, H)

        # --local: see xKTGNNModel.hidden_states, here for every timestep at
        # once.
        update_mask = None
        send_mask = None
        if self.local:
            topic_block = relation_adjacency[:self.global_relation, :num_topics, :num_topics]
            any_relation = topic_block.sum(dim=0) > 0
            neighbor_adjacency = (any_relation | any_relation.t()).to(sphere_dynamic.dtype)

            exposed = spheres[..., 0] > 0  # (seq, batch, num_topics)
            neighbor_exposed = torch.matmul(exposed.to(neighbor_adjacency.dtype), neighbor_adjacency) > 0
            update_mask = (exposed | neighbor_exposed).reshape(seq, nodes)
            send_mask = _local_send_mask(exposed.reshape(seq * batch, num_topics), sphere_dynamic.dtype)
        #end if

        rgcn_out, global_out = self._graph(
            gru_out.reshape(seq * batch, num_topics, self.hidden_size),
            h_student.reshape(seq * batch, self.hidden_size),
            self._step_concept_emb(spheres).reshape(seq * batch, num_topics, self.hidden_size) if self.concepts else None,
            relation_adjacency, in_degree, send_mask)
        sphere_seq = rgcn_out.reshape(seq, nodes, self.hidden_size)

        sphere_init = self._expand_cell_init(self.s_l1_init, nodes)
        if update_mask is not None:
            sphere_seq = _hold_unupdated(sphere_seq, update_mask, sphere_init)
        #end if

        # Shift: predictions at t use the hidden state from t-1; t=0 uses the
        # learned initial hidden state.
        h_sphere_pred = torch.cat([sphere_init.unsqueeze(0), sphere_seq[:-1]], dim=0)

        return self._with_global(h_sphere_pred, global_out.reshape(seq, batch, self.hidden_size), batch, num_topics)
    #end hidden_states

    def forward(self, spheres, edge_index, edge_type):
        """spheres: (seq, batch, num_topics, TOPIC_INPUT_LENGTH)."""
        return self.logits_from_hidden(self.hidden_states(spheres, edge_index, edge_type))
    #end forward
#end GRUModelWithRGCN
