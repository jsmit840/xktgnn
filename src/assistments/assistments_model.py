from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Self-contained (unlike xktsim_model.py) -- ASSISTments has no misconceptions and
# no CS1 adjacency data, so this module deliberately avoids importing
# anything from xktsim_model.py, which loads CS1-specific pickle files as a
# module-level side effect.

HIDDEN_SHAPE = 16
GNN_HIDDEN_SHAPE = 16
# [exposure, hints, correct]. assistments_model.py's Junyi counterpart has a
# fourth feature, dt (hours since the student's previous interaction);
# ASSISTments carries no timestamp, only the order_id ordering, so there is
# nothing to put in that slot -- see preprocess_assistments.py.
TOPIC_INPUT_LENGTH = 3 + 1

# Default truncated BPTT window for the sequential GRUCell+RGCN recurrence
# (xKTGNNModel's bptt_steps): the carried hidden state is detached every
# this-many timesteps, so a label at step t backpropagates through at most
# this many preceding steps of the recurrence (not the whole,
# possibly-thousands-of-steps-long trace). See assistments_train.py's --bptt.
TRUNCATED_BPTT_STEPS = 10

# Relation types the RGCN adds on top of the input topic graph's for the
# per-example global node: one for topic -> global (the read-out), one for
# global -> topic (the broadcast). See build_relation_adjacency_with_global_node.
GLOBAL_RELATIONS = 2


class CausalDotProductAttention(nn.Module):
    """Causal scaled dot-product attention over the sequence axis with
    learned Q/K/V projections.

    Input/output shape: (seq, N, hidden_size).
    Position t can attend only to positions 0..t.
    """

    def __init__(self, hidden_size, dropout=0.0):
        super().__init__()
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.dropout = dropout
    #end __init__

    def forward(self, x):
        xT = x.permute(1, 0, 2)  # (N, seq, H)

        q = self.q_proj(xT)
        k = self.k_proj(xT)
        v = self.v_proj(xT)

        # Fused/flash kernel: never materializes the (N, seq, seq) score
        # matrix that the manual bmm+mask+softmax version did.
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )

        return out.permute(1, 0, 2)  # (seq, N, H)
    #end forward
#end CausalDotProductAttention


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
                                              in_global=False):
    """build_relation_adjacency plus one extra "global" node, index
    num_topics, joined to every topic node by GLOBAL_RELATIONS brand-new
    relation types (indices num_relations and num_relations + 1, unused by
    any edge of the topic prerequisite graph). The returned adjacency has
    num_relations + GLOBAL_RELATIONS relations and num_topics + 1 nodes.

    Each direction gets its own relation type: every topic sends a message
    to the global node under relation num_relations (the read-out, so the
    global node's output is a learned summary of that example's whole topic
    state), and the global node sends one back to every topic under
    relation num_relations + 1 (the broadcast). RGCNConv therefore learns
    separate transforms for the read-out and the broadcast, and neither
    reuses the topic-topic transform.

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
    Neither leaves the global node isolated. The relation count is the same
    either way; a disabled direction's relation just has no edges.
    """
    relation_adjacency = torch.zeros(num_relations + GLOBAL_RELATIONS, num_topics + 1, num_topics + 1,
                                      dtype=dtype, device=edge_index.device)
    src, dst = edge_index[0], edge_index[1]
    relation_adjacency[edge_type, dst, src] = 1

    global_node = num_topics
    # topic -> global (the read-out) and global -> topic (the broadcast back),
    # each under its own relation type.
    if in_global:
        relation_adjacency[num_relations, global_node, :num_topics] = 1
    #end if
    if out_global:
        relation_adjacency[num_relations + 1, :num_topics, global_node] = 1
    #end if

    return relation_adjacency
#end build_relation_adjacency_with_global_node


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

    def forward(self, x, relation_adjacency, send_mask=None):
        """x: (batch, num_nodes, in_channels).
        relation_adjacency: (num_relations, num_nodes, num_nodes), shared by
        every element of the batch -- relation_adjacency[r, i, u] = 1 iff
        there is an edge u -> i of relation r.

        send_mask: optional (batch, num_nodes, 1) 0/1 tensor (see --local).
        Where 0, that node sends no message to any neighbor -- its features
        are zeroed before the adjacency matmul, so every w_r x_u term it
        would contribute vanishes -- but it still aggregates whatever the
        sending nodes pass it, and its own root term uses its unmasked x.

        Incoming messages are normalized per relation type, unweighted: a
        node first averages the messages it receives over each relation's
        senders (mean over N_r(i)), then averages those per-relation means
        over the relations that sent it anything this call. Each relation
        type thus carries equal weight into a node however many edges it
        has -- e.g. a topic's single edge from the global node counts as
        much as all of its topic-topic edges of one type together. Only
        senders that pass send_mask are counted, so a relation whose senders
        are all masked out is left out of the average rather than diluting
        it with zeros. A node with no incoming messages gets none (just its
        root term and bias).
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

        # Per-relation in-degree, counting only this call's senders:
        # (num_relations, num_nodes, 1) when every node sends, else
        # (num_relations, num_nodes, batch), since send_mask varies by example.
        if send_mask is None:
            in_degree = relation_adjacency.sum(dim=-1, keepdim=True)
        else:
            in_degree = torch.matmul(relation_adjacency, send_mask.squeeze(-1).t())
        #end if/else

        # Mean over each relation's senders. Done before the (linear)
        # per-relation transform below, which it commutes with.
        C = C / in_degree.clamp(min=1).unsqueeze(-1)
        # How many relations actually sent each node something: (num_nodes, 1 or batch).
        active_relations = (in_degree > 0).sum(dim=0).clamp(min=1).unsqueeze(-1).to(C.dtype)

        if self.full_gnn:
            w = self.weight  # (num_relations, in_channels, out_channels)
        else:
            w = torch.matmul(self.att, self.basis.view(self.num_bases, -1))
            w = w.view(self.num_relations, self.in_channels, self.out_channels)
        #end if/else

        # Apply each relation's weight matrix directly to C -- since C is
        # already the pre-aggregated neighbor mean, this is equivalent to
        # averaging w_r-transformed per-edge messages, without ever forming a
        # per-edge tensor.
        messages = torch.bmm(
            C.reshape(self.num_relations, num_nodes * batch, self.in_channels), w
        )  # (num_relations, num_nodes * batch, out_channels)
        # Mean over the relations that sent each node anything.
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
#end RGCNConv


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
    RGCNConv's docstring."""

    def __init__(self, num_relations, num_bases, in_size, hidden_size, out_size, dropout,
                 full_gnn=False, num_layers=2):
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"RGCNBlock needs at least one layer, got num_layers={num_layers}")
        #end if
        self.num_layers = num_layers
        for i in range(num_layers):
            layer_in = in_size if i == 0 else hidden_size
            layer_out = out_size if i == num_layers - 1 else hidden_size
            setattr(self, f"layernorm{i + 1}", nn.LayerNorm(layer_out))
            setattr(self, f"conv{i + 1}", RGCNConv(layer_in, layer_out, num_relations, num_bases=num_bases,
                                                   full_gnn=full_gnn))
        #end for
        self.dropout_ratio = dropout
    #end __init__

    def forward(self, x, relation_adjacency, send_mask=None):
        """send_mask: optional (batch, num_nodes, 1) -- see RGCNConv.forward.
        Applied to every conv, so a non-sending node's messages are
        suppressed in every hop, not just the first."""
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
        assistments_train.log_transform_students maps an exposure of 1 to
        log(2) ~= 0.69."""
        update_mask = exposure > 0
        if update_mask.dim() == 1:
            update_mask = update_mask.unsqueeze(-1)
        #end if

        update_out = self.update_cell(x, h)
        maintain_out = self.maintain_cell(x, h)

        return torch.where(update_mask, update_out, maintain_out)
    #end forward
#end MultiGRU


class MultiGRUSeq(nn.Module):
    """Drop-in replacement for a (seq-first) nn.GRU built from MultiGRU
    cells, one per layer, so the batched layer-0 GRU (sgru_l0) can dispatch
    per node/timestep on exposure the same way sgru_l1 does under
    --multiple-gru. Matches nn.GRU's num_layers/dropout semantics: dropout is
    applied to every layer's output except the last, only in training.

    Unlike nn.GRU this cannot be fused by cuDNN -- each layer steps through
    the sequence in a Python loop, since which cell applies changes per
    timestep. Gradients flow through the whole sequence (no truncation),
    same as nn.GRU."""

    def __init__(self, input_size, hidden_size, num_layers=1, dropout=0.0):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        self.layers = nn.ModuleList([
            MultiGRU(input_size if i == 0 else hidden_size, hidden_size) for i in range(num_layers)
        ])
    #end __init__

    def forward(self, x, h0, exposure):
        """x: (seq, N, input_size). h0: (num_layers, N, hidden_size).
        exposure: (seq, N, 1) -- each node's raw exposure per timestep (see
        MultiGRU.forward). Returns (output, h_n) like nn.GRU: output is the
        last layer's (seq, N, hidden_size) hidden states, h_n each layer's
        final (num_layers, N, hidden_size) hidden state."""
        layer_in = x
        h_n = []
        for i, cell in enumerate(self.layers):
            h = h0[i]
            outs = []
            for t in range(x.shape[0]):
                h = cell(layer_in[t], h, exposure[t])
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


def _make_sgru_l0(multiple_gru, input_size, hidden_size, num_layers, dropout):
    """sgru_l0 for xKTGNNModel/GRUModel/xKTGNNWithConcepts: a MultiGRUSeq
    under --multiple-gru, otherwise a plain (cuDNN-fusable) nn.GRU. See
    _run_sgru_l0 for how each is called."""
    dropout = dropout if dropout > 0 else 0.0
    if multiple_gru:
        return MultiGRUSeq(input_size, hidden_size, num_layers=num_layers, dropout=dropout)
    #end if
    return nn.GRU(input_size, hidden_size, num_layers=num_layers, dropout=dropout)
#end _make_sgru_l0


def _init_gru_layers(model, multiple_gru, input_size, hidden_size, gru_layers, dropout, seq_l1=False):
    """Shared by xKTGNNModel/GRUModel/xKTGNNWithConcepts.__init__: builds
    the per-topic GRU stack, gru_layers (--gru-layers) deep in total. Every
    layer but the last never sees the RGCN feedback, so they're one batched
    sgru_l0 (gru_layers - 1 layers deep) run over the whole sequence up
    front; the last is sgru_l1, the sequential cell inside the timestep
    loop. With gru_layers == 1 there is no sgru_l0 (nor s_l0_init) at all,
    and sgru_l1 reads the per-topic input directly -- see _run_sgru_l0.

    seq_l1 (GRUModelWithRGCN): sgru_l1 is a one-layer sequence GRU (nn.GRU,
    or MultiGRUSeq under multiple_gru) run over the whole sequence, rather
    than a cell stepped inside a timestep loop.

    Registration order matches the pre---gru-layers code, so a given seed
    still initializes a default-depth model identically."""
    if gru_layers < 1:
        raise ValueError(f"gru_layers must be at least 1, got {gru_layers}")
    #end if
    model.gru_layers = gru_layers

    if gru_layers > 1:
        model.sgru_l0 = _make_sgru_l0(multiple_gru, input_size, hidden_size, gru_layers - 1, dropout)
        l1_input_size = hidden_size
    else:
        model.register_module("sgru_l0", None)
        l1_input_size = input_size
    #end if/else
    model.inter_dropout = nn.Dropout(dropout)  # applied between l0 output and l1 cell

    if seq_l1:
        model.sgru_l1 = _make_sgru_l0(multiple_gru, l1_input_size, hidden_size, 1, 0.0)
    else:
        model.sgru_l1 = MultiGRU(l1_input_size, hidden_size) if multiple_gru \
            else nn.GRUCell(l1_input_size, hidden_size)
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


def _run_truncated(rnn, x, h, bptt_steps, exposure=None):
    """Runs the seq-first rnn (nn.GRU, or MultiGRUSeq when exposure is
    given) over x from initial state h in segments of bptt_steps timesteps,
    detaching the hidden state between them -- so no gradient reaches
    further back than bptt_steps through it. Each segment is still one fused
    call. Returns (out, h_n) like nn.GRU.

    exposure: (seq, N, 1), MultiGRUSeq's per-node raw exposure."""
    seq = x.shape[0]
    outs = []
    for start in range(0, seq, bptt_steps):
        steps = slice(start, start + bptt_steps)
        if exposure is not None:
            out, h = rnn(x[steps], h, exposure[steps])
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


def _run_sgru_l0(model, l0_in, sphere_dynamic, h0=None, return_raw=False):
    """Returns (out, h_n). out is sgru_l1's per-timestep input, (seq,
    batch * num_topics, *): l0_in (the per-topic GRU input) run through
    model.sgru_l0 over the full sequence, then inter_dropout -- or, with a
    single GRU layer (gru_layers == 1, no sgru_l0), l0_in itself, unchanged.
    h_n is sgru_l0's final (gru_layers - 1, batch * num_topics, H) hidden
    state, None without sgru_l0. Under multiple_gru sgru_l0 also gets each
    node's raw exposure per timestep, read from the unmasked sphere_dynamic
    (seq, batch * num_topics, TOPIC_INPUT_LENGTH) -- --no-correct only
    masks the correct/incorrect features, never exposure.

    h0: sgru_l0's initial hidden state -- a previous chunk's h_n when a
    trace is run in chunks (see hidden_states' state), else None for the
    learned s_l0_init.

    Truncated BPTT: sgru_l0 is run in segments of model.bptt_steps
    timesteps with its hidden state detached between them, on the same
    schedule as the sequential layer's detach in hidden_states -- so on a
    whole, uncapped trace no gradient reaches further back than bptt_steps
    through any GRU layer (see _run_truncated).

    return_raw: also return sgru_l0's output before inter_dropout, as
    (out, h_n, raw) -- what --add-first adds to the head's input (see
    _first_layer_pred)."""
    if model.sgru_l0 is None:
        return (l0_in, None, l0_in) if return_raw else (l0_in, None)
    #end if
    h = h0 if h0 is not None else model._expand_seq_init(model.s_l0_init, l0_in.shape[1])
    exposure = sphere_dynamic[..., 0:1] if model.multiple_gru else None
    raw, h = _run_truncated(model.sgru_l0, l0_in, h, model.bptt_steps, exposure)
    out = model.inter_dropout(raw)
    return (out, h, raw) if return_raw else (out, h)
#end _run_sgru_l0


def detach_state(state):
    """Detaches every tensor of a hidden_states(..., return_state=True)
    state, so the next chunk of the same traces starts from its values
    without backpropagating into the previous chunk -- the truncated-BPTT
    boundary between chunks (see assistments_answer_train.train_one_epoch)."""
    return {k: (v.detach() if torch.is_tensor(v) else v) for k, v in state.items()}
#end detach_state


def _check_add_first(add_first, gru_layers):
    """--add-first adds sgru_l0's hidden state to the head's input, so there
    has to be an sgru_l0, i.e. at least two GRU layers."""
    if add_first and gru_layers < 2:
        raise ValueError(f"add_first requires gru_layers >= 2, got {gru_layers}")
    #end if
#end _check_add_first


def _first_layer_pred(model, s_l0_raw, l0_h0=None):
    """--add-first's addend: sgru_l0's raw (pre-inter_dropout) per-topic
    hidden state, (seq, batch * num_topics, H), given the same t-1 shift as
    the GNN state it is added to -- the step-t state has read step t's
    `correct` feature, the label the head predicts at t.

    Position 0 falls back to the top layer of the sgru_l0 state this call
    started from, as the GNN state falls back to sphere_init: l0_h0[-1] (a
    previous chunk's h_n, whose top layer is exactly that chunk's last raw
    output) when running in chunks, else the learned s_l0_init[-1]."""
    if l0_h0 is not None:
        init = l0_h0[-1]
    else:
        init = model._expand_cell_init(model.s_l0_init[-1], s_l0_raw.shape[1])
    #end if/else
    return torch.cat([init.unsqueeze(0), s_l0_raw[:-1]], dim=0)
#end _first_layer_pred


def _head_layer_names(i):
    """(linear, layernorm) attribute names of the MLP head's i-th (0-based)
    hidden layer. The first keeps the original sl1/slayernorm names, so a
    default two-layer head still loads pre---mlp-layers checkpoints."""
    return f"sl{i + 1}", ("slayernorm" if i == 0 else f"slayernorm{i + 1}")
#end _head_layer_names


def _init_head(model, input_size, hidden_size, mlp_layers, dropout):
    """Shared by xKTGNNModel/GRUModel/xKTGNNWithConcepts.__init__: builds
    the mlp_layers-deep (--mlp-layers) prediction head -- mlp_layers - 1
    hidden layers (Linear -> relu -> sdropout -> LayerNorm), then sout's
    collapse to a scalar logit. mlp_layers == 1 is sout alone, reading
    input_size directly."""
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
        setattr(model, layernorm_name, nn.LayerNorm(hidden_size))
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
    compressed one-hot (assistments_dkt_plus.DKTPlusModel), but correct-first.

    A topic counts as answered incorrectly only if it was exposed this step
    (exposure > 0) -- an all-zero row is an unexposed topic, not a wrong
    answer. Padded steps are all zeros in both halves."""
    correct = spheres_t[..., 2] > 0
    incorrect = (spheres_t[..., 0] > 0) & ~correct
    return torch.cat([correct, incorrect], dim=-1).to(spheres_t.dtype)
#end student_interaction_input


def gru_input(sphere_dynamic, no_correct):
    """The per-topic GRU's (sgru_l0's) input. With no_correct (--no-correct),
    the correct/incorrect features (TOPIC_INPUT_LENGTH indices 2 and 3) are
    zeroed, so the GRU sees only exposure/hints -- zeroed rather than dropped
    so sgru_l0's input width, and hence the state_dict, is unchanged. Only
    the GRU's copy is masked: callers still read correctness from the
    unmasked spheres for the GNN side (xKTGNNWithConcepts' correct/incorrect
    embeddings, student_interaction_input)."""
    if not no_correct:
        return sphere_dynamic
    #end if
    masked = sphere_dynamic.clone()
    masked[..., 2:4] = 0
    return masked
#end gru_input


# Where --with-concepts puts the per-topic concept/answer embeddings:
#   - "gru": concatenated onto sgru_l0's input (xKTGNNModel/GRUModel's
#     concepts="gru").
#   - "gnn": concatenated onto the GRU hidden state the RGCN sees
#     (xKTGNNWithConcepts).
#   - "mlp": a per-topic correctness embedding (last_outcome_correct)
#     concatenated onto the prediction head's (sl1's) input
#     (xKTGNNModel/GRUModel's concepts="mlp").
CONCEPT_MODES = ("gru", "gnn", "mlp")


def step_concept_embedding(model, spheres):
    """Per-topic concept/answer embedding for every timestep (concepts="gru",
    and "gnn" under GRUModelWithRGCN),
    resolved the same way xKTGNNWithConcepts.hidden_states does per step:
    the topic exposed at a timestep gets its correct_embedding/incorrect_embedding
    (selected by the `correct` feature, TOPIC_INPUT_LENGTH index 2), every
    other topic its concept_embedding. Reads correctness from the unmasked
    spheres, so --no-correct doesn't affect it.

    spheres: (seq, batch, num_topics, TOPIC_INPUT_LENGTH). model: anything
    with concept_embedding/correct_embedding/incorrect_embedding tables.
    Returns (seq, batch, num_topics, H)."""
    topic_ids = torch.arange(spheres.shape[2], device=spheres.device)
    exposed = (spheres[..., 0] > 0).unsqueeze(-1)
    correct = (spheres[..., 2] > 0).unsqueeze(-1)
    answer_emb = torch.where(correct, model.correct_embedding(topic_ids), model.incorrect_embedding(topic_ids))
    return torch.where(exposed, answer_emb, model.concept_embedding(topic_ids))
#end step_concept_embedding


def last_outcome_correct(spheres, initial):
    """(seq, batch, num_topics) bool: element t is whether the student's most
    recent answer on each topic, over steps 0..t, was correct -- the
    `correct` feature (TOPIC_INPUT_LENGTH index 2) of the last step that
    topic was exposed, carried forward until it is next exposed. Topics not
    yet exposed in spheres keep initial's (batch, num_topics) value: all
    False at the start of a trace, or the previous chunk's last row when a
    trace is run in chunks (see hidden_states' state)."""
    exposed = spheres[..., 0] > 0
    correct = spheres[..., 2] > 0
    steps = torch.arange(spheres.shape[0], device=spheres.device).view(-1, 1, 1)
    # Index of the latest exposure at or before each step, -1 if none yet.
    last_step = torch.where(exposed, steps, -1).cummax(dim=0).values
    filled = correct.gather(0, last_step.clamp(min=0))
    return torch.where(last_step >= 0, filled, initial.unsqueeze(0))
#end last_outcome_correct


def _init_concepts(model, concepts, num_topics, hidden_size, allow_gnn=False, no_global=False):
    """Shared by xKTGNNModel/GRUModel/GRUModelWithRGCN.__init__ (before
    their layers are built): sets model.concepts, the input widths of
    sgru_l0 (model.l0_input_size) and sl1 (model.head_input_size) it
    implies, and registers the embedding tables it uses:
    concept/correct/incorrect for "gru" (and "gnn"), correct alone for
    "mlp" (see xKTGNNModel._with_concepts). "gnn" is xKTGNNWithConcepts'
    mode, accepted only under allow_gnn (GRUModelWithRGCN, which widens its
    own RGCN input for it). no_global (--no-global) drops the global
    vector's block from the head's input."""
    allowed = (None, "gru", "mlp") + (("gnn",) if allow_gnn else ())
    if concepts not in allowed:
        raise ValueError(f"concepts must be one of {allowed}, got {concepts!r}")
    #end if

    model.concepts = concepts
    model.l0_input_size = TOPIC_INPUT_LENGTH + (hidden_size if concepts == "gru" else 0)
    # [topic state | global vector (unless no_global) | correctness embedding (concepts="mlp")]
    model.head_input_size = (1 + (0 if no_global else 1) + (1 if concepts == "mlp" else 0)) * hidden_size

    # Registered in the pre-"mlp"-change order, so a given seed still
    # initializes a "gru" model identically.
    per_step = concepts in ("gru", "gnn")  # step_concept_embedding's three tables
    if per_step:
        model.concept_embedding = nn.Embedding(num_topics, hidden_size)
    #end if
    if concepts is not None:
        model.correct_embedding = nn.Embedding(num_topics, hidden_size)
    #end if
    if per_step:
        model.incorrect_embedding = nn.Embedding(num_topics, hidden_size)
    #end if
#end _init_concepts


def _init_global(model, no_global, num_topics, hidden_size, seq=False):
    """Shared by every model's __init__: the per-example global/student
    sequence -- h_global_init and student_gru (a GRUCell, or an nn.GRU under
    seq, GRUModelWithRGCN's up-front run). no_global (--no-global) removes it
    entirely: neither is registered (so the state_dict differs), there is no
    global graph node, and the head sees no global vector."""
    model.no_global = no_global
    if no_global:
        model.register_parameter("h_global_init", None)
        model.register_module("student_gru", None)
        return
    #end if
    model.h_global_init = nn.Parameter(torch.randn(hidden_size))
    model.student_gru = (nn.GRU if seq else nn.GRUCell)(2 * num_topics, hidden_size)
#end _init_global


def _graph_relation_adjacency(model, edge_index, edge_type, num_topics, dtype):
    """The RGCN's dense adjacency: build_relation_adjacency_with_global_node
    (num_topics + 1 nodes, num_relations + GLOBAL_RELATIONS relations), or, under
    --no-global, the plain topic graph (build_relation_adjacency). Either
    way relation_adjacency[:model.global_relation, :num_topics, :num_topics]
    is the topic-topic block."""
    if model.no_global:
        return build_relation_adjacency(edge_index, edge_type, num_topics, model.num_relations, dtype)
    #end if
    return build_relation_adjacency_with_global_node(
        edge_index, edge_type, num_topics, model.num_relations, dtype=dtype,
        out_global=model.out_global, in_global=model.in_global
    )
#end _graph_relation_adjacency


def _local_send_mask(model, exposed, dtype):
    """--local's RGCN send_mask: exposed (..., num_topics) bool, plus an
    always-sending global node column unless --no-global. Returns
    (..., num_topics [+ 1], 1) in dtype."""
    if not model.no_global:
        exposed = torch.cat([exposed, exposed.new_ones(*exposed.shape[:-1], 1)], dim=-1)
    #end if
    return exposed.unsqueeze(-1).to(dtype)
#end _local_send_mask


def _stack_global(model, all_global_out):
    """The recorded per-timestep global vectors stacked to (seq, batch, H),
    or None under --no-global (where each one is None)."""
    return None if model.no_global else torch.stack(all_global_out, dim=0)
#end _stack_global


class xKTGNNModel(nn.Module):
    """Topic-only analogue of xktsim_model.xKTGNNModel: a 2-layer GRU with
    RGCN interleaved at every timestep, applied to a single node type --
    ASSISTments "topics" (skills), used as this project's "spheres". There is
    no misconception branch: ASSISTments has no misconception annotations,
    only per-topic [exposure, hints, correct] observations.

    Layer 0 of the GRU never receives RGCN feedback -- only the top GRUCell
    (layer 1) is augmented with the RGCN output -- so its hidden trajectory
    is identical to running a standalone 2-layer GRU over the whole sequence
    in one batched call. That batched pass is done up front (sgru_l0, via
    nn.GRU with num_layers=2) so cuDNN can fuse it; only layer 1 (sgru_l1,
    via nn.GRUCell) runs inside the sequential loop, since its hidden state
    at step t depends on the RGCN output from step t-1. Under --multiple-gru
    sgru_l0 is a MultiGRUSeq instead: still run up front over the whole
    sequence, but stepped in Python rather than fused by cuDNN.

    gru_layers (--gru-layers, default 2) generalizes this: sgru_l0 holds the
    first gru_layers - 1 layers, and sgru_l1 is always the last. With
    gru_layers == 1 there is no sgru_l0 and sgru_l1 reads the per-topic
    input directly (see _init_gru_layers). gnn_layers/mlp_layers
    (--gnn-layers/--mlp-layers, default 2 each) set the RGCN block's and
    prediction head's depth (see RGCNBlock/_init_head).

    At each step the top cell updates the topic hidden states (fed by the
    2-layer GRU output for that step), RGCN then processes all topic nodes
    jointly over the topic prerequisite graph, and its output is folded back
    into the top cell's hidden state for the next step. Predictions are
    produced by an MLP on the RGCN hidden state from the previous timestep.

    Like xKTGNNWithConcepts, it also carries a per-example "global" student
    node, joined to every topic node by its own relation types, one per
    direction (see
    build_relation_adjacency_with_global_node). Its RGCN input row is
    student_gru's update of its previous RGCN output (h_global_init at t=0)
    on that step's student-level one-hot interaction
    (student_interaction_input). Topic rows here have no concept-embedding
    half, so neither does the global row. The (t-1 shifted) global vector is
    concatenated onto every topic's hidden state before the MLP head.

    concepts (see --with-concepts) adds trained per-topic embeddings
    somewhere other than the RGCN's input:
      - "gru": xKTGNNWithConcepts' three embeddings (concept/correct/
        incorrect, resolved per timestep by step_concept_embedding),
        concatenated onto sgru_l0's per-step input, so its input is
        TOPIC_INPUT_LENGTH + hidden_size wide. Unaffected by no_correct, so
        the GRU still sees correctness through the answer embeddings.
      - "mlp": a single per-topic correctness embedding. The head's input
        for topic s at step t is <h_t^(s), global_t, correct_t^(s)>, where
        correct_t^(s) is correct_embedding[s] if the student's most recent
        answer on s before step t was correct, and zeros otherwise (never
        answered, or last answered incorrectly) -- see last_outcome_correct.
        sl1 is 3 * hidden_size wide. There is no concept or incorrect
        embedding in this mode.
    None (the default) adds no embeddings.

    add_first (see --add-first, needs gru_layers >= 2) adds sgru_l0's hidden
    state to the (t-1 shifted) RGCN hidden state before the global vector is
    concatenated on for the head -- see _first_layer_pred. Parameter-free,
    so it never affects the state_dict.

    hidden_states can run a trace in consecutive chunks: pass the state
    one chunk returns (return_state=True) into the next, and the
    recurrence continues as if the chunks were one sequence. See
    hidden_states.
    """

    def __init__(self, num_relations, num_bases, dropout, use_compile=True,
                 bptt_steps=TRUNCATED_BPTT_STEPS, local=False, multiple_gru=False,
                 num_topics: Optional[int] = None, out_bias: bool = False,
                 full_gnn: bool = False, hidden_size: int = HIDDEN_SHAPE,
                 out_global: bool = True, in_global: bool = False,
                 no_correct: bool = False, concepts: Optional[str] = None,
                 gru_layers: int = 2, gnn_layers: int = 2, mlp_layers: int = 2,
                 add_first: bool = False, no_global: bool = False):
        super().__init__()

        if num_topics is None:
            raise ValueError("xKTGNNModel requires num_topics (student_gru's input is 2 * num_topics wide)")
        #end if
        _check_add_first(add_first, gru_layers)
        self.add_first = add_first

        # See gru_input/--no-correct. Not a parameter, so it never affects
        # the state_dict.
        self.no_correct = no_correct

        # See the class docstring/--with-concepts. Registers the embedding
        # tables and widens sgru_l0 or sl1, so a checkpoint only loads into a
        # model built with the same value.
        _init_concepts(self, concepts, num_topics, hidden_size, no_global=no_global)

        # Width of every GRU hidden state, RGCN layer, and the head's hidden
        # layer (see --hidden-size). Changes the state_dict's shapes, so a
        # checkpoint only loads into a model built with the same value.
        self.hidden_size = hidden_size
        # See xKTGNNWithConcepts.__init__: the RGCN has GLOBAL_RELATIONS
        # relations more than the input graph, reserved for the global node's
        # edges.
        self.num_relations = num_relations
        self.global_relation = num_relations
        self.bptt_steps = bptt_steps
        # See RGCNConv/--full-gnn: if True, the RGCN block's convs give each
        # relation its own full weight matrix instead of a num_bases-term
        # combination of a shared basis. Changes the state_dict's parameter
        # names and shapes, so checkpoints are not interchangeable.
        self.full_gnn = full_gnn
        # See hidden_states/--local: if True, at each timestep only the
        # spheres exposed at that timestep and the global node send RGCN
        # messages; the exposed spheres, their graph neighbors, and the
        # global node aggregate and are updated by the GRUCell+RGCN step --
        # every other sphere's hidden state is held exactly at its
        # previous-timestep value.
        self.local = local
        # See MultiGRU/MultiGRUSeq/--multiple-gru: if True, sgru_l1 is a
        # MultiGRU (two GRUCells, dispatched per node/timestep on that node's
        # exposure) instead of a single shared GRUCell, and sgru_l0 is a
        # MultiGRUSeq (the same per-layer dispatch) instead of an nn.GRU.
        self.multiple_gru = multiple_gru
        # See build_relation_adjacency_with_global_node/--out-global/
        # --in-global: which directions the global node's edges run. Not
        # parameters, so they never affect the state_dict.
        self.out_global = out_global
        self.in_global = in_global

        # sgru_l0 (gru_layers - 1 layers, run up front) + sgru_l1 (the
        # sequential cell), and their learned initial hidden states -- see
        # _init_gru_layers/--gru-layers.
        _init_gru_layers(self, multiple_gru, self.l0_input_size, hidden_size, gru_layers, dropout)

        # The per-example global student node -- see class docstring and
        # xKTGNNWithConcepts.__init__. Absent under --no-global.
        _init_global(self, no_global, num_topics, hidden_size)

        # num_relations + GLOBAL_RELATIONS: the extra relation types carry the
        # global node's read-out and broadcast edges (see global_relation
        # above) -- unless --no-global. gnn_layers: see --gnn-layers.
        self.rgcn = RGCNBlock(num_relations + (0 if no_global else GLOBAL_RELATIONS), num_bases, hidden_size, hidden_size,
                              hidden_size, dropout, full_gnn=full_gnn, num_layers=gnn_layers)

        # The head's input is [RGCN hidden state | global-node vector] per
        # topic (no global vector under --no-global; plus the concept/answer
        # embedding under concepts="mlp") -- see hidden_states. mlp_layers:
        # see _init_head/--mlp-layers.
        _init_head(self, self.head_input_size, hidden_size, mlp_layers, dropout)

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
        # ASSISTments sequences padded per-split to that split's max length (up to
        # a few thousand steps for outlier students, see max_seq_len in
        # assistments_train.py), that graph could take a very long time to compile
        # and use substantial memory just to build. Compiling _step instead
        # gives Dynamo a single fixed-shape graph (shape only depends on
        # batch * num_topics, not seq) that gets reused for every timestep
        # and recompiled only when batch size changes (e.g. the last,
        # smaller batch of an epoch).
        self._step = torch.compile(self._step, dynamic=True) if use_compile else self._step
    #end __init__

    def _step(self, l0_out_t, h_sphere, h_global, student_in_t, relation_adjacency,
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
        hidden_states/--local and RGCNConv.forward) over every node of the
        graph, global node included: only nodes where it is 1 send RGCN
        messages this step."""
        if self.multiple_gru:
            h_new = self.sgru_l1(l0_out_t, h_sphere, exposure)
        else:
            h_new = self.sgru_l1(l0_out_t, h_sphere)
        #end if/else

        sphere_last = h_new.reshape(batch, num_topics, self.hidden_size)

        # The global node's input row, the (num_topics)-th node of every
        # batch element's graph -- none under --no-global (h_global and
        # student_in_t are then None, and so is h_global_new).
        rgcn_in = sphere_last
        if not self.no_global:
            h_student = self.student_gru(student_in_t, h_global)  # (batch, H)
            rgcn_in = torch.cat([sphere_last, h_student.unsqueeze(1)], dim=1)  # (batch, num_topics + 1, H)
        #end if

        rgcn_all = self.rgcn(rgcn_in, relation_adjacency, send_mask)  # (batch, num_topics [+ 1], H)
        h_global_new = None if self.no_global else rgcn_all[:, num_topics]  # (batch, H)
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
        """The prediction head applied to the previous-timestep RGCN hidden
        state: (sl1 -> sdropout -> slayernorm) per hidden layer -> sout (see
        _init_head). Exposed so callers (e.g. assistments_answer_train.py's
        --train-base) can single out just this head to freeze/train, leaving
        the GRU+RGCN trunk untouched."""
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

    def _with_global(self, h_sphere_pred, global_init, global_seq, batch, num_topics):
        """Concatenates the per-example global/student vector onto every
        topic's (already t-1 shifted) hidden state, for the MLP head.

        h_sphere_pred: (seq, batch * num_topics, H). global_seq: (seq, batch,
        H), the global vector recorded after consuming each timestep -- given
        the same t-1 shift here, since it has read that step's `correct`
        feature (the label the head predicts at t). Position 0 falls back to
        global_init (batch, H): the global state this call started from
        (h_global_init, or the previous chunk's last). Returns (seq, batch,
        num_topics, 2 * H) -- or (seq, batch, num_topics, H), h_sphere_pred
        alone, under --no-global (global_init/global_seq are then None)."""
        seq = h_sphere_pred.shape[0]
        if self.no_global:
            return h_sphere_pred.reshape(seq, batch, num_topics, self.hidden_size)
        #end if
        global_pred = torch.cat([global_init.unsqueeze(0), global_seq[:-1]], dim=0)  # (seq, batch, H)
        global_pred = global_pred.unsqueeze(2).expand(seq, batch, num_topics, self.hidden_size)

        h_sphere_pred = h_sphere_pred.reshape(seq, batch, num_topics, self.hidden_size)
        return torch.cat([h_sphere_pred, global_pred], dim=-1)
    #end _with_global

    def _step_concept_emb(self, spheres):
        """step_concept_embedding(self, spheres) under concepts="gru", else None."""
        return step_concept_embedding(self, spheres) if self.concepts == "gru" else None
    #end _step_concept_emb

    def _l0_input(self, sphere_dynamic, step_emb):
        """sgru_l0's (seq, batch * num_topics, l0_input_size) input:
        gru_input, with step_emb (seq, batch, num_topics, H) concatenated on
        under concepts="gru"."""
        l0_in = gru_input(sphere_dynamic, self.no_correct)
        if self.concepts == "gru":
            l0_in = torch.cat([l0_in, step_emb.reshape(*l0_in.shape[:2], self.hidden_size)], dim=-1)
        #end if
        return l0_in
    #end _l0_input

    def _with_concepts(self, head_in, spheres, last_correct=None):
        """Under concepts="mlp", concatenates each topic's correctness
        embedding correct_t^(s) onto _with_global's (seq, batch, num_topics,
        2 * H) head input: correct_embedding[s] where the student's most
        recent answer on s *before* step t was correct (last_outcome_correct
        shifted by one step, since step t's own answer is the label being
        predicted), zeros elsewhere.

        last_correct: (batch, num_topics) bool carried from a previous chunk
        of the same traces (see hidden_states' state), or None at the start
        of a trace (no topic answered yet).

        Returns (head_in, last_correct_out), last_correct_out being the
        (batch, num_topics) state after this call's last step to carry into
        the next chunk. Under any other concepts mode returns (head_in, None)
        with head_in unchanged."""
        if self.concepts != "mlp":
            return head_in, None
        #end if
        _, batch, num_topics, _ = spheres.shape
        if last_correct is None:
            last_correct = torch.zeros(batch, num_topics, dtype=torch.bool, device=spheres.device)
        #end if
        filled = last_outcome_correct(spheres, last_correct)  # (seq, batch, num_topics), through step t
        before_t = torch.cat([last_correct.unsqueeze(0), filled[:-1]], dim=0)  # through step t - 1

        topic_ids = torch.arange(num_topics, device=spheres.device)
        correct_emb = self.correct_embedding(topic_ids) * before_t.unsqueeze(-1).to(head_in.dtype)
        return torch.cat([head_in, correct_emb], dim=-1), filled[-1]
    #end _with_concepts

    def hidden_states(self, spheres, edge_index, edge_type, state=None, return_state=False):
        """spheres: (seq, batch, num_topics, TOPIC_INPUT_LENGTH). Returns the
        hidden state that feeds the MLP head (mlp_modules) -- shape (seq,
        batch, num_topics, head_input_size), the per-topic concatenation of
        the t-1 shifted RGCN hidden state and the t-1 shifted global student
        vector (see _with_global), plus the correctness embedding under
        concepts="mlp" (see _with_concepts) -- i.e. everything forward()
        computes up to but not including sl1/sout's collapse to a scalar
        mastery logit. Exposed for assistments_answer_train.py's
        answer-scoring wrapper (QuizRankingWrapper).

        state/return_state: run a trace in consecutive chunks. With
        return_state, also returns the recurrent state after spheres' last
        step (a dict -- sgru_l0's hidden state, the topic and global states,
        and concepts="mlp"'s last-outcome mask); passing it back as the next
        chunk's state continues the recurrence exactly where this one
        stopped, including the t-1 shift at the next chunk's first step.
        state=None starts from the learned initial states, as for a whole
        trace. Gradients flow through a passed-in state unless the caller
        detaches it (detach_state) -- which is how truncated BPTT across
        chunks is done.
        """
        state = state or {}
        seq, batch, num_topics = spheres.shape[0], spheres.shape[1], spheres.shape[2]

        sphere_dynamic = spheres.reshape(seq, batch * num_topics, TOPIC_INPUT_LENGTH)

        # Dense per-relation adjacency, shared by every batch element and
        # timestep -- built once per forward call rather than replicated
        # per-graph. Covers num_topics + 1 nodes and num_relations +
        # GLOBAL_RELATIONS relations: the extra node is the per-example global student node
        # (see build_relation_adjacency_with_global_node) -- the topic graph
        # alone under --no-global.
        relation_adjacency = _graph_relation_adjacency(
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

        # concepts="gru": the per-topic concept/answer embedding at every
        # timestep (see the class docstring), or None.
        step_emb = self._step_concept_emb(spheres)

        # The layers below the last are independent of the RGCN feedback
        # loop -- run them over the full sequence in one batched
        # (cuDNN-fused) call rather than stepping through them inside the
        # Python loop below (a no-op under gru_layers == 1).
        s_l0_out, l0_final, s_l0_raw = _run_sgru_l0(
            self, self._l0_input(sphere_dynamic, step_emb), sphere_dynamic, state.get("l0"), return_raw=True)

        # Last layer + RGCN: inherently sequential -- the RGCN output at step t
        # feeds back into the last layer's hidden state for step t+1.
        h_sphere = state.get("sphere")
        if h_sphere is None:
            h_sphere = self._expand_cell_init(self.s_l1_init, batch * num_topics)
        #end if
        # The global node's state is carried the same way, one vector per
        # batch element (not per topic) -- see _step. None under --no-global.
        h_global = state.get("global")
        if h_global is None and not self.no_global:
            h_global = self._expand_cell_init(self.h_global_init, batch)
        #end if
        # The states this call starts from: the head's input at step 0 (see
        # the t-1 shift below).
        sphere_init, global_init = h_sphere, h_global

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
                # A sphere aggregates and is updated this step iff it was
                # itself exposed, or a graph neighbor of it was exposed --
                # every other sphere's hidden state is held at its
                # previous-timestep value (see _step's update_mask). The
                # global node is always in the neighborhood.
                exposed_t = exposure_t > 0  # (batch, num_topics)
                neighbor_exposed_t = torch.matmul(exposed_t.to(neighbor_adjacency.dtype), neighbor_adjacency) > 0
                update_mask = (exposed_t | neighbor_exposed_t).reshape(batch * num_topics, 1)
                # Only the exposed spheres and the global node send messages;
                # the neighbors aggregate but pass nothing on (see
                # RGCNConv.forward's send_mask).
                send_mask = _local_send_mask(self, exposed_t, sphere_dynamic.dtype)  # (batch, num_topics [+ 1], 1)
            #end if

            gru_exposure = exposure_t.reshape(batch * num_topics, 1) if self.multiple_gru else None
            student_in_t = None if self.no_global else student_interaction_input(spheres[t])  # (batch, 2 * num_topics)

            # Fold the RGCN output back into layer 1's hidden state for the
            # next step. _step returns a fresh tensor (not a view into a
            # larger buffer), so this is a plain rebind -- no clone needed.
            h_sphere, h_global = self._step(
                s_l0_out[t], h_sphere, h_global, student_in_t, relation_adjacency,
                batch, num_topics, update_mask, gru_exposure, send_mask)
            all_rgcn_out.append(h_sphere.reshape(batch, num_topics, self.hidden_size))
            all_global_out.append(h_global)

            if (t + 1) % self.bptt_steps == 0:
                h_sphere = h_sphere.detach()
                if h_global is not None:
                    h_global = h_global.detach()
                #end if
            #end if
        #end for

        all_rgcn_out = torch.stack(all_rgcn_out, dim=0)  # (seq, batch, N, H)
        sphere_seq = all_rgcn_out.reshape(seq, batch * num_topics, self.hidden_size)

        # Shift: predictions at t use the hidden state from t-1; t=0 uses the
        # state this call started from (the learned initial hidden state, or
        # the previous chunk's last).
        h_sphere_pred = torch.cat([sphere_init.unsqueeze(0), sphere_seq[:-1]], dim=0)
        if self.add_first:
            h_sphere_pred = h_sphere_pred + _first_layer_pred(self, s_l0_raw, state.get("l0"))
        #end if

        head_in = self._with_global(h_sphere_pred, global_init, _stack_global(self, all_global_out), batch, num_topics)
        head_in, last_correct = self._with_concepts(head_in, spheres, state.get("last_correct"))
        if not return_state:
            return head_in
        #end if
        return head_in, {"l0": l0_final, "sphere": h_sphere, "global": h_global, "last_correct": last_correct}
    #end hidden_states

    def logits_from_hidden(self, h_sphere_pred):
        """Applies mlp_modules (see _apply_head) to a hidden state from
        hidden_states(), producing the scalar per-topic mastery logit
        forward() returns. If out_bias is set (--out-bias), each topic's own
        bias is added on top, unmediated by any of the shared layers above
        -- see __init__'s out_bias comment."""
        seq, batch, num_topics, _ = h_sphere_pred.shape
        h_flat = h_sphere_pred.reshape(seq, batch * num_topics, self.head_input_size)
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
#end xKTGNNModel


class GRUModel(nn.Module):
    """GRU-only ablation of xKTGNNModel: identical except the RGCN is
    removed. Each topic's hidden state evolves independently from its own
    [exposure, hints, correct] observations -- no information flows between
    topics through the topic states -- so comparing against xKTGNNModel
    isolates what the graph contributes.

    The only cross-topic path is the per-example student state: student_gru
    (h_global_init at t=0) consumes each step's student-level one-hot
    interaction (student_interaction_input), and its (t-1 shifted) state is
    concatenated onto every topic's hidden state before the MLP head. With no
    RGCN, it is carried directly from step to step rather than round-tripping
    through a global graph node as in xKTGNNModel.

    concepts ("gru"/"mlp", see --with-concepts) adds xKTGNNModel's
    per-topic embeddings, in the same places -- see its class docstring.

    Everything else is kept the same so the comparison is apples to apples
    (save that gru_layers defaults to 3 here, i.e. a 2-layer sgru_l0):
    the batched sgru_l0, the sequential sgru_l1 cell (GRUCell or
    MultiGRU) with truncated BPTT, the learned initial hidden states, the
    prediction head, out_bias, and the t-1 shift. Parameter names match
    xKTGNNModel's (minus rgcn.*).

    --local: with no graph there are no neighbors, so only the spheres
    exposed at a timestep are updated; every other sphere's hidden state is
    held at its previous-timestep value.

    edge_index/edge_type are accepted by hidden_states/forward for interface
    parity with xKTGNNModel, but ignored.
    """

    def __init__(self, dropout, use_compile=True, bptt_steps=TRUNCATED_BPTT_STEPS, local=False,
                 multiple_gru=False, num_topics: Optional[int] = None, out_bias: bool = False,
                 hidden_size: int = HIDDEN_SHAPE, no_correct: bool = False,
                 concepts: Optional[str] = None, gru_layers: int = 3, mlp_layers: int = 2,
                 no_global: bool = False):
        super().__init__()

        if num_topics is None:
            raise ValueError("GRUModel requires num_topics (student_gru's input is 2 * num_topics wide)")
        #end if

        # See gru_input/--no-correct.
        self.no_correct = no_correct

        # See xKTGNNModel.__init__/--with-concepts.
        _init_concepts(self, concepts, num_topics, hidden_size, no_global=no_global)

        # See xKTGNNModel.__init__'s hidden_size comment.
        self.hidden_size = hidden_size
        self.bptt_steps = bptt_steps
        self.local = local
        self.multiple_gru = multiple_gru

        # See _init_gru_layers/--gru-layers. Defaults to one layer deeper
        # than xKTGNNModel (sgru_l0 is two layers here).
        _init_gru_layers(self, multiple_gru, self.l0_input_size, hidden_size, gru_layers, dropout)

        # The per-example student state -- see class docstring. Absent under
        # --no-global.
        _init_global(self, no_global, num_topics, hidden_size)

        # The head's input is [topic hidden state | student state] per topic
        # (no student state under --no-global; plus the concept/answer
        # embedding under concepts="mlp").
        _init_head(self, self.head_input_size, hidden_size, mlp_layers, dropout)

        # See xKTGNNModel.__init__'s out_bias comment.
        if out_bias:
            if num_topics is None:
                raise ValueError("out_bias=True requires num_topics")
            #end if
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
        the topic states only; the student state is always updated. Under
        --no-global h_global/student_in_t are None, and so is h_global_new."""
        if self.multiple_gru:
            h_new = self.sgru_l1(l0_out_t, h_sphere, exposure)
        else:
            h_new = self.sgru_l1(l0_out_t, h_sphere)
        #end if/else

        if update_mask is not None:
            h_new = torch.where(update_mask, h_new, h_sphere)
        #end if

        h_global_new = None if self.no_global else self.student_gru(student_in_t, h_global)

        return h_new, h_global_new
    #end _step

    # Shared verbatim with xKTGNNModel (same head, same init expansion,
    # same student-state concatenation).
    _expand_seq_init = staticmethod(xKTGNNModel._expand_seq_init)
    _expand_cell_init = staticmethod(xKTGNNModel._expand_cell_init)
    _with_global = xKTGNNModel._with_global
    _step_concept_emb = xKTGNNModel._step_concept_emb
    _l0_input = xKTGNNModel._l0_input
    _with_concepts = xKTGNNModel._with_concepts
    mlp_modules = xKTGNNModel.mlp_modules
    mlp_parameters = xKTGNNModel.mlp_parameters
    logits_from_hidden = xKTGNNModel.logits_from_hidden

    def hidden_states(self, spheres, edge_index=None, edge_type=None, state=None, return_state=False):
        """spheres: (seq, batch, num_topics, TOPIC_INPUT_LENGTH). Returns the
        hidden state that feeds the MLP head -- shape (seq, batch,
        num_topics, head_input_size), the per-topic concatenation of the t-1
        shifted layer-1 GRU hidden state and the t-1 shifted student state
        (see xKTGNNModel._with_global), plus the correctness embedding
        under concepts="mlp" (see xKTGNNModel._with_concepts).
        edge_index/edge_type are ignored. state/return_state: chunked
        evaluation, see xKTGNNModel.hidden_states."""
        state = state or {}
        seq, batch, num_topics = spheres.shape[0], spheres.shape[1], spheres.shape[2]

        sphere_dynamic = spheres.reshape(seq, batch * num_topics, TOPIC_INPUT_LENGTH)

        step_emb = self._step_concept_emb(spheres)

        s_l0_out, l0_final = _run_sgru_l0(
            self, self._l0_input(sphere_dynamic, step_emb), sphere_dynamic, state.get("l0"))

        h_sphere = state.get("sphere")
        if h_sphere is None:
            h_sphere = self._expand_cell_init(self.s_l1_init, batch * num_topics)
        #end if
        h_global = state.get("global")
        if h_global is None and not self.no_global:
            h_global = self._expand_cell_init(self.h_global_init, batch)
        #end if
        sphere_init, global_init = h_sphere, h_global

        all_out = []
        all_global_out = []
        for t in range(seq):
            exposure_t = None
            if self.local or self.multiple_gru:
                exposure_t = spheres[t, :, :, 0].reshape(batch * num_topics, 1)  # raw exposure count
            #end if

            update_mask = (exposure_t > 0) if self.local else None
            gru_exposure = exposure_t if self.multiple_gru else None
            student_in_t = None if self.no_global else student_interaction_input(spheres[t])  # (batch, 2 * num_topics)

            h_sphere, h_global = self._step(s_l0_out[t], h_sphere, h_global, student_in_t, update_mask, gru_exposure)
            all_out.append(h_sphere)
            all_global_out.append(h_global)

            if (t + 1) % self.bptt_steps == 0:
                h_sphere = h_sphere.detach()
                if h_global is not None:
                    h_global = h_global.detach()
                #end if
            #end if
        #end for

        sphere_seq = torch.stack(all_out, dim=0)  # (seq, batch * N, H)

        # Shift: predictions at t use the hidden state from t-1; t=0 uses the
        # state this call started from.
        h_sphere_pred = torch.cat([sphere_init.unsqueeze(0), sphere_seq[:-1]], dim=0)

        head_in = self._with_global(h_sphere_pred, global_init, _stack_global(self, all_global_out), batch, num_topics)
        head_in, last_correct = self._with_concepts(head_in, spheres, state.get("last_correct"))
        if not return_state:
            return head_in
        #end if
        return head_in, {"l0": l0_final, "sphere": h_sphere, "global": h_global, "last_correct": last_correct}
    #end hidden_states

    def forward(self, spheres, edge_index=None, edge_type=None):
        """spheres: (seq, batch, num_topics, TOPIC_INPUT_LENGTH)."""
        return self.logits_from_hidden(self.hidden_states(spheres, edge_index, edge_type))
    #end forward
#end GRUModel


class xKTGNNWithConcepts(nn.Module):
    """xKTGNNModel plus trained per-topic concept/answer embeddings.

    Each topic has three learned embedding vectors (size hidden_size, same
    as the GRU hidden state): a "concept" embedding, a "correct" embedding,
    and an "incorrect" embedding. At each timestep, for each topic, one of
    these three is concatenated onto that topic's GRU hidden state before
    the RGCN sees it: the topic with nonzero exposure this timestep (there
    is at most one per batch element, per the input's construction) uses its
    "correct" embedding if the input's `correct` feature (TOPIC_INPUT_LENGTH
    index 2) is 1, else its "incorrect" embedding; every other topic (zero
    exposure this timestep) uses its plain "concept" embedding. This keeps
    the RGCN's input width at 2 * hidden_size while its hidden/output width
    stays hidden_size (needed so the RGCN output can still be fed back into
    sgru_l1's hidden state, and to keep the prediction head's input width
    unchanged). Because the RGCN's input and hidden widths now differ,
    RGCNBlock's first-layer residual connection is not well-defined -- see
    RGCNBlock's docstring -- so this is not a plain drop-in widening of
    xKTGNNModel's RGCN.

    It also carries a per-example "global" node: an extra node appended to
    the graph at every timestep, joined to every topic node of *that example*
    by its own relation types, one per direction (see
    build_relation_adjacency_with_global_node), so the RGCN itself produces
    one hidden_size vector per (example, timestep) summarizing that
    student's whole topic state -- rather than the BxTxN per-topic vectors a
    second GRU used to supply. That (t-1 shifted) vector is concatenated into
    the MLP head's input after the RGCN hidden state, broadcast across
    topics, so the head's input is two hidden_size-wide blocks rather than
    xKTGNNModel's one. The global node is recurrent in the same sense the
    topic nodes are: its RGCN output at step t (h_global_init at t=0) is
    stepped by student_gru on step t+1's student-level one-hot interaction
    (student_interaction_input, DKT+'s 2 * num_topics encoding), and that
    becomes its input row at step t+1, with zeros in the half where a topic
    has its concept embedding.

    num_misconceptions is accepted for interface parity with the
    misconception+sphere models elsewhere in this project (e.g.
    xktsim_model.xKTGNNModel), but is otherwise unused here: ASSISTments has no
    misconception data, so -- like xKTGNNModel -- this model only has a
    topic/sphere branch.

    add_first: see xKTGNNModel's class docstring/--add-first.
    """

    def __init__(self, num_relations, num_bases, num_spheres, num_misconceptions,
                 dropout, use_compile=True, bptt_steps=TRUNCATED_BPTT_STEPS, local=False,
                 multiple_gru=False, out_bias: bool = False, full_gnn: bool = False,
                 hidden_size: int = HIDDEN_SHAPE, out_global: bool = True,
                 in_global: bool = False, forget_gate: bool = False,
                 no_correct: bool = False, gru_layers: int = 2, gnn_layers: int = 2,
                 mlp_layers: int = 2, add_first: bool = False, no_global: bool = False):
        super().__init__()

        _check_add_first(add_first, gru_layers)
        self.add_first = add_first

        # See xKTGNNModel.__init__'s hidden_size comment.
        self.hidden_size = hidden_size
        # [RGCN hidden state | global-node vector], the latter dropped under
        # --no-global.
        self.head_input_size = (1 if no_global else 2) * hidden_size

        # See gru_input/--no-correct: masks correctness out of sgru_l0's
        # input only -- the correct/incorrect embeddings the RGCN sees are
        # still selected from the unmasked `correct` feature.
        self.no_correct = no_correct

        # See _step/--forget-gate: if True, each topic's new hidden state is a
        # learned, gated blend of the RGCN output and the incoming GRU hidden
        # state; if False, it is the RGCN output alone.
        self.forget_gate = forget_gate

        # Relation count of the *input* graph (the topic prerequisite edges
        # the caller supplies via edge_index/edge_type). The RGCN itself is
        # built with GLOBAL_RELATIONS relations more than this: indices
        # `global_relation` (topic -> global) and `global_relation + 1`
        # (global -> topic) are reserved for the per-example global node's
        # edges and never appear in the caller's edge_type.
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

        # See _init_gru_layers/--gru-layers.
        _init_gru_layers(self, multiple_gru, TOPIC_INPUT_LENGTH, hidden_size, gru_layers, dropout)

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
        # Absent under --no-global.
        _init_global(self, no_global, num_spheres, hidden_size)

        # Three trained embeddings per topic, one of which is concatenated to
        # that topic's GRU hidden state before the RGCN sees it each
        # timestep -- concept_embedding for a topic not exposed this
        # timestep, correct_embedding/incorrect_embedding for the (at most
        # one) topic exposed this timestep, selected by that timestep's
        # `correct` feature. See class docstring and _step.
        self.concept_embedding = nn.Embedding(num_spheres, hidden_size)
        self.correct_embedding = nn.Embedding(num_spheres, hidden_size)
        self.incorrect_embedding = nn.Embedding(num_spheres, hidden_size)

        # num_relations + GLOBAL_RELATIONS: the extra relation types carry the
        # global node's read-out and broadcast edges (see global_relation
        # above) -- unless --no-global. gnn_layers: see --gnn-layers.
        self.rgcn = RGCNBlock(num_relations + (0 if no_global else GLOBAL_RELATIONS), num_bases, 2 * hidden_size, hidden_size,
                              hidden_size, dropout, full_gnn=full_gnn, num_layers=gnn_layers)

        # The head's input is [RGCN hidden state | global-node vector] per
        # topic, each hidden_size wide -- see hidden_states. The second
        # block is the one per-example vector, identical for every topic of
        # a given (example, timestep); it is absent under --no-global.
        # mlp_layers: see _init_head/--mlp-layers.
        _init_head(self, self.head_input_size, hidden_size, mlp_layers, dropout)

        # --out-bias: see xKTGNNModel.__init__'s out_bias comment -- same
        # per-topic bypass bias, sized to num_spheres (this class's topic
        # count).
        if out_bias:
            self.out_bias = nn.Parameter(torch.zeros(num_spheres))
        else:
            self.register_parameter("out_bias", None)
        #end if/else

        # --forget-gate: only registered when enabled, so a checkpoint
        # trained with the gate can't be loaded by a model built without it
        # (or vice versa).
        if forget_gate:
            self.forget_gru_gnn = nn.Linear(2 * hidden_size, 1)
            # Bias the gate toward carrying h_sphere (rather than a 50/50 blend)
            # at initialization, per the standard LSTM-forget-bias / Highway-Network
            # transform-gate-bias trick for stabilizing early training.
            # nn.init.constant_(self.forget_gru_gnn.bias, -1.0)
            # self.combine = nn.Linear(2 * hidden_size, hidden_size)
        else:
            self.register_module("forget_gru_gnn", None)
        #end if/else

        # See xKTGNNModel.__init__ for why only _step (not all of forward)
        # is compiled.
        self._step = torch.compile(self._step, dynamic=True) if use_compile else self._step
    #end __init__

    def _step(self, l0_out_t, h_sphere, h_global, student_in_t, step_concept_emb, relation_adjacency,
              batch, num_topics, update_mask=None, exposure=None, send_mask=None):
        """One sequential timestep: fold this step's layer-0 GRU output into
        layer 1's hidden state, concatenate this timestep's per-topic
        concept/answer embedding, step student_gru to build the per-example
        global node's input row, then run RGCN over the (num_topics + 1)-node
        graph. Returns
        (rgcn_out, h_global_new):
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

        send_mask: optional (batch, num_topics + 1, 1) -- see
        xKTGNNModel._step / --local."""
        if self.multiple_gru:
            h_new = self.sgru_l1(l0_out_t, h_sphere, exposure)
        else:
            h_new = self.sgru_l1(l0_out_t, h_sphere)
        #end if/else

        sphere_last = h_new.reshape(batch, num_topics, self.hidden_size)
        sphere_with_concept = torch.cat([sphere_last, step_concept_emb], dim=-1)  # (batch, num_topics, 2H)

        # The global node's input row, the (num_topics)-th node of every
        # batch element's graph: student_gru's update of its previous output,
        # then zeros where a topic has its concept/answer embedding. None
        # under --no-global (h_global/student_in_t, and h_global_new, are
        # then None).
        rgcn_in = sphere_with_concept
        if not self.no_global:
            h_student = self.student_gru(student_in_t, h_global)  # (batch, H)
            global_row = torch.cat([
                h_student.unsqueeze(1),
                h_student.new_zeros(batch, 1, self.hidden_size),
            ], dim=-1)  # (batch, 1, 2H)
            rgcn_in = torch.cat([sphere_with_concept, global_row], dim=1)  # (batch, num_topics + 1, 2H)
        #end if

        rgcn_all = self.rgcn(rgcn_in, relation_adjacency, send_mask)  # (batch, num_topics [+ 1], H)
        h_global_new = None if self.no_global else rgcn_all[:, num_topics]  # (batch, H)
        rgcn_out = rgcn_all[:, :num_topics].reshape(batch * num_topics, self.hidden_size)

        if update_mask is not None:
            rgcn_out = torch.where(update_mask, rgcn_out, h_sphere)
        #end if

        # --forget-gate: blend the RGCN output with the incoming GRU hidden
        # state. Without it, the RGCN output is used as-is.
        if self.forget_gate:
            forget = torch.sigmoid(self.forget_gru_gnn(torch.concat(
                [rgcn_out.detach(), h_sphere.detach()], dim = -1
            )))
            rgcn_out = forget * rgcn_out + (1 - forget) * h_sphere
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
        """The prediction head applied to the previous-timestep RGCN hidden
        state (plus global-node vector): (sl1 -> sdropout -> slayernorm) per
        hidden layer -> sout (see _init_head). Exposed so callers can single
        out just this head to freeze/train, leaving the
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

    def hidden_states(self, spheres, edge_index, edge_type, state=None, return_state=False):
        """spheres: (seq, batch, num_topics, TOPIC_INPUT_LENGTH), where
        num_topics must equal num_spheres (the size the concept embedding
        table was constructed with). Returns the hidden state that feeds the
        MLP head (mlp_modules) -- shape (seq, batch, num_topics,
        2 * hidden_size), the per-topic concatenation of the shifted RGCN
        hidden state and the shifted per-example global-node vector
        (broadcast across topics), in that order. state/return_state:
        chunked evaluation, see xKTGNNModel.hidden_states."""
        state = state or {}
        seq, batch, num_topics = spheres.shape[0], spheres.shape[1], spheres.shape[2]

        sphere_dynamic = spheres.reshape(seq, batch * num_topics, TOPIC_INPUT_LENGTH)

        # Dense per-relation adjacency, shared by every batch element and
        # timestep -- built once per forward call rather than replicated
        # per-graph (see build_relation_adjacency). It covers num_topics + 1
        # nodes and self.num_relations + GLOBAL_RELATIONS relations: the
        # extra node is the per-example global read-out node, joined to every
        # topic by the extra (otherwise unused) relation types, one per
        # direction. Sharing the adjacency
        # across the batch shares only the edge pattern -- RGCNConv keeps the
        # batch axis separate, so no example's features ever reach another's
        # global node (see build_relation_adjacency_with_global_node). The
        # topic graph alone under --no-global.
        relation_adjacency = _graph_relation_adjacency(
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
        s_l0_out, l0_final, s_l0_raw = _run_sgru_l0(
            self, gru_input(sphere_dynamic, self.no_correct), sphere_dynamic, state.get("l0"), return_raw=True)

        # Last layer + RGCN: inherently sequential -- the RGCN output at step t
        # feeds back into the last layer's hidden state for step t+1.
        h_sphere = state.get("sphere")
        if h_sphere is None:
            h_sphere = self._expand_cell_init(self.s_l1_init, batch * num_topics)
        #end if
        # The global node's state is carried the same way, one vector per
        # batch element (not per topic) -- see _step. None under --no-global.
        h_global = state.get("global")
        if h_global is None and not self.no_global:
            h_global = self._expand_cell_init(self.h_global_init, batch)
        #end if
        # The states this call starts from: the head's input at step 0 (see
        # the t-1 shift below).
        sphere_init, global_init = h_sphere, h_global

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
                # See xKTGNNModel.hidden_states: the exposed spheres, their
                # graph neighbors, and the global node aggregate and are
                # updated; only the exposed spheres and the global node send.
                neighbor_exposed_t = torch.matmul(exposed_t.to(neighbor_adjacency.dtype), neighbor_adjacency) > 0
                update_mask = (exposed_t | neighbor_exposed_t).reshape(batch * num_topics, 1)
                send_mask = _local_send_mask(self, exposed_t, sphere_dynamic.dtype)  # (batch, num_topics [+ 1], 1)
            #end if

            gru_exposure = exposure_t.reshape(batch * num_topics, 1) if self.multiple_gru else None
            student_in_t = None if self.no_global else student_interaction_input(spheres[t])  # (batch, 2 * num_topics)

            h_sphere, h_global = self._step(
                s_l0_out[t], h_sphere, h_global, student_in_t, step_concept_emb, relation_adjacency,
                batch, num_topics, update_mask, gru_exposure, send_mask
            )
            all_rgcn_out.append(h_sphere.reshape(batch, num_topics, self.hidden_size))
            all_global_out.append(h_global)

            if (t + 1) % self.bptt_steps == 0:
                h_sphere = h_sphere.detach()
                # The global node's carried state is part of the same
                # recurrence, so it gets truncated on the same schedule.
                if h_global is not None:
                    h_global = h_global.detach()
                #end if
            #end if
        #end for

        all_rgcn_out = torch.stack(all_rgcn_out, dim=0)  # (seq, batch, N, H)
        sphere_seq = all_rgcn_out.reshape(seq, batch * num_topics, self.hidden_size)

        # Shift: predictions at t use the hidden state from t-1; t=0 uses the
        # state this call started from (the learned initial hidden state, or
        # the previous chunk's last).
        h_sphere_pred = torch.cat([sphere_init.unsqueeze(0), sphere_seq[:-1]], dim=0)
        if self.add_first:
            h_sphere_pred = h_sphere_pred + _first_layer_pred(self, s_l0_raw, state.get("l0"))
        #end if

        if not self.no_global:
            global_seq = torch.stack(all_global_out, dim=0)  # (seq, batch, H)

            # The global-node vector gets the same t-1 shift, and for the same
            # reason: it read the topic states after they had consumed timestep
            # t's input -- which includes that step's `correct` feature, i.e. the
            # very label the head is asked to predict at t -- so feeding its
            # step-t output to the head at t would leak the answer. Position 0
            # falls back to global_init (the learned h_global_init, or the
            # previous chunk's last), exactly as h_sphere_pred falls back to
            # sphere_init.
            global_pred = torch.cat([global_init.unsqueeze(0), global_seq[:-1]], dim=0)  # (seq, batch, H)

            # One vector per example per timestep, so every topic of a given
            # (example, timestep) sees the same one: broadcast over the topic
            # axis to line up with the per-topic blocks it is concatenated with.
            global_pred = global_pred.unsqueeze(2).expand(seq, batch, num_topics, self.hidden_size)
            global_pred = global_pred.reshape(seq, batch * num_topics, self.hidden_size)

            h_sphere_pred = torch.cat([h_sphere_pred, global_pred], dim=-1)
        #end if

        head_in = h_sphere_pred.reshape(seq, batch, num_topics, self.head_input_size)
        if not return_state:
            return head_in
        #end if
        return head_in, {"l0": l0_final, "sphere": h_sphere, "global": h_global}
    #end hidden_states

    def logits_from_hidden(self, h_sphere_pred):
        """Applies mlp_modules (see _apply_head) to a hidden state from
        hidden_states(), producing the scalar per-topic mastery logit
        forward() returns. If out_bias is set (--out-bias), each topic's own
        bias is added on top, unmediated by any of the shared layers above
        -- see __init__'s out_bias comment."""
        seq, batch, num_topics, _ = h_sphere_pred.shape
        h_flat = h_sphere_pred.reshape(seq, batch * num_topics, self.head_input_size)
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
    gru_layers - 1 layers) and sgru_l1 (the last) -- so --add-first adds the
    same sgru_l0 state, but here sgru_l1 is a one-layer sequence GRU rather
    than a cell (see _init_gru_layers' seq_l1).

    The per-example global node mirrors xKTGNNModel's: its RGCN input row at
    step t is student_gru's state after consuming steps 0..t's
    student_interaction_input. With no feedback, student_gru runs over the
    whole sequence too (from h_global_init), and the global node's RGCN
    output at t is what the head sees (t-1 shifted, see _with_global).

    Supports every xKTGNNModel/xKTGNNWithConcepts option:
      - concepts "gru"/"mlp": as in xKTGNNModel ("mlp" being the
        last-outcome correctness embedding, see _with_concepts). "gnn": as in
        xKTGNNWithConcepts -- the step's concept/answer embedding
        (step_concept_embedding) is concatenated onto each topic's GRU output
        before the RGCN (whose input is then 2 * hidden_size wide), and zeros
        onto the global row.
      - forget_gate: each topic's RGCN output is blended with that step's GRU
        output through a learned sigmoid gate (forget_gru_gnn), under any
        concepts mode.
      - local: only the exposed spheres and the global node send messages
        (send_mask, as in xKTGNNModel); a sphere that is neither exposed nor
        a neighbor of an exposed sphere keeps its last updated RGCN output
        (s_l1_init before its first update) -- see _hold_unupdated. The GRU
        itself still steps every sphere every timestep.
      - multiple_gru, full_gnn, out_global/in_global, no_correct, out_bias,
        hidden_size, gru_layers/gnn_layers/mlp_layers, add_first: as in
        xKTGNNModel.
      - bptt_steps: there is no GRU+RGCN recurrence here, but every GRU
        (sgru_l0, sgru_l1, student_gru) is run in bptt_steps-long segments
        with its state detached between them (_run_truncated), so -- as in
        the interleaved models -- no gradient reaches further back than
        bptt_steps.
      - state/return_state: chunked evaluation, as in
        xKTGNNModel.hidden_states.
    """

    def __init__(self, num_relations, num_bases, dropout, use_compile=True,
                 bptt_steps=TRUNCATED_BPTT_STEPS, local=False, multiple_gru=False,
                 num_topics: Optional[int] = None, out_bias: bool = False,
                 full_gnn: bool = False, hidden_size: int = HIDDEN_SHAPE,
                 out_global: bool = True, in_global: bool = False,
                 no_correct: bool = False, concepts: Optional[str] = None,
                 forget_gate: bool = False, gru_layers: int = 2, gnn_layers: int = 2,
                 mlp_layers: int = 2, add_first: bool = False, no_global: bool = False):
        super().__init__()

        if num_topics is None:
            raise ValueError("GRUModelWithRGCN requires num_topics (student_gru's input is 2 * num_topics wide)")
        #end if
        _check_add_first(add_first, gru_layers)
        self.add_first = add_first

        # See xKTGNNModel.__init__ for each of these.
        self.no_correct = no_correct
        _init_concepts(self, concepts, num_topics, hidden_size, allow_gnn=True, no_global=no_global)
        self.hidden_size = hidden_size
        self.num_relations = num_relations
        self.global_relation = num_relations
        self.bptt_steps = bptt_steps
        self.full_gnn = full_gnn
        self.local = local
        self.multiple_gru = multiple_gru
        self.out_global = out_global
        self.in_global = in_global
        self.forget_gate = forget_gate

        _init_gru_layers(self, multiple_gru, self.l0_input_size, hidden_size, gru_layers, dropout, seq_l1=True)

        # The per-example global node -- see class docstring. A sequence GRU
        # rather than xKTGNNModel's GRUCell, since it runs over the whole
        # sequence up front. Absent under --no-global.
        _init_global(self, no_global, num_topics, hidden_size, seq=True)

        # num_relations + GLOBAL_RELATIONS: the extra relation types carry the
        # global node's read-out and broadcast edges (unless --no-global).
        # Under concepts="gnn" each node's input is [GRU output |
        # concept/answer embedding] -- see xKTGNNWithConcepts.
        rgcn_in_size = (2 if concepts == "gnn" else 1) * hidden_size
        self.rgcn = RGCNBlock(num_relations + (0 if no_global else GLOBAL_RELATIONS), num_bases, rgcn_in_size, hidden_size,
                              hidden_size, dropout, full_gnn=full_gnn, num_layers=gnn_layers)

        _init_head(self, self.head_input_size, hidden_size, mlp_layers, dropout)

        # See xKTGNNModel.__init__'s out_bias comment.
        if out_bias:
            self.out_bias = nn.Parameter(torch.zeros(num_topics))
        else:
            self.register_parameter("out_bias", None)
        #end if/else

        # See xKTGNNWithConcepts.__init__/--forget-gate.
        if forget_gate:
            self.forget_gru_gnn = nn.Linear(2 * hidden_size, 1)
        else:
            self.register_module("forget_gru_gnn", None)
        #end if/else

        # Only the graph step is compiled, as in xKTGNNModel; its leading
        # (seq * batch) axis varies per batch, hence dynamic=True.
        self._graph = torch.compile(self._graph, dynamic=True) if use_compile else self._graph
    #end __init__

    def _graph(self, gru_out, h_student, step_concept_emb, relation_adjacency, send_mask=None):
        """The RGCN over every (timestep, example) graph at once. gru_out:
        (G, num_topics, H), sgru_l1's output, G = seq * batch. h_student:
        (G, H), student_gru's state. step_concept_emb: (G, num_topics, H)
        under concepts="gnn", else None. send_mask: optional (G, num_topics
        + 1, 1), see --local. Returns (rgcn_out (G, num_topics, H),
        h_global (G, H)). Under --no-global h_student is None, there is no
        global row (send_mask is (G, num_topics, 1)), and h_global is None."""
        num_topics = gru_out.shape[1]

        topic_rows = gru_out
        if self.concepts == "gnn":
            topic_rows = torch.cat([topic_rows, step_concept_emb], dim=-1)
        #end if
        rgcn_in = topic_rows
        if not self.no_global:
            global_row = h_student.unsqueeze(1)  # (G, 1, H)
            if self.concepts == "gnn":
                global_row = torch.cat([global_row, torch.zeros_like(global_row)], dim=-1)
            #end if
            rgcn_in = torch.cat([topic_rows, global_row], dim=1)
        #end if

        rgcn_all = self.rgcn(rgcn_in, relation_adjacency, send_mask)
        rgcn_out = rgcn_all[:, :num_topics]

        if self.forget_gate:
            forget = torch.sigmoid(self.forget_gru_gnn(torch.cat(
                [rgcn_out.detach(), gru_out.detach()], dim=-1
            )))
            rgcn_out = forget * rgcn_out + (1 - forget) * gru_out
        #end if

        return rgcn_out, (None if self.no_global else rgcn_all[:, num_topics])
    #end _graph

    # Shared verbatim with xKTGNNModel.
    _expand_seq_init = staticmethod(xKTGNNModel._expand_seq_init)
    _expand_cell_init = staticmethod(xKTGNNModel._expand_cell_init)
    _with_global = xKTGNNModel._with_global
    _l0_input = xKTGNNModel._l0_input
    _with_concepts = xKTGNNModel._with_concepts
    mlp_modules = xKTGNNModel.mlp_modules
    mlp_parameters = xKTGNNModel.mlp_parameters
    logits_from_hidden = xKTGNNModel.logits_from_hidden

    def _step_concept_emb(self, spheres):
        """step_concept_embedding(self, spheres) under concepts="gru" (fed to
        sgru_l0, see _l0_input) or "gnn" (fed to the RGCN, see _graph), else
        None."""
        return step_concept_embedding(self, spheres) if self.concepts in ("gru", "gnn") else None
    #end _step_concept_emb

    def hidden_states(self, spheres, edge_index, edge_type, state=None, return_state=False):
        """spheres: (seq, batch, num_topics, TOPIC_INPUT_LENGTH). Returns the
        MLP head's input, (seq, batch, num_topics, head_input_size) -- laid
        out exactly as xKTGNNModel.hidden_states'.

        state/return_state: chunked evaluation, see
        xKTGNNModel.hidden_states. The state carries each GRU's hidden
        state (l0, l1, student), the last (held) topic and global RGCN
        outputs (sphere, global -- the next chunk's step-0 head input and
        --local fallback), and concepts="mlp"'s last-outcome mask."""
        state = state or {}
        seq, batch, num_topics = spheres.shape[0], spheres.shape[1], spheres.shape[2]
        nodes = batch * num_topics

        sphere_dynamic = spheres.reshape(seq, nodes, TOPIC_INPUT_LENGTH)

        relation_adjacency = _graph_relation_adjacency(
            self, edge_index, edge_type, num_topics, sphere_dynamic.dtype)

        step_emb = self._step_concept_emb(spheres)

        # The whole GRU stack, over the full sequence: sgru_l0, then sgru_l1.
        s_l0_out, l0_final, s_l0_raw = _run_sgru_l0(
            self, self._l0_input(sphere_dynamic, step_emb), sphere_dynamic, state.get("l0"), return_raw=True)
        s_l1_h0 = state.get("l1")
        if s_l1_h0 is None:
            s_l1_h0 = self._expand_cell_init(self.s_l1_init, nodes).unsqueeze(0)  # (1, nodes, H)
        #end if
        gru_out, l1_final = _run_truncated(
            self.sgru_l1, s_l0_out, s_l1_h0, self.bptt_steps,
            sphere_dynamic[..., 0:1] if self.multiple_gru else None)

        # The global node's input rows, one per (timestep, example) -- none
        # under --no-global.
        h_student, student_final = None, None
        if not self.no_global:
            student_in = student_interaction_input(spheres)  # (seq, batch, 2 * num_topics)
            student_h0 = state.get("student")
            if student_h0 is None:
                student_h0 = self._expand_cell_init(self.h_global_init, batch).unsqueeze(0)  # (1, batch, H)
            #end if
            h_student, student_final = _run_truncated(
                self.student_gru, student_in, student_h0, self.bptt_steps)  # (seq, batch, H)
        #end if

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
            send_mask = _local_send_mask(self, exposed, sphere_dynamic.dtype)  # (seq, batch, num_topics [+ 1], 1)
            send_mask = send_mask.reshape(seq * batch, *send_mask.shape[2:])
        #end if

        rgcn_out, global_out = self._graph(
            gru_out.reshape(seq * batch, num_topics, self.hidden_size),
            None if self.no_global else h_student.reshape(seq * batch, self.hidden_size),
            step_emb.reshape(seq * batch, num_topics, self.hidden_size) if self.concepts == "gnn" else None,
            relation_adjacency, send_mask)
        sphere_seq = rgcn_out.reshape(seq, nodes, self.hidden_size)
        global_seq = None if self.no_global else global_out.reshape(seq, batch, self.hidden_size)

        # The topic/global states this call starts from (learned, or the
        # previous chunk's last): the head's input at step 0 and, for
        # topics, --local's fallback before their first update.
        sphere_init = state.get("sphere")
        if sphere_init is None:
            sphere_init = self._expand_cell_init(self.s_l1_init, nodes)
        #end if
        global_init = state.get("global")
        if global_init is None and not self.no_global:
            global_init = self._expand_cell_init(self.h_global_init, batch)
        #end if

        if update_mask is not None:
            sphere_seq = _hold_unupdated(sphere_seq, update_mask, sphere_init)
        #end if

        # Shift: predictions at t use the hidden state from t-1; t=0 uses the
        # state this call started from.
        h_sphere_pred = torch.cat([sphere_init.unsqueeze(0), sphere_seq[:-1]], dim=0)
        if self.add_first:
            h_sphere_pred = h_sphere_pred + _first_layer_pred(self, s_l0_raw, state.get("l0"))
        #end if

        head_in = self._with_global(h_sphere_pred, global_init, global_seq, batch, num_topics)
        head_in, last_correct = self._with_concepts(head_in, spheres, state.get("last_correct"))
        if not return_state:
            return head_in
        #end if
        return head_in, {
            "l0": l0_final, "l1": l1_final, "student": student_final,
            "sphere": sphere_seq[-1], "global": None if self.no_global else global_seq[-1],
            "last_correct": last_correct,
        }
    #end hidden_states

    def forward(self, spheres, edge_index, edge_type):
        """spheres: (seq, batch, num_topics, TOPIC_INPUT_LENGTH)."""
        return self.logits_from_hidden(self.hidden_states(spheres, edge_index, edge_type))
    #end forward
#end GRUModelWithRGCN


class GRUModelWithRGCNIn(nn.Module):
    """Mirror image of GRUModelWithRGCN (see --gnn-in): the RGCN sits at the
    model's input rather than its output. At every timestep the RGCN is
    applied once to that step's per-topic input, and the whole
    gru_layers-deep per-topic GRU stack then runs over the RGCN's output
    sequence, feeding the MLP head. Nothing feeds back into the RGCN, so --
    as in GRUModelWithRGCN -- every timestep's graph is processed in one
    batched call (seq * batch graphs).

    Each topic's RGCN input row is its gru_input features (so --no-correct
    masks them, as it masks the GRU input elsewhere) projected to
    hidden_size by topic_in_proj, so they match the global row's width.

    The per-example global node is as in GRUModelWithRGCN: its RGCN input
    row at step t is student_gru's state after consuming steps 0..t's
    student_interaction_input, and its RGCN output at t is what the head
    sees (t-1 shifted, see _with_global). The topic side of the head's input
    is sgru_l1's output, t-1 shifted.

    Supports every GRUModelWithRGCN option, adapted to the RGCN's position:
      - concepts "gnn": the step's concept/answer embedding
        (step_concept_embedding) is concatenated onto each topic's projected
        input before the RGCN (whose input is then 2 * hidden_size wide), and
        zeros onto the global row. "gru": concatenated onto the GRU stack's
        input, i.e. the RGCN output. "mlp": as in xKTGNNModel.
      - forget_gate: each topic's RGCN output is blended with its own
        (projected) RGCN input through a learned sigmoid gate
        (forget_gru_gnn) before entering the GRU stack.
      - local: only the exposed spheres and the global node send RGCN
        messages (send_mask); a sphere that is neither exposed nor a
        neighbor of an exposed sphere keeps its last updated sgru_l1 output
        (s_l1_init before its first update) -- see _hold_unupdated. The GRU
        itself still steps every sphere every timestep.
      - multiple_gru, full_gnn, out_global/in_global, no_correct, out_bias,
        hidden_size, gru_layers/gnn_layers/mlp_layers, add_first,
        bptt_steps, state/return_state: as in GRUModelWithRGCN.
    """

    def __init__(self, num_relations, num_bases, dropout, use_compile=True,
                 bptt_steps=TRUNCATED_BPTT_STEPS, local=False, multiple_gru=False,
                 num_topics: Optional[int] = None, out_bias: bool = False,
                 full_gnn: bool = False, hidden_size: int = HIDDEN_SHAPE,
                 out_global: bool = True, in_global: bool = False,
                 no_correct: bool = False, concepts: Optional[str] = None,
                 forget_gate: bool = False, gru_layers: int = 2, gnn_layers: int = 2,
                 mlp_layers: int = 2, add_first: bool = False, no_global: bool = False):
        super().__init__()

        if num_topics is None:
            raise ValueError("GRUModelWithRGCNIn requires num_topics (student_gru's input is 2 * num_topics wide)")
        #end if
        _check_add_first(add_first, gru_layers)
        self.add_first = add_first

        # See xKTGNNModel.__init__ for each of these.
        self.no_correct = no_correct
        _init_concepts(self, concepts, num_topics, hidden_size, allow_gnn=True, no_global=no_global)
        # The GRU stack reads the RGCN output (plus the concept/answer
        # embedding under concepts="gru"), not the raw per-topic features.
        self.l0_input_size = (2 if concepts == "gru" else 1) * hidden_size
        self.hidden_size = hidden_size
        self.num_relations = num_relations
        self.global_relation = num_relations
        self.bptt_steps = bptt_steps
        self.full_gnn = full_gnn
        self.local = local
        self.multiple_gru = multiple_gru
        self.out_global = out_global
        self.in_global = in_global
        self.forget_gate = forget_gate

        # Each topic's raw features -> hidden_size, the RGCN's topic rows.
        self.topic_in_proj = nn.Linear(TOPIC_INPUT_LENGTH, hidden_size)

        _init_gru_layers(self, multiple_gru, self.l0_input_size, hidden_size, gru_layers, dropout, seq_l1=True)

        # See GRUModelWithRGCN.__init__.
        _init_global(self, no_global, num_topics, hidden_size, seq=True)

        rgcn_in_size = (2 if concepts == "gnn" else 1) * hidden_size
        self.rgcn = RGCNBlock(num_relations + (0 if no_global else GLOBAL_RELATIONS), num_bases, rgcn_in_size, hidden_size,
                              hidden_size, dropout, full_gnn=full_gnn, num_layers=gnn_layers)

        _init_head(self, self.head_input_size, hidden_size, mlp_layers, dropout)

        # See xKTGNNModel.__init__'s out_bias comment.
        if out_bias:
            self.out_bias = nn.Parameter(torch.zeros(num_topics))
        else:
            self.register_parameter("out_bias", None)
        #end if/else

        # See the class docstring/--forget-gate.
        if forget_gate:
            self.forget_gru_gnn = nn.Linear(2 * hidden_size, 1)
        else:
            self.register_module("forget_gru_gnn", None)
        #end if/else

        # See GRUModelWithRGCN.__init__.
        self._graph = torch.compile(self._graph, dynamic=True) if use_compile else self._graph
    #end __init__

    def _graph(self, topic_in, h_student, step_concept_emb, relation_adjacency, send_mask=None):
        """The RGCN over every (timestep, example) graph at once. topic_in:
        (G, num_topics, H), the projected per-topic input, G = seq * batch.
        h_student, step_concept_emb, send_mask, and the return value: as in
        GRUModelWithRGCN._graph."""
        num_topics = topic_in.shape[1]

        topic_rows = topic_in
        if self.concepts == "gnn":
            topic_rows = torch.cat([topic_rows, step_concept_emb], dim=-1)
        #end if
        rgcn_in = topic_rows
        if not self.no_global:
            global_row = h_student.unsqueeze(1)  # (G, 1, H)
            if self.concepts == "gnn":
                global_row = torch.cat([global_row, torch.zeros_like(global_row)], dim=-1)
            #end if
            rgcn_in = torch.cat([topic_rows, global_row], dim=1)
        #end if

        rgcn_all = self.rgcn(rgcn_in, relation_adjacency, send_mask)
        rgcn_out = rgcn_all[:, :num_topics]

        if self.forget_gate:
            forget = torch.sigmoid(self.forget_gru_gnn(torch.cat(
                [rgcn_out.detach(), topic_in.detach()], dim=-1
            )))
            rgcn_out = forget * rgcn_out + (1 - forget) * topic_in
        #end if

        return rgcn_out, (None if self.no_global else rgcn_all[:, num_topics])
    #end _graph

    # Shared verbatim with xKTGNNModel/GRUModelWithRGCN.
    _expand_seq_init = staticmethod(xKTGNNModel._expand_seq_init)
    _expand_cell_init = staticmethod(xKTGNNModel._expand_cell_init)
    _with_global = xKTGNNModel._with_global
    _with_concepts = xKTGNNModel._with_concepts
    _step_concept_emb = GRUModelWithRGCN._step_concept_emb
    mlp_modules = xKTGNNModel.mlp_modules
    mlp_parameters = xKTGNNModel.mlp_parameters
    logits_from_hidden = xKTGNNModel.logits_from_hidden

    def hidden_states(self, spheres, edge_index, edge_type, state=None, return_state=False):
        """spheres: (seq, batch, num_topics, TOPIC_INPUT_LENGTH). Returns the
        MLP head's input, (seq, batch, num_topics, head_input_size) -- laid
        out exactly as xKTGNNModel.hidden_states'.

        state/return_state: chunked evaluation, see
        GRUModelWithRGCN.hidden_states -- the state has the same keys, with
        "sphere" the last (held) sgru_l1 output rather than RGCN output."""
        state = state or {}
        seq, batch, num_topics = spheres.shape[0], spheres.shape[1], spheres.shape[2]
        nodes = batch * num_topics

        sphere_dynamic = spheres.reshape(seq, nodes, TOPIC_INPUT_LENGTH)

        relation_adjacency = _graph_relation_adjacency(
            self, edge_index, edge_type, num_topics, sphere_dynamic.dtype)

        step_emb = self._step_concept_emb(spheres)

        # The global node's input rows, one per (timestep, example) -- none
        # under --no-global.
        h_student, student_final = None, None
        if not self.no_global:
            student_in = student_interaction_input(spheres)  # (seq, batch, 2 * num_topics)
            student_h0 = state.get("student")
            if student_h0 is None:
                student_h0 = self._expand_cell_init(self.h_global_init, batch).unsqueeze(0)  # (1, batch, H)
            #end if
            h_student, student_final = _run_truncated(
                self.student_gru, student_in, student_h0, self.bptt_steps)  # (seq, batch, H)
        #end if

        # --local: see GRUModelWithRGCN.hidden_states.
        update_mask = None
        send_mask = None
        if self.local:
            topic_block = relation_adjacency[:self.global_relation, :num_topics, :num_topics]
            any_relation = topic_block.sum(dim=0) > 0
            neighbor_adjacency = (any_relation | any_relation.t()).to(sphere_dynamic.dtype)

            exposed = spheres[..., 0] > 0  # (seq, batch, num_topics)
            neighbor_exposed = torch.matmul(exposed.to(neighbor_adjacency.dtype), neighbor_adjacency) > 0
            update_mask = (exposed | neighbor_exposed).reshape(seq, nodes)
            send_mask = _local_send_mask(self, exposed, sphere_dynamic.dtype)  # (seq, batch, num_topics [+ 1], 1)
            send_mask = send_mask.reshape(seq * batch, *send_mask.shape[2:])
        #end if

        # The RGCN, over every timestep's graph at once.
        topic_in = self.topic_in_proj(gru_input(sphere_dynamic, self.no_correct))  # (seq, nodes, H)
        rgcn_out, global_out = self._graph(
            topic_in.reshape(seq * batch, num_topics, self.hidden_size),
            None if self.no_global else h_student.reshape(seq * batch, self.hidden_size),
            step_emb.reshape(seq * batch, num_topics, self.hidden_size) if self.concepts == "gnn" else None,
            relation_adjacency, send_mask)
        rgcn_seq = rgcn_out.reshape(seq, nodes, self.hidden_size)
        global_seq = None if self.no_global else global_out.reshape(seq, batch, self.hidden_size)

        # The whole GRU stack over the RGCN output: sgru_l0, then sgru_l1.
        l0_in = rgcn_seq
        if self.concepts == "gru":
            l0_in = torch.cat([l0_in, step_emb.reshape(seq, nodes, self.hidden_size)], dim=-1)
        #end if
        s_l0_out, l0_final, s_l0_raw = _run_sgru_l0(
            self, l0_in, sphere_dynamic, state.get("l0"), return_raw=True)
        s_l1_h0 = state.get("l1")
        if s_l1_h0 is None:
            s_l1_h0 = self._expand_cell_init(self.s_l1_init, nodes).unsqueeze(0)  # (1, nodes, H)
        #end if
        sphere_seq, l1_final = _run_truncated(
            self.sgru_l1, s_l0_out, s_l1_h0, self.bptt_steps,
            sphere_dynamic[..., 0:1] if self.multiple_gru else None)

        # See GRUModelWithRGCN.hidden_states.
        sphere_init = state.get("sphere")
        if sphere_init is None:
            sphere_init = self._expand_cell_init(self.s_l1_init, nodes)
        #end if
        global_init = state.get("global")
        if global_init is None and not self.no_global:
            global_init = self._expand_cell_init(self.h_global_init, batch)
        #end if

        if update_mask is not None:
            sphere_seq = _hold_unupdated(sphere_seq, update_mask, sphere_init)
        #end if

        # Shift: predictions at t use the hidden state from t-1; t=0 uses the
        # state this call started from.
        h_sphere_pred = torch.cat([sphere_init.unsqueeze(0), sphere_seq[:-1]], dim=0)
        if self.add_first:
            h_sphere_pred = h_sphere_pred + _first_layer_pred(self, s_l0_raw, state.get("l0"))
        #end if

        head_in = self._with_global(h_sphere_pred, global_init, global_seq, batch, num_topics)
        head_in, last_correct = self._with_concepts(head_in, spheres, state.get("last_correct"))
        if not return_state:
            return head_in
        #end if
        return head_in, {
            "l0": l0_final, "l1": l1_final, "student": student_final,
            "sphere": sphere_seq[-1], "global": None if self.no_global else global_seq[-1],
            "last_correct": last_correct,
        }
    #end hidden_states

    def forward(self, spheres, edge_index, edge_type):
        """spheres: (seq, batch, num_topics, TOPIC_INPUT_LENGTH)."""
        return self.logits_from_hidden(self.hidden_states(spheres, edge_index, edge_type))
    #end forward
#end GRUModelWithRGCNIn
