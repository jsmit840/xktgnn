import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F

# The EdNet-KT3 counterpart of xktsim/xktsim_model.py's xKTGNNModel, the only
# base architecture ported. preprocess_ednet.py's concept nodes are tags with
# no misconceptions, so there is a single node type: xktsim's
# mis_branch/sphere_branch pair becomes one branch and every mis/sphere split
# is gone. There is no student profile either (PROFILE_LENGTH,
# STUDENT_PROFILE_SIZE and no_profile are gone). The node count comes from
# preprocess_ednet's tag index, so it is a constructor argument rather than
# read at import time.

HIDDEN_SHAPE = 16

# Per-tag input layout (gkt.sphere_features, whose *_FEATURE constants these
# must match): exposure, feedback, displayed, asked. The GRU input and
# student_gru both see asked.
SPHERE_INPUT_LENGTH = 4
SPHERE_FEEDBACK_FEATURE = 1
SPHERE_DISPLAYED_FEATURE = 2
SPHERE_ASKED_FEATURE = 3

# node_activity reads only the features before asked, so asked alone (an
# all-incorrect quiz on the tag) does not make a tag active.
SPHERE_ACTIVITY_LENGTH = SPHERE_ASKED_FEATURE

# Features student_gru sees per node: displayed and asked.
STUDENT_SPHERE_FEATURES = [SPHERE_DISPLAYED_FEATURE, SPHERE_ASKED_FEATURE]

# Default truncated BPTT window for xKTGNNModel's sequential GRUCell+RGCN
# recurrence (bptt_steps, see --bptt): the carried hidden state is detached
# every this-many timesteps.
TRUNCATED_BPTT_STEPS = 10

# Cap on timesteps * rows * hidden size per seq-first RNN call in
# _run_truncated. One cuDNN GRU call over a long sequence of many rows (e.g.
# --bptt 9999 with batch * num_nodes rows) overflows cuDNN's 32-bit indexing
# and faults with an illegal memory access.
RNN_CALL_ELEMENTS = 2 ** 26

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
    u -> i of relation r. The graph is identical for every batch element and
    timestep, so one dense adjacency shared by the whole batch is far cheaper
    than replicating the edge list per batch element."""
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
    <https://arxiv.org/abs/1703.06103>`_ paper, computed densely, as in
    xktsim_model.DenseRGCNConv: each relation's neighbor features are
    aggregated first via a dense adjacency matmul, then that relation's
    weight matrix is applied once to the aggregate.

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

    def weight_matrices(self):
        """(num_relations, in_channels, out_channels): each relation's
        weight matrix."""
        if self.full_gnn:
            return self.weight
        #end if
        w = torch.matmul(self.att, self.basis.view(self.num_bases, -1))
        return w.view(self.num_relations, self.in_channels, self.out_channels)
    #end weight_matrices

    @staticmethod
    def degree_terms(in_degree):
        """(clamped in-degree, active relation count) from in_degree
        (num_relations, num_nodes, 1 or batch): the per-relation and
        across-relation divisors of forward's averages."""
        active_relations = (in_degree > 0).sum(dim=0).clamp(min=1).unsqueeze(-1).to(in_degree.dtype)
        return in_degree.clamp(min=1).unsqueeze(-1), active_relations
    #end degree_terms

    @staticmethod
    def graph_degree_terms(relation_adjacency):
        """degree_terms with no send_mask, where they depend only on the
        graph."""
        return DenseRGCNConv.degree_terms(relation_adjacency.sum(dim=-1, keepdim=True))
    #end graph_degree_terms

    def forward(self, x, relation_adjacency, send_mask=None, weight=None, degrees=None):
        """x: (batch, num_nodes, in_channels). relation_adjacency:
        (num_relations, num_nodes, num_nodes), shared by the whole batch.

        send_mask: optional (batch, num_nodes, 1) 0/1 tensor (see --local).
        Where 0, that node sends no message to any neighbor, but it still
        aggregates what it is sent, and its root term uses its unmasked x.

        weight / degrees: optional precomputed weight_matrices() and (with no
        send_mask) graph_degree_terms(relation_adjacency), so a caller
        running many steps per forward pass computes them once.

        Incoming messages are averaged over each relation's (sending)
        neighbors, then over the relations that sent the node anything, so
        each relation type carries equal weight into a node however many
        edges it has."""
        batch, num_nodes, _ = x.shape

        x_send = x if send_mask is None else x * send_mask

        X = x_send.transpose(0, 1).reshape(num_nodes, batch * self.in_channels)

        C = torch.matmul(relation_adjacency, X)  # (num_relations, num_nodes, batch * in_channels)
        C = C.view(self.num_relations, num_nodes, batch, self.in_channels)

        if degrees is None:
            if send_mask is None:
                degrees = self.graph_degree_terms(relation_adjacency)
            else:
                degrees = self.degree_terms(torch.matmul(relation_adjacency, send_mask.squeeze(-1).t()))
            #end if/else
        #end if
        in_degree, active_relations = degrees

        C = C / in_degree

        w = self.weight_matrices() if weight is None else weight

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

    def static_terms(self, relation_adjacency, degrees=True):
        """Each conv's (weight, degrees) for DenseRGCNConv.forward, to
        compute once per forward pass rather than once per timestep: the
        weights change only at an optimizer step and, without a send_mask,
        the degrees depend only on the graph. degrees=False (a send_mask is
        coming, --local) leaves each conv to compute its own."""
        graph_degrees = DenseRGCNConv.graph_degree_terms(relation_adjacency) if degrees else None
        return [(getattr(self, f"conv{i + 1}").weight_matrices(), graph_degrees) for i in range(self.num_layers)]
    #end static_terms

    def forward(self, x, relation_adjacency, send_mask=None, static=None):
        """send_mask: optional (batch, num_nodes, 1), applied to every conv
        -- see DenseRGCNConv.forward. static: optional static_terms output."""
        for i in range(self.num_layers):
            weight, degrees = (None, None) if static is None else static[i]
            z = torch.tanh(getattr(self, f"conv{i + 1}")(x, relation_adjacency, send_mask, weight, degrees))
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
    back than bptt_steps through it. Returns (out, h_n) like nn.GRU.

    Each segment is itself run in calls of at most RNN_CALL_ELEMENTS'
    worth of timesteps, passing h on without detaching, so the recurrence
    and its gradient are the same as one call per segment."""
    seq = x.shape[0]
    call_steps = max(1, RNN_CALL_ELEMENTS // (x.shape[1] * h.shape[-1]))
    outs = []
    for start in range(0, seq, bptt_steps):
        end = min(start + bptt_steps, seq)
        for call_start in range(start, end, call_steps):
            steps = slice(call_start, min(call_start + call_steps, end))
            if activity is not None:
                out, h = rnn(x[steps], h, activity[steps])
            else:
                out, h = rnn(x[steps], h)
            #end if/else
            outs.append(out)
        #end for
        if end < seq:
            h = h.detach()
        #end if
    #end for
    return torch.cat(outs, dim=0), h
#end _run_truncated


def node_activity(spheres):
    """(..., num_nodes) bool: whether each tag had any interaction at that
    timestep, i.e. any of its first SPHERE_ACTIVITY_LENGTH features is
    nonzero (asked alone, an all-incorrect quiz, does not count -- as in
    xktsim_model.node_activity, which also reads the features without
    asked). Used by --multiple-gru, --local and --with-concepts."""
    return (spheres[..., :SPHERE_ACTIVITY_LENGTH] != 0).any(dim=-1)
#end node_activity


def node_feedback(spheres):
    """(..., num_nodes) bool: whether each tag's feedback (explanation)
    feature is set at that timestep, used by --no-feedback and
    --with-concepts."""
    return spheres[..., SPHERE_FEEDBACK_FEATURE] > 0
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
    """xKTGNNModel's per-node GRU stack and MLP prediction head, as
    xktsim_model._NodeBranch (here there is only one node type, so one
    branch).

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
    """GRU with an RGCN interleaved at every timestep -- xktsim_model's
    xKTGNNModel with one node type (EdNet's tags), with all of its options.

    The GRU layers below the last never receive RGCN feedback, so they run up
    front over the whole sequence in one batched call; only the last layer
    (GRUCell) runs inside the sequential loop. At each step the last cell
    updates every tag's hidden state, the RGCN processes all tags jointly
    (plus the global node, below), and its output becomes the cell's hidden
    state for the next step. The carried state is detached every bptt_steps
    (--bptt) steps.

    A per-example "global" student node is joined to every node by its own
    relation types, one per direction (out_global/in_global, see
    build_relation_adjacency_with_global_node). Its RGCN input row is
    student_gru's update of its previous RGCN output (h_global_init at t=0)
    on that step's flattened displayed/asked features of every tag
    (STUDENT_SPHERE_FEATURES). no_global (--no-global) removes it entirely.

    Predictions at t are produced by the MLP head from step t-1's state; the
    head's input per node is
        [RGCN hidden state | global vector (unless no_global) |
         feedback embedding (concepts="mlp")].

    Options (see the matching command-line flags in add_xktgnn_args):
      - local: each step, only active nodes (node_activity) and the global
        node send RGCN messages; active nodes, their graph neighbors and the
        global node are updated; every other node's state is held.
      - multiple_gru: the GRUs dispatch per node between an update and a
        maintain cell on its activity (MultiGRU/MultiGRUSeq).
      - out_bias: a per-node scalar added to the head's output.
      - full_gnn: an unconstrained weight per relation instead of the basis
        decomposition (DenseRGCNConv).
      - no_feedback: zero the feedback (explanation) feature in the GRU
        input. The concept embeddings still see it (student_gru never does).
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
    """

    def __init__(self, num_nodes, num_relations, num_bases, dropout, use_compile=True,
                 bptt_steps=TRUNCATED_BPTT_STEPS, local=False, multiple_gru=False,
                 out_bias=False, full_gnn=False, hidden_size=HIDDEN_SHAPE,
                 out_global=True, in_global=False, no_feedback=False,
                 concepts=None, gru_layers=2, gnn_layers=2, mlp_layers=2,
                 add_first=False, no_global=False):
        super().__init__()

        if concepts not in (None,) + CONCEPT_MODES:
            raise ValueError(f"concepts must be one of {(None,) + CONCEPT_MODES}, got {concepts!r}")
        #end if
        if add_first and gru_layers < 2:
            raise ValueError(f"add_first requires gru_layers >= 2, got {gru_layers}")
        #end if

        self.num_nodes = num_nodes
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

        # [RGCN state | global vector | feedback embedding], see the docstring.
        self.head_input_size = (1 + (0 if no_global else 1) + (1 if concepts == "mlp" else 0)) * hidden_size
        concept_input_size = hidden_size if concepts == "gru" else 0

        self.branch = _NodeBranch(
            SPHERE_INPUT_LENGTH + concept_input_size, hidden_size, self.head_input_size,
            gru_layers, mlp_layers, multiple_gru, dropout)

        # Per-node embedding tables (see concepts).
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
            self.student_gru = nn.GRUCell(num_nodes * len(STUDENT_SPHERE_FEATURES), hidden_size)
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

    def _step(self, l0_t, h_nodes, h_global, student_in_t, activity_t,
              relation_adjacency, update_mask=None, send_mask=None, rgcn_static=None):
        """One sequential timestep. h_nodes: (batch, num_nodes, H), the
        previous step's node states. h_global: (batch, H) or None under
        no_global. student_in_t: (batch, student_gru input) or None.
        activity_t: (batch, num_nodes, 1) float (MultiGRU's dispatch).
        update_mask: optional (batch, num_nodes, 1) bool, where False the
        node keeps its h_nodes state (--local). send_mask: optional (batch,
        num_nodes [+ 1], 1), see DenseRGCNConv. rgcn_static: optional
        DenseRGCNBlock.static_terms. Returns (h_nodes_new, h_global_new)."""
        batch = h_nodes.shape[0]
        num_nodes = self.num_nodes
        H = self.hidden_size

        h = self.branch.step(
            l0_t, h_nodes.reshape(batch * num_nodes, H), activity_t.reshape(batch * num_nodes, 1))

        rgcn_in = h.view(batch, num_nodes, H)
        if not self.no_global:
            h_student = self.student_gru(student_in_t, h_global)  # (batch, H)
            rgcn_in = torch.cat([rgcn_in, h_student.unsqueeze(1)], dim=1)  # (batch, num_nodes + 1, H)
        #end if

        rgcn_all = self.rgcn(rgcn_in, relation_adjacency, send_mask, rgcn_static)
        h_global_new = None if self.no_global else rgcn_all[:, num_nodes]
        h_new = rgcn_all[:, :num_nodes]

        if update_mask is not None:
            h_new = torch.where(update_mask, h_new, h_nodes)
        #end if

        return h_new, h_global_new
    #end _step

    def _relation_adjacency(self, edge_index, edge_type, dtype):
        """The RGCN's dense adjacency: with the global node, or the plain
        node graph under no_global. Either way
        [:num_relations, :num_nodes, :num_nodes] is the node-node block."""
        if self.no_global:
            return build_relation_adjacency(edge_index, edge_type, self.num_nodes, self.num_relations, dtype)
        #end if
        return build_relation_adjacency_with_global_node(
            edge_index, edge_type, self.num_nodes, self.num_relations, dtype,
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

    def _l0_input(self, x, step_emb):
        """The (seq, batch * n, *) GRU input from (seq, batch, n,
        SPHERE_INPUT_LENGTH) data: feedback zeroed under no_feedback, with
        step_emb (seq, batch, n, H) concatenated on under concepts="gru"."""
        seq, batch, n = x.shape[:3]
        if self.no_feedback:
            x = x.clone()
            x[..., SPHERE_FEEDBACK_FEATURE] = 0
        #end if
        if step_emb is not None:
            x = torch.cat([x, step_emb], dim=-1)
        #end if
        return x.reshape(seq, batch * n, -1)
    #end _l0_input

    def _node_init(self, batch):
        """The learned initial node states, (batch, num_nodes, H)."""
        init = self.branch.l1_init.expand(self.num_nodes, self.hidden_size)
        return init.unsqueeze(0).expand(batch, -1, -1).contiguous()
    #end _node_init

    def hidden_states(self, spheres, edge_index, edge_type):
        """spheres: (seq, batch, num_nodes, SPHERE_INPUT_LENGTH); a non-float dtype (e.g.
        gkt.StudentSet.to_device's uint8) is converted to float. Returns the MLP
        head's input, (seq, batch, num_nodes, head_input_size) -- see the
        class docstring. Traces are right-padded to the batch's longest
        (gkt.collate_students); every step runs over the whole batch, and
        since the model is causal, padding past a trace's end never changes
        its real steps' output."""
        if not spheres.is_floating_point():
            spheres = spheres.float()
        #end if
        seq, batch = spheres.shape[0], spheres.shape[1]
        num_nodes = self.num_nodes
        H = self.hidden_size
        dtype = spheres.dtype

        # student_gru's input: every tag's displayed/asked features,
        # flattened.
        student_in = None
        if not self.no_global:
            student_in = spheres[..., STUDENT_SPHERE_FEATURES].reshape(seq, batch, -1)
        #end if

        activity = node_activity(spheres)  # (seq, batch, num_nodes)
        feedback = node_feedback(spheres)
        activity_f = activity.unsqueeze(-1).to(dtype)  # (seq, batch, num_nodes, 1)

        relation_adjacency = self._relation_adjacency(edge_index, edge_type, dtype)
        # Under --local the degrees depend on each step's send_mask.
        rgcn_static = self.rgcn.static_terms(relation_adjacency, degrees=not self.local)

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

        # The layers below the last run over the full sequence up front.
        l0_out, l0_raw = self.branch.run_l0(
            self._l0_input(spheres, step_emb),
            activity_f.reshape(seq, batch * num_nodes, 1), self.bptt_steps)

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
                l0_out[t], h_nodes, h_global,
                None if student_in is None else student_in[t], activity_f[t],
                relation_adjacency, update_mask, send_mask, rgcn_static)
            all_h.append(h_nodes)
            all_global.append(h_global)

            if (t + 1) % self.bptt_steps == 0:
                h_nodes = h_nodes.detach()
                if h_global is not None:
                    h_global = h_global.detach()
                #end if
            #end if
        #end for

        return self._head_input(
            torch.stack(all_h, dim=0), None if self.no_global else torch.stack(all_global, dim=0),
            node_init, global_init, l0_raw, activity, feedback)
    #end hidden_states

    def _head_input(self, node_seq, global_seq, node_init, global_init, l0_raw, activity, feedback):
        """The MLP head's input, (seq, batch, num_nodes, head_input_size),
        from each step's node states node_seq (seq, batch, num_nodes, H) and
        global states global_seq (seq, batch, H; None under no_global),
        shifted so predictions at t read step t-1's (t=0 reads node_init
        (batch, num_nodes, H) / global_init (batch, H)). l0_raw: run_l0's
        raw output (--add-first). activity/feedback: (seq, batch,
        num_nodes) bool (concepts="mlp")."""
        seq, batch, num_nodes, H = node_seq.shape
        dtype = node_seq.dtype

        h_pred = torch.cat([node_init.unsqueeze(0), node_seq[:-1]], dim=0)

        if self.add_first:
            l0_raw = l0_raw.reshape(seq, batch, num_nodes, H)
            l0_init = self.branch.l0_init[-1].expand(1, batch, num_nodes, H)
            h_pred = h_pred + torch.cat([l0_init, l0_raw[:-1]], dim=0)
        #end if

        parts = [h_pred]

        if not self.no_global:
            global_pred = torch.cat([global_init.unsqueeze(0), global_seq[:-1]], dim=0)
            parts.append(global_pred.unsqueeze(2).expand(seq, batch, num_nodes, H))
        #end if

        if self.concepts == "mlp":
            # Step t's own feedback isn't known when predicting t, so the
            # last-feedback mask is shifted by one step.
            filled = last_feedback(activity, feedback)
            before_t = torch.cat([torch.zeros_like(filled[:1]), filled[:-1]], dim=0)
            node_ids = torch.arange(num_nodes, device=node_seq.device)
            parts.append(self.feedback_embedding(node_ids) * before_t.unsqueeze(-1).to(dtype))
        #end if

        return torch.cat(parts, dim=-1)
    #end _head_input

    def logits_from_hidden(self, head_in):
        """Applies the MLP head to hidden_states' output, giving (seq, batch,
        num_nodes) logits, plus out_bias if set."""
        out = self.branch.head(head_in).squeeze(-1)
        if self.out_bias is not None:
            out = out + self.out_bias
        #end if
        return out
    #end logits_from_hidden

    def forward(self, spheres, edge_index, edge_type):
        return self.logits_from_hidden(self.hidden_states(spheres, edge_index, edge_type))
    #end forward
#end xKTGNNModel


def _hold_unupdated(values, update_mask, init):
    """--local for GRUModelWithRGCN, which has no sequential loop to hold a
    state in: replaces values[t, ...] wherever update_mask[t, ...] is False
    by the most recent values[s, ...] (s < t) whose update_mask was True, or
    by init[...] if there is none yet -- the same carry-forward
    xKTGNNModel gets by keeping h_nodes in _step.

    values: (seq, *M, H). update_mask: (seq, *M) bool. init: (*M, H)."""
    seq = values.shape[0]
    steps = torch.arange(seq, device=values.device).view(-1, *([1] * (update_mask.dim() - 1)))
    # Index of the latest updated step at or before t, -1 if none yet.
    last = torch.where(update_mask, steps, -1).cummax(dim=0).values  # (seq, *M)
    gathered = values.gather(0, last.clamp(min=0).unsqueeze(-1).expand_as(values))
    return torch.where((last >= 0).unsqueeze(-1), gathered, init.unsqueeze(0))
#end _hold_unupdated


class GRUModelWithRGCN(xKTGNNModel):
    """Non-interleaved counterpart of xKTGNNModel (see --gnn-out), as
    junyi_model.GRUModelWithRGCN: the whole gru_layers-deep per-node GRU
    stack runs over every timestep first, with no RGCN feedback into it, and
    the RGCN is then applied once per timestep to that step's GRU output,
    feeding the MLP head. Nothing feeds back into the GRU, so every
    timestep's graph is processed in one batched call (seq * batch graphs)
    instead of a sequential loop.

    The GRU stack keeps xKTGNNModel's split -- gru_l0 (the first
    gru_layers - 1 layers) and gru_l1 (the last) -- so --add-first adds the
    same gru_l0 state, but here gru_l1 is a one-layer sequence GRU
    (MultiGRUSeq under multiple_gru) rather than a cell.

    The per-example global node mirrors xKTGNNModel's, except that with no
    feedback student_gru is a sequence GRU run over the whole sequence from
    h_global_init on its own state: the global node's RGCN input row at
    step t is its state after consuming steps 0..t's
    STUDENT_SPHERE_FEATURES, and its RGCN output at t is what the head sees
    (t-1 shifted).

    Takes every xKTGNNModel option:
      - local: only active nodes and the global node send messages (as in
        xKTGNNModel); a node that is neither active nor a neighbor of an
        active node keeps its last updated RGCN output (the learned initial
        state before its first update) -- see _hold_unupdated. The GRU
        itself still steps every node every timestep.
      - bptt_steps: there is no GRU+RGCN recurrence, but every GRU (gru_l0,
        gru_l1, student_gru) is run in bptt_steps-long segments with its
        state detached between them (_run_truncated), so no gradient reaches
        further back than bptt_steps.
      - everything else (multiple_gru, out_bias, full_gnn, hidden_size,
        out_global/in_global, no_feedback, concepts, gru/gnn/mlp_layers,
        add_first, no_global): as in xKTGNNModel.

    Its state_dict differs from xKTGNNModel's (branch.gru_l1 and
    student_gru are sequence GRUs), so checkpoints don't transfer.
    """

    def __init__(self, num_nodes, num_relations, num_bases, dropout, use_compile=True, **kwargs):
        # xKTGNNModel compiles _step, which is unused here.
        super().__init__(num_nodes, num_relations, num_bases, dropout, use_compile=False, **kwargs)
        H = self.hidden_size

        # Swap the cells for sequence GRUs of the same input width (see the
        # class docstring).
        old_l1 = self.branch.gru_l1.update_cell if self.multiple_gru else self.branch.gru_l1
        self.branch.gru_l1 = MultiGRUSeq(old_l1.input_size, H) if self.multiple_gru \
            else nn.GRU(old_l1.input_size, H)
        if not self.no_global:
            self.student_gru = nn.GRU(self.student_gru.input_size, H)
        #end if

        # Only the graph step is compiled, as in xKTGNNModel; its leading
        # (seq * batch) axis varies per batch, hence dynamic=True.
        self._graph = torch.compile(self._graph, dynamic=True) if use_compile else self._graph
    #end __init__

    def _graph(self, rgcn_in, relation_adjacency, send_mask=None, rgcn_static=None):
        """The RGCN over every (timestep, example) graph at once. rgcn_in:
        (G, num_nodes [+ 1], H), G = seq * batch."""
        return self.rgcn(rgcn_in, relation_adjacency, send_mask, rgcn_static)
    #end _graph

    def hidden_states(self, spheres, edge_index, edge_type):
        """As xKTGNNModel.hidden_states."""
        if not spheres.is_floating_point():
            spheres = spheres.float()
        #end if
        seq, batch = spheres.shape[0], spheres.shape[1]
        num_nodes = self.num_nodes
        H = self.hidden_size
        dtype = spheres.dtype

        # As in xKTGNNModel.
        student_in = None
        if not self.no_global:
            student_in = spheres[..., STUDENT_SPHERE_FEATURES].reshape(seq, batch, -1)
        #end if

        activity = node_activity(spheres)  # (seq, batch, num_nodes)
        feedback = node_feedback(spheres)
        activity_f = activity.unsqueeze(-1).to(dtype).reshape(seq, batch * num_nodes, 1)

        relation_adjacency = self._relation_adjacency(edge_index, edge_type, dtype)
        # Under --local the degrees depend on each step's send_mask.
        rgcn_static = self.rgcn.static_terms(relation_adjacency, degrees=not self.local)

        # The whole GRU stack, over the full sequence: gru_l0, then gru_l1.
        l0_out, l0_raw = self.branch.run_l0(
            self._l0_input(spheres, self._step_concept_emb(activity, feedback)), activity_f, self.bptt_steps)
        node_init = self._node_init(batch)  # (batch, num_nodes, H)
        gru_out, _ = _run_truncated(
            self.branch.gru_l1, l0_out, node_init.reshape(1, batch * num_nodes, H), self.bptt_steps,
            activity_f if self.multiple_gru else None)  # (seq, batch * num_nodes, H)

        rgcn_in = gru_out.reshape(seq * batch, num_nodes, H)
        global_init = None
        if not self.no_global:
            global_init = self.h_global_init.unsqueeze(0).expand(batch, -1).contiguous()
            h_student, _ = _run_truncated(
                self.student_gru, student_in, global_init.unsqueeze(0), self.bptt_steps)  # (seq, batch, H)
            rgcn_in = torch.cat([rgcn_in, h_student.reshape(seq * batch, 1, H)], dim=1)
        #end if

        # --local: see xKTGNNModel.hidden_states, here for every timestep at
        # once.
        update_mask = None
        send_mask = None
        if self.local:
            node_block = relation_adjacency[:self.num_relations, :num_nodes, :num_nodes]
            any_relation = node_block.sum(dim=0) > 0
            neighbor_adjacency = (any_relation | any_relation.t()).to(dtype)
            update_mask = activity | (torch.matmul(activity.to(dtype), neighbor_adjacency) > 0)
            senders = activity.reshape(seq * batch, num_nodes)
            if not self.no_global:
                senders = torch.cat([senders, senders.new_ones(seq * batch, 1)], dim=-1)
            #end if
            send_mask = senders.unsqueeze(-1).to(dtype)
        #end if

        rgcn_all = self._graph(rgcn_in, relation_adjacency, send_mask, rgcn_static)
        node_seq = rgcn_all[:, :num_nodes].reshape(seq, batch, num_nodes, H)
        global_seq = None if self.no_global else rgcn_all[:, num_nodes].reshape(seq, batch, H)

        if update_mask is not None:
            node_seq = _hold_unupdated(node_seq, update_mask, node_init)
        #end if

        return self._head_input(node_seq, global_seq, node_init, global_init, l0_raw, activity, feedback)
    #end hidden_states
#end GRUModelWithRGCN


def add_xktgnn_args(parser):
    """Adds xKTGNNModel's options to parser, shared by ednet_answer_train.py
    and ednet_test.py; xktgnn_kwargs turns the parsed args back into
    constructor kwargs. A checkpoint only loads into a model built with the
    same state_dict-changing options, so pass ednet_test.py the ones
    ednet_answer_train.py was run with."""
    group = parser.add_argument_group("xKTGNN model options (ednet_model.xKTGNNModel)")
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
        help = "Each timestep, only active nodes (any of exposure/feedback/displayed set) and the global "
               "node send RGCN messages; active nodes, their graph neighbors and the global node are "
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
        help = "Zero the feedback (explanation) feature in the GRU input; the concept embeddings "
               "still see it.",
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
        help = "Total depth of the GRU stack (>= 1). Changes the state_dict. Default: %(default)s",
    )
    group.add_argument(
        "--gnn-layers", type = int, default = 2,
        help = "Number of RGCN layers (>= 1). Changes the state_dict. Default: %(default)s",
    )
    group.add_argument(
        "--mlp-layers", type = int, default = 2,
        help = "Number of linear layers in the head (>= 1). Changes the state_dict. "
               "Default: %(default)s",
    )
    group.add_argument(
        "--add-first", action = "store_true",
        help = "Add the first GRU stage's (t-1 shifted) output to the RGCN state the head reads. "
               "Requires --gru-layers >= 2.",
    )
    group.add_argument(
        "--no-global", action = "store_true",
        help = "Remove the per-example global student node and its vector in the head's input. "
               "Changes the state_dict.",
    )
    group.add_argument(
        "--gnn-out", action = "store_true",
        help = "Use GRUModelWithRGCN as the base model: instead of interleaving the GRU and RGCN at "
               "every timestep, the whole GRU stack runs over the full sequence first and the RGCN is "
               "then applied to its output at each timestep, feeding the head. Takes every other "
               "option here; --bptt truncates each GRU (there's no GRU+RGCN recurrence). Changes the "
               "state_dict, and ednet_answer_train.py's default model path to a _gnn_out variant.",
    )
#end add_xktgnn_args


def xktgnn_kwargs(args):
    """xKTGNNModel constructor kwargs (besides num_nodes, num_relations,
    num_bases and dropout) from args parsed by a parser given
    add_xktgnn_args, plus gnn_out (--gnn-out), which
    ednet_answer_train.build_base_model pops to pick GRUModelWithRGCN."""
    return dict(
        use_compile = not args.no_compile, bptt_steps = args.bptt, local = args.local,
        multiple_gru = args.multiple_gru, out_bias = args.out_bias, full_gnn = args.full_gnn,
        hidden_size = args.hidden_size, out_global = args.out_global, in_global = args.in_global,
        no_feedback = args.no_feedback, concepts = args.with_concepts, gru_layers = args.gru_layers,
        gnn_layers = args.gnn_layers, mlp_layers = args.mlp_layers, add_first = args.add_first,
        no_global = args.no_global, gnn_out = args.gnn_out,
    )
#end xktgnn_kwargs
