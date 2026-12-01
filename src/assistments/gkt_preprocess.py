import argparse
import os

import torch

from .filter_assistments import filter_exposures
from .preprocess_assistments import load_dataset

# GKT (Nakagawa et al., "Graph-based Knowledge Tracing", RLGM @ ICLR 2019)
# treats each interaction as a single (concept, correct) pair, one concept
# per time step -- unlike assistments_train.py's dense per-topic [exposure,
# hints, correct] traces, this only needs the bare (concept_idx, correct)
# sequence per student. Concepts are ASSISTments skills, matching the rest of
# this directory's skill-level granularity.
#
# build_transition_graph below carries a second job this file's Junyi
# counterpart did not have: ASSISTments ships no prerequisite relations, so
# the transition graph is also what the RGCN's own "prerequisite" graph is
# derived from (thresholded) in assistments_train.build_prerequisite_adjacency.


def build_sequences(log):
    """log: sorted (user_id, order_id) interaction log with a topic_idx
    column, as returned by preprocess_assistments.load_dataset.
    Returns dict[user_id -> {"concept": LongTensor(T,), "correct": BoolTensor(T,)}].
    """
    students = {}
    for user_id, group in log.groupby("user_id", sort=True):
        concept_seq = torch.as_tensor(group["topic_idx"].to_numpy(), dtype=torch.long)
        correct_seq = torch.as_tensor(group["correct"].to_numpy())
        students[int(user_id)] = {"concept": concept_seq, "correct": correct_seq}
    #end for
    return students
#end build_sequences


def build_transition_graph(students, num_topics):
    """Statistics-based "Transition Graph" from the GKT paper (section 2.2):
    A[i, j] = n_i,j / sum_k n_i,k for i != j, and 0 on the diagonal, where
    n_i,j is the number of times concept j was answered immediately after
    concept i, counted across every student's sequence in `students`. The
    diagonal is excluded from both the numerator and the row-sum
    denominator, so each row of A is a transition distribution over *other*
    concepts.

    Callers must only pass the training-split students here (see gkt.py's
    main(), which calls this after select_and_split_students rather than
    gkt_preprocess.py calling it over the full population up front) --
    otherwise validation/test students' own transition statistics would
    leak into the fixed graph the model conditions on at eval time. The same
    applies to assistments_train.build_prerequisite_adjacency, which
    thresholds this matrix to stand in for the prerequisite relations
    ASSISTments does not ship.

    `students` entries need only a "concept" key, so both gkt_traces.pt's
    sequences and traces.pt's student dicts (which carry the same field --
    see preprocess_assistments.build_traces) can be passed in.
    """
    counts = count_transitions(students, num_topics)
    row_sums = counts.sum(dim=1, keepdim=True)
    adjacency = torch.where(row_sums > 0, counts / row_sums, torch.zeros_like(counts))

    return adjacency
#end build_transition_graph


def count_transitions(students, num_topics):
    """n[i, j]: the number of times concept j was answered immediately after
    concept i, across every student in `students`, with the diagonal
    (same-concept repeats) zeroed. The raw counts build_transition_graph
    row-normalizes and build_binary_transition_graph thresholds on."""
    counts = torch.zeros((num_topics, num_topics), dtype=torch.float32)

    for s in students.values():
        concept_seq = s["concept"]
        if concept_seq.shape[0] < 2:
            continue
        #end if
        src = concept_seq[:-1]
        dst = concept_seq[1:]
        counts.index_put_((src, dst), torch.ones_like(src, dtype=torch.float32), accumulate=True)
    #end for

    counts.fill_diagonal_(0)
    return counts
#end count_transitions


def build_binary_transition_graph(students, num_topics, mass, min_count):
    """Binary counterpart of build_transition_graph, in the same orientation
    (B[i, j] = True means "j follows i"): B[i, j] is True iff j is among the
    smallest set of i's successors that together cover at least `mass` of
    i's outgoing transitions, and j followed i at least `min_count` times.

    Unlike a fixed cut on transition strength (e.g. > 0.5, which admits at
    most one successor per concept and none at all from a concept whose
    transitions are spread out), this adapts per row: a concept with one
    dominant successor keeps just that edge, a concept with several
    comparably likely successors keeps all of them, and min_count keeps a
    handful of students' detours from becoming edges.

    The successor that carries the cumulative mass past `mass` is kept too,
    so any concept with at least one transition meeting min_count keeps at
    least one edge.

    Same leakage rule as build_transition_graph: pass the training-split
    students only.
    """
    counts = count_transitions(students, num_topics)
    row_sums = counts.sum(dim=1, keepdim=True)
    probs = torch.where(row_sums > 0, counts / row_sums, torch.zeros_like(counts))

    sorted_probs, order = probs.sort(dim=1, descending=True)
    # Keep the r-th most likely successor iff the mass of the successors
    # ranked above it is still short of `mass`.
    mass_before = sorted_probs.cumsum(dim=1) - sorted_probs
    keep_sorted = (mass_before < mass) & (sorted_probs > 0)

    adjacency = torch.zeros((num_topics, num_topics), dtype=torch.bool)
    adjacency.scatter_(1, order, keep_sorted)
    adjacency &= counts >= min_count

    return adjacency
#end build_binary_transition_graph


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=os.path.join("data", "assistments", "skill_builder_data.csv"))
    parser.add_argument("--output-dir", default=os.path.join("data", "assistments"))
    parser.add_argument("--keep-scaffolding", action="store_true")
    parser.add_argument("--filter", type=int, default=None, metavar="MAX_EXPOSURES",
                        help="If set, drop student traces with a timestep exceeding this many "
                             "exposures (attempt_count), as in filter_assistments.py.")
    args = parser.parse_args()

    log, topics, topic_names, _, _, _, _ = load_dataset(
        args.data, keep_scaffolding=args.keep_scaffolding)

    if args.filter is not None:
        log = filter_exposures(log, args.filter)
    #end if
    students = build_sequences(log)

    os.makedirs(args.output_dir, exist_ok=True)

    torch.save(
        {"topics": topics, "topic_names": topic_names, "students": students},
        os.path.join(args.output_dir, "gkt_traces.pt"),
    )

    print(f"Wrote {len(topics)} topics, {len(students)} student traces.")
#end main


if __name__ == "__main__":
    main()
#end if
