"""The concept space every xktsim script shares: which CS1 Compendium
matrices are used, how misconceptions and spheres are ordered, and where the
data and checkpoints live.

Concepts are indexed misconceptions first (0 .. NUM_MIS - 1), then spheres
(NUM_MIS .. NUM_CONCEPTS - 1). Spheres are ordered by their number of
(transitive) prerequisites, so every sphere comes after all of its
prerequisites. generate_xktsim.py writes its tensors in this order and every
training / testing script builds its graph from the same REQUIRED / DERIVED,
so node features and graph edges always refer to the same concepts.
Under --cs1c, the spheres the CS1C questions need are moved to the front
(still after their prerequisites; see _question_first_order), so that the
early quizzes have questions whose answers only match spheres exposed so far.

--cs1c selects the full CS1 Compendium matrices (no suffix, e.g. required.pkl)
instead of the default "_short" ones (required_short.pkl), and keeps their data and checkpoints in separate
directories, since the concept counts (and so every tensor shape) differ.
Other modules build import-time constants (NUM_MIS, NUM_SPHERE, model input
widths) from this module, so the flag is read from the command line when this
module is first imported, before any script parses its arguments. Each script
also declares --cs1c (add_cs1c_arg) so that it parses and shows in --help.
"""
import os
import pickle
import sys

import torch

CS1C = "--cs1c" in sys.argv[1:]

ADJ_DIR = os.path.join("data", "CS1_Compendium", "Adjacencies")
EXTENSION = "" if CS1C else "_short"
DATA_DIR = os.path.join("data", "xktsim_cs1c" if CS1C else "xktsim")
MODEL_DIR = os.path.join("data", "models", "xktsim_cs1c" if CS1C else "xktsim")

# Questions in every quiz -- in the in-distribution bank and, separately, in
# the out-of-distribution one. The CS1C question set is small, so --cs1c quizzes
# hold 2 distinct questions each (and 2 different ones in the OOD bank).
QUESTIONS_PER_QUIZ = 2 if CS1C else 10

# Written next to the data by generate_xktsim.py; checked by load_data_pickle
# so data generated from one set of matrices isn't read with another.
CONCEPT_SPACE_FILE = "concept_space.pkl"


def add_cs1c_arg(parser):
    parser.add_argument(
        "--cs1c", action = "store_true",
        help = "Use the CS1 Compendium's full matrices (and, in generate_xktsim.py, its real questions) "
               "instead of the _short ones. Data is read from / written to data/xktsim_cs1c and checkpoints "
               "to data/models/xktsim_cs1c instead of data/xktsim and data/models/xktsim.")
#end add_cs1c_arg


def load_adjacency(name):
    """The CS1 Compendium matrix (or index map) `name` for the selected
    EXTENSION, e.g. load_adjacency("qa")."""
    with open(os.path.join(ADJ_DIR, name + EXTENSION + ".pkl"), "rb") as f:
        return pickle.load(f)
    #end with
#end load_adjacency


def model_path(filename):
    """Default checkpoint path for `filename` under MODEL_DIR."""
    return os.path.join(MODEL_DIR, filename)
#end model_path


def concept_space_info():
    """What CONCEPT_SPACE_FILE records about the concept space the data was
    generated in."""
    return {"extension": EXTENSION, "num_mis": NUM_MIS, "num_sphere": NUM_SPHERE,
            "concept_orig": CONCEPT_ORIG.tolist()}
#end concept_space_info


def load_data_pickle(name):
    """Loads DATA_DIR/name, first checking (once) that the data was generated
    in this concept space. Data from before CONCEPT_SPACE_FILE existed has no
    record and is not checked."""
    global _checked
    if not _checked:
        info_path = os.path.join(DATA_DIR, CONCEPT_SPACE_FILE)
        if os.path.exists(info_path):
            with open(info_path, "rb") as f:
                info = pickle.load(f)
            #end with
            if info != concept_space_info():
                raise RuntimeError(
                    f"{DATA_DIR} was generated with the {info['extension'] or 'full'} matrices "
                    f"({info['num_mis']} misconceptions, {info['num_sphere']} spheres) or a different concept "
                    f"order, but this run uses {EXTENSION or 'full'} ({NUM_MIS}, {NUM_SPHERE}). Rerun generate_xktsim.py"
                    + (" --cs1c." if CS1C else "."))
            #end if
        #end if
        _checked = True
    #end if
    with open(os.path.join(DATA_DIR, name), "rb") as f:
        return pickle.load(f)
    #end with
#end load_data_pickle

_checked = False


def _build_concept_space():
    # REQUIRED[i, j] == 1 means i is a prerequisite of j.
    required = torch.tensor(load_adjacency("required")).t()
    derived = torch.tensor(load_adjacency("derived"))

    # Keep only the first nonzero entry per row so each misconception maps to a
    # single sphere -- the one-to-one relation MIS_SPHERES relies on.
    for row in range(derived.shape[0]):
        nz = derived[row].nonzero(as_tuple = True)[0]
        if len(nz) > 1:
            derived[row, nz[1:]] = 0
        #end if
    #end for

    # The matrices span questions, answers, misconceptions and spheres. Sorting
    # by prerequisite count (stable) keeps the questions, answers and
    # misconceptions -- which have none -- in front, in their original order;
    # the misconceptions are then the rows with a DERIVED edge.
    sorted_indices = required.sum(dim = 1).argsort(stable = True)
    required = required[sorted_indices][:, sorted_indices]
    derived = derived[sorted_indices][:, sorted_indices]

    separator = (derived.sum(dim = 1) > 0).int()
    start_mis = separator.argmax().item()
    end_mis = separator.shape[0] - torch.flip(separator, dims = (0,)).argmax().item()
    num_mis = end_mis - start_mis
    num_sphere = separator.shape[0] - end_mis

    required = required[start_mis:, start_mis:]
    derived = derived[start_mis:, start_mis:]
    concept_orig = sorted_indices[start_mis:]

    # Reorder spheres so foundational topics come first: sort by the number of
    # (transitive) prerequisites. A prerequisite always has strictly fewer
    # prerequisites than its dependents, so every sphere lands after all of its
    # prerequisites.
    ancestors = required[num_mis:, num_mis:].bool()
    while True:
        closure = ancestors | ((ancestors.float() @ ancestors.float()) > 0)
        if torch.equal(closure, ancestors):
            break
        #end if
        ancestors = closure
    #end while
    sphere_order = ancestors.sum(dim = 0).argsort(stable = True)
    if CS1C:
        sphere_order = _question_first_order(
            sphere_order, ancestors, _cs1c_question_spheres(num_mis, derived, concept_orig))
    #end if
    perm = torch.cat([torch.arange(num_mis), sphere_order + num_mis])

    return num_mis, num_sphere, required[perm][:, perm], derived[perm][:, perm], concept_orig[perm]
#end _build_concept_space


def _cs1c_question_spheres(num_mis, derived, concept_orig):
    """Per CS1C question, the local sphere indices (in the order before
    reordering) its answers match, directly or via a misconception's sphere.
    Every answer counts, including any generate_xktsim.py later removes as a
    tied correct answer, so a question may need more spheres here than there,
    never fewer."""
    num_q, num_a = len(load_adjacency("questions")), len(load_adjacency("answers"))
    start_concepts = num_q + num_a
    qa = torch.tensor(load_adjacency("qa"))[:num_q, num_q:start_concepts]
    matching = torch.tensor(load_adjacency("matching"))[num_q:start_concepts, start_concepts:]
    to_concept = torch.full((start_concepts + matching.shape[1],), -1, dtype = torch.long)
    to_concept[concept_orig] = torch.arange(len(concept_orig))
    mis_spheres = derived[:num_mis, num_mis:].argmax(dim = 1)

    question_spheres = []
    for q in range(num_q):
        answers = qa[q].nonzero(as_tuple = True)[0]
        columns = matching[answers].nonzero(as_tuple = True)[1]
        concepts = to_concept[columns + start_concepts]
        concepts = concepts[concepts >= 0].tolist()
        spheres = {c - num_mis if c >= num_mis else mis_spheres[c].item() for c in concepts}
        if spheres:
            question_spheres.append(spheres)
        #end if
    #end for
    return question_spheres
#end _cs1c_question_spheres


def _question_first_order(sphere_order, ancestors, question_spheres):
    """--cs1c sphere order: the spheres the CS1C questions need come first, so
    the early quizzes, which only use questions whose answers match spheres in
    the thirds exposed so far, have questions to use.

    Questions are taken greedily, each time the one needing the fewest spheres
    not yet placed (its spheres plus all their prerequisites). Those spheres
    come next, then, once every question is placed, the remaining spheres.
    Within each group spheres keep the prerequisite-count order of
    sphere_order, and a group only adds spheres whose prerequisites are already
    placed or in the group, so every sphere still comes after its prerequisites."""
    rank = torch.empty_like(sphere_order)
    rank[sphere_order] = torch.arange(len(sphere_order))
    needs = [spheres | set(ancestors[:, list(spheres)].any(dim = 1).nonzero(as_tuple = True)[0].tolist())
             for spheres in question_spheres]

    placed, order = set(), []
    while needs:
        best = min(range(len(needs)), key = lambda i: len(needs[i] - placed))
        group = needs.pop(best) - placed
        order += sorted(group, key = lambda s: rank[s].item())
        placed |= group
    #end while
    order += [s for s in sphere_order.tolist() if s not in placed]
    return torch.tensor(order)
#end _question_first_order


NUM_MIS, NUM_SPHERE, REQUIRED, DERIVED, CONCEPT_ORIG = _build_concept_space()
NUM_CONCEPTS = NUM_MIS + NUM_SPHERE
# REQUIRED / DERIVED: (NUM_CONCEPTS, NUM_CONCEPTS) over the mis-then-sphere
# space. REQUIRED[i, j] == 1: i is a prerequisite of j. DERIVED[m, s] == 1:
# misconception m is tied to sphere s (one sphere per misconception).
# CONCEPT_ORIG[c]: concept c's row / column in the original matrices, which
# put questions and answers ahead of the misconceptions and spheres.

# MIS_SPHERES[m]: the local sphere index (0 .. NUM_SPHERE - 1) of misconception m.
MIS_SPHERES = torch.argmax(DERIVED[:NUM_MIS, NUM_MIS:], dim = 1)
# SPHERE_REQUIRED[i, j] == 1: sphere j requires sphere i, in local sphere indices.
SPHERE_REQUIRED = REQUIRED[NUM_MIS:, NUM_MIS:]
