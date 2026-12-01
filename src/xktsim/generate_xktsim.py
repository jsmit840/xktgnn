import argparse
import torch
import os
import pickle
import torch.nn.functional as F

TRAIN_SAMPLES = 100
TIMESTEPS = 32

EXP_CHANCE = 0.25
REVIEW_CHANCE = 0.1

# Every BULK_EXP_INTERVAL timesteps, each student independently has a
# BULK_EXP_CHANCE chance of being exposed to every sphere in their current third.
BULK_EXP_INTERVAL = 2
BULK_EXP_CHANCE = 0.9

torch.manual_seed(42)

# The concept space (matrices, concept order) shared with every training and
# testing script; --cs1c selects the full (unsuffixed) matrices there. Run as a script
# (python src/xktsim/generate_xktsim.py) there is no parent package.
try:
    from . import concept_space as cs
except ImportError:
    import concept_space as cs

# Misconceptions then spheres, spheres foundational -> advanced, so the
# sphere thirds below run foundational -> advanced. CONCEPT_ORIG maps a concept
# back to its row in the original matrices, for --cs1c's qa / matching.
NUM_MIS, NUM_SPHERE = cs.NUM_MIS, cs.NUM_SPHERE
REQUIRED, DERIVED, CONCEPT_ORIG = cs.REQUIRED, cs.DERIVED, cs.CONCEPT_ORIG
MIS_SPHERES, SPHERE_REQUIRED = cs.MIS_SPHERES, cs.SPHERE_REQUIRED

REQ_SPHERES = torch.nonzero(REQUIRED[NUM_MIS:, NUM_MIS:])
REQD_SPHERES = torch.nonzero(REQUIRED[NUM_MIS:, NUM_MIS:].t())

NUM_QUIZZES = 6
QUESTIONS_PER_QUIZ = cs.QUESTIONS_PER_QUIZ  # 10; 2 under --cs1c
ANSWERS_PER_QUESTION = 4  # real answers; a 5th "I don't know" slot is appended after these
MAX_ANSWER_CONCEPTS = 3

def sphere_thirds():
    # The 3 sphere-index ranges used to bucket spheres into quiz thirds. Shared
    # by compute_displayed and the quiz bank so both agree on the boundaries.
    # The last third absorbs the NUM_SPHERE % 3 remainder, matching the s3 region
    # in generate_exposures.
    third = NUM_SPHERE // 3
    return [torch.arange(third), torch.arange(third, 2 * third), torch.arange(2 * third, NUM_SPHERE)]

SPHERE_THIRDS = sphere_thirds()

def quiz_concept_pool(quiz_idx):
    """Spheres in this quiz's third, plus misconceptions whose associated sphere
    falls in that third. Sphere indices are offset by NUM_MIS to match the
    combined mis-then-sphere space used by `labels`/`displayed`."""
    spheres = SPHERE_THIRDS[quiz_idx // 2]
    sphere_set = set(spheres.tolist())
    pool_mis = [m for m in range(NUM_MIS) if MIS_SPHERES[m].item() in sphere_set]
    pool_spheres = (spheres + NUM_MIS).tolist()
    return pool_spheres, pool_mis

def sphere_closure(local_indices, direction):
    """Transitive closure of the sphere prerequisite relation, starting from
    `local_indices` (local, unoffset sphere indices). Always includes the
    starting indices themselves.

    direction = 'down': spheres that require (depend on) something already in
        the set -- descendants in the prerequisite chain.
    direction = 'up': spheres required by something already in the set --
        ancestors/prerequisites in the chain.
    """
    closure = set(local_indices)
    frontier = set(local_indices)
    while frontier:
        next_frontier = set()
        for s in frontier:
            row = SPHERE_REQUIRED[s] if direction == 'down' else SPHERE_REQUIRED[:, s]
            for n in row.nonzero(as_tuple = True)[0].tolist():
                if n not in closure:
                    closure.add(n)
                    next_frontier.add(n)
        frontier = next_frontier
    return closure

def _sample_distinct(pool, k):
    if k <= 0:
        return []
    idx = torch.randperm(len(pool))[:k].tolist()
    return [pool[i] for i in idx]

def _make_primary_answer(quiz_idx, pool_spheres, pool_mis, sphere_count, existing):
    """Sample a distinct (not already in `existing`) primary concept set --
    up to MAX_ANSWER_CONCEPTS spheres/misconceptions -- for one answer."""
    for _ in range(50):
        spheres = _sample_distinct(pool_spheres, sphere_count)
        mis_room = min(MAX_ANSWER_CONCEPTS - sphere_count, len(pool_mis))
        n_mis = torch.randint(0, mis_room + 1, (1,)).item()
        if sphere_count == 0 and n_mis == 0 and pool_mis:
            n_mis = 1
        mis = _sample_distinct(pool_mis, n_mis)
        concept_set = frozenset(spheres + mis)
        if concept_set and concept_set not in existing:
            existing.add(concept_set)
            return concept_set
    raise RuntimeError(
        f"Quiz {quiz_idx}: exhausted attempts sampling a distinct answer; "
        f"pool too small for {ANSWERS_PER_QUESTION} distinct answers."
    )

def _expand_answer(primary_concepts):
    """An answer is also associated with every sphere that (transitively)
    requires one of its primary spheres -- these don't count against
    MAX_ANSWER_CONCEPTS, since they follow automatically from the primary set.
    Returns (full concept set, full local sphere set)."""
    local_spheres = {c - NUM_MIS for c in primary_concepts if c >= NUM_MIS}
    full_local_spheres = sphere_closure(local_spheres, 'down')
    full_concepts = frozenset(primary_concepts) | {s + NUM_MIS for s in full_local_spheres}
    return full_concepts, full_local_spheres

def question_signature(full_answers):
    """Position-independent identity of a question: the set of its real
    answers' concept sets."""
    return frozenset(full_answers[:ANSWERS_PER_QUESTION])

def build_question(quiz_idx, allowed = None, exclude = frozenset(), attempts = 50):
    """allowed: if given, every answer's full concept set must lie inside it.
    exclude: question_signatures a new question must not repeat."""
    pool_spheres, pool_mis = quiz_concept_pool(quiz_idx)
    if not pool_spheres:
        raise RuntimeError(f"Quiz {quiz_idx}'s third has no spheres; cannot build questions.")

    correct_primary_count = min(MAX_ANSWER_CONCEPTS, len(pool_spheres))

    for _ in range(attempts):
        existing = set()

        correct_primary = _make_primary_answer(quiz_idx, pool_spheres, pool_mis, correct_primary_count, existing)
        correct_full, correct_full_spheres = _expand_answer(correct_primary)

        # Other answers draw only from the correct answer's own concept
        # neighborhood: its (expanded) spheres, spheres required BY those
        # spheres (prerequisites), and misconceptions tied to its spheres.
        other_sphere_pool_local = correct_full_spheres | sphere_closure(correct_full_spheres, 'up')
        other_pool_spheres = [s + NUM_MIS for s in other_sphere_pool_local]
        other_pool_mis = [m for m in range(NUM_MIS) if MIS_SPHERES[m].item() in correct_full_spheres]

        correct_idx = torch.randint(0, ANSWERS_PER_QUESTION, (1,)).item()

        full_answers = [None] * ANSWERS_PER_QUESTION
        full_answers[correct_idx] = correct_full
        ok = True
        for a in range(ANSWERS_PER_QUESTION):
            if a == correct_idx:
                continue
            other_count = torch.randint(0, correct_primary_count, (1,)).item()
            try:
                other_primary = _make_primary_answer(quiz_idx, other_pool_spheres, other_pool_mis, other_count, existing)
            except RuntimeError:
                ok = False
                break
            full_answers[a], _ = _expand_answer(other_primary)
        if not ok:
            continue

        # Propagation can inflate an "other" answer's sphere count past the
        # correct answer's -- retry the whole question if that (or a
        # collision between two answers' full concept sets) happens.
        sphere_counts = [len([c for c in full if c >= NUM_MIS]) for full in full_answers]
        max_count = max(sphere_counts)
        if (sphere_counts[correct_idx] == max_count and sphere_counts.count(max_count) == 1
                and len(set(full_answers)) == ANSWERS_PER_QUESTION
                and (allowed is None or all(full <= allowed for full in full_answers))
                and question_signature(full_answers) not in exclude):
            full_answers.append(frozenset())  # index ANSWERS_PER_QUESTION: "I don't know"
            return full_answers, correct_idx
    #end for
    raise RuntimeError(
        f"Quiz {quiz_idx}: could not construct a question where the correct answer is the "
        f"unique sphere-count max after prerequisite propagation; pool too small/interlinked."
    )
#end build_question

def build_quiz_bank(allowed = None, exclude = None, attempts = 50):
    """allowed / exclude: per-quiz lists of build_question's arguments."""
    num_concepts = NUM_MIS + NUM_SPHERE
    mask = torch.zeros(NUM_QUIZZES, QUESTIONS_PER_QUIZ, ANSWERS_PER_QUESTION + 1, num_concepts)
    correct = torch.zeros(NUM_QUIZZES, QUESTIONS_PER_QUIZ, dtype = torch.long)

    for q in range(NUM_QUIZZES):
        for i in range(QUESTIONS_PER_QUIZ):
            answers, correct_idx = build_question(
                q, None if allowed is None else allowed[q], frozenset() if exclude is None else exclude[q], attempts)
            for a, concept_set in enumerate(answers):
                if concept_set:
                    mask[q, i, a, list(concept_set)] = 1.0
            correct[q, i] = correct_idx

    # Correct answer must be the strict sphere-count max among the 4 real answers.
    sphere_counts = mask[:, :, :ANSWERS_PER_QUESTION, NUM_MIS:].sum(dim = -1)
    max_counts, argmax_idx = sphere_counts.max(dim = -1)
    ties = (sphere_counts == max_counts.unsqueeze(-1)).sum(dim = -1)
    assert (ties == 1).all(), "Tie in sphere-count among answers; correct-answer uniqueness violated."
    assert torch.equal(argmax_idx, correct), "Correct-answer index disagrees with the max sphere-count answer."

    return mask, correct

def quiz_spheres(quiz_idx, quiz_mask = None):
    """Local sphere indices covered by this quiz: its third, plus every sphere
    an answer touches (directly, or as the associated sphere of a misconception
    in an answer). Answers expand past the third via prerequisite propagation,
    so the third alone isn't enough to make every answer displayable.
    quiz_mask: the quiz's (QUESTIONS_PER_QUIZ, A + 1, C) answer mask; defaults
    to QUIZ_ANSWER_MASK[quiz_idx]."""
    if quiz_mask is None:
        quiz_mask = QUIZ_ANSWER_MASK[quiz_idx]
    concepts = quiz_mask.sum(dim = (0, 1)) > 0  # (NUM_MIS + NUM_SPHERE,)
    spheres = set(SPHERE_THIRDS[quiz_idx // 2].tolist())
    spheres |= set(concepts[NUM_MIS:].nonzero(as_tuple = True)[0].tolist())
    spheres |= set(MIS_SPHERES[concepts[:NUM_MIS]].tolist())
    return torch.tensor(sorted(spheres))

def quiz_mis(spheres):
    """Misconceptions assessed (displayed, asked) at a quiz covering `spheres`
    (quiz_spheres): those of the spheres and of the spheres related to them by
    REQUIRED."""
    related = torch.cat([spheres, (REQUIRED[NUM_MIS:, NUM_MIS:].t())[spheres].nonzero()[:, 1]]).unique()
    return (DERIVED.t())[related + NUM_MIS].nonzero()[:, 1].unique()

def set_quiz_bank(answer_mask, correct_answer):
    """Install the in-distribution quiz bank and recompute everything derived
    from it. Called once below with build_quiz_bank's random bank, and again by
    main() under --cs1c with the CS1 Compendium bank."""
    global QUIZ_ANSWER_MASK, QUIZ_CORRECT_ANSWER, QUIZ_SPHERES, QUIZ_MIS, EXPOSURE_REGIONS
    QUIZ_ANSWER_MASK, QUIZ_CORRECT_ANSWER = answer_mask, correct_answer

    # Spheres quizzed (displayed, asked, given feedback) at each quiz.
    QUIZ_SPHERES = [quiz_spheres(q) for q in range(NUM_QUIZZES)]

    # Misconceptions assessed (displayed, asked) at each quiz.
    QUIZ_MIS = [quiz_mis(s) for s in QUIZ_SPHERES]

    # Spheres exposed in each of the 3 sections (quizzes 0-1, 2-3, 4-5), so every
    # concept an answer can match is available as an exposure before its quiz.
    EXPOSURE_REGIONS = [torch.cat((QUIZ_SPHERES[2 * k], QUIZ_SPHERES[2 * k + 1])).unique() for k in range(3)]

# Under --cs1c, main() installs the CS1C bank instead (use_cs1c_bank).
if not cs.CS1C:
    set_quiz_bank(*build_quiz_bank())

# Out-of-distribution test bank: unseen questions from the same build_question
# rules, on their own RNG stream so the in-distribution data is unchanged.
OOD_SEED = 4242
OOD_ATTEMPTS = 1000

# ---------------------------------------------------------------------------
# --cs1c: real CS1 Compendium questions in place of build_question's random
# ones. The qa matrix maps a question to its answers and the matching matrix
# maps an answer to its spheres / misconceptions. Both are (like required /
# derived) square over the combined questions, answers, misconceptions,
# spheres node list, so they are trimmed to the question->answer and
# answer->concept blocks. They come from the same matrix set as REQUIRED /
# DERIVED (cs.EXTENSION: the full, unsuffixed set under --cs1c).
# ---------------------------------------------------------------------------

# Set by main() under --cs1c: the question list from load_cs1c_questions and,
# per quiz, the indices into it that the in-distribution and OOD banks use.
CS1C_QUESTIONS = None
CS1C_PICKS = None
CS1C_OOD_PICKS = None

_load_cs1c = cs.load_adjacency

def concept_sphere(c):
    """Local sphere index of concept c: itself for a sphere, its associated
    sphere (MIS_SPHERES) for a misconception."""
    return c - NUM_MIS if c >= NUM_MIS else MIS_SPHERES[c].item()

def _answer_spheres(answer):
    """Local indices of the spheres an answer matches directly."""
    return {c - NUM_MIS for c in answer if c >= NUM_MIS}

def _cs1c_correct_answer(answers, answer_labels, name):
    """The correct answer: the one with the most spheres among answers tied to
    no misconception (all answers, if every one has a misconception).

    If several tie, the one matching the fewest spheres once their
    prerequisites are counted is kept as the correct answer and the others are
    removed from the question altogether -- not kept as incorrect options.
    (CS1C question '84' needs this: '218' and '219' both match 2 spheres, but
    2 vs. 15 with prerequisites.)

    Returns (answers, answer_labels, correct index into the returned answers)."""
    candidates = [i for i, a in enumerate(answers) if all(c >= NUM_MIS for c in a)] or list(range(len(answers)))
    counts = [len(_answer_spheres(answers[i])) for i in candidates]
    tied = [i for i, count in zip(candidates, counts) if count == max(counts)]
    if len(tied) == 1:
        return answers, answer_labels, tied[0]

    with_prerequisites = [len(sphere_closure(_answer_spheres(answers[i]), 'up')) for i in tied]
    fewest = min(with_prerequisites)
    if with_prerequisites.count(fewest) > 1:
        raise RuntimeError(
            f"CS1C question {name!r}: answers {[answer_labels[i] for i in tied]} tie as the correct answer, "
            f"even counting prerequisites ({fewest} spheres).")
    keep = tied[with_prerequisites.index(fewest)]
    removed = [i for i in tied if i != keep]
    print(f"CS1C question {name!r}: answers {[answer_labels[i] for i in tied]} tie as the correct answer; "
          f"keeping {answer_labels[keep]!r} (fewest spheres with prerequisites) and removing "
          f"{[answer_labels[i] for i in removed]}.", flush = True)
    kept = [i for i in range(len(answers)) if i not in removed]
    return [answers[i] for i in kept], [answer_labels[i] for i in kept], kept.index(keep)

def load_cs1c_questions():
    """List of dicts, one per CS1C question: name, answers (one frozenset of
    concept indices per real answer, in mis-then-sphere space), correct (index
    into answers) and spheres (every local sphere its answers match, directly
    or via a misconception's associated sphere). Answers matching no concept,
    like the "I don't know" answer every question shares, are left to the
    I-don't-know slot."""
    question_names = _load_cs1c('questions')  # name -> row
    answer_names = _load_cs1c('answers')      # name -> row, after the questions
    num_q, num_a = len(question_names), len(answer_names)
    start_concepts = num_q + num_a

    qa = torch.tensor(_load_cs1c('qa'))[:num_q, num_q:start_concepts]
    matching = torch.tensor(_load_cs1c('matching'))[num_q:start_concepts, start_concepts:]
    if matching.shape[1] != len(CONCEPT_ORIG):
        raise RuntimeError(
            f"CS1C matching has {matching.shape[1]} concept columns but required/derived give "
            f"{len(CONCEPT_ORIG)} misconceptions + spheres.")

    to_concept = torch.full((start_concepts + len(CONCEPT_ORIG),), -1, dtype = torch.long)
    to_concept[CONCEPT_ORIG] = torch.arange(len(CONCEPT_ORIG))

    row_to_name = {row: name for name, row in question_names.items()}
    answer_row_to_name = {row: name for name, row in answer_names.items()}
    questions = []
    for q in range(num_q):
        answers, answer_labels = [], []
        for a in qa[q].nonzero(as_tuple = True)[0].tolist():
            concepts = to_concept[matching[a].nonzero(as_tuple = True)[0] + start_concepts]
            if (concepts < 0).any():
                raise RuntimeError(f"CS1C answer row {num_q + a} matches a node outside the concept space.")
            if len(concepts):
                answers.append(frozenset(concepts.tolist()))
                answer_labels.append(answer_row_to_name.get(num_q + a, str(num_q + a)))
        name = row_to_name[q]
        if not answers:
            print(f"CS1C question {name!r} has no answer tied to a concept; skipped.", flush = True)
            continue
        answers, answer_labels, correct = _cs1c_correct_answer(answers, answer_labels, name)
        if len(answers) > ANSWERS_PER_QUESTION:
            raise RuntimeError(
                f"CS1C question {name!r} has {len(answers)} answers; only {ANSWERS_PER_QUESTION} slots.")
        questions.append({
            'name': name,
            'answers': answers,
            'answer_labels': answer_labels,
            'correct': correct,
            'spheres': frozenset(concept_sphere(c) for a in answers for c in a),
        })
    return questions

def cs1c_question_pools(questions, allowed = None):
    """Per quiz, the questions every one of whose answers only matches spheres
    a student can have been exposed to by then: the sphere thirds up to and
    including the quiz's own (generate_exposures exposes third k from quiz
    2k - 1 on). allowed: optional per-quiz concept sets every answer must also
    lie inside."""
    pools = []
    for q in range(NUM_QUIZZES):
        exposed = set(torch.cat(SPHERE_THIRDS[:q // 2 + 1]).tolist())
        pools.append([
            i for i, question in enumerate(questions)
            if question['spheres'] <= exposed
            and (allowed is None or all(a <= allowed[q] for a in question['answers']))
        ])
    return pools

def _distinct_assignment(pools, k):
    """Whether every pool can get k questions with no question used twice
    across pools (bipartite matching of k slots per pool to questions)."""
    owner = {}
    slots = [(p, s) for p in range(len(pools)) for s in range(k)]

    def assign(slot, seen):
        for question in pools[slot[0]]:
            if question in seen:
                continue
            seen.add(question)
            if question not in owner or assign(owner[question], seen):
                owner[question] = slot
                return True
        return False

    return all(assign(slot, set()) for slot in slots)

def cs1c_feasibility_report(questions, pools):
    """Prints how well the CS1C questions can fill the quizzes. Every quiz
    needs QUESTIONS_PER_QUIZ distinct in-distribution questions plus
    QUESTIONS_PER_QUIZ different out-of-distribution ones; returns False if
    some quiz has fewer than that many eligible questions."""
    needed = 2 * QUESTIONS_PER_QUIZ
    names = lambda idx: ", ".join(repr(questions[i]['name']) for i in idx) or "none"
    print(f"CS1C: {len(questions)} usable questions; each quiz needs {QUESTIONS_PER_QUIZ} in-distribution "
          f"+ {QUESTIONS_PER_QUIZ} OOD questions, the OOD ones used by no in-distribution quiz.", flush = True)
    for q, pool in enumerate(pools):
        flag = "" if len(pool) >= needed else f"  <-- fewer than {needed}"
        print(f"  Quiz {q}: {len(pool)} eligible question(s){flag}: {names(pool)}", flush = True)

    impossible_pairs = [(a, b) for a in range(NUM_QUIZZES) for b in range(a + 1, NUM_QUIZZES)
                        if not _distinct_assignment([pools[a], pools[b]], QUESTIONS_PER_QUIZ)]
    if impossible_pairs:
        print(f"  Quiz pairs whose in-distribution questions cannot avoid overlapping: {impossible_pairs}",
              flush = True)
    if not _distinct_assignment(pools, QUESTIONS_PER_QUIZ):
        print("  The 6 in-distribution quizzes cannot all use distinct questions.", flush = True)
    return all(len(pool) >= needed for pool in pools)

def _cs1c_quiz_mask(questions, picks):
    """One quiz of build_quiz_bank's layout from CS1C question indices:
    ((QUESTIONS_PER_QUIZ, A + 1, C) mask, (QUESTIONS_PER_QUIZ,) correct).
    Questions with fewer than ANSWERS_PER_QUESTION answers leave the remaining
    slots empty; compute_quiz_eligibility never lets a student pick one."""
    mask = torch.zeros(QUESTIONS_PER_QUIZ, ANSWERS_PER_QUESTION + 1, NUM_MIS + NUM_SPHERE)
    correct = torch.zeros(QUESTIONS_PER_QUIZ, dtype = torch.long)
    for i, question_idx in enumerate(picks):
        for a, concept_set in enumerate(questions[question_idx]['answers']):
            mask[i, a, list(concept_set)] = 1.0
        correct[i] = questions[question_idx]['correct']
    return mask, correct

CS1C_PICK_ATTEMPTS = 5000

def pick_cs1c_questions(questions, pools):
    """Per quiz, QUESTIONS_PER_QUIZ distinct in-distribution questions and
    QUESTIONS_PER_QUIZ distinct OOD ones, all from the quiz's pool. No OOD
    question appears in any in-distribution quiz (in-distribution quizzes may
    share questions with each other). As with build_ood_quiz_bank, OOD answers
    must also lie inside the concepts their in-distribution quiz scores
    (quiz_spheres / quiz_mis), since students are only displayed those.

    Every quiz's in-distribution pick shrinks every quiz's OOD pool, so the
    in-distribution quizzes are drawn together, at random, and redrawn (up to
    CS1C_PICK_ATTEMPTS times) until every quiz has enough OOD questions left.
    Returns (in_picks, ood_picks), lists of per-quiz index lists."""
    k = QUESTIONS_PER_QUIZ
    for _ in range(CS1C_PICK_ATTEMPTS):
        in_picks = [_sample_distinct(pool, k) for pool in pools]
        used = set(i for picks in in_picks for i in picks)
        ood_pools = []
        for q, pool in enumerate(pools):
            spheres = quiz_spheres(q, _cs1c_quiz_mask(questions, in_picks[q])[0])
            allowed = frozenset((spheres + NUM_MIS).tolist()) | frozenset(quiz_mis(spheres).tolist())
            ood_pools.append([i for i in pool
                              if i not in used and all(a <= allowed for a in questions[i]['answers'])])
        if all(len(ood_pool) >= k for ood_pool in ood_pools):
            return in_picks, [_sample_distinct(ood_pool, k) for ood_pool in ood_pools]
    raise RuntimeError(
        f"--cs1c: no draw of in-distribution questions in {CS1C_PICK_ATTEMPTS} attempts left every quiz "
        f"{k} OOD questions that appear in no in-distribution quiz and stay inside the concepts that "
        f"quiz scores.")

def build_cs1c_quiz_bank(questions, picks):
    """build_quiz_bank's (mask, correct) layout from per-quiz question picks."""
    quizzes = [_cs1c_quiz_mask(questions, quiz_picks) for quiz_picks in picks]
    return torch.stack([m for m, _ in quizzes]), torch.stack([c for _, c in quizzes])

def build_cs1c_ood_quiz_bank():
    """--cs1c counterpart of build_ood_quiz_bank: the OOD questions
    pick_cs1c_questions chose, none of which appears in any in-distribution
    quiz."""
    for q, picks in enumerate(CS1C_OOD_PICKS):
        print(f"  OOD quiz {q}: {[CS1C_QUESTIONS[i]['name'] for i in picks]} (in-distribution: "
              f"{[CS1C_QUESTIONS[i]['name'] for i in CS1C_PICKS[q]]})", flush = True)
    return build_cs1c_quiz_bank(CS1C_QUESTIONS, CS1C_OOD_PICKS)

def build_ood_quiz_bank():
    """Answers stay inside each quiz's QUIZ_SPHERES / QUIZ_MIS -- the concepts
    compute_displayed scores there (the in-distribution bank always does, as
    QUIZ_SPHERES is built from it) -- so every trace is unchanged and only
    the answer options differ. Questions repeating one of QUIZ_ANSWER_MASK's
    are rejected."""
    if CS1C_QUESTIONS is not None:
        return build_cs1c_ood_quiz_bank()
    allowed = [frozenset((QUIZ_SPHERES[q] + NUM_MIS).tolist()) | frozenset(QUIZ_MIS[q].tolist())
               for q in range(NUM_QUIZZES)]
    exclude = [
        frozenset(
            question_signature([frozenset(QUIZ_ANSWER_MASK[q, i, a].nonzero(as_tuple = True)[0].tolist())
                                for a in range(ANSWERS_PER_QUESTION)])
            for i in range(QUESTIONS_PER_QUIZ))
        for q in range(NUM_QUIZZES)
    ]
    with torch.random.fork_rng(devices = []):
        torch.manual_seed(OOD_SEED)
        return build_quiz_bank(allowed, exclude, OOD_ATTEMPTS)

FORGET_TIMESTEPS = 3

FILE_EXTEND = "_post"
PRETRAIN_DIST = False

def conditional_clamp(A, B):
    cum_A = A.cumsum(dim=1)
    B_out = B.clone()
    T = B.shape[1]

    running = torch.zeros_like(B.select(1, 0))

    for t in range(T):
        b_t = B_out.select(1, t).clone()
        candidate = running + b_t
        exceeded = candidate > cum_A.select(1, t)

        b_t[exceeded] = 0.0
        B_out.select(1, t).copy_(b_t)
        running = running + b_t

    return B_out


def generate_quiz_timesteps(center, n_samples):
    timesteps = center * torch.ones((n_samples,)).long()
    shifts_rand = torch.rand((n_samples,))
    shifts = torch.where(
        shifts_rand < 0.33,
        -1 * torch.ones((n_samples,)),
        torch.where(shifts_rand < 0.67, torch.zeros(n_samples,), torch.ones((n_samples,)))
    ).long()
    return timesteps + shifts

def propagate_required(x):
    # exposures[:, :, 0] = torch.clamp(exposures[:, :, 0] + exposures[:, :, 1], max=1)
    x = x.clone()
    x[:, :, REQ_SPHERES[:, 0]] = torch.clamp(x[:, :, REQ_SPHERES[:, 0]] + x[:, :, REQ_SPHERES[:, 1]], max = 1)
    return x

def generate_exposures(quiz_timesteps_list):
    t_idx = torch.arange(TIMESTEPS).view(1, TIMESTEPS)        # (1, T)
    qt1   = quiz_timesteps_list[1].view(TRAIN_SAMPLES, 1)     # (S, 1)
    qt3   = quiz_timesteps_list[3].view(TRAIN_SAMPLES, 1)     # (S, 1)

    # Per-sample, per-timestep region indicators: (S, T)
    in_first  = (t_idx < qt1).float()
    in_second = ((t_idx >= qt1) & (t_idx < qt3)).float()
    in_third  = (t_idx >= qt3).float()

    # Which sphere indices are allowed per region: (NUM_SPHERE,). Regions can
    # overlap, since a quiz's answers may reach into other thirds.
    s1, s2, s3 = torch.zeros(3, NUM_SPHERE)
    s1[EXPOSURE_REGIONS[0]] = 1
    s2[EXPOSURE_REGIONS[1]] = 1
    s3[EXPOSURE_REGIONS[2]] = 1

    # Combine into a (S, T, NUM_SPHERE) mask via broadcasting
    sphere_mask = (
        in_first.unsqueeze(-1)  * s1 +
        in_second.unsqueeze(-1) * s2 +
        in_third.unsqueeze(-1)  * s3
    )

    # Spheres that already had a chance at exposure in an earlier section are
    # eligible for a lower-rate "review" exposure in later sections (unless the
    # current section already covers them).
    review_mask = (
        in_second.unsqueeze(-1) * (s1 * (1 - s2)) +
        in_third.unsqueeze(-1)  * (torch.maximum(s1, s2) * (1 - s3))
    )

    exposures = (torch.rand((TRAIN_SAMPLES, TIMESTEPS, NUM_SPHERE)) <= EXP_CHANCE).float() * sphere_mask
    review_exposures = (torch.rand((TRAIN_SAMPLES, TIMESTEPS, NUM_SPHERE)) <= REVIEW_CHANCE).float() * review_mask
    exposures = exposures + review_exposures

    # Bulk exposure: on every BULK_EXP_INTERVAL-th step, one coin per (student,
    # timestep) decides whether that student sees every sphere in the current
    # section. Quiz steps are excluded by the zeroing below.
    bulk_step = (t_idx % BULK_EXP_INTERVAL == 0).float()                                # (1, T)
    bulk_coin = (torch.rand((TRAIN_SAMPLES, TIMESTEPS)) <= BULK_EXP_CHANCE).float()     # (S, T)
    bulk_exposures = (bulk_step * bulk_coin).unsqueeze(-1) * sphere_mask
    exposures = torch.maximum(exposures, bulk_exposures)

    # Zero out quiz timesteps (each qt is a (S,) tensor)
    for qt in quiz_timesteps_list:
        exposures[torch.arange(TRAIN_SAMPLES), qt] = 0

    return exposures

def generate_feedback(quiz_timesteps_list):
    # Feedback only on the spheres the quiz covered.
    train_length = torch.arange(TRAIN_SAMPLES).unsqueeze(1)
    feedback = torch.zeros((TRAIN_SAMPLES, TIMESTEPS + 1, NUM_SPHERE)).float()
    for i, qt in enumerate(quiz_timesteps_list):
        feedback[train_length, (qt + 1).unsqueeze(1), QUIZ_SPHERES[i].unsqueeze(0)] = 1.0
    feedback = feedback[:, :TIMESTEPS]

    return feedback


def compute_forgetting(exposures, feedback, quiz_timesteps_list):
    # A quiz only counts as activity for the spheres it covered.
    train_length = torch.arange(TRAIN_SAMPLES).unsqueeze(1)
    tests_on = torch.zeros_like(exposures)
    for i, qt in enumerate(quiz_timesteps_list):
        tests_on[train_length, qt.unsqueeze(1), QUIZ_SPHERES[i].unsqueeze(0)] = 1

    activity = (exposures.long() | feedback.long() | tests_on.long()).float()

    forget_timestep = activity == 0

    for i in range(1, FORGET_TIMESTEPS):
        prev_activity = torch.roll(activity, shifts=i, dims=1)
        prev_activity[:, 0, :] = 1.0  # no forgetting before the first timestep

        forget_timestep = forget_timestep & (prev_activity == 0)

    forgetting = forget_timestep.float()

    forgetting = conditional_clamp(exposures + feedback, forgetting)
    return forgetting


def compute_masked_exposures(exposures, feedback, forgetting):
    exposure_mask = torch.tril(torch.ones(TIMESTEPS, TIMESTEPS), diagonal = -1).unsqueeze(0).expand(TRAIN_SAMPLES, -1, -1)
    masked_exposures = torch.bmm(exposure_mask, exposures + feedback - forgetting)

    masked_exposures_no_forget = torch.bmm(exposure_mask, exposures + feedback)
    no_exp = (masked_exposures_no_forget == 0).long()
    seen = (masked_exposures_no_forget > 0).long()
    return masked_exposures, no_exp, seen


def compute_labels(masked_exposures, quarter, half, three_quarter):
    train_length = torch.arange(TRAIN_SAMPLES)

    sphere_label = torch.zeros_like(masked_exposures)
    sphere_label[:half] = (masked_exposures[train_length[:half]] >= 3).long()
    sphere_label[half:] = (masked_exposures[train_length[half:]] >= 4).long()

    mis_label = torch.zeros((TRAIN_SAMPLES, TIMESTEPS, NUM_MIS))
    mis_label[:quarter] = (
            (masked_exposures[:quarter, :, MIS_SPHERES] == 1).long()
            | (masked_exposures[:quarter, :, MIS_SPHERES] == 2).long()
    )
    mis_label[quarter:half] = (
        (masked_exposures[quarter:half, :, MIS_SPHERES] == 2).long()
    )
    mis_label[half:three_quarter] = (
        (masked_exposures[half:three_quarter, :, MIS_SPHERES] == 1).long()
        | (masked_exposures[half:three_quarter, :, MIS_SPHERES] == 2).long()
        | (masked_exposures[half:three_quarter, :, MIS_SPHERES] == 3).long()
    )
    mis_label[three_quarter:] = (
            (masked_exposures[three_quarter:, :, MIS_SPHERES] == 2).long()
            | (masked_exposures[three_quarter:, :, MIS_SPHERES] == 3).long()
    )

    labels = torch.concat((mis_label, sphere_label), dim=2)
    return sphere_label, mis_label, labels


def compute_displayed(masked_exposures, quiz_timesteps_list,
                      quarter, half, three_quarter):
    train_length = torch.arange(TRAIN_SAMPLES)

    displayed_sphere = torch.zeros_like(masked_exposures[:, :, :NUM_SPHERE])
    displayed_mis = torch.zeros((TRAIN_SAMPLES, TIMESTEPS, NUM_MIS)).float()

    q1_cond = lambda v: (v == 1).long() | (v == 2).long()
    q2_cond = lambda v: (v == 2).long()
    q3_cond = lambda v: (v == 1).long() | (v == 2).long() | (v == 3).long()
    q4_cond = lambda v: (v == 2).long() | (v == 3).long()

    for i, qt in enumerate(quiz_timesteps_list):
        # First 3 quizzes: spheres 0,1 and misconception 0
        # Rest: spheres 0,2 and misconceptions 0,1
        # if i < 3:
        #     spheres = torch.arange(3 * NUM_SPHERE // 4)
        #     mis_indices = (DERIVED.t())[spheres + NUM_MIS].nonzero()[:, 1].unique()
        # else:
        #     spheres = torch.arange(NUM_SPHERE)[NUM_SPHERE // 4:]
        #     mis_indices = (DERIVED.t())[spheres + NUM_MIS].nonzero()[:, 1].unique()

        spheres = QUIZ_SPHERES[i]
        mis_indices = QUIZ_MIS[i]

        # Displayed sphere mastery
        for s in spheres:
            displayed_sphere[train_length[:half], qt[:half], s] = (
                masked_exposures[train_length[:half], qt[:half], s] >= 3
            ).float()
            displayed_sphere[train_length[half:], qt[half:], s] = (
                masked_exposures[train_length[half:], qt[half:], s] >= 4
            ).float()

        # Displayed misconceptions
        for m in mis_indices:
            ms = MIS_SPHERES[m]
            vals_q1 = masked_exposures[train_length[:quarter], qt[:quarter], ms]
            displayed_mis[train_length[:quarter], qt[:quarter], m] = q1_cond(vals_q1).float()

            vals_q2 = masked_exposures[train_length[quarter:half], qt[quarter:half], ms]
            displayed_mis[train_length[quarter:half], qt[quarter:half], m] = q2_cond(vals_q2).float()

            vals_q3 = masked_exposures[train_length[half:three_quarter], qt[half:three_quarter], ms]
            displayed_mis[train_length[half:three_quarter], qt[half:three_quarter], m] = q3_cond(vals_q3).float()

            vals_q4 = masked_exposures[train_length[three_quarter:], qt[three_quarter:], ms]
            displayed_mis[train_length[three_quarter:], qt[three_quarter:], m] = q4_cond(vals_q4).float()

    return displayed_sphere, displayed_mis


def compute_asked(quiz_timesteps_list):
    """(TRAIN_SAMPLES, TIMESTEPS, NUM_SPHERE): 1 where sphere s was quizzed at
    timestep t -- the same per-quiz sphere set (QUIZ_SPHERES) compute_displayed scores.
    `displayed` alone can't tell "asked and answered incorrectly" (displayed=0)
    apart from "not asked" (also displayed=0); this disambiguates them."""
    train_length = torch.arange(TRAIN_SAMPLES).unsqueeze(1)
    asked = torch.zeros((TRAIN_SAMPLES, TIMESTEPS, NUM_SPHERE))
    for i, qt in enumerate(quiz_timesteps_list):
        spheres = QUIZ_SPHERES[i]
        asked[train_length, qt.unsqueeze(1), spheres.unsqueeze(0)] = 1.0
    return asked


def compute_mis_asked(quiz_timesteps_list):
    """(TRAIN_SAMPLES, TIMESTEPS, NUM_MIS): 1 where misconception m was
    assessed at timestep t -- the same per-quiz misconception set (QUIZ_MIS)
    compute_displayed scores. Like compute_asked, this tells "assessed and not
    displayed" apart from "not assessed"."""
    train_length = torch.arange(TRAIN_SAMPLES).unsqueeze(1)
    mis_asked = torch.zeros((TRAIN_SAMPLES, TIMESTEPS, NUM_MIS))
    for i, qt in enumerate(quiz_timesteps_list):
        mis_asked[train_length, qt.unsqueeze(1), QUIZ_MIS[i].unsqueeze(0)] = 1.0
    return mis_asked


def propagate_displayed(displayed_mis, displayed_sphere):
    displayed = torch.concat((displayed_mis, displayed_sphere), dim=2)
    req_pairs = REQUIRED.t().nonzero()
    propagated_displayed = displayed.clone()
    propagated_displayed[:, :, req_pairs[:, 0]] = torch.clamp(
        propagated_displayed[:, :, req_pairs[:, 0]] + propagated_displayed[:, :, req_pairs[:, 1]], max=1
    )
    return displayed, propagated_displayed


def propagate_forgetting(masked_exposures, displayed, labels, half):
    train_length = torch.arange(TRAIN_SAMPLES)

    mastered = torch.zeros_like(masked_exposures, dtype=torch.bool)
    mastered[:half] = masked_exposures[train_length[:half]] >= 3
    mastered[half:] = masked_exposures[train_length[half:]] >= 4

    s_prime_local = REQ_SPHERES[:, 1]
    s_prime = s_prime_local + NUM_MIS

    # "Truly" mastered means the sphere clears its own threshold AND every
    # (possibly multi-level) prerequisite is also truly mastered -- you can't
    # know a derived concept without knowing what it depends on. Relax to a
    # fixed point since prerequisite chains run several levels deep.
    effective = mastered.clone()
    pairs = REQ_SPHERES.tolist()
    for _ in range(len(pairs) + 1):
        changed = False
        for p, d in pairs:
            updated = effective[:, :, d] & effective[:, :, p]
            if not torch.equal(updated, effective[:, :, d]):
                changed = True
                effective[:, :, d] = updated
        if not changed:
            break

    not_mastered_pairs = ~effective[:, :, s_prime_local]
    displayed = displayed.clone()
    labels = labels.clone()
    displayed[:, :, s_prime] = torch.where(
        not_mastered_pairs, torch.zeros_like(displayed[:, :, s_prime]), displayed[:, :, s_prime]
    )
    labels[:, :, s_prime] = torch.where(
        not_mastered_pairs, torch.zeros_like(labels[:, :, s_prime]), labels[:, :, s_prime]
    )

    return displayed, labels


def compute_quiz_eligibility(displayed, quiz_timesteps_list, answer_mask = None):
    """For each of the 6 quiz events, an (TRAIN_SAMPLES, QUESTIONS_PER_QUIZ,
    ANSWERS_PER_QUESTION) bool tensor: eligible[b, i, a] is True iff every
    concept associated with answer a of question i is "displayed" (per the
    same population-segmented exposure thresholds compute_displayed uses --
    e.g. 3 vs. 4 exposures to master a sphere, 1-or-2 vs. exactly-2 exposures
    to hold a misconception, depending on the student's cohort) for student b
    at that quiz's timestep. A student can only give an answer that intersects
    their knowledge state entirely; otherwise they answer "I don't know".
    Empty answer slots (unused by a --cs1c question) are never eligible.
    answer_mask defaults to the current QUIZ_ANSWER_MASK."""
    if answer_mask is None:
        answer_mask = QUIZ_ANSWER_MASK
    train_length = torch.arange(TRAIN_SAMPLES)
    eligibility = torch.zeros(
        NUM_QUIZZES, TRAIN_SAMPLES, QUESTIONS_PER_QUIZ, ANSWERS_PER_QUESTION, dtype = torch.bool
    )

    for q in range(NUM_QUIZZES):
        qt = quiz_timesteps_list[q]
        known = displayed[train_length, qt].float()  # (TRAIN_SAMPLES, NUM_MIS + NUM_SPHERE)
        real_mask = answer_mask[q, :, :ANSWERS_PER_QUESTION]  # (QUESTIONS_PER_QUIZ, ANSWERS_PER_QUESTION, C)
        uncovered = torch.einsum('qac,bc->bqa', real_mask, 1 - known)
        eligibility[q] = (uncovered == 0) & real_mask.any(dim = -1)

    return eligibility


def simulate_quiz_answers(eligibility, answer_mask = None):
    """Pick the eligible answer with the most spheres per (quiz, student,
    question), breaking ties between equally large answers uniformly at
    random; if none of the 4 real answers are eligible, the student answers
    'I don't know' (index ANSWERS_PER_QUESTION)."""
    if answer_mask is None:
        answer_mask = QUIZ_ANSWER_MASK
    # Sphere counts are integers and the noise is in [0, 1), so the noise
    # only decides between answers with the same count.
    sphere_counts = answer_mask[:, :, :ANSWERS_PER_QUESTION, NUM_MIS:].sum(dim = -1)  # (NUM_QUIZZES, Q, A)
    noise = sphere_counts.unsqueeze(1) + torch.rand(eligibility.shape)
    noise = noise.masked_fill(~eligibility, -1.0)
    any_eligible = eligibility.any(dim = -1)
    picks = noise.argmax(dim = -1)
    return torch.where(any_eligible, picks, torch.full_like(picks, ANSWERS_PER_QUESTION))


def assemble_quiz_labels(quiz_timesteps_list, picks):
    """picks: (NUM_QUIZZES, TRAIN_SAMPLES, QUESTIONS_PER_QUIZ) -> scatters into a
    (TRAIN_SAMPLES, TIMESTEPS, QUESTIONS_PER_QUIZ) answer tensor (-1 where no
    quiz occurred) and a (TRAIN_SAMPLES, TIMESTEPS) quiz-id tensor (-1 where no
    quiz occurred)."""
    train_length = torch.arange(TRAIN_SAMPLES)
    quiz_answers = -1 * torch.ones(TRAIN_SAMPLES, TIMESTEPS, QUESTIONS_PER_QUIZ, dtype = torch.long)
    quiz_ids = -1 * torch.ones(TRAIN_SAMPLES, TIMESTEPS, dtype = torch.long)

    for q in range(NUM_QUIZZES):
        qt = quiz_timesteps_list[q]
        quiz_answers[train_length, qt] = picks[q]
        quiz_ids[train_length, qt] = q

    return quiz_answers, quiz_ids


def compute_incompatible(displayed):
    # Misconception 0 is incompatible with sphere 0; misconception 1 with sphere 2
    incompatible_mis = displayed[:, :, MIS_SPHERES + NUM_MIS].clone()

    mis_indices = (DERIVED[:NUM_MIS, NUM_MIS:].t()).nonzero()
    incompatible_sphere = torch.zeros_like(displayed[:, :, NUM_MIS:])
    incompatible_sphere[:, :, mis_indices[:, 0]] += displayed[:, :, mis_indices[:, 1]]

    # incompatible_sphere = torch.concat(
    #      (displayed[:, :, :NUM_MIS].clone(),
    #      torch.zeros_like(displayed[:, :, 0:1]),
    #      displayed[:, :, 1:2].clone()),
    #     dim=2
    # )
    incompat = torch.concat((incompatible_mis, incompatible_sphere), dim=2)
    return incompatible_sphere, incompatible_mis, incompat

def compute_calc_weights(no_exp, seen, incompatible_sphere, incompatible_mis,
                         displayed_sphere, displayed_mis):
    # Mirrors compute_calc_labels override order to track source weights.
    # no_exp: 0.5, incompatible: 1.0, displayed: 1.0, seen: 1.0 (handled separately in loss)
    w_sphere = torch.ones(TRAIN_SAMPLES, TIMESTEPS, NUM_SPHERE)
    w_sphere = torch.where(no_exp > 0, 0.1 * torch.ones_like(w_sphere), w_sphere)
    w_sphere = torch.where(incompatible_sphere > 0, torch.ones_like(w_sphere), w_sphere)
    w_sphere = torch.where(displayed_sphere > 0, torch.ones_like(w_sphere), w_sphere)

    w_mis = torch.ones(TRAIN_SAMPLES, TIMESTEPS, NUM_MIS)
    w_mis = torch.where(no_exp[:, :, MIS_SPHERES] > 0, 0.25 * torch.ones_like(w_mis), w_mis)
    w_mis = torch.where(incompatible_mis > 0, torch.ones_like(w_mis), w_mis)
    w_mis = torch.where(displayed_mis > 0, torch.ones_like(w_mis), w_mis)

    return torch.concat((w_mis, w_sphere), dim=2)


def mask_true_labels(labels):
    mask = torch.rand(labels.shape) <= 0.50
    return torch.where(mask, labels, -1)

def compute_calc_labels(no_exp, seen, incompatible_sphere, incompatible_mis,
                        displayed_sphere, displayed_mis):
    calc_labels_sphere = -1 * torch.ones(TRAIN_SAMPLES, TIMESTEPS, 1)
    calc_labels_sphere = torch.where(no_exp > 0, 1 - no_exp, calc_labels_sphere)
    calc_labels_sphere = torch.where(incompatible_sphere > 0, 1 - incompatible_sphere, calc_labels_sphere)
    calc_labels_sphere = torch.where(displayed_sphere > 0, displayed_sphere, calc_labels_sphere)

    calc_labels_mis = -1 * torch.ones(TRAIN_SAMPLES, TIMESTEPS, 1)
    calc_labels_mis = torch.where(no_exp[:, :, MIS_SPHERES] > 0, 1 - no_exp[:, :, MIS_SPHERES], calc_labels_mis)
    calc_labels_mis = torch.where(incompatible_mis > 0, 1 - incompatible_mis, calc_labels_mis)
    calc_labels_mis = torch.where(displayed_mis > 0, displayed_mis, calc_labels_mis)

    calc_labels = torch.concat((calc_labels_mis, calc_labels_sphere), dim=2)
    return calc_labels

def verify_calc_labels(labels, calc_labels):
    valid = calc_labels != -1
    mismatch = valid & (calc_labels != labels)
    if mismatch.any():
        n, t, s = mismatch.nonzero()[0].tolist()
        raise Exception(
            f"calc_labels disagree with ground-truth labels at "
            f"{mismatch.sum().item()} of {valid.sum().item()} non-masked (-1) position(s); "
            f"first divergence at sample={n}, timestep={t}, label_index={s}: "
            f"calc_labels={calc_labels[n, t, s].item()} but labels={labels[n, t, s].item()}"
        )

def unmask_first(gt_labels, calc_labels, calc_weights, first_quiz):
    N, T, S = calc_labels.shape

    # ── 1. Build a (N, T) boolean mask: True where t < first_quiz[n] ──────────
    t_idx = torch.arange(T, device=calc_labels.device).unsqueeze(0)  # (1, T)
    boundary = first_quiz.unsqueeze(1)                                 # (N, 1)
    before_quiz = t_idx < boundary                                     # (N, T)

    # ── 2. Sample a Bernoulli mask with p=0.25 over the same shape ────────────
    coin = torch.bernoulli(
        torch.full((N, T), 0.1, device=calc_labels.device)
    ).bool()                                                            # (N, T)

    # ── 3. Replace only where BOTH conditions hold; expand S for gather ───────
    # use_gt = (before_quiz & coin).unsqueeze(-1).expand(N, T, S)        # (N, T, S)
    use_gt = coin.unsqueeze(-1).expand(N, T, S)

    return torch.where(use_gt, gt_labels, calc_labels), torch.where(use_gt, 1, calc_weights)

def time_since_last_one(x: torch.Tensor, fill=None) -> torch.Tensor:
    """
    x: (B, T, N) tensor of 0/1.
    Returns out (B, T, N) where out[i, t, j] = number of timesteps since
    sphere j was last 1 for example i. A 1 at the current timestep -> 0.

    Positions before the first 1 (no prior occurrence):
      fill is None  -> t + 1   (as if an implicit 1 sat at index -1)
      otherwise     -> the given fill value (e.g. a large int, or float('inf'))
    """
    B, T, N = x.shape
    t_idx = torch.arange(T, device=x.device).view(1, T, 1)          # (1, T, 1)
    neg1 = torch.full((), -1, dtype=t_idx.dtype, device=x.device)
    pos = torch.where(x.bool(), t_idx, neg1)                        # index of a 1, else -1
    last_one, _ = torch.cummax(pos, dim=1)                          # most recent 1 index <= t
    out = t_idx - last_one                                          # (B, T, N)

    if fill is not None:
        if isinstance(fill, float) and not torch.is_floating_point(out):
            out = out.float()
        out = out.masked_fill(last_one < 0, fill)
    return out

def build_inputs(exposures, feedback, displayed_mis, displayed_sphere,
                 propagated_exposures, propagated_displayed, propagated_feedback, mis_asked, asked):
    half_hot = torch.concat(
        (torch.ones(int(0.5 * TRAIN_SAMPLES)),
         torch.zeros(int(0.5 * TRAIN_SAMPLES))),
        dim=0
    )
    rol = torch.stack((half_hot, 1 - half_hot), dim=1)
    rol_sphere = rol.unsqueeze(1).unsqueeze(2).expand(-1, TIMESTEPS, NUM_SPHERE, -1)
    rol_mis = rol.unsqueeze(1).unsqueeze(2).expand(-1, TIMESTEPS, NUM_MIS, -1)

    half_split_hot = torch.concat((
        torch.ones(int(0.25 * TRAIN_SAMPLES)),
        torch.zeros(int(0.25 * TRAIN_SAMPLES)),
        torch.ones(int(0.25 * TRAIN_SAMPLES)),
        torch.zeros(int(0.25 * TRAIN_SAMPLES)),
    ))
    cre_om = torch.stack((half_split_hot, 1 - half_split_hot), dim=1)
    cre_om_sphere = cre_om.unsqueeze(1).unsqueeze(2).expand(-1, TIMESTEPS, NUM_SPHERE, -1)
    cre_om_mis = cre_om.unsqueeze(1).unsqueeze(2).expand(-1, TIMESTEPS, NUM_MIS, -1)

    MIS_SPHERES_BACK = DERIVED.t()[NUM_MIS:, :NUM_MIS].nonzero()

    incom_displayed_sphere = torch.zeros(displayed_mis.shape[0], displayed_mis.shape[1], NUM_SPHERE).long()
    for (start, end) in MIS_SPHERES_BACK:
        incom_displayed_sphere[:, :, start] |= displayed_mis[:, :, end].long()

    incom_displayed_sphere = incom_displayed_sphere.float()
    incom_displayed_mis = displayed_sphere[:, :, MIS_SPHERES]

    sphere_input = torch.concat(
        (rol_sphere, cre_om_sphere, exposures.unsqueeze(3), feedback.unsqueeze(3),
         displayed_sphere.unsqueeze(3), # incom_displayed_sphere.unsqueeze(3),
         # propagated_exposures.unsqueeze(3), propagated_feedback.unsqueeze(3),
         # propagated_displayed[:, :, NUM_MIS:].unsqueeze(3)
         # Last, so the models can slice it off: only xKTGNNModel's
         # student_gru reads it (xktsim_model.SPHERE_ASKED_FEATURE).
         asked.unsqueeze(3),
        ),
        dim=3
    )
    mis_input = torch.concat(
        (rol_mis, cre_om_mis,
         # exposures[:, :, MIS_SPHERES].unsqueeze(3),
         feedback[:, :, MIS_SPHERES].unsqueeze(3),
         displayed_mis.unsqueeze(3),
         # incom_displayed_mis.unsqueeze(3),
         # propagated_exposures[:, :, MIS_SPHERES].unsqueeze(3),
         # propagated_feedback[:, :, MIS_SPHERES].unsqueeze(3),
         # propagated_displayed[:, :, :NUM_MIS].unsqueeze(3),
         mis_asked.unsqueeze(3),
         ),
        dim=3
    )
    return sphere_input, mis_input


def save_data(data_stem, sphere_input, mis_input, labels, calc_labels,
              no_exp, seen, incompat, displayed, calc_weights, first_quiz,
              quiz_answers, quiz_ids, asked, ood_quiz_answers, ood_answer_mask, ood_correct_answer):

    if PRETRAIN_DIST:
        calc_weights = torch.ones_like(calc_weights)
        calc_labels = mask_true_labels(labels)
    else:
        # calc_labels, calc_weights = unmask_first(labels, calc_labels, calc_weights, first_quiz)
        pass

    files = {
        "mis" + FILE_EXTEND + ".pkl": mis_input,
        "sphere" + FILE_EXTEND + ".pkl": sphere_input,
        "labels" + FILE_EXTEND + ".pkl": labels,
        "calc_labels" + FILE_EXTEND + ".pkl": calc_labels,
        "calc_weights" + FILE_EXTEND + ".pkl": calc_weights,
        "no_exp" + FILE_EXTEND + ".pkl": no_exp,
        "seen" + FILE_EXTEND + ".pkl": seen,
        "incompat" + FILE_EXTEND + ".pkl": incompat.long(),
        "displayed" + FILE_EXTEND + ".pkl": displayed.long(),
        "quiz_answers" + FILE_EXTEND + ".pkl": quiz_answers,
        "quiz_ids" + FILE_EXTEND + ".pkl": quiz_ids,
        "asked" + FILE_EXTEND + ".pkl": asked,
        # Structural quiz bank: fixed across students/timesteps, so not per-run data.
        "quiz_answer_mask.pkl": QUIZ_ANSWER_MASK,
        "quiz_correct_answer.pkl": QUIZ_CORRECT_ANSWER,
        # Out-of-distribution bank (build_ood_quiz_bank) and every student's
        # picks under it, for testing (xktsim_test.py --ood); quiz_ids index both banks.
        "quiz_answers_ood" + FILE_EXTEND + ".pkl": ood_quiz_answers,
        "quiz_answer_mask_ood.pkl": ood_answer_mask,
        "quiz_correct_answer_ood.pkl": ood_correct_answer,
        # Which matrices and concept order the data is in, checked by
        # concept_space.load_data_pickle when the training/testing scripts load it.
        cs.CONCEPT_SPACE_FILE: cs.concept_space_info(),
    }
    os.makedirs(data_stem, exist_ok = True)
    for name, tensor in files.items():
        with open(os.path.join(data_stem, name), "wb") as f:
            pickle.dump(tensor, f)

def parse_args():
    parser = argparse.ArgumentParser(
        description = "Generate the synthetic xktsim dataset under data/xktsim (data/xktsim_cs1c with --cs1c). "
                      "Under --cs1c each quiz's questions are drawn from the CS1 Compendium qa / matching "
                      "matrices instead of generated at random; only questions whose answers match spheres "
                      "the students have been exposed to by that quiz are used.")
    cs.add_cs1c_arg(parser)
    return parser.parse_args()

def use_cs1c_bank():
    """Swap the random in-distribution bank for one drawn from the CS1C
    questions. Raises if some quiz has no eligible question."""
    global CS1C_QUESTIONS, CS1C_PICKS, CS1C_OOD_PICKS
    questions = load_cs1c_questions()
    pools = cs1c_question_pools(questions)
    if not cs1c_feasibility_report(questions, pools):
        raise RuntimeError(
            f"--cs1c: some quiz has fewer than {2 * QUESTIONS_PER_QUIZ} CS1C questions whose answers only "
            f"match spheres exposed by then (see the report above).")
    in_picks, ood_picks = pick_cs1c_questions(questions, pools)
    set_quiz_bank(*build_cs1c_quiz_bank(questions, in_picks))
    CS1C_QUESTIONS, CS1C_PICKS, CS1C_OOD_PICKS = questions, in_picks, ood_picks

def main():
    parse_args()  # --cs1c itself was already read by concept_space on import
    if cs.CS1C:
        use_cs1c_bank()

    quarter = int(0.25 * TRAIN_SAMPLES)
    half = int(0.5 * TRAIN_SAMPLES)
    three_quarter = int(0.75 * TRAIN_SAMPLES)

    quiz_timesteps_list = [generate_quiz_timesteps(c, TRAIN_SAMPLES) for c in [5, 10, 15, 20, 25, 30]]

    exposures_raw = generate_exposures(quiz_timesteps_list)
    feedback_raw = generate_feedback(quiz_timesteps_list)

    exposures = exposures_raw
    _propagated_exposures = propagate_required(exposures_raw)
    propagated_exposures = _propagated_exposures - exposures_raw
    feedback = feedback_raw
    _propagated_feedback = propagate_required(feedback_raw)
    propagated_feedback = _propagated_feedback - feedback_raw

    forgetting = compute_forgetting(_propagated_exposures, _propagated_feedback, quiz_timesteps_list)
    masked_exposures, no_exp, seen = compute_masked_exposures(_propagated_exposures, _propagated_feedback, forgetting)

    # Zero out 'seen' after the first quiz timestep for each sphere
    # first_quiz_per_sphere = torch.stack([
    #     quiz_timesteps_list[0],  # sphere 0: first tested in quiz 0
    #     quiz_timesteps_list[0],  # sphere 1: first tested in quiz 0
    #     quiz_timesteps_list[0],  # sphere 2: first tested in quiz 3
    # ], dim=1)  # (TRAIN_SAMPLES, NUM_SPHERE)

    # Each sphere is first tested by the first quiz whose sphere set covers it
    # (every sphere is in its own third's quizzes, so one always exists).
    first_quiz_idx = [next(q for q in range(NUM_QUIZZES) if i in QUIZ_SPHERES[q].tolist()) for i in range(NUM_SPHERE)]
    first_quiz_per_sphere = torch.stack([quiz_timesteps_list[q] for q in first_quiz_idx], dim = 1)

    t_idx = torch.arange(TIMESTEPS).unsqueeze(0).unsqueeze(2)  # (1, T, 1)
    seen = seen * (t_idx <= first_quiz_per_sphere.unsqueeze(1)).long()

    sphere_label, mis_label, labels = compute_labels(masked_exposures, quarter, half, three_quarter)
    print("GT Labels produced.", flush=True)

    displayed_sphere, displayed_mis = compute_displayed(
        masked_exposures, quiz_timesteps_list,
        quarter, half, three_quarter
    )
    print("Displays calculated.", flush=True)

    asked = compute_asked(quiz_timesteps_list)
    mis_asked = compute_mis_asked(quiz_timesteps_list)

    displayed = torch.concat((displayed_mis, displayed_sphere), dim = 2)
    displayed, labels = propagate_forgetting(masked_exposures, displayed, labels, half)
    displayed_mis, displayed_sphere = torch.split(displayed, (NUM_MIS, NUM_SPHERE), dim = 2)

    displayed_raw, _propagated_displayed = propagate_displayed(displayed_mis, displayed_sphere)
    propagated_displayed = _propagated_displayed - displayed_raw
    displayed_mis, displayed_sphere = torch.split(displayed, (NUM_MIS, NUM_SPHERE), dim = 2)

    sphere_input, mis_input = build_inputs(exposures, feedback, displayed_mis, displayed_sphere,
                                           propagated_exposures, propagated_displayed, propagated_feedback,
                                           mis_asked, asked)
    print("Input made.", flush=True)

    incompatible_sphere, incompatible_mis, incompat = compute_incompatible(displayed)

    calc_labels = compute_calc_labels(
        no_exp, seen, incompatible_sphere, incompatible_mis,
        displayed_sphere, displayed_mis
    )
    verify_calc_labels(labels, calc_labels)
    calc_weights = compute_calc_weights(
        no_exp, seen, incompatible_sphere, incompatible_mis,
        displayed_sphere, displayed_mis
    )
    print("Calc labels.", flush=True)

    quiz_eligibility = compute_quiz_eligibility(displayed, quiz_timesteps_list)
    quiz_picks = simulate_quiz_answers(quiz_eligibility)
    quiz_answers, quiz_ids = assemble_quiz_labels(quiz_timesteps_list, quiz_picks)
    print("Quiz answers simulated.", flush=True)

    # Same students and knowledge states, answering the unseen OOD bank. Its
    # tie-break noise is on its own RNG stream too, so the shuffle below is unchanged.
    ood_answer_mask, ood_correct_answer = build_ood_quiz_bank()
    with torch.random.fork_rng(devices = []):
        torch.manual_seed(OOD_SEED + 1)
        ood_quiz_picks = simulate_quiz_answers(
            compute_quiz_eligibility(displayed, quiz_timesteps_list, ood_answer_mask), ood_answer_mask)
    ood_quiz_answers, _ = assemble_quiz_labels(quiz_timesteps_list, ood_quiz_picks)
    print("OOD quiz answers simulated.", flush=True)

    # Shuffle all data
    perm = torch.randperm(TRAIN_SAMPLES)
    sphere_input = sphere_input[perm]
    mis_input = mis_input[perm]
    labels = labels[perm]
    displayed = displayed[perm]
    no_exp = no_exp[perm]
    seen = seen[perm]
    incompat = incompat[perm]
    calc_labels = calc_labels[perm]
    calc_weights = calc_weights[perm]
    quiz_answers = quiz_answers[perm]
    quiz_ids = quiz_ids[perm]
    asked = asked[perm]
    ood_quiz_answers = ood_quiz_answers[perm]

    # Per-timestep fraction of students holding each concept, from the final
    # labels (after propagate_forgetting gates spheres on their prerequisites).
    output_list = labels.float().mean(dim=0)

    print("[")
    for row in output_list:
        print("\t" + repr(row) + ",")
    print("]")

    # Extend no_exp with misconception sphere columns before saving
    no_exp = torch.concat((no_exp, no_exp[:, :, MIS_SPHERES]), dim=2)

    data_stem = os.path.join(os.getcwd(), cs.DATA_DIR)
    save_data(data_stem, sphere_input, mis_input, labels, calc_labels,
              no_exp, seen, incompat, displayed, calc_weights, quiz_timesteps_list[0],
              quiz_answers, quiz_ids, asked, ood_quiz_answers, ood_answer_mask, ood_correct_answer)

    # quiz_picks: (NUM_QUIZZES, TRAIN_SAMPLES, QUESTIONS_PER_QUIZ); "I don't know" counts as incorrect.
    for name, picks, correct in (("", quiz_picks, QUIZ_CORRECT_ANSWER), ("OOD ", ood_quiz_picks, ood_correct_answer)):
        correct_answers = (picks == correct.unsqueeze(1)).float()
        print(f"{name}Correct answers: {100 * correct_answers.mean().item():.2f}% "
              f"({int(correct_answers.sum().item())} / {correct_answers.numel()})")

    print("Finished.")


if __name__ == "__main__":
    main()
