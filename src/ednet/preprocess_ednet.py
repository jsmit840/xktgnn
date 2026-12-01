import argparse
import csv
import os
import pickle
import random

import torch

torch.set_float32_matmul_precision('high')

# EdNet-KT3 preprocessing (Choi et al., "EdNet: A Large-Scale Hierarchical
# Dataset in Education", https://github.com/riiid/ednet) -- the EdNet
# counterpart of xktsim/generate_xktsim.py. It reads the KT3 action logs (one
# {user_id}.csv per student) and the Contents tables (questions.csv,
# lectures.csv) and writes the pickles every script in this directory reads
# from data/ednet.
#
# Mapping onto generate_xktsim.py's data:
#   * Concepts are EdNet's tags (shared by questions and lectures), indexed in
#     ascending numeric order. There are no misconceptions, so there is one
#     node type ("spheres" in xktsim's terms) and no DERIVED relation.
#   * The concept graph (xktsim's REQUIRED) is tag co-occurrence: tags i != j
#     are joined iff at least --cooc-min-count questions carry both. It is
#     symmetric, so it is a single relation (xktsim's [REQUIRED, REQUIRED.t()]
#     collapses into one).
#   * A quiz is a bundle (xktsim's quiz bank entry), with up to Q questions
#     (the largest bundle in questions.csv; smaller bundles leave the rest of
#     their rows empty). Every question has two answer slots (see
#     quiz_answer_mask.pkl below): CORRECT_SLOT, tied to the question's tags,
#     and INCORRECT_SLOT, tied to nothing -- the position xktsim's "I don't
#     know" slot held. A response is correct iff its user_answer equals the
#     question's correct_answer; only the last response before the submit
#     counts (as EdNet's README specifies).
#   * A timestep is one submitted bundle. Step 0 holds whatever the student
#     did before their first submitted bundle and has no quiz. Everything the
#     student does after submitting bundle k and before submitting the next
#     one -- lectures, explanations -- is folded into step k, after its quiz.
#     Every model predicts step t from steps < t only, so this way a lecture
#     watched just before a bundle informs that bundle's prediction, and the
#     explanation of bundle k lands before bundle k + 1, as generate_xktsim's
#     feedback lands at qt + 1.
#   * Exposure (a lecture): entering lecture l marks l's tag (lectures whose
#     tag is -1 are skipped).
#   * Feedback (an explanation): entering explanation e marks the tags of
#     every question in the bundle e explains (explanation ids equal bundle
#     ids).
#   * Elapsed time of a step is its bundle's submit minus enter time, and lag
#     time its enter time minus the previous bundle's submit time (0 for the
#     first bundle and for step 0), both in seconds -- SAINT+'s two temporal
#     features, which generate_xktsim.py could not supply.
#   * There is no ground-truth knowledge state, so no labels / calc_labels /
#     displayed are written; the per-step displayed/asked features are derived
#     from the answers at load time (gkt.sphere_features).
#   * There is no student profile.
#
# Students are drawn from the shuffled KT3 file list (--seed) until
# --num-students of them have at least one submitted bundle, so contiguous
# train/valid/test splits are random, as with generate_xktsim.main's shuffle.
#
# Written to data/ednet:
#   students.pkl          list of per-student dicts, in split order:
#                           user          str
#                           quiz_ids      (T,) long, bundle index or -1 (no quiz)
#                           quiz_answers  (T, Q) long, CORRECT_SLOT /
#                                         INCORRECT_SLOT, -1 where there is no
#                                         question, no response, or the
#                                         question has no tags
#                           exposure      (E, 2) long, (step, tag) pairs
#                           feedback      (F, 2) long, (step, tag) pairs
#                           elapsed, lag  (T,) float seconds
#   quiz_answer_mask.pkl  (NUM_BUNDLES, Q, 2, NUM_TAGS) bool, xktsim's quiz
#                         bank layout
#   bundle_part.pkl       (NUM_BUNDLES,) long, the bundle's part - 1 (0..6),
#                         SAINT+'s exercise category
#   tag_graph.pkl         (NUM_TAGS, NUM_TAGS) bool co-occurrence adjacency
#   index.pkl             the tag, bundle and question ids behind every index

# Must match the constants of the same name in gkt.py.
CORRECT_SLOT = 0
INCORRECT_SLOT = 1
ANSWER_SLOTS = 2

KT3_DIR = os.path.join("data", "ednet", "KT3")
CONTENTS_DIR = os.path.join("data", "ednet", "contents")
DATA_STEM = os.path.join("data", "ednet")

NUM_STUDENTS = 1000
COOC_MIN_COUNT = 1
SEED = 42


def item_number(item_id):
    """'q123' -> 123."""
    return int(item_id[1:])
#end item_number


def parse_tags(field):
    """questions.csv/lectures.csv tags field -> list of ints, without -1."""
    return [int(t) for t in field.split(";") if t.strip() and int(t) != -1]
#end parse_tags


def load_contents(contents_dir):
    """Reads questions.csv and lectures.csv. Returns a dict with:
        tags              sorted tag ids; tag_index maps a tag id to its index
        bundles           sorted bundle ids; bundle_index likewise
        bundle_questions  bundle id -> its question ids, in ascending order
        question_bundle   question id -> bundle id
        question_tags     question id -> tag indices
        question_answer   question id -> correct_answer letter
        bundle_part       bundle id -> part (of its first question)
        lecture_tags      lecture id -> tag indices (empty if -1)"""
    questions = []
    with open(os.path.join(contents_dir, "questions.csv"), newline="") as f:
        for row in csv.DictReader(f):
            questions.append(row)
        #end for
    #end with
    lectures = []
    with open(os.path.join(contents_dir, "lectures.csv"), newline="") as f:
        for row in csv.DictReader(f):
            lectures.append(row)
        #end for
    #end with

    tag_ids = set()
    for row in questions:
        tag_ids.update(parse_tags(row["tags"]))
    #end for
    for row in lectures:
        tag_ids.update(parse_tags(row["tags"]))
    #end for
    tags = sorted(tag_ids)
    tag_index = {t: i for i, t in enumerate(tags)}

    bundle_questions = {}
    question_bundle, question_tags, question_answer = {}, {}, {}
    for row in sorted(questions, key=lambda r: item_number(r["question_id"])):
        qid, bid = row["question_id"], row["bundle_id"]
        bundle_questions.setdefault(bid, []).append(qid)
        question_bundle[qid] = bid
        question_tags[qid] = sorted({tag_index[t] for t in parse_tags(row["tags"])})
        question_answer[qid] = row["correct_answer"].strip()
    #end for
    bundles = sorted(bundle_questions, key=item_number)
    bundle_index = {b: i for i, b in enumerate(bundles)}
    part_of = {row["question_id"]: int(row["part"]) for row in questions}
    bundle_part = {b: part_of[bundle_questions[b][0]] for b in bundles}

    lecture_tags = {row["lecture_id"]: [tag_index[t] for t in parse_tags(row["tags"])] for row in lectures}

    return {
        "tags": tags, "tag_index": tag_index, "bundles": bundles, "bundle_index": bundle_index,
        "bundle_questions": bundle_questions, "question_bundle": question_bundle,
        "question_tags": question_tags, "question_answer": question_answer,
        "bundle_part": bundle_part, "lecture_tags": lecture_tags,
    }
#end load_contents


def build_quiz_bank(contents):
    """(NUM_BUNDLES, Q, ANSWER_SLOTS, NUM_TAGS) bool: question q of bundle b's
    CORRECT_SLOT is tied to its tags; INCORRECT_SLOT and the rows past a
    bundle's last question to nothing."""
    bundles = contents["bundles"]
    max_questions = max(len(qs) for qs in contents["bundle_questions"].values())
    mask = torch.zeros(len(bundles), max_questions, ANSWER_SLOTS, len(contents["tags"]), dtype=torch.bool)
    for b, bid in enumerate(bundles):
        for q, qid in enumerate(contents["bundle_questions"][bid]):
            mask[b, q, CORRECT_SLOT, contents["question_tags"][qid]] = True
        #end for
    #end for
    return mask
#end build_quiz_bank


def build_tag_graph(contents, min_count):
    """(NUM_TAGS, NUM_TAGS) bool: tags i != j are adjacent iff at least
    min_count questions carry both."""
    num_tags = len(contents["tags"])
    counts = torch.zeros(num_tags, num_tags, dtype=torch.long)
    for tag_list in contents["question_tags"].values():
        if len(tag_list) < 2:
            continue
        #end if
        idx = torch.tensor(tag_list)
        counts[idx.unsqueeze(1), idx.unsqueeze(0)] += 1
    #end for
    graph = counts >= min_count
    graph.fill_diagonal_(False)
    return graph
#end build_tag_graph


class _Step:
    """One timestep while a trace is being read."""

    def __init__(self, quiz=-1, answers=None, elapsed=0.0, lag=0.0):
        self.quiz = quiz
        self.answers = answers or []
        self.elapsed = elapsed
        self.lag = lag
        self.exposure = set()
        self.feedback = set()
    #end __init__
#end _Step


def read_trace(path, contents):
    """One KT3 file -> its list of _Steps (see the module docstring), or None
    if the student never submitted a bundle."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    #end with
    rows.sort(key=lambda r: int(r["timestamp"]))

    bundle_index = contents["bundle_index"]
    steps = [_Step()]
    current, enter_ts, responses = None, None, {}
    last_submit_ts = None

    for row in rows:
        action, item, ts = row["action_type"], row["item_id"], int(row["timestamp"])
        kind = item[:1]
        if kind == "b" and action == "enter":
            current, enter_ts, responses = item, ts, {}
        elif kind == "b" and action == "submit" and item == current:
            if item in bundle_index:
                answers = []
                for qid in contents["bundle_questions"][item]:
                    picked = responses.get(qid)
                    if picked is None or not contents["question_tags"][qid]:
                        answers.append(-1)
                    elif picked == contents["question_answer"][qid]:
                        answers.append(CORRECT_SLOT)
                    else:
                        answers.append(INCORRECT_SLOT)
                    #end if/elif/else
                #end for
                lag = 0.0 if last_submit_ts is None else max(enter_ts - last_submit_ts, 0) / 1000.0
                steps.append(_Step(bundle_index[item], answers, max(ts - enter_ts, 0) / 1000.0, lag))
                last_submit_ts = ts
            #end if
            current = None
        elif kind == "q" and action == "respond":
            # Only the last response to a question before the submit counts.
            if current is not None and contents["question_bundle"].get(item) == current:
                responses[item] = (row.get("user_answer") or "").strip()
            #end if
        elif kind == "l" and action == "enter":
            steps[-1].exposure.update(contents["lecture_tags"].get(item, []))
        elif kind == "e" and action == "enter":
            bundle = "b" + item[1:]
            for qid in contents["bundle_questions"].get(bundle, []):
                steps[-1].feedback.update(contents["question_tags"][qid])
            #end for
        #end if/elif
    #end for

    return steps if len(steps) > 1 else None
#end read_trace


def pairs_tensor(steps, attr):
    pairs = [(t, tag) for t, step in enumerate(steps) for tag in sorted(getattr(step, attr))]
    return torch.tensor(pairs, dtype=torch.long).reshape(-1, 2)
#end pairs_tensor


def to_student(user, steps, max_questions):
    T = len(steps)
    quiz_answers = torch.full((T, max_questions), -1, dtype=torch.long)
    for t, step in enumerate(steps):
        if step.answers:
            quiz_answers[t, :len(step.answers)] = torch.tensor(step.answers, dtype=torch.long)
        #end if
    #end for
    return {
        "user": user,
        "quiz_ids": torch.tensor([step.quiz for step in steps], dtype=torch.long),
        "quiz_answers": quiz_answers,
        "exposure": pairs_tensor(steps, "exposure"),
        "feedback": pairs_tensor(steps, "feedback"),
        "elapsed": torch.tensor([step.elapsed for step in steps], dtype=torch.float),
        "lag": torch.tensor([step.lag for step in steps], dtype=torch.float),
    }
#end to_student


def save_pickle(name, obj):
    with open(os.path.join(DATA_STEM, name), "wb") as f:
        pickle.dump(obj, f)
    #end with
#end save_pickle


def main():
    args = parse_args()

    contents = load_contents(args.contents_dir)
    quiz_answer_mask = build_quiz_bank(contents)
    max_questions = quiz_answer_mask.shape[1]
    tag_graph = build_tag_graph(contents, args.cooc_min_count)
    print(f"{len(contents['tags'])} tags, {len(contents['bundles'])} bundles (up to {max_questions} questions), "
          f"{int(tag_graph.sum()) // 2} co-occurrence edges (min count {args.cooc_min_count})", flush=True)

    files = sorted(f for f in os.listdir(args.kt3_dir) if f.endswith(".csv"))
    random.Random(args.seed).shuffle(files)
    limit = args.num_students if args.num_students > 0 else len(files)

    students = []
    skipped = 0
    for name in files:
        if len(students) >= limit:
            break
        #end if
        steps = read_trace(os.path.join(args.kt3_dir, name), contents)
        if steps is None:
            skipped += 1
            continue
        #end if
        if args.max_steps is not None:
            steps = steps[:args.max_steps]
        #end if
        students.append(to_student(name[:-len(".csv")], steps, max_questions))
        if len(students) % 100 == 0:
            print(f"  read {len(students)} students", flush=True)
        #end if
    #end for
    print(f"{len(students)} students ({skipped} skipped with no submitted bundle)", flush=True)

    lengths = torch.tensor([s["quiz_ids"].shape[0] for s in students], dtype=torch.float)
    answers = torch.cat([s["quiz_answers"].reshape(-1) for s in students])
    answered = answers != -1
    print(f"Steps per student: mean {lengths.mean():.1f}, median {lengths.median():.0f}, "
          f"max {lengths.max():.0f}; {int(lengths.sum())} steps in all")
    print(f"Answered questions: {int(answered.sum())}, "
          f"{100 * (answers[answered] == CORRECT_SLOT).float().mean():.2f}% correct")
    print(f"Lecture exposures: {sum(s['exposure'].shape[0] for s in students)}, "
          f"explanation feedback: {sum(s['feedback'].shape[0] for s in students)} (step, tag) pairs", flush=True)

    os.makedirs(DATA_STEM, exist_ok=True)
    save_pickle("students.pkl", students)
    save_pickle("quiz_answer_mask.pkl", quiz_answer_mask)
    save_pickle("bundle_part.pkl", torch.tensor([contents["bundle_part"][b] - 1 for b in contents["bundles"]]))
    save_pickle("tag_graph.pkl", tag_graph)
    save_pickle("index.pkl", {
        "tags": contents["tags"], "bundles": contents["bundles"],
        "bundle_questions": [contents["bundle_questions"][b] for b in contents["bundles"]],
    })
    print("Finished.")
#end main


def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess EdNet-KT3 into data/ednet for the models in src/ednet.")
    parser.add_argument("--kt3-dir", default=KT3_DIR, help="Directory of KT3's {user_id}.csv files. Default: %(default)s")
    parser.add_argument("--contents-dir", default=CONTENTS_DIR,
                        help="Directory holding EdNet-Contents' questions.csv and lectures.csv. Default: %(default)s")
    parser.add_argument("--num-students", type=int, default=NUM_STUDENTS,
                        help="Students to keep (those with at least one submitted bundle); 0 keeps all. "
                             "Default: %(default)s")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Keep at most this many leading steps (step 0 included) per student. "
                             "Default: the whole trace.")
    parser.add_argument("--cooc-min-count", type=int, default=COOC_MIN_COUNT,
                        help="Questions two tags must share to be joined in the tag graph. Default: %(default)s")
    parser.add_argument("--seed", type=int, default=SEED, help="Student sampling/shuffling seed. Default: %(default)s")
    return parser.parse_args()
#end parse_args


if __name__ == "__main__":
    main()
#end if
