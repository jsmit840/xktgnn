import argparse
import os

import pandas as pd
import torch

# Preprocessing for the ASSISTments 2009-2010 "skill builder" data
# (https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data),
# mirroring preprocess_junyi.py.
#
# The two datasets are shaped differently in three ways that this file has to
# reconcile; everything downstream (assistments_train.py, gkt.py, ...) then
# sees the same tensors the Junyi pipeline produced:
#
#   1. Junyi ships a separate exercise_table.csv mapping each exercise to a
#      topic and to its prerequisite exercises. ASSISTments has no such table
#      -- the problem -> skill mapping lives in the interaction log itself
#      (the skill_id/skill_name columns), so the "exercise table" is derived
#      from the log here rather than loaded alongside it. That inverts the
#      load order relative to preprocess_junyi.py (log first, index second),
#      which is why this module exposes a single load_dataset() entry point
#      instead of that file's load_exercise_table/load_problem_log pair.
#
#   2. ASSISTments ships no prerequisite relations at all, so no
#      prerequisite.pt is written here. The prerequisite graph the RGCN
#      conditions on is instead derived from training-split transition
#      statistics at training time -- see
#      assistments_train.build_prerequisite_adjacency. It has to be built
#      after the train/valid/test split, not here, or validation/test
#      students' own transitions would leak into the fixed graph the model
#      conditions on at eval time.
#
#   3. ASSISTments has no timestamp column, so there is no analogue of
#      Junyi's `dt` (hours since the student's previous interaction). The
#      per-topic input is therefore [exposure, hints, correct] rather than
#      [exposure, hints, correct, dt] -- see
#      assistments_model.TOPIC_INPUT_LENGTH. `order_id` still orders a
#      student's interactions (it is a global, monotonically increasing
#      sequence number across the whole dataset), it just carries no
#      duration.
#
# Column correspondence with Junyi's problem_log.csv:
#
#   user_id             -> user_id
#   exercise            -> problem_id
#   time_done (order)   -> order_id  (ordering only, no elapsed time)
#   count_attempts      -> attempt_count
#   count_hints         -> hint_count
#   correct             -> correct
#   earned_proficiency  -> (none; see build_traces' labels_mastery)

# Columns read from the raw CSV. Everything else it carries (assignment_id,
# answer_text, teacher/school ids, the timing columns, ...) is unused by any
# model in this directory.
REQUIRED_COLUMNS = [
    "order_id",
    "user_id",
    "problem_id",
    "original",
    "correct",
    "attempt_count",
    "hint_count",
    "skill_id",
    "skill_name",
]

# Numeric columns a row cannot be missing and still be usable.
ESSENTIAL_NUMERIC = ("order_id", "user_id", "problem_id", "correct")
# Numeric columns whose absence is filled with 0 rather than dropping the row.
OPTIONAL_NUMERIC = ("attempt_count", "hint_count")


def load_problem_log(path, keep_scaffolding=False):
    """Read the raw ASSISTments interaction log, drop the rows no model here
    can use, and sort it into per-student interaction order.

    Rows dropped:
      - no skill annotation (skill_id is "NA"/blank/non-numeric). About 18% of
        the 2009-2010 skill-builder file. A topic index is what every model in
        this directory is keyed on, so a row without one cannot be placed.
      - scaffolding problems (original == 0), unless keep_scaffolding. A
        scaffolding row is a sub-question the tutor breaks an *original*
        problem into once the student gets it wrong, so keeping them both
        counts one attempt several times and makes "answered incorrectly"
        partly self-fulfilling.
      - anything whose order_id/user_id/problem_id/correct cannot be parsed as
        a number.

    The whole file is read as strings (dtype=str, keep_default_na=False) and
    converted afterwards, exactly as preprocess_junyi.load_exercise_table
    does: skill_id's missing marker is the literal text "NA", which pandas
    would otherwise turn into a float NaN and drag the entire column to
    float64.

    Returns the DataFrame with `correct` as bool and the numeric columns as
    int64, sorted by (user_id, order_id). order_id is a global, monotonically
    increasing sequence number, so sorting on it recovers each student's true
    interaction order -- the ASSISTments analogue of Junyi's (user_id,
    time_done) sort.
    """
    log = pd.read_csv(
        path,
        usecols=REQUIRED_COLUMNS,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )

    total = len(log)

    skill = pd.to_numeric(log["skill_id"].str.strip(), errors="coerce")
    has_skill = skill.notna()
    dropped_no_skill = total - int(has_skill.sum())
    log = log[has_skill].copy()
    # Normalized to a plain integer string ("1", not "1.0"), since some
    # distributions of this file write skill_id as a float.
    log["skill_id"] = skill[has_skill].astype("int64").astype(str).to_numpy()
    log["skill_name"] = log["skill_name"].str.strip()

    for column in ESSENTIAL_NUMERIC:
        log[column] = pd.to_numeric(log[column], errors="coerce")
    #end for
    usable = log[list(ESSENTIAL_NUMERIC)].notna().all(axis=1)
    dropped_unparsable = len(log) - int(usable.sum())
    log = log[usable].copy()
    for column in ESSENTIAL_NUMERIC:
        log[column] = log[column].astype("int64")
    #end for

    for column in OPTIONAL_NUMERIC:
        log[column] = pd.to_numeric(log[column], errors="coerce").fillna(0).astype("int64")
    #end for

    # A row whose `original` cannot be parsed is treated as an original
    # problem: dropping it would silently discard data over a malformed flag.
    original = pd.to_numeric(log["original"], errors="coerce").fillna(1)
    dropped_scaffolding = 0
    if not keep_scaffolding:
        is_original = original > 0
        dropped_scaffolding = len(log) - int(is_original.sum())
        log = log[is_original].copy()
    #end if

    # ASSISTments records correctness on the *first* attempt as 0/1; anything
    # nonzero is a correct answer.
    log["correct"] = log["correct"] > 0

    if dropped_no_skill:
        print(f"Dropped {dropped_no_skill} row(s) with no skill annotation.")
    #end if
    if dropped_unparsable:
        print(f"Dropped {dropped_unparsable} row(s) with an unparsable id/correctness field.")
    #end if
    if dropped_scaffolding:
        print(f"Dropped {dropped_scaffolding} scaffolding row(s) (original == 0).")
    #end if

    log = log.sort_values(["user_id", "order_id"], kind="mergesort")

    return log
#end load_problem_log


def build_exercise_table(log):
    """Derive the index tables preprocess_junyi.load_exercise_table returns
    from an exercise_table.csv, but from the ASSISTments log itself.

    "Topics" are ASSISTments skills (skill_id), matching the concept
    granularity every model in this directory works at; "exercises" are
    problems (problem_id).

    Returns (topics, topic_names, exercises, topic_to_idx, exercise_to_idx,
    exercise_to_topic_idx):
      topics       list[str] -- skill ids, sorted numerically
      topic_names  list[str] -- each skill's human-readable skill_name (its
                    id, if the file leaves the name blank). Several skill ids
                    share a name in this dataset, so the id is what indices
                    are keyed on and the name is carried alongside purely for
                    printing.
      exercises    list[str] -- problem ids, sorted numerically
      exercise_to_topic_idx LongTensor(num_exercises,) -- each problem's skill

    A problem is annotated with more than one skill in some distributions of
    this file. exercise_to_topic_idx keeps the first occurrence (matching
    preprocess_junyi.load_exercise_table's drop_duplicates(keep="first")) and
    reports how many problems were affected; the per-row topic index built by
    load_dataset is unaffected, since it reads each row's own skill_id.
    """
    topics = sorted(log["skill_id"].unique(), key=int)
    exercises = sorted(log["problem_id"].astype(str).unique(), key=int)

    topic_to_idx = {topic: i for i, topic in enumerate(topics)}
    exercise_to_idx = {exercise: i for i, exercise in enumerate(exercises)}

    first_rows = log.drop_duplicates(subset="problem_id", keep="first")
    first_skill = dict(zip(first_rows["problem_id"].astype(str), first_rows["skill_id"]))
    exercise_to_topic_idx = torch.tensor(
        [topic_to_idx[first_skill[exercise]] for exercise in exercises], dtype=torch.long
    )

    skills_per_exercise = log.groupby("problem_id")["skill_id"].nunique()
    ambiguous = int((skills_per_exercise > 1).sum())
    if ambiguous:
        print(f"{ambiguous} problem(s) carry more than one skill; kept the first for the "
              "matching adjacency.")
    #end if

    names = {}
    for topic, name in zip(log["skill_id"], log["skill_name"]):
        if topic not in names and name:
            names[topic] = name
        #end if
    #end for
    topic_names = [names.get(topic, topic) for topic in topics]

    return topics, topic_names, exercises, topic_to_idx, exercise_to_idx, exercise_to_topic_idx
#end build_exercise_table


def load_dataset(path, keep_scaffolding=False):
    """load_problem_log + build_exercise_table, with the per-row
    `exercise_idx`/`topic_idx` columns attached.

    This is the entry point the other preprocessing scripts in this directory
    (gkt_preprocess.py, preprocess_saint_plus.py, filter_assistments.py) call,
    replacing preprocess_junyi.py's load_exercise_table/load_problem_log pair
    -- ASSISTments has no separate exercise table to load first, so the index
    can only be built once the log has been read.

    `topic_idx` comes from each row's own skill_id, so it is exact even for a
    problem annotated with several skills.
    """
    log = load_problem_log(path, keep_scaffolding=keep_scaffolding)

    topics, topic_names, exercises, topic_to_idx, exercise_to_idx, exercise_to_topic_idx = \
        build_exercise_table(log)

    log["topic_idx"] = log["skill_id"].map(topic_to_idx).astype("int64")
    log["exercise_idx"] = log["problem_id"].astype(str).map(exercise_to_idx).astype("int64")

    return log, topics, topic_names, exercises, topic_to_idx, exercise_to_idx, exercise_to_topic_idx
#end load_dataset


def build_matching_adjacency(exercise_to_topic_idx, num_questions, num_topics):
    adjacency = torch.zeros((num_questions, num_topics), dtype=torch.bool)
    adjacency[torch.arange(num_questions), exercise_to_topic_idx] = True
    return adjacency
#end build_matching_adjacency


def build_synthetic_matching_adjacency(num_topics):
    # One synthetic answer per topic, matched to that topic alone.
    return torch.eye(num_topics, dtype=torch.bool)
#end build_synthetic_matching_adjacency


def build_traces(log, num_topics):
    # Each group is exactly one student's rows, already ordered by order_id.
    # Unlike preprocess_junyi.build_traces there is no dt to diff: ASSISTments
    # carries no timestamp, only that ordering.
    students = {}

    for user_id, group in log.groupby("user_id", sort=True):
        topic_idx_seq = torch.as_tensor(group["topic_idx"].to_numpy(), dtype=torch.long)
        hints_seq = torch.as_tensor(group["hint_count"].to_numpy(), dtype=torch.long)
        correct_seq = torch.as_tensor(group["correct"].to_numpy())
        attempts_seq = torch.as_tensor(group["attempt_count"].to_numpy())

        num_steps = topic_idx_seq.shape[0]
        steps = torch.arange(num_steps)

        exposure = torch.zeros((num_steps, num_topics), dtype=torch.long)
        exposure[steps, topic_idx_seq] = attempts_seq

        hints = torch.zeros((num_steps, num_topics), dtype=torch.long)
        hints[steps, topic_idx_seq] = hints_seq

        correct = torch.zeros((num_steps, num_topics), dtype=torch.bool)
        correct[steps, topic_idx_seq] = correct_seq

        incorrect = torch.zeros((num_steps, num_topics), dtype=torch.bool)
        incorrect[steps, topic_idx_seq] = ~correct_seq

        # ASSISTments has no analogue of Junyi's earned_proficiency flag, so
        # there is no per-step "the student became proficient in this skill
        # here" signal to record. The key is kept (all False) for interface
        # parity with traces.pt as preprocess_junyi.py writes it; note that
        # assistments_train.build_padded_tensors derives its labels from
        # exposure/correct and never reads this field, so an all-False tensor
        # changes nothing downstream.
        labels_mastery = torch.zeros((num_steps, num_topics), dtype=torch.bool)

        students[int(user_id)] = {
            # The topic answered at each step, kept explicitly rather than
            # recovered later via exposure.argmax(-1) as the Junyi pipeline
            # does: a row with attempt_count == 0 (~2% of this dataset)
            # produces an all-zero exposure row, whose argmax silently
            # resolves to topic 0 instead of the true topic.
            "concept": topic_idx_seq,
            "exposure": exposure,
            "hints": hints,
            "correct": correct,
            "incorrect": incorrect,
            "labels_mastery": labels_mastery,
            "labels_correct": correct_seq.clone(),
        }
    #end for

    return students
#end build_traces


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess the ASSISTments 2009-2010 skill-builder data into the per-topic "
                    "traces and matching adjacency the models in this directory consume "
                    "(the ASSISTments counterpart of preprocess_junyi.py).")
    parser.add_argument("--data", default=os.path.join("data", "assistments", "skill_builder_data.csv"),
                        help="The raw ASSISTments 2009-2010 skill-builder CSV.")
    parser.add_argument("--output-dir", default=os.path.join("data", "assistments"))
    parser.add_argument("--keep-scaffolding", action="store_true",
                        help="Keep scaffolding rows (original == 0) as their own interactions. "
                             "Default: only original problems, the usual convention for this "
                             "dataset -- see load_problem_log.")
    parser.add_argument("--filter", type=int, default=None, metavar="MAX_EXPOSURES",
                        help="If set, drop student traces with a timestep exceeding this many "
                             "exposures (attempt_count), as in filter_assistments.py.")
    args = parser.parse_args()

    log, topics, topic_names, exercises, topic_to_idx, exercise_to_idx, exercise_to_topic_idx = \
        load_dataset(args.data, keep_scaffolding=args.keep_scaffolding)

    real_matching_adjacency = build_matching_adjacency(exercise_to_topic_idx, len(exercises), len(topics))
    synthetic_matching_adjacency = build_synthetic_matching_adjacency(len(topics))
    matching_adjacency = torch.cat([real_matching_adjacency, synthetic_matching_adjacency], dim=0)

    num_real_answers = len(exercises)
    num_synthetic_answers = len(topics)
    synthetic_questions = [f"__synthetic__{topic}" for topic in topics]
    questions = exercises + synthetic_questions

    if args.filter is not None:
        from .filter_assistments import filter_exposures
        log = filter_exposures(log, args.filter)
    #end if
    students = build_traces(log, len(topics))

    os.makedirs(args.output_dir, exist_ok=True)

    torch.save(
        {
            "topics": topics,
            "topic_names": topic_names,
            "questions": questions,
            "adjacency": matching_adjacency,
            "num_real": num_real_answers,
            "num_synthetic": num_synthetic_answers,
        },
        os.path.join(args.output_dir, "matching.pt"),
    )

    torch.save(
        {"topics": topics, "topic_names": topic_names, "students": students},
        os.path.join(args.output_dir, "traces.pt"),
    )

    num_interactions = sum(s["concept"].numel() for s in students.values())
    print(f"Wrote {len(topics)} topics, {len(exercises)} questions, {len(students)} student "
          f"traces, {num_interactions} interactions.")
    print(f"Matching adjacency: {num_real_answers} real answer(s), {num_synthetic_answers} synthetic answer(s).")
    print("No prerequisite.pt: ASSISTments ships no prerequisite relations. The graph the RGCN "
          "conditions on is derived from the training split at training time -- see "
          "assistments_train.build_prerequisite_adjacency.")
#end main


if __name__ == "__main__":
    main()
#end if
