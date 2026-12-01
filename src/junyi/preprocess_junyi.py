import argparse
import os

import pandas as pd
import torch


def load_exercise_table(path):
    table = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)

    total = len(table)
    table = table[~table["topic"].isin(["N/A", ""])]
    dropped_no_topic = total - len(table)

    before_dedup = len(table)
    table = table.drop_duplicates(subset="name", keep="first")
    dropped_dupes = before_dedup - len(table)

    if dropped_no_topic:
        print(f"Dropped {dropped_no_topic} exercise(s) with no valid topic (N/A).")
    #end if
    if dropped_dupes:
        print(f"Dropped {dropped_dupes} duplicate exercise name row(s).")
    #end if

    topics = sorted(table["topic"].unique())
    exercises = sorted(table["name"].unique())

    topic_to_idx = {topic: i for i, topic in enumerate(topics)}
    exercise_to_idx = {exercise: i for i, exercise in enumerate(exercises)}

    table = table.set_index("name").loc[exercises]
    exercise_to_topic_idx = torch.tensor(
        [topic_to_idx[topic] for topic in table["topic"]], dtype=torch.long
    )

    return topics, exercises, topic_to_idx, exercise_to_idx, exercise_to_topic_idx, table
#end load_exercise_table


def build_matching_adjacency(exercise_to_topic_idx, num_questions, num_topics):
    adjacency = torch.zeros((num_questions, num_topics), dtype=torch.bool)
    adjacency[torch.arange(num_questions), exercise_to_topic_idx] = True
    return adjacency
#end build_matching_adjacency


def build_synthetic_matching_adjacency(num_topics):
    # One synthetic answer per topic, matched to that topic alone.
    return torch.eye(num_topics, dtype=torch.bool)
#end build_synthetic_matching_adjacency


def build_prerequisite_adjacency(table, topic_to_idx, exercise_to_idx, num_topics):
    child_topic_idx = []
    parent_topic_idx = []
    dropped_refs = 0

    for _, row in table.iterrows():
        prereqs = row["prerequisites"].strip()
        if not prereqs:
            continue
        #end if

        child_topic = row["topic"]
        for parent_name in prereqs.split(","):
            parent_name = parent_name.strip()
            if not parent_name:
                continue
            #end if
            if parent_name not in exercise_to_idx:
                dropped_refs += 1
                continue
            #end if

            parent_topic = table.loc[parent_name, "topic"]
            if parent_topic == child_topic:
                continue
            #end if

            child_topic_idx.append(topic_to_idx[child_topic])
            parent_topic_idx.append(topic_to_idx[parent_topic])
        #end for
    #end for

    if dropped_refs:
        print(f"Dropped {dropped_refs} prerequisite reference(s) to unknown exercises.")
    #end if

    adjacency = torch.zeros((num_topics, num_topics), dtype=torch.bool)
    if child_topic_idx:
        u = torch.tensor(child_topic_idx, dtype=torch.long)
        v = torch.tensor(parent_topic_idx, dtype=torch.long)
        adjacency[u, v] = True
    #end if
    adjacency.fill_diagonal_(False)

    return adjacency
#end build_prerequisite_adjacency


def print_prerequisites(topics, adjacency):
    for child_idx, child_topic in enumerate(topics):
        parent_idx = torch.nonzero(adjacency[child_idx], as_tuple=True)[0].tolist()
        if parent_idx:
            parent_names = ", ".join(topics[i] for i in parent_idx)
            print(f"{child_topic}: requires {parent_names}")
        else:
            print(f"{child_topic}: no prerequisites")
        #end if
    #end for
#end print_prerequisites


def load_problem_log(path, exercise_to_idx, exercise_to_topic_idx):
    log = pd.read_csv(
        path,
        usecols=["user_id", "exercise", "time_done", "count_hints", "correct", "earned_proficiency", "count_attempts"],
        dtype={
            "user_id": "int64",
            "exercise": "category",
            "time_done": "int64",
            "count_hints": "int64",
            "correct": "category",
            "earned_proficiency": "category",
            "count_attempts": "int64"
        },
    )
    log["correct"] = log["correct"] == "true"
    log["earned_proficiency"] = log["earned_proficiency"] == "true"

    categories = log["exercise"].cat.categories
    topic_lookup = torch.full((len(categories),), -1, dtype=torch.long)
    for i, exercise in enumerate(categories):
        if exercise in exercise_to_idx:
            topic_lookup[i] = exercise_to_topic_idx[exercise_to_idx[exercise]]
        #end if
    #end for

    log["topic_idx"] = topic_lookup[torch.as_tensor(log["exercise"].cat.codes.to_numpy(), dtype=torch.long)].numpy()

    total = len(log)
    log = log[log["topic_idx"] >= 0]
    dropped = total - len(log)
    if dropped:
        print(f"Dropped {dropped} problem log row(s) referencing unknown/invalid exercises.")
    #end if

    log = log.sort_values(["user_id", "time_done"], kind="mergesort")

    return log
#end load_problem_log


def build_traces(log, num_topics):
    # Each group is exactly one student's rows, already time-ordered; dt below is
    # therefore always a diff against that same student's own previous timestep.
    students = {}

    for user_id, group in log.groupby("user_id", sort=True):
        topic_idx_seq = torch.as_tensor(group["topic_idx"].to_numpy(), dtype=torch.long)
        time_seq = torch.as_tensor(group["time_done"].to_numpy(), dtype=torch.long)
        hints_seq = torch.as_tensor(group["count_hints"].to_numpy(), dtype=torch.long)
        correct_seq = torch.as_tensor(group["correct"].to_numpy())
        proficiency_seq = torch.as_tensor(group["earned_proficiency"].to_numpy())
        attempts_seq = torch.as_tensor(group["count_attempts"].to_numpy())

        num_steps = topic_idx_seq.shape[0]
        steps = torch.arange(num_steps)

        exposure = torch.zeros((num_steps, num_topics), dtype=torch.long)
        exposure[steps, topic_idx_seq] = attempts_seq

        hints = torch.zeros((num_steps, num_topics), dtype=torch.long)
        hints[steps, topic_idx_seq] = hints_seq

        correct = torch.zeros((num_steps, num_topics), dtype=torch.bool)
        correct[steps, topic_idx_seq] = correct_seq

        labels_mastery = torch.zeros((num_steps, num_topics), dtype=torch.bool)
        labels_mastery[steps, topic_idx_seq] = proficiency_seq

        dt = torch.zeros((num_steps,), dtype=torch.float32)
        if num_steps > 1:
            # time_done is a timestamp in microseconds; divide by 3600 so dt
            # is in hours instead.
            dt[1:] = (time_seq[1:] - time_seq[:-1]).float() / 1000000 / 3600
        #end if

        students[int(user_id)] = {
            "exposure": exposure,
            "hints": hints,
            "correct": correct,
            "dt": dt,
            "labels_mastery": labels_mastery,
            "labels_correct": correct_seq.clone(),
        }
    #end for

    return students
#end build_traces


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exercise-table", default=os.path.join("data", "junyi", "exercise_table.csv"))
    parser.add_argument("--problem-log", default=os.path.join("data", "junyi", "problem_log.csv"))
    parser.add_argument("--output-dir", default=os.path.join("data", "junyi"))
    parser.add_argument("--filter", type=int, default=None, metavar="MAX_EXPOSURES",
                         help="If set, drop student traces with a timestep exceeding this many "
                              "exposures (count_attempts), as in filter_junyi.py.")
    args = parser.parse_args()

    topics, exercises, topic_to_idx, exercise_to_idx, exercise_to_topic_idx, table = \
        load_exercise_table(args.exercise_table)

    real_matching_adjacency = build_matching_adjacency(exercise_to_topic_idx, len(exercises), len(topics))
    synthetic_matching_adjacency = build_synthetic_matching_adjacency(len(topics))
    matching_adjacency = torch.cat([real_matching_adjacency, synthetic_matching_adjacency], dim=0)

    num_real_answers = len(exercises)
    num_synthetic_answers = len(topics)
    synthetic_questions = [f"__synthetic__{topic}" for topic in topics]
    questions = exercises + synthetic_questions

    prerequisite_adjacency = build_prerequisite_adjacency(table, topic_to_idx, exercise_to_idx, len(topics))

    log = load_problem_log(args.problem_log, exercise_to_idx, exercise_to_topic_idx)
    if args.filter is not None:
        from .filter_junyi import filter_exposures
        log = filter_exposures(log, args.filter)
    #end if
    students = build_traces(log, len(topics))

    os.makedirs(args.output_dir, exist_ok=True)

    torch.save(
        {"topics": topics, "adjacency": prerequisite_adjacency},
        os.path.join(args.output_dir, "prerequisite.pt"),
    )

    torch.save(
        {
            "topics": topics,
            "questions": questions,
            "adjacency": matching_adjacency,
            "num_real": num_real_answers,
            "num_synthetic": num_synthetic_answers,
        },
        os.path.join(args.output_dir, "matching.pt"),
    )

    torch.save(
        {"topics": topics, "students": students},
        os.path.join(args.output_dir, "traces.pt"),
    )

    print(f"Wrote {len(topics)} topics, {len(exercises)} questions, {len(students)} student traces.")
    print(f"Matching adjacency: {num_real_answers} real answer(s), {num_synthetic_answers} synthetic answer(s).")

    print("Prerequisite relationships:")
    print_prerequisites(topics, prerequisite_adjacency)
#end main


if __name__ == "__main__":
    main()
#end if
