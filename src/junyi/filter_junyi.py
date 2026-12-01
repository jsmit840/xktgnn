import argparse
import os

import numpy as np

from .preprocess_junyi import load_exercise_table, load_problem_log

# Kept identical to preprocess_junyi.py's dt scaling; see compute_dt.
DT_DIVISOR = 3600.0


def filter_exposures(log, max_exposures):
    """Drops a student's whole trace if any one of its timesteps has an exposure
    count (count_attempts) above max_exposures. Surviving traces are therefore
    left contiguous -- no timesteps are punched out of the middle of one."""
    total_rows = len(log)
    total_students = log["user_id"].nunique()

    offenders = log.loc[log["count_attempts"] > max_exposures, "user_id"].unique()
    log = log[~log["user_id"].isin(offenders)]

    dropped_rows = total_rows - len(log)
    dropped_students = len(offenders)

    if dropped_students:
        row_pct = 100 * dropped_rows / total_rows if total_rows else 0.0
        student_pct = 100 * dropped_students / total_students if total_students else 0.0
        print(f"Dropped {dropped_students} student trace(s) with more than {max_exposures} "
              f"exposure(s) at some timestep ({student_pct:.2f}% of {total_students}).")
        print(f"That removed {dropped_rows} row(s) ({row_pct:.2f}% of {total_rows}).")
    #end if

    return log
#end filter_exposures


def compute_dt(log):
    """dt in hours against the student's own previous timestep, 0 at the first
    step of each student. Because the filter drops whole traces, surviving ones
    are untouched, so this is exactly the dt build_traces would produce. The log
    is already sorted by (user_id, time_done), so a grouped diff walks it the
    same way build_traces does."""
    # Same divisor as build_traces in preprocess_junyi.py, so the reported mean
    # describes the dt the model actually trains on. Note that time_done is a
    # Unix timestamp in *microseconds* (e.g. 1420714810324490), not seconds, so
    # this scale is 1e6 too large -- see DT_DIVISOR if that gets fixed upstream.
    dt = log.groupby("user_id", sort=False)["time_done"].diff() / DT_DIVISOR
    return dt.fillna(0.0).to_numpy()
#end compute_dt


def print_statistics(log):
    num_rows = len(log)
    if num_rows == 0:
        print("No rows remaining.")
        return
    #end if

    correct = log["correct"].to_numpy()
    exposures = log["count_attempts"].to_numpy()
    hints = log["count_hints"].to_numpy()
    dt = compute_dt(log)

    print(f"Positive labels_correct: {100 * np.mean(correct):.2f}%")
    print(f"Mean exposures:          {np.mean(exposures):.4f}")
    print(f"Mean dt:                 {np.mean(dt):.4f}")
    print(f"Mean hints:              {np.mean(hints):.4f}")
    print(f"Remaining rows:          {num_rows}")
    print(f"Remaining students:      {log['user_id'].nunique()}")
#end print_statistics


def main():
    parser = argparse.ArgumentParser(
        description="Filter the Junyi problem log down to student traces whose every "
                    "timestep has at most --max-exposures exposures, dropping any trace "
                    "that exceeds that anywhere, then report statistics over what remains.")
    parser.add_argument("--exercise-table", default=os.path.join("data", "junyi", "exercise_table.csv"))
    parser.add_argument("--problem-log", default=os.path.join("data", "junyi", "problem_log.csv"))
    parser.add_argument("--max-exposures", type=int, default=10)
    args = parser.parse_args()

    _, _, _, exercise_to_idx, exercise_to_topic_idx, _ = load_exercise_table(args.exercise_table)

    log = load_problem_log(args.problem_log, exercise_to_idx, exercise_to_topic_idx)
    log = filter_exposures(log, args.max_exposures)

    print_statistics(log)
#end main


if __name__ == "__main__":
    main()
#end if
