import argparse
import os

import numpy as np

from .preprocess_assistments import load_dataset

# The ASSISTments counterpart of filter_junyi.py. There is no compute_dt here:
# ASSISTments carries no timestamp, so there is no inter-interaction gap to
# report -- see preprocess_assistments.py's module docstring.


def filter_exposures(log, max_exposures):
    """Drops a student's whole trace if any one of its timesteps has an exposure
    count (attempt_count) above max_exposures. Surviving traces are therefore
    left contiguous -- no timesteps are punched out of the middle of one."""
    total_rows = len(log)
    total_students = log["user_id"].nunique()

    offenders = log.loc[log["attempt_count"] > max_exposures, "user_id"].unique()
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


def print_statistics(log):
    num_rows = len(log)
    if num_rows == 0:
        print("No rows remaining.")
        return
    #end if

    correct = log["correct"].to_numpy()
    exposures = log["attempt_count"].to_numpy()
    hints = log["hint_count"].to_numpy()

    print(f"Positive labels_correct: {100 * np.mean(correct):.2f}%")
    print(f"Mean exposures:          {np.mean(exposures):.4f}")
    print(f"Mean hints:              {np.mean(hints):.4f}")
    print(f"Remaining rows:          {num_rows}")
    print(f"Remaining students:      {log['user_id'].nunique()}")
    print(f"Remaining skills:        {log['skill_id'].nunique()}")
#end print_statistics


def main():
    parser = argparse.ArgumentParser(
        description="Filter the ASSISTments log down to student traces whose every timestep has "
                    "at most --max-exposures exposures, dropping any trace that exceeds that "
                    "anywhere, then report statistics over what remains.")
    parser.add_argument("--data", default=os.path.join("data", "assistments", "skill_builder_data.csv"))
    parser.add_argument("--keep-scaffolding", action="store_true")
    parser.add_argument("--max-exposures", type=int, default=10)
    args = parser.parse_args()

    log, _, _, _, _, _, _ = load_dataset(args.data, keep_scaffolding=args.keep_scaffolding)
    log = filter_exposures(log, args.max_exposures)

    print_statistics(log)
#end main


if __name__ == "__main__":
    main()
#end if
