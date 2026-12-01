"""Diagnose why simulated quiz answers are rarely correct.

Reruns generate_xktsim's pipeline (same seed, same call order as main(), so
results match a real run) up to quiz simulation and reports, per quiz:
  - structural: how many correct answers contain a concept that compute_displayed
    can never set at that quiz (so the correct answer can never be eligible)
  - empirical: how often the correct answer is eligible, how often students say
    "I don't know", and how many answers compete when the correct one is eligible
  - which concepts most often block the correct answer
Run from the repo root, like generate_xktsim.py.
"""
import os
import sys
from collections import Counter

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate_xktsim as g


def displayable_concepts(quiz_idx):
    """Concept indices (combined mis-then-sphere space) compute_displayed can set at this quiz."""
    spheres = g.QUIZ_SPHERES[quiz_idx]
    mis_indices = (g.DERIVED.t())[torch.cat([spheres, (g.REQUIRED[g.NUM_MIS:, g.NUM_MIS:].t())[spheres].nonzero()[:, 1]]).unique() + g.NUM_MIS].nonzero()[:, 1].unique()
    return set((spheres + g.NUM_MIS).tolist()) | set(mis_indices.tolist())


def concept_name(c):
    if c < g.NUM_MIS:
        return f"mis {c} (sphere {g.MIS_SPHERES[c].item()})"
    s = c - g.NUM_MIS
    third = next((t for t, sp in enumerate(g.SPHERE_THIRDS) if s in sp.tolist()), None)
    return f"sphere {s} (third {third})"


def run_pipeline():
    # Mirrors main() up to quiz simulation.
    quarter = int(0.25 * g.TRAIN_SAMPLES)
    half = int(0.5 * g.TRAIN_SAMPLES)
    three_quarter = int(0.75 * g.TRAIN_SAMPLES)

    quiz_timesteps_list = [g.generate_quiz_timesteps(c, g.TRAIN_SAMPLES) for c in [5, 10, 15, 20, 25, 30]]
    exposures_raw = g.generate_exposures(quiz_timesteps_list)
    feedback_raw = g.generate_feedback(quiz_timesteps_list)
    _propagated_exposures = g.propagate_required(exposures_raw)
    _propagated_feedback = g.propagate_required(feedback_raw)

    forgetting = g.compute_forgetting(_propagated_exposures, _propagated_feedback, quiz_timesteps_list)
    masked_exposures, _, _ = g.compute_masked_exposures(_propagated_exposures, _propagated_feedback, forgetting)

    _, _, labels = g.compute_labels(masked_exposures, quarter, half, three_quarter)
    displayed_sphere, displayed_mis = g.compute_displayed(
        masked_exposures, quiz_timesteps_list, quarter, half, three_quarter
    )
    displayed = torch.concat((displayed_mis, displayed_sphere), dim = 2)
    displayed, labels = g.propagate_forgetting(masked_exposures, displayed, labels, half)

    eligibility = g.compute_quiz_eligibility(displayed, quiz_timesteps_list)
    picks = g.simulate_quiz_answers(eligibility)
    return quiz_timesteps_list, displayed, eligibility, picks


def main():
    quiz_timesteps_list, displayed, eligibility, picks = run_pipeline()
    train_length = torch.arange(g.TRAIN_SAMPLES)
    correct_idx = g.QUIZ_CORRECT_ANSWER  # (NUM_QUIZZES, QUESTIONS_PER_QUIZ)

    print(f"NUM_MIS={g.NUM_MIS} NUM_SPHERE={g.NUM_SPHERE} third={g.NUM_SPHERE // 3}")
    print("quiz sphere-set sizes:", [len(s) for s in g.QUIZ_SPHERES])
    print("exposure region sizes:", [len(s) for s in g.EXPOSURE_REGIONS])
    print()

    total_correct = 0
    total = 0
    for q in range(g.NUM_QUIZZES):
        displayable = displayable_concepts(q)

        # Structural: correct answers containing a never-displayable concept.
        impossible = 0
        correct_sizes = []
        for i in range(g.QUESTIONS_PER_QUIZ):
            concepts = set(g.QUIZ_ANSWER_MASK[q, i, correct_idx[q, i]].nonzero(as_tuple = True)[0].tolist())
            correct_sizes.append(len(concepts))
            if not concepts <= displayable:
                impossible += 1

        # Empirical, over (student, question).
        elig = eligibility[q]                                                    # (S, Q, A)
        corr_elig = elig.gather(-1, correct_idx[q].view(1, -1, 1).expand(g.TRAIN_SAMPLES, -1, 1)).squeeze(-1)
        n_elig = elig.sum(dim = -1)
        is_correct = picks[q] == correct_idx[q].unsqueeze(0)
        idk = picks[q] == g.ANSWERS_PER_QUESTION
        known = displayed[train_length, quiz_timesteps_list[q]]                   # (S, C)

        total_correct += is_correct.sum().item()
        total += is_correct.numel()

        n_ce = corr_elig.sum().item()
        print(f"Quiz {q} (third {q // 2}):")
        print(f"  correct answers w/ never-displayable concept: {impossible}/{g.QUESTIONS_PER_QUIZ} questions")
        print(f"  correct-answer concept counts: {correct_sizes}")
        print(f"  correct picked:       {100 * is_correct.float().mean().item():6.2f}%")
        print(f"  correct eligible:     {100 * corr_elig.float().mean().item():6.2f}%")
        print(f"  'I don't know':       {100 * idk.float().mean().item():6.2f}%")
        print(f"  mean #eligible answers when correct eligible: "
              f"{(n_elig[corr_elig].float().mean().item() if n_ce else float('nan')):.2f}")
        print(f"  mean %displayed among displayable concepts: "
              f"{100 * known[:, sorted(displayable)].float().mean().item():6.2f}%")

        # Concepts that block the correct answer, counted over (student, question).
        blockers = Counter()
        for i in range(g.QUESTIONS_PER_QUIZ):
            concepts = g.QUIZ_ANSWER_MASK[q, i, correct_idx[q, i]].nonzero(as_tuple = True)[0]
            missing = (known[:, concepts] == 0)                                   # (S, k)
            for k, c in enumerate(concepts.tolist()):
                blockers[c] += missing[:, k].sum().item()
        top = blockers.most_common(5)
        print("  top blocking concepts (count over student x question):")
        for c, n in top:
            tag = "" if c in displayable else "  <-- never displayable at this quiz"
            print(f"    {concept_name(c)}: {n}{tag}")
        print()

    print(f"Overall correct: {100 * total_correct / total:.2f}% ({total_correct} / {total})")


if __name__ == "__main__":
    main()
