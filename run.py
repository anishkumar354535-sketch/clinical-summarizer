"""
Clinical Note Summariser — Full Evaluation Runner
Runs all tasks through the AI agent and prints scores.
"""

import json
from env import ClinicalEnv
from grader import grade_output
from agent import run_agent


def run_all():
    results = []
    for difficulty in ["easy", "medium", "hard"]:
        tasks = ClinicalEnv.load_tasks(f"tasks/{difficulty}.json")
        for task in tasks:
            print(f"\n{'='*65}")
            print(f"Task [{difficulty.upper()}]: {task['id']}")
            print(f"Note (first 100 chars): {task['note'][:100]}...")

            final_state = run_agent(task)
            score_result = grade_output(final_state, task["ground_truth"], task["note"])

            print(f"\n✅ Score : {score_result['final_score']}")
            for k, v in score_result["breakdown"].items():
                print(f"   {k:30s}: {v}")

            results.append({
                "task_id":    task["id"],
                "difficulty": difficulty,
                "score":      score_result["final_score"],
                "breakdown":  score_result["breakdown"],
            })

    # Summary
    print(f"\n{'='*65}")
    print("SUMMARY")
    for r in results:
        print(f"  {r['task_id']:20s} ({r['difficulty']:6s}) → {r['score']:.4f}")

    avg = sum(r["score"] for r in results) / len(results)
    print(f"\n  Average score: {avg:.4f}")


if __name__ == "__main__":
    run_all()
