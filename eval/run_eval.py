"""
F11 — Evaluation harness.

Runs the fixed test set (>=10 questions) through the graph TWICE — once
with the critic enabled, once without — and scores both with an LLM-judge
(1-5 score vs a reference answer) plus a "% grounded in evidence" proxy
metric. Prints a metrics table comparing "with critic" vs "without critic".

Run with:  python -m eval.run_eval
"""
import json
import statistics
import time
from pathlib import Path

from pydantic import BaseModel, Field

from app.graph.build_graph import build_graph
from app.config import llm, GRAPH_RECURSION_LIMIT

TEST_SET_PATH = Path(__file__).parent / "test_questions.json"


class JudgeScore(BaseModel):
    score: int = Field(description="1-5, how correct/complete the answer is vs the reference")
    reason: str


def llm_judge(question: str, answer: str, reference: str) -> int:
    prompt = (
        f"Question: {question}\nReference answer: {reference}\nModel's answer: {answer}\n\n"
        f"Score the model's answer from 1 (wrong/irrelevant) to 5 (fully correct and complete) "
        f"compared to the reference answer."
    )
    result = llm.with_structured_output(JudgeScore).invoke(prompt)
    return result.score


def run_once(graph, test_set: list[dict]) -> dict:
    judge_scores = []
    n_with_evidence = 0

    for i, item in enumerate(test_set, 1):
        print(f"  [{i}/{len(test_set)}] {item['question'][:60]}...", flush=True)
        state = {
            "question": item["question"],
            "documents": [],
            "steps": [],
            "revisions": 0,
        }
        try:
            result = graph.invoke(state, config={"recursion_limit": GRAPH_RECURSION_LIMIT})
            answer = result.get("answer", "")
            has_evidence = bool(
                result.get("documents") or result.get("sql_result") or result.get("code_result")
            )
        except Exception as e:
            answer = f"ERROR: {e}"
            has_evidence = False
            print(f"      -> ERROR: {e}", flush=True)

        score = llm_judge(item["question"], answer, item["reference"])
        print(f"      -> judge score: {score}/5", flush=True)
        judge_scores.append(score)
        n_with_evidence += 1 if has_evidence else 0

        time.sleep(3)  # be gentle with the shared classroom proxy's rate limit

    return {
        "avg_judge_score": round(statistics.mean(judge_scores), 2),
        "pct_grounded_in_evidence": round(100 * n_with_evidence / len(test_set), 1),
        "n_questions": len(test_set),
    }


def main():
    test_set = json.loads(TEST_SET_PATH.read_text())
    assert len(test_set) >= 10, "Test set must have at least 10 questions (rubric F11)."

    print(f"Running evaluation over {len(test_set)} questions...\n")

    print("--- WITH critic ---")
    graph_with_critic = build_graph(with_critic=True)
    results_with = run_once(graph_with_critic, test_set)

    print("--- WITHOUT critic ---")
    graph_without_critic = build_graph(with_critic=False)
    results_without = run_once(graph_without_critic, test_set)

    print("\n=== Evaluation results ===")
    print(f"{'Metric':<28}{'With critic':<15}{'Without critic':<15}")
    print(f"{'Avg LLM-judge score (1-5)':<28}{results_with['avg_judge_score']:<15}{results_without['avg_judge_score']:<15}")
    print(f"{'% answers grounded':<28}{results_with['pct_grounded_in_evidence']:<15}{results_without['pct_grounded_in_evidence']:<15}")
    print(f"{'N questions':<28}{results_with['n_questions']:<15}{results_without['n_questions']:<15}")


if __name__ == "__main__":
    main()