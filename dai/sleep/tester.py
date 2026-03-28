
import json
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

from dai.config import (
    CURATED_DIR,
    DAILY_DIR,
    SELFTEST_NUM_QUESTIONS,
    SELFTEST_PASS_THRESHOLD,
    WEEKLY_DIR,
)
from dai.inference.context import build_system_prompt
from dai.utils import write_jsonl


def prepare_test(engine) -> tuple[list[str], str] | None:
    memory_content = _gather_recent_memory()
    if not memory_content:
        return None

    questions = _generate_questions(engine, memory_content)
    if not questions:
        return None

    return questions, memory_content


def run_test(engine, questions: list[str], memory_content: str) -> list[dict]:
    system_prompt = build_system_prompt(include_tools=False)
    results = []
    for q in questions:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": q},
        ]
        answer = engine.generate(messages, max_tokens=200)
        grade = _grade_answer(engine, q, answer, memory_content)
        results.append({"question": q, "answer": answer, "correct": grade})
    return results


def self_test(engine, logger, pre_results=None) -> tuple[bool, Path | None, list[dict]]:
    logger("Starting self-test phase...")

    if pre_results is not None:
        questions = [r["question"] for r in pre_results]
        memory_content = _gather_recent_memory()
        if not memory_content:
            logger("No memory content for self-test. Skipping (pass by default).")
            return True, None, []
    else:
        prepared = prepare_test(engine)
        if prepared is None:
            logger("No memory content for self-test. Skipping (pass by default).")
            return True, None, []
        questions, memory_content = prepared

    logger(f"Testing {len(questions)} questions...")

    post_results = run_test(engine, questions, memory_content)

    system_prompt = build_system_prompt(include_tools=False)
    correct = sum(1 for r in post_results if r["correct"])
    corrections = []
    for r in post_results:
        status = "PASS" if r["correct"] else "FAIL"
        logger(f"  [{status}] Q: {r['question'][:60]}...")
        if not r["correct"]:
            corrected = _generate_correction(engine, r["question"], r["answer"], memory_content)
            if corrected:
                logger(f"  corrected: {corrected[:60]}...")
                corrections.append({
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": r["question"]},
                        {"role": "assistant", "content": corrected},
                    ],
                    "score": 1.0,
                    "reward": 2.0,
                })

    score = correct / len(questions) if questions else 0
    logger(f"Self-test score: {correct}/{len(questions)} ({score:.0%})")

    corrections_path = None
    if corrections:
        corrections_path = CURATED_DIR / f"corrections_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
        write_jsonl(corrections_path, corrections)
        logger(f"{len(corrections)} corrections saved for remedial training.")

    passed = score >= SELFTEST_PASS_THRESHOLD
    if passed:
        logger("Self-test PASSED.")
    else:
        logger(f"Self-test FAILED (threshold: {SELFTEST_PASS_THRESHOLD:.0%}).")

    return passed, corrections_path, post_results


def _gather_recent_memory() -> str:
    texts = []

    if DAILY_DIR.exists():
        cutoff = datetime.now() - timedelta(days=7)
        for md_file in sorted(DAILY_DIR.glob("*.md")):
            try:
                file_date = datetime.strptime(md_file.stem, "%Y-%m-%d")
                if file_date >= cutoff:
                    texts.append(md_file.read_text())
            except ValueError:
                continue

    if WEEKLY_DIR.exists():
        for md_file in sorted(WEEKLY_DIR.glob("*.md"))[-4:]:
            texts.append(md_file.read_text())

    combined = "\n\n".join(texts)
    return combined[:6000] if len(combined) > 6000 else combined


def _generate_questions(engine, memory_content: str) -> list[str]:
    instruction = (
        "Generate factual questions based on the following conversation logs. "
        "Each question should test recall of a specific fact mentioned in the logs "
        "(e.g., user's name, preferences, things discussed).\n\n"
        f"Generate exactly {SELFTEST_NUM_QUESTIONS} questions, one per line.\n"
        "Output ONLY the questions, no numbering or extra text."
    )
    messages = [
        {"role": "user", "content": f"{instruction}\n\n{memory_content}"},
    ]

    response = engine.generate(messages, max_tokens=500)

    questions = [
        line.strip().lstrip("0123456789.-) ")
        for line in response.strip().split("\n")
        if line.strip() and "?" in line
    ]

    return questions[:SELFTEST_NUM_QUESTIONS]


def _grade_answer(engine, question: str, answer: str, memory_content: str) -> bool:
    instruction = (
        "You are grading an AI assistant's answer for factual correctness. "
        "You have the ground truth from conversation logs.\n\n"
        "Respond with ONLY 'CORRECT' or 'INCORRECT'.\n"
        "Be lenient - if the answer captures the essential fact, it's CORRECT."
    )
    messages = [
        {"role": "user", "content": (
            f"{instruction}\n\n"
            f"Ground truth from logs:\n{memory_content[:2000]}\n\n"
            f"Question: {question}\n"
            f"Answer: {answer}\n\n"
            "Is this answer correct?"
        )},
    ]

    response = engine.generate(messages, max_tokens=10)
    return "CORRECT" in response.upper()


def _generate_correction(engine, question: str, wrong_answer: str, memory_content: str) -> str | None:
    instruction = (
        "The AI assistant gave a WRONG answer to this question. "
        "Using the ground truth from conversation logs, write the CORRECT answer. "
        "Output ONLY the corrected answer - short, direct, factual. "
        "Do NOT mention that the previous answer was wrong."
    )
    messages = [
        {"role": "user", "content": (
            f"{instruction}\n\n"
            f"Ground truth from logs:\n{memory_content[:2000]}\n\n"
            f"Question: {question}\n"
            f"Wrong answer: {wrong_answer}\n\n"
            "Correct answer:"
        )},
    ]

    try:
        response = engine.generate(messages, max_tokens=200)
        corrected = response.strip()
        if corrected and len(corrected) > 2:
            return corrected
    except Exception as e:
        print(f"Self-test correction error: {e}", file=sys.stderr)

    return None
