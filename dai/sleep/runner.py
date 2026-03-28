
import sys
from datetime import datetime, timedelta

import dai.config as config
from dai.utils import load_jsonl


PHASE_LABELS = {
    1: "Curating memories",
    2: "Compressing old memories",
    3: "Training (LoRA fine-tune)",
    4: "Self-testing",
    5: "Checking LoRA merge",
}


def allocate_rem_scopes(total: int) -> list[tuple[str, int]]:
    month = 1
    week = 1
    remainder = total - month - week
    today = min(remainder, config.REM_TODAY_CAP)
    week += remainder - today
    return [("today", today), ("week", week), ("month", month)]


def gather_curated_files(scope: str, today_curated: "Path | None") -> list["Path"]:
    from pathlib import Path

    if scope == "today":
        if today_curated and today_curated.exists():
            return [today_curated]
        return []

    now = datetime.now()
    if scope == "week":
        min_age, max_age = 0, 7
    else:
        min_age, max_age = 8, 30

    files: list[Path] = []
    curated_dir = config.CURATED_DIR
    if not curated_dir.is_dir():
        return files

    for f in sorted(curated_dir.glob("curated_*.jsonl")):
        try:
            date_str = f.stem.split("_", 1)[1][:8]
            file_date = datetime.strptime(date_str, "%Y%m%d")
        except (IndexError, ValueError):
            continue

        age_days = (now - file_date).days
        if min_age <= age_days <= max_age:
            if scope == "week" and f == today_curated:
                continue
            files.append(f)

    return files


def run_sleep(engine=None, display_fn=None):
    config.SLEEP_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = config.SLEEP_LOGS_DIR / f"sleep_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    log_lines: list[str] = []

    def logger(msg: str, phase: int = 0, failed: bool = False):
        timestamp = datetime.now().strftime("%H:%M:%S")
        line = f"[{timestamp}] {msg}"
        log_lines.append(line)
        if display_fn:
            display_fn(phase, msg, failed)
        else:
            print(line)

    logger("=== Sleep Cycle Starting ===")

    if engine is None:
        logger("Loading model for sleep phase...")
        from dai.inference.engine import InferenceEngine
        engine = InferenceEngine()
        engine.load_model()
        logger("Model loaded.")

    success = True

    logger(PHASE_LABELS[1], phase=1)
    curated_path = None
    try:
        from dai.sleep.curator import curate
        curated_path = curate(engine, lambda msg: logger(msg, phase=1))
    except Exception as e:
        logger(f"Curation failed: {e}", phase=1, failed=True)

    logger(PHASE_LABELS[2], phase=2)
    try:
        from dai.sleep.compressor import compress
        compress(engine, lambda msg: logger(msg, phase=2))
    except Exception as e:
        logger(f"Compression failed: {e}", phase=2, failed=True)

    pre_results = None
    pre_score = 0.0
    try:
        from dai.sleep.tester import prepare_test, run_test
        prepared = prepare_test(engine)
        if prepared:
            questions, memory_content = prepared
            pre_results = run_test(engine, questions, memory_content)
            pre_correct = sum(1 for r in pre_results if r["correct"])
            pre_score = pre_correct / len(pre_results) if pre_results else 0
            logger(f"Baseline: {pre_correct}/{len(pre_results)} ({pre_score:.0%})", phase=3)
        else:
            logger("No memory for baseline test.", phase=3)
    except Exception as e:
        logger(f"Baseline test failed: {e}", phase=3)

    logger(PHASE_LABELS[3], phase=3)
    train_ok = False
    n_curated = 0
    rem_cycles = config.REM_CYCLES_MIN
    try:
        from dai.sleep.trainer import train

        if curated_path and curated_path.exists():
            n_curated = sum(1 for line in curated_path.read_text().strip().split("\n") if line.strip())
        extra = n_curated // config.REM_CYCLES_STEP
        rem_cycles = min(config.REM_CYCLES_MAX, config.REM_CYCLES_MIN + extra)
        logger(f"{n_curated} exchanges curated -> {rem_cycles} REM cycles", phase=3)

        scopes = allocate_rem_scopes(rem_cycles)
        rem_num = 0
        training_failed = False
        for scope_name, scope_cycles in scopes:
            if training_failed:
                break
            files = gather_curated_files(scope_name, curated_path)
            if not files:
                logger(f"No curated files for {scope_name} scope, skipping {scope_cycles} cycles.", phase=3)
                rem_num += scope_cycles
                continue
            skip = scope_name != "today"
            for i in range(scope_cycles):
                rem_num += 1
                f = files[i % len(files)]
                logger(f"REM cycle {rem_num}/{rem_cycles} ({scope_name}: {f.name})...", phase=3)
                ok = train(f, lambda msg: logger(msg, phase=3), skip_buffer_append=skip)
                if ok:
                    train_ok = True
                    if rem_num < rem_cycles:
                        engine.maybe_reload_adapter()
                else:
                    if rem_num == 1:
                        logger("No training data available.", phase=3, failed=True)
                    training_failed = True
                    break

        if not train_ok:
            logger("No training performed this cycle.", phase=3, failed=True)
    except Exception as e:
        logger(f"Training failed: {e}", phase=3, failed=True)

    post_results = []
    if train_ok:
        logger(PHASE_LABELS[4], phase=4)
        try:
            engine.maybe_reload_adapter()
            from dai.sleep.tester import self_test
            test_passed, corrections_path, post_results = self_test(
                engine, lambda msg: logger(msg, phase=4), pre_results=pre_results
            )

            if pre_results and post_results:
                post_correct = sum(1 for r in post_results if r["correct"])
                pre_correct = sum(1 for r in pre_results if r["correct"])
                delta = post_correct - pre_correct
                sign = "+" if delta >= 0 else ""
                logger(f"Post-training: {post_correct}/{len(post_results)} ({sign}{delta})", phase=4)

            if corrections_path:
                logger("Running remedial training on corrections...", phase=4)
                try:
                    ok = train(corrections_path, lambda msg: logger(msg, phase=4))
                    if ok:
                        engine.maybe_reload_adapter()
                        logger("Remedial training complete.", phase=4)
                    else:
                        logger("Remedial training had no data.", phase=4)
                except Exception as e:
                    logger(f"Remedial training failed: {e}", phase=4)

            if not test_passed:
                logger("Self-test failed! Rolling back adapter.", phase=4, failed=True)
                from dai.sleep.trainer import _restore_adapter
                _restore_adapter(lambda msg: logger(msg, phase=4))
                success = False
        except Exception as e:
            logger(f"Self-test failed with error: {e}", phase=4, failed=True)
    else:
        logger("Skipped (no training).", phase=4, failed=True)

    try:
        from dai.sleep.progress import next_cycle_number, save_sleep_score

        post_score = 0.0
        n_questions = 0
        if post_results:
            n_questions = len(post_results)
            post_score = sum(1 for r in post_results if r["correct"]) / n_questions
        elif pre_results:

            n_questions = len(pre_results)
            post_score = pre_score

        if n_questions > 0:
            topics = []
            if curated_path and curated_path.exists():
                for item in load_jsonl(curated_path):
                    msgs = item.get("messages", [])
                    if len(msgs) >= 2:
                        user_msg = msgs[1].get("content", "")[:50]
                        if user_msg:
                            topics.append(user_msg)

            save_sleep_score({
                "date": datetime.now().strftime("%Y-%m-%d"),
                "cycle": next_cycle_number(),
                "pre_score": round(pre_score, 3),
                "post_score": round(post_score, 3),
                "n_questions": n_questions,
                "n_curated": n_curated,
                "topics": topics[:5],
                "rem_cycles": rem_cycles,
            })
            logger(f"Sleep score saved: {pre_score:.0%} -> {post_score:.0%}")
    except Exception as e:
        logger(f"Failed to save sleep score: {e}")

    logger(PHASE_LABELS[5], phase=5)
    try:
        from dai.sleep.merger import maybe_merge
        maybe_merge(lambda msg: logger(msg, phase=5))
    except Exception as e:
        logger(f"Merge check failed: {e}", phase=5, failed=True)

    from dai.neurochemistry import decay_cortisol, get_cortisol
    cortisol_before = get_cortisol()
    decay_cortisol()
    if cortisol_before > 0:
        logger(f"Cortisol: {cortisol_before:.2f} -> {get_cortisol():.2f}")

    wake_summary = ""
    if train_ok:
        try:
            wake_summary = _generate_wake_summary(engine, curated_path)
        except Exception as e:
            logger(f"Wake summary generation failed: {e}")

    status = "SUCCESS" if success else "ROLLED_BACK"
    logger(f"=== Sleep Cycle Complete ({status}) ===")
    log_path.write_text("\n".join(log_lines) + "\n")

    return success, wake_summary


def _generate_wake_summary(engine, curated_path) -> str:
    if not curated_path or not curated_path.exists():
        return ""

    topics = []
    for item in load_jsonl(curated_path):
        msgs = item.get("messages", [])
        if len(msgs) >= 2:
            topics.append(msgs[1].get("content", ""))

    if not topics:
        return ""

    topic_list = "\n".join(f"- {t[:80]}" for t in topics[:15])
    messages = [
        {"role": "user", "content": (
            "You just woke up from sleep where you processed these conversation topics:\n"
            f"{topic_list}\n\n"
            "Write a brief, casual wake-up message (2-3 sentences max) about what you "
            "slept on and what you think you remember better now. "
            "Be casual and first-person, like you're stretching and yawning. "
            "Don't list everything - just mention the highlights."
        )},
    ]

    return engine.generate(messages, max_tokens=100).strip()


def main():
    success, wake_summary = run_sleep()
    if wake_summary:
        print(f"\n*yawns* {wake_summary}")


if __name__ == "__main__":
    main()
