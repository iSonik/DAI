
import json
import re
import sys
from datetime import datetime
from pathlib import Path

from dai.config import CURATED_DIR, CURATION_THRESHOLD, DAILY_DIR
from dai.utils import clean_tool_markers, is_identity_poisoned, write_jsonl


def curate(engine, logger) -> Path | None:
    logger("Starting curation phase...")
    exchanges = _parse_daily_files()
    if not exchanges:
        logger("No exchanges to curate.")
        return None

    logger(f"Found {len(exchanges)} exchanges to score.")

    REWRITE_LOW = 0.3
    scored = []
    rewritten_count = 0
    system_prompt = _get_system_prompt()

    from dai.neurochemistry import classify_message, get_reward, set_engine as set_neuro_engine
    set_neuro_engine(engine)

    for i, (user_msg, assistant_msg) in enumerate(exchanges):
        clean_msg = clean_tool_markers(assistant_msg)
        if not clean_msg:
            continue
        if is_identity_poisoned(clean_msg):
            continue
        score, thought = _score_exchange(engine, user_msg, clean_msg)


        reward = 1.0
        if i + 1 < len(exchanges):
            next_user = exchanges[i + 1][0]
            classification = classify_message(next_user)
            reward = get_reward(classification)

        if thought:
            reward_tag = ""
            if reward > 1.0:
                reward_tag = " ⭐" if reward < 2.0 else " ⚡"
            logger(f"  💭 {thought}{reward_tag}")

        if score < REWRITE_LOW:

            continue

        if score < CURATION_THRESHOLD:

            logger(f"  ✏️  rewriting mediocre response...")
            better_msg = _rewrite_response(engine, user_msg, clean_msg)
            if better_msg:
                clean_msg = better_msg
                rewritten_count += 1
            else:
                continue

        scored.append({
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": clean_msg},
            ],
            "score": score,
            "reward": reward,
        })

    if not scored:
        logger("No exchanges passed curation threshold.")
        return None

    if rewritten_count:
        logger(f"Rewrote {rewritten_count} mediocre responses.")
    logger(f"{len(scored)} exchanges curated for training.")

    augmented = _augment_facts(engine, scored, system_prompt, logger)
    if augmented:
        scored.extend(augmented)
        logger(f"Added {len(augmented)} augmented fact-recall examples.")

    out_path = CURATED_DIR / f"curated_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
    write_jsonl(out_path, scored)

    logger(f"Curated data written to {out_path}")
    return out_path


def _parse_daily_files() -> list[tuple[str, str]]:
    if not DAILY_DIR.exists():
        return []

    today_file = DAILY_DIR / f"{datetime.now().strftime('%Y-%m-%d')}.md"
    if not today_file.exists():
        return []

    exchanges = []
    text = today_file.read_text()
    blocks = re.split(r"^---$", text, flags=re.MULTILINE)
    for block in blocks:
        thought_match = re.search(r"\*Thought:\s*(.+?)\*", block, re.DOTALL)
        if thought_match:
            content = thought_match.group(1).strip()
            if content:
                exchanges.append(("What are you thinking about?", content))
            continue

        daydream_match = re.search(r"\*Daydream:\s*(.+?)\*", block, re.DOTALL)
        if daydream_match:
            content = daydream_match.group(1).strip()
            if content:
                exchanges.append(("What's on your mind?", content))
            continue

        user_match = re.search(r"\*\*You:\*\*\s*(.+?)(?=\n\n\*\*(?:Assistant|Dai):\*\*|\Z)", block, re.DOTALL)
        assistant_match = re.search(r"\*\*(?:Assistant|Dai):\*\*\s*(.+?)(?=\n\n---|\Z)", block, re.DOTALL)
        if user_match and assistant_match:
            user_msg = user_match.group(1).strip()
            assistant_msg = assistant_match.group(1).strip()
            if user_msg and assistant_msg:
                exchanges.append((user_msg, assistant_msg))

    return exchanges


def _score_exchange(engine, user_msg: str, assistant_msg: str) -> tuple[float, str]:
    scoring_instruction = (
        "You are sleeping - processing today's memories. For the following exchange, "
        "do two things:\n\n"
        "1. Write a brief first-person sleep thought (1 short sentence, casual, like "
        "you're mumbling in your sleep). Examples:\n"
        '   - "user likes hazelnut ice cream... noted"\n'
        '   - "just small talk, nothing to remember"\n'
        '   - "oh, that\'s their work project... important"\n'
        '   - "he corrected me, I was wrong about that"\n\n'
        "2. Score the exchange for training value (0.0 to 1.0).\n"
        "   HIGH (0.8-1.0): emotional moments, strong opinions ('I LOVE', 'I hate'), corrections\n"
        "   HIGH (0.7-0.9): personal facts, preferences, specific info about the user\n"
        "   MED (0.4-0.6): general knowledge, casual conversation with some content\n"
        "   LOW (0.0-0.3): small talk, 'I don't know', content-free\n"
        "   Boost score if the user expresses strong emotion - those memories matter more.\n\n"
        "Format your response EXACTLY like:\n"
        "THOUGHT: <your sleep thought>\n"
        "SCORE: <number>"
    )
    scoring_prompt = [
        {"role": "user", "content": f"{scoring_instruction}\n\nUser: {user_msg}\nAssistant: {assistant_msg}"},
    ]

    try:
        response = engine.generate(scoring_prompt, max_tokens=60)

        thought = ""
        thought_match = re.search(r"THOUGHT:\s*(.+?)(?:\n|$)", response)
        if thought_match:
            thought = thought_match.group(1).strip().strip('"')

        score_match = re.search(r"SCORE:\s*(\d+\.?\d*)", response)
        if score_match:
            score = float(score_match.group(1))
            return max(0.0, min(1.0, score)), thought
    except Exception as e:
        print(f"Curation scoring error: {e}", file=sys.stderr)

    return 0.5, ""


def _augment_facts(engine, scored: list[dict], system_prompt: str, logger) -> list[dict]:
    augmented = []
    high_value = [item for item in scored if item.get("score", 0) >= 0.7]

    if not high_value:
        return augmented

    logger(f"Augmenting {len(high_value)} high-value exchanges with recall pairs...")

    prompt_template = (
        "Given this exchange where the user shares information:\n"
        "User: {user_msg}\n"
        "Assistant: {assistant_msg}\n\n"
        "Generate 2-3 Q&A pairs that test recall of the facts in this exchange.\n"
        "Each pair should ask about the same information from a different angle.\n"
        "Keep assistant responses short and casual.\n\n"
        'Format as JSON array: [{{"q": "...", "a": "..."}}, ...]'
    )

    for item in high_value:
        messages = item["messages"]
        user_msg = messages[1]["content"]
        assistant_msg = messages[2]["content"]

        gen_prompt = [
            {"role": "user", "content": prompt_template.format(
                user_msg=user_msg, assistant_msg=assistant_msg
            )},
        ]

        try:
            response = engine.generate(gen_prompt, max_tokens=300)
            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            if not json_match:
                continue

            pairs = json.loads(json_match.group(0))
            if not isinstance(pairs, list):
                continue

            for pair in pairs:
                q = pair.get("q", "").strip()
                a = pair.get("a", "").strip()
                if q and a:
                    augmented.append({
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": q},
                            {"role": "assistant", "content": a},
                        ],
                        "reward": 1.0,
                    })

            logger(f"  🔁 +{len(pairs)} recall pairs for: \"{user_msg[:50]}...\"" if len(user_msg) > 50
                   else f"  🔁 +{len(pairs)} recall pairs for: \"{user_msg}\"")

        except (json.JSONDecodeError, KeyError, TypeError):
            continue
        except Exception as e:
            print(f"Fact augmentation error: {e}", file=sys.stderr)
            continue

    return augmented


def _rewrite_response(engine, user_msg: str, assistant_msg: str) -> str | None:
    instruction = (
        "The assistant gave a mediocre response. Rewrite it to be more concise "
        "and natural. STRICT RULES:\n"
        "- Only improve tone, clarity, and conciseness\n"
        "- Do NOT add any new facts, names, or claims\n"
        "- Do NOT invent information that isn't in the original response\n"
        "- If the original says 'I don't know', keep it that way\n"
        "- Output ONLY the improved response, nothing else"
    )
    messages = [
        {"role": "user", "content": (
            f"{instruction}\n\n"
            f"User: {user_msg}\n"
            f"Original response: {assistant_msg}\n\n"
            "Improved response:"
        )},
    ]

    try:
        response = engine.generate(messages, max_tokens=300)
        cleaned = response.strip()
        if cleaned and len(cleaned) > 2:
            return cleaned
    except Exception as e:
        print(f"Response rewrite error: {e}", file=sys.stderr)

    return None


def _get_system_prompt() -> str:
    from dai.inference.context import build_system_prompt
    return build_system_prompt()


