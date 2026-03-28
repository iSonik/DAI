
import random
from datetime import datetime

import dai.config as config
from dai.utils import is_identity_poisoned, load_jsonl, write_jsonl


def append_to_buffer(examples: list[dict]):
    existing = load_buffer()

    clean = []
    for ex in examples:
        if _is_example_poisoned(ex):
            continue
        if "times_sampled" not in ex:
            ex["times_sampled"] = 0
        if "added" not in ex:
            ex["added"] = datetime.now().strftime("%Y-%m-%d")
        clean.append(ex)

    existing.extend(clean)

    if len(existing) > config.REPLAY_MAX_SIZE:
        existing = existing[-config.REPLAY_MAX_SIZE:]

    write_jsonl(config.REPLAY_BUFFER_FILE, existing)


def load_buffer() -> list[dict]:
    return load_jsonl(config.REPLAY_BUFFER_FILE)


def sample_replay(n: int) -> list[dict]:
    buf = load_buffer()
    if not buf:
        return []

    from dai.neurochemistry import get_cortisol_boost
    cortisol_boost = get_cortisol_boost()

    weights = [
        ex.get("reward", 1.0) * cortisol_boost / (1.0 + ex.get("times_sampled", 0))
        for ex in buf
    ]

    k = min(n, len(buf))
    selected_indices = _weighted_sample_indices(buf, weights, k)

    for idx in selected_indices:
        buf[idx]["times_sampled"] = buf[idx].get("times_sampled", 0) + 1

    write_jsonl(config.REPLAY_BUFFER_FILE, buf)

    return [buf[i] for i in selected_indices]


def _weighted_sample_indices(items: list, weights: list[float], k: int) -> list[int]:
    indices = list(range(len(items)))
    selected = []
    remaining_weights = list(weights)

    for _ in range(k):
        if not indices:
            break
        total = sum(remaining_weights[i] for i in indices)
        if total <= 0:
            break
        r = random.random() * total
        cumulative = 0
        for idx in indices:
            cumulative += remaining_weights[idx]
            if cumulative >= r:
                selected.append(idx)
                indices.remove(idx)
                break

    return selected


def _is_example_poisoned(example: dict) -> bool:
    for msg in example.get("messages", []):
        if msg.get("role") == "assistant" and is_identity_poisoned(msg.get("content", "")):
            return True
    return False
