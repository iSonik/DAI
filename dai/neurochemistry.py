
import json
import sys
import threading

import dai.config as config

_engine = None
_lock = threading.Lock()


def set_engine(engine):
    global _engine
    _engine = engine


_state = {
    "cortisol": 0.0,
    "adenosine": 0.0,
    "happiness": 0.5,
}


def load_state():
    global _state
    with _lock:
        if config.NEURO_STATE_FILE.exists():
            try:
                _state = json.loads(config.NEURO_STATE_FILE.read_text())
            except (json.JSONDecodeError, KeyError) as e:
                print(f"Corrupted neurochemistry state, using defaults: {e}", file=sys.stderr)


def save_state():
    with _lock:
        config.NEURO_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        config.NEURO_STATE_FILE.write_text(json.dumps(_state, indent=2) + "\n")


def classify_message(user_msg: str) -> dict:
    if not user_msg.strip():
        return {"sentiment": "neutral", "is_fluff": True}

    if _engine is None:
        return _classify_fallback(user_msg)

    messages = [
        {"role": "user", "content": (
            "Classify this user message in a conversation with an AI assistant. "
            "Respond with EXACTLY one line in this format: SENTIMENT TYPE\n\n"
            "Types:\n"
            "- POSITIVE (user is happy, approving, grateful)\n"
            "- NEGATIVE (user is frustrated, angry, disappointed)\n"
            "- CORRECTION (user is correcting a mistake the assistant made)\n"
            "- NEUTRAL (normal question or statement)\n"
            "- FLUFF (small talk: hi, thanks, ok, bye)\n\n"
            f"Message: {user_msg}"
        )},
    ]

    try:
        response = _engine.generate(messages, max_tokens=10)
        upper = response.strip().upper()

        if "CORRECTION" in upper:
            return {"sentiment": "correction", "is_fluff": False}
        elif "NEGATIVE" in upper:
            return {"sentiment": "negative", "is_fluff": False}
        elif "POSITIVE" in upper:
            return {"sentiment": "positive", "is_fluff": False}
        elif "FLUFF" in upper:
            return {"sentiment": "neutral", "is_fluff": True}
        else:
            return {"sentiment": "neutral", "is_fluff": False}
    except Exception:
        return _classify_fallback(user_msg)


def _classify_fallback(user_msg: str) -> dict:
    stripped = user_msg.strip().lower()
    if len(stripped) < 10:
        fluff = {"hi", "hello", "hey", "ok", "okay", "thanks", "thank you", "bye", "cool", "nice"}
        if stripped in fluff:
            return {"sentiment": "neutral", "is_fluff": True}
    return {"sentiment": "neutral", "is_fluff": False}


def _get_clamped(key: str, default: float = 0.0) -> float:
    return max(0.0, min(1.0, _state.get(key, default)))


def get_adenosine() -> float:
    return _get_clamped("adenosine")


def bump_adenosine(classification: dict):
    sentiment = classification.get("sentiment", "neutral")
    is_fluff = classification.get("is_fluff", False)

    if is_fluff:
        amount = config.ADENOSINE_PER_FLUFF
    elif sentiment in ("correction", "negative"):
        amount = config.ADENOSINE_PER_CORRECTION
    else:
        amount = config.ADENOSINE_PER_EXCHANGE

    _state["adenosine"] = min(1.0, get_adenosine() + amount)
    save_state()


def reset_adenosine():
    _state["adenosine"] = 0.0
    save_state()


def should_sleep() -> bool:
    return get_adenosine() >= config.ADENOSINE_THRESHOLD


def get_cortisol() -> float:
    return _get_clamped("cortisol")


def bump_cortisol():
    _state["cortisol"] = min(1.0, get_cortisol() + config.CORTISOL_PER_CORRECTION)
    save_state()


def decay_cortisol():
    _state["cortisol"] = max(0.0, get_cortisol() - config.CORTISOL_DECAY_PER_SLEEP)
    save_state()


def get_cortisol_boost() -> float:
    return 1.0 + get_cortisol() * config.CORTISOL_MAX_BOOST


def get_reward(classification: dict) -> float:
    sentiment = classification.get("sentiment", "neutral")

    if sentiment == "correction":
        return config.DOPAMINE_REWARD_CORRECTION
    elif sentiment == "positive":
        return config.DOPAMINE_REWARD_APPROVAL
    elif sentiment == "negative":
        return config.DOPAMINE_REWARD_CORRECTION
    else:
        return config.DOPAMINE_REWARD_NEUTRAL


def get_happiness() -> float:
    return _get_clamped("happiness", 0.5)


def update_happiness(classification: dict):
    sentiment = classification.get("sentiment", "neutral")
    h = _state.get("happiness", 0.5)

    if sentiment == "positive":
        h = min(1.0, h + 0.05)
    elif sentiment in ("correction", "negative"):
        h = max(0.0, h - 0.08)
    else:
        h += (0.5 - h) * 0.02

    _state["happiness"] = h
    save_state()
