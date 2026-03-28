
import re

import dai.config as config

DAYDREAM_PROMPT = (
    "You are an AI's inner monologue. This is a private daydream - NOT a response to anyone. "
    "NEVER address the user. NEVER say 'you' or use their name. NEVER be helpful or apologize. "
    "NEVER describe yourself as an AI or talk about your own architecture. "
    "Two memories surfaced. Let your mind drift between them. What connects them? "
    "Write like stream of consciousness. Example: "
    "'Cooking and debugging feel the same somehow. Follow the steps, then something breaks, "
    "then you improvise. Maybe that's why he likes both.' "
    "2-5 sentences max."
)


def _clean_chunk(chunk: str) -> str:
    text = re.sub(r"###.*\n", "", chunk)
    text = re.sub(r"\*\*(You|Assistant):\*\*\s*", "", text)
    text = re.sub(r"\*(Thought|Daydream):\s*", "", text)
    text = text.replace("*", "").strip()
    return text


def daydream(engine, chunks: list[str]) -> str | None:
    if len(chunks) < 2:
        return None
    c0 = _clean_chunk(chunks[0])
    c1 = _clean_chunk(chunks[1])
    if not c0 or not c1:
        return None
    messages = [
        {"role": "system", "content": DAYDREAM_PROMPT},
        {"role": "user", "content": f"Memory 1: {c0}\n\nMemory 2: {c1}"},
    ]
    result = engine.generate(
        messages, max_tokens=config.DAYDREAM_MAX_TOKENS,
        temperature=config.DAYDREAM_TEMPERATURE,
    ).strip()
    return result or None
