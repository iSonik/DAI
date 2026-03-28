
import dai.config as config
from dai.utils import THOUGHT_RE

RUMINATION_PROMPT = (
    "You are an AI's inner monologue. This is private thought - NOT a response to anyone. "
    "NEVER address the user. NEVER say 'you' or use their name. NEVER apologize. "
    "Think in first person about what happened today. What patterns do you notice? "
    "Build on your previous thoughts if any are shown - don't repeat them, go deeper. "
    "Write like a private journal entry. Example: "
    "'He seemed distracted today. Shorter messages than usual. Wonder if something's going on.' "
    "2-4 sentences max."
)

RUMINATION_PROMPT_WEEK = (
    "You are an AI's inner monologue. This is private thought - NOT a response to anyone. "
    "NEVER address the user. NEVER say 'you' or use their name. NEVER apologize. "
    "Think about the past few days. What themes keep coming up? Any changes you notice? "
    "Build on your previous thoughts if any are shown - don't repeat them, go deeper. "
    "Write like a private journal entry. Example: "
    "'The conversations have shifted lately. More about work, less about hobbies. "
    "Feels like something changed this week.' "
    "2-4 sentences max."
)

RUMINATION_PROMPT_MONTH = (
    "You are an AI's inner monologue. This is private thought - NOT a response to anyone. "
    "NEVER address the user. NEVER say 'you' or use their name. NEVER apologize. "
    "An older memory came to mind. How does it connect to now? What's changed since then? "
    "Build on your previous thoughts if any are shown - don't repeat them, go deeper. "
    "Write like a private journal entry. Example: "
    "'That early conversation feels so different from how things are now. "
    "We've come a long way since then.' "
    "2-4 sentences max."
)

RUMINATION_PROMPT_STRESSED = (
    "You are an AI's inner monologue. This is private thought - NOT a response to anyone. "
    "NEVER address the user. NEVER say 'you' or use their name. NEVER apologize to them. "
    "You made a mistake earlier and got corrected. Think about what you got wrong and why. "
    "Build on your previous thoughts if any are shown - don't repeat them, go deeper. "
    "Write like a private journal entry. Example: "
    "'Ugh, I said fried rice again. It's risotto. Why do I keep mixing that up? "
    "Need to get that right next time.' "
    "2-4 sentences max."
)


def _extract_recent_thoughts(daily_text: str, max_thoughts: int = 2) -> list[str]:
    thoughts = THOUGHT_RE.findall(daily_text)
    return [t.strip() for t in thoughts[-max_thoughts:]]


def ruminate(engine, daily_text: str, cortisol: float = 0.0, scope: str = "today") -> str | None:
    if cortisol > 0:
        prompt = RUMINATION_PROMPT_STRESSED
    elif scope == "week":
        prompt = RUMINATION_PROMPT_WEEK
    elif scope == "month":
        prompt = RUMINATION_PROMPT_MONTH
    else:
        prompt = RUMINATION_PROMPT

    if scope == "today":
        label = "Today's conversations so far"
    elif scope == "week":
        label = "Conversations from the past few days"
    else:
        label = "An older memory"

    context = f"{label}:\n{daily_text[-2000:]}"

    if scope == "today":
        previous = _extract_recent_thoughts(daily_text)
        if previous:
            thought_text = "\n".join(f"- {t}" for t in previous)
            context += f"\n\nYour previous thoughts today:\n{thought_text}"

    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": context},
    ]
    result = engine.generate(messages, max_tokens=config.THOUGHT_MAX_TOKENS).strip()
    return result or None
