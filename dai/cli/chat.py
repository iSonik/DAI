
import re
import sys
import threading
import time
from datetime import datetime

from prompt_toolkit import Application
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.document import Document
from prompt_toolkit.formatted_text import ANSI
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.filters import Condition
from prompt_toolkit.layout.containers import ConditionalContainer, HSplit, VSplit, Window
from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
from prompt_toolkit.layout.margins import ScrollbarMargin
from prompt_toolkit.layout.processors import BeforeInput, Processor, Transformation
from prompt_toolkit.styles import Style
from prompt_toolkit.layout.layout import Layout

from dai.cli.commands import is_command
import dai.config as config
from dai.utils import clean_tool_markers, daily_path as _daily_path, ts as _ts
from dai.config import MEMORY_ROOT
from dai.inference.context import build_system_prompt
from dai.inference.embedder import Embedder
from dai.inference.engine import InferenceEngine
from dai.inference.tools import TOOLS, extract_tool_call, format_tool_result_message, TOOL_CALL_START
from dai.memory.logger import log_exchange
from dai.memory.retriever import set_embedder
from dai.neurochemistry import (
    load_state as load_neuro, set_engine as set_neuro_engine,
    classify_message, bump_adenosine, get_adenosine, should_sleep,
    bump_cortisol, reset_adenosine, update_happiness,
)

CYAN = "\033[36m"
DIM = "\033[2m"
BOLD = "\033[1m"
YELLOW = "\033[33m"
GREEN = "\033[32m"
RED = "\033[31m"
RESET = "\033[0m"

DOG_IDLE = [
    "  ╱╲  ╱╲",
    " ╱ ▔▔▔▔ ╲",
    " ▏ ●  ● ▕",
    " ▏  ▽   ▕",
    " ▏  ω   ▕",
    "  ╲▁▁▁▁╱",
]

DOG_THINKING = [
    "  ╱╲  ╱╲   ?",
    " ╱ ▔▔▔▔ ╲",
    " ▏ ◑  ◐ ▕",
    " ▏  ▽   ▕",
    " ▏  ω   ▕",
    "  ╲▁▁▁▁╱",
]

DOG_FETCHING = [
    "  ╱╲  ╱╲   !",
    " ╱ ▔▔▔▔ ╲",
    " ▏ ◉  ◉ ▕",
    " ▏  ▽   ▕",
    " ▏  ◡   ▕",
    "  ╲▁▁▁▁╱",
]

DOG_SLEEPING = [
    "  ╱╲  ╱╲  z",
    " ╱ ▔▔▔▔ ╲  z",
    " ▏ ─  ─ ▕   z",
    " ▏  ▽   ▕",
    " ▏  ω   ▕",
    "  ╲▁▁▁▁╱",
]

DOG_DAYDREAMING = [
    "  ╱╲  ╱╲   ~",
    " ╱ ▔▔▔▔ ╲  ~",
    " ▏ ◔  ◔ ▕",
    " ▏  ▽   ▕",
    " ▏  ω   ▕",
    "  ╲▁▁▁▁╱",
]

STATUS_LISTENING = "LISTENING"
STATUS_THINKING = "THINKING"
STATUS_FETCHING = "FETCHING"
STATUS_SLEEPING = "SLEEPING"
STATUS_DAYDREAMING = "DAYDREAMING"

_output_lines: list[str] = []
_app: Application | None = None
_output_buffer: Buffer | None = None
_lock = threading.Lock()
_busy = False
_mind_active = False
_status = STATUS_LISTENING
_sleeping = False
_sleep_timer_deadline: float = float("inf")


def _set_status(status: str):
    global _status
    _status = status
    if _app is not None:
        _app.invalidate()


def _refresh_output():
    if _output_buffer is not None:
        full = "\n".join(_output_lines)
        _output_buffer.document = Document(
            text=full,
            cursor_position=len(full),
        )
    if _app is not None:
        _app.invalidate()


def _append_output(text: str):
    _output_lines.append(text)
    if _output_buffer is not None:
        _output_buffer.cursor_position = len(_output_buffer.text)
        prefix = "\n" if _output_buffer.text else ""
        _output_buffer.insert_text(prefix + text)
    if _app is not None:
        _app.invalidate()


def _append_token(token: str):
    if _output_lines:
        _output_lines[-1] += token
    else:
        _output_lines.append(token)
    if _output_buffer is not None:
        _output_buffer.cursor_position = len(_output_buffer.text)
        _output_buffer.insert_text(token)
    if _app is not None:
        _app.invalidate()


def _replace_last_line(text: str):
    if _output_lines:
        _output_lines[-1] = text
    else:
        _output_lines.append(text)
    if _output_buffer is not None:
        buf_text = _output_buffer.text
        last_nl = buf_text.rfind("\n")
        if last_nl == -1:
            new_text = text
        else:
            new_text = buf_text[: last_nl + 1] + text
        _output_buffer.document = Document(
            text=new_text, cursor_position=len(new_text)
        )
    if _app is not None:
        _app.invalidate()


class _ThinkingDots:
    def __init__(self, prefix: str):
        self._prefix = prefix
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1)
        _replace_last_line(self._prefix)

    def _run(self):
        frames = [".  ", ".. ", "..."]
        i = 0
        while not self._stop.is_set():
            _replace_last_line(self._prefix + frames[i % len(frames)])
            i += 1
            self._stop.wait(0.4)




_SLEEP_PHASE_MESSAGES = {
    "Curating memories": "sorting through today's memories...",
    "Compressing old memories": "folding old memories together...",
    "Training (LoRA fine-tune)": "learning from the day...",
    "Self-testing": "checking what stuck...",
    "Checking LoRA merge": "tidying up...",
}

_SLEEP_HIDE_PATTERNS = [
    "Starting curation",
    "Found ",
    "written to ",
    "curated for training",
    "Augment",
    "recall pairs",
    "exchanges curated ->",
    "Curated data",
    "No exchanges to curate",
    "No exchanges passed",
    "No training data",
    "No training performed",
    "Skipped (no training)",
    "=== Sleep Cycle",
    "Loading model",
    "Model loaded",
    "Baseline:",
    "Post-training:",
    "Sleep score saved",
    "No memory for baseline",
    "Cortisol:",
    "Rewrote ",
    "Added ",
    "Checking LoRA merge",
    "No merge needed",
    "Remedial training",
    "Baseline test failed",
]


def _sleep_display(phase, msg, failed=False):
    if "\U0001f4ad" in msg:
        _append_output(f"  {msg.strip()}")
        return

    for trigger, nice_msg in _SLEEP_PHASE_MESSAGES.items():
        if msg == trigger:
            _append_output(f"    z  {nice_msg}")
            return

    if "REM cycle" in msg:
        _append_output(f"    z  {msg.lower()}")
        return

    if "\u270f\ufe0f" in msg:
        return

    if failed:
        _append_output(f"    ...{msg}")
        return

    for pattern in _SLEEP_HIDE_PATTERNS:
        if pattern in msg:
            return

    _append_output(f"    {msg}")


class _MindStyleProcessor(Processor):
    def apply_transformation(self, ti):
        fragments = ti.fragments
        text = "".join(t for _, t in fragments)
        if "*daydreaming..." in text:
            fragments = [("class:daydream", t) for _, t in fragments]
        elif "*thinking..." in text:
            fragments = [("class:thought", t) for _, t in fragments]
        elif text.lstrip().startswith("z  ") or "\U0001f4ad" in text:
            fragments = [("class:sleep", t) for _, t in fragments]
        return Transformation(fragments)


def _get_status_panel_text():

    status = _status
    deadline = _sleep_timer_deadline

    if status == STATUS_THINKING:
        dog = DOG_THINKING
    elif status == STATUS_FETCHING:
        dog = DOG_FETCHING
    elif status == STATUS_SLEEPING:
        dog = DOG_SLEEPING
    elif status == STATUS_DAYDREAMING:
        dog = DOG_DAYDREAMING
    else:
        dog = DOG_IDLE

    now = _ts()

    from dai.config import ADAPTERS_DIR, DAILY_DIR, REPLAY_BUFFER_FILE
    try:
        daily_count = len(list(DAILY_DIR.glob("*.md"))) if DAILY_DIR.exists() else 0
    except Exception:
        daily_count = 0
    adapter = "yes" if (ADAPTERS_DIR / "adapters.safetensors").exists() else "no"
    replay = 0
    try:
        if REPLAY_BUFFER_FILE.exists():
            replay = sum(1 for line in REPLAY_BUFFER_FILE.read_text().strip().split("\n") if line.strip())
    except Exception:
        pass

    if status == STATUS_LISTENING:
        status_color = GREEN
    elif status in (STATUS_THINKING, STATUS_FETCHING):
        status_color = YELLOW
    else:
        status_color = CYAN

    remaining = max(0, deadline - time.time())
    hours = int(remaining // 3600)
    mins = int((remaining % 3600) // 60)
    if status == STATUS_SLEEPING:
        sleep_str = "sleeping..."
    else:
        sleep_str = f"{hours}h {mins:02d}m"

    adenosine = get_adenosine()
    tired_filled = int(adenosine * 10)
    tired_bar = "▓" * tired_filled + "░" * (10 - tired_filled)

    from dai.neurochemistry import get_cortisol, get_happiness
    cortisol = get_cortisol()
    stress_filled = int(cortisol * 10)
    stress_bar = "▓" * stress_filled + "░" * (10 - stress_filled)

    happiness = get_happiness()
    happy_filled = int(happiness * 10)
    happy_bar = "▓" * happy_filled + "░" * (10 - happy_filled)

    W = 20
    def row(content: str, visible_len: int | None = None):
        if visible_len is None:
            visible_len = len(content)
        pad = max(0, W - visible_len)
        return f"{CYAN}│{RESET} {content}{' ' * pad}{CYAN}│{RESET}"

    lines = []
    lines.append(f"{BOLD}{CYAN}┌{'─' * (W + 2)}┐{RESET}")
    lines.append(row(f"{BOLD}{CYAN}DAI-OS{RESET}", 6))
    lines.append(row(""))
    for dl in dog:
        lines.append(row(f"{CYAN}{dl}{RESET}", len(dl)))
    lines.append(row(""))
    lines.append(row(f"{DIM}STATUS:{RESET} {status_color}{BOLD}{status}{RESET}", 8 + len(status)))
    lines.append(row(f"{DIM}TIME:{RESET}   {now}", 13))
    lines.append(row(""))
    lines.append(row(f"{DIM}── MEMORY ──{RESET}", 12))
    lines.append(row(f"{DIM}Days:{RESET}    {daily_count}", 9 + len(str(daily_count))))
    lines.append(row(f"{DIM}Replay:{RESET}  {replay}", 9 + len(str(replay))))
    lines.append(row(f"{DIM}Adapter:{RESET} {adapter}", 10 + len(adapter)))
    lines.append(row(""))
    lines.append(row(f"{DIM}Sleep in:{RESET} {sleep_str}", 10 + len(sleep_str)))
    lines.append(row(f"{DIM}Tired:{RESET}   {tired_bar}", 17))
    lines.append(row(f"{DIM}Stress:{RESET}  {stress_bar}", 17))
    lines.append(row(f"{DIM}Mood:{RESET}    {happy_bar}", 17))
    lines.append(row(""))
    lines.append(f"{BOLD}{CYAN}└{'─' * (W + 2)}┘{RESET}")

    return ANSI("\n".join(lines))


BANNER = (
    "  ___   _   ___    ___  ___\n"
    " |   \\ /_\\ |_ _|__/ _ \\/ __|\n"
    " | |) / _ \\ | |___| (_) \\__ \\\n"
    " |___/_/ \\_\\___|   \\___/|___/\n"
    "\n"
    " Sleeping AI with human-like learning\n"
    " Type /help for commands, Ctrl+C to exit\n"
)


def _build_model_messages(messages: list[dict], system_prompt: str) -> list[dict]:
    if not messages:
        return []
    return [{"role": "system", "content": system_prompt}] + messages


def _generate_with_tools(engine: InferenceEngine, messages: list[dict], system_prompt: str) -> str:
    max_tool_rounds = 2
    raw_response = ""

    for _round in range(max_tool_rounds):
        _set_status(STATUS_THINKING)

        model_messages = _build_model_messages(messages, system_prompt)


        line_prefix = f"[{_ts()}] DAI: "
        _append_output(line_prefix)
        dots = _ThinkingDots(line_prefix)
        dots.start()
        full_tokens = []
        display_buffer = ""
        tool_detected = False
        first_token = True

        for token in engine.generate_stream(model_messages, tools=TOOLS):
            if first_token:
                dots.stop()
                first_token = False
            full_tokens.append(token)

            if tool_detected:
                continue

            display_buffer += token

            if TOOL_CALL_START in display_buffer:
                before = display_buffer[:display_buffer.index(TOOL_CALL_START)]
                if before:
                    _append_token(before)
                display_buffer = ""
                tool_detected = True
                continue

            flush_up_to = len(display_buffer)
            for prefix_len in range(1, len(TOOL_CALL_START) + 1):
                if display_buffer.endswith(TOOL_CALL_START[:prefix_len]):
                    flush_up_to = len(display_buffer) - prefix_len
                    break

            if flush_up_to > 0:
                visible = display_buffer[:flush_up_to]
                _append_token(visible)
                display_buffer = display_buffer[flush_up_to:]

        if first_token:
            dots.stop()
        raw_response = "".join(full_tokens)
        if display_buffer and not tool_detected:
            _append_token(display_buffer)

        tool_call = extract_tool_call(raw_response)
        if tool_call is None:
            _append_output("")
            _set_status(STATUS_LISTENING)
            return raw_response

        tool_name, tool_args = tool_call
        _set_status(STATUS_FETCHING)
        if tool_name == "check_feelings":
            _append_output(f"[{_ts()}]   *checking how I feel...*")
        else:
            _append_output(f"[{_ts()}]   *sniffing through memories...*")

        from dai.inference.tools import execute_tool
        result = execute_tool(tool_name, tool_args)
        if tool_name == "check_feelings":
            _append_output(f"[{_ts()}]   *{result}*")
        else:
            lines = result.strip().split("\n")
            _append_output(f"[{_ts()}]   *found {len(lines)} lines of memories*")
        _append_output("")

        messages.append({"role": "assistant", "content": raw_response})
        messages.append(format_tool_result_message(tool_name, result))

    _append_output("")
    _set_status(STATUS_LISTENING)
    return raw_response


def _run_in_background(fn):
    global _busy

    def wrapper():
        global _busy
        try:
            fn()
        except Exception as e:
            _append_output(f"[{_ts()}] ERROR: {e}")
        finally:
            with _lock:
                _busy = False
            _set_status(STATUS_LISTENING)

    with _lock:
        _busy = True
    if _app is not None:
        _app.invalidate()
    t = threading.Thread(target=wrapper, daemon=True)
    t.start()


def _run_mind_task(fn):
    global _mind_active

    def wrapper():
        global _mind_active
        try:
            fn()
        except Exception as e:
            print(f"Mind task error: {e}", file=sys.stderr)
        finally:
            with _lock:
                _mind_active = False
            _set_status(STATUS_LISTENING)

    with _lock:
        _mind_active = True
    if _app is not None:
        _app.invalidate()
    t = threading.Thread(target=wrapper, daemon=True)
    t.start()


def _reset_sleep_timer():
    global _sleep_timer_deadline
    now = datetime.now()
    target = now.replace(hour=config.SLEEP_HOUR, minute=0, second=0, microsecond=0)
    if target <= now:
        from datetime import timedelta
        target += timedelta(days=1)
    with _lock:
        _sleep_timer_deadline = target.timestamp()


def run_chat():
    global _app, _output_buffer

    print("  Waking up...")
    engine = InferenceEngine()
    engine.load_model()
    set_neuro_engine(engine)
    load_neuro()
    print("  Loading embedding model...")
    embedder = Embedder()
    embedder.load_model()
    set_embedder(embedder)
    print("  Ready.\n")

    messages: list[dict] = []
    _reset_sleep_timer()

    history_file = MEMORY_ROOT / ".chat_history"
    history_file.parent.mkdir(parents=True, exist_ok=True)
    history = FileHistory(str(history_file))

    _output_buffer = Buffer()
    _output_lines.clear()
    _append_output(BANNER)
    _append_output(f"[{_ts()}] Booted. Type /help for commands.\n")

    input_buffer = Buffer(
        history=history,
        multiline=False,
        accept_handler=None,
    )

    kb = KeyBindings()

    @kb.add("enter")
    def _on_enter(event):
        if _busy:
            return

        text = input_buffer.text.strip()
        input_buffer.reset()

        if not text:
            return

        _append_output(f"[{_ts()}] > {text}")
        _append_output("")

        if is_command(text):
            def do_command():
                _handle_command_tui(text, engine, messages)
            _run_in_background(do_command)
            return

        def do_generate():
            while _mind_active:
                time.sleep(0.1)
            engine.maybe_reload_adapter()
            messages.append({"role": "user", "content": text})
            assistant_text = _generate_with_tools(engine, messages, build_system_prompt())
            messages.append({"role": "assistant", "content": assistant_text})
            clean_text = clean_tool_markers(assistant_text)
            log_exchange(text, clean_text)

            classification = classify_message(text)
            sentiment = classification.get("sentiment", "neutral")
            if sentiment in ("correction", "negative"):
                bump_cortisol()
            bump_adenosine(classification)
            update_happiness(classification)

        _run_in_background(do_generate)

    @kb.add("c-c")
    def _on_ctrl_c(event):
        event.app.exit()

    @kb.add("c-d")
    def _on_ctrl_d(event):
        event.app.exit()

    @kb.add("pageup")
    def _page_up(event):
        if _output_buffer is not None:
            row = _output_buffer.document.cursor_position_row
            new_row = max(0, row - 20)
            _output_buffer.cursor_position = (
                _output_buffer.document.translate_row_col_to_index(new_row, 0)
            )

    @kb.add("pagedown")
    def _page_down(event):
        if _output_buffer is not None:
            row = _output_buffer.document.cursor_position_row
            total = len(_output_buffer.document.lines)
            new_row = min(total - 1, row + 20)
            _output_buffer.cursor_position = (
                _output_buffer.document.translate_row_col_to_index(new_row, 0)
            )

    @kb.add("s-up")
    def _scroll_up(event):
        if _output_buffer is not None:
            row = _output_buffer.document.cursor_position_row
            new_row = max(0, row - 3)
            _output_buffer.cursor_position = (
                _output_buffer.document.translate_row_col_to_index(new_row, 0)
            )

    @kb.add("s-down")
    def _scroll_down(event):
        if _output_buffer is not None:
            row = _output_buffer.document.cursor_position_row
            total = len(_output_buffer.document.lines)
            new_row = min(total - 1, row + 3)
            _output_buffer.cursor_position = (
                _output_buffer.document.translate_row_col_to_index(new_row, 0)
            )

    def _get_statusbar():
        if _busy:
            return ANSI(
                f"{BOLD}\033[43m\033[30m DAI-OS \033[0m"
                f" {YELLOW}Working...{RESET}"
            )
        return ANSI(
            f"{BOLD}\033[44m\033[37m DAI-OS \033[0m"
            f" {CYAN}Enter to send | Scroll ↑↓ | Shift+click to select | Ctrl+C to exit{RESET}"
        )

    output_window = Window(
        content=BufferControl(
            buffer=_output_buffer,
            focusable=False,
            input_processors=[_MindStyleProcessor()],
        ),
        wrap_lines=True,
    )

    divider = Window(
        content=FormattedTextControl(_get_statusbar),
        height=1,
    )

    is_idle = Condition(lambda: not _busy)

    input_buf_window = Window(
        content=BufferControl(
            buffer=input_buffer,
            input_processors=[BeforeInput([("class:prompt", "> ")])],
        ),
        height=1,
        wrap_lines=True,
    )

    input_top_border = Window(
        content=FormattedTextControl(
            lambda: ANSI(f"{DIM}{'─' * 120}{RESET}")
        ),
        height=1,
    )

    input_window = HSplit([
        input_top_border,
        ConditionalContainer(
            input_buf_window,
            filter=is_idle,
        ),
        ConditionalContainer(
            Window(
                content=FormattedTextControl(
                    lambda: ANSI(f"{DIM}  {'zzz... Dai is sleeping.' if _status == 'SLEEPING' else '...' if _status in ('THINKING', 'DAYDREAMING') else 'Working...'} Input disabled.{RESET}")
                ),
                height=1,
            ),
            filter=~is_idle,
        ),
    ])

    status_panel = Window(
        content=FormattedTextControl(_get_status_panel_text),
        width=24,
        wrap_lines=False,
    )

    separator = Window(width=1, char="│")

    chat_area = HSplit([
        output_window,
        input_window,
        divider,
    ])

    layout = Layout(
        VSplit([
            chat_area,
            separator,
            status_panel,
        ]),
        focused_element=input_buf_window,
    )

    style = Style.from_dict({
        "prompt": "ansicyan bold",
        "daydream": "italic fg:#777777",
        "thought": "italic fg:#999999",
        "sleep": "italic fg:#888888",
    })

    _app = Application(
        layout=layout,
        key_bindings=kb,
        style=style,
        full_screen=True,
        mouse_support=True,
    )

    def _load_scope_text(scope: str) -> str | None:
        if scope == "today":
            today = _daily_path()
            if today.exists():
                return today.read_text()
            return None
        elif scope == "week":
            from datetime import timedelta
            texts = []
            today_dt = datetime.now().date()
            for i in range(1, 8):
                d = today_dt - timedelta(days=i)
                p = config.DAILY_DIR / f"{d.isoformat()}.md"
                if p.exists():
                    texts.append(p.read_text())
            if not texts:
                return None
            combined = "\n\n".join(texts)
            return combined[-3000:]
        else:
            files = []
            for d in [config.WEEKLY_DIR, config.MONTHLY_DIR]:
                if d.exists():
                    files.extend(sorted(d.glob("*.md"), reverse=True))
            if not files:
                return None
            texts = []
            total = 0
            for f in files[:3]:
                t = f.read_text()
                texts.append(t)
                total += len(t)
                if total >= 3000:
                    break
            combined = "\n\n".join(texts)
            return combined[-3000:]

    def _do_ruminate():
        _set_status(STATUS_THINKING)
        from dai.mind import pick_mind_scope
        from dai.mind.ruminate import ruminate
        from dai.neurochemistry import get_cortisol
        scope = pick_mind_scope()
        text = _load_scope_text(scope)
        if not text:
            text = _load_scope_text("today")
            scope = "today"
        if not text:
            return
        thought = ruminate(engine, text, cortisol=get_cortisol(), scope=scope)
        if thought:
            from dai.memory.logger import log_thought
            log_thought(thought)
            _append_output(f"[{_ts()}]   *thinking... {thought}*")
            _append_output("")

    def _do_daydream():
        _set_status(STATUS_DAYDREAMING)
        from dai.mind import pick_mind_scope
        from dai.mind.daydream import daydream
        from dai.memory.retriever import get_random_chunks
        scope = pick_mind_scope()
        chunks = get_random_chunks(2, scope=scope)
        if len(chunks) < 2:
            chunks = get_random_chunks(2)
        if len(chunks) < 2:
            return
        thought = daydream(engine, chunks)
        if thought:
            from dai.memory.logger import log_daydream
            log_daydream(thought)
            _append_output(f"[{_ts()}]   *daydreaming... {thought}*")
            _append_output("")

    def _mind_watcher():
        global _sleeping
        last_daydream = time.time()
        last_rumination = time.time()

        while _app is not None:
            time.sleep(1)
            if _app is not None:
                _app.invalidate()
            with _lock:
                if _busy or _sleeping or _mind_active:
                    continue

            now = time.time()
            adenosine = get_adenosine()

            with _lock:
                timer_expired = now >= _sleep_timer_deadline
            if timer_expired or should_sleep():
                with _lock:
                    _sleeping = True
                adenosine_full = should_sleep()

                def do_auto_sleep():
                    global _sleeping
                    reason = "tired" if adenosine_full else "timer"
                    _append_output(f"[{_ts()}] Dai is falling asleep... ({reason})")
                    _append_output("")
                    _set_status(STATUS_SLEEPING)
                    from dai.sleep.runner import run_sleep

                    try:
                        success, wake_summary = run_sleep(engine=engine, display_fn=_sleep_display)
                        if success:
                            _append_output(f"[{_ts()}] Sleep complete. Waking up...")
                        else:
                            _append_output(f"[{_ts()}] Sleep complete (adapter rolled back). Waking up...")
                        if wake_summary:
                            _append_output(f"[{_ts()}] DAI: *yawns* {wake_summary}")
                    finally:
                        reset_adenosine()
                        _reset_sleep_timer()
                        with _lock:
                            _sleeping = False
                    _append_output(f"[{_ts()}] Awake. Timer reset.")
                    _append_output("")

                _run_in_background(do_auto_sleep)
                continue

            if (now - last_daydream) > config.DAYDREAM_INTERVAL_SECS:
                last_daydream = now
                _run_mind_task(_do_daydream)
                continue

            if (now - last_rumination) > config.RUMINATE_INTERVAL_SECS:
                last_rumination = now
                _run_mind_task(_do_ruminate)

    watcher = threading.Thread(target=_mind_watcher, daemon=True)
    watcher.start()

    _app.run()
    _app = None


def _handle_command_tui(text: str, engine, messages):
    parts = text.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1] if len(parts) > 1 else ""

    if cmd == "/help":
        _append_output(
            "  Commands:\n"
            "  /help       - Show this help\n"
            "  /identity   - View or edit identity.md\n"
            "  /status     - Show memory & adapter status\n"
            "  /sleep      - Run sleep cycle manually\n"
            "  /progress   - Show learning progress over time\n"
            "  /forget     - Delete today's memory file\n"
            "  /clear      - Clear conversation context\n"
            "  /die        - Full reset (wipe all memory, adapters, training data)"
        )
    elif cmd == "/identity":
        from dai.memory.identity import read_identity, write_identity
        if arg:
            current = read_identity()
            updated = current.rstrip() + f"\n- {arg}\n"
            write_identity(updated)
            _append_output(f"  Added to identity: {arg}")
        else:
            _append_output(f"  Identity:\n{read_identity()}")
    elif cmd == "/status":
        from dai.config import ADAPTERS_DIR, DAILY_DIR, REPLAY_BUFFER_FILE
        daily_count = len(list(DAILY_DIR.glob("*.md"))) if DAILY_DIR.exists() else 0
        adapter = "yes" if (ADAPTERS_DIR / "adapters.safetensors").exists() else "no"
        replay = 0
        if REPLAY_BUFFER_FILE.exists():
            replay = sum(1 for line in REPLAY_BUFFER_FILE.read_text().strip().split("\n") if line.strip())
        _append_output(
            f"  STATUS: LISTENING\n"
            f"  Days logged: {daily_count}\n"
            f"  Replay buffer: {replay}\n"
            f"  Adapter loaded: {adapter}"
        )
    elif cmd == "/progress":
        from dai.sleep.progress import format_progress
        _append_output(f"  {format_progress()}")
    elif cmd == "/sleep":
        _set_status(STATUS_SLEEPING)
        _append_output(f"[{_ts()}] Dai is falling asleep...")
        _append_output("")
        from dai.sleep.runner import run_sleep

        success, wake_summary = run_sleep(engine=engine, display_fn=_sleep_display)
        if success:
            _append_output(f"[{_ts()}] Sleep cycle complete.")
        else:
            _append_output(f"[{_ts()}] Sleep cycle complete (adapter rolled back).")
        if wake_summary:
            _append_output(f"[{_ts()}] DAI: *yawns* {wake_summary}")
        reset_adenosine()
    elif cmd == "/forget":
        from dai.config import DAILY_DIR
        today_file = DAILY_DIR / f"{datetime.now().strftime('%Y-%m-%d')}.md"
        if today_file.exists():
            today_file.unlink()
            _append_output("  Today's memory deleted.")
        else:
            _append_output("  No memory file for today.")
    elif cmd == "/die":
        if arg.strip().lower() == "confirm":
            _append_output("  Killing Dai... deleting all memories, adapters, and training data.")
            import shutil
            from dai.config import (
                ADAPTERS_DIR, ADAPTERS_BACKUP_DIR, DAILY_DIR, WEEKLY_DIR,
                MONTHLY_DIR, CURATED_DIR, REPLAY_BUFFER_FILE, SLEEP_LOGS_DIR,
                IDENTITY_FILE, NEURO_STATE_FILE,
            )
            for d in [ADAPTERS_DIR, ADAPTERS_BACKUP_DIR, DAILY_DIR, WEEKLY_DIR,
                      MONTHLY_DIR, CURATED_DIR, SLEEP_LOGS_DIR]:
                if d.exists():
                    shutil.rmtree(d)
                    d.mkdir(parents=True, exist_ok=True)
            for f in [REPLAY_BUFFER_FILE, IDENTITY_FILE, NEURO_STATE_FILE]:
                if f.exists():
                    f.unlink()
            if messages is not None:
                messages.clear()
            _append_output("  Dai is dead. Restart to begin fresh.")
        else:
            _append_output("  This will wipe ALL memories, adapters, and training data.")
            _append_output("  Type /die confirm to proceed.")
    elif cmd == "/clear":
        if messages is not None:
            messages.clear()
            _append_output("  Conversation cleared.")
    else:
        _append_output(f"  Unknown command: {cmd}. Type /help for commands.")
    _append_output("")
