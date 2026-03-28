
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from dai.config import (
    ADAPTERS_BACKUP_DIR,
    ADAPTERS_DIR,
    GRAD_CHECKPOINT,
    LORA_LAYERS,
    LORA_RANK,
    REPLAY_MIX_RATIO,
    TRAIN_BATCH_SIZE,
    TRAIN_ITERS,
    TRAIN_LR,
    TRAIN_MEMORY_FRACTION,
)
from dai.replay.buffer import append_to_buffer, sample_replay
from dai.utils import load_jsonl, model_path as resolve_model_path


def train(curated_path: Path | None, logger, *, skip_buffer_append: bool = False) -> bool:
    logger("Starting training phase...")

    train_data = _prepare_training_data(curated_path, logger)
    if not train_data:
        logger("No training data available. Skipping training.")
        return False

    logger(f"Training on {len(train_data)} examples.")

    tmpdir = _write_train_dir(train_data)
    _backup_adapter(logger)

    model_path = resolve_model_path()
    ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)
    wrapper = _write_memory_limited_wrapper(tmpdir)

    lora_args = [
        "--model", model_path,
        "--train",
        "--data", str(tmpdir),
        "--adapter-path", str(ADAPTERS_DIR),
        "--config", str(tmpdir / "lora_config.yaml"),
        "--num-layers", str(LORA_LAYERS),
        "--learning-rate", str(TRAIN_LR),
        "--iters", str(TRAIN_ITERS),
        "--batch-size", str(TRAIN_BATCH_SIZE),
    ]

    if GRAD_CHECKPOINT:
        lora_args.append("--grad-checkpoint")

    cmd = [sys.executable, str(wrapper)] + lora_args

    logger(f"Training with {int(TRAIN_MEMORY_FRACTION * 100)}% GPU memory limit")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=3600,
        )

        if result.returncode != 0:
            logger(f"Training failed (exit {result.returncode}):\n{result.stderr}")
            _restore_adapter(logger)
            return False

        logger("Training completed successfully.")
        logger(result.stdout[-500:] if len(result.stdout) > 500 else result.stdout)

        if curated_path and not skip_buffer_append:
            curated_examples = load_jsonl(curated_path)
            append_to_buffer(curated_examples)
            logger(f"Added {len(curated_examples)} examples to replay buffer.")

        return True

    except subprocess.TimeoutExpired:
        logger("Training timed out (>1 hour).")
        _restore_adapter(logger)
        return False
    except Exception as e:
        logger(f"Training error: {e}")
        _restore_adapter(logger)
        return False
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _prepare_training_data(curated_path: Path | None, logger) -> list[dict]:
    curated = []
    if curated_path and curated_path.exists():
        curated = load_jsonl(curated_path)

    total = len(curated)
    if total == 0:
        replay = sample_replay(TRAIN_ITERS)
        return replay

    n_replay = int(total * REPLAY_MIX_RATIO / (1 - REPLAY_MIX_RATIO))
    replay = sample_replay(n_replay)

    anchors = _make_tool_anchors(curated)
    if anchors:
        logger(f"Added {len(anchors)} tool-calling anchor examples.")

    logger(f"Mixing {len(curated)} curated + {len(replay)} replay + {len(anchors)} anchors.")
    return curated + replay + anchors




def _write_train_dir(data: list[dict]) -> Path:
    tmpdir = Path(tempfile.mkdtemp(prefix="dai_train_"))
    train_file = tmpdir / "train.jsonl"
    with open(train_file, "w") as f:
        for item in data:
            row = {"messages": item.get("messages", [])} if "messages" in item else item
            line = json.dumps(row) + "\n"
            reward = item.get("reward", 1.0)
            repeats = max(1, round(reward))
            for _ in range(repeats):
                f.write(line)

    config = {
        "lora_parameters": {
            "rank": LORA_RANK,
            "scale": 20.0,
            "dropout": 0.0,
        },
    }
    config_file = tmpdir / "lora_config.yaml"
    import yaml
    config_file.write_text(yaml.dump(config))

    return tmpdir


def _write_memory_limited_wrapper(tmpdir: Path) -> Path:
    wrapper = tmpdir / "_train_wrapper.py"
    wrapper.write_text(f"""\
import sys
import mlx.core as mx

mem_info = mx.metal.device_info()
total_mem = mem_info.get("memory_size", 0)
if total_mem > 0:
    limit = int(total_mem * {TRAIN_MEMORY_FRACTION})
    mx.metal.set_memory_limit(limit)
    mx.metal.set_cache_limit(limit // 2)

sys.argv = ["mlx_lm.lora"] + sys.argv[1:]
import runpy
runpy.run_module("mlx_lm.lora", run_name="__main__")
""")
    return wrapper


def _copy_adapter(src: Path, dst: Path, logger, label: str):
    sentinel = src / "adapters.safetensors"
    if not sentinel.exists():
        logger(f"No adapter in {src.name} to {label}.")
        return
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        shutil.copy2(f, dst / f.name)
    logger(f"{label.capitalize()}d adapter.")


def _backup_adapter(logger):
    _copy_adapter(ADAPTERS_DIR, ADAPTERS_BACKUP_DIR, logger, "backup")


def _restore_adapter(logger):
    _copy_adapter(ADAPTERS_BACKUP_DIR, ADAPTERS_DIR, logger, "restore")


def _make_tool_anchors(curated: list[dict]) -> list[dict]:
    import random

    if not curated:
        return []

    n = max(1, len(curated) // 5)
    candidates = random.sample(curated, min(n, len(curated)))
    anchors = []

    for item in candidates:
        msgs = item.get("messages", [])
        if len(msgs) < 3:
            continue

        system_msg = msgs[0]
        user_msg = msgs[1]
        asst_msg = msgs[2]

        user_text = user_msg.get("content", "")
        asst_text = asst_msg.get("content", "")

        if not user_text or not asst_text:
            continue

        tool_call_json = json.dumps({
            "name": "search_memory",
            "arguments": {"query": user_text}
        })

        anchors.append({
            "messages": [
                system_msg,
                user_msg,
                {"role": "assistant", "content": f"<tool_call>\n{tool_call_json}\n</tool_call>"},
                {"role": "tool", "content": asst_text},
                {"role": "assistant", "content": asst_text},
            ]
        })

    return anchors
