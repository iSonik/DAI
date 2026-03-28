
import subprocess
import sys
from datetime import datetime

from dai.config import (
    ADAPTERS_BACKUP_DIR,
    ADAPTERS_DIR,
    SLEEP_LOGS_DIR,
    MERGE_INTERVAL_DAYS,
    MODEL_DIR,
)
from dai.utils import model_path as resolve_model_path


def maybe_merge(logger) -> bool:
    if not _should_merge():
        logger("Not time for LoRA merge yet.")
        return False

    adapter_file = ADAPTERS_DIR / "adapters.safetensors"
    if not adapter_file.exists():
        logger("No adapter to merge.")
        return False

    logger("Starting monthly LoRA merge into base weights...")
    return _do_merge(logger)


def _should_merge() -> bool:
    marker = SLEEP_LOGS_DIR / ".last_merge"
    if not marker.exists():
        adapter_file = ADAPTERS_DIR / "adapters.safetensors"
        if adapter_file.exists():
            from datetime import timedelta
            age = datetime.now().timestamp() - adapter_file.stat().st_ctime
            return age > MERGE_INTERVAL_DAYS * 86400
        return False

    try:
        last_merge = datetime.fromisoformat(marker.read_text().strip())
        days_since = (datetime.now() - last_merge).days
        return days_since >= MERGE_INTERVAL_DAYS
    except (ValueError, OSError):
        return False


def _do_merge(logger) -> bool:
    model_path = resolve_model_path()
    cmd = [
        sys.executable, "-m", "mlx_lm.fuse",
        "--model", model_path,
        "--adapter-path", str(ADAPTERS_DIR),
        "--save-path", str(MODEL_DIR),
        "--de-quantize", "False",
    ]

    logger(f"Running: {' '.join(cmd)}")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=1800,
        )

        if result.returncode != 0:
            logger(f"Merge failed:\n{result.stderr}")
            return False

        logger("Merge successful. Cleaning up old adapter.")


        import shutil
        if ADAPTERS_BACKUP_DIR.exists():
            shutil.rmtree(ADAPTERS_BACKUP_DIR)

        if ADAPTERS_DIR.exists():
            shutil.copytree(ADAPTERS_DIR, ADAPTERS_BACKUP_DIR, dirs_exist_ok=True)
            for f in ADAPTERS_DIR.iterdir():
                f.unlink()


        SLEEP_LOGS_DIR.mkdir(parents=True, exist_ok=True)
        marker = SLEEP_LOGS_DIR / ".last_merge"
        marker.write_text(datetime.now().isoformat())

        logger("LoRA merge complete. Adapter reset for fresh training.")
        return True

    except subprocess.TimeoutExpired:
        logger("Merge timed out (>30 min).")
        return False
    except Exception as e:
        logger(f"Merge error: {e}")
        return False
