
import json
import subprocess
import sys

from dai.config import ALL_DIRS, MODEL_DIR, MODEL_OPTIONS, SETTINGS_FILE
from dai.memory.identity import ensure_identity


def _pick_model() -> dict:
    sizes = list(MODEL_OPTIONS.keys())
    labels = {"small": "Small  (7B)", "medium": "Medium (14B)", "large": "Large  (32B)"}
    notes = {"small": "fast, good for 8GB Macs", "medium": "recommended for 16GB+", "large": "best quality, 32GB+ Macs"}

    print("\n--- Model Selection ---")
    print("Choose your model size:\n")
    for i, size in enumerate(sizes, 1):
        opt = MODEL_OPTIONS[size]
        print(f"  [{i}] {labels[size]}  - {opt['ram']} RAM   ({notes[size]})")
    print()

    choice = input("Pick [1/2/3] (default: 2): ").strip()
    idx = {"1": 0, "2": 1, "3": 2}.get(choice, 1)
    size = sizes[idx]
    opt = MODEL_OPTIONS[size]
    print(f"\n  → Selected: {labels[size]}\n")
    return {"model_repo": opt["repo"], "model_size": size, "lora_rank": opt["lora_rank"], "lora_layers": opt["lora_layers"]}


def main():
    print("=== Dai Setup ===\n")

    print("Creating directories...")
    for d in ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        print(f"  {d}")

    ensure_identity()
    print("\nIdentity initialized (blank - Dai learns about you over time).")

    settings = _pick_model()
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Settings saved to {SETTINGS_FILE}")

    model_repo = settings["model_repo"]

    print(f"\n--- Model Download ---")
    print(f"Downloading {model_repo} to {MODEL_DIR}...")
    print("(This may take a few minutes on first run)\n")

    try:
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id=model_repo,
            local_dir=str(MODEL_DIR),
        )
        print("Model downloaded successfully.")
    except ImportError:
        print("huggingface_hub not installed. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "huggingface_hub"])
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id=model_repo,
            local_dir=str(MODEL_DIR),
        )
        print("Model downloaded successfully.")

    print("\n--- Cron Setup ---")
    setup_cron = input("Set up nightly sleep cycle cron job? (y/n): ").strip().lower()
    if setup_cron == "y":
        _setup_cron()
    else:
        print("Skipping cron setup. You can run sleep manually: dai-sleep")

    print("\n=== Setup Complete ===")
    print("Run `python -m dai` to start chatting!")


def _setup_cron():
    from pathlib import Path

    python_path = sys.executable
    project_dir = Path(__file__).resolve().parent.parent
    log_path = project_dir / "data" / "sleep_logs" / "cron.log"
    cron_line = f"0 3 * * * cd {project_dir} && {python_path} -m dai.sleep.runner >> {log_path} 2>&1"

    try:
        result = subprocess.run(["crontab", "-l"], capture_output=True, text=True)
        existing = result.stdout if result.returncode == 0 else ""

        if "dai.sleep.runner" in existing:
            print("Cron job already exists.")
            return

        new_crontab = existing.rstrip() + "\n" + cron_line + "\n"
        proc = subprocess.run(
            ["crontab", "-"],
            input=new_crontab,
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            print("Cron job added: sleep cycle at 3am nightly.")
        else:
            print(f"Failed to set cron: {proc.stderr}")
    except Exception as e:
        print(f"Could not set up cron: {e}")
        print(f"Manual command: dai-sleep")


if __name__ == "__main__":
    main()
