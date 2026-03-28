
import dai.config as config

DEFAULT_IDENTITY = """# Identity

Nothing is known yet. Everything here is learned through conversations and sleep cycles.
"""


def read_identity() -> str:
    if config.IDENTITY_FILE.exists():
        return config.IDENTITY_FILE.read_text()
    return DEFAULT_IDENTITY


def write_identity(content: str):
    config.IDENTITY_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.IDENTITY_FILE.write_text(content)


def ensure_identity():
    if not config.IDENTITY_FILE.exists():
        write_identity(DEFAULT_IDENTITY)
