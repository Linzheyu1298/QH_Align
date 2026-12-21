from contextlib import contextmanager
from pathlib import Path


@contextmanager
def reservation(name, size, *, paths):
    """Keep concurrent processes from initializing the same fresh head."""
    import fcntl
    root = Path(paths[0]).parent
    root.mkdir(parents=True, exist_ok=True)
    with (root / (name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield
