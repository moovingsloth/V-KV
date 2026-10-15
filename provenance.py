"""Code provenance recorded into every result JSON: git commit of this checkout and whether it had local changes"""
import functools
import os
import subprocess

REPO = os.path.dirname(os.path.abspath(__file__))


@functools.lru_cache(maxsize=None)
def git_info() -> dict:
    """{"git_commit": HEAD sha or None, "git_dirty": True if tracked files differ from HEAD, None if unknown}"""
    def run(*cmd):
        return subprocess.run(["git", "-C", REPO, *cmd], capture_output=True, text=True, timeout=30)
    try:
        head = run("rev-parse", "HEAD")
        if head.returncode != 0:
            return {"git_commit": None, "git_dirty": None}
        status = run("status", "--porcelain", "--untracked-files=no")
        return {"git_commit": head.stdout.strip(),
                "git_dirty": bool(status.stdout.strip()) if status.returncode == 0 else None}
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": None, "git_dirty": None}
