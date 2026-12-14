"""Run an untrusted program in a disposable Bubblewrap namespace."""
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys

PACKAGE = Path(__file__).resolve().parents[1]



def artifact(path):
    """Read a regular file made in the sandbox without following any links."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(f"Invalid sandbox artifact: {path.name}")
        return stream.read()

def run(program, directory, args, *, python=sys.executable, timeout=240, data_gb=6):
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError("Install bubblewrap with user namespaces enabled before executing benchmark programs.")
    # Leave the venv symlink intact. Its actual interpreter may be managed outside /usr.
    exe = Path(shutil.which(python) or python).absolute()
    if not exe.exists():
        raise FileNotFoundError(python)
    roots = {Path(name) for name in ("/usr", "/lib", "/lib64", "/bin", "/etc/ld.so.cache")
             if Path(name).exists()}
    # uv-managed venvs can point through a version alias in the parent directory.
    interpreters = [exe]
    while interpreters[-1].is_symlink():
        link = interpreters[-1]
        interpreters.append(Path(os.path.abspath(link.parent / os.readlink(link))))
    for interpreter in {*interpreters, exe.resolve()}:
        prefix = interpreter.parent.parent
        if not any(prefix.is_relative_to(root) for root in roots):
            roots.add(prefix)
    mounts = [arg for root in sorted(roots) for arg in ("--ro-bind", str(root), str(root))]
    cmd = [bwrap, "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
           "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", *mounts,
           "--ro-bind", str(PACKAGE), "/app/sandflow_evals", "--bind", str(directory.resolve()), "/work",
           "--chdir", "/work", "--setenv", "HOME", "/tmp", "--setenv", "PATH", "/usr/bin:/bin",
           "--setenv", "PYTHONPATH", "/app", "--setenv", "OPENBLAS_NUM_THREADS", "1",
           "--setenv", "OMP_NUM_THREADS", "1", "--setenv", "MKL_NUM_THREADS", "1",
           "--", "/bin/sh", "-c", 'ulimit -d "$1"; shift; exec "$@"', "_", str(data_gb * 1024**2),
           str(exe), str(Path("/app/sandflow_evals") / program.relative_to(PACKAGE)), *map(str, args)]
    # The sandbox gets a clean environment, including when inference held an API credential.
    return subprocess.run(cmd, cwd=directory, env={"PATH": os.defpath}, timeout=timeout,
                          capture_output=True, text=True, errors="replace")
