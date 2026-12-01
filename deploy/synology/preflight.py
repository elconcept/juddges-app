"""Run on the NAS before a fresh install, with existing trusted parent directories."""
import argparse
import errno
import sys
from pathlib import Path
import shutil
import subprocess


def prepare(paths, disk, memory):
    if not paths or len(paths) != len(set(paths)) or min(disk, memory) <= 0:
        raise ValueError("Require distinct data directories and positive capacity floors")
    filesystems = {}
    for p in paths:
        if not p.is_absolute() or p.parent.resolve(strict=True) != p.parent or p.exists() or p.is_symlink():
            raise ValueError(f"Require a new absolute leaf under a real, existing parent: {p}")
        available = shutil.disk_usage(p.parent).free
        if available < disk:
            raise ValueError(f"Insufficient free disk at {p.parent}: {available} bytes")
        fs = subprocess.check_output(["stat", "-f", "-c", "%T", str(p.parent)], text=True).strip()
        if fs not in {"btrfs", "ext2/ext3", "ext4"}:
            raise ValueError(f"Unsupported data filesystem at {p.parent}: {fs}")
        if fs == "btrfs" and not all(shutil.which(c) for c in ("chattr", "lsattr")):
            raise ValueError("Btrfs preflight requires chattr and lsattr")
        filesystems[p] = fs
    available_ram = next(int(x.split()[1]) * 1024 for x in Path('/proc/meminfo').read_text().splitlines()
                         if x.startswith("MemAvailable:"))
    if available_ram < memory:
        raise ValueError(f"Insufficient available RAM: {available_ram} bytes")
    created = []
    try:
        for p, fs in filesystems.items():
            p.mkdir(mode=0o700)
            identity = p.lstat()
            created.append((p, identity.st_dev, identity.st_ino))
            if fs == "btrfs":
                subprocess.run(["chattr", "+C", str(p)], check=True)
                flags = subprocess.check_output(["lsattr", "-d", str(p)], text=True).split()[0]
                if "C" not in flags:
                    raise RuntimeError(f"NoCoW flag missing: {p}")
        for p, fs in filesystems.items():
            print(f"{p}: {fs}, empty directory prepared")
    except BaseException:
        # A second process may have populated or replaced a new leaf. Leave
        # such paths alone; rmdir is nonrecursive and fails on nonempty dirs.
        for p, dev, ino in reversed(created):
            try:
                now = p.lstat()
                if (now.st_dev, now.st_ino) == (dev, ino):
                    p.rmdir()
            except FileNotFoundError:
                pass
            except OSError as cleanup_error:
                reason = ("contains files" if cleanup_error.errno == errno.ENOTEMPTY
                          else cleanup_error.strerror)
                print(f"Preserved {p}: {reason}", file=sys.stderr)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--disk-bytes", required=True, type=int)
    parser.add_argument("--ram-bytes", required=True, type=int)
    parser.add_argument("directories", nargs="+", type=Path)
    args = parser.parse_args()
    prepare(args.directories, args.disk_bytes, args.ram_bytes)
