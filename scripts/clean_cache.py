"""Cache manager & cleanup utility for ~/.cache/marcelolx-math/.

Keeps large simulation pickle caches out of the git repository while preserving them
across macOS reboots, and provides a one-command cleanup once an entry's verified
JSON metrics and figures have been committed and pushed.

Usage:
    uv run python scripts/clean_cache.py --list
    uv run python scripts/clean_cache.py --entry exp019
    uv run python scripts/clean_cache.py --all
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

CACHE_ROOT = Path.home() / ".cache" / "marcelolx-math"


def dir_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def fmt_bytes(n: int) -> str:
    val = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024.0 or unit == "GB":
            return f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{n} B"


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect and clean ~/.cache/marcelolx-math/")
    ap.add_argument("--list", action="store_true", help="List cache directories and disk usage")
    ap.add_argument("--entry", type=str, default=None, help="Delete cache subdir (e.g. exp019)")
    ap.add_argument("--all", action="store_true", help="Delete all entry caches (keeps compiled build/ unless --include-build)")
    ap.add_argument("--include-build", action="store_true", help="Also remove compiled C kernel build/ directory")
    args = ap.parse_args()

    if not CACHE_ROOT.exists():
        print(f"Cache root does not exist: {CACHE_ROOT} (0 B)")
        return 0

    if args.entry:
        target = CACHE_ROOT / args.entry
        if not target.exists():
            print(f"No cache found for '{args.entry}' at {target}")
            return 0
        sz = dir_size_bytes(target)
        shutil.rmtree(target) if target.is_dir() else target.unlink()
        print(f"Removed {target} (freed {fmt_bytes(sz)})")
        return 0

    if args.all:
        freed = 0
        for child in sorted(CACHE_ROOT.iterdir()):
            if child.name == "build" and not args.include_build:
                continue
            sz = dir_size_bytes(child)
            shutil.rmtree(child) if child.is_dir() else child.unlink()
            freed += sz
            print(f"Removed {child} ({fmt_bytes(sz)})")
        print(f"Total freed: {fmt_bytes(freed)}")
        return 0

    # Default or --list
    total = 0
    children = sorted(CACHE_ROOT.iterdir())
    if not children:
        print(f"{CACHE_ROOT} is empty (0 B)")
        return 0
    print(f"Cache directory: {CACHE_ROOT}")
    for child in children:
        sz = dir_size_bytes(child)
        total += sz
        n_files = sum(1 for p in child.rglob("*") if p.is_file()) if child.is_dir() else 1
        print(f"  {child.name:24s} {fmt_bytes(sz):>10s}  ({n_files} files)")
    print(f"  {'TOTAL':24s} {fmt_bytes(total):>10s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
