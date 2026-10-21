#!/usr/bin/env python3
"""Check that tracked files carry no personal or machine-specific data (docs/fork/PLAN.md F9).

Flags, in every tracked text file:
- home directories, `/home/<user>/` or `/Users/<user>/`, except `/home/carousel/` (CarouselAether's
  bench scripts and references, upstream-owned and already public) and placeholder names such as
  `/Users/name/` (upstream's eval prompts);
- mount points, `/mnt/<disk>/`, except upstream's example conventions `/mnt/str/`, `/mnt/models/`
  and `/mnt/temp/`;
- e-mail addresses at personal providers. The upstream calibration text is skipped: it is a corpus,
  not project data.

Machine notes belong in the gitignored CLAUDE.local.md; examples use placeholders such as
/path/to/models.

    python rocm_tools/check_private_info.py      # exit 0 if clean, 1 otherwise

No GPU, no torch: it reads `git ls-files`.
"""

import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_PREFIXES = ("exllamav3/conversion/standard_cal_data/",)

HOME = re.compile(r"/(?:home|Users)/([A-Za-z_][A-Za-z0-9_.-]*)/")
HOME_ALLOWED = {"carousel", "name", "user", "username"}
MOUNT = re.compile(r"/mnt/([A-Za-z0-9_.-]+)/")
MOUNT_ALLOWED = {"str", "models", "temp"}
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@(?:gmail|googlemail|hotmail|outlook|live|msn|yahoo|icloud|me|"
                   r"proton|protonmail|gmx|aol|yandex|mail|bol|uol|terra)\.[A-Za-z.]{2,}")


def findings(path: str, text: str):
    for n, line in enumerate(text.splitlines(), 1):
        for m in HOME.finditer(line):
            if m.group(1) not in HOME_ALLOWED:
                yield n, m.group(0)
        for m in MOUNT.finditer(line):
            if m.group(1) not in MOUNT_ALLOWED:
                yield n, m.group(0)
        for m in EMAIL.finditer(line):
            yield n, m.group(0)


def main():
    files = subprocess.run(["git", "ls-files", "-z"], cwd = ROOT, capture_output = True,
                           check = True).stdout.decode().split("\0")
    bad = 0
    for path in filter(None, files):
        if path.startswith(SKIP_PREFIXES):
            continue
        try:
            data = open(os.path.join(ROOT, path), "rb").read()
        except (FileNotFoundError, IsADirectoryError):
            continue
        if b"\0" in data:
            continue
        for n, hit in findings(path, data.decode("utf-8", "replace")):
            print(f"{path}:{n}: {hit}")
            bad += 1
    print(f"{bad} personal or machine-specific reference(s)" if bad else "clean")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
