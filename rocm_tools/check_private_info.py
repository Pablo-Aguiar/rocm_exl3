#!/usr/bin/env python3
"""Check that tracked files carry no personal or machine-specific data (docs/fork/PLAN.md F9).

Flags, in every tracked text file:
- home directories, `/home/<user>` or `/Users/<user>`, except `/home/carousel/` (CarouselAether's
  bench scripts and references, upstream-owned and already public) and placeholder names such as
  `/Users/name/` (upstream's eval prompts);
- mount points, `/mnt/<disk>`, except upstream's example conventions `/mnt/str/`, `/mnt/models/`
  and `/mnt/temp/`;
- e-mail addresses at personal providers. The upstream calibration text and the verbatim test
  fixtures (rocm_tools/exl3_server/fixtures) are skipped: they are third-party text,
  not project data.

Machine notes belong in the gitignored CLAUDE.local.md; examples use placeholders such as
/path/to/models. Home-relative paths (`~/...`) are not checked: most are generic (tool caches,
defaults); docs name the maintainer's folders only as "outside the repository".

    python rocm_tools/check_private_info.py              # exit 0 if clean, 1 otherwise
    python rocm_tools/check_private_info.py --self-test  # the patterns against known cases

No GPU, no torch: it reads `git ls-files`.
"""

import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# the calibration corpus, and this file (its self-test cases are made-up examples)
# Test fixtures are third-party files kept verbatim (e.g. the gpt-oss chat template, whose python
# tool text names the model's sandbox drive /mnt/data)
SKIP_PREFIXES = ("exllamav3/conversion/standard_cal_data/", "rocm_tools/check_private_info.py",
                 "rocm_tools/exl3_server/fixtures/")

# A path component ends at "/", whitespace, punctuation or the end of the line, so a bare
# `/home/user` is caught as well as `/home/user/x`
END = r"(?![A-Za-z0-9_.-])"
HOME = re.compile(r"/(?:home|Users)/([A-Za-z_][A-Za-z0-9_.-]*)" + END)
HOME_ALLOWED = {"carousel", "name", "user", "username"}
MOUNT = re.compile(r"/mnt/([A-Za-z0-9_.-]+)" + END)
MOUNT_ALLOWED = {"str", "models", "temp"}
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@(?:gmail|googlemail|hotmail|outlook|live|msn|yahoo|icloud|me|"
                   r"proton|protonmail|gmx|aol|yandex|mail|bol|uol|terra)\.[A-Za-z.]{2,}", re.IGNORECASE)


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


SELF_TEST = {
    "/home/alice/x": 1, "`/home/alice`": 1, "/home/carousel/Desktop/x": 0, "/home/carousel": 0,
    "/Users/name/My Documents": 0, "/Users/bob/x": 1, "/mnt/nvme9/IA/x": 1, "`/mnt/nvme9`": 1,
    "/mnt/str/models/x": 0, "/mnt/models/a": 0, "a@gmail.com": 1, "Foo@Hotmail.COM": 1,
    "x@users.noreply.github.com": 0,
}


def self_test():
    for text, want in SELF_TEST.items():
        got = len(list(findings("-", text)))
        assert got == want, f"{text!r}: {got} findings, expected {want}"
    print(f"self-test: {len(SELF_TEST)} cases ok")


def main():
    if "--self-test" in sys.argv[1:]:
        self_test()
        return
    files = subprocess.run(["git", "ls-files", "-z"], cwd = ROOT, capture_output = True,
                           check = True).stdout.decode().split("\0")
    bad = 0
    for path in filter(None, files):
        if path.startswith(SKIP_PREFIXES):
            continue
        try:
            data = open(os.path.join(ROOT, path), "rb").read()
        except OSError:
            continue          # deleted in the worktree, a directory (submodule) or unreadable
        if b"\0" in data:
            continue
        for n, hit in findings(path, data.decode("utf-8", "replace")):
            print(f"{path}:{n}: {hit}")
            bad += 1
    print(f"{bad} personal or machine-specific reference(s)" if bad else "clean")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
