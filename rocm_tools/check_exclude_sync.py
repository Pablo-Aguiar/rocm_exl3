#!/usr/bin/env python3
"""Check that setup.py's ROCM_EXCLUDE and rocm_tools/hipcc_probe.sh's exclusion regex agree.

The two are "the same statement written twice" (setup.py): the build skips the upstream sources that
have an _rdna sibling, and the probe must skip the same ones, or `hipcc_probe.sh --all` compiles a
source the build never uses (or misses one it does). This applies both rules to the .cu / .cpp files
under exllamav3/exllamav3_ext/ (outside rocm/) and reports any file on which they disagree. setup.py
matches each entry as a substring of the path, so an entry such as "rope.cu" would also drop any
future "*rope.cu"; the probe anchors on the file name. The check catches that too.

    python rocm_tools/check_exclude_sync.py      # exit 0 if they agree, 1 otherwise

No GPU, no torch: setup.py is parsed, not imported.
"""

import ast
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(REPO, "exllamav3", "exllamav3_ext")


def setup_exclude():
    tree = ast.parse(open(os.path.join(REPO, "setup.py")).read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "ROCM_EXCLUDE" for t in node.targets):
            return [ast.literal_eval(e) for e in node.value.elts]
    raise SystemExit("ROCM_EXCLUDE not found in setup.py")


def probe_regex():
    text = open(os.path.join(REPO, "rocm_tools", "hipcc_probe.sh")).read()
    m = re.search(r'grep -vE "([^"]+)"', text)
    if not m:
        raise SystemExit("exclusion regex not found in rocm_tools/hipcc_probe.sh")
    return re.compile(m.group(1))


def main():
    exclude = setup_exclude()
    regex = probe_regex()
    rel_ext = os.path.relpath(EXT, REPO)
    disagree = []
    n = 0
    for root, _, files in os.walk(EXT):
        for f in files:
            if not f.endswith((".cu", ".cpp")):
                continue
            # Both tools see the path as it is written from the repo root (setup.py: relative path; the
            # probe: $E/..., absolute), so match on the repo-relative form with a leading slash
            rel = os.path.join(rel_ext, os.path.relpath(os.path.join(root, f), EXT)).replace(os.sep, "/")
            if "/rocm/" in "/" + rel:
                continue
            n += 1
            by_setup = any(x in rel for x in exclude)
            by_probe = bool(regex.search("/" + rel))
            if by_setup != by_probe:
                disagree.append((rel, by_setup, by_probe))
    for rel, s, p in sorted(disagree):
        print(f"DIFFERS  {rel}: setup.py {'excludes' if s else 'builds'}, hipcc_probe {'excludes' if p else 'builds'}")
    print(f"{n} upstream sources checked, {len(disagree)} disagreement(s)")
    sys.exit(1 if disagree else 0)


if __name__ == "__main__":
    main()
