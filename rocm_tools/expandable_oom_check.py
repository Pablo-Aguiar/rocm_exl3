"""
Does this torch build still corrupt memory after an out-of-memory with expandable segments?

docs/changes/reviews.md R-013. On torch 2.15.0.dev20261002+rocm10.0 (HIP 7.15) with
expandable_segments:True, filling VRAM until an allocation raises OutOfMemoryError leaves part of
the segment unbacked: a later torch.ones() reads back zeros in 0.5-3.7M of 64M elements, or the
process segfaults. With expandable segments off the same sequence is clean. exllamav3 therefore
leaves them off on ROCm; rerun this after a torch or ROCm upgrade before opting back in.

Each trial runs in its own process and fills the whole GPU: run it with nothing else on the device.

usage: python rocm_tools/expandable_oom_check.py [-n TRIALS] [--off]
"""
import argparse, subprocess, sys

CHILD = r"""
import sys, torch
if sys.argv[1] == "on":
    # same setter fallback as exllamav3/__init__.py
    setter = getattr(torch._C, "_accelerator_setAllocatorSettings", None) \
        or torch.cuda.memory._set_allocator_settings
    setter("expandable_segments:True")
held = []
try:
    while True:
        held.append(torch.empty(256 * 2**20, dtype = torch.uint8, device = "cuda"))
except torch.OutOfMemoryError:
    pass
except RuntimeError as e:
    # some builds report a HIP out-of-memory as a plain RuntimeError
    if "out of memory" not in str(e).lower():
        raise
del held
x = torch.ones(64 * 2**20, device = "cuda")
torch.cuda.synchronize()
print("WRONG", int((x != 1).sum().item()), flush = True)
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", "--trials", type = int, default = 5)
    ap.add_argument("--off", action = "store_true", help = "control run with expandable segments off")
    args = ap.parse_args()
    mode = "off" if args.off else "on"
    bad = 0
    for i in range(args.trials):
        try:
            r = subprocess.run([sys.executable, "-c", CHILD, mode], capture_output = True, text = True,
                               timeout = 300)
        except subprocess.TimeoutExpired:
            print(f"trial {i}: hung (300 s)")
            bad += 1
            continue
        line = next((l for l in r.stdout.splitlines() if l.startswith("WRONG")), None)
        if r.returncode != 0 or line is None:
            print(f"trial {i}: process failed (rc {r.returncode})")
            bad += 1
        elif line != "WRONG 0":
            print(f"trial {i}: {line.split()[1]} of {64 * 2**20} elements read back wrong")
            bad += 1
        else:
            print(f"trial {i}: ok")
    print(f"expandable segments {mode}: {bad}/{args.trials} trials bad")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
