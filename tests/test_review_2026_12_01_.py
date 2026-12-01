"""CPU regressions for the 2026-12-01 review (Python findings). No GPU, no model."""
import os, subprocess, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class RepairHeldTextTest(unittest.TestCase):
    def test_stop_string_stays_cut_after_the_repair(self):
        from exllamav3.generator.job import repair_held_text
        # held_text was cut before "STOP"; the held tokens decode to the repaired char plus "STOP"
        self.assertEqual(repair_held_text("�", "é" + "STOP", "STOP"), "é")
        self.assertEqual(repair_held_text("�", "�STOP", "STOP"), "�")
        # stop string not found in the repaired text: keep the text that was already cut
        self.assertEqual(repair_held_text("ab�", "abé", "STOP"), "ab�")
        # no stop string: the repaired text as decoded
        self.assertEqual(repair_held_text("ab�", "abé", None), "abé")


class FatalPatchFailureRepeatsTest(unittest.TestCase):
    def test_second_apply_raises_again(self):
        # A fresh process: apply() patches modules globally. A fake ROCm with failing correctness
        # patches must raise on the first and on the second call.
        code = r'''
import sys
sys.path.insert(0, %r)
from exllamav3 import rocm_py
rocm_py.is_rocm = lambda: True
rocm_py._applied = False  # the package import already applied the patches once
rocm_py._report_failures = (lambda orig: (lambda applied: (_ for _ in ()).throw(RuntimeError("fatal: x"))))(rocm_py._report_failures)
for attempt in (1, 2):
    try:
        rocm_py.apply()
        print("attempt", attempt, "returned")
    except RuntimeError as e:
        print("attempt", attempt, "raised")
''' % ROOT
        out = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True, timeout = 300)
        self.assertIn("attempt 1 raised", out.stdout, out.stderr[-2000:])
        self.assertIn("attempt 2 raised", out.stdout, out.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
