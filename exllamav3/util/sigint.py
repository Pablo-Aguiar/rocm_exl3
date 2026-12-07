"""Defer Ctrl+C across short bookkeeping sections that must not be split.

A KeyboardInterrupt can land between any two bytecodes, so no arrangement of try/except closes
the window between acquiring a resource (an mlock, a staging set) and recording who owns it.
Inside defer_sigint() the main thread's SIGINT handler only notes the signal; the previous handler
runs once the block exits, after the bookkeeping is consistent. Blocking the signal with
pthread_sigmask would not do: any other thread (a prefetch worker, a Torch pool) may receive a
process-directed SIGINT, and CPython then raises KeyboardInterrupt in the main thread regardless.
Python-level handlers always run on the main thread, so swapping the handler covers every thread.

Off the main thread (where handlers cannot be changed) the block runs unprotected.
"""

import signal
import threading
from contextlib import contextmanager


@contextmanager
def defer_sigint():
    """Keep the block short and non-blocking: a Ctrl+C waits for it to finish."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.getsignal(signal.SIGINT)
    if previous is None:
        # A handler installed from C (embedding): Python could not restore it, so leave it be
        yield
        return
    pending = []
    signal.signal(signal.SIGINT, lambda signum, frame: pending.append(frame))
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
        if pending:
            if previous == signal.SIG_DFL:
                # The default disposition terminates the process: deliver the signal again
                signal.raise_signal(signal.SIGINT)
            elif callable(previous):
                # Every Ctrl+C the block held back, in order (a handler may count them)
                for frame in pending:
                    previous(signal.SIGINT, frame)
            # SIG_IGN: dropped, as it would have been without the block
