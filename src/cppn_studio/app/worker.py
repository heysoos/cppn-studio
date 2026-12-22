"""One thread that runs every engine operation.

All document access happens here, so commands, renders, training and exports never race. Waiting
jobs run by priority, then in the order they were submitted: edits first, then quick jobs (masks,
image layers, thumbnails), then network renders, then exports, then background work such as training steps. A long
job can call `run_commands()` at a safe point to let waiting edits through without giving up its place.
Spare work (`Worker.spare`) is done only once nothing has been waiting for a moment.
"""

from __future__ import annotations

import heapq
import itertools
import threading
import time
from collections.abc import Callable

import torch
from concurrent.futures import Future

COMMAND, FAST, RENDER, EXPORT, BACKGROUND = range(5)
IDLE_AFTER_S = 3.0  # with nothing to do for this long, the worker counts as quiet
SPARE_AFTER_S = 0.25  # with nothing to do for this long, it takes up spare work
_QUIET = object()


class Worker:
    def __init__(self, name: str = "cppn-engine", on_idle: Callable[[], object] | None = None, idle_after: float = IDLE_AFTER_S):
        """`on_idle` is called on the worker, once, each time it has had nothing to do for
        `idle_after` seconds after doing something: the moment to give memory back."""
        self.on_idle, self.idle_after = on_idle, idle_after
        # Work nobody is waiting for, one short piece a call, returning whether there is more. Asked
        # for after each job, once nothing has been waiting for SPARE_AFTER_S. A piece should give up
        # as soon as something is `waiting`.
        self.spare: Callable[[], bool] | None = None
        self._heap: list = []
        self._ready = threading.Condition()
        self._order = itertools.count()
        self._stopped = False
        self.commands_pending = 0
        self._edits_held = False  # while a command lets pictures through: it is not to be changed under
        self.commands_run = 0  # edits started so far: a job that let others through can tell whether one ran
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def submit(self, fn: Callable[[], object], *, command: bool = False, priority: int | None = None) -> Future:
        """Queue a job. `command=True` marks an edit, which goes ahead of everything that is waiting."""
        future: Future = Future()
        level = COMMAND if command else (RENDER if priority is None else priority)
        with self._ready:
            heapq.heappush(self._heap, (level, next(self._order), fn, future))
            if level == COMMAND:
                self.commands_pending += 1
            self._ready.notify()
        return future

    @property
    def waiting(self) -> int:
        """Jobs queued and not yet started."""
        return len(self._heap)

    def _take(self, commands_only: bool, block: bool, levels: tuple[int, ...] | None = None, timeout: float | None = None):
        """The next job; None when there is none (or the worker has stopped); `_QUIET` when
        `timeout` seconds went by with nothing queued."""
        with self._ready:
            while True:
                top = self._heap[0][0] if self._heap else None
                if top is not None and (not commands_only or top == COMMAND) and (levels is None or top in levels):
                    level, _, fn, future = heapq.heappop(self._heap)
                    if level == COMMAND:
                        self.commands_pending -= 1
                        self.commands_run += 1
                    return fn, future
                if not block or self._stopped:
                    return None
                if not self._ready.wait(timeout) and not self._heap and not self._stopped:
                    return _QUIET

    @staticmethod
    def _execute(fn, future: Future) -> None:
        if not future.set_running_or_notify_cancel():
            return
        try:
            future.set_result(fn())
        except BaseException as e:  # delivered to whoever holds the future
            future.set_exception(e)

    def run_commands(self) -> None:
        """Run the edits that are waiting, now. Only for a job already running on the worker."""
        if threading.current_thread() is not self._thread:
            raise RuntimeError("run_commands is for jobs running on the worker")
        if self._edits_held:
            return
        # The job letting them through may be computing without gradients (a render is in
        # inference mode). An edit must not inherit that: what it builds has to be trainable.
        with torch.inference_mode(False), torch.enable_grad():
            while (item := self._take(commands_only=True, block=False)) is not None:
                self._execute(*item)

    def run_waiting(self, edits: bool = True) -> None:
        """Run the quick jobs and renders that are waiting, now: they only read. (An export waits for the
        job to end: it is of the document as the job leaves it.) For a long job
        already running on the worker, at a point where what they read is in order. Edits are
        left waiting, and nothing behind one is taken: a job gives way to an edit by ending. A picture
        drawn here lets edits through itself, unless `edits` is False: for a job that is an edit."""
        if threading.current_thread() is not self._thread:
            raise RuntimeError("run_waiting is for jobs running on the worker")
        self._edits_held = not edits
        try:
            while (item := self._take(commands_only=False, block=False, levels=(FAST, RENDER))) is not None:
                self._execute(*item)
        finally:
            self._edits_held = False

    def _run(self) -> None:
        worked = spare = False  # since it was last quiet; since it last ran out of spare work
        last = time.monotonic()  # when the last job ended
        while not self._stopped:
            due = [last + SPARE_AFTER_S] if spare and self.spare is not None else []
            due += [last + self.idle_after] if worked and self.on_idle is not None else []
            item = self._take(commands_only=False, block=True, timeout=max(0.0, min(due) - time.monotonic()) if due else None)
            if item is None:
                return
            if item is not _QUIET:
                self._execute(*item)
                worked = spare = True
                last = time.monotonic()
                continue
            try:  # neither is asked for by anybody, so neither may stop the engine
                if spare and self.spare is not None and time.monotonic() >= last + SPARE_AFTER_S:
                    spare = False
                    spare = bool(self.spare())
                elif worked and time.monotonic() >= last + self.idle_after:
                    worked = False
                    self.on_idle()
            except Exception:
                pass

    def stop(self) -> None:
        """Finish the running job and stop; jobs still waiting are dropped."""
        with self._ready:
            self._stopped = True
            self._ready.notify_all()
