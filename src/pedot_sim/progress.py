"""Cooperative runtime control, independent of solver mathematics and random state."""

from __future__ import annotations

from threading import Condition
from typing import Callable


class SimulationCancelled(Exception):
    """A user-requested stop at a numerical checkpoint, not a completed run."""


class RunControl:
    """Pause/cancel are acknowledged only at solver-owned safe checkpoints.

    A checkpoint never draws random numbers, alters model time or mutates a
    physical state. Observers receive copies of arrays so display code cannot
    change the simulation. The optional acknowledgement reports actual pauses,
    distinguishing them from a request that has not reached a checkpoint yet.
    """

    def __init__(self, acknowledgement: Callable[[str], None] | None = None):
        self._condition = Condition()
        self._paused = False
        self._cancelled = False
        self._acknowledgement = acknowledgement

    def pause(self):
        with self._condition:
            self._paused = True
            self._condition.notify_all()

    def resume(self):
        with self._condition:
            self._paused = False
            self._condition.notify_all()

    def cancel(self):
        with self._condition:
            self._cancelled = True
            self._condition.notify_all()

    def checkpoint(self):
        with self._condition:
            was_paused = False
            while self._paused and not self._cancelled:
                was_paused = True
                if self._acknowledgement:
                    self._acknowledgement("paused")
                self._condition.wait()
            if self._cancelled:
                raise SimulationCancelled("Stopped at a numerical checkpoint")
            if was_paused and self._acknowledgement:
                self._acknowledgement("running")
