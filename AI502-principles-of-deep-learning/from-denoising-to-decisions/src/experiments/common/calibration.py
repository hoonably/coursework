"""Dynamically dispatch calibration jobs to independent four-candidate planners.

Slot zero reuses the caller's planner. Other slots run in spawned processes so
simulator RNGs, native method patches and request paths cannot cross slots.
The context joins them before the caller starts sequential timing.
"""

import multiprocessing as mp
import os
from contextlib import ExitStack, contextmanager
from queue import Empty


def slots():
    count = int(os.environ.get("PAPER_SEARCH_SLOTS", "3"))
    if count not in (1, 2, 3):
        raise ValueError("PAPER_SEARCH_SLOTS must be 1, 2 or 3")
    return count


def _consume(handler, jobs, done, stop):
    while not stop.is_set():
        try:
            ticket, payload = jobs.get(timeout=0.5)
        except Empty:
            continue
        if ticket is None:
            return
        try:
            handler(payload)
            done.put(ticket)
        except BaseException:
            stop.set()
            raise


def _worker(factory, args, slot, jobs, done, stop):
    try:
        with ExitStack() as stack:
            handler = factory(stack, slot, *args)
            done.put(("ready", slot))
            _consume(handler, jobs, done, stop)
    except BaseException:
        stop.set()
        raise


@contextmanager
def calibration_pool(primary, factory, *args):
    """Yield a synchronous map. Tasks publish atomic records keyed by input ID."""
    count = slots()
    if count == 1:

        def serial(tasks):
            for task in tasks:
                primary(task)

        yield serial
        return

    ctx = mp.get_context("spawn")
    jobs, done, stop = ctx.Queue(), ctx.Queue(), ctx.Event()
    children = []

    def check():
        if stop.is_set() or any(p.exitcode is not None for p in children):
            raise RuntimeError("Calibration worker stopped. Check the worker traceback and resume.")

    def receive():
        while True:
            check()
            try:
                return done.get(timeout=1)
            except Empty:
                continue

    def dispatch(tasks):
        # Reserve one initial item for the resident planner. All remaining
        # items go into one FIFO. No barrier between groups of three.
        items = list(tasks)
        if not items:
            return
        for ticket, item in enumerate(items[1:], 1):
            jobs.put((ticket, item))
        waiting = set(range(1, len(items)))
        primary(items[0])
        while waiting:
            check()
            try:
                ticket, payload = jobs.get_nowait()
            except Empty:
                ticket = receive()
            else:
                primary(payload)
            waiting.remove(ticket)

    try:
        for slot in range(1, count):
            child = ctx.Process(target=_worker, args=(factory, args, slot, jobs, done, stop))
            child.start()
            children.append(child)
            if receive() != ("ready", slot):
                raise RuntimeError("Unexpected calibration worker registration")
        yield dispatch
        for _ in children:
            jobs.put((None, None))
    except BaseException:
        stop.set()
        jobs.cancel_join_thread()
        raise
    finally:
        for child in children:
            child.join()
        jobs.close()
        done.close()
    if any(p.exitcode for p in children):
        raise RuntimeError("Calibration worker failed during shutdown")
