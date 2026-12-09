"""The shared Snapshots test helpers wait for background work without starving it."""

from __future__ import annotations

from threading import Thread
from time import sleep

from fake_solve import wait_until


def test_wait_until_lets_a_worker_thread_run_while_it_waits(qapp) -> None:
    # Each sleep hands the GIL back; a wait that holds the GIL between polls lets the worker take
    # one step per poll, so 200 steps would need about two seconds instead of a few milliseconds.
    worker = Thread(target=lambda: [sleep(0.0001) for _ in range(200)])
    worker.start()
    try:
        wait_until(lambda: not worker.is_alive(), timeout_s=1.0)
    finally:
        worker.join()
