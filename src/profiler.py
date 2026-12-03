from time import perf_counter
from contextlib import contextmanager

@contextmanager
def measured(times, name):
    start = perf_counter()
    try: yield
    finally: times[name] = perf_counter() - start
