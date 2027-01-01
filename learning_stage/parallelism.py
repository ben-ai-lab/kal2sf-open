"""Size CPU-bound Learning pools from the resources available at pool creation."""
import os
from pathlib import Path

import psutil


def _limit(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ''


def available_resources():
    """Logical CPUs and usable MiB, bounded by process affinity and cgroup v2."""
    cpus = os.cpu_count() or 1
    if hasattr(os, 'sched_getaffinity'):
        try:
            affinity = len(os.sched_getaffinity(0))
        except OSError:
            # Some containers expose the API but deny the system call.
            affinity = cpus
        cpus = min(cpus, affinity)
    available = psutil.virtual_memory().available
    root = Path('/sys/fs/cgroup')
    group = root
    for line in _limit('/proc/self/cgroup').splitlines():
        if line.startswith('0::/'):
            relative = Path(line[4:])
            if '..' not in relative.parts and not relative.is_absolute():
                group = root / relative
            break
    while True:
        quota = _limit(group / 'cpu.max').split()
        if len(quota) == 2 and all(n.isdecimal() for n in quota) and int(quota[1]):
            cpus = min(cpus, int(quota[0]) // int(quota[1]))
        ceiling = _limit(group / 'memory.max')
        if ceiling.isdecimal():
            current = _limit(group / 'memory.current')
            if current.isdecimal():
                available = min(available, int(ceiling) - int(current))
        if group == root:
            break
        group = group.parent
    return max(1, cpus), max(0, available // 2**20)


def parallel_nlp(min_cpus=2):
    """Overlap existing NLP models only; never size a model pool like DD."""
    from learning_stage.learning_settings import PARALLEL_NLP_PREPARATION
    cpus, available = available_resources()
    return PARALLEL_NLP_PREPARATION and cpus >= min_cpus and available >= 1536


def automatic_workers(*, stage='DD', progress=None):
    cpus, available = available_resources()
    # GetWeather: < 48 MiB per DD process and < 64 MiB per MC process.
    # Keep headroom for larger batches, the parent and other applications.
    reserve = max(512, available // 5)
    memory_cap = (available - reserve) // (64 if stage == 'DD' else 96)
    workers = max(1, min(cpus - 1, memory_cap))
    if progress:
        progress(dict(stage='parallel', name=stage, workers=workers, cpus=cpus, available=available))
    return workers
