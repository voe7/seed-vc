"""Bounded, device-independent buffers for the live audio interface."""
from collections import deque
from threading import Event, Thread

import librosa
import numpy as np


class Ring:
    """Mirror writes so the last capacity samples are always a contiguous view."""
    def __init__(self, capacity):
        self.capacity = capacity
        self.data = np.zeros(2 * capacity, dtype=np.float32)
        self.pos = 0

    def append(self, samples, replace=0):
        n = len(samples)
        if not 0 <= replace <= n <= self.capacity:
            raise ValueError("Invalid audio history block size")
        start = (self.pos - replace) % self.capacity
        stop = start + n
        self.data[start:stop] = samples
        first = min(self.capacity - start, n)
        self.data[self.capacity + start:self.capacity + start + first] = samples[:first]
        if first < n:
            self.data[:n - first] = samples[first:]
        self.pos = stop % self.capacity
        return self.data[self.pos:self.pos + self.capacity]


class AudioHistory:
    """Resample once per block, revising the previous 20 ms with right context."""
    def __init__(self, sample_rate, frames):
        self.rate = sample_rate
        self.unit = sample_rate // 50
        self.raw = Ring(frames)
        self.resampled = Ring(320 * frames // self.unit)

    def push(self, block):
        raw = self.raw.append(block)
        n = 320 * len(block) // self.unit
        context = raw[-len(block) - 2 * self.unit:]
        converted = librosa.resample(context, orig_sr=self.rate, target_sr=16000)
        history = self.resampled.append(converted[-n - 320:], replace=320)
        return raw, history, history[-n:]


class AudioWorker:
    """Single producer/consumer. Retain only the most recent block in each direction."""
    def __init__(self, process):
        self.process = process
        self.pending = deque(maxlen=1)
        self.ready = deque(maxlen=1)
        self.wake = Event()
        self.stopped = Event()
        self.error = None
        self.sequence = 0
        self.missed = 0
        self.thread = Thread(target=self._run, daemon=True, name="seed-vc-audio")
        self.thread.start()

    def _run(self):
        while True:
            self.wake.wait()
            self.wake.clear()
            if self.stopped.is_set():
                return
            try:
                seq, data = self.pending.popleft()
            except IndexError:
                continue
            try:
                self.ready.append((seq, self.process(data)))
            except Exception as exc:
                self.error = exc
                return

    def exchange(self, incoming, outgoing):
        # PortAudio owns the incoming buffer and reuses it on return.
        self.sequence += 1
        try:
            seq, result = self.ready.popleft()
        except IndexError:
            seq, result = 0, None
        if result is None or self.sequence - seq > 2:
            outgoing.fill(0)
            self.missed += int(self.sequence > 1)
        else:
            outgoing[:] = result
        self.pending.append((self.sequence, incoming.copy()))
        self.wake.set()

    def close(self):
        self.stopped.set()
        self.wake.set()
        self.thread.join()


class AudioStats:
    """Summarize recent processing times after the stream stops."""
    def __init__(self):
        self.durations = {key: deque(maxlen=4096) for key in ("active", "silent", "monitor")}
        self.status_count = 0

    def report(self):
        print(f"PortAudio callbacks with status flags: {self.status_count}")
        for key, values in self.durations.items():
            if values:
                p50, p95, p99 = np.percentile(values, [50, 95, 99])
                print(f"{key} ({len(values)} blocks): p50={p50:.1f} p95={p95:.1f} p99={p99:.1f} ms")
