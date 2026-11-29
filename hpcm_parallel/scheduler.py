"""Multi-image HPCM decoding: K worker threads on their own CUDA streams, and lock-step batching.

Model weights are shared and read-only; every per-image state lives inside one decode_batch call.

One decode at a time per model: do not run two ParallelDecoder instances, or session.decode/encode_file, concurrently on the same model.
"""

from itertools import groupby
import queue
import threading
import time

import torch

from hpcm_bench.bitstream import unpack_bitstream
from hpcm_parallel.decoder import decode_batch


class ParallelDecoder:
    """`workers` persistent threads, each running decode_batch(session, [blob]) on its own CUDA stream."""

    def __init__(self, session, workers):
        if workers < 1:
            raise ValueError('ParallelDecoder needs at least one worker')
        self.session = session
        self._jobs = queue.Queue()
        self._first_use = threading.Lock()
        self._ready = set()  # padded shapes whose upstream mask caches are complete on the device
        self._streams = [torch.cuda.Stream() for _ in range(workers)]
        self._threads = [threading.Thread(target=self._work, args=(w,), daemon=True) for w in range(workers)]
        for thread in self._threads:
            thread.start()

    def _work(self, worker):
        stream = self._streams[worker]
        # Both the current stream and inference mode are thread-local, so each worker sets its own.
        with torch.inference_mode(), torch.cuda.stream(stream):
            while (job := self._jobs.get()) is not None:
                index, blob, audit, timeline, results, done = job
                local = None if timeline is None else []
                start = time.monotonic_ns()
                try:
                    item = self._decode(blob, audit, local, stream)
                    stream.synchronize()  # the caller reads these tensors from another stream
                    error = None
                except Exception as exc:  # a corrupt stream or OOM fails only its own job
                    item, error = {'image': None, 'evidence': None}, f'{type(exc).__name__}: {exc}'
                try:
                    results[index] = {**item, 'error': error, 'worker': worker,
                                      'start_ns': start, 'end_ns': time.monotonic_ns()}
                    if timeline is not None:
                        timeline.extend((phase, index, begin, end) for phase, _, begin, end in local)
                finally:
                    done.put(index)  # always signal, or decode_all would wait forever

    def _decode(self, blob, audit, timeline, stream):
        shape = unpack_bitstream(bytes(blob), self.session.checkpoint_sha256)['padded_hw']
        if shape not in self._ready:
            # Upstream fills the model's mask caches on the first decode of each shape and publishes them
            # before their kernels finish; build them on one stream, synchronized, before others read them.
            with self._first_use:
                if shape not in self._ready:
                    try:
                        item = decode_batch(self.session, [blob], audit=audit, timeline=timeline)[0]
                    finally:
                        stream.synchronize()  # also after a failure: partly built masks stay cached
                    self._ready.add(shape)  # only a complete decode has built every mask of this shape
                    return item
        return decode_batch(self.session, [blob], audit=audit, timeline=timeline)[0]

    def decode_all(self, blobs, *, audit=False, timeline=None):
        """Decode every blob; results in input order. `timeline` items are input indices."""
        if not self._threads:
            raise RuntimeError('ParallelDecoder is closed')
        caller = torch.cuda.current_stream()
        for stream in self._streams:
            stream.wait_stream(caller)  # workers start after the caller's earlier GPU work
        results, done = [None] * len(blobs), queue.Queue()
        for index, blob in enumerate(blobs):
            self._jobs.put((index, blob, audit, timeline, results, done))
        for _ in blobs:
            done.get()
        for result in results:
            evidence = result['evidence'] or {}
            for tensor in (result['image'], evidence.get('latents'), evidence.get('reconstruction')):
                if tensor is not None:
                    # Freed blocks go back to the worker stream's pool; keep them until the caller's stream is done.
                    tensor.record_stream(caller)
        return results

    def close(self):
        for _ in self._threads:
            self._jobs.put(None)
        for thread in self._threads:
            thread.join()
        self._threads = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def decode_lockstep(session, blobs, batch, *, audit=False, timeline=None):
    """One decode_batch call per chunk of at most `batch` consecutive same-padded-shape blobs; input order.

    Each result is the decode_batch item plus 'error': a failing chunk gives all its items the error
    (image None) and the other chunks continue. Unparsable files raise ValueError before any decoding.
    Every item also carries its chunk's 'start_ns'/'end_ns' (monotonic; end after the stream is synchronized).
    """
    if batch < 1:
        raise ValueError('Lock-step batch must be at least 1')
    shapes = [unpack_bitstream(bytes(blob), session.checkpoint_sha256)['padded_hw'] for blob in blobs]
    results = []
    for _, run in groupby(range(len(blobs)), key=shapes.__getitem__):
        run = list(run)
        for offset in range(0, len(run), batch):
            chunk = run[offset:offset + batch]
            local = None if timeline is None else []
            start = time.monotonic_ns()
            try:
                items = [{**item, 'error': None}
                         for item in decode_batch(session, [blobs[i] for i in chunk], audit=audit, timeline=local)]
                torch.cuda.current_stream().synchronize()
            except Exception as exc:  # e.g. a desynchronized rANS stream fails only its own chunk
                error = f'{type(exc).__name__}: {exc}'
                items = [{'image': None, 'evidence': None, 'error': error} for _ in chunk]
            end = time.monotonic_ns()
            results += [{**item, 'start_ns': start, 'end_ns': end} for item in items]
            if timeline is not None:
                timeline.extend((phase, chunk[b], begin, end) for phase, b, begin, end in local)
    return results
