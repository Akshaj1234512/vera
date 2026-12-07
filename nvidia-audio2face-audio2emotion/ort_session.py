"""Shared ONNX Runtime provider setup. CUDA requests require observed CUDA kernels."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock


class CudaSession:
    def __init__(self, session, scratch):
        self._session = session
        self._scratch = scratch
        self.placement = None
        self._profile_lock = Lock()

    def __getattr__(self, name):
        return getattr(self._session, name)

    def run(self, *args, **kwargs):
        if self.placement is None:
            with self._profile_lock:
                if self.placement is None:
                    result = self._session.run(*args, **kwargs)
                    with self._scratch:
                        events = json.loads(Path(self._session.end_profiling()).read_text())
                    counts = Counter(e['args']['provider'] for e in events
                                     if e.get('cat') == 'Node' and 'provider' in e.get('args', {}))
                    self.placement = dict(counts)
                    self._require_cuda()
                    return result
        self._require_cuda()
        return self._session.run(*args, **kwargs)

    def _require_cuda(self):
        if not self.placement.get('CUDAExecutionProvider'):
            raise RuntimeError(f'No CUDA kernels observed. Graph provider events: {self.placement}')


def create(path, provider, threads=0):
    import onnxruntime as ort

    providers = {
        'cpu': ['CPUExecutionProvider'],
        'coreml': [('CoreMLExecutionProvider', {'MLComputeUnits': 'ALL'}), 'CPUExecutionProvider'],
        'cuda': [('CUDAExecutionProvider', {'device_id': 0}), 'CPUExecutionProvider'],
    }[provider]
    expected = providers[0] if isinstance(providers[0], str) else providers[0][0]
    if expected not in ort.get_available_providers():
        raise RuntimeError(f'{expected} is unavailable. Installed providers: {ort.get_available_providers()}')
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        options.intra_op_num_threads = threads
    scratch = TemporaryDirectory(prefix='vera-ort-') if provider == 'cuda' else None
    if scratch:
        options.enable_profiling = True
        options.profile_file_prefix = str(Path(scratch.name) / 'placement')
    try:
        session = ort.InferenceSession(str(path), options, providers=providers)
        if expected not in session.get_providers():
            raise RuntimeError(f'{expected} did not initialize for {path.name}. Active providers: {session.get_providers()}')
        session.disable_fallback()
    except BaseException:
        if scratch:
            scratch.cleanup()
        raise
    return CudaSession(session, scratch) if scratch else session
