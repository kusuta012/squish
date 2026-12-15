"""Read a PyTorch zip checkpoint without running pickled code.

Only tensor rebuilds, storage types and OrderedDict are allowed; any other
pickle global is refused.
"""
from collections import OrderedDict
import pickle
import zipfile
import numpy as np

STORAGES = {'FloatStorage': np.float32, 'HalfStorage': np.float16, 'LongStorage': np.int64,
            'IntStorage': np.int32, 'BFloat16Storage': 'bfloat16'}


def _rebuild(storage, offset, size, stride, *_):
    if not size:
        return storage[offset].copy()
    item = storage.itemsize
    return np.lib.stride_tricks.as_strided(storage[offset:], size, [s * item for s in stride]).copy()


def load_torch(path):
    with zipfile.ZipFile(path) as archive:
        pkl = next(n for n in archive.namelist() if n.endswith('/data.pkl'))
        root = pkl[:-len('data.pkl')]

        class Restricted(pickle.Unpickler):
            def find_class(self, module, name):
                if (module, name) == ('collections', 'OrderedDict'):
                    return OrderedDict
                if (module, name) == ('torch._utils', '_rebuild_tensor_v2'):
                    return _rebuild
                if module == 'torch' and name in STORAGES:
                    return name
                raise pickle.UnpicklingError(f'refused global {module}.{name}')

            def persistent_load(self, pid):
                kind, storage, key, _location, _numel = pid
                assert kind == 'storage'
                raw = archive.read(root + 'data/' + key)
                dtype = STORAGES[storage]
                if dtype == 'bfloat16':
                    return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
                return np.frombuffer(raw, dtype)

        return {k: np.asarray(v, np.float32) for k, v in Restricted(archive.open(pkl)).load().items()}
