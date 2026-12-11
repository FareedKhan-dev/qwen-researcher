"""tools/npz_digest.py: a content digest of .npz files (np.savez stamps the time, so file hashes differ)."""
import hashlib
import sys

import numpy as np

for path in sys.argv[1:]:
    with np.load(path) as z:
        h = hashlib.sha256()
        for k in sorted(z.files):
            a = z[k]
            h.update(k.encode() + str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
        print(h.hexdigest(), path, {k: z[k].shape for k in sorted(z.files)})
