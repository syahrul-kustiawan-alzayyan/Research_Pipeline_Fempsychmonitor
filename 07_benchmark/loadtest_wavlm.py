"""Load test nyata: server WavLM aktif, konkurensi bertahap, akurasi + latensi.
Meniru protokol load test produksi (Apache JMeter): request nyata ke endpoint.
"""
import json
import random
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

URL = 'http://127.0.0.1:8001/predict-ssl'
random.seed(7)


def multipart(field, filename, payload):
    b = '----lt%s' % uuid.uuid4().hex
    body = (
        ('--%s\r\n' % b).encode() +
        ('Content-Disposition: form-data; name="%s"; filename="%s"\r\n' % (field, filename)).encode() +
        b'Content-Type: audio/wav\r\n\r\n' + payload + ('\r\n--%s--\r\n' % b).encode())
    return body, 'multipart/form-data; boundary=%s' % b


def pick(n, secs):
    tr = pd.read_csv('outputs/transcripts/transcripts_female.csv')
    tr = tr[tr.dataset.isin(['CREMA-D', 'TESS'])]
    out = []
    for p in random.sample(tr.filepath.tolist(), 60):
        w, sr = sf.read(p, dtype='float32')
        k = int(secs * sr)
        w = (np.concatenate([w, np.zeros(max(0, k - len(w)), np.float32)])[:k]).astype(np.float32)
        buf = Path('outputs/bench/_lt_tmp.wav')
        sf.write(buf, w, sr)
        out.append((buf.read_bytes(), tr.emotion[tr.filepath == p].iloc[0]))
        if len(out) >= n:
            break
    return out


def one(payload):
    t0 = time.time()
    try:
        body, ctype = multipart('file', 'clip.wav', payload)
        req = urllib.request.Request(URL, data=body, headers={'Content-Type': ctype})
        with urllib.request.urlopen(req, timeout=180) as r:
            j = json.loads(r.read().decode())
        return {'ok': True, 'wall': time.time() - t0, 'infer': j['infer_s'], 'label': j['label']}
    except Exception as e:
        return {'ok': False, 'wall': time.time() - t0, 'infer': None, 'err': str(e)[:60]}


def run(conc, items):
    lock = threading.Lock()
    out, idx = [], [0]

    def worker():
        while True:
            with lock:
                if idx[0] >= len(items):
                    return
                payload, _ = items[idx[0]]
                idx[0] += 1
            out.append(one(payload))

    t0 = time.time()
    ths = [threading.Thread(target=worker) for _ in range(conc)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    return out, time.time() - t0


LEVELS = [1, 2, 4, 8, 16]
DURS = [int(v) for v in sys.argv[1].split(',')] if len(sys.argv) > 1 else [3]
rows = []
for secs in DURS:
    for c in LEVELS:
        items = pick(c * 3, secs)
        out, el = run(c, items)
        n = len(out)
        err = sum(1 for r in out if not r['ok'])
        walls = np.array([r['wall'] for r in out])
        inf = np.array([r['infer'] for r in out if r['infer']])
        rows.append({'audio_s': secs, 'conc': c, 'n': n, 'elapsed_s': round(el, 2),
                     'tps': round(n / el, 2), 'err_rate': round(err / n, 4),
                     'wall_p50': round(float(np.percentile(walls, 50)), 3),
                     'wall_p95': round(float(np.percentile(walls, 95)), 3),
                     'infer_mean': round(float(inf.mean()), 3) if len(inf) else None})
        print(rows[-1], flush=True)
        json.dump(rows, open('outputs/bench/loadtest_wavlm.json', 'w'), indent=1)
        if err == n:
            print('SEMUA GAGAL, stop'); break
print('SELESAI')