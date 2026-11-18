import json

RUN3 = [
    {'audio_s': 3, 'conc': 1, 'n': 3, 'tps': 1.24, 'wall_p50': 0.500, 'wall_p95': 1.432, 'err_rate': 0.0, 'infer_mean': 0.789},
    {'audio_s': 3, 'conc': 2, 'n': 6, 'tps': 2.43, 'wall_p50': 0.779, 'wall_p95': 0.906, 'err_rate': 0.0, 'infer_mean': 0.354},
    {'audio_s': 3, 'conc': 4, 'n': 12, 'tps': 2.49, 'wall_p50': 1.361, 'wall_p95': 2.201, 'err_rate': 0.0, 'infer_mean': 0.379},
    {'audio_s': 3, 'conc': 8, 'n': 24, 'tps': 2.69, 'wall_p50': 2.648, 'wall_p95': 3.628, 'err_rate': 0.0, 'infer_mean': 0.351},
    {'audio_s': 3, 'conc': 16, 'n': 48, 'tps': 2.71, 'wall_p50': 5.520, 'wall_p95': 6.581, 'err_rate': 0.0, 'infer_mean': 0.349},
]
RUN10 = json.load(open('outputs/bench/loadtest_wavlm.json'))
rows = RUN3 + RUN10
json.dump(rows, open('outputs/bench/loadtest_wavlm.json', 'w'), indent=1)
print('%-7s %-5s %-7s %-10s %-10s %s' % ('durasi', 'conc', 'TPS', 'wall p50', 'wall p95', 'err'))
for r in rows:
    print('%-7s %-5d %-7.2f %-10.2f %-10.2f %.0f%%' % ('%ds' % r['audio_s'], r['conc'], r['tps'],
                                                       r['wall_p50'], r['wall_p95'], r['err_rate'] * 100))
print()
for s in (3, 10):
    sat = max(r['tps'] for r in rows if r['audio_s'] == s)
    print('%ds: saturasi %.2f inferensi/detik; burst 500 VCU concurrent -> ~%.0f instans horizontal'
          % (s, sat, 500 / sat))