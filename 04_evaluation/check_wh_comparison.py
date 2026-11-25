import json

with open('D:/model ser/outputs/retrain_ssl/comp_wavlm_CREMA-D/summary.json') as f:
    wavlm = json.load(f)
with open('D:/model ser/outputs/retrain_ssl/comp_hubert_CREMA-D/summary.json') as f:
    hubert = json.load(f)

print('WavLM CREMA-D:')
for r in wavlm:
    print('  seed {}: acc={:.4f}'.format(r['seed'], r['accuracy']))
wavlm_mean = sum(r['accuracy'] for r in wavlm) / len(wavlm)
print('  mean: {:.4f}'.format(wavlm_mean))

print()
print('HuBERT CREMA-D:')
for r in hubert:
    print('  seed {}: acc={:.4f}'.format(r['seed'], r['accuracy']))
hubert_mean = sum(r['accuracy'] for r in hubert) / len(hubert)
print('  mean: {:.4f}'.format(hubert_mean))

print()
print('Difference (HuBERT - WavLM): {:+.4f}'.format(hubert_mean - wavlm_mean))
