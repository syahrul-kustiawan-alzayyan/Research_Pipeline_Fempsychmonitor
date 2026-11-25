import json

for s in [7, 42, 123]:
    d1 = json.load(open(f'D:/model ser/outputs/retrain_torch/single_CREMA-D/metrics_seed{s}.json'))
    d2 = json.load(open(f'D:/model ser/outputs/retrain_torch/single_CREMA-D_full/metrics_seed{s}.json'))
    print(f'Seed {s}: no_attn={d1["accuracy"]:.4f}, attn={d2["accuracy"]:.4f}')
