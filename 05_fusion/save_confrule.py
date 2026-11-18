import json
res = {
    'rule': 'text_top >= 0.8 AND keyword_hits >= 2 -> teks; else audio',
    'acted_TESS': {'n': 1200, 'fire': 0, 'fused_acc': 0.94,
                   'note': 'tak pernah fire; nol harm (audio ensemble 0.94)'},
    'explicit_EN': {'n': 48, 'fire': 7, 'fire_rate': 0.146,
                    'precision_fired': 1.0,
                    'note': 'keyword text-only keseluruhan 0.479; saat fire 100% benar'},
    'status': 'tervalidasi-EN acted+eksplisit; ID menunggu data lapangan via correction-log',
}
json.dump(res, open('outputs/eval_ssl_fusion_tm/confrule_keyword.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
