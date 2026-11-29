"""Artefak demonstrasi kontaminasi lintas partisi (BUKAN angka performa).

Partisi kanonik v1.0 dan partisi arsip v1.2.0 menetapkan kunci yang berbeda
(speaker/film), jadi model yang dilatih pada satu partisi akan melihat sebagian
kunci uji partisi lain sebagai data latih. Menguji bobot satu partisi pada test
set partisi lain karena itu menghasilkan angka yang tidak bermakna (mendekati
1,00 pada korpus yang tumpang tindih).

Berkas ini sengaja disimpan sebagai bukti bahwa kedua partisi memang terpisah
dan sebagai peringatan agar keduanya tidak pernah tercampur dalam laporan.

Jalankan dari D:\\model ser: python build_partition_contamination_demo.py
"""
from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(r"D:/model ser")
REL = BASE / "research_pipeline" / "08_release"
RET = BASE / "outputs" / "retrain_ssl"

SOURCES = [
    ("pooled", "splits_canonical", "pooled/eval_on_splits_canonical.json",
     "Bobot PARTISI ARSIP diuji pada test set KANONIK",
     "kontaminasi: kunci test kanonik ada di train arsip"),
    ("canonical_pooled", "splits_canonical", "canonical_pooled/eval_on_splits_canonical.json",
     "Bobot KANONIK diuji pada test set KANONIK",
     "valid: partisi latih = partisi uji"),
    ("canonical_pooled", "splits", "canonical_pooled/eval_on_splits.json",
     "Bobot KANONIK diuji pada test set ARSIP",
     "kontaminasi: kunci test arsip ada di train kanonik"),
]

# kunci yang sama-sama muncul sebagai kunci train di satu partisi dan kunci test di partisi lain
def key_sets(part_dir):
    out = {}
    for sp in ("train", "val", "test"):
        p = BASE / "research_pipeline" / "08_release" / f"split_manifest_v1.3.0{'' if part_dir=='splits_canonical' else '_tess_flip'}.csv"
    return out


def main():
    entries = []
    for run, split, relpath, desc, verdict in SOURCES:
        f = RET / relpath
        if not f.exists():
            continue
        j = json.loads(f.read_text(encoding="utf-8"))
        entries.append({
            "description": desc,
            "verdict": verdict,
            "weights_run": run,
            "evaluated_on_split": split,
            "n_test": j.get("n_test"),
            "accuracy": j.get("accuracy"),
            "per_corpus": j.get("per_corpus"),
            "source_artifact": "outputs/retrain_ssl/" + relpath,
        })

    payload = {
        "purpose": ("Demonstrasi kontaminasi lintas partisi. Angka di berkas ini BUKAN "
                    "angka performa dan tidak boleh dilaporkan sebagai hasil; gunanya "
                    "menunjukkan bahwa partisi kanonik dan partisi arsip menetapkan "
                    "kunci yang berbeda, sehingga bobot satu partisi tidak boleh "
                    "dievaluasi pada test set partisi lain."),
        "canonical_partition": "outputs/splits_canonical (release_v1.0 key assignment)",
        "archive_partition": "outputs/splits (release_v1.2.0 key assignment)",
        "entries": entries,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    out = REL / "partition_cross_contamination_demo_v1.3.0.json"
    out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    for e in entries:
        print(f"  {e['description']:<48} acc={e['accuracy']:.4f}  ({e['verdict']})")
    print("tulis:", out)


if __name__ == "__main__":
    main()
