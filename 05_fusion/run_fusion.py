"""Evaluasi fusi audio-teks (port dari eval_audio_text_fused.ipynb).
Cabang: audio-only | text-only | fuse 50:50/60:40/70:30 | learned (tune di val).
Output: outputs/eval_{mode}/metrics.json, per_sample_predictions.csv, confusion_matrix.png
Jalankan: python run_fusion.py --mode pooled [--bootstrap 1000]
"""
from __future__ import annotations
import argparse, json, logging, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

BASE = Path(r"D:/model ser")
SEED = 7
SPLITMAP = {"pooled": "splits", "xling": "splits_xling",
            "xling_mixedA": "splits_xling_mixedA", "xling_mixedB": "splits_xling_mixedB"}
PLACEHOLDER_LEXICON = {
    "en": {"happy": ["happy", "joy", "glad"], "sad": ["sad", "cry", "lonely"],
           "angry": ["angry", "furious"], "fearful": ["afraid", "fear"],
           "disgust": ["disgust"], "neutral": ["okay", "fine"]},
    "id": {"happy": ["senang", "gembira"], "sad": ["sedih", "menangis"],
           "angry": ["marah", "kesal"], "fearful": ["takut", "cemas"],
           "disgust": ["jijik"], "neutral": ["biasa"]},
}
ID_PRE = ["diper", "memper", "meny", "meng", "men", "mem", "ter", "ber", "ke", "se", "pe", "di", "me"]
ID_SUF = ["nya", "ku", "mu", "lah", "kah", "pun", "an", "kan", "i"]
ID_SUB = [("meny", "s"), ("men", "t"), ("meng", "k"), ("mem", "p")]

def stem_candidates(tok):
    cands = [tok]
    for pr in sorted(set(ID_PRE), key=len, reverse=True):
        if tok.startswith(pr) and len(tok) - len(pr) >= 3:
            stem = tok[len(pr):]
            cands.append(stem)
            for a, b in ID_SUB:
                if pr == a:
                    cands.append(b + stem)
    out = list(cands)
    for c in cands:
        for sfx in ID_SUF:
            if c.endswith(sfx) and len(c) - len(sfx) >= 3:
                out.append(c[:-len(sfx)])
    seen, res = set(), []
    for c in out:
        if c not in seen:
            seen.add(c)
            res.append(c)
    return res

WORD_RE = re.compile(r"[a-zA-Z\u00C0-\u024F\u1E00-\u1EFF]+")


def setup_logging(outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("fusion")
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S")
    fh = logging.FileHandler(outdir / "fusion.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.handlers = [fh, sh]
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="pooled", choices=list(SPLITMAP))
    ap.add_argument("--single", default=None, help="nama dataset tunggal, mis. TESS (mengabaikan --mode)")
    ap.add_argument("--arch", default="no_transformer")
    ap.add_argument("--audio-retrain-dir", default=None)
    ap.add_argument("--bootstrap", type=int, default=1000)
    a = ap.parse_args()
    ID_DATASETS = {"E-SERAVD", "IndoWaveSentiment"}
    if a.single:
        a.mode = f"single_{a.single}"
    xling = (a.single in ID_DATASETS) if a.single else (a.mode != "pooled")
    EMOTIONS = ["happy", "sad", "angry", "neutral"] if xling else \
        ["happy", "sad", "angry", "fearful", "disgust", "neutral"]
    E2I = {e: i for i, e in enumerate(EMOTIONS)}
    sdir = BASE / "outputs" / SPLITMAP[a.mode] if not a.single else None
    outdir = BASE / "outputs" / f"eval_{a.mode}"
    log = setup_logging(outdir)
    log.info(f"mode={a.mode} emotions={EMOTIONS}")

    artdir = Path(a.audio_retrain_dir or (BASE / "outputs" / "retrain_torch" / f"{a.mode}_{a.arch}"))
    if a.single:
        for _tag in ["val", "test"]:
            _mf = artdir / f"{_tag}_meta.csv"
            assert _mf.exists(), f"{_mf} hilang (butuh patch single-run terbaru)"
        _tr = pd.read_csv(BASE / "outputs" / "transcripts" / "transcripts_female.csv")
        _tr = _tr.drop_duplicates("filepath")
        val_df = pd.read_csv(artdir / "val_meta.csv").merge(_tr[["filepath", "transcript"]], on="filepath", how="left")
        test_df = pd.read_csv(artdir / "test_meta.csv").merge(_tr[["filepath", "transcript"]], on="filepath", how="left")
        val_df["language_corpus"] = "id" if a.single in ID_DATASETS else "en"
        test_df["language_corpus"] = "id" if a.single in ID_DATASETS else "en"
    else:
        val_df = pd.read_csv(sdir / "val.csv")
        test_df = pd.read_csv(sdir / "test.csv")
    for c in ["transcript", "emotion", "filepath", "dataset"]:
        assert c in test_df.columns, f"kolom {c} hilang di test.csv"
    log.info(f"val={len(val_df)} test={len(test_df)}")

    # --- lexicon ---
    lexdir = BASE / "outputs" / "lexicon"
    lex, src = {}, {}
    for lang in ["en", "id"]:
        fp = lexdir / f"{lang}.json"
        if fp.exists():
            lex[lang] = json.loads(fp.read_text(encoding="utf-8"))
            src[lang] = str(fp)
        else:
            lex[lang] = PLACEHOLDER_LEXICON[lang]
            src[lang] = "PLACEHOLDER"
    _ph = "PLACEHOLDER" in src.values()
    log.info(f"lexicon: {src}" + (" (PLACEHOLDER = angka teks belum valid untuk paper)" if _ph else " (ASLI)"))
    lex = {l: {e: set(v) for e, v in d.items()} for l, d in lex.items()}

    def text_probs(transcript, lang_corpus):
        toks = WORD_RE.findall(str(transcript).lower())
        lang = "id" if lang_corpus == "id" else "en"
        hits = np.zeros(len(EMOTIONS))
        for t in toks:
            for c in ([t] if lang == "en" else stem_candidates(t)):
                for e, words in lex[lang].items():
                    if c in words and e in E2I:
                        hits[E2I[e]] += 1
                        break
                else:
                    continue
                break
        if hits.sum() == 0:
            return np.full(len(EMOTIONS), 1 / len(EMOTIONS)), 0
        return hits / hits.sum(), 1

    def batch_text(frame):
        n = len(frame)
        P = np.zeros((n, len(EMOTIONS)))
        cov = np.zeros(n, dtype=int)
        rows = list(frame.to_dict(orient="records"))
        NW = max(1, (os.cpu_count() or 4) - 1)

        def _one(k):
            r = rows[k]
            pr, cc = text_probs(r.get("transcript", ""), r.get("language_corpus", "en"))
            return k, pr, cc

        with ThreadPoolExecutor(max_workers=NW) as ex:
            futs = {ex.submit(_one, k): k for k in range(n)}
            with tqdm(total=n, desc="Lexicon", unit="file", leave=False) as pb:
                for fu in as_completed(futs):
                    k, pr, cc = fu.result()
                    P[k] = pr
                    cov[k] = cc
                    pb.update(1)
        return P, cov

    # --- audio probs ---
    def load_audio(frame, tag):
        need = [f"prob_{e}" for e in EMOTIONS]
        cands = [artdir / f"audio_probs_{tag}_ensemble.csv", artdir / f"audio_probs_{tag}_calibrated.csv",
                 artdir / f"audio_probs_{tag}.csv", artdir / "per_sample_audio_probs.csv"] + \
                sorted(artdir.glob(f"audio_probs_{tag}_single*.csv"))
        for fp in cands:
            if fp.exists():
                ap = pd.read_csv(fp)
                if all(c in ap.columns for c in ["filepath"] + need):
                    m = frame[["filepath"]].merge(ap[["filepath"] + need], on="filepath", how="left")
                    assert m[need].notna().all().all(), f"{fp.name}: ada filepath tanpa prediksi audio"
                    log.info(f"audio {tag}: {fp.name}")
                    return m[need].to_numpy(float)
        raise FileNotFoundError(f"tidak ada audio probs untuk {tag} di {artdir}")

    P_audio_val = load_audio(val_df, "val") if len(val_df) else np.zeros((0, len(EMOTIONS)))
    P_audio_test = load_audio(test_df, "test")
    P_text_val, _ = batch_text(val_df) if len(val_df) else (np.zeros((0, len(EMOTIONS))), np.zeros(0))
    P_text_test, cov_test = batch_text(test_df)
    log.info(f"text coverage test: {cov_test.mean() * 100:.1f}%")

    # --- metrik + fusi ---
    def cm_of(yt, yp):
        cm = np.zeros((len(EMOTIONS), len(EMOTIONS)), dtype=int)
        for t, p in zip(yt, yp):
            cm[int(t), int(p)] += 1
        return cm

    def metrics_for(yt, P):
        pr = P.argmax(1)
        cm = cm_of(yt, pr)
        tp = np.diag(cm).astype(float)
        fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
        prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        rec = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
        f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
        return {"accuracy": float((pr == yt).mean()), "macro_f1": float(f1.mean()), "uar": float(rec.mean()),
                "per_class": {e: {"p": float(prec[i]), "r": float(rec[i]), "f1": float(f1[i])} for i, e in enumerate(EMOTIONS)},
                "confusion_matrix": cm.tolist(), "n": int(len(yt))}

    y_val = val_df["emotion"].map(E2I).to_numpy(int) if len(val_df) else np.zeros(0, int)
    y_test = test_df["emotion"].map(E2I).to_numpy(int)
    fuse = lambda Pa, Pt, w: w * Pa + (1 - w) * Pt
    best_w, best_acc = 0.6, -1.0
    if len(val_df):
        for w in tqdm(np.arange(0, 1.0001, 0.05), desc="Tune"):
            acc = metrics_for(y_val, fuse(P_audio_val, P_text_val, float(w)))["accuracy"]
            if acc > best_acc:
                best_acc, best_w = acc, float(w)
        log.info(f"best w_audio di val: {best_w} (acc={best_acc:.4f})")
    configs = {"audio-only": 1.0, "text-only": 0.0, "fuse-50:50": 0.5,
               "fuse-60:40": 0.6, "fuse-70:30": 0.7, f"learned-w={best_w:.2f}": best_w}
    results, per_sample = {}, test_df[["filepath", "dataset", "emotion", "transcript"]].copy()
    for name, w in tqdm(list(configs.items()), desc="Eval"):
        P = fuse(P_audio_test, P_text_test, w)
        m = metrics_for(y_test, P)
        rs = np.random.RandomState(SEED)
        idx = np.arange(len(y_test))
        boots = np.array([float((P[s].argmax(1) == y_test[s]).mean())
                          for s in (rs.choice(idx, size=len(idx), replace=True) for _ in range(a.bootstrap))])
        m["acc_95ci"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
        m["w_audio"] = w
        results[name] = m
        per_sample[f"pred_{name}"] = [EMOTIONS[i] for i in P.argmax(1)]
        per_sample[f"conf_{name}"] = P.max(1)
        log.info(f"{name}: acc={m['accuracy']:.4f} ci={m['acc_95ci']} macroF1={m['macro_f1']:.4f}")
    out = {"mode": a.mode, "generated_at": datetime.now(timezone.utc).isoformat(),
           "n_test": len(test_df), "text_coverage": float(cov_test.mean()),
           "lexicon": src, "best_w_val": best_w,
           "configs": {k: {kk: vv for kk, vv in v.items() if kk != "confusion_matrix"} for k, v in results.items()}};
    (outdir / "metrics.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    per_sample.to_csv(outdir / "per_sample_predictions.csv", index=False)
    cm = np.array(results["fuse-60:40"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(EMOTIONS)), EMOTIONS)
    ax.set_yticks(range(len(EMOTIONS)), EMOTIONS)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix fuse 60:40 ({a.mode})")
    for i in range(len(EMOTIONS)):
        for j in range(len(EMOTIONS)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax); fig.tight_layout()
    fig.savefig(outdir / "confusion_matrix.png", dpi=150)
    log.info(f"diag/total = {int(np.diag(cm).sum())}/{int(cm.sum())}")
    log.info(f"selesai -> {outdir}")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"elapsed {time.time() - t0:.1f}s")
