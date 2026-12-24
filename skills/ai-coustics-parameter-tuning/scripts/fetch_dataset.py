# /// script
# requires-python = ">=3.11"
# dependencies = ["pyarrow", "numpy"]
# ///
"""Download a public ai-coustics evaluation set from Hugging Face and write it as audio/ plus manifest.jsonl.
Data license: CC BY-NC 4.0."""
import argparse, hashlib, io, json, urllib.request
from pathlib import Path

import numpy as np

URL = "https://huggingface.co/datasets/{repo}/resolve/{revision}/eval.parquet"
REGISTRY = {
    "aic_test_calls_en": dict(repo="ai-coustics/aic_test_calls_en", revision="9caaf7a1b4c17c26b80fa4a02973bbec58baabd4",
        sha256="282e4b2400e3337612143970b7de15d6de76f6f3c177a0e2a0aaa1a9b67701ca",
        description="real far-end call recordings, English, 16 kHz (CC BY-NC 4.0)"),
    "aic_drive_thru_intercom_en": dict(repo="ai-coustics/aic_drive_thru_intercom_en", revision="c6e3b495c0a0394fdd715ea2f444622dac6bc319",
        sha256="9c03ef17b438ae38653578fda6585b4e1e6f7df32f70860d3882566a61ae7cab",
        description="drive-thru intercom orders, English, 48 kHz (CC BY-NC 4.0)"),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def speech_segments(mask, rate):
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return [[round(s / rate, 3), round(e / rate, 3)] for s, e in zip(starts, ends)]


def main():
    import pyarrow.parquet as pq  # imported here so the pure helpers load without it
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", nargs="?", choices=REGISTRY)
    ap.add_argument("dest", nargs="?", type=Path)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    if not (args.name and args.dest):
        return print("\n".join(f"{n}: {d['description']}" for n, d in REGISTRY.items()))
    info, dest = REGISTRY[args.name], args.dest
    (dest / "audio").mkdir(parents=True, exist_ok=True)
    parquet = dest / "eval.parquet"
    if not parquet.exists() or sha256(parquet) != info["sha256"]:
        urllib.request.urlretrieve(URL.format(**info), parquet)
        if sha256(parquet) != info["sha256"]:
            raise ValueError(f"sha256 mismatch for {parquet}")
    clips = seconds = 0
    with open(dest / "manifest.jsonl", "w") as manifest:
        for batch in pq.ParquetFile(parquet).iter_batches(batch_size=8):
            for row in batch.to_pylist():
                if clips == args.limit:
                    break
                npz = np.load(io.BytesIO(row["mix__vad__human"]["bytes"]))
                rate, mask = float(npz["frame_rate_hz"]), npz["foreground_speaker"]
                (dest / "audio" / f"{row['id']}.wav").write_bytes(row["mix"]["bytes"])
                entry = dict(id=row["id"], audio=f"audio/{row['id']}.wav", transcript=row["transcript"], speech=speech_segments(mask, rate))
                manifest.write(json.dumps(entry) + "\n")
                clips, seconds = clips + 1, seconds + len(mask) / rate
    print(f"{clips} clips, {seconds / 60:.1f} min labeled audio, {dest}")


if __name__ == "__main__":
    main()
