#!/usr/bin/env python3
"""
Extract ArcFace face embeddings (512-d) into the .npz format biometric_eval.py expects.

    pip install insightface onnxruntime opencv-python
    python extract_face_embeddings.py --root lfw/ --min-images 8 --out face.npz

Expects one sub-folder per identity (the LFW layout). Images where no face is
detected are skipped and counted. Only identities with >= --min-images usable
images are kept.
"""
import argparse
import os

import cv2
import numpy as np
from insightface.app import FaceAnalysis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--min-images", type=int, default=8)
    ap.add_argument("--out", default="face.npz")
    ap.add_argument("--ctx", type=int, default=-1, help="-1 = CPU, 0 = first GPU")
    args = ap.parse_args()

    app = FaceAnalysis(name="buffalo_l")
    app.prepare(ctx_id=args.ctx, det_size=(640, 640))

    embs, labels, skipped = [], [], 0
    for ident in sorted(os.listdir(args.root)):
        d = os.path.join(args.root, ident)
        if not os.path.isdir(d):
            continue
        files = sorted(f for f in os.listdir(d) if f.lower().endswith((".jpg", ".png")))
        if len(files) < args.min_images:
            continue
        cur = []
        for f in files:
            faces = app.get(cv2.imread(os.path.join(d, f)))
            if not faces:
                skipped += 1
                continue
            # largest detected face
            face = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
            cur.append(face.normed_embedding)
        if len(cur) >= args.min_images:
            embs.extend(cur)
            labels.extend([ident] * len(cur))

    np.savez(args.out, emb=np.array(embs, dtype=np.float32), labels=np.array(labels))
    print(f"{len(set(labels))} identities, {len(embs)} embeddings, {skipped} images skipped -> {args.out}")


if __name__ == "__main__":
    main()
