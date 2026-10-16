#!/usr/bin/env python3
"""
Extract fixed-length DeepPrint fingerprint embeddings into the .npz format that
biometric_eval.py expects (emb, labels).

Model: the pretrained 512-d DeepPrint released with
  T. Rohwedder, D. Osorio-Roig, C. Rathgeb, C. Busch, "Benchmarking fixed-length
  Fingerprint Representations across different Embedding Sizes and Sensor
  Types", BIOSIG 2023.  Code: github.com/tim-rohwedder/fixed-length-fingerprint-extractors
It was trained on synthetic SFinGe + MCYT data (8000 training subjects), so the
datasets used here are unseen by the model.

Preprocessing follows the flx loaders: grayscale -> pad to square with white ->
resize to 299x299 -> flx Gabor-based ridge binarization. The binarizer's
ridge-width parameter depends on image scale; flx uses 4.8 for 300x300 px
500-dpi captures, and by default we scale that by 300 / max(height, width).

Labels: by default a finger's label is "<sub-folder>/<file stem without the
last _field>", which matches the Neurotechnology sample DBs (012_3_2.tif =
person 012, finger 3, impression 2) and FVC DB_B sets (101_4.tif). Use
--label-regex for other layouts (it must define a group named 'id').
"""
import argparse
import os
import re
import sys
from collections import defaultdict

import cv2
import numpy as np
import torch

try:
    from flx.extractor.fixed_length_extractor import (
        get_DeepPrint_Tex, get_DeepPrint_Minu, get_DeepPrint_TexMinu,
        get_DeepPrint_LocTex, get_DeepPrint_LocMinu, get_DeepPrint_LocTexMinu)
    from flx.image_processing.binarization import LazilyAllocatedBinarizer
    from flx.data.image_helpers import pad_and_resize_to_deepprint_input_size
except ImportError:
    sys.exit("flx not found: clone github.com/tim-rohwedder/fixed-length-fingerprint-extractors "
             "and add it to PYTHONPATH (see README)")

EXTS = (".tif", ".tiff", ".bmp", ".png", ".jpg", ".jpeg")
VARIANTS = {
    "Tex": get_DeepPrint_Tex,
    "Minu": get_DeepPrint_Minu,
    "TexMinu": get_DeepPrint_TexMinu,
    "LocTex": get_DeepPrint_LocTex,
    "LocMinu": get_DeepPrint_LocMinu,
    "LocTexMinu": get_DeepPrint_LocTexMinu,
}


def find_checkpoint(path):
    if os.path.isfile(path):
        return path
    for dirpath, _, files in os.walk(path):
        for f in files:
            if f == "best_model.pyt":
                return os.path.join(dirpath, f)
    for dirpath, _, files in os.walk(path):
        for f in files:
            if f.endswith((".pyt", ".pt", ".pth")):
                return os.path.join(dirpath, f)
    sys.exit(f"no model checkpoint (.pyt/.pt/.pth) found under {path}")


def _find(state, suffix):
    for k, v in state.items():
        if k.endswith(suffix):
            return v
    return None


def inspect_checkpoint(state):
    """Infer variant, embedding size and number of training classes from the
    parameter names and shapes, so no settings have to be guessed."""
    keys = list(state)
    has_loc = any(k.startswith("localization.") for k in keys)
    has_tex = any("texture_branch." in k for k in keys)
    has_minu = any("minutia_stem." in k for k in keys)
    variant = ("Loc" if has_loc else "") + ("Tex" if has_tex else "") + ("Minu" if has_minu else "")
    dims = n_train = None
    for emb_key, logit_key in [("texture_branch._6_linear.weight", "texture_logits.0.weight"),
                               ("minutia_embedding._4_linear.weight", "minutia_logits.0.weight")]:
        e, l = _find(state, emb_key), _find(state, logit_key)
        if dims is None and e is not None:
            dims = int(e.shape[0])
        if n_train is None and l is not None:
            n_train = int(l.shape[0])
    return variant, dims, n_train


def load_model(ckpt_path, variant, dims, n_train, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt
    if not isinstance(state, dict):          # a whole pickled model
        return state.to(device).eval(), type(state).__name__
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}

    v_auto, d_auto, n_auto = inspect_checkpoint(state)
    print(f"Checkpoint contains: variant={v_auto or '?'}, embedding dims={d_auto}, "
          f"training classes={n_auto}")
    variant = v_auto if variant == "auto" else variant
    dims = d_auto or dims
    n_train = n_auto or n_train
    if variant not in VARIANTS:
        sys.exit(f"unrecognised checkpoint layout; first keys: {list(state)[:5]}")

    model = VARIANTS[variant](n_train, dims).model
    missing, unexpected = model.load_state_dict(state, strict=False)
    # Classification logits are only needed for training; anything else missing is fatal.
    bad = [k for k in missing if "logits" not in k]
    if bad or unexpected:
        print("missing:", bad[:5], "\nunexpected:", unexpected[:5])
        sys.exit("checkpoint does not match the model; check the weights file and --variant")
    print(f"Loaded DeepPrint_{variant}_{dims} from {ckpt_path}")
    return model.to(device).eval(), variant


def collect(root, label_regex, min_imp):
    groups = defaultdict(list)
    rx = re.compile(label_regex) if label_regex else None
    for dirpath, _, files in os.walk(root):
        for f in sorted(files):
            if not f.lower().endswith(EXTS):
                continue
            path = os.path.join(dirpath, f)
            rel = os.path.relpath(path, root)
            if rx:
                m = rx.search(rel)
                if not m:
                    continue
                lab = m.group("id")
            else:
                stem = os.path.splitext(f)[0]
                if "_" not in stem:
                    continue
                sub = os.path.relpath(dirpath, root)
                lab = f"{sub}/{stem.rsplit('_', 1)[0]}"
            groups[lab].append(path)
    kept = {k: sorted(v) for k, v in sorted(groups.items()) if len(v) >= min_imp}
    dropped = len(groups) - len(kept)
    print(f"{len(groups)} fingers found, {len(kept)} kept with >= {min_imp} impressions "
          f"({dropped} dropped)")
    if not kept:
        sys.exit("nothing to process: check --root, file names, or --label-regex")
    return kept


class Preprocessor:
    def __init__(self, ridge_width, ref=4.8, ref_size=300):
        self.fixed = ridge_width
        self.ref, self.ref_size = ref, ref_size
        self.cache = {}

    def __call__(self, path):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"cannot read {path}")
        h, w = img.shape
        rw = self.fixed if self.fixed else self.ref * self.ref_size / max(h, w)
        rw = round(rw, 1)
        if rw not in self.cache:
            self.cache[rw] = LazilyAllocatedBinarizer(rw)
        # Pad to a square with white first (flx's own padding assumes an even
        # size difference), then let flx resize to 299x299.
        d = abs(h - w)
        a, b = d // 2, d - d // 2
        pad = ((a, b), (0, 0)) if w > h else ((0, 0), (a, b))
        img = np.pad(img, pad, constant_values=255)
        t = pad_and_resize_to_deepprint_input_size(img, fill=1.0)   # (1,299,299) in [0,1]
        return self.cache[rw](t)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="folder with fingerprint images (searched recursively)")
    ap.add_argument("--weights", required=True, help="checkpoint file or folder containing best_model.pyt")
    ap.add_argument("--variant", default="auto", choices=["auto"] + list(VARIANTS))
    ap.add_argument("--dims", type=int, default=512)
    ap.add_argument("--num-training-subjects", type=int, default=8000)
    ap.add_argument("--ridge-width", type=float, default=None, help="override auto ridge width")
    ap.add_argument("--min-impressions", type=int, default=8)
    ap.add_argument("--label-regex", default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--preview", default=None, help="save a few preprocessed images to this folder")
    ap.add_argument("--out", default="fp.npz")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, variant = load_model(find_checkpoint(args.weights), args.variant,
                                args.dims, args.num_training_subjects, device)
    groups = collect(args.root, args.label_regex, args.min_impressions)
    prep = Preprocessor(args.ridge_width)

    items = [(lab, p) for lab, ps in groups.items() for p in ps]
    if args.preview:
        os.makedirs(args.preview, exist_ok=True)
        for i, (lab, p) in enumerate(items[:6]):
            x = prep(p)[0].numpy()
            cv2.imwrite(os.path.join(args.preview, f"prev_{i}.png"), (255 * x).astype(np.uint8))
        print(f"Preview images written to {args.preview}; ridges should be clearly visible")

    embs, labels = [], []
    with torch.no_grad():
        for s in range(0, len(items), args.batch):
            chunk = items[s:s + args.batch]
            x = torch.stack([prep(p) for _, p in chunk]).to(device)
            out = model(x)
            parts = [e for e in (out.texture_embeddings, out.minutia_embeddings) if e is not None]
            embs.append(torch.cat(parts, dim=1).cpu().numpy())
            labels.extend(lab for lab, _ in chunk)
            print(f"\r{min(s + args.batch, len(items))}/{len(items)} images", end="")
    print()
    emb = np.concatenate(embs).astype(np.float32)
    np.savez(args.out, emb=emb, labels=np.array(labels))
    print(f"{len(groups)} fingers, {emb.shape[0]} embeddings of dim {emb.shape[1]} "
          f"(DeepPrint_{variant}) -> {args.out}")


if __name__ == "__main__":
    main()
