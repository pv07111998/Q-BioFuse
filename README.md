# Q-BioFuse: evaluation code

Code and results for the paper

> P. Verma, P. Biswas, Y. Chhabra, H. Kaur, "Q-BioFuse: A Tiered Quantum-Safe Framework for Multimodal Biometric Authentication in Edge-IoT Networks."

The repository reproduces every number in the paper's evaluation (Section VI):

- **Biometric accuracy:** Table III.
- **Unlinkability and revocation:** Section VI-C.
- **Cryptographic timings and per-authentication cost:** Table V, Section VI-D.
- **QKD key-rate model:** Fig. 2 and Sections VI-C/D.

## Repository contents

| File | Purpose | Paper |
|---|---|---|
| `extract_face_embeddings.py` | ArcFace (InsightFace `buffalo_l`) 512-d face embeddings → `face.npz` | Sec. VI-A |
| `extract_fingerprint_embeddings.py` | Pretrained DeepPrint fingerprint embeddings → `fp.npz` | Sec. VI-A |
| `biometric_eval.py` | Chimeric pairing, fusion, cancelable templates, EER/FRR, D↔sys, revocation | Table III, Sec. VI-C |
| `latency_bench.py` | ML-KEM / X25519 / AES-GCM / HKDF micro-benchmark and link model | Table V, Sec. VI-D |
| `qkd_eval.py` | Decoy-state BB84 key rate, λ_max, intercept-resend QBER | Fig. 2, Sec. VI-C/D |
| `qbiofuse_colab.ipynb` | End-to-end Colab notebook running all of the above | — |
| `results/biometric_results.json` | Output of `biometric_eval.py` used in the paper | Table III, Sec. VI-C |
| `results/latency_results.json` | Output of `latency_bench.py` used in the paper | Table V, Sec. VI-D |
| `results/qkd_results.json` | Output of `qkd_eval.py` used in the paper | Fig. 2, Sec. VI-C/D |

## Requirements

Python 3.10 or later; the paper's results were produced with Python 3.13. `pip install -r requirements.txt` installs everything except `flx`.

```
pip install numpy matplotlib                       # biometric_eval.py, qkd_eval.py
pip install cryptography pqcrypto                  # latency_bench.py
pip install insightface onnxruntime opencv-python  # extract_face_embeddings.py
pip install torch torchvision opencv-python        # extract_fingerprint_embeddings.py
```

The fingerprint extractor also needs the `flx` package from
[fixed-length-fingerprint-extractors](https://github.com/tim-rohwedder/fixed-length-fingerprint-extractors) on your `PYTHONPATH`:

```
git clone https://github.com/tim-rohwedder/fixed-length-fingerprint-extractors.git flx_repo
export PYTHONPATH=$PWD/flx_repo:$PYTHONPATH
```

## Data and model weights

Datasets and model weights are **not** included in this repository. Download them from their original sources and follow their licenses.

- **Faces:** Labeled Faces in the Wild (LFW), identities with at least 8 images.
  - The notebook downloads it with `sklearn.datasets.fetch_lfw_people(min_faces_per_person=8)`.
  - It then writes one folder per identity under `lfw/`.
- **Fingerprints:** Neurotechnology sample databases, from <https://www.neurotechnology.com/download.html>.
  - CrossMatch: 51 fingers. U.are.U: 65 fingers. Each finger has 8 impressions, for 928 `.tif` files in total.
  - Unzip them under `fp/CrossMatch/` and `fp/UareU/`.
  - Files are named `person_finger_impression.tif`, and each finger is treated as one identity.
- **DeepPrint weights:** the pretrained 512-d model of Rohwedder et al. (BIOSIG 2023).
  - Download it from the Google Drive link in the flx README into `deepprint_weights/`.
  - The model was trained on synthetic SFinGe and MCYT data, so neither fingerprint database was seen in training.

## Reproducing the results

### 1. Embeddings

```
python extract_face_embeddings.py --root lfw --min-images 8 --out face.npz
python extract_fingerprint_embeddings.py --root fp --weights deepprint_weights \
       --min-impressions 8 --preview fp_preview --out fp.npz
```

The fingerprint extractor reads the variant, embedding size and number of training classes from the checkpoint and prints them. Check the preview images in `fp_preview/`: the ridges should appear as clean black-and-white stripes. If they don't, set `--ridge-width` by hand; values from 2.5 to 3.5 are a good range to try.

### 2. Biometric results (Table III, Section VI-C)

```
python biometric_eval.py --face face.npz --fingerprint fp.npz \
       --n-users 116 --repeats 10 --m 256 --out biometric_results.json
```

This run uses 116 chimeric users per pairing over 10 random pairings. In each pairing, 25% of users are used to compute normalization statistics and tune the fusion weight, and the remaining 87 are used for testing. That gives 609 genuine and 52,374 impostor comparisons per pairing.

The script prints:

- Table III rows as mean ± std, for face only, fingerprint only, fused, protected, and protected with a stolen seed.
- D↔sys for protected and unprotected templates.
- The revocation EER.
- The tuned fusion weight.

The default `--seed 2027` reproduces `results/biometric_results.json`.

**Seeds:** without `--qrng-file`, template seeds come from NumPy's PRNG, which is how the paper's numbers were produced. To use real QRNG output, pass a raw byte dump with `--qrng-file`; the script uses 32 bytes per seed.

`--synthetic` only checks that the pipeline runs. Its numbers are meaningless and must not be reported.

### 3. Cryptographic timings (Table V, Section VI-D)

```
python latency_bench.py --n 2000 --out latency_results.json
```

The script reports the median time of each operation and the cost per authentication. Device and edge are both counted, including HKDF and AES-GCM on each side.

The link profiles are **assumed**, not measured: Wi-Fi/5G at 20 Mbit/s with a 10 ms RTT, and NB-IoT-class at 30 kbit/s with a 1.5 s RTT. You can edit them in `LINKS` at the top of the script.

The timings depend on the machine. The paper's figures come from one core of a 2.0 GHz Intel Xeon cloud VM, and a repeat run on another VM gave 172 µs per authentication instead of 280 µs. Treat the timings as orders of magnitude.

### 4. QKD model (Fig. 2, Sections VI-C/D)

```
python qkd_eval.py --out-prefix qkd
```

The script uses the asymptotic decoy-state BB84 model (GLLP bound, infinite-decoy limit) with the GYS parameter set as tabulated by Lo, Ma and Chen (2005). The signal intensity μ is optimized at each distance.

| File | Contents |
|---|---|
| `qkd_keyrate.pdf` | Secret key rate vs. fiber length (Fig. 2, left) |
| `qkd_lambda_max.pdf` | Sustainable authentication rate λ_max (Fig. 2, right) |
| `qkd_qber_attack.pdf` | QBER vs. fraction of pulses intercepted |
| `qkd_results.json` | Numbers at 10, 25, 50, 80 and 100 km, plus the intercept-resend analysis |

Sanity check: the defaults give μ_opt ≈ 0.47–0.48, 1.51 kbit/s at 25 km, and a maximum distance of 142 km.

Key consumption per edge–cloud synchronization, κ:

- **AES mode:** 256 bits.
- **One-time-pad mode:** 512 bits. This covers a 32-byte template, a 16-byte identifier and a 128-bit Wegman–Carter authentication key.

You can change parameters on the command line, for example `--f-rep 1e9` for a GHz-clocked source. Cite a source for any parameter you change.

### Running everything on Colab

Open `qbiofuse_colab.ipynb` and run the cells from top to bottom; a T4 GPU speeds up fingerprint extraction. Intermediate files are saved to `MyDrive/qbiofuse`, so you can resume after a disconnect.

## Limitations

- The QKD results come from an asymptotic model. They include no finite-key effects and no physical testbed.
- The biometric evaluation uses chimeric users, because no public dataset pairs faces and fingerprints from the same subjects.
- LFW may overlap ArcFace's training identities, so the face results are likely optimistic.
- FRR at FAR = 0.1% rests on about 52 impostor comparisons per pairing, so it is noisy.

## Citation

```
@inproceedings{verma_qbiofuse,
  author = {Palak Verma and Prantik Biswas and Yogita Chhabra and Harkeerat Kaur},
  title  = {Q-BioFuse: A Tiered Quantum-Safe Framework for Multimodal Biometric
            Authentication in Edge-IoT Networks},
  year   = {2026}
}
```
