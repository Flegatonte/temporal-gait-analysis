**Temporal Gait Analysis**

*Lightweight part-wise temporal self-attention for silhouette-based gait recognition on CASIA-B.*

An experimental deep learning project investigating how spatial body partitioning and explicit temporal modeling contribute to cross-view gait recognition. The proposed architecture combines a compact convolutional backbone, Generalized Mean (GeM) pooling and a shared Transformer encoder to represent motion independently across body regions.

Developed as a collaborative academic research project at Sapienza University of Rome.

**Technical overview**

| Component | Implementation |
| :--- | :--- |
| Input | Grayscale silhouette sequences, 64 × 64 pixels |
| Spatial encoder | Shared residual CNN applied to individual frames |
| Part extraction | Horizontal stripes or three coarse body regions; learnable GeM pooling |
| Temporal encoder | Two-layer, four-head Transformer with a [CLS] token per part |
| Positional encoding | Learned absolute, sinusoidal, periodic, conditional and relative |
| Representation | Concatenated, L2-normalized 128-dimensional part embeddings |
| Optimization | AdamW, cross-entropy and batch-hard triplet loss |
| Sampling | Identity-balanced P × K batches |
| Evaluation | Cross-view retrieval, Rank-1 and Rank-5 accuracy |

**Architecture**

```text
Silhouette sequence (30 × 64 × 64)
         │
         ▼
Frame-level residual CNN
         │
         ▼
Horizontal partitioning + GeM pooling
         │
         ▼
Shared temporal Transformer (one sequence per part)
         │
         ▼
Part-wise [CLS] embeddings + BNNeck
         │
         ├── Training: identity classification + metric learning
         └── Inference: concatenation + L2 normalization
```

The design factorizes spatial and temporal processing rather than aggregating the complete sequence into a single spatial feature map. Each body region retains its own temporal representation, with the Transformer weights shared across regions.

**Experimental protocol**

The target benchmark is the CASIA-B Large Training (LT-74) protocol: 74 training identities (001–074), 50 test identities (075–124), 11 camera viewpoints and three walking conditions.

| Role | Sequences |
| :--- | :--- |
| Gallery | NM-01 to NM-04 |
| Normal walking (NM) | NM-05, NM-06 |
| Carrying a bag (BG) | BG-01, BG-02 |
| Clothing variation (CL) | CL-01, CL-02 |

Training uses random contiguous 30-frame clips, identity-balanced batches of 8 identities × 4 sequences, 60 epochs and an initial learning rate of 0.001. The triplet objective is introduced after five warm-up epochs.

At inference, the pipeline supports a central clip (`center_crop`) or multiple 30-frame chunks with embedding fusion (`full_seq`). The implemented evaluator pools gallery sequences from all different views, excludes same-view matches and ranks by cosine similarity. Its sequence-level retrieval scores are not necessarily directly comparable to protocols averaging separate probe/gallery-view pairs.

**Reported results**

The historical project report (Figure 3) documents the following Rank-1 results for 16 horizontal parts:

| Positional encoding | NM | BG | CL | Mean |
| :--- | ---: | ---: | ---: | ---: |
| Learned absolute | 97.81% | 95.79% | 80.27% | 91.29% |
| Conditional | 97.76% | 96.15% | 81.27% | 91.73% |
| Periodic | 97.32% | 95.32% | 81.64% | 91.43% |
| Relative | **98.06%** | **96.57%** | **82.00%** | **92.21%** |

The reported ablation suggests that spatial partitioning has a larger effect than positional encoding choice, particularly under clothing variation. Relative positional encoding achieved the highest mean accuracy among the configurations in that table.

**Reproducibility caveat:** the archived split manifest contains 8,107 training sequences across 74 identities and 3,226 test sequences across only 30 identities (075–104), whereas the report describes 50 test identities. The exact manifest and checkpoints used for the reported experiments are not available here, so the numbers above are historical reported results, not independently reproduced full-protocol benchmarks. Regenerate the split from the complete dataset before evaluating.

**Installation**

Python 3.9+; PyTorch 2.3+; NumPy, OpenCV and tqdm. A CUDA-capable GPU is recommended for training. Install a PyTorch build compatible with your CUDA setup if needed.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

**Dataset preparation**

Obtain the preprocessed CASIA-B silhouette frames separately (e.g. the [dataset used in the original repository](https://www.kaggle.com/datasets/trnquanghuyn/casia-b)), subject to the dataset's access and usage conditions.

```text
CASIA-B/
└── output/
    ├── 001/
    │   ├── nm-01/
    │   │   ├── 000/
    │   │   │   └── *.png
    │   │   └── 018/
    │   └── ...
    └── 124/
```

Generate your own manifest from the complete dataset:

```bash
python -m temporal_gait_analysis.cli make-splits \
  --data-root /path/to/CASIA-B/output \
  --out data/casia_b_splits_lt.json
```

Split generation, training and evaluation now check LT-74 identity coverage, split membership and duplicate paths by default. This is not a guarantee of complete sequence coverage. The explicit `--allow-partial` flag is for development only; results from an incomplete split must not be presented as complete LT-74 measurements.

**Training and evaluation**

```bash
python -m temporal_gait_analysis.cli train \
  --data-root /path/to/CASIA-B/output \
  --split-json data/casia_b_splits_lt.json \
  --part-mode 16 --encoding rpe \
  --num-epochs 60 --device cuda --outdir runs
```

```bash
python -m temporal_gait_analysis.cli test \
  --data-root /path/to/CASIA-B/output \
  --split-json data/casia_b_splits_lt.json \
  --ckpt runs/checkpoints_parts16_rpe/epoch_60.pt \
  --eval-protocol full_seq --device cuda
```

Use `--part-mode 1|2|4|8|16` or `--part-mode corpse` (three body regions) and `--encoding absolute|sinusoidal|cycle|cpe|rpe` for ablation runs. Use `--device cpu` for local checks. See `--help` for command options.

Run the included regression tests after installation:

```bash
python -m unittest discover -s tests -v
```

**Repository structure**

```text
data/                      Archived split manifest
report/                    Research report and presentation
src/temporal_gait_analysis/
├── datasets/              Silhouette loading and P × K sampling
├── models/                CNN, part pooling and temporal encoder
├── training/              Training and metric learning
├── evaluation/            Retrieval and evaluation
├── tools/                 Split generation and validation
└── cli.py                 Experiment entry point
tests/                     Regression tests
pyproject.toml             Package metadata and dependencies
```

**Limitations and documentation**

The experiments are restricted to CASIA-B; cross-dataset generalization was not tested. No pretrained weights or raw silhouette data are distributed. Full retraining requires the complete dataset, hardware and the experimental configuration described in the report.

- [Research report](report/report.pdf) — methodology, ablations, related work and contribution statement.
- [Project presentation](report/presentation.pdf) — experimental motivation and summary.

No explicit software license is included. Dataset and third-party material remain subject to their own terms.
