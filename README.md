# GeoSpOT

Measure distances between geographic domains (OT, MMD, FID, cosine, geodesic) using content
(BERT, ResNet50) and location (GeoCLIP, SatCLIP) embeddings, and test whether they predict
cross-domain transfer and help select pretraining data for a target domain.

Datasets: GeoYFCC-Text (`geoyfcc_text`), GeoYFCC-Image (`geoyfcc_image`), FMoW (`fmow`).

## Setup

```bash
conda create -n geospot python=3.10 && conda activate geospot
pip install -r requirements.txt
```

Put each dataset under `./data/<dataset>/`; see `datasets/<dataset>/README.md` for download steps.
Every script takes `--data_dir` (or `--data-root`) and `--help`.

## Pipeline

The scripts in `experiments/` are numbered in run order. The main steps:

| Step | Script | Entry point |
|---|---|---|
| Pretrain on each domain | `01`–`03` | `src/training/pretrain_by_domain.py` |
| Zero-shot eval across domains | `04` | `src/evaluation/zeroshot_test_eval.py` |
| Compute embeddings | `05` | `src/data/embeddings/embeddings.py` |
| Domain distances | `06`, `07`, `09`–`11`, `13`, `14`, `16`, `17` | `src/distances/*.py` |
| Pretrain on selected domains | `07`, `12`, `18` | `src/training/pretrain_by_domain_subset.py` |
| Eval subset-selected models | `15`, `19` | `src/evaluation/zeroshot_test_eval_subset_grid.py` |
| Few-shot transfer | `08` | `src/evaluation/fewshot/` |

Plots and tables are built from `results/` by the scripts in `plot/`.

## Examples

```bash
# Pretrain on domain 5, then evaluate zero-shot on domains 0-4
python src/training/pretrain_by_domain.py --pretrain_domain 5 --model_seed 48329
python src/evaluation/zeroshot_test_eval.py --pretrain_domain 5 --target_domains 0 1 2 3 4

# BERT embeddings, then OT distances from domain 5 to every domain
python src/data/embeddings/embeddings.py --split train --model_type bert_singlelabel \
  --output_dir ./data/geoyfcc_text/embeddings
python src/distances/ot_distance.py --embedding-type bert --source-domain-idx 5 \
  --normalize-cost max_per_domain

# Pretrain on the 5 domains closest (by OT) to target domain 5
python src/training/pretrain_by_domain_subset.py --model_data_seed 48329 --tgt_domain 5 \
  --num_domains 5 --domain_selection_method ot --ot_embedding_type bert
```
