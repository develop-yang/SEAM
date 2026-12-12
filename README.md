# SEAM

**Semantic Enrichment through Cluster-Aware Metric Learning for Mixed-Data Clustering**

SEAM combines enriched semantic representations with statistical neighborhood agreement, calibrates multi-view consensus using a provisional partition, and learns a gate for the adapted semantic residual.

## Quick start

Use Python 3.10 or later. From the repository root:

```bash
pip install -e .
python examples/demo.py
```

To use an existing local model and save predictions:

```bash
python examples/demo.py \
  --model-path /absolute/path/to/all-mpnet-base-v2 \
  --device cuda --output demo_output
```

## Data

```text
examples/data/
  dermatology.data                 original table
  dermatology.names                original dataset documentation
  dermatology_descriptions.json    our tagged value descriptions
```

## Layout

```text
seam/
  data.py            Dermatology loader and preprocessing
  encoder.py         description encoding and value-level encoder training
  representation.py semantic aggregation
  graph.py           neighborhood fusion, REQ and spectral partitioning
  consensus.py       multi-view consensus and cluster-aware calibration
  model.py           SEAM estimator and metric learning
  anchor.py          SEAM-A anchor selection and projected readout
  inputs.py          model input interface
  metrics.py         clustering evaluation
examples/demo.py
descriptions/        Claude description JSON files and source manifest
prompts.md           reusable dataset prompt templates
requirements.txt
LICENSE
```

Source code uses the MIT license. 
