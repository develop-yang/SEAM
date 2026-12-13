# SEAM

**Semantic Enrichment through Cluster-Aware Metric Learning for Mixed-Data Clustering**

SEAM combines value-level semantic descriptions with statistical neighborhood agreement. A provisional partition guides consensus calibration, and contrastive encoder training supplies a semantic residual whose contribution is controlled by a learned gate. SEAM-A uses the same learned representation and affinity with an anchor-based partitioning stage.

## Quick start

Use Python 3.10 or later. From the repository root, install the package and run the Dermatology (DE) example.

```bash
python -m pip install -e .
python examples/demo.py
```

## Layout

```text
seam/
  data.py            Dermatology loading and preprocessing
  encoder.py         description encoding and value-level encoder training
  representation.py sample-level semantic aggregation
  graph.py           neighborhood fusion, graph selection, and spectral partitioning
  consensus.py       multi-view consensus and cluster-aware calibration
  model.py           SEAM metric fitting
  anchor.py          SEAM-A anchor selection and projected readout
  inputs.py          prepared-input interface
  metrics.py         clustering evaluation
examples/demo.py
descriptions/
prompts.md
requirements.txt
LICENSE
```

## License

Source code is distributed under the MIT license. 
