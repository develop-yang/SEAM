# SEAM

**Semantic Enrichment through Cluster-Aware Metric Learning for Mixed-Data Clustering**

SEAM combines value-level semantic descriptions with statistical neighborhood agreement. A provisional partition guides consensus calibration, and contrastive encoder training supplies a semantic residual whose contribution is controlled by a learned gate. SEAM-A uses the same learned representation and affinity with an anchor-based partitioning stage.

## Quick start

Use Python 3.10 or later. From the repository root, install the package and run the Dermatology (DE) example.

```bash
python -m pip install -e .
python examples/demo.py
```

The first run downloads the sentence encoder `sentence-transformers/all-mpnet-base-v2` at the revision defined in `seam/encoder.py`. The supplied descriptions are already generated, so the example needs no LLM API key. Encoder training runs on CUDA when available and otherwise uses the CPU.

To use an existing local model and save predictions, run

```bash
python examples/demo.py \
  --model-path /absolute/path/to/all-mpnet-base-v2 \
  --device cuda --output demo_output
```

Install a PyTorch build appropriate for your hardware if the default installation does not provide CUDA support. CPU execution is supported but encoder training takes longer.

## DE example

The example reads `examples/data/dermatology.data`, removes the eight rows with missing age values, and uses the remaining 358 records. Age is grouped into four intervals for value-description lookup. The feature order follows the accompanying UCI dataset documentation. Per-sample reference labels are used only to report ARI, NMI, and ACC after clustering. The number of clusters is supplied as six.

The example encodes the supplied four-perspective descriptions, trains the value encoder for three epochs, and then learns the consensus coefficient and residual gate for 30 steps. Predictions are computed from raw inputs during the run. No saved predictions, trained parameters, or embedding archives are needed.

```text
examples/data/
  dermatology.data                 original UCI table
  dermatology.names                original dataset documentation
  dermatology_descriptions.json    supplied Claude value descriptions
```

Dataset attribution and preprocessing details are in [examples/data/README.md](examples/data/README.md).

## Using SEAM and SEAM-A

The input preparation and encoder training functions are separate from metric fitting. `SEAM.fit` consumes the resulting `SemanticInputs`; it does not train a sentence encoder implicitly. `examples/demo.py` shows the complete preparation and fitting sequence.

After preparing `inputs`, both estimators can be used directly.

```python
from seam import SEAM, SEAMA

seam = SEAM(n_clusters=6, random_state=42)
labels = seam.fit_predict(inputs)

seam_a = SEAMA(n_clusters=6, n_anchors=30, random_state=42)
anchor_labels = seam_a.fit_predict_from_affinity(seam.embedding_, seam.affinity_)
```

Alternatively, `SEAMA(...).fit_predict(inputs)` fits the metric and performs only the anchor readout at the final partitioning stage. No separate SEAM-A example or private experiment configuration is required.

An integer `n_anchors` requests a fixed budget. The optional value `"sqrt_n"` requests `ceil(sqrt(n))`. The effective count is bounded to `[K + 2, n - 1]`, where `K` is the supplied cluster count, because the truncated SVD retains `K + 1` components. At least `K + 3` samples are required. The resolved count and selected indices are available as `n_anchors_` and `anchor_indices_`.

## Implementation scope

This repository provides a dense reference implementation of the trainable framework. It includes value-level contrastive training, statistical neighborhood fusion, cluster-aware consensus, learned consensus absorption, gated residual adaptation, and both partitioning methods. The statistical branch standardizes one-hot encodings of the supplied feature symbols. Continuous attributes therefore require explicit preprocessing before `SemanticInputs.from_value_cache`; the DE example uses the age intervals described above.

Graph sparsification selects its threshold from the initial affinity and retains that threshold for SEAM's final partition. SEAM-A selects anchors from the learned embedding, extracts their learned affinity submatrix, and uses a Gaussian sample-to-anchor projection followed by truncated SVD and k-means.

The anchor stage reduces the size of the final spectral problem. Metric fitting in this implementation still constructs full sample-by-sample affinities and consensus matrices, so end-to-end memory remains quadratic in the sample count. SEAM-A is not an end-to-end matrix-free Nyström implementation. Large-data experiment schedulers, dataset-specific sparse branches, and benchmark caches are outside this repository. The example illustrates the framework and is not a complete reproduction script for every reported benchmark.

## Descriptions and prompts

`descriptions/` contains the supplied Claude JSON mappings for all 22 datasets. `descriptions/manifest.json` records their entry counts, hashes, and available provenance. Exact Claude model versions were not recorded in the source mappings. The DE example uses the same mapping as `descriptions/Dermatology.json`. Some source catalogs retain unused target-field descriptions. Cache construction selects only the keys generated from the supplied input feature columns.

`prompts.md` contains reusable dataset-specific templates. Replace `{{feature_value_pairs}}` with the input keys and feature-value records. The code expects a JSON object mapping each exact input key to a string containing the `[CORE]`, `[INDICATOR]`, `[PATTERN]`, and `[DISTINCTION]` sections. Missing sections are masked. Keep reference labels out of description inputs and model fitting.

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
pyproject.toml
requirements.txt
LICENSE
```

## License

Source code is distributed under the MIT license. The bundled Dermatology data retains its original attribution and license. See [examples/data/README.md](examples/data/README.md).
