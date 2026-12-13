import argparse
import gc
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from seam import SEAM, SemanticInputs
from seam.data import load_dermatology
from seam.encoder import (
    DEFAULT_MODEL, DEFAULT_MODEL_REVISION, build_value_cache,
    load_sentence_encoder, train_value_encoder,
)
from seam.metrics import clustering_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', default=DEFAULT_MODEL,
                        help='A local SentenceTransformer directory or Hugging Face model ID')
    parser.add_argument('--revision', default=DEFAULT_MODEL_REVISION,
                        help='Model revision, used for a Hugging Face ID')
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--output', type=Path, help='Save predictions and JSON summaries')
    parser.add_argument('--seed', type=int, default=42, help='Training and partitioning seed')
    parser.add_argument('--description-file', type=Path,
                        help='Optional DE value-description JSON, e.g. descriptions/Dermatology.json')
    args = parser.parse_args()
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    torch.set_num_threads(4)
    data_dir = Path(__file__).resolve().parent / 'data'
    data = load_dermatology(data_dir / 'dermatology.data')
    description_path = args.description_file or data_dir / 'dermatology_descriptions.json'
    description_bytes = description_path.read_bytes()
    descriptions = json.loads(description_bytes.decode('utf-8-sig'))

    print(f"SEAM DE demo | {len(data['features_for_sec'])} samples | {device}", flush=True)
    print('Encoding the supplied value descriptions...', flush=True)
    encoder = load_sentence_encoder(args.model_path, device, revision=args.revision)
    cache = build_value_cache(encoder, data['features_for_sec'], data['feature_names'],
                              descriptions, device=device)
    del encoder
    gc.collect()
    if device.startswith('cuda'):
        torch.cuda.empty_cache()
    print('Training the value encoder for three epochs...', flush=True)
    initial, snapshots, encoder_trace = train_value_encoder(
        args.model_path, cache, descriptions, data['feature_names'],
        device=device, seed=args.seed, revision=args.revision,
    )
    print('Building the initial partition and learning the SEAM metric...', flush=True)
    inputs = SemanticInputs.from_value_cache(
        cache, data['features_for_sec'], 6, initial, snapshots, random_state=args.seed,
    )
    model = SEAM(n_clusters=6, random_state=args.seed, device=device)
    prediction = model.fit_predict(inputs)
    scores = clustering_scores(data['target'], prediction)
    print('ARI {ARI:.6f}  NMI {NMI:.6f}  ACC {ACC:.6f}'.format(**scores))
    print(f'Consensus weight {model.consensus_weight_:.6f}  Residual gate {model.gate_:.6f}')
    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=True)
        np.savetxt(args.output / 'predictions.csv', prediction, fmt='%d',
                   header='cluster', comments='')
        summary = {'dataset': 'Dermatology', 'samples': len(prediction),
                   'clusters': 6, 'seed': args.seed,
                   'encoder_mode': 'trained from raw data and JSON',
                   'encoder_epochs': len(snapshots),
                   'encoder_optimizer_steps': sum(row['optimizer_batches'] for row in encoder_trace),
                   'description_file': description_path.name,
                   'description_sha256': hashlib.sha256(description_bytes).hexdigest(),
                   **scores, 'consensus_weight': model.consensus_weight_, 'gate': model.gate_}
        traces = {'encoder': encoder_trace, 'consensus': model.consensus_trace_,
                  'gate': model.gate_trace_}
        (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
        (args.output / 'optimization_traces.json').write_text(json.dumps(traces, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
