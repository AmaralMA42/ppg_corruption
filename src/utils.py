import json
from dataclasses import asdict
from datetime import datetime

import numpy as np
from payoff_observables import social_payoff

def make_run_id():
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

def config_metadata(cfg, experiment, **extra):
    metadata = asdict(cfg)
    metadata["experiment"] = experiment
    metadata["passos_media"] = cfg.passos_media
    metadata.update(extra)
    return metadata

def save_npz_result(cfg, category, name, metadata=None, **arrays):
    output_dir = cfg.data_dir / "processed" / category
    output_dir.mkdir(parents=True, exist_ok=True)

    run_id = make_run_id()
    filename = output_dir / f"{name}_{run_id}.npz"
    payload = dict(arrays)
    metadata = dict(metadata or {})
    metadata["created_at"] = run_id
    metadata["category"] = category
    metadata["filename"] = filename.name
    if 'estrat_t' in payload and 'payavg_t' in payload:
        presence = payload['estrat_t'] > 0
        payload['payoff_presence_t'] = presence
        payload['social_payoff_t'] = social_payoff(payload['estrat_t'], payload['payavg_t'])
    metadata['conditional_payoff_absence'] = 'NaN; reductions exclude absent observations'
    metadata['conditional_payoff_uncertainty'] = 'SEM requires at least two present replicas'
    payload["metadata"] = json.dumps(metadata, ensure_ascii=True)

    if getattr(cfg, "compress_output", False):
        np.savez_compressed(filename, **payload)
    else:
        np.savez(filename, **payload)
    return filename

def load_npz_result(path):
    data = np.load(path, allow_pickle=False)
    metadata = json.loads(data["metadata"].item()) if "metadata" in data.files else {}
    arrays = {key: data[key] for key in data.files if key != "metadata"}
    return arrays, metadata
