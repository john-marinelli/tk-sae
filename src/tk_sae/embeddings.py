from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from pyarrow import csv
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForCausalLM


def _load_safetensors(path: str) -> Tensor:
    from safetensors.torch import load_file
    tensors = load_file(path, device="cpu")
    if "embeddings" in tensors:
        e = tensors["embeddings"]
    elif len(tensors) == 1:
        e = next(iter(tensors.values()))
    else:
        raise ValueError(f"Expected a single tensor or an 'embeddings' entry in {path}, found {list(tensors)}")

    return e

def _load_npy(path: str) -> Tensor:
    e = torch.from_numpy(np.load(path))
    return e

def _load_npz(path: str) -> Tensor:
    archive = np.load(path)
    if "embeddings" in archive.files:
        e = torch.from_numpy(archive["embeddings"])
    elif len(archive.files) == 1:
        e = torch.from_numpy(archive[archive.files[0]])
    else:
        raise ValueError(
            f"Expected a single array or an 'embeddings' entry in {path}, found {archive.files}"
        )

    return e

def _load_csv(path: str) -> Tensor:
    t = csv.read_csv(path, read_options=csv.ReadOptions(autogenerate_column_names=True))
    arr = np.column_stack([c.to_numpy() for c in t.columns])
    e = torch.from_numpy(arr)
    return e

def _load_parquet(path: str) -> Tensor:
    t = pq.read_table(path)
    arr = np.column_stack([c.to_numpy() for c in t.columns])
    e = torch.from_numpy(arr)
    return e

LOAD_FUNCS: dict[str, Callable[[str], Tensor]] = {
    ".safetensors": _load_safetensors,
    ".npy": _load_npy,
    ".npz": _load_npz,
    ".csv": _load_csv,
    ".parquet": _load_parquet
}

@dataclass
class EmbeddingDataset:
    d_model: int
    loader: DataLoader
    mean: Tensor
    n_embeds: int
    var: float

def _load_model_input_embeddings(model_id: str, device: str) -> tuple[Tensor, int, Tensor]:
    model = AutoModelForCausalLM.from_pretrained(model_id)
    d_model = model.config.hidden_size
    e = model.model.embed_tokens.weight.detach().clone()
    e_mean = e.mean(dim=0).to(device)
    del model

    return e, d_model, e_mean

def _load_file_input_embeddings(embedding_file: str, device: str) -> tuple[Tensor, int, Tensor]:


    suffix = Path(embedding_file).suffix.lower()

    if suffix not in LOAD_FUNCS:
        raise ValueError(
            f"Unsupported file type '{suffix}'; expected .safetensors, .pt, .pth, .npy, .npz, .csv or .parquet"
        )

    e = LOAD_FUNCS[suffix](embedding_file)
    
    e = e.detach().to(device="cpu", dtype=torch.float32).contiguous()

    if e.ndim != 2:
        raise ValueError(
            f"Expected a 2D [n_embeds, d_model] matrix in {embedding_file}, got shape {tuple(e.shape)}"
        )

    d_model = e.shape[1]
    e_mean = e.mean(dim=0).to(device)

    return e, d_model, e_mean


def load_embedding_dataset(
    model_id: str | None, embedding_file: str | None, batch_size: int, shuffle: bool = True, device: str = "cuda"
) -> EmbeddingDataset:

    if model_id is not None:
        e, d_model, e_mean = _load_model_input_embeddings(model_id, device)
    elif embedding_file is not None:
        e, d_model, e_mean = _load_file_input_embeddings(embedding_file, device)
    else:
        raise ValueError("One of --e-file or --model-id must be provided.")

    dl = DataLoader(TensorDataset(e), batch_size=batch_size, shuffle=shuffle)

    return EmbeddingDataset(
        d_model=d_model,
        loader=dl,
        mean=e_mean,
        n_embeds=len(e),
        var=e.var().item(),
    )
