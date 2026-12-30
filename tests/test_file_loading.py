import numpy as np
import pytest
import torch

from tk_sae.embeddings import _load_file_input_embeddings


@pytest.fixture
def matrix() -> np.ndarray:
    return np.arange(12, dtype=np.float32).reshape(3, 4)


def assert_loaded(path, matrix: np.ndarray) -> None:
    e, d_model, e_mean = _load_file_input_embeddings(str(path), "cpu")

    assert e.shape == matrix.shape
    assert d_model == matrix.shape[1]
    assert e.dtype == torch.float32
    assert e.device.type == "cpu"
    assert torch.allclose(e, torch.from_numpy(matrix))
    assert torch.allclose(e_mean, torch.from_numpy(matrix.mean(axis=0)))


def test_safetensors(tmp_path, matrix):
    from safetensors.torch import save_file

    path = tmp_path / "e.safetensors"
    save_file({"embeddings": torch.from_numpy(matrix)}, str(path))
    assert_loaded(path, matrix)


def test_safetensors_single_tensor(tmp_path, matrix):
    from safetensors.torch import save_file

    path = tmp_path / "e.safetensors"
    save_file({"weight": torch.from_numpy(matrix)}, str(path))
    assert_loaded(path, matrix)


def test_safetensors_ambiguous(tmp_path, matrix):
    from safetensors.torch import save_file

    path = tmp_path / "e.safetensors"
    save_file(
        {"a": torch.from_numpy(matrix), "b": torch.from_numpy(matrix.copy())}, str(path)
    )
    with pytest.raises(ValueError, match="single tensor"):
        _load_file_input_embeddings(str(path), "cpu")


def test_npy(tmp_path, matrix):
    path = tmp_path / "e.npy"
    np.save(path, matrix)
    assert_loaded(path, matrix)


def test_npz(tmp_path, matrix):
    path = tmp_path / "e.npz"
    np.savez(path, embeddings=matrix)
    assert_loaded(path, matrix)


def test_csv(tmp_path, matrix):
    path = tmp_path / "e.csv"
    np.savetxt(path, matrix, delimiter=",")
    assert_loaded(path, matrix)


def test_parquet(tmp_path, matrix):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "e.parquet"
    table = pa.table({f"c{i}": matrix[:, i] for i in range(matrix.shape[1])})
    pq.write_table(table, str(path))
    assert_loaded(path, matrix)


def test_unsupported_extension(tmp_path):
    path = tmp_path / "e.txt"
    path.write_text("not embeddings")
    with pytest.raises(ValueError, match="Unsupported file type"):
        _load_file_input_embeddings(str(path), "cpu")


def test_not_2d(tmp_path):
    path = tmp_path / "e.npy"
    np.save(path, np.arange(5, dtype=np.float32))
    with pytest.raises(ValueError, match="2D"):
        _load_file_input_embeddings(str(path), "cpu")
