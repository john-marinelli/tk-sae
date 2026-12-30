import torch
import torch.nn.functional as F

from .embeddings import EmbeddingDataset
from .sae import TopKSAE


def train_top_k_sae(
    sae: TopKSAE,
    ds: EmbeddingDataset,
    epochs: int,
    lr: float = 1e-3,
    device: str = "cuda",
) -> TopKSAE:

    with torch.no_grad():
        sae.b_dec.copy_(ds.mean)

    opt = torch.optim.AdamW(sae.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        total_mse = 0.0

        for (batch,) in ds.loader:
            batch = batch.to(device)
            xh, _ = sae(batch)

            loss = F.mse_loss(xh, batch)

            opt.zero_grad()
            loss.backward()
            opt.step()
            sae.normalize_decoder()

            total_mse += loss.item() * len(batch)

        if epoch % 5 == 0 or epoch == 1:
            avg_mse = total_mse / ds.n_embeds
            print(
                f"Epoch {epoch:2d} | MSE: {avg_mse:.4f} | Explained Variance: {1 - avg_mse / ds.var:.3f}"
            )

    return sae
