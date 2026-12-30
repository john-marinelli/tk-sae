import torch
import torch.nn.functional as F
from huggingface_hub import PyTorchModelHubMixin
from torch import nn


class TopKSAE(nn.Module, PyTorchModelHubMixin):
    def __init__(self, d_model: int, d_sae: int, k: int) -> None:
        super().__init__()
        self.k = k
        self.b_dec = nn.Parameter(torch.zeros(d_model))
        self.W_enc = nn.Parameter(torch.empty(d_sae, d_model))
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.W_dec = nn.Parameter(torch.empty(d_sae, d_model))

        nn.init.kaiming_uniform_(self.W_enc)

        with torch.no_grad():
            self.W_dec.copy_(F.normalize(self.W_enc, dim=-1))

    def encode(self, x) -> torch.Tensor:
        p = F.relu(F.linear(x - self.b_dec, self.W_enc, self.b_enc))
        tk, ti = torch.topk(p, self.k, dim=-1)
        z = torch.zeros_like(p)
        z.scatter_(-1, ti, tk)

        return z

    def decode(self, z) -> torch.Tensor:
        return z @ self.W_dec + self.b_dec

    def forward(self, x) -> tuple[torch.Tensor, torch.Tensor]:  # ty: ignore
        z = self.encode(x)
        xh = self.decode(z)

        return xh, z

    @torch.no_grad()
    def normalize_decoder(self):
        self.W_dec.data = F.normalize(self.W_dec.data, dim=-1)
