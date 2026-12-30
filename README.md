# tk-sae

Very simple TopK sparse auto-encoder training CLI that defaults to training on input embeddings when provided a Hugging Face model ID.
Created this because I had the need for an SAE trained on input embeddings and want to iterate. It can also take a file of
hidden states or embeddings.

## Installation

```bash
uv tool install git+https://github.com/john-marinelli/tk-sae.git
```


## Usage

From a model's input embeddings with default hyperparameters:
```
tk-sae --sae-name gemma3-1b-input-sae --model-id google/gemma-3-1b-it
```

Using custom hyperparameters from a file of embeddings:
```
tk-sae --sae-name my-sae --e-file embeddings.safetensors -k 64 --d-sae 8192 --epochs 50 --lr 3e-4
```

## Args

- One of `--model-id` or `--e-file` is necessary
- `--username` is required if pushing to Hugging Face

### Required
- `--sae-name NAME` — name of the SAE. Used for the output file and the HF repo name.

### Input — pick exactly one
- `--model-id ID` — HF model to load input embeddings from, e.g. `google/gemma-3-1b-it`
- `--e-file FILE` — file to load embeddings from. Formats: `.safetensors`, `.npy`, `.npz`, `.csv`, `.parquet`

### SAE settings
- `-k N`, `--k N` — number of active latents per embedding. Default: 32
- `--d-sae N` — SAE width. Default: expansion × d_model
- `--expansion N` — SAE width as a multiple of d_model, used when `--d-sae` is not set. Default: 8

### Training
- `--batch-size N` — default: 4096
- `--epochs N` — default: 20
- `--lr FLOAT` — learning rate. Default: 0.001
- `--device DEV` — default: `cuda`
- `--shuffle` / `--no-shuffle` — shuffle training data. Default: on

### Output
- `--save` / `--no-save` — save the SAE as `<sae-name>.pt` in the current directory. Default: on
- `--push` — push the SAE to the HF Hub. Default: off
- `--username NAME` — HF username, pushed to `<username>/<sae-name>`. Required when using `--push`

- `-h`, `--help` — show all arguments
