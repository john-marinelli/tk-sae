import torch

from .args import parse_args
from .embeddings import load_embedding_dataset
from .sae import TopKSAE
from .train import train_top_k_sae


def main() -> None:
    args = parse_args()

    ds = load_embedding_dataset(
        args.model_id, args.embedding_file, args.batch_size, args.shuffle, args.device
    )

    d_sae = args.d_sae if args.d_sae is not None else args.expansion * ds.d_model

    if args.k > d_sae:
        raise SystemExit(f"k={args.k} must not exceed d_sae={d_sae}")

    print(
        f"Training TopK SAE (k={args.k}, d_model={ds.d_model}, d_sae={d_sae}) "
        f"on {args.model_id} embeddings"
    )

    sae = TopKSAE(d_model=ds.d_model, d_sae=d_sae, k=args.k)

    sae = train_top_k_sae(
        sae,
        ds,
        epochs=args.epochs,
        lr=args.lr,
        device=args.device,
    )
    sae = sae.to("cpu")

    if args.save:
        c = f"{args.sae_name}.pt"
        out_path = c if args.out_dir is None else f"{args.out_dir}/{c}"
        torch.save(sae.state_dict(), out_path)
        print(f"Saved {out_path}")

    if args.push:
        repo_id = f"{args.username}/{args.sae_name}"
        sae.push_to_hub(repo_id=repo_id)
        print(f"Pushed {repo_id}")


if __name__ == "__main__":
    main()
