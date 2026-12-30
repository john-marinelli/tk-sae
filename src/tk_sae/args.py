import sys
from typing import Self

from pydantic import Field, ValidationError, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)


class Args(BaseSettings):
    """Train a TopK SAE on a model's input embeddings or provided embeddings."""

    model_config = SettingsConfigDict(
        cli_parse_args=True,
        cli_implicit_flags="toggle",
        cli_exit_on_error=True,
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Ignore env vars
        return (init_settings,)

    username: str | None = Field(
        default=None,
        description="Hugging Face username. Required when --push is set",
    )
    sae_name: str = Field(
        alias="sae-name",
        description="Name of the SAE. Used for the HF repo id and the local checkpoint file",
    )
    model_id: str | None = Field(
        default=None,
        alias="model-id",
        description="Hugging Face model id to load input embeddings from",
    )
    embedding_file: str | None = Field(
        default=None, alias="e-file", description="File to load embeddings from."
    )

    k: int = Field(
        default=32,
        gt=0,
        description="Number of active latents kept per embedding",
    )
    expansion: int = Field(
        default=8,
        ge=1,
        description="SAE width as a multiple of d_model when --d-sae is omitted",
    )
    d_sae: int | None = Field(
        default=None,
        gt=0,
        alias="d-sae",
        description="SAE width; overrides --expansion (default: expansion * d_model)",
    )

    batch_size: int = Field(
        default=4096,
        gt=0,
        alias="batch-size",
        description="Training batch size",
    )
    epochs: int = Field(
        default=20,
        gt=0,
        description="Number of training epochs",
    )
    lr: float = Field(
        default=1e-3,
        gt=0,
        description="AdamW learning rate",
    )
    device: str = Field(
        default="cuda",
        description="Device to train on",
    )
    shuffle: bool = Field(default=True, description="Shuffle data when training")

    save: bool = Field(
        default=True,
        description="Save the trained SAE to <sae-name>.pt (disable with --no-save)",
    )
    out_dir: str | None = Field(
        default=None,
        alias="out-dir",
        description="Directory to save SAE to at <out-dir>/<sae-name>.pt",
    )
    push: bool = Field(
        default=False,
        description="Push the trained SAE to the Hugging Face Hub as <username>/<sae-name> (requires --username)",
    )

    @model_validator(mode="after")
    def username_required_for_push(self) -> Self:
        if self.push and not self.username:
            raise ValueError("--username is required when --push is set")

        if self.model_id is None and self.embedding_file is None:
            raise ValueError("Either --model-id or --e-file is required.")

        if self.model_id is not None and self.embedding_file is not None:
            raise ValueError("Only one of --model-id or --e-file can be provided.")

        return self


def parse_args() -> Args:
    try:
        return Args()
    except ValidationError as e:
        for error in e.errors():
            loc = ".".join(map(str, error["loc"]))
            msg = error["msg"].removeprefix("Value error, ")
            print(f"error: {f'{loc}: ' if loc else ''}{msg}", file=sys.stderr)
        raise SystemExit(2) from None
