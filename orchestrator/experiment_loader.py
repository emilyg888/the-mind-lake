"""Load and validate experiment YAML files."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import ValidationError

from schemas import Experiment


def load_experiment(path: str | Path) -> Experiment:
    """Load an experiment YAML file and validate it against the schema.

    Args:
        path: Path to the experiment YAML file.

    Returns:
        A validated `Experiment` instance.

    Raises:
        FileNotFoundError: If the path does not exist.
        pydantic.ValidationError: If the YAML does not match the schema.
        yaml.YAMLError: If the file is not valid YAML.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Experiment file not found: {p}")

    with p.open("r") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError(
            f"Experiment YAML must be a mapping at top level, got {type(raw).__name__}"
        )

    try:
        return Experiment(**raw)
    except ValidationError as e:
        raise ValidationError.from_exception_data(
            title=f"Invalid experiment: {p}",
            line_errors=e.errors(),  # type: ignore[arg-type]
        ) from e
