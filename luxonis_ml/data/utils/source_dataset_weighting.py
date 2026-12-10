"""Map record provenance to relative per-sample loss contributions."""

import math
from collections.abc import Mapping
from typing import Any


class SourceDatasetWeighting:
    """Resolve a loss multiplier without changing sample metadata.

    Default mode gives missing or unlisted sources weight 1.0 and recursively
    averages the weights of direct batch augmentation contributors. This is a
    provenance summary, not an exact decomposition of a mixed sample's loss.
    Strict mode requires a configured source on every record and rejects
    cross-source batch composition, whose separate losses cannot be recovered.
    """

    def __init__(
        self, weights: Mapping[str, float], *, strict: bool = False
    ) -> None:
        """Validate and copy the source mapping.

        Args:
            weights: Nonnegative finite multiplier per nonempty source name.
            strict: Require configured, unambiguous provenance on each sample.

        Raises:
            ValueError: If a name is empty or a weight is negative/nonfinite.

        """
        if any(
            not isinstance(name, str) or not name.strip() for name in weights
        ):
            raise ValueError("Source dataset names must be nonempty strings")
        if any(
            not math.isfinite(value) or value < 0 for value in weights.values()
        ):
            raise ValueError(
                "Source dataset weights must be finite and nonnegative"
            )
        self.weights = dict(weights)
        self.strict = strict

    def _contributors(
        self, metadata: Mapping[str, Any]
    ) -> list[Mapping[str, Any]] | None:
        if not isinstance(metadata, Mapping):
            raise TypeError("Sample metadata must be a mapping")
        contributors = metadata.get("batch_augmentation_metadata")
        if contributors is None:
            return None
        if not isinstance(contributors, list) or not contributors:
            raise ValueError("Invalid batch_augmentation_metadata")
        records = []
        for contributor in contributors:
            if not isinstance(contributor, Mapping) or not isinstance(
                contributor.get("sample_metadata"), Mapping
            ):
                raise TypeError(
                    "Invalid batch augmentation contributor metadata"
                )
            records.append(contributor["sample_metadata"])
        return records

    def sources(self, metadata: Mapping[str, Any]) -> set[str]:
        """Return contributing sources and validate the metadata schema.

        In strict mode a missing source raises immediately. The returned names
        may include unlisted sources, allowing a caller to report all of them
        together before loading images.

        Returns:
            The contributing source names.

        Raises:
            ValueError: If strict mode finds missing provenance.
            TypeError: If the metadata schema is invalid.

        """
        contributors = self._contributors(metadata)
        if contributors is not None:
            return set().union(
                *(self.sources(record) for record in contributors)
            )
        source = metadata.get("source_dataset")
        if source is None or source == "":
            if self.strict:
                raise ValueError(
                    "source_dataset_weights requires a nonempty source_dataset "
                    "in every sample's metadata"
                )
            return set()
        if not isinstance(source, str):
            raise ValueError("source_dataset must be a string")  # noqa: TRY004
        return {source}

    def __call__(self, metadata: Mapping[str, Any]) -> float:
        """Return the sample weight, respecting the configured strict policy."""
        sources = self.sources(metadata)
        if self.strict:
            if len(sources) != 1:
                raise ValueError(
                    "source_dataset_weights cannot weight cross-source batch augmentations: "
                    + ", ".join(sorted(sources))
                )
            unknown = sources - self.weights.keys()
            if unknown:
                raise ValueError(
                    "source_dataset_weights has no configured weight for source_dataset: "
                    + ", ".join(sorted(unknown))
                )
            return self.weights[next(iter(sources))]
        contributors = self._contributors(metadata)
        if contributors is not None:
            return sum(self(record) for record in contributors) / len(
                contributors
            )
        return self.weights.get(metadata.get("source_dataset"), 1.0)
