"""Own temporary GCS datasets by test and CI job.

Run ``python -m tests.remote_datasets`` after pytest to remove the job's
remaining datasets. Both LUXONISML_BUCKET and LUXONISML_TEST_RUN_ID must
be set; cleanup never targets the shared offline/datasets directory.
"""

import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from uuid import uuid4

from luxonis_ml.utils import LuxonisFileSystem


def run_prefix(run_id: str) -> str:
    """Keep cleanup inside one explicitly named test run."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_id):
        raise ValueError(f"Invalid test run ID: {run_id!r}")
    return f"ci/luxonis-ml/{run_id}"


def _delete_prefix(bucket: str, prefix: str) -> None:
    fs = LuxonisFileSystem(f"gcs://{bucket}/{prefix}")
    if fs.exists():
        fs.delete_dir(allow_delete_parent=True)


@contextmanager
def temporary_dataset_team(bucket: str, run_id: str) -> Iterator[str]:
    """Remove every dataset a test creates, even if creation fails."""
    team_id = f"{run_prefix(run_id)}/{uuid4().hex}"
    try:
        yield team_id
    finally:
        _delete_prefix(bucket, team_id)


def cleanup_test_run(bucket: str, run_id: str) -> None:
    """Remove only this job's datasets, including interrupted tests."""
    _delete_prefix(bucket, run_prefix(run_id))


if __name__ == "__main__":
    cleanup_test_run(
        os.environ["LUXONISML_BUCKET"], os.environ["LUXONISML_TEST_RUN_ID"]
    )
