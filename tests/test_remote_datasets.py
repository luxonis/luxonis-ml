import os
import subprocess
import sys
from pathlib import Path

import pytest

from luxonis_ml.data import BucketStorage, LuxonisDataset
from luxonis_ml.utils import LuxonisFileSystem

from .remote_datasets import cleanup_test_run, run_prefix


@pytest.mark.parametrize("team_id", ["offline", "ci/luxonis-ml/manual"])
def test_remote_datasets_require_a_cleanup_fixture(
    monkeypatch: pytest.MonkeyPatch, team_id: str
):
    def forbid_storage_access(*_args, **_kwargs) -> None:
        pytest.fail("Unowned dataset reached storage")

    monkeypatch.setattr(LuxonisFileSystem, "__init__", forbid_storage_access)
    monkeypatch.setenv("LUXONISML_BUCKET", "test-bucket")
    with pytest.raises(pytest.fail.Exception, match="must use"):
        LuxonisDataset(
            "unowned", bucket_storage=BucketStorage.GCS, team_id=team_id
        )


@pytest.mark.parametrize("override", ["bucket", "team", "storage"])
def test_remote_datasets_reject_overrides_of_owned_storage(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    override: str,
):
    original_init = LuxonisFileSystem.__init__

    def local_transport(self: LuxonisFileSystem, path: str) -> None:
        assert path.startswith("gcs://test-bucket/ci/luxonis-ml/")
        original_init(self, str(tmp_path / path.removeprefix("gcs://")))

    monkeypatch.setattr(LuxonisFileSystem, "__init__", local_transport)
    monkeypatch.setenv("LUXONISML_BUCKET", "test-bucket")
    request.getfixturevalue("gcs_datasets")

    if override == "bucket":
        monkeypatch.setenv("LUXONISML_BUCKET", "other-bucket")
    team_id = "ci/luxonis-ml/manual" if override == "team" else None
    storage = BucketStorage.S3 if override == "storage" else BucketStorage.GCS
    with pytest.raises(pytest.fail.Exception, match="must use"):
        LuxonisDataset("unowned", bucket_storage=storage, team_id=team_id)


@pytest.mark.parametrize(
    "run_id", ["", ".", "..", "../offline", "a/b", "a*", "/"]
)
def test_cleanup_rejects_paths_in_run_ids(run_id: str):
    with pytest.raises(ValueError, match="Invalid test run ID"):
        cleanup_test_run("test-bucket", run_id)


def test_job_cleanup_is_repeatable_and_keeps_other_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    original_init = LuxonisFileSystem.__init__

    def local_transport(self: LuxonisFileSystem, path: str) -> None:
        assert path.startswith("gcs://test-bucket/ci/luxonis-ml/")
        original_init(self, str(tmp_path / path.removeprefix("gcs://")))

    monkeypatch.setattr(LuxonisFileSystem, "__init__", local_transport)
    root = tmp_path / "test-bucket"
    own = root / run_prefix("job-123") / "partial" / "datasets" / "test_1"
    other = root / run_prefix("job-123-other") / "datasets" / "test_2"
    shared = root / "offline" / "datasets" / "real_dataset"
    for path in [own, other, shared]:
        path.mkdir(parents=True)
        (path / "metadata.json").write_text("incomplete upload")

    cleanup_test_run("test-bucket", "job-123")
    cleanup_test_run("test-bucket", "job-123")

    assert not own.exists()
    assert (other / "metadata.json").read_text() == "incomplete upload"
    assert (shared / "metadata.json").read_text() == "incomplete upload"


@pytest.mark.parametrize(
    ("mode", "test_name", "exit_code"),
    [
        ("success", "test_remove_duplicates_skips_a_clean_dataset", 0),
        (
            "corrupt-metadata",
            "test_remove_duplicates_skips_a_clean_dataset",
            0,
        ),
        ("clone-failure", "test_clone_dataset", 1),
        ("delete-failure", "test_remove_duplicates_skips_a_clean_dataset", 1),
        ("only-local", "test_dataset_push_pull", 0),
    ],
)
def test_real_dataset_tests_clean_up_after_themselves(
    tmp_path: Path, mode: str, test_name: str, exit_code: int
):
    """Exercise pytest teardown with real dataset writes and a local GCS transport."""
    (tmp_path / "cleanup_probe.py").write_text(
        """
import os
from pathlib import Path

import pytest

from luxonis_ml.data import LuxonisDataset
from luxonis_ml.utils import LuxonisFileSystem

ROOT = Path(os.environ["PROBE_ROOT"])
MODE = os.environ["PROBE_MODE"]
original_init = LuxonisFileSystem.__init__
original_clone = LuxonisDataset.clone
original_delete = LuxonisFileSystem.delete_dir


def local_transport(self, path, **kwargs):
    if path.startswith(("gcs://", "gs://")):
        assert MODE != "only-local", "Local tests must not access GCS"
        assert path.startswith("gcs://test-bucket/ci/luxonis-ml/")
        path = str(ROOT / path.removeprefix("gcs://"))
    original_init(self, path, **kwargs)


def failed_clone(self, *args, **kwargs):
    original_clone(self, *args, **kwargs)
    raise AssertionError("Injected failure after uploading clone")


def failed_delete(self, *args, **kwargs):
    if str(self._path).startswith(str(ROOT)):
        raise PermissionError("Injected cleanup failure")
    return original_delete(self, *args, **kwargs)


def pytest_configure():
    LuxonisFileSystem.__init__ = local_transport
    if MODE == "clone-failure":
        LuxonisDataset.clone = failed_clone
    if MODE == "delete-failure":
        LuxonisFileSystem.delete_dir = failed_delete


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call():
    yield
    if MODE == "corrupt-metadata":
        for path in ROOT.rglob("metadata.json"):
            path.write_text("interrupted metadata upload")
""",
        encoding="utf-8",
    )
    test_file = Path(__file__).parent / "test_data" / "test_dataset.py"
    node_id = f"{test_file}::{test_name}"
    if mode != "only-local":
        node_id += "[BucketStorage.GCS]"
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-p",
        "cleanup_probe",
        node_id,
        "-o",
        "addopts=",
        "-q",
    ]
    if mode == "only-local":
        command.append("--only-local")
    cloud = tmp_path / "cloud"
    result = subprocess.run(
        command,
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(tmp_path),
            "LUXONISML_BUCKET": "test-bucket",
            "LUXONISML_TEST_RUN_ID": "regression-test",
            "LUXONIS_TELEMETRY_ENABLED": "false",
            "PROBE_ROOT": str(cloud),
            "PROBE_MODE": mode,
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    output = result.stdout + result.stderr
    assert result.returncode == exit_code, output
    remaining = [path for path in cloud.rglob("*") if path.is_file()]
    if mode == "delete-failure":
        assert "Injected cleanup failure" in output
        assert "1 passed, 1 error" in output
        assert remaining
    else:
        assert not remaining, output
    if mode == "clone-failure":
        assert "Injected failure after uploading clone" in output
    if mode == "only-local":
        assert "1 skipped" in output
