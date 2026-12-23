import os
import tracemalloc
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from _pytest.fixtures import SubRequest
from pytest_subtests import SubTests

from luxonis_ml.utils.environ import environ
from luxonis_ml.utils.filesystem import (
    _UUID_CHUNK_SIZE,
    LuxonisFileSystem,
    _get_protocol_and_path,
)

URL_PATH = "luxonis-test-bucket/luxonis-ml-test-data/fs_test_data"

PROTOCOLS = ["file", "gcs", "s3"]


@pytest.fixture
def protocol_tempdir(tempdir: Path, request: SubRequest) -> Path:
    protocol = request.getfixturevalue("protocol")
    tempdir = tempdir / protocol
    tempdir.mkdir(parents=True)
    return tempdir


@pytest.fixture
def local_file(protocol_tempdir: Path, randint: int) -> Path:
    file_path = protocol_tempdir / f"file_{randint}.txt"
    file_path.write_text(f"test {randint}")

    return file_path


@pytest.fixture
def local_dir(protocol_tempdir: Path, randint: int) -> Path:
    dir_path = protocol_tempdir / f"dir_{randint}"
    dir_path.mkdir()

    for i in range(5):
        file_path = dir_path / f"file_{i}.txt"
        file_path.write_text(f"file {randint}")

    (dir_path / "nested").mkdir()
    (dir_path / "nested" / "nested_file.txt").write_text(
        f"nested file {randint}"
    )

    return dir_path


@pytest.fixture(params=PROTOCOLS)
def protocol(request: SubRequest) -> str:
    if request.param != "file" and request.config.getoption("--only-local"):
        pytest.skip("This test requires remote storage")
    return request.param


@pytest.fixture
def fs(
    protocol: str,
    python_version: str,
    platform_name: str,
    protocol_tempdir: Path,
) -> LuxonisFileSystem:
    if protocol == "file":
        return LuxonisFileSystem(str(protocol_tempdir))
    url_path = get_platform_specific_url(
        protocol, platform_name, python_version
    )
    return LuxonisFileSystem(url_path)


def _remove_remote(fs: LuxonisFileSystem, name: str) -> None:
    """Delete a remote file or directory, if it is there at all."""
    if not fs.exists(name):
        return
    if fs.is_directory(name):
        fs.delete_dir(name)
    else:
        fs.delete_file(name)


@pytest.fixture
def remote(fs: LuxonisFileSystem) -> Iterator[Callable[[str], str]]:
    """Reserve remote names and remove them once the test is done.

    The ``s3://`` and ``gcs://`` filesystems address a bucket shared by
    every run, on every platform and Python version. Each logical test
    name therefore gets a UUID-backed remote name, which isolates it
    from leftovers and concurrent runs. Repeated reservations of the
    same logical name return the same remote name and clear it before
    use, protecting retries within the test as well.

    Yields:
        A function that takes a logical name and returns its remote
        name, after it deletes whatever is stored under that name.

    """
    reserved: list[str] = []
    names: dict[str, str] = {}

    def reserve(name: str) -> str:
        if name not in names:
            unique_name = f"{name}.{uuid.uuid4().hex}"
            names[name] = unique_name
            reserved.append(unique_name)

        unique_name = names[name]
        _remove_remote(fs, unique_name)
        return unique_name

    yield reserve

    for name in reserved:
        _remove_remote(fs, name)


def test_remote_names_are_cleared_before_use(
    fs: LuxonisFileSystem,
    local_dir: Path,
    randint: int,
    remote: Callable[[str], str],
):
    """Regression test for the shared bucket accumulating uploads.

    Reserving a name has to clear it, not just schedule it for deletion,
    and repeated reservations must resolve to the same UUID-backed
    remote name.

    Files and directories are both covered because they are removed
    through different calls, and a directory left behind by an
    interrupted run is the more likely of the two -- uploads are what
    these tests mostly do.

    Reserving up front, before the leftover is planted, keeps this test
    from leaking the very thing it is testing when an assertion fails.
    """
    file_name = f"leftover_file_{randint}.txt"
    leftover_file = remote(file_name)
    fs.put_bytes(b"leftover", leftover_file)
    assert fs.exists(leftover_file)
    assert remote(file_name) == leftover_file
    assert not fs.exists(leftover_file)

    dir_name = f"leftover_dir_{randint}"
    leftover_dir = remote(dir_name)
    fs.put_dir(local_dir, leftover_dir)
    assert fs.is_directory(leftover_dir)
    assert remote(dir_name) == leftover_dir
    assert not fs.exists(leftover_dir)


def test_file(
    fs: LuxonisFileSystem,
    local_file: Path,
    subtests: SubTests,
    protocol_tempdir: Path,
    remote: Callable[[str], str],
):
    uploaded_file = remote(f"upload_{local_file.name}")
    assert not fs.exists(uploaded_file)

    with subtests.test("upload"):
        fs.put_file(local_file, uploaded_file)
        assert fs.exists(uploaded_file)

    with subtests.test("download"):
        file_path = fs.get_file(
            uploaded_file, protocol_tempdir / f"copy_{uploaded_file}"
        )
        assert file_path.exists()
        assert file_path.read_text(encoding="utf-8") == local_file.read_text(
            encoding="utf-8"
        )

    with subtests.test("delete"):
        fs.delete_file(uploaded_file)
        assert not fs.exists(uploaded_file)


def test_static_file(
    *,
    fs: LuxonisFileSystem,
    local_file: Path,
    protocol_tempdir: Path,
    subtests: SubTests,
    randint: int,
    remote: Callable[[str], str],
):
    file_name = remote(f"static_file_upload_{randint}.txt")
    url = f"{fs._url}/{file_name}"
    with subtests.test("upload"):
        assert not fs.exists(file_name)
        LuxonisFileSystem.upload(local_file, url)
        assert fs.exists(file_name)

    with subtests.test("download"):
        assert fs.exists(file_name)
        file = LuxonisFileSystem.download(url, protocol_tempdir)
        assert file.exists()
        assert file.read_text(encoding="utf-8") == local_file.read_text(
            encoding="utf-8"
        )


def test_directory(
    fs: LuxonisFileSystem,
    local_dir: Path,
    subtests: SubTests,
    protocol_tempdir: Path,
    remote: Callable[[str], str],
):
    with subtests.test("name"):
        uploaded_dir = remote(f"upload_{local_dir.name}_name")
        assert not fs.exists(uploaded_dir)

        fs.put_dir(local_dir, uploaded_dir)
        assert fs.exists(uploaded_dir)
        assert fs.is_directory(uploaded_dir)

        dir_path = fs.get_dir(
            uploaded_dir, protocol_tempdir / f"download_{local_dir.name}_name"
        )
        compare_directories(dir_path, local_dir)

    with subtests.test("list"):
        uploaded_dir = remote(f"upload_{local_dir.name}_list")
        assert not fs.exists(uploaded_dir)

        fs.put_dir([str(p) for p in local_dir.rglob("*.txt")], uploaded_dir)

        assert fs.exists(uploaded_dir)
        assert fs.is_directory(uploaded_dir)

        dir_path = fs.get_dir(
            [f"{uploaded_dir}/file_{i}.txt" for i in range(5)]
            + [f"{uploaded_dir}/nested_file.txt"],
            protocol_tempdir / f"download_{local_dir.name}_list",
        )
        compare_directories(dir_path, local_dir, flat=True)


def test_static_directory(
    *,
    fs: LuxonisFileSystem,
    local_dir: Path,
    protocol_tempdir: Path,
    subtests: SubTests,
    randint: int,
    remote: Callable[[str], str],
):
    dir_name = remote(f"static_dir_upload_{randint}")
    url = f"{fs._url}/{dir_name}"
    with subtests.test("upload"):
        assert not fs.exists(dir_name)
        LuxonisFileSystem.upload(local_dir, url)
        assert fs.exists(dir_name)

    with subtests.test("download"):
        assert fs.exists(dir_name)
        downloaded_dir = LuxonisFileSystem.download(url, protocol_tempdir)
        compare_directories(downloaded_dir, local_dir)


def test_walk_dir(
    fs: LuxonisFileSystem,
    local_dir: Path,
    subtests: SubTests,
    remote: Callable[[str], str],
):
    uploaded_dir = remote(f"dir_upload_{local_dir.name}")

    fs.put_dir(local_dir, uploaded_dir)

    def check_walk(expected: list[str], **kwargs) -> None:
        paths = {
            Path(path).relative_to(Path(uploaded_dir))
            for path in fs.walk_dir(uploaded_dir, **kwargs)
        }
        assert paths == set(map(Path, expected))

    with subtests.test("recursive"):
        check_walk(
            [f"file_{i}.txt" for i in range(5)] + ["nested/nested_file.txt"],
            recursive=True,
            typ="file",
        )

    with subtests.test("all"):
        check_walk(
            [f"file_{i}.txt" for i in range(5)] + ["nested"],
            recursive=False,
            typ="all",
        )

    with subtests.test("directories"):
        check_walk(["nested"], recursive=False, typ="directory")


def test_protocol():
    assert _get_protocol_and_path("foo://bar/baz") == ("foo", "bar/baz")
    assert _get_protocol_and_path("gs://foo/bar") == ("gcs", "foo/bar")
    assert _get_protocol_and_path("local_path/to/file") == (
        "file",
        "local_path/to/file",
    )

    with pytest.raises(ValueError, match="Protocol 'foo://' not supported"):
        LuxonisFileSystem("foo://bar")


def test_fail(tempdir: Path, randint: int):
    file = tempdir / f"file_{randint}.txt"
    file.write_text("test")
    with pytest.raises(ValueError, match="Local filesystem is not allowed"):
        LuxonisFileSystem(str(file), allow_local=False)


def test_mlflow_initialization_failures():
    with pytest.raises(ValueError, match="Using active MLFlow run"):
        LuxonisFileSystem("mlflow://")

    if environ.MLFLOW_TRACKING_URI is not None:  # pragma: no cover
        pytest.skip("MLFLOW_TRACKING_URI is configured in this environment.")
    with pytest.raises(ValueError, match="MLFLOW_TRACKING_URI"):
        LuxonisFileSystem("mlflow://experiment/run")


def test_mlflow_attributes_are_public(tempdir: Path):
    """Regression test for the MLflow attributes becoming private.

    ``experiment_id``, ``run_id``, ``artifact_path`` and
    ``tracking_uri`` are documented as public attributes and are read
    directly by downstream packages -- ``luxonis-train`` uses
    ``fs.experiment_id`` and ``fs.run_id`` in ``Config.get_config`` to
    resolve ``mlflow://<experiment>/<run>/config.yaml`` URLs. Renaming
    them to ``_experiment_id``/``_run_id``/... broke that with an
    ``AttributeError``, so they must stay reachable under their public
    names.

    The non-MLflow half of the test matters just as much: the private
    fields used to be assigned only in the MLflow branch of
    ``__init__``, so the accessors have to be safe (``None``) for every
    other protocol instead of raising.
    """
    fs = LuxonisFileSystem(
        "mlflow://experiment/run/nested/config.yaml",
        tracking_uri="http://127.0.0.1:1",
    )
    assert fs.experiment_id == "experiment"
    assert fs.run_id == "run"
    assert fs.artifact_path == "nested/config.yaml"
    assert fs.tracking_uri == "http://127.0.0.1:1"

    local_fs = LuxonisFileSystem(str(tempdir))
    assert local_fs.experiment_id is None
    assert local_fs.run_id is None
    assert local_fs.artifact_path is None
    assert local_fs.tracking_uri is None


def test_ignored_cache_storage_is_reported(
    tempdir: Path, warnings_log: list[str]
):
    """Regression test for ``cache_storage`` silently doing nothing.

    The argument is only ever read in ``init_fsspec_filesystem``, which
    an MLflow filesystem never calls, so it was accepted, stored and
    then ignored: no caching, no error and no warning. The ``file://``
    backend ignores it just as thoroughly but has always said so, which
    is what makes the silence a defect rather than a design.

    Both halves are pinned because the warning has to be conditional --
    firing it unconditionally would nag every MLflow user who never
    asked for a cache.
    """
    LuxonisFileSystem(
        "mlflow://experiment/run",
        tracking_uri="http://127.0.0.1:1",
        cache_storage=str(tempdir / "cache"),
    )
    assert (
        "".join(warnings_log).strip()
        == "Ignoring cache storage for MLflow filesystem."
    )

    warnings_log.clear()
    LuxonisFileSystem(
        "mlflow://experiment/run", tracking_uri="http://127.0.0.1:1"
    )
    assert warnings_log == []


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"", id="empty"),
        pytest.param(b"luxonis", id="ascii"),
        pytest.param(b"\x00\x01\xff", id="non-utf8"),
        pytest.param(bytes(range(256)) * 8, id="all-byte-values"),
    ],
)
def test_file_uuid_survives_chunked_hashing(tempdir: Path, content: bytes):
    """Pins the file UUIDs against the whole-file hash they replaced.

    ``get_file_uuid`` used to read the entire file, hex encode it and
    hand the result to ``uuid.uuid5``. It now feeds the hash in chunks
    instead, which is only safe because hex encodes every byte on its
    own, so the hex of a concatenation is the concatenation of the
    hexes.

    These UUIDs are the identity of every file in a dataset, so this
    compares against the original expression rather than a recomputed
    one -- a value that merely looked reasonable would silently orphan
    existing data. The empty and non-UTF-8 cases are here because a hex
    string hides both: an empty file must still hash the namespace, and
    raw bytes must never reach a UTF-8 decode.
    """
    file_path = tempdir / "payload.bin"
    file_path.write_bytes(content)

    fs = LuxonisFileSystem(str(tempdir))
    expected = str(uuid.uuid5(uuid.NAMESPACE_URL, content.hex()))

    assert fs.get_file_uuid(file_path, local=True) == expected
    assert fs.get_file_uuid(file_path.name) == expected


@pytest.mark.parametrize(
    "size",
    [
        _UUID_CHUNK_SIZE - 1,
        _UUID_CHUNK_SIZE,
        _UUID_CHUNK_SIZE + 1,
        2 * _UUID_CHUNK_SIZE + 7,
    ],
)
def test_file_uuid_is_independent_of_chunk_boundaries(
    tempdir: Path, size: int
):
    """Pins the UUID across the read boundaries chunking introduces.

    Sizes either side of ``_UUID_CHUNK_SIZE`` are the ones that would
    expose a partial read or an off-by-one in the loop, and they are the
    only place a chunked hash can diverge from a whole-file one. Tuning
    the chunk size must stay a pure performance decision, so this is
    parametrized on the constant rather than on fixed numbers.
    """
    content = os.urandom(size)
    file_path = tempdir / "payload.bin"
    file_path.write_bytes(content)

    fs = LuxonisFileSystem(str(tempdir))

    assert fs.get_file_uuid(file_path, local=True) == str(
        uuid.uuid5(uuid.NAMESPACE_URL, content.hex())
    )


def test_file_uuid_does_not_hold_the_file_in_memory(tempdir: Path):
    """Regression test for hashing a file at 7x its size in memory.

    The old expression, ``uuid5(NAMESPACE_URL, f.read().hex())``, peaked
    at seven times the file size: the bytes, the hex string at two bytes
    per byte, that string UTF-8 encoded inside ``uuid5``, and the
    namespace concatenation copying it once more. ``get_file_uuids``
    then fans this out over a thread pool -- up to ``min(32, cpu + 4)``
    files at once -- and ``LuxonisDataset`` calls it for every file in a
    batch, so a directory of large media could exhaust memory before it
    was ever loaded.

    The assertion is on the *shape* of the cost rather than a measured
    number: memory must be bounded by the chunk size, not by the file,
    which is what makes the peak flat as files grow.
    """
    file_path = tempdir / "payload.bin"
    file_path.write_bytes(os.urandom(16 * _UUID_CHUNK_SIZE))

    fs = LuxonisFileSystem(str(tempdir))

    tracemalloc.start()
    try:
        fs.get_file_uuid(file_path, local=True)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 8 * _UUID_CHUNK_SIZE


def test_bytes(
    fs: LuxonisFileSystem, randint: int, remote: Callable[[str], str]
):
    bytes_file = remote(f"bytes_test_{randint}.txt")
    fs.put_bytes(f"bytes test {randint}".encode(), bytes_file)
    assert fs.exists(bytes_file)
    buffer = fs.read_to_byte_buffer(bytes_file)
    assert buffer.read() == f"bytes test {randint}".encode()


def test_local_filesystem_edge_cases(tempdir: Path):
    fs = LuxonisFileSystem(str(tempdir), cache_storage=str(tempdir / "cache"))
    assert fs.protocol == "file"
    assert not fs.is_mlflow
    assert fs.full_path == f"file://{tempdir}"

    file_path = tempdir / "file.txt"
    file_path.write_text("content")
    assert fs.read_text(file_path.name) == "content"
    assert fs.read_to_byte_buffer(file_path.name).read() == b"content"
    assert (
        LuxonisFileSystem(str(file_path)).read_to_byte_buffer().read()
        == b"content"
    )
    assert fs.get_file_uuid(file_path, local=True) == fs.get_file_uuid(
        file_path.name
    )

    download_dir = tempdir / "downloads"
    download_dir.mkdir()
    assert (
        fs.get_file(file_path.name, download_dir)
        == download_dir / file_path.name
    )

    delete_a = tempdir / "delete_a.txt"
    delete_b = tempdir / "delete_b.txt"
    delete_a.write_text("a")
    delete_b.write_text("b")
    fs.delete_files([delete_a.name, delete_b.name])
    assert not delete_a.exists()
    assert not delete_b.exists()

    delete_dir = tempdir / "delete_dir"
    delete_dir.mkdir()
    (delete_dir / "nested.txt").write_text("nested")
    fs.delete_dir(delete_dir.name)
    assert not delete_dir.exists()

    with pytest.raises(ValueError, match="No directory specified"):
        fs.delete_dir()
    with pytest.raises(ValueError, match="Path must be a directory"):
        fs.put_dir(file_path, "invalid-dir")

    uuid_source = tempdir / "uuid_source.txt"
    uuid_source.write_text("uuid")
    upload_map = fs.put_dir(
        [uuid_source],
        "uuid-dir",
        uuid_dict={str(uuid_source): "fixed-uuid"},
    )
    assert upload_map == {str(uuid_source): "uuid-dir/fixed-uuid.txt"}
    assert fs.exists("uuid-dir/fixed-uuid.txt")

    existing_dir = tempdir / "existing-download-root"
    existing_dir.mkdir()
    downloaded_dir = fs.get_dir("uuid-dir", existing_dir)
    assert downloaded_dir == existing_dir / "uuid-dir"
    assert (downloaded_dir / "fixed-uuid.txt").read_text() == "uuid"


def test_root_download_returns_where_the_data_landed(tempdir: Path):
    remote_root = tempdir / "remote-root"
    remote_root.mkdir()
    (remote_root / "data.txt").write_text("data")
    fs = LuxonisFileSystem(str(remote_root))
    local_dir = tempdir / "existing-download-root"
    local_dir.mkdir()

    downloaded_dir = fs.get_dir("", local_dir)

    assert downloaded_dir == local_dir / "remote-root"
    assert (downloaded_dir / "data.txt").read_text() == "data"


def test_download_returns_where_the_data_landed(
    tempdir: Path, monkeypatch: pytest.MonkeyPatch
):
    """Regression test for ``download`` returning a stale path.

    ``LuxonisFileSystem.download`` called ``get_dir``/``get_file`` and
    discarded their return values, handing back the path it had computed
    itself instead. Both methods nest the download inside ``local_path``
    when that path already exists -- ``fsspec`` copies like ``cp -r`` --
    so a second download into the same destination wrote the fresh data
    to ``<dest>/data/data`` while ``download`` still returned
    ``<dest>/data``, the stale copy from the first call.

    ``download`` short-circuits ``file://`` URLs because they are
    already local, so the protocol check is the single thing stubbed out
    here; everything below it is the real ``fsspec`` code path shared
    with ``s3://`` and ``gcs://``.
    """
    remote_dir = tempdir / "remote" / "data"
    remote_dir.mkdir(parents=True)
    (remote_dir / "payload.txt").write_text("first")

    monkeypatch.setattr(
        LuxonisFileSystem, "get_protocol", staticmethod(lambda _: "s3")
    )

    url = str(remote_dir)
    dest = tempdir / "dest"
    first = LuxonisFileSystem.download(url, dest)
    assert (first / "payload.txt").read_text() == "first"

    (remote_dir / "payload.txt").write_text("second")
    second = LuxonisFileSystem.download(url, dest)
    assert (second / "payload.txt").read_text() == "second"
    assert second != first


def test_s3_filesystem_initialization(tempdir: Path):
    fs = LuxonisFileSystem(
        "s3://bucket/prefix", cache_storage=str(tempdir / "s3-cache")
    )
    assert fs.protocol == "s3"
    assert fs.is_fsspec


def compare_directories(
    dir_path: Path, orig_dir_path: Path, *, flat: bool = False
):
    assert dir_path.exists()
    for i in range(5):
        file_path = dir_path / f"file_{i}.txt"
        assert file_path.exists()
        assert (
            file_path.read_text()
            == (orig_dir_path / f"file_{i}.txt").read_text()
        )
    file_path = "nested_file.txt" if flat else "nested/nested_file.txt"
    nested_file = dir_path / file_path

    assert nested_file.exists()
    assert (
        nested_file.read_text()
        == (orig_dir_path / "nested" / "nested_file.txt").read_text()
    )


def get_platform_specific_url(
    protocol: str, platform: str, python_version: str
):
    return f"{protocol}://{URL_PATH}_{platform}_{python_version}"
