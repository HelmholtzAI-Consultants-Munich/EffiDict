"""Specs for the core promise: data written is data recoverable.

Two groups. The first needs no new API and fails on behaviour that exists today --
``DiskBackend.__init__`` derives its location from ``time.time()`` and ``id(self)``,
so a store cannot be found again and two logically separate stores routinely land
on the same path. The second is written against the ``create``/``open`` lifecycle
from issue 2.1, which is still a contract stub, so those specs fail on
``NotImplementedError`` until it lands.

Everything here is parametrized over all four backends, since persistence is a
backend property.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import stat
import subprocess
import tempfile
import sys
import textwrap
from pathlib import Path

import pytest

from effidict import EffiDict, LRUPolicy, SqliteBackend

from .conftest import release_store

REPO_ROOT = str(Path(__file__).resolve().parents[1])

KEYS = {f"k{i}": f"v{i}" for i in range(5)}


def _build(backend, policy_cls=LRUPolicy, max_in_memory=2):
    """Wrap an already-constructed backend in an EffiDict."""
    return EffiDict(
        disk_backend=backend,
        policy=policy_cls(),
        max_in_memory=max_in_memory,
    )


# --------------------------------------------------------------------------
# addressability -- can a store be found again at all?
# --------------------------------------------------------------------------


def test_storage_path_is_stable_across_instances(backend_cls, storage_dir):
    """The same path argument must always name the same store.

    Without this nothing else in this file is reachable: a store you cannot
    address twice cannot be reopened, and 'persistent' means nothing.

    The first handle is released before the second is opened. Holding both at
    once would quietly demand that every backend permit concurrent handles on
    one path -- HDF5 and any lock-taking backend may refuse the second while
    being perfectly addressable, and this spec would fail them for something it
    never meant to assert. Only the *path string* is compared, so releasing the
    first store first costs nothing. Same correction as
    ``test_open_does_not_truncate_existing_store``.
    """
    path = str(storage_dir / "store")

    first = backend_cls(path)
    first_path = first.storage_path
    release_store(first)

    second = backend_cls(path)
    try:
        assert first_path == second.storage_path, (
            f"same argument produced two locations:\n"
            f"  {first_path}\n  {second.storage_path}"
        )
    finally:
        release_store(second)


def test_id_reuse_cannot_collide(backend_cls, storage_dir):
    """A store's location must not depend on a recyclable process-local address.

    Asserted structurally -- the path must not embed ``id(self)`` -- rather than by
    provoking the reuse. Whether a freed address is handed straight back is
    allocator-dependent: measured at 197 collisions in 200 cycles standalone, but
    only about one run in three inside a test process. A probabilistic assertion
    under ``strict=True`` would turn a lucky run into an XPASS and redden CI while
    the defect was still present, so the mechanism is asserted instead of its
    symptom.

    What the symptom costs, measured directly: a store abandoned without
    ``destroy()`` stays on disk, and the next store built from the same argument
    lands on its path. Pickle, SQLite and JSON then read the previous store's
    values; HDF5 opens ``mode="w"`` and truncates it instead, destroying the data
    rather than leaking it. Same root cause, two different failures.
    """
    backend = backend_cls(str(storage_dir / "cache"))
    try:
        assert str(id(backend)) not in backend.storage_path, (
            f"storage path embeds id(self)={id(backend)}, so a later store can "
            f"reuse it verbatim: {backend.storage_path}"
        )
    finally:
        release_store(backend)


# --------------------------------------------------------------------------
# reopening -- written against the issue 2.1 lifecycle API
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason=(
        "close() destroys the storage instead of releasing it, so there is "
        "nothing left to reopen: open() raises FileNotFoundError at the path "
        "the writer just used (issue 3.1)"
    ),
)
def test_reopen_after_close_returns_all_values(backend_cls, policy_cls, storage_dir):
    """Write, close, reopen, read everything back.

    The single most important spec in this file: it is the difference between a
    cache and a persistent store.
    """
    path = str(storage_dir / "store")

    writer = _build(backend_cls.create(path), policy_cls)
    for key, value in KEYS.items():
        writer[key] = value
    writer.flush()
    writer.close()

    reader = _build(backend_cls.open(path), policy_cls)
    try:
        for key, value in KEYS.items():
            assert reader[key] == value, f"{key} did not survive the reopen"
        assert set(reader.keys()) == set(KEYS)
    finally:
        release_store(reader)


def test_the_mode_alone_decides_create_from_open(backend_cls, storage_dir):
    """The refusals live in the operation, not in a check before it.

    ``create`` and ``open`` differ only by the mode they hand the constructor,
    so the mode has to be what enforces them. It was not: three of the four
    backends ignored it and leaned on the classmethod checking the path first,
    and the construction then contradicted the check -- ``sqlite3.connect`` and
    ``makedirs`` both create what is missing. Measured by making the path
    vanish between the two steps: every non-HDF5 backend answered ``open`` on a
    missing path with an empty store and no error, which is the failure
    ``open`` exists to prevent, reported as success.

    Asserted through the constructor rather than by racing two callers, so it
    is deterministic: the mode either refuses or it does not.
    """
    path = str(storage_dir / "store")

    with pytest.raises(FileNotFoundError):
        backend_cls(path, mode="r+")
    assert not os.path.exists(path), (
        "opening a missing store created it instead of refusing"
    )

    created = backend_cls(path, mode="w-")
    try:
        created.close()

        with pytest.raises(FileExistsError):
            backend_cls(path, mode="w-")
    finally:
        release_store(created)


def test_read_only_mode_refuses_a_missing_store(backend_cls, storage_dir):
    """``"r"`` opens like ``"r+"``. It does not create.

    The read-only mode exists for the store a worker process receives, and a
    worker's store is the one most able to vanish underneath it: the owning
    process may have destroyed it, or the path may never have named what the
    caller thought. Creating one then hands the worker an empty store and lets
    it answer questions as though it were the parent's -- the failure ``open``
    exists to prevent, one process further from anyone who could notice.

    The directory is asserted as well as the exception, because the two
    file-per-key backends fail this by *succeeding*: their open is ``makedirs``,
    which is content to make what is not there.
    """
    path = str(storage_dir / "store")

    with pytest.raises(FileNotFoundError) as refused:
        backend_cls(path, mode="r")

    # The type alone is not the whole refusal. h5py raises FileNotFoundError
    # for a missing file by itself, with its own wording, so a backend that
    # merely let that through would satisfy the type and still answer this one
    # condition differently from the other three.
    assert "no store at" in str(refused.value), (
        f"the refusal does not name the missing store: {refused.value}"
    )

    assert not os.path.exists(path), (
        "opening read-only created the store it was asked to read"
    )


def test_temporary_removes_the_path_it_allocated_when_construction_fails(
    backend_cls, tmp_path, monkeypatch
):
    """A constructor that raises leaves nothing to clean up with.

    ``temporary()`` asks ``tempfile`` for a path -- which creates it -- and only
    then builds the backend. When that construction raises, the caller gets an
    exception and no object, so the path is one nothing else will ever know:
    ``Hdf5Backend`` raises before it owns anything when h5py is missing. It
    would accumulate under the system temp directory, where conftest's leak
    detector cannot see it because that only watches the suite's own storage.

    ``tempfile`` is pointed at this test's own directory so the allocation is
    observable at all, and the failure is injected rather than relying on h5py
    being absent -- which would make this spec test nothing on a machine that
    has it.
    """
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    class ConstructionFails(backend_cls):
        def __init__(self, storage_path, mode: str = "a"):
            raise RuntimeError("construction failed")

    # Against a snapshot, not against emptiness: the leak detector's own
    # storage directory lives under ``tmp_path`` too, and whether it has been
    # created yet depends on fixture order.
    before = {entry.name for entry in tmp_path.iterdir()}

    with pytest.raises(RuntimeError):
        ConstructionFails.temporary()

    left = {entry.name for entry in tmp_path.iterdir()} - before
    assert not left, f"temporary() left its allocated path behind: {sorted(left)}"


def test_create_and_open_refuse_the_case_they_are_not_for(backend_cls, storage_dir):
    """``create`` must not adopt an existing store, ``open`` must not invent one.

    The two refusals are the entire difference between these and
    ``open_or_create``; without them the three are one method under three
    names. They are also what turns two silent wrongs into errors: a caller
    asking for a fresh store would otherwise inherit whatever happened to be at
    that path, and a typo in a path would read as a store that is merely empty
    rather than as a mistake.
    """
    path = str(storage_dir / "store")

    with pytest.raises(FileNotFoundError):
        backend_cls.open(path)

    created = backend_cls.create(path)
    created.serialize("kept", "value")
    created.close()

    with pytest.raises(FileExistsError):
        backend_cls.create(path)

    # And refusing was not merely polite: the store it declined to clobber is
    # still intact.
    reopened = backend_cls.open(path)
    try:
        assert reopened.deserialize("kept") == "value", (
            "create() refused but damaged the store it refused to replace"
        )
    finally:
        release_store(reopened)


# What ``open`` raises when the path is occupied by the wrong kind of thing.
# Stated per backend rather than as "some error", because the point of the fix
# is that the caller is told what actually went wrong: the two directory
# backends raise it themselves, while SQLite and HDF5 pass their library's own
# failure through untouched.
_OBSTRUCTED_PATH_RAISES = {
    "PickleBackend": NotADirectoryError,
    "JSONBackend": NotADirectoryError,
    "SqliteBackend": sqlite3.OperationalError,
    "Hdf5Backend": IsADirectoryError,
}


def test_open_preserves_a_failure_that_is_not_absence(backend_cls, storage_dir):
    """Only a missing path may be reported as a missing store.

    Every backend had to decide what a failed open meant, and three of them
    answered "nothing is there" for any failure at all. SQLite could not do
    better from the error alone -- measured both ways, a database that is not
    there and one it will not open give the same ``SQLITE_CANTOPEN`` and the
    same "unable to open database file" -- and the directory backends simply
    asked ``isdir`` and read False as absence.

    The cost was the same in both: an existing store that could not be opened
    was reported as no store at all, and the caller who believed it and ran
    ``create`` was then told a store already existed there. Two refusals
    contradicting each other over one path, with whatever was there still in
    place. So the path decides, and only a path with nothing at it is absence.

    Obstructed with the wrong kind of thing rather than with permissions,
    which makes the spec deterministic for any user -- ``chmod`` does not stop
    root. HDF5 is here to hold a line it already held; it gated its own
    translation on the path from the start.
    """
    path = storage_dir / "store"

    # The half that must still translate: there is genuinely nothing there.
    with pytest.raises(FileNotFoundError):
        backend_cls.open(str(path))

    # And the half that must not.
    if backend_cls._STORAGE_IS_DIRECTORY:
        path.write_text("not a store")
        remove = path.unlink
    else:
        path.mkdir()
        remove = path.rmdir
    try:
        with pytest.raises(_OBSTRUCTED_PATH_RAISES[backend_cls.__name__]) as caught:
            backend_cls.open(str(path))
        # ``OSError`` is broad enough to admit the very error being ruled out,
        # so absence is excluded by name as well as by type.
        assert not isinstance(caught.value, FileNotFoundError), (
            "an obstructed path was reported as a missing store"
        )
        assert "no store at" not in str(caught.value), (
            "an obstructed path was reported as a missing store"
        )
    finally:
        remove()


# ``chmod`` only denies this process on POSIX, and it never denies root. Where
# it does not bite, the path stays inspectable and the spec would assert
# nothing, so it says so rather than passing vacuously.
_PERMISSIONS_BITE = os.name == "posix" and os.geteuid() != 0


@pytest.mark.skipif(
    not _PERMISSIONS_BITE,
    reason="needs POSIX permissions that stop this process: not Windows, not root",
)
def test_open_does_not_read_an_unreachable_store_as_a_missing_one(
    backend_cls, storage_dir
):
    """A path that cannot be inspected is not a path with nothing at it.

    Two rounds hardened what the refusals say and left the predicate behind
    them lying: ``os.path.exists`` and ``os.path.isdir`` answer False when they
    are not allowed to look, so an intact store under an unsearchable parent
    read exactly like no store at all. All four backends then reported a store
    that was merely out of reach as one that was not there -- the same false
    "your data is not here" the earlier fixes existed to remove, reached
    through the one input those fixes never questioned.

    ``os.stat`` is the version that distinguishes them, so absence now means a
    confirmed ``FileNotFoundError`` and nothing else. Asserted against a store
    with a key really in it, so a pass cannot come from there being nothing to
    find.
    """
    parent = storage_dir / "locked"
    parent.mkdir()
    path = parent / "store"

    created = backend_cls.create(str(path))
    created.serialize("kept", "value")
    created.close()

    parent.chmod(0)
    try:
        # Not merely "an error": ``PermissionError`` and ``FileNotFoundError``
        # are siblings, so naming one rules the other out.
        with pytest.raises(PermissionError):
            backend_cls.open(str(path))
    finally:
        parent.chmod(stat.S_IRWXU)
        shutil.rmtree(parent)


@pytest.mark.skipif(
    os.name != "posix", reason="symlinks need privilege on Windows"
)
def test_a_dangling_symlink_is_an_obstruction_not_an_empty_path(
    backend_cls, storage_dir
):
    """A link pointing at nothing is still something at the path.

    ``os.stat`` follows a symlink and reports on its target, so a dangling one
    reads as an empty path to every predicate built on it -- while every call
    that tries to *use* the path fails with it already taken. That split
    produced the same contradiction twice over: ``open`` answered "no store
    here", ``create`` answered "a store already exists here", and neither was
    true of a link to nothing.

    ``os.lstat`` is what sees the link rather than its target. Both calls are
    asserted together because the bug was precisely that they disagreed.
    """
    path = storage_dir / "store"
    path.symlink_to(storage_dir / "nothing-here")
    try:
        for call in (backend_cls.open, backend_cls.create):
            # Not ``OSError``: SQLite answers with its own ``OperationalError``,
            # which is not one. What the error is matters less here than what
            # it must not be, and the two assertions below say that.
            with pytest.raises(Exception) as caught:
                call(str(path))
            assert not isinstance(caught.value, FileNotFoundError), (
                f"{call.__name__}() reported an occupied path as an empty one"
            )
            assert "already exists" not in str(caught.value), (
                f"{call.__name__}() reported a broken link as an existing store"
            )
    finally:
        path.unlink()


@pytest.mark.skipif(
    os.name != "posix", reason="symlinks need privilege on Windows"
)
def test_a_symlink_to_a_store_opens_that_store(backend_cls, storage_dir):
    """Only a *broken* link is an obstruction.

    The guard on the fix above: ``lstat`` stops following links, so the risk
    is refusing the ones worth following. A link to a real store names that
    store, and the predicate that decides whether a path holds one still
    resolves it.
    """
    real = storage_dir / "real"
    created = backend_cls.create(str(real))
    created.serialize("kept", "value")
    created.close()

    link = storage_dir / "link"
    link.symlink_to(real)
    try:
        through_link = backend_cls.open(str(link))
        try:
            assert through_link.deserialize("kept") == "value"
        finally:
            through_link.close()
    finally:
        link.unlink()
        release_store(created)


def test_create_does_not_claim_a_store_where_there_is_none(backend_cls, storage_dir):
    """``create`` may only refuse for the reason it gives.

    The mirror of the ``open`` case, and it closed the same loop from the other
    end: every backend answered an occupied path with "a store already exists
    here; use open() to read it", whatever was occupying it, because the call
    that refuses -- ``makedirs``, ``O_EXCL``, ``h5py`` -- reports an occupied
    path without saying what by. So a caller with a stray file in the way was
    told to open a store that was not there, and ``open`` then told them it was
    not a store. Neither message was true and neither call could succeed.

    What the path holds is one ``isdir`` away, so that is what decides. The
    one guess left is deliberate: for the file-backed backends a *file* at the
    path is still reported as an existing store, because telling a database
    from any other file means opening it, and ``create`` refusing to clobber
    is the safe reading either way.
    """
    path = storage_dir / "store"
    obstruction_raises = (
        NotADirectoryError if backend_cls._STORAGE_IS_DIRECTORY
        else IsADirectoryError
    )

    # The wrong kind of thing at the path: refused, but not as a store.
    if backend_cls._STORAGE_IS_DIRECTORY:
        path.write_text("not a store")
        remove = path.unlink
    else:
        path.mkdir()
        remove = path.rmdir
    try:
        with pytest.raises(obstruction_raises) as caught:
            backend_cls.create(str(path))
        assert "already exists" not in str(caught.value), (
            "an obstructed path was reported as an existing store"
        )
    finally:
        remove()

    # And a real store at the path: still refused, and still as a store --
    # naming the obstruction must not have swallowed the refusal it replaced.
    created = backend_cls.create(str(path))
    try:
        created.close()
        with pytest.raises(FileExistsError):
            backend_cls.create(str(path))
    finally:
        release_store(created)


def test_open_does_not_truncate_existing_store(backend_cls, storage_dir):
    """Opening an existing store must not empty it.

    ``Hdf5Backend.__init__`` passes ``mode="w"`` to ``h5py.File``, which truncates
    on every construction -- so today the data is destroyed by the act of opening.
    """
    path = str(storage_dir / "store")

    first = backend_cls.create(path)
    first.serialize("kept", "value")
    first.close()

    # Closed before reopening, so this stays a sequential reopen test. An
    # earlier version held both handles at once -- written when ``close()`` did
    # not exist on the backend contract -- which quietly required every backend
    # to permit concurrent opens. HDF5 and any lock-taking backend may refuse
    # the second handle while being perfectly durable, so the spec would have
    # failed them for something it never meant to assert.
    #
    # Uses keys() rather than has(), which is a separate stub owned by issue
    # 2.2; depending on it would keep this spec red after its own fix.
    second = backend_cls.open(path)
    try:
        assert "kept" in second.keys(), "opening the store truncated it"
        assert second.deserialize("kept") == "value"
    finally:
        release_store(second)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "close() destroys the storage rather than writing the cache out to "
        "it, so the reopen finds nothing at all -- whether close flushes "
        "cannot even be observed until close and destroy are separated "
        "(issue 3.1)"
    ),
)
def test_unflushed_writes_are_not_lost_on_close(backend_cls, policy_cls, storage_dir):
    """close() must persist whatever the cache still holds.

    With a cache larger than the working set nothing ever spills, so today all
    five values live only in memory and ``close()`` -- which currently destroys the
    storage rather than flushing it -- loses every one.
    """
    path = str(storage_dir / "store")

    writer = _build(backend_cls.create(path), policy_cls, max_in_memory=100)
    for key, value in KEYS.items():
        writer[key] = value
    assert writer._store.backend.keys() == [], "precondition: nothing spilled yet"
    writer.close()

    reader = _build(backend_cls.open(path), policy_cls)
    try:
        for key, value in KEYS.items():
            assert reader[key] == value, f"{key} was lost on close()"
    finally:
        release_store(reader)


# --------------------------------------------------------------------------
# durability across a real process boundary
# --------------------------------------------------------------------------

_WRITER_SCRIPT = textwrap.dedent(
    """
    import sys
    sys.path.insert(0, {repo!r})
    from effidict import EffiDict, {backend}, LRUPolicy

    backend = {backend}.create({path!r})
    store = EffiDict(
        disk_backend=backend,
        policy=LRUPolicy(),
        max_in_memory=2,
    )
    for key, value in {keys!r}.items():
        store[key] = value
    store.flush()
    store.close()
    print("written")
    """
)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "the writer subprocess calls close(), which destroys the store it "
        "has just written, so this process finds nothing at the path "
        "(issue 3.1)"
    ),
)
def test_data_survives_process_restart(backend_cls, storage_dir):
    """A different process must be able to read what this one wrote.

    Uses a real subprocess rather than a fresh object in-process: an in-process
    reopen shares the interpreter's state and would pass even if nothing reached
    the filesystem.
    """
    path = str(storage_dir / "store")
    script = _WRITER_SCRIPT.format(
        repo=REPO_ROOT, backend=backend_cls.__name__, path=path, keys=KEYS
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, (
        f"writer subprocess failed:\n{result.stderr.strip()[-1500:]}"
    )

    reader = _build(backend_cls.open(path))
    try:
        for key, value in KEYS.items():
            assert reader[key] == value, f"{key} did not survive the restart"
    finally:
        release_store(reader)


# --------------------------------------------------------------------------
# scratch stores
# --------------------------------------------------------------------------


def test_temporary_stores_are_unique(backend_cls):
    """``temporary()`` must hand out a fresh location every call.

    This is the supported way to get today's scratch-store behaviour once paths
    stop being salted, and it has to be collision-free by construction rather
    than by hoping two objects never share an address.
    """
    first = backend_cls.temporary()
    second = backend_cls.temporary()
    try:
        assert first.storage_path != second.storage_path
    finally:
        for backend in (first, second):
            release_store(backend)


def test_temporary_stores_clean_up_after_themselves(backend_cls):
    """Releasing a temporary store must leave nothing on disk.

    Asserted explicitly because ``temporary()`` puts storage outside
    ``storage_dir`` -- somewhere under the system temp directory -- where
    conftest's autouse leak detector cannot see it. Without this, a ``destroy()``
    that removed only part of its storage would quietly accumulate files on
    whatever machine ran the suite, and no test in the suite would notice.
    """
    backend = backend_cls.temporary()
    path = backend.storage_path
    assert os.path.exists(path), "temporary() did not create its storage"

    release_store(backend)

    assert not os.path.exists(path), f"temporary store left behind: {path}"


def test_backend_close_is_idempotent_and_keeps_the_storage(backend_cls, storage_dir):
    """``close()`` must release handles, survive a second call, and keep the data.

    All three halves are load-bearing, and none were pinned: ``close()`` was
    added to the ``DiskBackend`` contract with its idempotence promised only in a
    docstring, and the facade-level close specs are satisfied by a backend that
    raises on the second call. Idempotence is what lets ``Store.close()`` be safe
    to call from both ``__exit__`` and ``__del__`` -- which is exactly the path
    that makes ``__del__`` destructive today (issue 3.1).
    """
    path = str(storage_dir / "store")

    backend = backend_cls.create(path)
    backend.serialize("kept", "value")
    stored_at = backend.storage_path

    backend.close()
    backend.close()  # idempotent: the second call must not raise

    assert os.path.exists(stored_at), "close() removed the storage"

    reopened = backend_cls.open(path)
    try:
        assert "kept" in reopened.keys(), "the store was empty after close/open"
        assert reopened.deserialize("kept") == "value"
    finally:
        release_store(reopened)


def test_open_or_create_creates_then_reopens_without_truncating(
    backend_cls, storage_dir
):
    """``open_or_create`` must create a missing store and open an existing one.

    Its only callers were the three Phase 5b multiprocess specs, which stay
    expected failures for concurrency and cache-coherence reasons that have
    nothing to do with this method. So issue 2.1 could implement ``create`` and
    ``open``, leave this one raising, and no marker anywhere would flip.

    Both halves in one test because the method *is* the choice between them:
    creating when absent is useless if reopening truncates, and truncation is
    the live defect -- ``Hdf5Backend`` opens ``mode="w"``.
    """
    path = str(storage_dir / "fresh")

    created = backend_cls.open_or_create(path)
    created.serialize("kept", "value")
    created.close()

    reopened = backend_cls.open_or_create(path)
    try:
        assert "kept" in reopened.keys(), (
            "open_or_create truncated an existing store instead of opening it"
        )
        assert reopened.deserialize("kept") == "value"

        # And it is a working handle, not just a readable one.
        reopened.serialize("added", "second")
        assert reopened.deserialize("added") == "second"
    finally:
        release_store(reopened)


@pytest.mark.skipif(
    os.name != "posix", reason="symlinks need privilege on Windows"
)
def test_create_through_a_symlink_sees_the_store_it_points_at(
    backend_cls, storage_dir
):
    """``create`` must refuse an aliased store *as a store*, not as an obstruction.

    ``test_a_symlink_to_a_store_opens_that_store`` already pins the open side.
    This is the refusal side, which that one cannot reach: the predicate
    deciding what an occupied path holds runs only once the open has already
    failed, so a link that works never reaches it.

    Pinned because nothing did. The per-key symlink fix put a no-follow
    predicate beside the following one, a line apart and one word different;
    measured, swapping them here changed no spec in the suite. What it changes
    is what the caller is told -- that the path is occupied by something that
    is not a store, about a store the next call can open and read.
    """
    real = storage_dir / "real"
    alias = storage_dir / "alias"

    created = backend_cls.create(str(real))
    created.serialize("k", "v")
    created.close()
    alias.symlink_to(real)

    try:
        with pytest.raises(FileExistsError) as refused:
            backend_cls.create(str(alias))
        assert "a store already exists" in str(refused.value), (
            f"create() through a link did not see the store: {refused.value}"
        )
    finally:
        alias.unlink()
        release_store(created)


#: Strings that are not modes. Each is a plausible way of getting one wrong
#: rather than a random sample: ``"ro"`` and ``"rw"`` are how SQLite's URI
#: spells access, ``"x"`` is h5py's name for ``"w-"`` and used to be accepted
#: by that one backend alone, ``"r "`` is one keystroke from read-only, ``"R"``
#: is the wrong case, and ``""`` is what an unset variable looks like.
NOT_MODES = ("ro", "rw", "x", "r ", "R", "")


@pytest.mark.parametrize("mode", NOT_MODES, ids=repr)
def test_an_unrecognised_mode_is_refused(backend_cls, storage_dir, mode):
    """A mode that is not a mode must be refused, not guessed at.

    The mode is the whole of the create/open distinction, so a string that is
    not one of them carries none of it -- and three of the four backends read
    anything they did not recognise as ``"a"``. Measured: ``PickleBackend``,
    ``JSONBackend`` and ``SqliteBackend`` each built a store at the path and
    wrote to it for every string in the table above. ``"ro"`` is the one that
    shows why it matters: a caller asking for read-only got a writable store,
    because ``_refuse_write`` asks for ``"r"`` exactly and a mode that is
    nearly ``"r"`` is not ``"r"``.

    The second assertion is the one with teeth. Refusing while having already
    made the storage would leave the path occupied by an empty store, which is
    the same failure ``open`` on a missing path used to produce -- so the
    refusal has to come before anything is created.

    Parametrized over all four backends deliberately. HDF5 refused most of
    these before, but by h5py's vocabulary rather than this library's: it took
    ``"x"``, which means nothing here, so the four did not agree on what a
    mode is.
    """
    path = storage_dir / "store"

    with pytest.raises(ValueError) as refused:
        backend_cls(str(path), mode=mode)

    assert repr(mode) in str(refused.value), (
        f"the refusal does not say what was passed: {refused.value}"
    )
    assert not os.path.lexists(path), (
        "an unrecognised mode was refused, but the storage was made anyway"
    )
