"""Specs for storage ownership: who is allowed to delete the data.

These cover the two defects that destroy real data in oligo-designer-toolsuite.
Both come from the same gap -- nothing models *ownership* -- so both are fixed by
issue 3.1 rather than by special-casing either symptom:

* ``copy.copy(d)`` hands the copy the same backend object. When the copy is
  collected its ``__del__`` destroys the storage, and the **original** loses its
  data.
* A joblib worker unpickles the store, and the child's ``__del__`` deletes the
  parent's cache mid-run.

No test here uses ``keeps_storage``: the autouse leak detector from issue 0.2
checks ``storage_dir`` is empty at teardown, so it backs every test in this file
that puts its store there. Tests that deliberately assert storage *survives*
something clean up explicitly afterwards, which turns the detector into a second
assertion that the explicit cleanup worked.

One exception, stated rather than glossed:
``test_temporary_store_is_destroyed_on_close`` goes through
``backend_cls.temporary()``, which by definition places the store outside
``storage_dir``. The detector still runs for it but has nothing to look at, so
that spec stands on its own assertions alone.

``__del__`` is always exercised through real garbage collection -- ``del`` plus
``gc.collect()`` -- never by calling ``__del__`` directly, which would prove
nothing about what the interpreter actually does.
"""

from __future__ import annotations

import copy
import gc
import os
import pickle
import shutil

import pytest

from effidict import EffiDict, SqliteBackend

from .conftest import DEFAULT_POLICY, release_store
from .helpers import on_disk


def _build_unregistered(backend_cls, storage_dir, name="store", **kwargs):
    """Build a store that the ``make_dict`` registry does not hold a reference to.

    ``make_dict`` keeps every store it creates alive for teardown, which would
    stop ``del`` plus ``gc.collect()`` from ever collecting the object. Any test
    that needs real garbage collection has to build its own.
    """
    backend = backend_cls(str(storage_dir / name))
    effidict = EffiDict(
        disk_backend=backend,
        policy=DEFAULT_POLICY(),
        max_in_memory=2,
        **kwargs,
    )
    return effidict, backend.storage_path


def _remove(path):
    """Best-effort cleanup for a store the test owns rather than the fixture."""
    if os.path.isdir(path):
        shutil.rmtree(path, ignore_errors=True)
    elif os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


# --------------------------------------------------------------------------
# copying
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason=(
        "copy.copy() is not refused, so the copy shares the backend and its "
        "__del__ destroys the original's storage (issue 3.2)"
    ),
)
def test_copy_raises_with_actionable_message(backend_cls, make_dict):
    """Shallow-copying a disk-backed store must be refused, and say what to use.

    Silently sharing the storage is the worse outcome: the copy looks independent
    right up to the point where collecting it deletes the original's data.
    """
    d = make_dict()
    d["k"] = "v"

    with pytest.raises(TypeError) as excinfo:
        copy.copy(d)

    assert "clone" in str(excinfo.value).lower(), (
        f"refusal should point at clone(); got: {excinfo.value}"
    )


@pytest.mark.xfail(
    strict=True,
    reason=(
        "copy.deepcopy() either succeeds (Pickle/JSON) or fails with an unrelated "
        "pickling error (SQLite/HDF5) instead of naming clone() (issues 3.2, 2.3)"
    ),
)
def test_deepcopy_raises_with_actionable_message(backend_cls, make_dict):
    """Deep-copying must be refused too, with the same pointer to clone().

    SQLite and HDF5 already raise ``TypeError`` here, but for the wrong reason --
    their handles are unpicklable -- so the message has to be asserted, not just
    the exception type.
    """
    d = make_dict()
    d["k"] = "v"

    with pytest.raises(TypeError) as excinfo:
        copy.deepcopy(d)

    assert "clone" in str(excinfo.value).lower(), (
        f"refusal should point at clone(); got: {excinfo.value}"
    )


@pytest.mark.xfail(
    strict=True,
    reason=(
        "copy.copy() is not refused and the copy shares the backend, so "
        "collecting it destroys the original's data (issue 3.2)"
    ),
)
def test_copying_does_not_destroy_the_originals_storage(backend_cls, make_dict):
    """The oligo-designer-toolsuite bug, stated as a behaviour.

    Written so it passes once copying is *refused* as well as once it is made
    safe: if ``copy.copy`` raises, the harm is unreachable and the original is
    intact either way.

    The probe key is placed straight on the backend rather than through
    ``__setitem__``, so reading it back has to reach the disk tier. A cached key
    would still be returned from memory after the storage was deleted, and the
    test would pass while the data was already gone.
    """
    d = make_dict()
    d._store.backend.serialize("on-disk", "v")
    path = d._store.backend.storage_path

    try:
        duplicate = copy.copy(d)
    except TypeError:
        pass  # refused outright -- the original cannot be harmed
    else:
        del duplicate
        gc.collect()

    assert os.path.exists(path), "collecting a copy destroyed the original's storage"
    assert d["on-disk"] == "v", "the original can no longer read its own data"


@pytest.mark.xfail(
    strict=True,
    reason=(
        "flush() is a contract stub (issue 1.4), so this stops there and "
        "never reaches the clone() it is about -- which is a stub of its own "
        "(issue 3.2), so 1.4 alone will not turn it green"
    ),
)
def test_clone_produces_independent_store(backend_cls, make_dict, storage_dir):
    """``clone(new_path)`` must produce a store that shares nothing.

    Independence has to hold in both directions *and* survive the caches. An
    earlier version of this spec mutated each side and checked the other had not
    moved -- but every key it touched was still in cache and nothing is flushed,
    so a clone that copied the cache while sharing one backend satisfied all
    three assertions. It then destroyed the original's storage on the way out and
    the test still passed.

    So: flush before comparing, so the comparison reaches the persistent tier;
    and destroy the clone at the end, because sharing a backend is invisible
    until one side is torn down.
    """
    origin_path = None
    d = make_dict()
    d["shared"] = "original"
    d.flush()
    origin_path = d._store.backend.storage_path

    duplicate = d.clone(str(storage_dir / "clone"))
    try:
        assert duplicate._store.backend.storage_path != origin_path, (
            "the clone is pointed at the original's storage, so it is an alias"
        )
        assert duplicate["shared"] == "original"

        duplicate["shared"] = "changed-in-clone"
        duplicate["clone-only"] = "x"
        d["origin-only"] = "y"
        duplicate.flush()
        d.flush()

        # Read through the persistent tier: with both sides flushed, a shared
        # backend shows up here even when the caches are separate.
        assert on_disk(d, "shared") and not on_disk(d, "clone-only"), (
            "the clone's writes reached the original's storage"
        )
        assert not on_disk(duplicate, "origin-only"), (
            "the original's writes reached the clone's storage"
        )
        assert d["shared"] == "original", "clone wrote through to the original"
        assert "clone-only" not in d
        assert "origin-only" not in duplicate

        # The ownership half. A clone sharing a backend passes everything above
        # and then takes the original down with it.
        duplicate.destroy()
        assert os.path.exists(origin_path), (
            "destroying the clone destroyed the original's storage"
        )
        assert d["shared"] == "original", (
            "the original stopped reading after the clone was destroyed"
        )
    finally:
        release_store(duplicate)


# --------------------------------------------------------------------------
# garbage collection
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason=(
        "__del__ calls close(), which calls destroy(), so collecting a store "
        "deletes its data (issue 3.1)"
    ),
)
def test_del_never_destroys_storage(backend_cls, storage_dir):
    """Collecting a store must release handles, never delete data.

    Uses a store the ``make_dict`` registry does not reference, so ``del`` plus
    ``gc.collect()`` genuinely collects it.
    """
    d, path = _build_unregistered(backend_cls, storage_dir)
    d["k"] = "v"
    assert os.path.exists(path), "precondition: storage was created"

    del d
    gc.collect()

    try:
        assert os.path.exists(path), "garbage collection deleted the storage"
    finally:
        _remove(path)


def test_unpickled_instance_does_not_own_storage(backend_cls, make_dict):
    """A store that arrived over a process boundary must not delete the data.

    This is the joblib failure: the worker's copy is collected when the task
    ends and takes the parent's cache with it. It was an expected failure for
    two reasons in sequence, and both are now answered. SQLite and HDF5 could
    not be pickled at all until issue 2.3 sent the path instead of the handle;
    the copy then arrived intact and still owned what it had not created,
    until ``destroy`` was made to consult the mode that same issue sets to
    ``"r"`` on anything unpickled. Passes 4/4.

    Ownership proper is still issue 3.1's, and the distinction matters here
    because this spec no longer covers it: a copy made by ``copy.copy`` in the
    owning process carries mode ``"a"``, which refuses nothing.
    ``test_copying_does_not_destroy_the_originals_storage`` is that spec, and
    it is still expected to fail.
    """
    d = make_dict()
    d["k"] = "v"
    path = d._store.backend.storage_path

    child = pickle.loads(pickle.dumps(d))
    # Held separately so the store below can still be collected while its
    # backend -- a second live handle on the same storage -- stays reachable
    # for release at the end. Without this the handle survives to process exit.
    child_backend = child._store.backend
    try:
        assert child["k"] == "v"

        del child
        gc.collect()

        assert os.path.exists(path), (
            "collecting an unpickled store deleted the storage"
        )
        assert d["k"] == "v"
    finally:
        # Destroys rather than closes, because DiskBackend.close() is still a stub
        # (issue 3.1). Harmless here: every assertion has already run, and the
        # fixture teardown of ``d`` tolerates the storage being gone.
        release_store(child_backend)


# --------------------------------------------------------------------------
# explicit lifecycle
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason=(
        "EffiDict has no destroy(), and calling close() twice raises "
        "FileNotFoundError (issue 3.1)"
    ),
)
def test_destroy_is_explicit_and_idempotent(backend_cls, storage_dir):
    """Deleting the data is an explicit call, and a second call is a no-op.

    Today a second release raises ``FileNotFoundError`` on all 28 combinations,
    which makes defensive cleanup in a ``finally`` block impossible to write.
    """
    d, path = _build_unregistered(backend_cls, storage_dir)
    d["k"] = "v"

    try:
        assert hasattr(d, "destroy"), "EffiDict has no destroy()"
        d.destroy()
        assert not os.path.exists(path), "destroy() left the storage behind"
        d.destroy()  # must not raise
    finally:
        _remove(path)


def test_destroy_removes_the_store_given_a_path_like_path(backend_cls, storage_dir):
    """``destroy()`` means the whole store whatever kind of path named it.

    ``storage_path`` is whatever the caller passed, and nothing converts it:
    three of the four backends hand it straight to ``os``, to ``shutil`` or to
    h5py, all of which take any ``os.PathLike``, so a caller may reasonably have
    passed a ``Path``. SQLite is the one that has to *name* a second file -- the
    WAL sidecars are the database's own name plus a suffix -- and so the one
    that can forget the path need not be a string. Getting that wrong fails
    after the handle is already closed, which leaves the store on disk with
    nothing holding it.
    """
    path = storage_dir / "store"  # a Path, deliberately not a str
    backend = backend_cls(path)
    backend.serialize("k", "v")

    try:
        backend.destroy()

        left = sorted(os.listdir(storage_dir))
        assert not left, f"destroy() left part of the store behind: {left}"
    finally:
        _remove(path)


def test_destroy_removes_every_file_the_store_is_made_of(storage_dir):
    """What ``destroy()`` removes and what the suite calls the store are one list.

    SQLite only, since it is the only backend with files beside its own, and
    ``-journal`` is the one that went missing: WAL mode keeps no rollback
    journal, so the two obvious suffixes looked like the whole set while
    ``store_bytes`` and the containment oracle both counted three. A database
    that was ever in rollback mode, or that was interrupted before the WAL
    pragma took, leaves one behind -- and by the suite's own definition that
    journal is part of the store, so destroying the store has to take it.

    Planted after ``close()`` rather than before: SQLite owns ``-wal`` and
    ``-shm`` while a connection is open and removes them itself on a clean
    close, so writing them underneath it would be testing SQLite, not this.
    """
    backend = SqliteBackend(str(storage_dir / "store.db"))
    backend.serialize("k", "v")
    backend.close()

    # Spelled out rather than read from ``SqliteBackend.SIDECAR_SUFFIXES``.
    # The claim is about what that tuple has to contain, so planting from the
    # tuple would plant whatever it currently says and pass either way --
    # measured: dropping ``-journal`` from it left this spec green. These three
    # are SQLite's own companions to a database file.
    for suffix in ("-wal", "-shm", "-journal"):
        (storage_dir / f"store.db{suffix}").write_text("sidecar")

    try:
        backend.destroy()

        left = sorted(entry.name for entry in storage_dir.iterdir())
        assert not left, f"destroy() left part of the store behind: {left}"
    finally:
        for leftover in storage_dir.iterdir():
            _remove(leftover)


def test_destroy_is_not_stopped_by_a_neighbour_wearing_a_sidecar_name(storage_dir):
    """A sidecar name occupied by something else must not strand the store.

    The other edge of the same list. ``os.remove`` raises on a directory, and
    the sweep runs after ``close()`` and before the database file goes -- so a
    directory called ``store.db-journal`` beside the store left ``destroy()``
    raising with the database still on disk and nothing holding it open. Only
    a plain file can be a sidecar SQLite wrote, which is the rule the
    containment oracle already applies to the same three names.
    """
    backend = SqliteBackend(str(storage_dir / "store.db"))
    backend.serialize("k", "v")

    neighbour = storage_dir / "store.db-journal"
    neighbour.mkdir()

    try:
        backend.destroy()

        assert not (storage_dir / "store.db").exists(), (
            "destroy() left the database behind"
        )
        assert neighbour.is_dir(), (
            "destroy() removed a neighbour it did not write"
        )
    finally:
        for leftover in storage_dir.iterdir():
            _remove(leftover)


@pytest.mark.skipif(
    os.name != "posix", reason="symlinks need privilege on Windows"
)
def test_destroy_through_a_symlink_leaves_the_neighbours_alone(storage_dir):
    """``destroy()`` may remove the store and nothing else standing beside it.

    SQLite alone, because it is the one backend that names a *neighbouring*
    file: the WAL sidecars are the database's own name plus a suffix. The name
    it has to work from is the path the caller gave, and that is not the one
    the library uses -- SQLite resolves a link, so a store opened as
    ``alias.db`` keeps its WAL beside ``real.db``. Appending to the alias
    therefore names two files this store never created, and removes whatever a
    neighbour happens to have called that.

    What is left standing is deliberate: ``destroy()`` unlinks the path it was
    given, which is the link, and the target it points at is somebody's
    decision to have made a link to, not this call's to undo.
    """
    real = storage_dir / "real.db"
    real.touch()
    alias = storage_dir / "alias.db"
    alias.symlink_to(real)

    # Not a sidecar. Nothing wrote it but this test, and it is named after the
    # alias, which is exactly the name SQLite never uses.
    bystander = storage_dir / "alias.db-wal"
    bystander.write_text("someone else's file")

    backend = SqliteBackend(str(alias))
    backend.serialize("k", "v")

    try:
        backend.destroy()

        assert bystander.exists(), "destroy() removed a file it did not create"
        assert bystander.read_text() == "someone else's file", (
            "destroy() overwrote a file it did not create"
        )
        assert not os.path.lexists(alias), "destroy() left the link it was given"
        assert real.exists(), "destroy() removed the link's target"
    finally:
        for leftover in storage_dir.iterdir():
            if leftover.is_symlink():
                leftover.unlink()
            else:
                _remove(leftover)


@pytest.mark.xfail(
    strict=True,
    reason="__exit__ calls close(), which destroys the storage (issue 3.1)",
)
def test_context_manager_closes_but_does_not_destroy(backend_cls, storage_dir):
    """Leaving a ``with`` block releases handles and keeps the data."""
    d, path = _build_unregistered(backend_cls, storage_dir)

    with d:
        d["k"] = "v"

    try:
        assert os.path.exists(path), "leaving the with-block destroyed the storage"
    finally:
        _remove(path)


def test_temporary_store_is_destroyed_on_close(backend_cls):
    """A scratch store is the one case that *should* clean itself up on close.

    Destroy-on-close becomes opt-in rather than the default, so ``temporary()``
    has to keep today's convenience for callers who genuinely want it.

    Cleans up in a ``finally`` because a temporary store lives outside
    ``storage_dir`` -- under the system temp directory -- where the autouse leak
    detector cannot see it. If close() ever stops destroying, this test would
    otherwise leave files on the machine every run.

    Green since issue 2.1 gave ``temporary()`` a constructor, but green for the
    wrong reason: ``close()`` still destroys *every* store, so this passes on
    the defect 3.1 exists to remove rather than on anything opt-in. It is the
    guard that 3.1 must keep green while making close non-destructive -- if it
    goes red there, destroy-on-close was taken away from the one caller that
    wanted it.
    """
    backend = backend_cls.temporary()
    path = backend.storage_path
    try:
        d = EffiDict(
            disk_backend=backend,
            policy=DEFAULT_POLICY(),
            max_in_memory=2,
        )
        d["k"] = "v"

        d.close()

        assert not os.path.exists(path), "a temporary store outlived close()"
    finally:
        _remove(path)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "close() destroys the storage instead of writing the cache out; nothing "
        "flushes (issues 1.4, 3.1)"
    ),
)
def test_dirty_entries_are_flushed_on_close(backend_cls, make_dict, backend_spy):
    """close() must write out whatever the cache still holds.

    Asserted with the call spy rather than by reopening, so this stays a statement
    about ``close()`` alone -- issue 0.5 owns the reopen-and-read version.
    """
    d = make_dict(max_in_memory=100)
    for i in range(5):
        d[f"k{i}"] = f"v{i}"
    assert d._store.backend.keys() == [], "precondition: nothing spilled yet"

    with backend_spy(d._store.backend) as spy:
        d.close()

        written = spy.count("serialize") + spy.count("write_many")
        assert written > 0, "close() persisted nothing before releasing the store"
