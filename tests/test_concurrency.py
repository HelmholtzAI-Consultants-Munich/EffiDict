"""Specs for thread safety and worker-process access.

Everything here is marked ``stress``: these are the specs whose failures depend on
scheduling, so CI runs them repeatedly rather than once.

Which marker each test carries is deliberate, following the rule written into
``test_dict_conformance.py``: a ``strict`` xfail is a claim that the defect shows
up on *every* run, so only deterministic probes get one. Measured here:

* a single cross-thread backend operation used to fail 5/5 on SQLite --
  deterministic, strict -- and since issue 2.3 set ``check_same_thread=False``
  it fails on nothing, so the marker is applied to an empty table;
* the blocking-eviction probe is deterministic by construction -- strict;
* a worker reading an HDF5 store the parent still held failed 3/3 on the lock,
  which is deterministic and was strict until ``__getstate__`` started
  releasing the handle; it now carries no marker;
* joblib destroying the shared storage used to happen 5/5 and now happens on
  nothing: a worker's copy is read-only and ``destroy`` consults the mode, so
  that spec carries no marker at all;
* a *particular* worker's read used to fail 2-3/5 for the same reason, and what
  is left of it is HDF5 alone, refusing a second process by its own file lock
  3/3 -- deterministic, so strict, and applied to that backend only;
* the 8-thread race fails 5/5 at high cache pressure but is still a race --
  non-strict, with the deterministic pins named;
* a read or a write holding the HDF5 handle while the store was pickled lost
  the handle underneath it -- 4 reader threads against one ``pickle.dumps``
  failed on the first pickle -- and the two specs that pin it park the
  operation on an event rather than racing it, so they are deterministic and
  carry no marker.

The three multiprocess specs are written against the Phase 5b contract and stay
``xfail`` rather than skipped, so the boundary is documented rather than hidden.
"""

from __future__ import annotations

import os
import pickle
import sqlite3
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import pytest

from effidict import (
    EffiDict,
    Hdf5Backend,
    JSONBackend,
    LRUPolicy,
    PickleBackend,
    SqliteBackend,
)

from .conftest import backend_marks, release_store
from .helpers import (
    HOLD_SECONDS,
    WAIT_SECONDS,
)

pytestmark = pytest.mark.stress

REPO_ROOT = str(Path(__file__).resolve().parents[1])

#: Backends that survive a pickle round-trip. All four since issue 2.3: what
#: crosses the boundary is the path and a read-only mode, and the handle --
#: a ``sqlite3.Connection`` or an ``h5py.File``, neither of them picklable --
#: is dropped and reopened in the child.
PICKLABLE_BACKENDS = {PickleBackend, JSONBackend, SqliteBackend, Hdf5Backend}

#: Handle types that must never survive a pickle round-trip. Checked by type
#: rather than by attribute name so a backend that renames its handle does not
#: quietly stop being checked. ``h5py`` is optional, so its file type joins
#: only when it is installed.
LIVE_HANDLE_TYPES: tuple = (sqlite3.Connection, sqlite3.Cursor)
try:
    import h5py as _h5py
except ImportError:  # pragma: no cover - exercised only without h5py
    pass
else:
    LIVE_HANDLE_TYPES += (_h5py.File,)

#: Backends whose handle is bound to the thread that opened it. Empty since
#: issue 2.3 set ``check_same_thread=False``; kept as the table the spec reads
#: so a backend that acquires an affinity has somewhere to be declared.
THREAD_AFFINE_BACKENDS = set()

#: The worker-process specs below run over this set rather than the matrix: a
#: backend that cannot be pickled never reaches a worker, so parametrizing over
#: all four would only re-report whatever stopped it, which
#: ``test_all_backends_are_picklable`` already owns. Since issue 2.3 the two
#: are the same four backends and the restriction selects nothing, which is the
#: point of reading the table rather than naming backends here: when one stops
#: being picklable, these specs follow without being edited.
#:
#: Built through ``backend_marks`` rather than from the bare classes. Naming
#: ``backend_cls`` in a ``parametrize`` overrides the fixture, and with it the
#: optional-dependency skips the fixture would have applied -- which began to
#: matter when issue 2.3 put ``Hdf5Backend`` in this set. Without h5py
#: installed these four specs then built a backend that raises ``ImportError``:
#: the unmarked spec reported it as a failure, and the three xfailed ones
#: absorbed it, which is the drift their own docstrings warn about.
over_picklable_backends = pytest.mark.parametrize(
    "backend_cls",
    [
        pytest.param(cls, id=cls.__name__, marks=backend_marks(cls))
        for cls in sorted(PICKLABLE_BACKENDS, key=lambda c: c.__name__)
    ],
)


WORKER_KEYS = {f"k{i}": f"v{i}" for i in range(6)}


def _build(backend, max_in_memory=2):
    return EffiDict(
        disk_backend=backend,
        policy=LRUPolicy(),
        max_in_memory=max_in_memory,
    )


# Module-level so joblib can pickle them by reference.
def _worker_read(store, key):
    try:
        return store[key]
    except Exception as exc:  # noqa: BLE001 - reported, not raised, across the boundary
        return f"<{type(exc).__name__}>"


def _worker_write(store, key, value):
    try:
        store[key] = value
        return "wrote"
    except Exception as exc:  # noqa: BLE001
        return f"<{type(exc).__name__}: {exc}>"


# --------------------------------------------------------------------------
# threads
# --------------------------------------------------------------------------


def test_backend_is_usable_from_another_thread(request, backend_cls, storage_dir):
    """A backend opened in one thread must be usable from another.

    The deterministic half of thread safety. It was also the reason the stress
    test below could not be strict: SQLite bound its connection to the creating
    thread, so a single cross-thread read failed every time with no race
    involved. Issue 2.3 removed that refusal, and
    ``THREAD_AFFINE_BACKENDS`` is empty -- the branch below now marks nothing
    and is kept as the table's reader, so a backend that acquires an affinity
    has somewhere to declare it.
    """
    if backend_cls in THREAD_AFFINE_BACKENDS:
        request.applymarker(
            pytest.mark.xfail(
                strict=True,
                reason=(
                    "sqlite3 connections are bound to the thread that opened "
                    "them; check_same_thread is not set (issue 2.3)"
                ),
            )
        )

    backend = backend_cls(str(storage_dir / "store"))
    try:
        backend.serialize("k", "v")
        observed = {}

        def read():
            try:
                observed["value"] = backend.deserialize("k")
            except Exception as exc:  # noqa: BLE001
                observed["error"] = exc

        # daemon, like every other probe thread here. If the backend call
        # deadlocks, join() below reports the timeout and the assertion fails --
        # but a *non*-daemon thread then keeps the interpreter alive at exit
        # while the fixture closes the backend underneath it, so the CI job
        # hangs forever instead of reporting the failure it already found.
        reader = threading.Thread(target=read, name="cross-thread-reader", daemon=True)
        reader.start()
        reader.join(10)
        assert not reader.is_alive(), "the reading thread did not finish within 10s"

        assert "error" not in observed, (
            f"reading from another thread raised {observed['error']!r}"
        )
        assert observed["value"] == "v"
    finally:
        release_store(backend)


def test_concurrent_writers_see_every_key(request, backend_cls, make_dict):
    """Eight threads writing their own keys must each read their own back.

    Issue 1.2 closed the eviction gap -- the store writes a victim out before
    dropping it, under one lock -- so the three file-backed backends now pass
    outright. SQLite kept the marker for the ``ProgrammingError`` it raised
    across threads; issue 2.3 removed that, and what is left is the thread
    *safety* the connection still lacks, which waits on the lock from issue
    5.1. Not strict, and that is why it reads as an XPASS today rather than a
    failure: scheduling decides which thread reaches the connection first, and
    a bet that every run loses is the kind of marker that XPASSes in CI at the
    worst moment. The deterministic
    pins for the same defects are ``test_backend_is_usable_from_another_thread``
    above and ``test_reader_never_observes_a_key_mid_eviction`` below, plus 0.4's
    ``test_no_key_is_ever_absent_from_both_tiers``.

    The cache is kept small on purpose: with room for the whole working set the
    eviction gap never opens and the race cannot be observed at all.
    """
    if backend_cls is SqliteBackend:
        request.applymarker(
            pytest.mark.xfail(
                strict=False,  # a race; see the docstring
                reason=(
                    "concurrent writers lose keys: the SQLite connection is "
                    "reachable from every thread but not serialised between "
                    "them, which waits on the lock from issue 5.1"
                ),
            )
        )

    d = make_dict(max_in_memory=2)
    failures = []

    def worker(index):
        try:
            for i in range(200):
                key = f"t{index}_{i}"
                d[key] = key
                assert d[key] == key, f"{key} read back wrong"
        except Exception as exc:  # noqa: BLE001
            failures.append(f"thread {index}: {type(exc).__name__}: {exc}")

    threads = [
        # daemon: a writer wedged on a backend lock must not outlive the test
        # and hang the interpreter at exit (see the cross-thread reader above).
        threading.Thread(target=worker, args=(i,), name=f"writer-{i}", daemon=True)
        for i in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)

    # join() returning proves nothing on its own -- it also returns on timeout.
    # Asserted before the failure list, because a hung writer means teardown is
    # about to destroy a store that a live thread is still using.
    still_running = [thread.name for thread in threads if thread.is_alive()]
    assert not still_running, f"writers did not finish within 60s: {still_running}"

    assert not failures, f"{len(failures)} of 8 writers failed: {failures[:3]}"

    # Each writer's in-loop read-back only proves the key survived until the next
    # statement in that thread. A sibling can clobber or drop it a moment later
    # and every worker still finishes clean, so the name of this test was a
    # stronger claim than its assertions. Re-read the whole keyspace now that
    # nothing is writing.
    expected = {f"t{index}_{i}": f"t{index}_{i}" for index in range(8) for i in range(200)}

    # Every lookup goes through this, membership included. Both ``in`` and
    # ``[]`` consult the backend, and after eight threads have hammered it those
    # calls themselves raise -- KeyError from the eviction gap, and on SQLite
    # ProgrammingError from thread affinity (issue 2.3). A raw exception here
    # replaces this test's diagnostic with a bare traceback: measured at 4 of 28
    # matrix cases reporting nothing about what the race actually lost. Turning
    # the exception into the observed value keeps it a finding and reports it
    # alongside the keys that went missing.
    def read(key):
        try:
            return d[key]
        except Exception as exc:  # noqa: BLE001 - the failure is the finding
            return f"<{type(exc).__name__}: {exc}>"

    observed = {key: read(key) for key in expected}
    wrong = {key: value for key, value in observed.items() if value != expected[key]}
    assert not wrong, (
        f"{len(wrong)} of {len(expected)} keys did not survive the race "
        f"(first few: {dict(list(wrong.items())[:3])})"
    )


def test_reader_never_observes_a_key_mid_eviction(backend_cls, make_dict):
    """A reader must never see a key vanish while it is being written out.

    Deterministic by construction: the probe blocks *inside* ``serialize`` on an
    event and the reader runs while the write is held open, so there is no timing
    assumption. Complements 0.4's version of this invariant -- that one asserts
    the tier state, this one asserts what a concurrent reader observes.

    A reader that *blocks* is a pass, not a failure. ``Store`` holds a lock
    across tier updates (I4), so after issue 1.2 the correct behaviour is for
    this reader to wait for the eviction and then succeed -- it never observes
    the key as absent, which is the whole claim. An earlier version of this probe
    asserted ``not reader.is_alive()`` and therefore failed on a *correct* locked
    implementation: measured against a simulated one, it failed with "the reader
    blocked indefinitely" for both a compliant and a non-compliant store. What
    must never happen is the reader returning an error, which is exactly what it
    does today.

    Nothing here waits on a clock to decide *which* of those happened. Two events
    do it: the reader announces that it has entered the read path, and announces
    again when it leaves. A short grace period would be a scheduling assumption --
    a reader that had not been scheduled yet looks identical to one that
    blocked, and releasing the writer at that point lets a drop-then-write
    implementation answer from post-write state and XPASS a strict marker, five
    times per stress run. The waits below are 10s liveness bounds, the same ones
    used elsewhere in this file, not timing discriminators.

    Blanket again since issue 2.3. It was backend-scoped for one release:
    issue 1.2 made eviction write *then* drop, and on SQLite that write failed
    outright with the thread-affinity error -- the connection was opened on the
    main thread and the eviction ran on a worker -- which this probe asserts
    rather than swallows. ``check_same_thread=False`` removed the refusal.
    """
    d = make_dict(max_in_memory=2)
    d["k0"] = "v0"
    d["k1"] = "v1"

    original = d._store.backend.serialize
    started = threading.Event()
    release = threading.Event()
    victim = {}
    writer_error = {}

    def blocking_serialize(key, value):
        victim["key"] = key
        started.set()
        release.wait(HOLD_SECONDS)
        return original(key, value)

    def write():
        # Recorded rather than raised: on SQLite the real write fails with
        # ProgrammingError (issue 2.3), and an unhandled thread exception would
        # surface as a warning that obscures this test's finding.
        try:
            d["k2"] = "v2"
        except Exception as exc:  # noqa: BLE001
            writer_error["exc"] = exc

    d._store.backend.serialize = blocking_serialize
    writer = threading.Thread(target=write, daemon=True)
    writer.start()
    try:
        assert started.wait(WAIT_SECONDS), "eviction never reached the backend"
        key = victim["key"]

        observed = {}
        entered = threading.Event()
        finished = threading.Event()

        # Fired from *inside* the lookup, not before it. Setting an event at the
        # top of the thread body only proves the thread was scheduled: it can be
        # descheduled between that line and the subscript, the writer finishes,
        # and the probe then reports a mid-eviction read that never happened.
        # Patched on the instance and restored in the finally below, like the
        # blocking serialize above. Issue 1.2 moved this delegation to
        # ``Store.get``, and the hook moved with it.
        original_lookup = d._store.get

        def instrumented_lookup(wanted):
            if wanted == key:
                entered.set()
            return original_lookup(wanted)

        d._store.get = instrumented_lookup

        def read():
            try:
                observed["value"] = d[key]
            except Exception as exc:  # noqa: BLE001
                observed["error"] = exc
            finally:
                finished.set()

        reader = threading.Thread(target=read, daemon=True, name="mid-eviction-reader")
        reader.start()

        # Distinguishes "not scheduled yet" from "blocked on the lock", which a
        # timer cannot. If this fails the machine is wedged, not the store.
        #
        # Known residual gap: the hook fires on entry to the lookup, so a reader
        # descheduled between that and the read itself is still indistinguishable
        # from one blocked on a lock -- both leave `observed` empty, and the
        # post-release assertions below then pass against a drop-then-write
        # store. The window is one call wide and the probe waits WAIT_SECONDS
        # with the write held, so it is narrow rather than closed. Closing it
        # needs a hook at the lock boundary itself, which arrives with the
        # `Lock` protocol in issue 5.1; this spec should take it then.
        assert entered.wait(WAIT_SECONDS), "the reader never entered the lookup"

        # The write is still held, so whatever the reader returns here it formed
        # mid-eviction. If it has not returned, it is waiting on the Store lock.
        #
        # This is the one wait that costs something: once a lock exists the
        # reader legitimately never returns, so each backend spends the full
        # bound here -- about 40s for the matrix, and the stress step repeats it
        # five times. Deliberate. Shortening it would turn the bound back into a
        # discriminator, and the probe would then pass a drop-then-write store
        # whose reader simply had not been scheduled yet. Verified both ways:
        # unlocked, a drop-then-write store is caught in 0.0s with KeyError;
        # locked, both orderings pass, which is correct because the lock hides
        # the gap from readers and the ordering itself is 0.4's to pin.
        answered_mid_eviction = finished.wait(WAIT_SECONDS)

        assert "error" not in observed, (
            f"a concurrent reader saw {key!r} as {observed['error']!r} while its "
            f"write was still in flight"
        )

        release.set()
        assert finished.wait(WAIT_SECONDS), (
            "the reader never finished, even after the eviction was released"
        )
        assert "error" not in observed, (
            f"a concurrent reader blocked through the eviction and then still "
            f"failed with {observed.get('error')!r}"
        )
        assert observed["value"] == f"v{key[1:]}", (
            f"reader saw {observed['value']!r}, expected {f'v{key[1:]}'!r} "
            f"(answered mid-eviction: {answered_mid_eviction})"
        )

        # The writer's own outcome is asserted too, and only after the reader
        # checks above so the primary finding is reported first. Recording the
        # error without asserting it would let this probe XPASS once the eviction
        # ordering is fixed while SQLite's write was still failing on thread
        # affinity -- a pass claiming more than it proved.
        release.set()
        writer.join(WAIT_SECONDS)
        assert not writer.is_alive(), (
            f"the evicting writer did not finish within {WAIT_SECONDS}s"
        )
        assert "exc" not in writer_error, (
            f"the eviction itself failed with {writer_error['exc']!r}, so this "
            f"probe never observed a completed write"
        )
    finally:
        release.set()  # idempotent; frees the writer if an assertion above failed
        writer.join(WAIT_SECONDS)
        d._store.backend.serialize = original
        if "instrumented_lookup" in locals():
            d._store.get = original_lookup


# --------------------------------------------------------------------------
# crossing a process boundary
# --------------------------------------------------------------------------


def test_all_backends_are_picklable(request, backend_cls, storage_dir):
    """Every backend must survive a pickle round-trip.

    A store that cannot be pickled cannot reach a joblib worker at all, so this
    gates every other spec in this section. Since issue 2.3 all four pass and
    the branch below marks nothing; it stays because ``PICKLABLE_BACKENDS`` is
    a claim about reality that ``test_picklable_backend_table_matches_reality``
    re-derives, not a list to be kept in step by hand.
    """
    if backend_cls not in PICKLABLE_BACKENDS:
        request.applymarker(
            pytest.mark.xfail(
                strict=True,
                reason=(
                    f"{backend_cls.__name__} holds a live handle that pickle "
                    f"cannot serialise (issue 2.3)"
                ),
            )
        )

    backend = backend_cls(str(storage_dir / "store"))
    revived = None
    try:
        backend.serialize("k", "v")

        revived = pickle.loads(pickle.dumps(backend))

        # Closed before the copy reads, for the reason spelled out in the spec
        # below: with the original still open, HDF5's lazy reopen does not
        # happen at all.
        backend.close()

        assert revived.deserialize("k") == "v"
    finally:
        # The revived object is a second live handle on the same storage -- a
        # sqlite3.Connection or an h5py.File of its own. Leaving it open leaks a
        # descriptor for the rest of the session and, on Windows, blocks cleanup
        # of the storage this test just wrote.
        for handle in (revived, backend):
            if handle is not None:
                release_store(handle)


def test_a_pickled_backend_carries_no_live_handle(backend_cls, storage_dir):
    """The path crosses the boundary; the handle is opened on the far side.

    Stronger than "pickling succeeds", which the spec above covers. A handle
    that survived the trip would be the worse outcome of the two: a descriptor
    shared across a fork carries one file offset and one set of locks between
    two processes that each believe they own it, so it would work until two
    readers moved it under each other. Nothing live is the whole claim.

    Lazily is the other half, and it is the same assertion: nothing is open on
    arrival, because unpickling is not where reading happens. joblib unpickles
    wherever it likes and may do it more than once per task.
    """
    backend = backend_cls(str(storage_dir / "store"))
    revived = None
    try:
        backend.serialize("k", "v")

        revived = pickle.loads(pickle.dumps(backend))

        live = sorted(
            name
            for name, value in vars(revived).items()
            if isinstance(value, LIVE_HANDLE_TYPES)
        )
        assert not live, f"a live handle crossed the boundary: {live}"

        # Closed first, and the spec is weaker without it. HDF5 hands a second
        # open of the same path *in the same process* the identifier it
        # already holds: measured, the two files compare equal and the ``"r"``
        # that was asked for comes back as ``"r+"``. So with the original open
        # there is no lazy reopen to observe, and the assertion below would be
        # reading through the very handle this spec exists to prove was not
        # carried across.
        #
        # Between processes the original holds nothing to share: pickling
        # released its handle, which is what lets a worker in at all. That is
        # ``test_a_pickled_backend_is_readable_while_the_original_is_alive``,
        # and it is a different claim from this one.
        backend.close()

        # And the lazy open, when it does happen, reaches the same store.
        assert revived.deserialize("k") == "v"
    finally:
        if revived is not None:
            revived.close()
        release_store(backend)


def test_a_pickled_backend_will_not_write(backend_cls, storage_dir):
    """A store that arrived from somewhere else is a reader.

    One process owns the store and holds a cache of keys that are not on disk
    yet, so a child that wrote would be writing underneath an owner that does
    not know it happened -- and on the two file-per-key backends nothing
    underneath would stop it, since their writes are ``open`` and
    ``os.remove`` on a directory the child may well be allowed to write.

    The refusal is asserted for both single-key writes, since a delete corrupts
    as thoroughly as a write and reaches the store by a different method.
    """
    backend = backend_cls(str(storage_dir / "store"))
    revived = None
    try:
        backend.serialize("k", "v")
        revived = pickle.loads(pickle.dumps(backend))

        for write in (lambda: revived.serialize("k", "other"),
                      lambda: revived.del_item("k")):
            with pytest.raises(PermissionError) as refused:
                write()
            assert "read" in str(refused.value).lower(), (
                f"refusal does not say the store is read-only: {refused.value}"
            )

        assert backend.deserialize("k") == "v", "the store was written anyway"
    finally:
        if revived is not None:
            revived.close()
        release_store(backend)


def test_a_pickled_backend_will_not_destroy_the_store(backend_cls, storage_dir):
    """And a delete of the whole store is the one that had no refusal at all.

    The companion to the spec above, and the gap it closes is the wider of the
    two: ``mode`` was consulted on writes and nowhere else, so the copy a
    worker receives could not change one key and could remove every key there
    is. That is not hypothetical for this library -- a worker copy's
    ``__del__`` runs when its task ends and reaches ``destroy()`` through
    ``close()``, which is the oligo-designer-toolsuite failure that
    ``test_joblib_workers_do_not_destroy_storage`` pins.

    This does not make that spec pass. It still fails, and must: the owning
    process destroys its own store on collection, and only
    ``Store.owns_storage`` in issue 3.1 separates owning from holding. What
    this asserts is the half the mode can answer on its own -- a store reached
    through a pickle is a reader, in the one respect where "reader" was not
    being enforced.
    """
    backend = backend_cls(str(storage_dir / "store"))
    revived = None
    try:
        backend.serialize("k", "v")
        path = backend.storage_path
        revived = pickle.loads(pickle.dumps(backend))

        with pytest.raises(PermissionError) as refused:
            revived.destroy()
        assert "read" in str(refused.value).lower(), (
            f"refusal does not say the store is read-only: {refused.value}"
        )

        assert os.path.exists(path), "the read-only copy destroyed the store"
        assert backend.deserialize("k") == "v", "the store did not survive intact"
    finally:
        if revived is not None:
            revived.close()
        release_store(backend)


_READER = textwrap.dedent(
    """
    import pickle, sys
    sys.path.insert(0, {repo!r})
    backend = pickle.loads(sys.stdin.buffer.read())
    print(backend.deserialize("k"))
    """
)


def test_a_pickled_backend_is_readable_while_the_original_is_alive(
    backend_cls, storage_dir
):
    """Handing a store out must not require giving it up.

    The deterministic pin for what ``test_joblib_workers_can_read`` exercises
    through a process pool, and the half of it that was HDF5's alone. Its lock
    refuses a reader while any writer holds the file and does not ask whether
    that writer has work left, so a parent that had written everything and
    flushed refused 300 reads out of 300 -- the arrangement
    ``Hdf5Backend.__init__`` calls the supported one was the arrangement it
    could not do.

    Asserted in both directions, because releasing the handle has to be
    distinguishable from closing it. A backend that answered this spec by
    ending itself would be no use to the caller who still holds it, and the
    reads and the write after the child are what say the difference. A
    subprocess rather than ``multiprocessing``, following the Phase 5b specs
    below: a failure shows the child's own traceback.
    """
    backend = backend_cls(str(storage_dir / "store"))
    try:
        backend.serialize("k", "v")

        # The parent is neither closed nor collected here. That is the point.
        blob = pickle.dumps(backend)
        child = subprocess.run(
            [sys.executable, "-c", _READER.format(repo=REPO_ROOT)],
            input=blob,
            capture_output=True,
            timeout=120,
        )

        assert child.returncode == 0, (
            f"a child could not read the store the parent still holds:\n"
            f"{child.stderr.decode()}"
        )
        assert child.stdout.decode().strip() == "v"

        assert backend.deserialize("k") == "v", "the parent lost its own store"
        backend.serialize("later", "w")
        assert backend.deserialize("later") == "w", (
            "the parent could not write after handing the store out"
        )
    finally:
        release_store(backend)


#: How long a handle release that nothing excludes is given to get through.
#: A liveness bound in one direction only: the two specs below assert what the
#: operation in flight returned, never how long anything took, so a release
#: slower than this makes them miss a defect rather than report one that is
#: not there. Measured, an unexcluded release finished in under a millisecond.
RELEASE_SECONDS = 1.0


def _hdf5_only(test):
    """Apply the skip the matrix fixture gives HDF5, to an unparametrized spec.

    The two specs below are HDF5's alone -- it is the only backend that holds
    a handle between calls, so it is the only one with a handle to lose -- and
    parametrizing over a single backend to get the skip would only hide that.
    The reason still comes from ``backend_marks``, so an optional dependency
    is declared in one place.
    """
    for mark in backend_marks(Hdf5Backend):
        test = mark(test)
    return test


class _PausingHdf5Backend(Hdf5Backend):
    """An ``Hdf5Backend`` that can be parked once with a handle in hand.

    The window this stands for is a few bytecodes wide: an operation reaches
    through :attr:`Hdf5Backend.file`, and everything it does next -- a
    dataset, its attributes, its values -- is against objects that closing the
    file invalidates. Measured on the unfixed code, four reader threads
    against one ``pickle.dumps`` and a 1 us switch interval failed on the
    first pickle with ``RuntimeError: Unable to synchronously get dataspace
    (identifier is not of specified type)``. Holding the window open with an
    event is what turns that into a spec; the real race is what it stands for,
    and the spec must not depend on how the real one is scheduled.

    Armed explicitly rather than on first use, because the operation that sets
    the fixture up reaches the handle too.
    """

    def __init__(self, *args, **kwargs):
        self.reached = threading.Event()
        self.resume = threading.Event()
        self.armed = False
        super().__init__(*args, **kwargs)

    @property
    def file(self):
        handle = super().file
        if self.armed:
            self.armed = False
            self.reached.set()
            self.resume.wait(WAIT_SECONDS)
        return handle


def _park_then_pickle(backend, work):
    """Run ``work`` until it has a handle, pickle the backend, let it finish.

    Returns what ``work`` returned, or re-raises what it raised, which is the
    whole of what the two specs assert on. The release is given
    ``RELEASE_SECONDS`` to complete: unexcluded it takes none of that and the
    handle is gone before ``work`` resumes, which is the arrangement that used
    to fail; excluded it is still waiting when the bound runs out, and waiting
    is the fix.
    """
    outcome = {}

    def run():
        try:
            outcome["value"] = work()
        except BaseException as exc:  # noqa: BLE001 - re-raised below, in the test
            outcome["error"] = exc

    worker = threading.Thread(target=run)
    released = threading.Event()

    def release():
        pickle.dumps(backend)
        released.set()

    pickler = threading.Thread(target=release)
    try:
        backend.armed = True
        worker.start()
        assert backend.reached.wait(WAIT_SECONDS), (
            "the operation never reached the handle"
        )
        pickler.start()
        released.wait(RELEASE_SECONDS)
    finally:
        backend.resume.set()
        worker.join(WAIT_SECONDS)
        pickler.join(WAIT_SECONDS)
    assert not worker.is_alive() and not pickler.is_alive()
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


#: Every operation that reads through the HDF5 handle, with the answer it owes
#: for a store holding ``{"k": "v"}``. One row per operation rather than one
#: spec for the interesting one: they all reach the handle the same way and all
#: go on using what it gave them, so a lock on some of them is not a fix, and a
#: table is what makes the next one that is added fail here rather than pass by
#: not being thought of. ``del_item`` is asked what it did instead of what it
#: returned, since it returns nothing either way.
HANDLE_READS = {
    "count": (lambda b: b.count(), 1),
    "del_item": (lambda b: (b.del_item("k"), b.has("k"))[1], False),
    "deserialize": (lambda b: b.deserialize("k"), "v"),
    "has": (lambda b: b.has("k"), True),
    "keys": (lambda b: b.keys(), ["k"]),
}


@_hdf5_only
@pytest.mark.parametrize("operation", sorted(HANDLE_READS))
def test_pickling_does_not_take_the_handle_from_a_read_in_flight(
    storage_dir, operation
):
    """An operation part-way through the handle must finish, pickle or no pickle.

    ``__getstate__`` lets go of the HDF5 handle, and it runs on whichever
    thread called ``pickle`` -- not under :class:`Store`'s lock, and not
    coverable by it: measured, ``Store.__getstate__`` has returned before the
    backend's is entered, so a lock held there spans the state copy and
    nothing else. The handle therefore needs a lock of its own, and this is
    what it is for.

    Asserted on the answer rather than on the handle, because the handle is
    the mechanism and the answer is the contract: a worker being handed the
    store is not a reason for a reader in this process to see a closed file.
    """
    call, expected = HANDLE_READS[operation]
    backend = _PausingHdf5Backend(str(storage_dir / "store.h5"))
    try:
        backend.serialize("k", "v")
        assert _park_then_pickle(backend, lambda: call(backend)) == expected
    finally:
        backend.resume.set()
        release_store(backend)


@_hdf5_only
def test_pickling_does_not_take_the_handle_from_a_write_in_flight(storage_dir):
    """The same, for the half of ``serialize`` that replaces an existing key.

    Overwriting is the case that shows it. ``serialize`` deletes the old
    dataset before creating the new one, and h5py answers ``False`` to ``in``
    on a file that has been closed rather than refusing -- so a release
    landing between those two steps turned a replacement into a create over a
    name that is still there, and the write failed outright instead of losing
    the race quietly.
    """
    backend = _PausingHdf5Backend(str(storage_dir / "store.h5"))
    try:
        backend.serialize("k", "first")
        _park_then_pickle(backend, lambda: backend.serialize("k", "second"))
        assert backend.deserialize("k") == "second"
    finally:
        backend.resume.set()
        release_store(backend)


def test_sqlite_is_configured_for_shared_access(storage_dir):
    """The three settings that make a shared SQLite store usable, read back.

    Asserted rather than assumed because each one is invisible until the moment
    it is needed: WAL shows only when a reader meets a writer, the busy timeout
    only when two writers meet. A connection that quietly lost them behaves
    exactly like one that has them until then, which is the worst time to find
    out.

    Read off a live connection rather than from the statements that set them --
    ``journal_mode`` lives in the database file and could have been refused,
    and the point is what the connection ended up with.
    """
    backend = SqliteBackend.create(str(storage_dir / "store.db"))
    revived = None
    try:
        assert backend.conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert backend.conn.execute("PRAGMA busy_timeout").fetchone()[0] > 0, (
            "a contended statement would raise SQLITE_BUSY rather than wait"
        )
        # NORMAL is 1. FULL (2) is the default outside WAL and buys durability
        # WAL already provides short of power loss, at an fsync per commit.
        assert backend.conn.execute("PRAGMA synchronous").fetchone()[0] == 1

        # The worker's connection is the one that meets a held write lock, and
        # it is opened by different code, so it is asserted separately.
        revived = pickle.loads(pickle.dumps(backend))
        assert revived.conn.execute("PRAGMA busy_timeout").fetchone()[0] > 0

        # Read-only in the connection, not only in the wrapper's own check:
        # the URI mode is what still refuses if anything reaches past it.
        with pytest.raises(sqlite3.OperationalError):
            revived.conn.execute("REPLACE INTO data VALUES ('x', '1')")
    finally:
        if revived is not None:
            revived.close()
        release_store(backend)


def test_picklable_backend_table_matches_reality(backend_cls, storage_dir):
    """Re-derive ``PICKLABLE_BACKENDS`` so the literal set cannot go stale."""
    backend = backend_cls(str(storage_dir / "store"))
    try:
        try:
            pickle.dumps(backend)
            picklable = True
        except Exception:  # noqa: BLE001
            picklable = False

        assert picklable == (backend_cls in PICKLABLE_BACKENDS), (
            f"{backend_cls.__name__}: table says "
            f"{backend_cls in PICKLABLE_BACKENDS}, reality says {picklable}"
        )
    finally:
        release_store(backend)


@over_picklable_backends
def test_the_facade_survives_a_pickle_round_trip(backend_cls, storage_dir):
    """A store has to reach a worker before anything about workers is testable.

    ``Store`` holds a lock and a ``threading.Lock`` cannot be pickled, so
    without hooks the whole facade is unpicklable and joblib fails at dispatch.

    Deliberately unmarked, which is the point of it existing separately. The
    three worker specs below are all xfail against storage-ownership defects
    (issue 3.1), and an xfail is satisfied by *any* failure -- so when the lock
    arrived with issue 1.2 all six of them quietly started failing at
    ``cannot pickle '_thread.lock'`` instead, and went on reporting green for a
    defect none of them was reaching any more.
    """
    backend = backend_cls(str(storage_dir / "store"))
    try:
        d = _build(backend, max_in_memory=4)
        for key, value in WORKER_KEYS.items():
            d[key] = value

        revived = pickle.loads(pickle.dumps(d))

        assert dict(revived.items()) == WORKER_KEYS, (
            f"the revived store does not hold what the original did: "
            f"{dict(revived.items())}"
        )
    finally:
        release_store(backend)


@over_picklable_backends
def test_joblib_workers_can_read(backend_cls, storage_dir):
    """Worker processes must be able to read the store handed to them.

    All four now do, and it took two fixes that looked like one. This was a
    non-strict expected failure at 2-3 runs in 5 because a sibling worker's
    ``__del__`` destroyed the store the others were still reading; once
    ``destroy`` consulted the mode, three backends passed and HDF5 kept
    failing 3/3 with ``BlockingIOError``. That second failure was never about
    ownership. HDF5's lock refuses a reader while any writer holds the file,
    and it does not ask whether that writer has work left -- a parent that had
    written everything and flushed refused 300 reads out of 300. Letting go of
    the handle at ``__getstate__`` is what answers it.

    What stays out of contract is a parent that writes *while* workers read.
    Nothing here makes that safe, SWMR included; ``Hdf5Backend.__init__`` says
    why.
    """
    joblib = pytest.importorskip("joblib")

    backend = backend_cls(str(storage_dir / "store"))
    try:
        d = _build(backend, max_in_memory=4)
        for key, value in WORKER_KEYS.items():
            d[key] = value

        results = joblib.Parallel(n_jobs=3)(
            joblib.delayed(_worker_read)(d, key) for key in WORKER_KEYS
        )

        broken = [r for r in results if isinstance(r, str) and r.startswith("<")]
        assert not broken, f"workers could not read: {broken}"
        assert sorted(results) == sorted(WORKER_KEYS.values())
    finally:
        release_store(backend)


@over_picklable_backends
def test_joblib_workers_do_not_destroy_storage(backend_cls, storage_dir):
    """The oligo-designer-toolsuite bug, as a spec.

    Handing a store to workers must leave it intact. The storage used to be
    gone 5/5 by the time ``Parallel`` returns: each worker's copy runs
    ``__del__`` when its task ends, that path reaches ``destroy()``, and
    nothing asked whether the copy owned what it was deleting. ``destroy``
    now consults the mode, which :meth:`DiskBackend.__getstate__` sets to
    ``"r"`` on anything that arrived by pickle, so the copy refuses. Passes
    4/4.

    What is left to issue 3.1 is everything that is not a worker: the owning
    process still destroys its own store when it is collected, and a
    ``copy.copy`` made beside it carries mode ``"a"`` and is refused by
    nothing. ``Store.owns_storage`` is that mechanism;
    ``test_copying_does_not_destroy_the_originals_storage`` is where it is
    pinned, and it is still an expected failure.
    """
    joblib = pytest.importorskip("joblib")

    backend = backend_cls(str(storage_dir / "store"))
    try:
        d = _build(backend, max_in_memory=4)
        for key, value in WORKER_KEYS.items():
            d[key] = value
        path = backend.storage_path
        assert os.path.exists(path), "precondition: the store exists"

        joblib.Parallel(n_jobs=3)(
            joblib.delayed(_worker_read)(d, key) for key in WORKER_KEYS
        )

        assert os.path.exists(path), "the workers destroyed the parent's storage"
        for key, value in WORKER_KEYS.items():
            assert d[key] == value, f"{key} did not survive the workers"
    finally:
        release_store(backend)


@over_picklable_backends
@pytest.mark.xfail(
    strict=True,
    reason=(
        "there is no read-only contract, so a worker's write is accepted and "
        "silently lost when the worker exits (issues 3.1, 5.2)"
    ),
)
def test_worker_write_raises_clearly(backend_cls, storage_dir):
    """A write from a worker process must fail loudly, not silently.

    The concurrency model is one writer process with read-only workers, so a
    worker write is a programming error. Accepting it is the damaging outcome: the
    value lands in a cache that is discarded when the task ends, so the caller
    believes the write happened.
    """
    joblib = pytest.importorskip("joblib")

    backend = backend_cls(str(storage_dir / "store"))
    try:
        d = _build(backend, max_in_memory=4)
        d["existing"] = "v"

        results = joblib.Parallel(n_jobs=2)(
            joblib.delayed(_worker_write)(d, f"from-worker-{i}", "v") for i in range(2)
        )

        refused = [r for r in results if isinstance(r, str) and r.startswith("<")]
        assert len(refused) == len(results), (
            f"a worker write was accepted rather than refused: {results}"
        )
        for message in refused:
            assert "read" in message.lower() or "writ" in message.lower(), (
                f"refusal does not explain that workers are read-only: {message}"
            )

        # Refusing is not the same as not writing. A store that persisted the
        # value and *then* raised would satisfy every assertion above while
        # breaking the read-only contract in the way that actually costs the
        # caller something, so check the parent never saw the keys.
        leaked = [f"from-worker-{i}" for i in range(2) if f"from-worker-{i}" in d]
        assert not leaked, (
            f"a worker write was refused but still reached the store: {leaked}"
        )
    finally:
        release_store(backend)


# --------------------------------------------------------------------------
# Phase 5b: multiple processes writing the same store
# --------------------------------------------------------------------------
#
# Written now and left xfail so the boundary is documented rather than absent.
# These use subprocesses rather than multiprocessing, so a failure shows the
# child's own traceback instead of a pickling error from the process pool.

_WRITER = textwrap.dedent(
    """
    import sys
    sys.path.insert(0, {repo!r})
    from effidict import EffiDict, {backend}, LRUPolicy

    backend = {backend}.open_or_create({path!r})
    store = EffiDict(
        disk_backend=backend,
        policy=LRUPolicy(),
        max_in_memory=4,
    )
    for key, value in {items!r}.items():
        store[key] = value
    store.flush()
    store.close()
    print("ok")
    """
)


def _writer_command(backend_cls, path, items):
    return [
        sys.executable,
        "-c",
        _WRITER.format(
            repo=REPO_ROOT, backend=backend_cls.__name__, path=path, items=items
        ),
    ]


def _run_writer(backend_cls, path, items):
    """Run one writer to completion. For the specs that need ordering."""
    return subprocess.run(
        _writer_command(backend_cls, path, items),
        capture_output=True,
        text=True,
        timeout=120,
    )


def _run_writers_concurrently(backend_cls, path, items_list):
    """Start every writer *before* waiting on any of them.

    ``subprocess.run`` waits, so collecting results with it runs the writers one
    after another -- which tests sequential persistence, not the concurrent
    contract these specs exist for. Sequential overwrites cannot tear, so an
    implementation with no coordination at all would pass. ``Popen`` starts them
    all first and only then collects.

    Returns ``(returncode, stderr)`` pairs so callers can report the child's own
    traceback rather than just a status.
    """
    processes = [
        subprocess.Popen(
            _writer_command(backend_cls, path, items),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for items in items_list
    ]
    results = []
    for process in processes:
        try:
            _, stderr = process.communicate(timeout=120)
        except subprocess.TimeoutExpired:
            process.kill()
            _, stderr = process.communicate()
            stderr = f"timed out after 120s\n{stderr}"
        results.append((process.returncode, stderr))
    return results


def _writer_failures(results):
    return [stderr.strip()[-400:] for code, stderr in results if code != 0]


@pytest.mark.xfail(
    strict=True,
    reason=(
        "multiple writer processes are out of scope until Phase 5b, and "
        "open_or_create() is still a contract stub (issues 2.1, 5b)"
    ),
)
def test_multiprocess_disjoint_writes_all_visible(backend_cls, storage_dir):
    """Processes writing disjoint key ranges must all be visible afterwards."""
    path = str(storage_dir / "shared")
    ranges = [{f"p{p}_k{i}": f"v{i}" for i in range(4)} for p in range(3)]

    failures = _writer_failures(_run_writers_concurrently(backend_cls, path, ranges))
    assert not failures, "writer processes failed:\n" + "\n".join(failures)

    reader = _build(backend_cls.open(path), max_in_memory=4)
    try:
        for items in ranges:
            for key, value in items.items():
                assert reader[key] == value, f"{key} written by another process is missing"
    finally:
        release_store(reader)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "concurrent writes to one key are out of scope until Phase 5b, and "
        "open_or_create() is still a contract stub (issues 2.1, 5b)"
    ),
)
def test_multiprocess_same_key_writes_are_not_torn(backend_cls, storage_dir):
    """Concurrent writes to one key must leave a value some writer actually wrote.

    Last-writer-wins is acceptable; a torn or absent value is not.
    """
    path = str(storage_dir / "shared")
    candidates = {f"from-p{p}" for p in range(3)}

    # Launched together, not in sequence: three sequential overwrites cannot tear,
    # so a sequential version of this test would pass on an implementation with no
    # write coordination whatsoever.
    failures = _writer_failures(
        _run_writers_concurrently(
            backend_cls, path, [{"contended": value} for value in sorted(candidates)]
        )
    )
    assert not failures, "writer processes failed:\n" + "\n".join(failures)

    reader = _build(backend_cls.open(path), max_in_memory=4)
    try:
        assert reader["contended"] in candidates, (
            f"the contended key holds {reader['contended']!r}, which no writer wrote"
        )
    finally:
        release_store(reader)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "there is no cross-process cache invalidation until Phase 5b, and "
        "open_or_create() is still a contract stub (issues 2.1, 5b)"
    ),
)
def test_stale_cache_is_invalidated_after_external_write(backend_cls, storage_dir):
    """A cached value must not survive another process overwriting it.

    The hard half of multiprocess support, and the reason Phase 5b needs a
    coherence mechanism rather than just a lock: this process has the old value
    cached and nothing tells it the store moved on.
    """
    # Deliberately sequential: the point is that the first value is *cached*
    # before the second write happens, which needs ordering rather than overlap.
    path = str(storage_dir / "shared")
    first = _run_writer(backend_cls, path, {"shared": "first"})
    assert first.returncode == 0, first.stderr.strip()[-400:]

    reader = _build(backend_cls.open(path), max_in_memory=4)
    try:
        assert reader["shared"] == "first"  # now cached

        second = _run_writer(backend_cls, path, {"shared": "second"})
        assert second.returncode == 0, second.stderr.strip()[-400:]

        assert reader["shared"] == "second", (
            "the reader served a stale cached value after another process "
            "overwrote the key"
        )
    finally:
        release_store(reader)
