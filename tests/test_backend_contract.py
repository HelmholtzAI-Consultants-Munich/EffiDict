"""Specs for what each backend guarantees about values and errors.

The value domain lives in one place the tests read: ``helpers.VALUE_KINDS`` with
``UNSUPPORTED`` and ``LOSSY``, established in issue 0.2 and re-derived on every run
by ``test_harness.test_value_support_tables_match_reality``. What is missing is the
*product* side -- a backend cannot currently be asked what it accepts, so a caller
has to find out by trying. ``test_backend_declares_its_value_domain`` pins that.

``LOSSY`` is deliberately separate from ``UNSUPPORTED``. Folding them together
would let these specs skip the silently-wrong round-trips, which are the more
dangerous half: HDF5 widens ``int`` to ``int64`` and turns a numeric DataFrame
into an ndarray, and SQLite/JSON return a tuple as a list.
"""

from __future__ import annotations

import os
import pickle
import shutil
import stat
from unittest import mock

import pytest

from effidict import (
    Hdf5Backend,
    JSONBackend,
    PickleBackend,
    RandomPolicy,
    SqliteBackend,
)

from .helpers import (
    EAGER_ITERATOR_TYPES,
    UNSUPPORTED,
    VALUE_KINDS,
    assert_equal_value,
    is_lossy,
    is_unsupported,
    store_bytes,
)
from .conftest import release_store

#: Where each backend decodes a stored payload. Patched to raise, to check an
#: internal decode failure is not reported as a missing key.
DECODE_HOOK = {
    SqliteBackend: "effidict.disk_backend.json.loads",
    JSONBackend: "effidict.disk_backend.json.load",
    PickleBackend: "effidict.disk_backend.pickle.load",
    Hdf5Backend: "effidict.disk_backend.ast.literal_eval",
}

#: Backends whose ``deserialize`` wraps its whole body in ``except KeyError``, so
#: a decode failure is indistinguishable from an absent key.
#: How to take a backend's store away while the object itself stays usable.
#: The two file-per-key backends hold no handle, so there is nothing to close
#: and the spec using this leaves them alone.
CLOSE_THE_HANDLE = {
    SqliteBackend: lambda b: b.conn.close(),
    Hdf5Backend: lambda b: b.file.close(),
}

#: Backends that actively rewrite a decode failure into ``KeyError(key)``. The
#: others merely let the decoder's own ``KeyError`` through -- a different route
#: to the same place, since the caller reads either as a miss. Kept apart only
#: so the xfail below says which defect each backend has.
MASKS_DECODE_FAILURE = {Hdf5Backend}



def _policy_state(store):
    """Everything that decides the policy's next victim.

    Cached *membership* is not enough. FIFO, LIFO, LRU and MRU choose by position,
    so two caches holding the same keys in a different order evict differently;
    LFU and MFU choose by the counts in ``secondary_memory``, which membership
    does not see at all. A bulk load could therefore match on keys and still
    behave differently on the very next write.

    The cache dict belongs to ``Cache`` since issue 1.2, and each ``*Policy``
    keeps its ordering and counts in private containers whose names differ per
    policy. So the policy half is walked generically, the way
    ``test_eviction_policies._instance_state`` does it: this spec only compares
    one store against another of the same policy, so the names never have to be
    known here, and a counter added later is covered without anyone remembering
    to extend this reader.
    """
    cache = store._store.cache
    state = {"order": list(cache)}
    for name, value in sorted(vars(cache.policy).items()):
        state[name] = repr(value)
    return state


@pytest.fixture
def backend(backend_cls, storage_dir):
    instance = backend_cls(str(storage_dir / "store"))
    yield instance
    try:
        instance.destroy()
    except OSError:
        pass


def _value_for(kind):
    if kind == "ndarray":
        pytest.importorskip("numpy")
    if kind == "dataframe":
        pytest.importorskip("pandas")
    return VALUE_KINDS[kind]()


# --------------------------------------------------------------------------
# value domain
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="backends do not expose their value domain (issue 7.2)",
)
def test_backend_declares_its_value_domain(backend_cls, backend):
    """A backend must be able to say what it accepts, and must not lie.

    Today the only way to discover that SQLite cannot store an ndarray is to try
    it and read the traceback. A ``supports()`` predicate makes the domain part of
    the contract -- and is cross-checked here against what the backend actually
    does, because a declaration nobody verifies drifts.

    "Can store" means *faithfully*, so the cross-check round-trips and compares
    type-strictly rather than asking whether ``serialize`` raised. The
    difference is not academic: HDF5 accepts a Python ``int``, ``float``,
    ``bool`` and a DataFrame and hands back something else, so measuring only
    "did it raise" marks four kinds storable and a correct ``supports()``
    returning False for them would *fail* this test. Same definition of faithful
    as ``test_value_support_tables_match_reality``, deliberately -- two
    definitions would drift apart.

    Called on the *instance*, not the class. Every other backend operation is an
    instance method, so ``def supports(self, value)`` is the natural
    implementation, and a class-level call would hand it ``value`` as ``self``.
    Going through the instance also accepts a ``classmethod`` or ``staticmethod``,
    so it constrains the signature less while still being correct -- and once
    issue 4.3 makes the codec pluggable, the value domain genuinely depends on
    which codec the instance was built with.
    """
    assert hasattr(backend, "supports"), (
        f"{backend_cls.__name__} does not declare its value domain"
    )

    disagreements = []
    for kind in sorted(VALUE_KINDS):
        value = _value_for(kind)
        declared = backend.supports(value)
        try:
            backend.serialize(f"probe-{kind}", value)
            assert_equal_value(backend.deserialize(f"probe-{kind}"), value)
            actual = True
        except Exception:  # noqa: BLE001 - raised or came back changed
            actual = False
        if declared != actual:
            disagreements.append(f"{kind}: declared {declared}, actual {actual}")

    assert not disagreements, f"supports() disagrees with reality: {disagreements}"


@pytest.mark.parametrize(
    "backend_cls",
    [cls for cls, kinds in UNSUPPORTED.items() if kinds],
    ids=lambda cls: cls.__name__,
)
@pytest.mark.xfail(
    strict=True,
    reason=(
        "an unsupported value raises whatever the codec raises -- 'Object of type "
        "ndarray is not JSON serializable' -- which names neither the backend nor "
        "the key (issue 7.2)"
    ),
)
def test_value_domain_is_enforced(backend_cls, storage_dir):
    """Rejecting an unsupported value must say which backend refused, and why.

    Only parametrized over the backends that actually refuse something: Pickle and
    HDF5 accept every kind in the catalogue, so there is nothing to enforce.
    """
    instance = backend_cls(str(storage_dir / "store"))
    try:
        for kind in sorted(UNSUPPORTED[backend_cls]):
            value = _value_for(kind)

            with pytest.raises(TypeError) as excinfo:
                instance.serialize("k", value)

            message = str(excinfo.value)
            assert backend_cls.__name__ in message, (
                f"{kind}: error does not name the backend: {message}"
            )
            # Naming the backend alone is not actionable -- TypeError("SqliteBackend")
            # would satisfy it. The caller also needs to know *what* was refused.
            assert type(value).__name__ in message, (
                f"{kind}: error does not name the rejected type "
                f"{type(value).__name__!r}: {message}"
            )
    finally:
        try:
            instance.destroy()
        except OSError:
            pass


@pytest.mark.parametrize("kind", sorted(VALUE_KINDS))
def test_value_roundtrip_fidelity(request, backend_cls, backend, kind):
    """A stored value must come back as the same value, or be refused.

    The middle ground -- accepted and quietly changed -- is the defect. Scoped
    per (backend, kind) from ``helpers.LOSSY``, since only some combinations are
    affected.
    """
    if is_unsupported(backend_cls, kind):
        pytest.skip(f"{backend_cls.__name__} does not accept {kind}")
    if is_lossy(backend_cls, kind):
        request.applymarker(
            pytest.mark.xfail(
                strict=True,
                reason=(
                    f"{backend_cls.__name__} accepts {kind} but does not return "
                    f"it unchanged (issue 7.2)"
                ),
            )
        )

    value = _value_for(kind)
    backend.serialize("k", value)

    assert_equal_value(backend.deserialize("k"), value)


# --------------------------------------------------------------------------
# error contract
# --------------------------------------------------------------------------


def test_missing_key_raises_keyerror_not_something_else(backend, backend_cls):
    """An absent key raises ``KeyError``, never a leaked filesystem error."""
    with pytest.raises(KeyError):
        backend.deserialize("never-written")

    backend.serialize("present", "v")
    with pytest.raises(KeyError):
        backend.deserialize("still-absent")


def test_decode_failure_is_not_reported_as_missing_key(request, backend_cls, backend):
    """A corrupt payload must raise something a caller can tell from a miss.

    A missing key raises ``KeyError``, so *any* ``KeyError`` out of
    ``deserialize`` reads as "not there" to a caller writing ``except KeyError``
    -- whatever its message says. Distinguishability is therefore a claim about
    the exception *type*, not about its text or its identity.

    An earlier version of this spec asserted ``excinfo.value is sentinel``: the
    injected error had to arrive unchanged. That accepted exactly the three
    backends that let the decoder's own ``KeyError`` through, which leaves the
    caller unable to tell corruption from absence, and it *rejected* the fix
    that actually works -- wrapping the failure in a distinct error with the
    original as ``__cause__``. The assertion was pinning the wrong half of the
    contract.

    Injected by patching the decode step, which is deterministic and does not
    depend on manufacturing a corrupt file.
    """
    request.applymarker(
        pytest.mark.xfail(
            strict=True,
            reason=(
                "Hdf5Backend.deserialize catches KeyError around its whole body "
                "and re-raises KeyError(key); the other three let the decoder's "
                "own KeyError propagate. Either way `except KeyError` reads a "
                "decode failure as a missing key (issue 7.2)"
                if backend_cls in MASKS_DECODE_FAILURE
                else "the decoder's KeyError propagates unchanged, so a caller "
                "writing `except KeyError` reads a decode failure as a missing "
                "key (issue 7.2)"
            ),
        )
    )

    hook = DECODE_HOOK.get(backend_cls)
    if hook is None:
        pytest.skip(f"no decode hook identified for {backend_cls.__name__}")

    backend.serialize("present", {"a": 1})
    sentinel = KeyError("internal decode failure")

    with mock.patch(hook, side_effect=sentinel):
        with pytest.raises(Exception) as excinfo:  # noqa: PT011 - type is the point
            backend.deserialize("present")

    raised = excinfo.value

    # Type, not identity: KeyError is what a *missing* key raises, so a decode
    # failure arriving as one is indistinguishable however it got there.
    assert not isinstance(raised, KeyError), (
        f"a decode failure surfaced as {raised!r}; a caller writing "
        f"`except KeyError` cannot tell it apart from the key simply not "
        f"being there"
    )

    # ...and the original must still be reachable, or the backend has traded one
    # kind of information loss for another. Satisfied by `raise Decode... from
    # exc`, and by a bare re-raise of a non-KeyError.
    origins = (raised, raised.__cause__, raised.__context__)
    assert sentinel in origins, (
        f"{raised!r} is distinguishable from a miss but discarded the "
        f"underlying failure {sentinel!r}, which is neither its cause nor its "
        f"context"
    )


# --------------------------------------------------------------------------
# storage management
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="compact() is a contract stub (issue 7.2)",
)
def test_compact_reclaims_deleted_space(backend, backend_cls):
    """Deleting every key then compacting must shrink the store.

    Without this a long-running store only grows: deleting all 2000 rows from a
    SQLite store leaves the file at its full size, and HDF5 never returns space
    at all. ``compact()`` is explicit rather than automatic, because VACUUM on a
    large store is expensive.
    """
    payload = "x" * 2000
    keys = [f"k{i:04d}" for i in range(400)]
    for key in keys:
        backend.serialize(key, payload)
    full = store_bytes(backend.storage_path)

    for key in keys:
        backend.del_item(key)
    assert backend.keys() == [], "precondition: every key was deleted"

    backend.compact()

    reclaimed = store_bytes(backend.storage_path)
    assert reclaimed < full / 2, (
        f"{backend_cls.__name__} still holds {reclaimed} bytes after deleting "
        f"every key and compacting (was {full})"
    )


@pytest.mark.xfail(
    strict=True,
    reason=(
        "load_from_dict writes straight to the backend, bypassing the cache and "
        "its eviction accounting (issue 4.1)"
    ),
)
def test_batch_and_single_writes_are_equivalent(backend_cls, policy_cls, make_dict):
    """A bulk load must leave the store in the same state as individual writes.

    ``load_from_dict`` currently writes past the cache entirely, so the same data
    loaded in bulk versus item by item gives two different tier layouts -- and a
    bulk load leaves the cache cold, with nothing recorded in the policy.
    """
    items = {f"k{i}": f"v{i}" for i in range(6)}

    one_at_a_time = make_dict(max_in_memory=3)
    for key, value in items.items():
        one_at_a_time[key] = value

    in_bulk = make_dict(max_in_memory=3)
    in_bulk.load_from_dict(dict(items))

    # Captured before anything is read. On a promoting policy, reading a key
    # pulls it into the cache -- so asserting on cache size after the value
    # checks below would measure the reads this test performed rather than what
    # the bulk load did, and would pass on exactly the policies it should catch.
    bulk_state = _policy_state(in_bulk)
    individual_state = _policy_state(one_at_a_time)
    if policy_cls is RandomPolicy:
        # Random picks its victims by coin flip, so two stores given identical
        # writes legitimately retain different keys -- and therefore a different
        # order. Only the population size is a meaningful comparison.
        assert len(bulk_state["order"]) == len(individual_state["order"]), (
            f"bulk load left {len(bulk_state['order'])} entries in the cache "
            f"where the equivalent individual writes left "
            f"{len(individual_state['order'])}"
        )
    else:
        assert bulk_state == individual_state, (
            f"bulk load left the policy in a different state:\n"
            f"  bulk:       {bulk_state}\n"
            f"  individual: {individual_state}"
        )

    assert set(in_bulk.keys()) == set(one_at_a_time.keys())
    for key, value in items.items():
        assert in_bulk[key] == value


# --------------------------------------------------------------------------
# the batch and lookup API added in issue 0.1
# --------------------------------------------------------------------------
#
# ``read_many``, ``write_many``, ``delete_many``, ``has`` and ``count`` were
# added to DiskBackend as part of the target contract and then specified
# nowhere: before these tests, ``read_many``, ``delete_many`` and ``count`` had
# zero references in the suite and ``write_many`` appeared only inside spy call
# counts. All five could ship as stubs, or return wrong results, without a
# single strict xfail ever flipping.
#
# Every guard below is stated as *equivalence with the single-item operation*
# rather than as freshly invented semantics. The single-item behaviour is
# already pinned above -- ``deserialize`` on a missing key raises ``KeyError``,
# a stored value round-trips -- so equivalence both defines the batch contract
# and keeps the two halves of the API from drifting. It also decides the
# question the stub docstrings leave open: a batch operation is not licensed to
# be quieter about a missing key than the single-key call it replaces.

BATCH_ITEMS = {f"b{i}": f"v{i}" for i in range(6)}


def _single_write(backend_cls, storage_dir, items, name):
    """Reference state: the same items written one at a time."""
    reference = backend_cls(str(storage_dir / name))
    for key, value in items.items():
        reference.serialize(key, value)
    return reference


@pytest.mark.xfail(strict=True, reason="write_many is a contract stub (issue 4.1)")
def test_write_many_matches_individual_writes(backend_cls, backend, storage_dir):
    """A batched write must leave exactly what the same writes would leave."""
    backend.write_many(dict(BATCH_ITEMS))

    reference = _single_write(backend_cls, storage_dir, BATCH_ITEMS, "reference")
    try:
        assert sorted(backend.keys()) == sorted(reference.keys()), (
            f"write_many stored {sorted(backend.keys())}, the same writes one "
            f"at a time stored {sorted(reference.keys())}"
        )
        for key, value in BATCH_ITEMS.items():
            assert_equal_value(backend.deserialize(key), value)
    finally:
        try:
            reference.destroy()
        except OSError:
            pass


@pytest.mark.xfail(strict=True, reason="read_many is a contract stub (issue 4.1)")
def test_read_many_matches_individual_reads(backend):
    """A batched read must return what the same reads would return."""
    for key, value in BATCH_ITEMS.items():
        backend.serialize(key, value)

    keys = sorted(BATCH_ITEMS)
    result = backend.read_many(keys)

    assert isinstance(result, dict), f"read_many returned {type(result).__name__}"
    assert sorted(result) == keys, (
        f"read_many returned keys {sorted(result)}, asked for {keys}"
    )
    for key in keys:
        assert_equal_value(result[key], backend.deserialize(key))


@pytest.mark.xfail(strict=True, reason="read_many is a contract stub (issue 4.1)")
def test_read_many_is_not_quieter_than_deserialize(backend):
    """A missing key in a batch must not be silently dropped.

    ``deserialize`` raises ``KeyError``, so a batch that omitted the key instead
    would leave the caller unable to tell "absent" from "stored as None" -- and
    would make the batch path the lossy one to use.
    """
    backend.serialize("present", "v")

    with pytest.raises(KeyError):
        backend.read_many(["present", "absent"])


@pytest.mark.xfail(strict=True, reason="delete_many is a contract stub (issue 4.1)")
def test_delete_many_matches_individual_deletes(backend):
    """A batched delete must remove exactly the keys named, and no others."""
    for key, value in BATCH_ITEMS.items():
        backend.serialize(key, value)

    doomed = sorted(BATCH_ITEMS)[:3]
    survivors = sorted(BATCH_ITEMS)[3:]
    backend.delete_many(doomed)

    assert sorted(backend.keys()) == survivors, (
        f"delete_many left {sorted(backend.keys())}, expected {survivors}"
    )
    for key in survivors:
        assert_equal_value(backend.deserialize(key), BATCH_ITEMS[key])


def test_has_agrees_with_keys(backend):
    """``has`` must answer what ``keys`` reports, without enumerating it.

    The point of ``has`` is that ``__contains__`` stops being a linear scan
    (issue 2.2); a version that answers correctly by calling ``keys()`` would
    satisfy this guard, which is why ``test_membership_cost_does_not_grow_with_the_store``
    counts the enumeration separately.
    """
    for key, value in BATCH_ITEMS.items():
        backend.serialize(key, value)

    for key in BATCH_ITEMS:
        assert backend.has(key) is True, f"has({key!r}) said False for a stored key"
    assert backend.has("absent") is False, "has() said True for a key never written"


def test_has_does_not_answer_for_anything_outside_the_store(backend, storage_dir):
    """``has`` must answer about this store, not about the filesystem round it.

    Regression. Issue 2.2 replaced the key listing with a point lookup, and for
    the file-per-key backends that lookup joins the key onto the storage path:
    ``'../outsider'`` named a real file one level up and ``has`` said yes about
    it, although ``keys()`` could never report it. Membership is what
    ``Store.delete`` consults, so the delete that followed removed that file --
    the store-level half of this is pinned in ``test_keyspace.py``.

    The probe file is planted under both namings the file-per-key backends use,
    so one spec covers all four backends without branching on which is running.
    """
    backend.serialize("inside", "v")

    outsider = storage_dir / "outsider"
    outsider.write_text("not the store's")
    outsider_json = storage_dir / "outsider.json"
    outsider_json.write_text("not the store's either")

    probe = "../outsider"
    try:
        assert probe not in backend.keys(), (
            f"precondition: the listing cannot name {probe!r}"
        )
        assert backend.has(probe) is False, (
            f"has({probe!r}) answered about a file outside the store, which "
            f"keys() reports as {backend.keys()}"
        )
    finally:
        # Removed here rather than by the leak detector, which requires
        # storage_dir to be empty and would otherwise fail every run of this
        # test with a second, unrelated error.
        outsider.unlink(missing_ok=True)
        outsider_json.unlink(missing_ok=True)


#: Keys no backend can store, each refused by a different layer: ``os.stat``
#: raises ``ValueError`` for the NUL and ``ENAMETOOLONG`` for the long name,
#: while the surrogate is a ``UnicodeEncodeError`` from the filesystem, h5py and
#: the SQLite driver alike. The non-strings are there because a driver that
#: cannot bind the type refuses later than one that cannot encode it -- and
#: ``huge_int`` later still: its type binds, and the driver then finds the
#: value will not fit SQLite's signed 64-bit integer and raises
#: ``OverflowError``, which is neither of the classes the other four arrive as.
UNNAMEABLE_KEYS = {
    "nul": "a\x00b",
    "surrogate": "a\ud800b",
    "overlong": "x" * 300,
    "tuple": (1, 2),
    "object": object(),
    "huge_int": 10**100,
}


@pytest.mark.parametrize("label", sorted(UNNAMEABLE_KEYS))
def test_has_says_no_to_a_key_the_backend_cannot_name(backend, label):
    """``has`` must answer, not raise, for a key that could never be stored.

    Regression. Issue 2.2 replaced the key listing with a point lookup, and the
    lookup hands the key to a layer that has an opinion about it: ``os.stat``
    refuses an embedded NUL and a name past the length limit, h5py and the
    SQLite driver refuse a lone surrogate, and the driver refuses a type it
    cannot bind. Each came back as an exception from ``k in d``, where the
    listing had simply answered ``False`` -- it compared in Python and never
    asked anyone.

    Asserted as one table rather than one spec per shape because they are one
    defect: a backend that cannot express the key cannot be holding it, so the
    answer is no. Whether such a key should be *refused* on the way in, with an
    error that says why, is issue 7.1's.
    """
    key = UNNAMEABLE_KEYS[label]
    backend.serialize("inside", "v")

    assert key not in backend.keys(), (
        f"precondition: {label} is not a key this store holds"
    )
    assert backend.has(key) is False, (
        f"has() did not answer False for a {label} key"
    )


#: See ``test_persistence._PERMISSIONS_BITE``: root ignores the mode bits and
#: Windows does not have them, and in either case the path stays inspectable,
#: so the spec below would assert nothing rather than fail.
_PERMISSIONS_BITE = os.name == "posix" and os.geteuid() != 0


@pytest.mark.skipif(
    not _PERMISSIONS_BITE,
    reason="needs POSIX permissions that stop this process: not Windows, not root",
)
def test_has_does_not_report_an_uninspectable_key_as_absent(
    backend_cls, storage_dir
):
    """"I could not look" must not come back as "it is not there".

    The companion to ``test_has_says_no_to_a_key_the_backend_cannot_name``,
    and the line between them is the whole point. A name the filesystem cannot
    hold is a definite no. A key under a directory this process may not search
    is not an answer at all, and reporting it as absence is what issue 2.1's
    fifth finding was about -- ``os.path.exists`` returning ``False`` for a
    store it was not allowed to inspect.

    Only the backends that look the key up on the filesystem can be asked
    this. SQLite and HDF5 hold an open handle to a file they opened before the
    mode changed, so the lookup never goes back to the directory.
    """
    if not backend_cls._STORAGE_IS_DIRECTORY:
        pytest.skip("membership does not reach the filesystem for this backend")

    parent = storage_dir / "locked"
    parent.mkdir()
    backend = backend_cls(str(parent / "store"))
    backend.serialize("present", "v")

    parent.chmod(0)
    try:
        with pytest.raises(PermissionError):
            backend.has("present")
    finally:
        parent.chmod(stat.S_IRWXU)
        shutil.rmtree(parent)


def test_has_agrees_with_keys_about_a_key_stored_as_null(backend):
    """Whatever ``serialize(None, ...)`` leaves behind, ``has`` must find it.

    Regression, and SQLite is where it bit: ``key`` is a ``TEXT PRIMARY KEY``
    column, which in SQLite accepts ``NULL``, so ``keys()`` reports ``[None]``
    -- while ``key = ?`` with ``None`` evaluates to UNKNOWN and matches
    nothing. A spilled ``None`` key was invisible to ``Store.contains`` and
    dropped from ``Store.count``.

    Agreement with ``keys()`` rather than a literal expectation, because the
    backends disagree about what a ``None`` key even is and all of those
    answers are legitimate here: SQLite stores a NULL, JSON coerces it to the
    name ``"None"``, and the other two refuse it outright. What is not
    legitimate is ``keys()`` and ``has`` disagreeing about the result.

    Refusing the key with an actionable error is issue 7.1's.
    """
    try:
        backend.serialize(None, "stored under a null key")
    except Exception:  # noqa: BLE001 - refusing the key is a legitimate answer
        return

    assert backend.has(None) is (None in backend.keys()), (
        f"has(None) said {backend.has(None)} while keys() reports "
        f"{backend.keys()}"
    )


#: A key to store, and a key to ask about afterwards. Each pair is one a
#: backend might read as the same key twice: an integer against the text row
#: SQLite's column affinity and a JSON filename both coerce it to, and the
#: ``None`` that SQLite alone stores as a value rather than a name.
#:
#: ``itself`` is the control. Without it the spec below is satisfied by a
#: backend that answers ``False`` and ``KeyError`` to everything.
CONFUSABLE_PROBES = {
    "int_for_text": ("1", 1),
    "null": (None, None),
    "itself": ("k", "k"),
}


@pytest.mark.parametrize("label", sorted(CONFUSABLE_PROBES))
def test_reading_and_deleting_answer_about_the_key_has_reports(backend, label):
    """``has``, ``deserialize`` and ``del_item`` must mean the same key.

    Issue 2.2 made ``has`` a point lookup and taught each backend which keys
    it can name -- and taught it to ``has`` alone. The other two calls that
    name a single key went on deriving a location from it unchecked, so three
    of the four backends ended up able to read, and to **delete**, a key they
    reported absent. Measured before the fix: SQLite's ``has(1)`` said
    ``False`` for a store holding ``'1'`` while ``del_item(1)`` removed that
    row, and JSON did the same through ``f"{key}.json"``. The reverse also
    held, on the one key SQLite stores as ``NULL``: ``keys()`` listed it and
    ``has`` found it, while ``deserialize`` raised ``KeyError`` and
    ``del_item`` removed nothing.

    Stated as agreement rather than as a literal expectation, like the two
    ``None`` specs above and for the same reason: what each backend makes of
    a non-string key is its own business and every answer here is legitimate.
    Three of them disagreeing is not. Refusing such a key outright, with an
    error that says why, is issue 7.1's.
    """
    stored, probe = CONFUSABLE_PROBES[label]
    try:
        backend.serialize(stored, "stored value")
    except Exception:  # noqa: BLE001 - refusing the key is a legitimate answer
        return

    before = backend.keys()
    present = backend.has(probe)

    if present:
        assert backend.deserialize(probe) == "stored value", (
            f"has({probe!r}) said True but reading it did not give the value"
        )
    else:
        with pytest.raises(KeyError):
            backend.deserialize(probe)

    backend.del_item(probe)

    if present:
        assert not backend.has(probe), (
            f"del_item({probe!r}) left the key it had just reported present"
        )
    else:
        assert backend.keys() == before, (
            f"del_item({probe!r}) removed something, for a key has() reported "
            f"absent: {before} -> {backend.keys()}"
        )


def test_del_item_does_not_remove_anything_outside_the_store(
    backend_cls, storage_dir
):
    """A key is a key in this store or it is nothing. It is never a path.

    Containment, and the half of it that was still open. ``_names_one_entry``
    was written because a membership probe that said yes about a file outside
    the store made ``Store.delete`` remove it -- and it was applied to the
    probe. ``del_item`` kept joining the key onto the storage path, so calling
    it directly with ``"../outsider"`` unlinked a neighbour's file while
    ``has`` reported the key absent: measured on Pickle and on JSON, which
    reaches the same file as ``outsider.json``.

    Asserted over the whole parent directory rather than one planted name, so
    a backend that reaches somewhere else again is caught by the same spec.
    """
    root = storage_dir / "root"
    root.mkdir()
    for name in ("outsider", "outsider.json"):
        (root / name).write_text("a file that belongs to no store")

    backend = backend_cls(str(root / "store"))
    try:
        before = sorted(entry.name for entry in root.iterdir())

        backend.del_item("../outsider")

        assert sorted(entry.name for entry in root.iterdir()) == before, (
            "del_item reached outside the storage directory"
        )
    finally:
        release_store(backend)
        # The planted neighbours are this spec's litter, not the store's, and
        # the leak detector cannot tell the difference.
        shutil.rmtree(root)


def test_has_does_not_match_a_null_key_with_a_probe_that_is_not_none(backend):
    """A probe the driver stores as ``NULL`` must not find a stored ``None``.

    Regression, and SQLite is where it bit. ``key`` is a ``TEXT PRIMARY KEY``
    column that accepts ``NULL``, and the driver binds more than ``None`` to
    ``NULL`` -- ``float("nan")`` is the one measured. The membership query
    asked ``key IS ?``, which is true of ``NULL IS NULL``, so every such probe
    matched a stored ``None``: ``has`` reported a key ``keys()`` does not list,
    and ``Store.count`` dropped a distinct cached key from ``len()`` for
    believing the backend already held it.

    Asked against ``keys()`` rather than a literal ``False``, for the reason
    the ``None`` spec above gives: what each backend makes of a non-string key
    is its own business and every one of those answers is legitimate. The two
    disagreeing is not.
    """
    try:
        backend.serialize(None, "stored under a null key")
    except Exception:  # noqa: BLE001 - refusing the key is a legitimate answer
        return

    probe = float("nan")

    assert backend.has(probe) is (probe in backend.keys()), (
        f"has(nan) said {backend.has(probe)} while keys() reports "
        f"{backend.keys()}"
    )


def test_has_does_not_report_a_closed_store_as_absent(backend, backend_cls):
    """A store that cannot answer has not answered "no".

    Regression, reported on SQLite and present on HDF5 by a second route. Both
    probes read a refusal as "this backend cannot name that key", and each
    library raises that same class when the *handle* is the problem rather than
    the key: ``sqlite3.ProgrammingError`` for a closed connection or a cursor
    reached from another thread, ``ValueError`` from h5py for a closed file.
    h5py is the worse half, since its ``in`` does not raise at all -- it
    answers ``False``, which is the predicate issue 2.1's fifth finding removed
    wearing a different coat.

    ``keys()`` is the reference here as everywhere in 2.2, and the expectation
    is taken from it rather than written as a literal: it refuses on a closed
    store, and while ``has`` went through it, ``has`` refused with it.
    """
    close = CLOSE_THE_HANDLE.get(backend_cls)
    if close is None:
        pytest.skip(f"{backend_cls.__name__} holds no handle to close")

    backend.serialize("present", "a value")
    close(backend)

    try:
        listing = backend.keys()
    except Exception as exc:  # noqa: BLE001 - the class is what is being read
        refusal = type(exc)
    else:
        pytest.fail(f"keys() answered {listing!r} on a closed store")

    with pytest.raises(refusal):
        backend.has("present")


def test_close_refuses_the_next_read_however_the_handle_stood(
    backend, backend_cls
):
    """``close()`` ends the store for this instance, handle open or not.

    The lazy handle issue 2.3 introduced opens on first use, and ``close()``
    recorded itself only by leaving a closed handle behind -- which a backend
    that was unpickled and never read does not have. So the same two calls,
    ``close()`` then a read, refused when something had opened the handle first
    and *opened the store* when nothing had, with the caller given no way to
    tell which of the two they held.

    The expectation is taken from the arrangement that was already right rather
    than written as a literal: whatever closing an opened handle refuses with,
    closing an unopened one has to refuse with too.
    """
    if backend_cls not in CLOSE_THE_HANDLE:
        pytest.skip(f"{backend_cls.__name__} holds no handle to close")

    backend.serialize("present", "a value")

    # Taken before the close, and holding nothing but the path and a mode: this
    # is the copy a worker process gets, and it has never opened anything.
    unread = pickle.loads(pickle.dumps(backend))

    backend.close()
    unread.close()

    try:
        value = backend.deserialize("present")
    except Exception as exc:  # noqa: BLE001 - the class is what is being read
        refusal = type(exc)
    else:
        pytest.fail(f"a closed store answered the read with {value!r}")

    with pytest.raises(refusal):
        unread.deserialize("present")


def test_a_pickle_round_trip_does_not_reopen_a_closed_store(backend, backend_cls):
    """Closing is something done to the store, and a copy is not an undo.

    ``__getstate__`` normalises the *mode* on the way out -- a copy is a reader
    whatever the original was -- so dropping closure with it looked like the
    same rule. It is not: the mode is this object's relationship to the store,
    while having been closed is a thing the caller did. Dropped, ``close()``
    then a read refused while ``close()``, pickle, read answered -- the same
    two calls either side of a copy, disagreeing. A worker is handed a store
    its owner has finished with only by mistake, and answering is the damaging
    way to meet a mistake.
    """
    if backend_cls not in CLOSE_THE_HANDLE:
        pytest.skip(f"{backend_cls.__name__} holds no handle to close")

    backend.serialize("present", "a value")
    backend.close()

    revived = pickle.loads(pickle.dumps(backend))

    try:
        value = backend.deserialize("present")
    except Exception as exc:  # noqa: BLE001 - the class is what is being read
        refusal = type(exc)
    else:
        pytest.fail(f"a closed store answered the read with {value!r}")

    with pytest.raises(refusal):
        revived.deserialize("present")


def test_a_store_that_vanished_is_not_a_store_of_absent_keys(
    backend_cls, storage_dir
):
    """Removing the store must not read as removing every key from it.

    The reader here is the copy a worker holds: it was handed a path, and the
    owner can take the store away before the worker's first read -- issue
    3.1's defect seen from the far end. SQLite and HDF5 notice, because their
    lazy open is a moment that can refuse. The two file-per-key backends had no
    such moment, and both of the calls that might have noticed fail silently:
    ``open`` on a key inside a directory that is gone raises
    ``FileNotFoundError`` exactly as a missing key does, and ``os.path.isfile``
    answers ``False`` exactly as a missing key does. So ``deserialize``
    reported ``KeyError`` and ``has`` reported ``False`` while ``keys()``
    refused -- one backend giving two answers about a store it cannot read.

    ``keys()`` is the reference, as everywhere since issue 2.2: the expected
    refusal is taken from what it does rather than written as a literal.
    """
    backend = backend_cls.create(str(storage_dir / "store"))
    backend.serialize("present", "a value")

    reader = pickle.loads(pickle.dumps(backend))
    backend.destroy()

    try:
        listing = reader.keys()
    except Exception as exc:  # noqa: BLE001 - the class is what is being read
        refusal = type(exc)
    else:
        pytest.fail(f"keys() answered {listing!r} for a store that is gone")

    with pytest.raises(refusal):
        reader.has("present")

    with pytest.raises(refusal):
        reader.deserialize("present")


def test_has_tells_two_keys_of_different_types_apart(backend):
    """``has`` must not report a key as present because another one converts to it.

    Regression, and SQLite is where it bit. ``key`` is a ``TEXT`` column, so
    its affinity converts an integer on both sides of a comparison: writing
    ``'1'`` and probing with ``1`` matched, although ``keys()`` reports only
    ``'1'``. Two distinct keys then read as one, and ``Store.count`` -- which
    asks the backend about each cached key -- dropped the cached one from the
    total, so ``len()`` was short by one for every such pair.

    Whether a non-string key should be refused outright is issue 7.1's; the
    contract here is only that ``has`` answers what ``keys`` reports.
    """
    backend.serialize("1", "stored under the string")

    assert backend.has("1") is True, "has() lost the key that was written"
    assert 1 not in backend.keys(), (
        f"precondition: keys() reports {backend.keys()}, with no integer in it"
    )
    assert backend.has(1) is False, (
        f"has(1) said True while keys() reports {backend.keys()}"
    )


def test_count_agrees_with_keys(backend):
    """``count`` must agree with ``len(keys())`` before and after a removal.

    Removal goes through ``del_item``, which is the single-key name the backends
    actually have -- the batch method added in 0.1 is ``delete_many``, so the
    pair is spelled inconsistently. Worth aligning in issue 4.1; pinned here
    against the name that exists so this guard fails on ``count`` rather than on
    an attribute error.
    """
    for key, value in BATCH_ITEMS.items():
        backend.serialize(key, value)
    assert backend.count() == len(BATCH_ITEMS), (
        f"count() said {backend.count()} with {len(BATCH_ITEMS)} keys written"
    )
    assert backend.count() == len(backend.keys()), (
        f"count() said {backend.count()}, keys() reports {len(backend.keys())}"
    )

    backend.del_item(sorted(BATCH_ITEMS)[0])
    assert backend.count() == len(backend.keys()) == len(BATCH_ITEMS) - 1, (
        f"after one removal count() said {backend.count()} and keys() reports "
        f"{len(backend.keys())}; expected {len(BATCH_ITEMS) - 1}"
    )


def test_count_counts_keys_not_rows(backend):
    """One key written twice is one key, whatever the store kept underneath.

    Regression, and SQLite is where it bit: ``key`` is a ``TEXT PRIMARY KEY``
    column, SQLite accepts ``NULL`` in one, and no two ``NULL``s conflict -- so
    ``REPLACE`` appends instead of replacing, and a second write under ``None``
    left two rows for one key. ``count`` was ``COUNT(*)``, which counted both,
    and ``len(d)`` reported one more key than the store had. The set the old
    ``Store.count`` built never could, which is what makes the number this
    issue's to fix; that ``keys()`` still lists the key once per row is the
    same quirk from the write side and goes to issue 7.1.

    ``None`` because it is the only key any of these backends stores that way.
    A backend that refuses it is giving a legitimate answer and has nothing to
    count, so it leaves -- the same shape as the ``has`` spec above.
    """
    try:
        backend.serialize(None, "first")
        backend.serialize(None, "second")
    except Exception:  # noqa: BLE001 - refusing the key is a legitimate answer
        return

    assert backend.count() == len(set(backend.keys())) == 1, (
        f"count() said {backend.count()} for one key written twice, while "
        f"keys() reports {backend.keys()}"
    )


@pytest.mark.xfail(strict=True, reason="iter_keys is a contract stub (issue 4.2)")
def test_iter_keys_streams_the_same_keys_as_keys(backend):
    """``iter_keys`` must yield what ``keys`` returns, without building a list.

    The whole point of the method is that walking a ten-million-key store does
    not require holding ten million keys at once (issue 4.2), so "returns the
    right keys" is only half the contract.

    The other half needs proving rather than describing. An earlier version of
    this spec checked only that an iterator came back and did not restart --
    and said in its own docstring that ``return iter(self.keys())`` would
    satisfy it, which is precisely the implementation that materialises
    everything. So ``keys()`` is spied on: a streaming implementation must not
    call it, because calling it *is* the materialisation, and the iterator must
    neither enumerate at creation nor be an iterator over a container somebody
    already built.

    What that does not reach, stated plainly rather than implied away: a
    generator that materialises *internally* -- ``names = os.listdir(path)``
    then ``yield from names`` -- calls no backend method, is not a
    ``list_iterator``, and does no work until first consumed, so it is accepted
    here. Verified, not assumed. Closing that needs the backend's own
    enumeration primitive to be lazy (``os.scandir`` over ``os.listdir``, a
    cursor over ``fetchall``), which is per-backend and belongs to issue 4.2's
    implementation rather than to a portable contract test. The size at which
    the memory cost shows up directly is far too large for a test.
    """
    for key, value in BATCH_ITEMS.items():
        backend.serialize(key, value)

    calls = []
    original_keys = backend.keys

    def counting_keys():
        calls.append(1)
        return original_keys()

    backend.keys = counting_keys
    try:
        stream = backend.iter_keys()
        assert iter(stream) is stream, (
            f"iter_keys returned {type(stream).__name__}, not an iterator"
        )

        # Creating the iterator must not do the work. A generator function has
        # not run a line of its body yet at this point; `return iter(self.keys())`
        # has already enumerated everything. Checked before anything is consumed,
        # which is the only moment the two are distinguishable.
        assert not calls, (
            f"iter_keys enumerated the keyspace when the iterator was created "
            f"({len(calls)} keys() call(s)), so nothing about it is lazy"
        )

        # And it must not be an iterator over an already-built container.
        # `iter(os.listdir(path))` calls no backend method and is a perfectly
        # good iterator, so neither check above sees it -- but it holds every
        # key in memory, which is the cost this method exists to avoid.
        assert type(stream).__name__ not in EAGER_ITERATOR_TYPES, (
            f"iter_keys returned a {type(stream).__name__}, so the keyspace was "
            f"materialised before iteration began"
        )

        streamed = list(stream)
        assert not calls, (
            f"iter_keys built its answer from keys() ({len(calls)} call(s)), so "
            f"it materialised the whole keyspace before yielding anything"
        )
    finally:
        # del, not reassignment: ``original_keys`` is a *bound* method, so
        # assigning it back would leave a permanent instance attribute shadowing
        # the class method rather than restoring the backend.
        del backend.keys

    assert sorted(streamed) == sorted(backend.keys()), (
        f"iter_keys yielded {sorted(streamed)}, keys() reports "
        f"{sorted(backend.keys())}"
    )
    assert list(stream) == [], "the iterator restarted, so it was a sequence"


#: String values that are legal Python ``str`` but awkward to store.
#: ``test_dict_conformance`` excludes both from its value strategy and says why;
#: that exclusion is what left the behaviour unpinned here.
DEGENERATE_STRINGS = {"nul": "a\x00b", "lone_surrogate": "a\ud800b"}

#: Backends that refuse them. Derived by round-tripping each value through each
#: backend, not read off the source: Pickle, JSON and SQLite store both
#: faithfully; HDF5 raises ``ValueError`` for the NUL and ``UnicodeEncodeError``
#: for the surrogate, because it encodes strings as UTF-8 C strings.
REJECTS_DEGENERATE_STRINGS = {Hdf5Backend}


@pytest.mark.parametrize("label", sorted(DEGENERATE_STRINGS))
def test_degenerate_string_values_round_trip(request, label, backend_cls, backend):
    """A ``str`` containing NUL or a lone surrogate must round-trip.

    Both are valid Python strings and valid ``dict`` values, so refusing them is
    a narrower value domain than ``dict`` offers rather than a fix. The
    differential oracle cannot carry this: its value strategy excludes both
    precisely because HDF5 rejects them, which documents the defect without
    pinning it -- so a later value-domain change could drop either case and
    nothing would notice.

    Scoped by a measured table rather than by backend family, and strict, so if
    HDF5 gains a codec that handles them the marker flips instead of going
    quietly stale.
    """
    if backend_cls in REJECTS_DEGENERATE_STRINGS:
        request.applymarker(
            pytest.mark.xfail(
                strict=True,
                reason=(
                    "HDF5 stores strings as UTF-8 C strings, so a NUL raises "
                    "ValueError and a lone surrogate raises UnicodeEncodeError "
                    "(issue 7.2)"
                ),
            )
        )

    value = DEGENERATE_STRINGS[label]
    backend.serialize("degenerate", value)
    assert_equal_value(backend.deserialize("degenerate"), value)
