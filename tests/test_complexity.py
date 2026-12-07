"""Regression guards for cost: how work grows with the size of the store.

Marked ``slow`` as a file, so the default local loop skips them and CI's plain
``pytest`` run includes them.

Two rules shape every guard here, both learned from the rest of this suite:

* **Count work, do not time it, wherever counting is possible.** A call spy is
  deterministic; a stopwatch is a flake waiting for a busy CI runner. The one
  timing guard present is non-strict and exists only because the issue's table
  quotes a wall-clock ratio -- the deterministic guard beside it is the real pin.
* **Compare two sizes in the same run, never against an absolute number.** A
  threshold in microseconds or bytes measures the machine; a ratio measures the
  implementation.

``test_compact_reclaims_deleted_space`` in ``test_backend_contract.py`` owns the
"store size after deleting every key" row of that table, so it is not repeated
here.
"""

from __future__ import annotations

import pickle
import time

import pytest

from effidict import Cache, LRUPolicy, SqliteBackend

from .helpers import sidecars_of, store_bytes

pytestmark = pytest.mark.slow

SMALL = 100
LARGE = 4000

#: Fixed so the binary reference size does not move with the interpreter.
#: Protocol 5 is available from Python 3.8.
REFERENCE_PICKLE_PROTOCOL = 5


def _count_enumerated(backend):
    """Wrap ``keys()`` to record how many keys each call hands back.

    Counting *calls* is not enough: ``__contains__`` calls ``keys()`` exactly once
    whatever the store size, and the cost is the length of the list it returns. So
    the guard counts keys enumerated, which grows with N today and is zero once
    membership becomes a point lookup.
    """
    total = [0]
    original = backend.keys

    def counting_keys():
        result = original()
        if hasattr(result, "__len__"):
            total[0] += len(result)
            return result

        # A lazy result is counted as the caller consumes it, rather than being
        # materialised on its behalf: that keeps the metric honest if keys()
        # becomes a generator while __contains__ still scans it.
        def counting_proxy():
            for item in result:
                total[0] += 1
                yield item

        return counting_proxy()

    backend.keys = counting_keys

    def restore():
        # delattr, not setattr: the patch is an instance attribute shadowing the
        # class method, so reassigning it would leave the instance permanently
        # reshaped.
        del backend.keys

    return total, restore


# --------------------------------------------------------------------------
# membership
# --------------------------------------------------------------------------


def test_membership_cost_does_not_grow_with_the_store(backend_cls, policy_cls, make_dict):
    """A membership check must cost the same at 4000 keys as at 100.

    Measured by counting the keys the backend is asked to enumerate, not by
    timing: 90 at N=100 and 3990 at N=4000 today, which is the linear scan behind
    the wall-clock ratio quoted in the issue.
    """
    enumerated_by_size = {}

    for size in (SMALL, LARGE):
        d = make_dict(max_in_memory=10)
        for i in range(size):
            d[f"k{i:05d}"] = "v"

        total, restore = _count_enumerated(d._store.backend)
        try:
            assert ("absent" in d) is False
        finally:
            restore()
        enumerated_by_size[size] = total[0]

    assert enumerated_by_size[LARGE] == 0, (
        f"one membership check enumerated {enumerated_by_size[LARGE]} keys at "
        f"N={LARGE} (and {enumerated_by_size[SMALL]} at N={SMALL}); it should "
        f"enumerate none"
    )


def test_membership_time_is_flat(make_dict):
    """The wall-clock form of the guard above, as a ratio within one run.

    Not strict, and no absolute threshold: it exists because the issue's table
    quotes 18x, and a ratio is the only machine-independent way to express that.
    A busy runner can compress the ratio, which is exactly why the key-counting
    guard above carries the strict marker instead.
    """
    timings = {}
    for size in (SMALL, LARGE):
        d = make_dict(max_in_memory=10)
        for i in range(size):
            d[f"k{i:05d}"] = "v"
        start = time.perf_counter()
        for _ in range(50):
            ("absent" in d)
        timings[size] = (time.perf_counter() - start) / 50

    ratio = timings[LARGE] / timings[SMALL]
    assert ratio < 4, (
        f"membership got {ratio:.1f}x slower going from {SMALL} to {LARGE} keys "
        f"({timings[SMALL] * 1e6:.0f}us -> {timings[LARGE] * 1e6:.0f}us)"
    )


# --------------------------------------------------------------------------
# reads must not write
# --------------------------------------------------------------------------


def test_read_only_pass_performs_no_writes(make_dict, backend_spy):
    """Reading 500 keys through a 50-key cache must not write anything.

    After the warm-up below every value is on disk and the cache is clean, so
    each eviction during the measured pass rewrites bytes that are already
    there -- 500 writes for 500 reads today. The equivalent
    invariant is pinned per-policy in ``test_tier_invariants.py``; this is the
    at-scale cost guard.
    """
    d = make_dict(max_in_memory=50)
    keys = [f"k{i:04d}" for i in range(500)]

    # The disk is seeded directly and the store is never written through, so no
    # entry is ever dirty and the cache starts empty. A warm-up read pass is not
    # enough: it only cleans entries the policy happens to evict, and under
    # random eviction a dirty entry can survive it and then be written during
    # the measured pass -- a write I5 requires, which this assertion would count
    # against a correct implementation. Seeding removes the dependency on which
    # victim the policy picks.
    for key in keys:
        d._store.backend.serialize(key, f"v-{key}")

    with backend_spy(d._store.backend) as spy:
        for key in keys:
            assert d[key] == f"v-{key}"

        writes = spy.count("serialize") + spy.count("write_many")
        assert writes == 0, f"a read-only pass over {len(keys)} keys issued {writes} writes"


# --------------------------------------------------------------------------
# bulk writes
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason=(
        "there is no batch path: load_from_dict loops over serialize, one backend "
        "call and one transaction per item (issue 4.1)"
    ),
)
def test_bulk_write_does_not_issue_one_call_per_item(make_dict, backend_spy):
    """Loading 3000 items must not mean 3000 backend round-trips.

    Counted rather than timed, so the guard states the structural property -- work
    proportional to chunks, not items -- instead of a speed that depends on the
    disk underneath. The 274x penalty in the issue's table is what that costs in
    wall clock.

    Driven through ``load_from_dict``, which is the bulk path that exists today,
    rather than ``update()`` -- that is still a contract stub, so calling it would
    make this guard fail with issue 6.1's ``NotImplementedError`` instead of
    measuring the batch defect it is named for. Issue 4.1 replaces
    ``load_from_dict`` with ``update()``; this call site moves then.
    """
    items = {f"k{i:05d}": "v" for i in range(3000)}
    d = make_dict(max_in_memory=10)

    with backend_spy(d._store.backend) as spy:
        d.load_from_dict(items)

        per_item = spy.count("serialize")
        batched = spy.count("write_many")
        total = per_item + batched

    # Both paths bounded, not just the per-item one. Counting serialize alone
    # let an implementation satisfy a test named "does not issue one call per
    # item" by issuing one *write_many* per item instead -- 3000 round trips
    # under a different name. The property is work proportional to chunks, so
    # the total is what has to be small.
    #
    # items // 100 is a real constraint, not just a round number: it requires a
    # chunk of at least 100 items. That is well inside what any batching scheme
    # would choose -- the defect being pinned is 3000 calls, and a typical
    # implementation lands in single digits -- but if issue 4.1 wants smaller
    # chunks for memory reasons, this bound is what it has to change.
    assert total <= len(items) // 100, (
        f"a bulk load of {len(items)} items issued {total} backend writes "
        f"({per_item} single, {batched} batched)"
    )


# --------------------------------------------------------------------------
# stored size
# --------------------------------------------------------------------------


def quiesced_size(backend):
    """Bytes the store occupies once nothing is holding its data out of it.

    ``store_bytes`` answers what the store occupies *right now*, journal
    included, which is the question ``destroy`` and the containment oracle ask.
    It is the wrong question here. Both guards below ask what the *data* costs
    to store, and in WAL mode a committed value stays in ``-wal`` until a
    checkpoint while a fixed 32 KiB ``-shm`` exists for as long as any
    connection is open -- so a live measurement reports journal churn, and the
    churn dwarfs the data. Measured, a 10k-integer list live: 4 KiB of
    database, 82 of journal, 32 of shared-memory index.

    Closing checkpoints and drops both, which is why the measurement is taken
    closed rather than by subtracting the sidecars: a subtraction would still
    be reading a database the data has not reached. The assertion is the pin --
    ``test_stored_size_grows_linearly_with_the_data`` runs this for SQLite
    without an ``xfail`` over it, so dropping the close from here fails there.
    """
    backend.close()
    assert not sidecars_of(backend.storage_path), (
        "precondition: the store is quiesced, so what follows measures the "
        "database rather than an un-checkpointed journal"
    )
    return store_bytes(backend.storage_path)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "SQLite stores values as JSON text, so a list of integers costs roughly "
        "2.3x what the same data costs encoded as bytes (issue 4.3)"
    ),
)
def test_stored_payload_is_not_far_larger_than_the_data(tmp_path):
    """A stored value must not cost much more than the data it holds.

    Expressed against the same data pickled, in the same run, rather than a byte
    count: 68 KB of SQLite file for a 10k-integer list whose binary form is 29 KB.
    JSON text also rules out every value that is not JSON-encodable, which is the
    same defect seen from the other side in ``test_backend_contract.py``.
    """
    value = list(range(10000))
    # Protocol pinned: the default changes between interpreter versions, which
    # would quietly move the reference size -- and therefore this ratio -- the
    # next time the CI matrix upgrades Python.
    binary_size = len(pickle.dumps(value, protocol=REFERENCE_PICKLE_PROTOCOL))

    backend = SqliteBackend(str(tmp_path / "store"))
    try:
        backend.serialize("payload", value)
        stored = quiesced_size(backend)
    finally:
        try:
            backend.destroy()
        except OSError:
            pass

    assert stored <= binary_size * 1.5, (
        f"storing a 10k-integer list took {stored / 1024:.0f} KiB where its "
        f"binary form is {binary_size / 1024:.0f} KiB ({stored / binary_size:.1f}x)"
    )


def test_stored_size_grows_linearly_with_the_data(backend_cls, tmp_path):
    """Four times the data must not cost dramatically more than four times the space.

    A ratio within one run, so it says nothing about absolute efficiency -- that
    is the guard above -- only that cost per item does not degrade as the store
    fills. That distinction matters for a store aimed at data far larger than
    RAM: a layout whose overhead grows with key count gets worse exactly where it
    is needed most.

    Measured quiesced, over 250 vs 1000 items of 200 bytes: Pickle 215 and JSON
    202 bytes per item at both sizes, SQLite 279 -> 258 as its fixed header
    amortises, HDF5 639 -> 630. No backend degrades, so none is excused here.

    HDF5 used to be, on a reading of 343 -> 569 attributed to its group index
    growing with the number of links. That measurement was taken on an open
    file and was reading unflushed buffers, which understate a small store far
    more than a large one -- closed, the same 250-key store measures 639 bytes
    per item rather than 343, and the growth disappears. The index does grow;
    it does not grow fast enough to show up between these two sizes.
    """
    sizes = {}
    for count in (250, 1000):
        backend = backend_cls(str(tmp_path / f"store-{count}"))
        try:
            for i in range(count):
                backend.serialize(f"k{i:05d}", "x" * 200)
            sizes[count] = quiesced_size(backend)
        finally:
            try:
                backend.destroy()
            except OSError:
                pass

    growth = sizes[1000] / sizes[250]
    assert growth < 4 * 1.6, (
        f"4x the items took {growth:.1f}x the space "
        f"({sizes[250]} -> {sizes[1000]} bytes)"
    )


class _CountingValues(dict):
    """A cache's value dict that counts how many entries get walked.

    Every way of reading a dict's contents in bulk is counted, not just
    ``values()``, so the guard below measures "did anything traverse the cache"
    rather than "was it traversed the way I expected".
    """

    def __init__(self, *args):
        super().__init__(*args)
        self.visited = 0

    def _walk(self):
        self.visited += len(self)

    def values(self):
        self._walk()
        return super().values()

    def items(self):
        self._walk()
        return super().items()

    def keys(self):
        self._walk()
        return super().keys()

    def __iter__(self):
        self._walk()
        return super().__iter__()


@pytest.mark.parametrize("size", [SMALL, LARGE])
def test_checking_the_byte_budget_does_not_walk_the_cache(size):
    """Asking whether the cache is over budget must not cost the cache's size.

    ``Store`` consults ``evict_candidates`` after every single write, and with
    ``max_bytes`` set that consults the byte total -- including on the writes
    that shed nothing, which is most of them. A total summed on demand turns a
    plain fill quadratic: measured at 500,500 entries walked for 1,000 writes
    and 2,001,000 for 2,000, against zero for a total carried as it changes.

    Counted rather than timed, like the guards above, and asserted as zero
    rather than as a ratio: nothing in a fill legitimately needs to read the
    whole cache, so the correct answer does not depend on the size at all.
    """
    cache = Cache(policy=LRUPolicy(), max_items=size * 10, max_bytes=10 ** 12)
    cache._values = _CountingValues(cache._values)

    for index in range(size):
        cache.put(f"k{index}", "v")
        list(cache.evict_candidates())

    assert cache._values.visited == 0, (
        f"filling a {size}-entry cache under a byte budget walked "
        f"{cache._values.visited} entries; a summed total would give "
        f"{size * (size + 1) // 2}"
    )


class _CountingPolicy(LRUPolicy):
    """An LRU policy that reports how many keys each selection call walks."""

    def __init__(self):
        super().__init__()
        self.visited = 0

    def victims(self):
        order = list(super().victims())
        self.visited += len(order)
        return iter(order)

    def victim(self):
        self.visited += 1
        return super().victim()


@pytest.mark.parametrize("size", [SMALL, LARGE])
def test_shedding_one_entry_does_not_walk_the_cache(size):
    """One write past the bound must not cost the size of the cache.

    The steady state of a bounded cache is one eviction per write, so this is
    nearly every call. ``victims()`` cannot serve it cheaply -- it has to build
    the whole ordering before it yields anything -- while ``victim()`` reads the
    ordering's endpoint, which is why the policy has both.

    Counted rather than timed, like the write guards above: the number of keys
    the policy was asked to walk is the thing that grows, and at 100 entries a
    timer cannot tell a scan from a lookup. Asserted as a constant rather than a
    ratio because the correct answer does not depend on the size at all -- one
    victim, one key visited -- and a ratio would accept a scan that got twice as
    expensive in both runs.
    """
    policy = _CountingPolicy()
    cache = Cache(policy=policy, max_items=size)
    for index in range(size):
        cache.put(f"k{index}", "v")
    cache.put("one-too-many", "v")

    policy.visited = 0
    candidates = list(cache.evict_candidates())

    assert len(candidates) == 1, (
        f"one entry over a {size}-entry budget named {len(candidates)} victims"
    )
    assert policy.visited == 1, (
        f"selecting one victim from a {size}-entry cache walked "
        f"{policy.visited} keys"
    )


@pytest.mark.parametrize("size", [SMALL, LARGE])
def test_shedding_one_entry_by_bytes_does_not_walk_the_cache(size):
    """The same steady state, reached through the byte budget instead.

    A byte-bounded cache sheds one victim per write exactly as an item-bounded
    one does, so it has the same claim on the cheap path. Sending every byte
    excess through ``victims()`` instead cost the size of the cache per
    eviction: 1,001,000 policy entries copied across 1,000 single-entry
    evictions from a 1,000-entry cache, against 1,000 for the identical
    item-bounded run above.

    ``max_items`` is left unset so only the byte excess can reach the
    selection, and the budget is taken from the cache once it is full rather
    than computed from the estimator -- the claim is about one entry over the
    bound, whatever the estimator makes an entry weigh.
    """
    policy = _CountingPolicy()
    value = "v" * 64
    cache = Cache(policy=policy, max_bytes=10 ** 12)
    for index in range(size):
        cache.put(f"k{index}", value)

    cache.max_bytes = cache.nbytes()          # exactly full, by its own measure
    cache.put("one-too-many", value)

    policy.visited = 0
    candidates = list(cache.evict_candidates())

    assert len(candidates) == 1, (
        f"one entry over a {size}-entry byte budget named "
        f"{len(candidates)} victims"
    )
    assert policy.visited == 1, (
        f"selecting one victim from a {size}-entry cache walked "
        f"{policy.visited} keys"
    )
