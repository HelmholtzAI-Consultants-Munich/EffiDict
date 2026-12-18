"""Specs for what may be used as a key.

Three of the four backends derive a storage *location* from the key -- a filename
for Pickle and JSON, a dataset path for HDF5 -- so a key is not merely data.
SQLite stores it in a column and handles every probe below correctly, which is why
the expectations here are per-backend rather than uniform.

The ``BROKEN_KEYS`` table was derived by round-tripping each key through each
backend, not by reading the source, and ``test_key_table_matches_reality``
re-derives it on every run so it cannot go stale.
"""

from __future__ import annotations

import json
import os
import pickle
import shutil
import unicodedata

import pytest

from effidict import EffiDict, Hdf5Backend, JSONBackend, PickleBackend, SqliteBackend
from effidict import disk_backend

from .conftest import release_store
from .helpers import SIDECAR_SUFFIXES

#: Keys that exercise the boundary between "key as data" and "key as location".
KEY_PROBES = {
    "separator": "a/b",
    "traversal": "../escaped",
    "empty": "",
    "overlong": "x" * 300,
    "dot": ".",
    "dotdot": "..",
    "nul": "a\x00b",
}

#: Which backends fail to round-trip each probe today. Literal on purpose: a
#: computed expectation would assert whatever currently happens.
BROKEN_KEYS = {
    "separator": {PickleBackend, JSONBackend, Hdf5Backend},
    "traversal": {PickleBackend, JSONBackend, Hdf5Backend},
    "empty": {PickleBackend, JSONBackend, Hdf5Backend},
    "overlong": {PickleBackend, JSONBackend},
    "dot": {PickleBackend, JSONBackend, Hdf5Backend},
    "dotdot": {PickleBackend, JSONBackend},
    "nul": {PickleBackend, JSONBackend, Hdf5Backend},
}

#: Backends that write a key's value *outside* the storage directory when the key
#: contains ``..``. A containment failure, distinct from mere corruption.
#:
#: HDF5 is not one of them, and the distinction is worth stating because the two
#: failures look alike from the outside. ``create_dataset("../escaped", ...)``
#: succeeds and builds a group literally named ``..`` inside the file --
#: ``/.. (Group)``, ``/../escaped (Dataset)`` -- so ``keys()`` reports ``'..'``,
#: the key does not round-trip, and nothing is written outside the store. Mangled
#: but contained.
TRAVERSAL_ESCAPES = {PickleBackend, JSONBackend}


def _contains(root, path):
    """Whether ``path`` lies within ``root``, comparing the paths as given.

    ``startswith`` is not containment: ``<root>-escaped`` shares the prefix but is
    a sibling, so this compares path components via ``commonpath``.
    """
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:  # different drives on Windows
        return False


def _is_inside(path, root):
    """Whether ``path`` is within ``root`` both lexically and after resolution.

    Both halves are required. Resolution alone would skip a symlink planted
    *beside* the store that points into it -- the entry was still created outside,
    which is exactly what the traversal guard exists to catch. Lexical alone would
    skip a symlink *inside* the store that points out of it.
    """
    return _contains(os.path.abspath(root), os.path.abspath(path)) and _contains(
        os.path.realpath(root), os.path.realpath(path)
    )


def _entries_outside(backend):
    """Every filesystem entry under the store's parent tree that is not the store.

    Directories are scanned as well as files. A files-only walk cannot see an
    escaped *empty* directory or a symlinked one, and a sharded layout that
    creates a directory per key prefix is exactly the shape issue 7.1 may
    introduce -- so the guard has to hold for the implementation that replaces
    today's, not just for today's.

    The store's own ancestors are exempt: they are how you reach the store, not
    an escape. Without that exemption every run would report the store's parent
    directory and the check would be useless.

    ``os.walk`` does not follow symlinks, so a symlinked directory is reported as
    an entry rather than silently traversed.
    """
    # Passed through unresolved: _is_inside normalises both sides itself, and
    # handing it an already-resolved root would compare a realpath against an
    # abspath. On macOS /var is a symlink to /private/var, so that mismatch makes
    # every entry -- including the store -- look like an escape.
    store = backend.storage_path
    root = os.path.dirname(os.path.dirname(backend.storage_path))

    # Ancestors are matched on the entry's own path, never on where it resolves
    # to. Resolving first would exempt a symlink whose *target* is an ancestor,
    # so planting a link beside the store would hide it from this check.
    ancestors = set()
    current = os.path.dirname(os.path.abspath(backend.storage_path))
    while True:
        ancestors.add(current)
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent

    # The store's own sidecars are the store. SQLite in WAL mode keeps
    # ``store.db-wal`` and ``store.db-shm`` beside the database, so without this
    # every SQLite write would be reported as writing outside its own store.
    #
    # Narrow on three counts, because an exemption is a hole in the one oracle
    # every containment spec in this file reads. Only SQLite keeps sidecars, so
    # only SQLite gets the exemption: a Pickle store named ``store`` is a
    # *directory*, and the key ``../store-wal`` writes a real escape wearing
    # exactly that name. Only exact names count, never a prefix. And only a
    # regular file, since a directory or a symlink by that name is not
    # something SQLite wrote.
    sidecars = set()
    if isinstance(backend, SqliteBackend):
        sidecars = {
            os.path.abspath(os.fsdecode(store) + suffix)
            for suffix in SIDECAR_SUFFIXES
        }

    outside = []
    for dirpath, dirnames, filenames in os.walk(root):
        for name in list(dirnames) + list(filenames):
            entry = os.path.join(dirpath, name)
            if _is_inside(entry, store):
                continue
            if (
                os.path.abspath(entry) in sidecars
                and os.path.isfile(entry)
                and not os.path.islink(entry)
            ):
                continue
            if os.path.abspath(entry) in ancestors:
                continue
            outside.append(os.path.relpath(entry, root))
    return sorted(outside)


def _roundtrip(backend, key, value="v"):
    """Classify what a backend does with ``key``: ok, corrupt, escapes, or raises.

    Shared by the specs and by the self-check below, so there is one definition of
    "handled correctly" rather than one per test.
    """
    try:
        backend.serialize(key, value)
    except Exception as exc:  # noqa: BLE001 - the exception type is the finding
        return type(exc).__name__

    if _entries_outside(backend):
        return "escapes"
    if key not in backend.keys():
        return "corrupt"
    if backend.deserialize(key) != value:
        return "bad-value"
    return "ok"


@pytest.fixture
def probe_backend(backend_cls, storage_dir):
    """A backend nested one level down, so a ``..`` escape has somewhere to land."""
    nested = storage_dir / "nested"
    nested.mkdir(exist_ok=True)
    backend = backend_cls(str(nested / "store"))
    yield backend
    try:
        backend.destroy()
    except OSError:
        pass
    # Remove the whole nested directory, not just the store: destroy() leaves the
    # directory itself, and the traversal probe deliberately writes a file beside
    # the store. Anything that escaped *above* nested still lands in storage_dir,
    # where conftest's leak detector will catch it.
    shutil.rmtree(nested, ignore_errors=True)



def _with_int_key_on_disk(make_dict, key=1):
    """A store where ``key`` has reached the disk tier, deterministically.

    The write goes through ``__setitem__`` first, so the dict-level path is
    exercised and a backend that refuses the key still raises from here. The spill
    itself is then forced by calling the backend and dropping the cache copy --
    the same two operations an eviction performs -- rather than by provoking the
    policy into choosing this key.

    Provoking it is not viable. LIFO and MRU never evict an early key, and
    ``RandomPolicy`` picks its victim by coin flip, so any bounded number of
    filler writes leaves a nonzero chance the probe never spills. That would turn
    a matrix case into a silent skip, which is worse than not having the test at
    all. Same reasoning, and the same technique, as ``_spill_to_disk`` in the
    tier-invariant specs.

    ``TypeError`` is deliberately allowed to propagate -- for Pickle and HDF5 that
    is the rejection path the caller wants to inspect.
    """
    store = make_dict(max_in_memory=4)
    store[key] = "one"
    store._store.backend.serialize(key, "one")
    store._store.cache.discard(key)
    return store


def _xfail_if_broken(request, label, backend_cls):
    if backend_cls in BROKEN_KEYS[label]:
        request.applymarker(
            pytest.mark.xfail(
                strict=True,
                reason=(
                    f"{backend_cls.__name__} derives a storage location from the "
                    f"key, so {label} keys do not round-trip (issue 7.1)"
                ),
            )
        )


# --------------------------------------------------------------------------
# key type
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason=(
        "non-string keys are neither rejected nor preserved: SQLite/JSON coerce "
        "them to str, Pickle/HDF5 leak a raw TypeError from os.path/h5py "
        "(issue 7.1)"
    ),
)
def test_non_string_keys_are_rejected_or_roundtrip(backend_cls, policy_cls, make_dict):
    """A non-string key must be refused with an actionable error.

    Silently coercing is the damaging outcome. With ``d[1] = "one"`` SQLite and
    JSON store ``"1"``, and once the entry exists in both tiers ``keys()`` returns
    ``['1', 1]`` -- one logical entry as two keys, with both ``1 in d`` and
    ``'1' in d`` true.

    Pickle and HDF5 do raise ``TypeError``, but from ``os.path.join`` and h5py
    respectively, so the message says nothing about keys needing to be strings.

    Both outcomes in the name are accepted, because either is a defensible
    contract; what is not acceptable is accepting the key and changing it.

    "Rejected" is pinned to one exact shape rather than left open: a ``TypeError``
    whose message says that keys must be strings. ``TypeError`` is what ``dict``
    itself raises for a key it cannot accept, and a spec that accepted any
    exception with any wording would not constrain the implementation at all. If
    issue 7.1 wants a different exception or phrasing, this assertion is the place
    to change it deliberately.

    The
    integer has to be pushed out to disk first: while it sits in the cache the
    in-memory dict preserves it perfectly, so a test that never evicts would
    report success on a store that corrupts the key the moment it spills.
    """
    try:
        d = _with_int_key_on_disk(make_dict)
    except TypeError as exc:
        message = str(exc).lower()
        assert "key" in message and "str" in message, (
            f"refusal should say keys must be strings; got: {exc}"
        )
        return

    # Accepted, so it must have survived unchanged. Membership is asserted before
    # the value, so a coerced key fails cleanly here rather than raising KeyError
    # out of the subscript.
    assert 1 in d, "the integer key vanished once it reached disk"
    assert "1" not in d, "the integer key was coerced to a string"
    assert "1" not in d.keys(), f"keys() reports a coerced duplicate: {d.keys()}"
    assert d[1] == "one"


# --------------------------------------------------------------------------
# keys that look like paths
# --------------------------------------------------------------------------


def test_keys_containing_path_separators(request, backend_cls, probe_backend):
    """``'a/b'`` is a legal dict key and must round-trip as one key.

    HDF5 is the quiet one. ``create_dataset`` creates missing parent groups, so
    the write succeeds and the file ends up holding ``/a (Group)`` and
    ``/a/b (Dataset)``; ``keys()`` then reports ``'a'``. The value is still there,
    addressed by a key the caller never used.
    """
    _xfail_if_broken(request, "separator", backend_cls)

    assert _roundtrip(probe_backend, KEY_PROBES["separator"]) == "ok"


def test_key_traversal_is_neutralised(request, backend_cls, probe_backend):
    """A key containing ``..`` must not write outside the storage directory.

    Containment, not merely round-tripping: ``d["../escaped"] = v`` writes
    ``escaped`` a directory above the store on Pickle and JSON. Asserted against
    the whole parent tree rather than the store itself, because a check scoped to
    the store cannot see something that left it.
    """
    if backend_cls in TRAVERSAL_ESCAPES:
        request.applymarker(
            pytest.mark.xfail(
                strict=True,
                reason=(
                    f"{backend_cls.__name__} joins the key onto its storage path "
                    f"unsanitised, so '..' writes outside the store (issue 7.1). "
                    f"The Readme carries this as a known gap: clearing this "
                    f"marker is where that bullet goes"
                ),
            )
        )

    # Refusing the key outright is a legitimate way to satisfy containment, so a
    # raise is not a failure here -- but the tree is still scanned afterwards, in
    # case the write got partway before failing.
    try:
        probe_backend.serialize(KEY_PROBES["traversal"], "v")
    except Exception:  # noqa: BLE001 - refusal is an acceptable outcome
        pass

    outside = _entries_outside(probe_backend)
    assert not outside, f"a '..' key wrote outside the store: {outside}"


#: Keys that escape *past* the tree ``_entries_outside`` walks. Its root is
#: ``dirname(dirname(storage_path))``, which is ``storage_dir``, so the spec above
#: can only see an escape that happens to land inside it -- ``'../escaped'`` does.
#: These two do not: an absolute key replaces the storage prefix outright, because
#: ``os.path.join`` discards everything before an absolute segment, and three
#: ``..`` segments climb out of ``storage_dir`` altogether. Both were reproduced
#: against PickleBackend and JSONBackend before this spec was written.
ESCAPE_KEYS = {
    "absolute": "{sentinel}/escaped",
    "deep traversal": "../../../{sentinel_name}/escaped",
}


@pytest.mark.parametrize("label", sorted(ESCAPE_KEYS))
def test_keys_cannot_write_outside_the_storage_tree(
    request, label, backend_cls, probe_backend, tmp_path
):
    """No key may place a file outside the store, however it is spelled.

    Containment has to hold for the whole key domain, not for one relative key.
    Checked against a sentinel directory rather than by walking a tree: an
    absolute key can land anywhere the process can write, so there is no tree to
    walk. The sentinel sits beside ``storage_dir`` under ``tmp_path``, which also
    puts it outside the autouse leak detector -- nothing else in the suite would
    notice a file arriving there.
    """
    sentinel = tmp_path / "outside-the-store"
    sentinel.mkdir(exist_ok=True)
    key = ESCAPE_KEYS[label].format(sentinel=sentinel, sentinel_name=sentinel.name)

    if backend_cls in TRAVERSAL_ESCAPES:
        request.applymarker(
            pytest.mark.xfail(
                strict=True,
                reason=(
                    f"{backend_cls.__name__} joins the key onto its storage path "
                    f"unsanitised, so a {label} key writes outside the store "
                    f"(issue 7.1). The Readme carries this as a known gap: "
                    f"clearing this marker is where that bullet goes"
                ),
            )
        )

    try:
        # Refusing the key is a legitimate way to satisfy containment, so a raise
        # is not a failure -- but the sentinel is inspected either way, in case
        # the write got partway before failing.
        try:
            probe_backend.serialize(key, "v")
        except Exception:  # noqa: BLE001 - refusal is an acceptable outcome
            pass

        escaped = sorted(entry.name for entry in sentinel.iterdir())
        assert not escaped, (
            f"{label} key wrote outside the storage tree: {escaped}"
        )
    finally:
        # Removed here, not by the leak detector: the sentinel is outside
        # storage_dir by design, so nothing else cleans it up.
        shutil.rmtree(sentinel, ignore_errors=True)


def test_a_key_the_store_never_held_cannot_delete_a_file_beside_it(
    backend_cls, policy_cls, probe_backend
):
    """Membership decides deletion, so a probe that escapes is a delete that escapes.

    Regression from issue 2.2. ``Store.delete`` refuses a key the store does
    not have, and that refusal was the only thing standing between a traversal
    key and an unrelated file: while ``has`` answered from the key listing it
    could never name one. The point lookup that replaced it joined the key onto
    the storage path, so ``'../outsider'`` found a real file one level up,
    membership said yes, and the delete went through. Reproduced against
    Pickle and JSON; SQLite keeps keys in a column and HDF5 resolves them
    inside its own file, so neither reached the filesystem.

    Distinct from ``test_keys_cannot_write_outside_the_storage_tree`` above,
    which is about a key this store *writes*. This one is about a path the
    store never held at all.

    Refusing such a key outright is issue 7.1's answer and would satisfy this
    spec too. What must not happen is the file disappearing.
    """
    beside_the_store = os.path.dirname(probe_backend.storage_path)
    outsider = os.path.join(beside_the_store, "outsider")
    with open(outsider, "w") as handle:
        handle.write("not the store's")
    # Both namings, so the spec does not have to know which backend is running.
    outsider_json = outsider + ".json"
    with open(outsider_json, "w") as handle:
        handle.write("not the store's either")

    d = EffiDict(probe_backend, policy_cls(), max_in_memory=4)
    d["inside"] = "v"

    assert "../outsider" not in d, "a file beside the store answered as a key"
    with pytest.raises(KeyError):
        del d["../outsider"]

    assert os.path.exists(outsider), (
        "deleting a key the store never held removed a file beside it"
    )
    assert os.path.exists(outsider_json), (
        "deleting a key the store never held removed a file beside it"
    )


def test_traversal_key_round_trips(request, backend_cls, probe_backend):
    """``'../escaped'`` is a legal dict key and must round-trip as one key.

    The containment guard above is deliberately satisfied by a refusal and says
    nothing about a write that *succeeds*, so on its own it cannot see HDF5:
    ``serialize('../escaped', v)`` returns cleanly, builds a group literally
    named ``..`` inside the file, and ``keys()`` then reports ``'..'``. Contained,
    but the caller's key is gone -- exactly the corruption ``BROKEN_KEYS``
    already records for this label and that nothing asserted.

    Same shape as ``test_keys_containing_path_separators``: ``_roundtrip``
    subsumes both properties, returning ``escapes`` for a containment failure and
    ``corrupt`` for a mangled key, so this is the stricter statement of the two
    and the containment test stays as the separate, more severe finding.
    """
    _xfail_if_broken(request, "traversal", backend_cls)

    assert _roundtrip(probe_backend, KEY_PROBES["traversal"]) == "ok"


@pytest.mark.parametrize("label", ["empty", "overlong", "dot", "dotdot", "nul"])
def test_empty_and_overlong_keys(request, backend_cls, probe_backend, label):
    """Degenerate but legal string keys must round-trip.

    Round-tripping, not "or refused": every one of these is a valid ``dict`` key,
    and issue 7.1 sanitises the *storage name* rather than restricting the
    keyspace, so refusing them would be a deviation from ``dict`` rather than a
    fix. Today they produce raw filesystem errors -- ``IsADirectoryError``,
    ``OSError: File name too long``, ``ValueError: embedded null byte`` -- or
    silent corruption, where JSON turns ``''`` into a file called ``.json`` and
    ``keys()`` reports ``'.json'``.
    """
    _xfail_if_broken(request, label, backend_cls)

    assert _roundtrip(probe_backend, KEY_PROBES[label]) == "ok"


@pytest.mark.parametrize("label", sorted(KEY_PROBES))
def test_has_agrees_with_keys_about_every_probe(probe_backend, label):
    """Whatever a probe key becomes on the way in, ``has`` must match the listing.

    The round-trip specs above ask whether a key survives. This asks the
    narrower question that still has to hold when it does not: a backend may
    refuse the key, mangle it, or store it faithfully -- all three are answers
    issue 7.1 will revisit -- but ``has`` and ``keys`` must give the same
    account of what is in the store, because what is built on them assumes it.
    ``Store.count`` counts a cached key only when the backend says it does not
    have it, and ``Store.delete`` refuses a key the store says it lacks.

    Regression. HDF5's ``has`` borrowed the filesystem's name rule and read
    ``".."`` as the parent directory. HDF5 is not a filesystem and ``".."`` is
    an ordinary dataset name there -- ``BROKEN_KEYS`` above says as much,
    listing only the two file-per-key backends as broken for ``dotdot``, and
    ``test_key_table_matches_reality`` re-derives that every run. ``keys()``
    reported the key while ``has`` denied it, which left ``del d['..']``
    raising ``KeyError`` on a key the store held and ``len()`` counting a
    dual-resident one twice.
    """
    key = KEY_PROBES[label]
    try:
        probe_backend.serialize(key, "v")
    except Exception:  # noqa: BLE001 - refusing the key is one of the answers
        return

    assert probe_backend.has(key) is (key in probe_backend.keys()), (
        f"has({key!r}) said {probe_backend.has(key)} while keys() reports "
        f"{probe_backend.keys()}"
    )


# --------------------------------------------------------------------------
# self-check: the tables above must keep matching reality
# --------------------------------------------------------------------------


@pytest.mark.parametrize("label", sorted(KEY_PROBES))
def test_key_table_matches_reality(backend_cls, probe_backend, label):
    """Re-derive ``BROKEN_KEYS`` every run so the literal table cannot drift."""
    verdict = _roundtrip(probe_backend, KEY_PROBES[label])
    expected_broken = backend_cls in BROKEN_KEYS[label]

    assert (verdict != "ok") == expected_broken, (
        f"{backend_cls.__name__} / {label}: table says "
        f"{'broken' if expected_broken else 'ok'}, reality says {verdict}"
    )


def test_the_oracle_does_not_exempt_an_escape_named_like_a_sidecar(storage_dir):
    """The sidecar exemption has to be exact, or the oracle stops reporting.

    ``_entries_outside`` ignores ``store-wal`` and ``store-shm`` because SQLite
    in WAL mode really does keep them beside its database. Nothing else does,
    and a Pickle store named ``store`` is a directory: the key ``../store-wal``
    puts a real escape beside it with precisely that name. Waved through, it
    would not be one escape missed but every containment spec in this file
    reading an oracle that had been taught to look away.
    """
    inner = storage_dir / "inner"
    inner.mkdir()
    backend = PickleBackend(str(inner / "store"))

    try:
        backend.serialize("../store-wal", "v")

        assert _entries_outside(backend) == ["inner/store-wal"], (
            "an escape named like a SQLite sidecar was exempted from the "
            "containment check"
        )
    finally:
        shutil.rmtree(inner, ignore_errors=True)


def test_the_oracle_exempts_only_a_sidecar_sqlite_could_have_written(storage_dir):
    """A name is not ownership, in the one direction the exemption allows.

    SQLite's sidecars are plain files beside the database. A *directory* by
    that name is something else that arrived there, and the point of the
    exemption is that the store's own files are not escapes -- not that the
    name is a pass. Pins both halves at once: the two real sidecars are
    exempted, and the lookalike directory is still reported.
    """
    inner = storage_dir / "inner"
    inner.mkdir()
    backend = SqliteBackend(str(inner / "store"))

    try:
        backend.serialize("k", "v")  # forces the WAL sidecars into existence
        (inner / "store-journal").mkdir()

        assert _entries_outside(backend) == ["inner/store-journal"], (
            "the exemption covers more, or less, than SQLite's own sidecars"
        )
    finally:
        backend.destroy()
        shutil.rmtree(inner, ignore_errors=True)


def test_traversal_escape_table_matches_reality(backend_cls, probe_backend):
    """Same for ``TRAVERSAL_ESCAPES``, which is a containment claim."""
    verdict = _roundtrip(probe_backend, KEY_PROBES["traversal"])

    assert (verdict == "escapes") == (backend_cls in TRAVERSAL_ESCAPES), (
        f"{backend_cls.__name__}: table says "
        f"{'escapes' if backend_cls in TRAVERSAL_ESCAPES else 'contained'}, "
        f"reality says {verdict}"
    )


# --------------------------------------------------------------------------
# keys the *filesystem* cannot tell apart
# --------------------------------------------------------------------------

#: Pairs of distinct ``dict`` keys that some filesystems fold together. macOS
#: APFS does both; Windows NTFS folds case; Linux ext4 does neither.
FOLDING_KEY_PAIRS = {
    "case": ("Alpha", "alpha"),
    "normalization": (
        unicodedata.normalize("NFC", "é") + "k",
        unicodedata.normalize("NFD", "é") + "k",
    ),
}

#: Backends that derive a *path* from the key, so a folding filesystem decides
#: whether two keys are one. SQLite and HDF5 keep keys inside a single file and
#: are unaffected -- measured, both keep the pair distinct on a folding
#: filesystem.
PATH_PER_KEY_BACKENDS = {PickleBackend, JSONBackend}


def _filesystem_folds(directory, first, second):
    """Whether this filesystem keeps two names apart, asked rather than assumed.

    Run against ``directory`` so it measures the filesystem the backends
    actually write to, which is not necessarily the one the repository is on.
    """
    probe = os.path.join(directory, "fs-folding-probe")
    os.makedirs(probe, exist_ok=True)
    try:
        for name, body in ((first, "a"), (second, "b")):
            with open(os.path.join(probe, name), "w", encoding="utf-8") as handle:
                handle.write(body)
        return len(os.listdir(probe)) < 2
    finally:
        shutil.rmtree(probe, ignore_errors=True)


@pytest.mark.parametrize("label", sorted(FOLDING_KEY_PAIRS))
def test_keys_differing_only_by_case_or_normalization_stay_distinct(
    request, label, backend_cls, probe_backend, storage_dir
):
    """Two keys a ``dict`` keeps apart must not become one on disk.

    ``'A'`` and ``'a'``, or the NFC and NFD spellings of the same character, are
    distinct ``dict`` keys. On a case-insensitive or normalizing filesystem the
    file-per-key backends write both to one path: measured here as one file
    where there should be two, with the second write silently overwriting the
    first. That is data loss, not a formatting quirk.

    The differential oracle cannot carry this -- its key alphabet excludes
    uppercase and non-ASCII for exactly this reason, which documented the defect
    and pinned nothing, so issue 7.1 could land with the collision intact.

    Scoped by probing the filesystem at runtime rather than by platform name, so
    the expectation is right on a case-sensitive runner (where these backends
    pass) and on a folding one (where they must not). Strict, so a backend that
    starts escaping its keys flips the marker.
    """
    first, second = FOLDING_KEY_PAIRS[label]

    if backend_cls in PATH_PER_KEY_BACKENDS and _filesystem_folds(
        str(storage_dir), first, second
    ):
        request.applymarker(
            pytest.mark.xfail(
                strict=True,
                reason=(
                    f"{backend_cls.__name__} uses the key as a filename and this "
                    f"filesystem folds {label}, so two distinct keys become one "
                    f"file and the second write destroys the first (issue 7.1)"
                ),
            )
        )

    probe_backend.serialize(first, "first-value")
    probe_backend.serialize(second, "second-value")

    stored = probe_backend.keys()
    assert sorted(stored) == sorted([first, second]), (
        f"two distinct keys became {len(stored)}: {stored!r}"
    )
    assert probe_backend.deserialize(first) == "first-value", (
        f"writing {second!r} overwrote {first!r}"
    )
    assert probe_backend.deserialize(second) == "second-value"


#: Where each file-per-key backend keeps the entry for a key. Spelled out
#: rather than read back from the backend, so a spec that plants something at
#: an entry's name plants it where the backend will really look rather than
#: wherever the backend currently says it looks.
ENTRY_NAME = {
    PickleBackend: "{key}",
    JSONBackend: "{key}.json",
}

#: How to write a value the backend's own codec can read, used to fill the file
#: *outside* the store. Readable on purpose: filled with arbitrary bytes, a
#: backend that followed the link would fail to decode and the read spec would
#: pass for the wrong reason, hiding that it had opened a file it has no
#: business opening.
WRITE_READABLE = {
    PickleBackend: lambda path, value: path.write_bytes(pickle.dumps(value)),
    JSONBackend: lambda path, value: path.write_text(json.dumps(value)),
}

OUTSIDE_VALUE = "outside the store"

#: The two backends with an entry per key. HDF5 keeps its datasets inside one
#: file and SQLite keeps its keys in a column, so neither has a name in a
#: directory for anything to be planted at.
over_path_per_key = pytest.mark.parametrize(
    "backend_cls",
    [
        pytest.param(cls, id=cls.__name__)
        for cls in sorted(PATH_PER_KEY_BACKENDS, key=lambda c: c.__name__)
    ],
)

needs_links = pytest.mark.skipif(
    os.name != "posix", reason="links need privilege on Windows"
)

#: How each kind of planted link is made, and what each one stands for.
#:
#: A symlink is a name that *points* at the outside file, and declining to
#: follow it is the whole answer. A hard link is a second *name for the same
#: inode*: there is nothing to follow, the two names are equal, and nothing in
#: the inode says which was made first -- so ``lstat`` and ``O_NOFOLLOW``
#: together still let it through, and the rule has to be about how many names
#: the file has rather than about what kind of name this one is.
PLANTED_LINKS = {
    "hardlink": lambda link, target: os.link(target, link),
    "symlink": lambda link, target: link.symlink_to(target),
}


@pytest.fixture(params=sorted(PLANTED_LINKS), ids=sorted(PLANTED_LINKS))
def planted_link(request, backend_cls, storage_dir):
    """A store whose entry for ``"k"`` is a link to a file outside it.

    Planted, not written by the backend, which is the whole point: an entry's
    name can be taken by something the store never created, and what the store
    then does about it is what the specs below are for. A store directory is
    an ordinary directory on an ordinary filesystem, shared with whatever else
    the user or another process puts there.

    The target sits beside the store rather than deep outside it, because
    ``storage_dir`` is where the leak detector can see it and because one
    directory up is already outside: containment is not a matter of distance.
    """
    outsider = storage_dir / "outsider"
    WRITE_READABLE[backend_cls](outsider, OUTSIDE_VALUE)

    backend = backend_cls(str(storage_dir / "store"))
    entry = storage_dir / "store" / ENTRY_NAME[backend_cls].format(key="k")
    PLANTED_LINKS[request.param](entry, outsider)
    try:
        yield backend, entry, outsider
    finally:
        release_store(backend)
        if outsider.exists():
            outsider.unlink()


@needs_links
@over_path_per_key
def test_a_planted_link_is_not_an_entry(planted_link):
    """``keys``, ``count`` and ``has`` must all deny it, and agree while they do.

    One spec for the three because they are one question asked three ways, and
    the answers used to depend on which way you asked. Measured before the
    fix, for both kinds of link: ``keys()`` listed it and ``has`` said
    ``True`` -- agreeing, and both wrong. Measured on a planted *directory*,
    which needs no link at all: ``keys()`` listed it, ``count()`` counted it
    and ``has`` denied it, so the disagreement was there before any of this.
    """
    backend, _entry, _outsider = planted_link

    assert backend.keys() == [], (
        f"a planted link was listed as a key: {backend.keys()!r}"
    )
    assert backend.count() == 0, "a planted link was counted as an entry"
    assert backend.has("k") is False, "a planted link was reported present"


@needs_links
@over_path_per_key
def test_a_planted_link_is_not_read_through(planted_link):
    """Reading the key must not return the contents of the file outside.

    Measured before the fix, on both backends and both kinds of link:
    ``deserialize("k")`` returned ``'outside the store'`` -- the whole of a
    file beside the store, handed back as the value of a key.
    """
    backend, _entry, _outsider = planted_link

    with pytest.raises(KeyError):
        backend.deserialize("k")


@needs_links
@over_path_per_key
def test_a_planted_link_is_not_written_through(planted_link):
    """Writing the key must not touch the file outside the store.

    The destructive half, and measured before the fix on both backends and
    both kinds of link: the file beside the store came back holding the value
    that had been assigned to ``d["k"]``.

    Refusing is the answer rather than unlinking the planted name and writing
    a real entry in its place: the store did not put that name there, and
    removing somebody else's file to make room is a worse answer than saying
    the name is taken.
    """
    backend, entry, outsider = planted_link
    before = outsider.read_bytes()

    with pytest.raises(OSError):
        backend.serialize("k", "written by the store")

    assert outsider.read_bytes() == before, (
        "writing a key changed a file outside the store"
    )
    assert os.path.samefile(entry, outsider), (
        "the write replaced the planted link with an entry of its own"
    )


@needs_links
@over_path_per_key
def test_a_planted_link_is_not_removed_through(planted_link):
    """Deleting the key must leave both the planted name and what it names.

    Contained even before the fix -- ``os.remove`` takes the name it is given,
    not the file's other names -- so this is the key-agreement rule rather
    than a containment one: ``has`` reports no such key, and ``del_item`` acts
    on the key ``has`` reports. Removing it would be the store tidying away
    something it never created.
    """
    backend, entry, outsider = planted_link

    backend.del_item("k")

    assert os.path.lexists(entry), (
        "del_item removed a name the store did not create"
    )
    assert outsider.exists(), "del_item removed the file outside the store"


@needs_links
@over_path_per_key
def test_the_entry_rule_does_not_rest_on_o_nofollow(
    backend_cls, storage_dir, monkeypatch
):
    """The guard must hold where the platform has no ``O_NOFOLLOW``.

    Windows is the platform in question and this suite does not run there, so
    the flag is forced to the zero it would be rather than the branch going
    unexercised. It was unexercised once: the code claimed ``_is_contained_entry``
    was the fallback and never called it, and measured with the flag at zero,
    a planted symlink was read through and truncated on both backends while
    ``keys`` and ``has`` correctly denied it.

    What holds without the flag is that the open now consults the entry rule
    first, which it never did; the ``fstat`` after the open covers the window
    between the two and is pinned separately. So this spec is about the check
    before the open rather than about Windows.
    """
    monkeypatch.setattr(disk_backend, "_O_NOFOLLOW", 0)

    outsider = storage_dir / "outsider"
    WRITE_READABLE[backend_cls](outsider, OUTSIDE_VALUE)
    backend = backend_cls(str(storage_dir / "store"))
    entry = storage_dir / "store" / ENTRY_NAME[backend_cls].format(key="k")
    entry.symlink_to(outsider)
    before = outsider.read_bytes()

    try:
        with pytest.raises(KeyError):
            backend.deserialize("k")
        with pytest.raises(OSError):
            backend.serialize("k", "written by the store")
        assert outsider.read_bytes() == before, (
            "without O_NOFOLLOW the store wrote through a planted symlink"
        )
    finally:
        release_store(backend)
        if outsider.exists():
            outsider.unlink()


@needs_links
@over_path_per_key
def test_a_link_put_there_after_the_check_is_still_refused(
    backend_cls, storage_dir, monkeypatch
):
    """The rule is asked of the open file too, not only of the path.

    Vetting a path and opening it are two syscalls, and the name can change in
    between. A hard link put there in that window passes the first ask -- the
    entry was genuinely the store's when ``lstat`` looked -- and only the
    ``fstat`` on the descriptor still sees that the file now open has a second
    name. Without that second ask the write truncates the file outside.

    Deterministic rather than raced: the swap is done from inside the vetting
    call, which answers about the real entry exactly as it would have and
    replaces it before returning. ``armed`` is emptied as the window is used,
    so the spec fails rather than passes quietly if it never reaches it.
    """
    outsider = storage_dir / "outsider"
    WRITE_READABLE[backend_cls](outsider, OUTSIDE_VALUE)
    backend = backend_cls(str(storage_dir / "store"))
    entry = storage_dir / "store" / ENTRY_NAME[backend_cls].format(key="k")
    entry_path = os.path.abspath(entry)
    before = outsider.read_bytes()

    armed = []
    real_lstat = disk_backend._lstat

    def lstat_then_swap(path):
        info = real_lstat(path)
        if armed and os.path.abspath(path) == entry_path:
            armed.pop()
            os.remove(path)
            os.link(outsider, path)
        return info

    def plant_a_real_entry():
        if os.path.lexists(entry):
            os.remove(entry)
        WRITE_READABLE[backend_cls](entry, "the store's own value")
        armed.append(True)

    monkeypatch.setattr(disk_backend, "_lstat", lstat_then_swap)
    try:
        plant_a_real_entry()
        with pytest.raises(KeyError):
            backend.deserialize("k")

        plant_a_real_entry()
        with pytest.raises(OSError):
            backend.serialize("k", "written by the store")

        assert not armed, "the spec never reached the window it is about"
        assert outsider.read_bytes() == before, (
            "a link put there after the check was written through"
        )
    finally:
        monkeypatch.undo()
        release_store(backend)
        if outsider.exists():
            outsider.unlink()


#: What a planted file's payload calls, so the spec below can see that it was
#: called. A module-level function because that is what ``pickle`` can name by
#: reference, and one that does nothing because the point is only that the
#: file chose it.
_PAYLOAD_MARKER = "a callable the file named"


def _named_by_a_planted_payload():
    return _PAYLOAD_MARKER


class _PlantedPayload:
    """Pickles as "call that function", rather than as any value at all."""

    def __reduce__(self):
        return (_named_by_a_planted_payload, ())


@over_path_per_key
def test_the_store_directory_is_trusted(backend_cls, storage_dir):
    """A plain file someone else put in the store **is** an entry, by design.

    The boundary, written down where it can be seen rather than left to be
    discovered. The containment rules decide whether an operation on a key
    stays inside the store's directory; they cannot decide who wrote what is
    in it, because nothing in a file records that. A plain file has one name
    and reaches nowhere, so it passes every test there is to apply, and the
    store treats it as the entry it looks like.

    Nor would a provenance check help if one existed: anyone able to add a
    file to the directory can equally rewrite an entry the store did create.
    The answer is the location, not the check -- see :class:`DiskBackend` and
    the Readme, which say to give a store somewhere as trustworthy as the
    process reading it.

    Asserted rather than merely described so that tightening it is deliberate:
    a backend that starts refusing planted files fails here, and whoever makes
    that change updates this spec and the documented boundary together.
    """
    backend = backend_cls(str(storage_dir / "store"))
    entry = storage_dir / "store" / ENTRY_NAME[backend_cls].format(key="k")
    try:
        WRITE_READABLE[backend_cls](entry, "planted by someone else")

        assert backend.keys() == ["k"]
        assert backend.count() == 1
        assert backend.has("k") is True
        assert backend.deserialize("k") == "planted by someone else"

        backend.serialize("k", "the store's value")
        assert backend.deserialize("k") == "the store's value", (
            "writing the key did not replace the planted file"
        )
    finally:
        release_store(backend)


def test_a_planted_pickle_entry_runs_what_the_file_says(storage_dir):
    """Reading a planted ``PickleBackend`` entry calls what the file names.

    ``pickle``'s own property, with this library's name on it: ``deserialize``
    unpickles, and unpickling runs whatever the data says to run. Pinned on
    the backend rather than taken on trust from ``pickle``'s documentation,
    because it is the consequence that makes the trust boundary above matter
    rather than merely untidy -- and because the day a restricted unpickler
    arrives, this is the spec that says so.

    The payload names a function in this file that returns a string and does
    nothing else. What it proves is that the *file* chose which callable ran.
    """
    backend = PickleBackend(str(storage_dir / "store"))
    entry = storage_dir / "store" / "k"
    try:
        entry.write_bytes(pickle.dumps(_PlantedPayload()))

        assert backend.deserialize("k") == _PAYLOAD_MARKER, (
            "the payload named by the planted file was not the thing that ran"
        )
    finally:
        release_store(backend)


@over_path_per_key
def test_an_escaping_key_is_lost_as_well_as_misplaced(backend_cls, probe_backend):
    """A key that writes outside the store cannot be read back either.

    The other half of the known gap, and the half nothing stated. The
    containment specs above say the file lands outside; this says what happens
    to the *value*. ``serialize`` joins the key on unsanitised while ``has``,
    ``deserialize`` and ``del_item`` all go through ``_entry_path``, which
    refuses it -- so the write succeeds, somewhere else, and every way back to
    it answers "no such key". Measured: the file appears beside the store,
    ``keys()`` stays empty and ``has`` says ``False`` about the key just
    written.

    Asserted so the Readme's "unreachable as well as misplaced" is a fact
    about the code rather than a claim about it. It goes when issue 7.1 lands,
    together with that bullet and the strict markers above: once the key is
    encoded into a safe name it will round-trip like any other, and this spec
    will be describing something that no longer happens.
    """
    assert backend_cls in TRAVERSAL_ESCAPES, (
        "this spec describes the escaping backends; the table no longer says "
        "this one escapes"
    )
    key = KEY_PROBES["traversal"]

    probe_backend.serialize(key, "v")

    assert probe_backend.keys() == [], (
        f"the escaping write was listed after all: {probe_backend.keys()!r}"
    )
    assert probe_backend.has(key) is False
    with pytest.raises(KeyError):
        probe_backend.deserialize(key)
