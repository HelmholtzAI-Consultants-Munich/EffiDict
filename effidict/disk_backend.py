from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Iterator
import sqlite3
import errno
import json
import os
import pickle
import shutil
import stat
import tempfile
import threading
import urllib.parse
import ast


def _no_store_at(path) -> str:
    return (
        f"no store at {path!r}; use create() to make one or "
        f"open_or_create() to accept either"
    )


def _exists(path) -> bool:
    """Whether anything is at ``path``, with "cannot tell" kept distinct.

    ``os.path.exists`` and ``os.path.isdir`` answer False for a path they were
    not allowed to inspect, which makes an intact store under an unsearchable
    parent directory indistinguishable from no store at all -- and the
    difference is the whole point of the refusals these predicates drive.
    Only ``FileNotFoundError`` is absence; every other failure is left to reach
    the caller as itself.

    ``lstat``, because a symlink pointing at nothing is still something at the
    path: ``stat`` follows it and reports the missing target, so a dangling
    link read as an empty path while every call that tries to use it fails
    with the path already taken.
    """
    return _lstat(path) is not None


def _is_directory(path) -> bool:
    """``os.path.isdir`` with the same distinction. See :func:`_exists`.

    Follows symlinks, unlike :func:`_exists`: a link to a real store directory
    names that store and must open as one.
    """
    info = _stat(path)
    return info is not None and stat.S_ISDIR(info.st_mode)


def _names_one_entry(key) -> bool:
    """Whether ``key`` could name a single entry directly inside a store.

    Three of the four backends derive a storage *location* from the key, and
    for those a key is only a key if ``keys()`` could report it: one entry,
    directly in the store, named by the key itself. Anything carrying a
    separator, or one of the directory names, points elsewhere -- and
    ``os.path.join(store, "../outsider")`` points outside the store
    altogether, at a file the store has nothing to do with.

    Answering about such a path is not merely untidy. ``Store.delete`` refuses
    a key the store does not have, so a probe that said yes about an outside
    file made ``del d["../outsider"]`` remove it. Before membership became a
    point lookup the key listing could never name one, and this keeps that
    true.

    Not used by :class:`SqliteBackend`, which stores the key as data in a
    column: ``"a/b"`` is an ordinary key there, ``keys()`` reports it, and
    refusing it here would be the same mistake in the other direction.

    Structure only. Whether a name is *usable* -- short enough, free of NUL,
    encodable at all -- is not knowable here without duplicating limits the
    filesystem owns, and :func:`_absent_if_unnameable` reads those from the
    refusal instead. A NUL check belongs in that pair, not both: with the
    backstop in place an explicit one changes no answer on any backend,
    measured rather than assumed.

    Rejecting these keys outright, with an error that says why, is issue 7.1.
    """
    return (
        isinstance(key, str)
        and key not in ("", os.curdir, os.pardir)
        and os.path.basename(key) == key
    )


def _names_one_hdf5_dataset(key) -> bool:
    """Whether ``key`` could name a single dataset directly in the file's root.

    HDF5 is not a filesystem, and only some of the filesystem's special names
    mean anything inside one. ``"/"`` separates groups, so ``"a/b"`` reaches a
    member of group ``"a"`` while ``keys()`` -- root members only -- reports
    ``"a"``; ``"."`` and ``"/"`` name the root group itself, which ``in``
    answers ``True`` for and ``keys()`` never lists. All of those have to go,
    for the same reason every rule here exists: ``has`` answers what ``keys``
    reports.

    ``".."`` is none of them. Measured, it is an ordinary dataset name -- it
    can be created, ``keys()`` lists it, and ``in`` finds it -- so the
    filesystem's rule, which reads it as the parent directory, made ``has``
    deny a key the store really held. ``keys()`` listed it while ``has`` said
    no, which left ``del d[".."]`` raising ``KeyError`` on a disk-only key and
    ``len()`` counting a dual-resident one twice.

    The NUL is here rather than left to :func:`_absent_if_unnameable`, which
    is where the other three backends' belongs. That backstop reads a refusal,
    and h5py does not refuse: it truncates, both the name it stores and the
    probe it is asked about. A key of ``"a"``, a NUL and ``"b"`` leaves a
    dataset called ``"a"`` that ``keys()`` reports as ``"a"``, and asking for
    that same key then finds it -- the disagreement again, arrived at by
    silence instead of by a rule. ``os.stat`` raises ``ValueError`` on a NUL, which is why the
    note on :func:`_names_one_entry` could measure an explicit check as
    changing no answer there; nothing measured it here.

    Separate from :func:`_names_one_entry` rather than a flag on it: the two
    answer to different stores, and the one thing they must not do is drift
    into a single rule that is right for neither.
    """
    return (
        isinstance(key, str)
        and key not in ("", os.curdir)
        and "/" not in key
        and "\x00" not in key
    )


def _absent_if_unnameable(probe, without_the_key):
    """Run ``probe``, reading "this backend cannot name that key" as absence.

    ``has`` must answer what ``keys`` reports, and a key the backend cannot
    express cannot have been stored, so it cannot be in the listing: the answer
    is no. Before membership became a point lookup the comparison happened in
    Python and such keys answered ``False`` without the backend ever being
    asked; this keeps that true.

    Each layer refuses differently, which is why this reads exceptions rather
    than testing the key. A name past the filesystem's length limit is
    ``ENAMETOOLONG`` from ``stat`` -- and the limit is the filesystem's to
    know, not ours. A lone surrogate is a ``UnicodeEncodeError``, from
    ``stat``, from h5py and from the SQLite driver alike; it is a
    ``ValueError`` subclass, which is also what an embedded NUL raises. A key
    of a type the driver cannot bind at all is ``sqlite3.ProgrammingError``,
    and an integer outside SQLite's signed 64-bit range is ``OverflowError``
    -- a separate class for the same answer, because the driver reaches the
    binding and then cannot express the value, rather than refusing the type.

    None of those classes is raised only about keys, which is what
    ``without_the_key`` is for: h5py raises the same ``ValueError`` for a file
    that has been closed, and sqlite3 the same ``ProgrammingError`` for a
    closed connection or a cursor reached from another thread. Nothing in the
    message separates the two cases that the library is not free to reword, so
    ask the store something with no key in it instead. If it answers, the key
    was the problem. If it cannot, the question was never settled, and
    reporting that as absence is the defect issue 2.1's fifth finding removed
    -- so the refusal propagates, for the same reason ``PermissionError`` and
    every other ``OSError`` propagates here.
    """
    try:
        return probe()
    except (ValueError, OverflowError, sqlite3.ProgrammingError):
        if _still_answers(without_the_key):
            return False
        raise
    except OSError as exc:
        if exc.errno == errno.ENAMETOOLONG:
            return False
        raise


def _still_answers(question) -> bool:
    """Whether the store answered ``question``, which names no key.

    A predicate rather than a list of exception classes on purpose: what a
    store raises once it is unusable is the library's to decide and to change,
    and the only thing being asked here is whether it answered at all.
    """
    try:
        question()
    except Exception:  # noqa: BLE001 - any refusal means it did not answer
        return False
    return True


def _is_regular_file(path) -> bool:
    """Whether ``path`` is a plain file -- the only thing a single-file store
    can be. A directory, a dangling symlink, a fifo or a socket occupies the
    path without being a store that was ever written there.

    Follows a symlink, deliberately, and is asked only about a **store** path:
    a link to a real HDF5 file names that file, and opening it is what the
    caller asked for. The per-key question is :func:`_is_contained_entry`, which
    does not follow, because there the answer has to be about the entry rather
    than about whatever it points at.
    """
    info = _stat(path)
    return info is not None and stat.S_ISREG(info.st_mode)


def _is_contained_entry(path) -> bool:
    """Whether the name at ``path`` leads only to what is at it.

    A plain file at that exact path. Not a directory, not a fifo, and -- the
    one that is easy to miss -- not a symlink, whatever it points at. Each of
    those is a name through which an operation on a key would reach somewhere
    else: a second door behind the first.

    **It does not ask where ``path`` is.** It is handed a path and answers
    about the last component of it; nothing here compares the path against
    the store's directory, and nothing here would notice if it were already
    outside. That is not an oversight on the read side, where ``_entry_path``
    has refused such a key before this is reached -- but it is the live hole
    on the write side, which still joins the key on unsanitised. The two
    ``serialize`` methods say so, and two strict ``xfail`` specs hold it.

    **It does not establish that the store wrote the file** either, and it
    cannot: nothing in an inode records who made it, and a plain file somebody
    else put in the directory is indistinguishable from one this store
    created. :class:`DiskBackend` says what follows from that about the
    directory itself.

    Measured before this existed: a symlink planted in a Pickle or JSON store
    and pointing at a file a directory above it was reported present by
    ``has``, read through by ``deserialize`` -- which returned the outside
    file's contents as the key's value -- and **overwritten by**
    ``serialize``. The tests' own containment oracle already said so:
    ``_is_inside`` requires a path to be within the store both lexically and
    after resolution, "Lexical alone would skip a symlink *inside* the store
    that points out of it".

    ``lstat``, which is the whole difference from :func:`_is_regular_file`:
    ``stat`` follows the link and answers about the target, so a link to any
    regular file anywhere read as an entry of this store.

    One rule for every per-key operation, which is what was missing. ``keys``
    and ``count`` took every member of the directory, ``has`` took anything
    ``stat`` called a regular file, and ``deserialize``, ``serialize`` and
    ``del_item`` opened or removed the path without asking at all -- so what
    counted as an entry depended on which call you made. A planted
    *directory* already showed it: ``keys()`` listed it while ``has`` denied
    it, measured, before any symlink was involved.
    """
    info = _lstat(path)
    return info is not None and _is_sole_name(info)


def _is_sole_name(info) -> bool:
    """Whether ``info`` describes a plain file its path is the only name for.

    ``S_ISREG`` on an ``lstat`` rules out a directory, a fifo and a symlink.
    ``st_nlink == 1`` rules out the one that wears no disguise at all: a
    **hard link** to a file outside the store is an ordinary regular inode,
    and no amount of not-following tells it from an entry. Measured before
    this check existed, on both file-per-key backends -- a hard link planted
    at a key's name was listed by ``keys``, reported present by ``has``, read
    by ``deserialize``, and **truncated and rewritten by** ``serialize``, with
    the file outside the store left holding the value that was assigned.

    An entry this store wrote has exactly one name, so one is what is asked
    for. That is a containment test, not a provenance one: it says the file
    has no *other* name through which a write here would be felt elsewhere,
    and says nothing about who created it. The converse -- somebody
    hard-linking *to* a real entry from outside -- makes the store refuse an
    entry that is genuinely its own, and that is the right way round: nothing
    in the inode says which side made the link, and whoever holds the other
    name can write through it whatever this store decides.

    Taken from a stat already in hand rather than from a path, so the open
    path can ask it of a descriptor: see :func:`_open_contained_entry`.
    """
    return stat.S_ISREG(info.st_mode) and info.st_nlink == 1


def _is_contained_dir_entry(entry) -> bool:
    """:func:`_is_contained_entry` asked of a ``DirEntry`` from a listing.

    The same two facts from the entry's own ``lstat``, so ``keys`` and
    ``count`` report what ``has`` reports. That costs an ``lstat`` per entry,
    where the symlink half alone could have come from the directory read:
    ``st_nlink`` is not a thing a directory entry carries, and a listing that
    answered a different question from the probe is what issue 2.2 was about.

    A vanished entry is not one. ``scandir`` lists a name and the stat follows
    it, and anything can happen in between -- including this store's own
    ``del_item`` on another thread.
    """
    try:
        return _is_sole_name(entry.stat(follow_symlinks=False))
    except OSError:
        return False


#: ``O_NOFOLLOW`` where the platform has it, and nothing where it does not.
#: It is no longer what makes the open safe, and the previous version of this
#: note claiming :func:`_is_contained_entry` was "the whole of the guard" on Windows
#: was simply wrong: :func:`_open_contained_entry` never called it, so with the flag
#: at zero a planted symlink was still read and still truncated -- measured,
#: with the flag forced to zero, on both backends. It calls it now, before the
#: open, which is what holds with or without the flag.
#:
#: Kept all the same, and measured to change no answer any spec can see: it is
#: the one thing here that stops the open from touching the target at all,
#: where the checks either side of it can only decide what to do once it has.
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)

#: The access each mode :func:`_open_contained_entry` is asked for, and nothing
#: else: ``O_CREAT``, ``O_EXCL`` and ``O_TRUNC`` are decided there, because
#: when they are applied is the whole of the ordering that makes the check
#: worth anything.
_ENTRY_FLAGS = {
    "r": os.O_RDONLY,
    "rb": os.O_RDONLY,
    "w": os.O_WRONLY,
    "wb": os.O_WRONLY,
}

_WRITE_MODES = ("w", "wb")


def _open_contained_entry(path, mode):
    """``open``, for a name that reaches nowhere outside the store.

    Three things can be at an entry's name without being an entry: a symlink,
    a hard link to a file elsewhere, and anything that is not a plain file.
    Two of the three reach outside the store, and the one flag that is
    usually reached for covers only the first of them.

    A plain file somebody else put there is not among them and is opened like
    any entry; :class:`DiskBackend` says why that is the boundary rather than
    an oversight.

    The rule is asked twice, of two different things. ``lstat`` vets the path
    before the open, which is what answers a link that is simply *there* --
    the planted case, and the one the specs are written against. ``fstat`` on
    the descriptor asks it again of the file the open actually returned, which
    is the only one of the two that cannot be fooled by the name changing
    under it: vetting a path and opening it are two syscalls, and a hard link
    put there in between passes the first and is caught by the second.

    Creating is kept apart from replacing. ``O_EXCL`` is what establishes that
    a new entry is this store's -- it succeeds only if the name was free, so
    there is nothing to verify. A replace opens **without** ``O_TRUNC`` and
    truncates after the check has passed; truncating as part of the open would
    have emptied the outside file this is meant to refuse before anything
    looked at it.

    What is deliberately *not* compared is the inode the open landed on
    against the one ``lstat`` saw. It would close one more case -- a symlink
    swapped in during the window, on a platform with no ``O_NOFOLLOW`` -- at
    the price of refusing an entry some other writer replaced atomically in
    the same window, which is an ordinary thing to do to a file and not an
    escape at all. The narrower check is the one kept, and the residual is
    said rather than hidden.

    Refusal is reported as the name being taken by something the store did not
    write. The read side turns that into ``KeyError``, since from a caller's
    side there is no entry there; the write side lets it through, because
    refusing is the point and unlinking someone else's file to make room would
    be a worse answer than saying so.

    One race is left and is not worth code: an entry deleted between a create
    that found the name taken and the ``lstat`` that follows gives the caller
    ``FileNotFoundError`` from a write. Nothing escapes through it.
    """
    flags = _ENTRY_FLAGS[mode] | _O_NOFOLLOW
    writing = mode in _WRITE_MODES
    if writing:
        try:
            return os.fdopen(
                os.open(path, flags | os.O_CREAT | os.O_EXCL, 0o666), mode
            )
        except FileExistsError:
            pass

    expected = _lstat(path)
    if expected is None:
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path)
    if not _is_sole_name(expected):
        raise FileExistsError(_obstructed_entry_at(path))

    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno != errno.ELOOP:
            raise
        raise FileExistsError(_obstructed_entry_at(path)) from exc

    try:
        if not _is_sole_name(os.fstat(fd)):
            raise FileExistsError(_obstructed_entry_at(path))
        if writing:
            os.ftruncate(fd, 0)
    except BaseException:
        os.close(fd)
        raise
    return os.fdopen(fd, mode)


def _stat(path):
    try:
        return os.stat(path)
    except FileNotFoundError:
        # The only answer that means "nothing is here". ``NotADirectoryError``
        # from a file partway along the path is left to propagate too: nothing
        # can be at that path, but saying so is more use than "no store".
        return None


def _lstat(path):
    """:func:`_stat` for the path itself, without following a final symlink."""
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None


def _obstructed_at(path) -> str:
    return (
        f"{path!r} exists but is not a store; move it aside or choose "
        f"another path"
    )


def _obstructed_entry_at(path) -> str:
    return (
        f"{path!r} cannot be an entry of this store: the name is taken by "
        f"something that reaches outside it"
    )


def _store_already_at(path) -> str:
    return (
        f"a store already exists at {path!r}; use open() to read it or "
        f"open_or_create() to accept either"
    )

try:
    import h5py
except Exception:
    h5py = None

class DiskBackend(ABC):
    """Base contract for the persistent tier.

    Note the ``ABC`` base. Before issue 0.1 this class carried
    ``@abstractmethod`` decorators without ``ABCMeta``, which makes them inert:
    the base could be instantiated and an incomplete subclass was never
    checked. Activating it is deliberate and is pinned by
    ``test_abstract_bases_cannot_be_instantiated``, but it is a real
    behaviour change -- an out-of-tree subclass that omits ``serialize``,
    ``deserialize``, ``del_item``, ``keys`` or ``destroy`` used to construct and
    will now raise ``TypeError`` at instantiation. The four shipped backends are
    unaffected, which ``test_concrete_backends_remain_instantiable`` pins.

    Issue 2.2 added ``has`` and ``count`` to that required set. Both had
    concrete defaults written as a key listing, which every backend here now
    overrides with a point lookup; leaving the defaults in place would have let
    a backend added later inherit the O(N) membership that issue removed,
    without anything saying so.

    Phase 0 carries three further user-visible changes, listed here so the set
    is in one place:

    * ``ReplacementStrategy`` became an ABC for the same reason. Issue 1.2 then
      removed it and the seven ``*Replacement`` classes outright, so an
      out-of-tree subclass of any of them no longer imports; ``EvictionPolicy``
      and the ``*Policy`` classes replace them.
    * ``Hdf5Backend`` no longer requires ``numpy``. It never used it, and h5py
      depends on numpy anyway, so the gate could not fire; the ``ImportError``
      text changed with it.
    * ``EffiDict`` grew ``get``, ``setdefault``, ``popitem``, ``update``,
      ``clone``, ``flush``, ``iter_keys``, ``destroy``, ``fromkeys``,
      ``__reversed__`` and ``__or__`` as stubs that raise
      ``NotImplementedError``. They are declared ahead of issue 6.1 so the specs
      fail on the documented reason rather than ``AttributeError``, but the
      declaration is itself observable: ``hasattr(d, "get")`` flipped from False
      to True, so a duck-typing caller now takes the branch and gets
      ``NotImplementedError``. ``reversed(d)`` likewise used to return a
      ``reversed`` object that failed later on iteration, and now raises
      immediately.

    **The storage location is trusted, and has to be.** The containment rules
    on the file-per-key backends decide whether an operation on a key stays
    inside the store's directory; they do not, and cannot, decide who wrote
    what is in it. A plain file somebody else puts there is a plain file:
    measured, it is listed by ``keys``, reported by ``has``, returned by
    ``deserialize`` as that key's value, and replaced by ``serialize``. No
    check on an inode can separate it from an entry, because an inode records
    no such thing -- and anyone who can add a file there can equally rewrite
    one the store did create, which no provenance test would catch either.

    For :class:`PickleBackend` that is the ordinary ``pickle`` warning with
    this library's name on it: ``deserialize`` unpickles, unpickling runs
    whatever the data says to run, and measured, a planted file whose
    ``__reduce__`` names a callable had that callable called on the next read
    of the key. Give a store a location only as trustworthy as the process
    reading it -- not a world-writable directory, not a shared scratch path --
    or use :class:`JSONBackend` or :class:`SqliteBackend`, whose decoders
    construct no objects of the caller's choosing.

    Real ownership would be a mechanism rather than a check: a manifest the
    store keeps, or a directory only it can write. Neither is here, so the
    boundary is stated instead of implied, and asserted rather than only
    stated -- ``test_the_store_directory_is_trusted`` and
    ``test_a_planted_pickle_entry_runs_what_the_file_says`` both fail if it
    moves, so tightening it is a deliberate act rather than a silent one.
    """

    #: Whether this backend's storage is a directory holding many files or a
    #: single file. Only :meth:`temporary` needs to know, to pick between
    #: ``mkdtemp`` and ``mkstemp``.
    _STORAGE_IS_DIRECTORY = True

    def __init__(self, storage_path, mode: str = "a"):
        """Open the store at exactly ``storage_path``.

        The path is used as given. It used to have
        ``f"{int(time.time())}_{id(self)}"`` appended, which meant the same
        argument named a different location on every construction -- so nothing
        written could ever be found again, and "persistent" was not true of this
        library in any useful sense. ``id()`` made it worse than merely useless:
        it is only unique among *live* objects and is recycled after collection,
        so a store built after an earlier one was freed could land on the
        abandoned store's path and read its values back as its own.

        ``mode`` is the whole of the create/open distinction, and every
        backend honours it: ``"w-"`` creates and refuses an occupied path,
        ``"r+"`` opens and refuses a missing one, ``"a"`` accepts either.
        :meth:`create`, :meth:`open` and :meth:`open_or_create` do nothing but
        pick one -- they must not check the path first, because a check and
        the operation that follows it can disagree, and the operation wins. A
        subclass that ignores ``mode`` silently loses both refusals.

        Issue 2.3 added ``"r"``: it opens like ``"r+"``, refusing a missing
        store, and refuses every write. It exists for the store a worker
        process receives, and :meth:`__getstate__` is the only thing that
        selects it.

        Anything outside :attr:`_MODES` is refused here, which is the one
        place all four backends pass through. Three of them used to read an
        unknown mode as ``"a"`` -- measured, ``PickleBackend``, ``JSONBackend``
        and ``SqliteBackend`` each built a store and wrote to it for ``"ro"``,
        ``"rw"``, ``"r "``, ``""`` and ``"garbage"`` alike, so a caller who
        misspelled read-only was handed a writable store that created the path
        as well. ``_refuse_write`` asks for ``"r"`` exactly, and a mode that is
        nearly ``"r"`` is not ``"r"``. HDF5 refused most of those already, but
        by h5py's vocabulary rather than this one -- it took ``"x"``, which
        means nothing here -- so the four did not even agree on what a mode is.
        """
        if mode not in self._MODES:
            raise ValueError(
                f"{mode!r} is not a storage mode: use 'w-' to create, 'r+' to "
                f"open, 'a' for either, or 'r' to open read-only"
            )
        self.storage_path = storage_path
        self.mode = mode

    #: The mode an unpickled backend reopens in. Not a parameter: the
    #: concurrency model has one writing process and read-only workers, and
    #: nothing has asked to vary it.
    _REOPEN_MODE = "r"

    #: The mode :meth:`temporary` builds with, named rather than spelled in
    #: place so that the one list of modes says who each of them is for.
    #:
    #: Not one of the four, and not a mode to reach for: what it means is "the
    #: path is there and holds no store", which is true of what ``tempfile``
    #: just made and of almost nothing else. ``"w-"`` would refuse the path as
    #: occupied and ``"a"`` would hand HDF5 an empty file to read as a store,
    #: which it will not. It is in :attr:`_MODES` because the check is one
    #: list: a second list of modes that are allowed but undocumented is how
    #: the two drift apart.
    _TEMPORARY_MODE = "w"

    #: Every mode a backend will accept. The create/open distinction is the
    #: whole of what a mode carries, so a mode that is not one of these does
    #: not carry it, and guessing which was meant is how ``"ro"`` became a
    #: writable store.
    _MODES = ("w-", "r+", "r", "a", _TEMPORARY_MODE)

    #: Whether ``close()`` has been called on this instance. A class attribute
    #: so every instance has one without ``__init__`` remembering to set it,
    #: and so a backend that has not been closed costs nothing to carry. Only
    #: the two backends holding a handle consult it: the file-per-key pair open
    #: and close a file per operation and have nothing to end.
    _closed = False

    def __getstate__(self):
        """Pickle where the store is, not the handle on it.

        A live ``sqlite3.Connection`` or ``h5py.File`` cannot be pickled at
        all, which is what kept those two backends out of a worker process
        entirely -- joblib failed at dispatch with ``cannot pickle
        'sqlite3.Connection' object`` before any work started. Sending the path
        instead means the child opens a handle of its own, which is also the
        only arrangement that could be correct: a descriptor shared across a
        fork carries one file offset and one set of locks between two
        processes that each think they own it.

        Read-only whatever this object was opened as. The parent holds a cache
        of keys that are not on disk yet, so a child that wrote would be
        writing underneath an owner that does not know it happened.

        Closed, though, is carried rather than normalised. The mode is this
        object's relationship to the store and does not survive the trip;
        having been closed is a thing the caller did to the store, and a round
        trip is not an undo. Without it ``close()`` then a read refused while
        ``close()``, pickle, read answered -- the same two calls either side of
        a copy, disagreeing.

        This is also where *this* object lets go of its handle, which is the
        one thing here with an effect on the original. Pickling a store is the
        moment it stops being private, and for HDF5 that moment is the whole
        problem: its lock refuses a reader while any writer holds the file,
        whether or not that writer has anything left to do. A parent that had
        written everything, flushed, and was merely holding the handle still
        refused every worker -- measured, 300 reads out of 300 -- so the
        arrangement this backend documents as the supported one was the
        arrangement it could not do. :meth:`_release_handle` is not a close:
        ``_closed`` stays as it was, and the next use reopens through the lazy
        property, so the parent keeps reading and writing through a handle it
        takes back when it needs one.
        """
        self._release_handle()
        return {
            "storage_path": self.storage_path,
            "mode": self._REOPEN_MODE,
            "_closed": self._closed,
        }

    def __setstate__(self, state):
        """Take the path and the mode, and open nothing.

        Lazily because unpickling is not where reading happens. joblib
        unpickles in whichever process it pleases and may do it more than once
        per task; opening here would put back the live handle
        :meth:`__getstate__` just removed, one step later and in a process that
        may never use it.
        """
        self.__dict__.update(state)

    def _release_handle(self) -> None:
        """Let go of any live handle, without ending the store.

        A no-op for three of the four backends and for a good reason each
        time: the file-per-key pair open and close a file per operation and
        hold nothing between them, and SQLite's readers are not blocked by a
        writer at all -- WAL is what that setting bought. Only HDF5 overrides
        it.

        Distinct from :meth:`close`, which is a caller saying the store is
        over and is remembered as ``_closed``. This says only that the handle
        is not needed at this instant, which is why the lazy reopen on
        :attr:`Hdf5Backend.file` is free to take another one.
        """

    def _refuse_write(self) -> None:
        """Raise if this store was opened read-only.

        The two file-per-key backends are why this is a check and not a thing
        left to the layer underneath: their writes are ``open`` and
        ``os.remove`` on an ordinary directory, which the process is perfectly
        entitled to do, so nothing below would refuse and the write would land
        in a store the parent believes it owns. SQLite and HDF5 do refuse on
        their own, each in its own words and at its own moment; going through
        here first makes all four say the same thing to a caller whose only
        clue is that the store arrived from somewhere else.
        """
        if self.mode == "r":
            raise PermissionError(
                f"{self.storage_path!r} is open read-only: a store reached "
                "through a worker may be read, not written"
            )

    def _refuse_destroy(self) -> None:
        """Raise if this store was opened read-only. Destroying is not a write.

        Separate from :meth:`_refuse_write`, which is about the *contents*:
        every write that one refuses leaves the store standing, and a caller
        told "may be read, not written" about a call that would have deleted
        the whole thing has been told the smaller half of what did not happen.

        A read-only instance is exactly the one that must not do this. ``"r"``
        is what :meth:`__getstate__` selects, so it marks the copy a worker
        process received -- a copy whose ``__del__`` runs when its task ends,
        on a path the parent still owns and is still writing to. Every
        backend's ``destroy`` is an ``unlink`` or an ``rmtree`` on an ordinary
        path, which the process is perfectly entitled to do, so nothing
        underneath would have stopped it: the mode was the only thing that
        knew the store belonged to somebody else, and it was consulted on
        writes alone.

        This does not settle ownership. A ``copy.copy`` made in the owning
        process carries mode ``"a"`` and is refused by nothing here, and
        ``Store.owns_storage`` in issue 3.1 is the mechanism that covers it.
        What this settles is the narrower thing the mode already claimed.
        """
        if self.mode == "r":
            raise PermissionError(
                f"{self.storage_path!r} is open read-only: a store reached "
                "through a worker may be read, not destroyed"
            )

    def _refuse_if_the_store_is_gone(self) -> None:
        """Raise rather than let a missing *store* read as a missing key.

        The other half of :meth:`_open_directory`, for the same two backends
        and for the opposite moment. They hold no handle, so nothing between
        construction and a read notices that the directory has gone -- and
        both of the calls that would notice fail silently: ``open`` on a key
        inside it raises ``FileNotFoundError``, exactly as a missing key does,
        and ``os.path.isfile`` answers ``False``, exactly as a missing key
        does. A store deleted under a reader therefore reported every key
        absent while ``keys()`` and ``count()`` refused, which is the
        disagreement issue 2.2 exists to prevent.

        Reached only once a key has already been found missing, so a hit pays
        nothing for it. SQLite and HDF5 need no equivalent: their lazy open is
        the moment, and it already refuses.
        """
        if not _is_directory(self.storage_path):
            raise FileNotFoundError(_no_store_at(self.storage_path))

    def _open_directory(self, mode: str) -> None:
        """Make or open the storage directory, honouring ``mode``.

        Shared by the two file-per-key backends. The mode is enforced by the
        call that makes the directory rather than by a check before it.
        ``makedirs`` without ``exist_ok`` either creates the directory or
        raises, with nothing in between, so two callers racing to ``create``
        the same path cannot both believe they won.

        ``r`` opens by the same rule as ``r+`` -- there is nothing else to do
        to a directory, and the refusal of writes lives in the write methods,
        where the two backends sharing this have no handle to hold it.

        ``r+`` not creating is the half that matters even with no race at all:
        a check followed by an unconditional ``makedirs`` produces exactly the
        empty store ``open`` exists to refuse, and reports it as a successful
        reopen.

        The last branch is ``"a"`` and :attr:`_TEMPORARY_MODE`, and only those
        two, because :meth:`__init__` has already refused everything else. It
        used to be reached by any string at all, which is how ``"ro"`` made a
        store and wrote to it.
        """
        if mode == "w-":
            try:
                os.makedirs(self.storage_path)
            except FileExistsError as exc:
                # ``makedirs`` refuses an occupied path without saying what is
                # occupying it, and a store here is a directory. Anything else
                # is an obstruction, not a store to be preserved.
                if not _is_directory(self.storage_path):
                    raise NotADirectoryError(
                        _obstructed_at(self.storage_path)
                    ) from exc
                raise FileExistsError(_store_already_at(self.storage_path)) from exc
        elif mode in ("r+", "r"):
            if not _is_directory(self.storage_path):
                # Something being at the path means that whatever is wrong, it
                # is not absence. Calling it absence sent the caller to
                # create(), which then refused the very same path as already
                # occupied -- two refusals contradicting each other.
                if _exists(self.storage_path):
                    raise NotADirectoryError(_obstructed_at(self.storage_path))
                raise FileNotFoundError(_no_store_at(self.storage_path))
        else:
            os.makedirs(self.storage_path, exist_ok=True)

    @abstractmethod
    def serialize(self, key, value):
        pass

    @abstractmethod
    def deserialize(self, key):
        pass

    @abstractmethod
    def del_item(self, key):
        pass

    @abstractmethod
    def keys(self):
        pass

    @abstractmethod
    def has(self, key) -> bool:
        """Whether ``key`` is here. Must not enumerate the keyspace.

        The answer is whatever :meth:`keys` reports; an implementation that
        disagrees with it is wrong, however fast it is.

        Required rather than defaulted. The obvious default --
        ``key in self.keys()`` -- is a full listing per call, and ``key in d``
        reaches this method, so a backend that inherited it would quietly get
        the membership cost issue 2.2 removed. Quietly is the problem: the
        guard that measures that cost,
        ``test_membership_cost_does_not_grow_with_the_store``, runs over the
        backends in this repository, so a new one would not be measured until
        somebody added it there. Making the method required moves the failure
        to construction, where it cannot be missed.
        """

    @abstractmethod
    def count(self) -> int:
        """How many keys are here. Must not build the key listing.

        Must agree with ``len(keys())``, and required for the same reason as
        :meth:`has`: ``len(d)`` reaches this method.
        """

    @abstractmethod
    def destroy(self):
        pass

    def load_from_dict(self, dictionary):
        for key, value in dictionary.items():
            self.serialize(key, value)

    def iter_keys(self) -> Iterator:
        """Iterate over keys in this backend."""
        raise NotImplementedError("see issue #4.2")

    def read_many(self, keys) -> Dict:
        """Read multiple keys from this backend."""
        raise NotImplementedError("see issue #4.1")

    def write_many(self, items) -> None:
        """Write multiple items to this backend."""
        raise NotImplementedError("see issue #4.1")

    def delete_many(self, keys) -> None:
        """Delete multiple keys from this backend."""
        raise NotImplementedError("see issue #4.1")

    def supports(self, value) -> bool:
        """Return whether this backend can store ``value`` faithfully.

        An instance method rather than a classmethod: whether a value fits can
        depend on how the store was opened. Declared here so every backend
        exposes the same predicate -- ``test_backend_declares_its_value_domain``
        already treats it as part of the contract, and without a stub the
        failure is a bare ``AttributeError`` instead of a reference to the issue
        that implements it.
        """
        raise NotImplementedError("see issue #7.2")

    def close(self) -> None:
        """Release handles and flush buffers, leaving the storage in place.

        Distinct from ``destroy``, which deletes it. Without this, a
        non-destructive ``Store.close()`` cannot be built on the backend
        contract at all: SQLite holds a live ``sqlite3.Connection`` and HDF5 an
        open ``h5py.File``, and today the only method that closes either is
        ``destroy`` -- which also removes the data. That is why ``close()`` on
        the facade currently destroys the store (issue 3.1).

        Must be idempotent, and must leave the store reopenable via ``open``.

        The default does nothing, which is right for a backend that holds no
        handle between calls: the file-per-key backends open and close a file
        per operation, so there is nothing to release and nothing to flush.
        SQLite and HDF5 override it, because a live connection or file handle is
        exactly what stops the store being opened again.
        """

    def compact(self) -> None:
        """Reclaim unused storage space."""
        raise NotImplementedError("see issue #7.2")

    @classmethod
    def create(cls, path, **kwargs):
        """Build a new store at ``path``, refusing to touch an existing one.

        The refusal is the point: ``create`` is how a caller says "there should
        be nothing here", and silently opening what is already there would hand
        them someone else's data under the impression it was fresh.

        Enforced by the operation that makes the storage, not by a check before
        it. A check-then-create can be beaten between its two steps, and on the
        backends whose construction creates unconditionally it was never a
        guarantee at all -- whatever the check decided, the constructor went
        ahead and made the store.
        """
        return cls(path, mode="w-", **kwargs)

    @classmethod
    def open(cls, path, **kwargs):
        """Open the store at ``path``, refusing to create a missing one.

        The mirror of :meth:`create`, and the refusal matters as much: opening
        a path that holds nothing used to produce an empty store that looked
        like a successfully reopened one, so a typo in a path read as data loss.
        """
        return cls(path, mode="r+", **kwargs)

    @classmethod
    def open_or_create(cls, path, **kwargs):
        """Open the store at ``path``, creating it if there is none."""
        return cls(path, mode="a", **kwargs)

    @classmethod
    def temporary(cls, prefix: str = "effidict-"):
        """Build a scratch store at a path nothing else will be given.

        Uniqueness comes from ``tempfile``, which is collision-free by
        construction -- it creates the name it returns, so no second caller can
        be handed it. That is the replacement for salting the path with
        ``id(self)``, which only ever approximated this and got it wrong as soon
        as an object was collected.

        Destroying it is still the caller's to do; ``temporary`` owning its own
        cleanup is issue #3.1.
        """
        if cls._STORAGE_IS_DIRECTORY:
            temporary_path = tempfile.mkdtemp(prefix=prefix)
            discard = shutil.rmtree
        else:
            # ``mkstemp`` leaves the file open and existing, so the handle is
            # closed and the path reused. "w" rather than "a" because what is
            # there is an empty file rather than a store -- HDF5 refuses to
            # read it as one.
            handle, temporary_path = tempfile.mkstemp(prefix=prefix)
            os.close(handle)
            discard = os.remove

        try:
            return cls(temporary_path, mode=cls._TEMPORARY_MODE)
        except BaseException:
            # ``tempfile`` has already made the path, and a constructor that
            # raised leaves no object through which to reach it -- an
            # ``Hdf5Backend`` without h5py installed raises before it owns
            # anything. Nobody else will ever know this path, so the file would
            # sit in the system temp directory until the machine was cleaned.
            discard(temporary_path)
            raise


class SqliteBackend(DiskBackend):
    #: Every file SQLite keeps beside the database. The suite reads this rather
    #: than listing the suffixes again, so "what counts as the store" cannot be
    #: answered one way by ``destroy`` and another by a test. ``-journal``
    #: belongs here although WAL mode does not use it: a database that was ever
    #: in rollback mode, or that was interrupted before the WAL pragma took,
    #: leaves one, and a leftover journal is part of the store either way.
    SIDECAR_SUFFIXES = ("-wal", "-shm", "-journal")

    _STORAGE_IS_DIRECTORY = False

    #: How long a contended statement waits before giving up, in seconds. WAL
    #: keeps readers off a writer's back, but two writers still serialise, and
    #: without a timeout that is ``SQLITE_BUSY`` the instant it happens.
    #:
    #: Stated rather than inherited, and it currently changes nothing: the
    #: ``sqlite3`` module's own default is the same five seconds, so a mutant
    #: that drops this argument survives the whole suite. Kept because the
    #: value is the store's to choose and a driver default is not a decision
    #: anyone here made.
    _BUSY_TIMEOUT_SECONDS = 5.0

    def __init__(self, storage_path, mode: str = "a"):
        """Connect, letting the connection itself enforce ``mode``.

        ``sqlite3.connect`` on a plain path creates the database when it is
        missing, so neither refusal can be left to it. ``O_EXCL`` gives the
        create half atomically, and the ``mode=rw`` URI gives the open half --
        it opens an existing database and fails rather than making one.
        """
        super().__init__(storage_path, mode)
        self._conn = self._open()
        self._cursor = self._conn.cursor()
        if mode != "r":
            self._cursor.execute(
                "CREATE TABLE IF NOT EXISTS data (key TEXT PRIMARY KEY, value TEXT)"
            )

    @property
    def conn(self):
        """The connection, reopened on first use when there is none.

        Not lazy construction: ``__init__`` connects, because that is where
        ``mode`` is enforced, and deferring it would let
        ``SqliteBackend(path, mode="r+")`` succeed on a missing store --
        exactly what ``test_the_mode_alone_decides_create_from_open`` exists
        to forbid. Opening eagerly is also what creates the WAL sidecars
        before the first read, and they are part of the store either way.

        A connection is the one thing this backend cannot carry across a
        process boundary, so an unpickled instance arrives without one and
        makes its own here -- in the process that is about to read through it,
        rather than in whichever process happened to unpickle it.

        Absent is not the same as closed: a connection that has been closed
        stays in place and keeps refusing, because a caller closed it on
        purpose and silently reopening would answer a question they had
        already ended. Which is what ``_closed`` is for -- the handle cannot
        carry that on its own. A backend unpickled and never read has no
        connection to close, so ``close()`` left nothing behind to say it had
        been called, and the very next read opened the store instead of
        refusing it: the same two calls, answered one way or the other by
        whether anything had happened to touch the handle first.
        """
        if self._closed:
            raise sqlite3.ProgrammingError("Cannot operate on a closed database.")
        if self.__dict__.get("_conn") is None:
            self._conn = self._open()
            self._cursor = self._conn.cursor()
        return self._conn

    @property
    def cursor(self):
        self.conn
        return self._cursor

    def _connect(self, target, uri: bool = False):
        """One connection, set up the way every caller here needs it.

        ``check_same_thread=False`` removes the thread-*affinity* refusal:
        sqlite3 otherwise raises ``ProgrammingError`` on any use of the
        connection from a thread other than the one that opened it, so a
        reader thread failed every time with no concurrency involved at all.
        This does not make the backend thread-*safe* -- serialising writers is
        the lock in issue 5.1 -- it stops the driver refusing before the
        question is reached.

        The busy timeout rides on ``connect`` rather than a ``PRAGMA`` after
        it, which is the same knob reached by one mechanism instead of two, and
        it applies to read-only connections as well -- a reader is the party
        most likely to meet a held write lock. WAL and
        ``synchronous=NORMAL`` only where the store can be written: WAL lets a
        reader see a consistent snapshot while a writer works, and is durable
        at ``NORMAL`` to everything short of power loss. They are also settings
        that write -- ``journal_mode`` lives in the file header -- so asking
        for them read-only would refuse on any store not already in WAL.
        """
        conn = sqlite3.connect(
            target,
            uri=uri,
            check_same_thread=False,
            timeout=self._BUSY_TIMEOUT_SECONDS,
        )
        if self.mode != "r":
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _open(self):
        """Open the database the way ``mode`` says, and refuse what it says to.

        Separate from ``__init__`` because an unpickled backend has to be able
        to do this again, in another process, by the same rules -- a reopen
        that skipped the refusals would answer "empty store" for a path whose
        store had been removed.
        """
        mode = self.mode
        if mode == "w-":
            try:
                handle = os.open(
                    self.storage_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY
                )
            except FileExistsError as exc:
                # ``O_EXCL`` refuses a directory for existing too. A file here
                # may or may not be a database -- that cannot be known without
                # opening it, and claiming a store is the useful guess -- but a
                # directory certainly is not one.
                if _is_directory(self.storage_path):
                    raise IsADirectoryError(
                        _obstructed_at(self.storage_path)
                    ) from exc
                if not _is_regular_file(self.storage_path):
                    # A dangling symlink is the case that matters: the path is
                    # taken, so the create refused, but nothing is there to be
                    # the store this would otherwise claim to have found.
                    raise FileExistsError(_obstructed_at(self.storage_path)) from exc
                raise FileExistsError(_store_already_at(self.storage_path)) from exc
            os.close(handle)
            return self._connect(self.storage_path)
        if mode in ("r+", "r"):
            uri = (
                "file:"
                + urllib.parse.quote(os.path.abspath(self.storage_path))
                + ("?mode=rw" if mode == "r+" else "?mode=ro")
            )
            try:
                return self._connect(uri, uri=True)
            except sqlite3.OperationalError as exc:
                # SQLite reports a missing database and one it refuses to open
                # with the same SQLITE_CANTOPEN and the same message, so the
                # path is the only thing that says which happened. Every other
                # connection failure -- an unreadable file, a directory in the
                # way -- keeps its own error instead of being reported as a
                # store that is not there.
                if _exists(self.storage_path):
                    raise
                raise FileNotFoundError(_no_store_at(self.storage_path)) from exc
        return self._connect(self.storage_path)

    def _one_key(self, key):
        """The ``WHERE`` clause and parameters naming exactly ``key``.

        ``key = ?`` is not that clause, for two reasons that pull in opposite
        directions and were each discovered separately on ``has``. The column
        is declared ``TEXT``, so its affinity converts the probe on the way
        into the comparison -- ``1`` matches the row ``keys()`` reports as
        ``'1'``, two distinct keys reading as one. And ``=`` is never true of
        ``NULL``, so the one key SQLite stores as ``NULL`` matches nothing at
        all. Comparing the stored type with the probe's fixes the first and
        asking for ``NULL`` by name fixes the second, both while still
        seeking on the primary key index.

        Shared rather than written out at each call because the three
        statements that name a single key have to mean the same key by it.
        They did not: ``has`` was given this rule and ``deserialize`` and
        ``del_item`` were left on ``key = ?``, so ``has(1)`` answered ``False``
        for a store holding ``'1'`` while ``deserialize(1)`` returned its
        value and ``del_item(1)`` **removed that row** -- a key the backend
        says it does not have, deleting one it does. A stored ``None`` broke
        the other way: ``keys()`` reported it and ``has`` found it, while
        ``deserialize`` raised ``KeyError`` and ``del_item`` removed nothing.

        Refusing a non-string key outright, rather than answering about it
        consistently, is issue 7.1's.
        """
        if key is None:
            return "key IS NULL", ()
        return "key = ? AND typeof(key)=typeof(?)", (key, key)

    def serialize(self, key, value):
        self._refuse_write()
        json_value = json.dumps(value)
        self.cursor.execute(
            "REPLACE INTO data (key, value) VALUES (?, ?)", (key, json_value)
        )
        self.conn.commit()

    def deserialize(self, key):
        where, params = self._one_key(key)
        self.cursor.execute(f"SELECT value FROM data WHERE {where}", params)
        result = self.cursor.fetchone()
        if result:
            return json.loads(result[0])
        raise KeyError(key)

    def del_item(self, key):
        self._refuse_write()
        where, params = self._one_key(key)
        self.cursor.execute(f"DELETE FROM data WHERE {where}", params)
        self.conn.commit()

    def keys(self):
        self.cursor.execute("SELECT key FROM data")
        return [key[0] for key in self.cursor.fetchall()]

    def has(self, key) -> bool:
        """One indexed probe. ``key`` is the primary key, so this is a seek.

        :meth:`_one_key` is why this answers what ``keys()`` reports, and the
        reasoning for both halves of it lives there. The part that is this
        method's alone is the consequence of getting it wrong here: two keys
        reading as one cost ``len()`` a key through ``Store.count``, and
        ``float("nan")`` -- which the driver binds to ``NULL`` like ``None``
        -- reported a key the listing does not contain.

        A key the driver cannot bind raises ``sqlite3.ProgrammingError``, which
        is this backend's spelling of "cannot name that key". ``SELECT 1`` is
        what settles that it was the key: the same class comes back from a
        closed connection, and from a cursor reached off its own thread.
        """
        def probe():
            where, params = self._one_key(key)
            self.cursor.execute(
                f"SELECT 1 FROM data WHERE {where} LIMIT 1", params
            )
            return self.cursor.fetchone() is not None

        return _absent_if_unnameable(
            probe, lambda: self.cursor.execute("SELECT 1")
        )

    def count(self) -> int:
        """Keys, not rows -- and both halves of the statement are index-only.

        ``COUNT(*)`` alone is the obvious answer and is wrong by exactly the
        rows ``NULL`` adds. A ``TEXT PRIMARY KEY`` column accepts ``NULL`` in
        SQLite, and no two ``NULL``s conflict, so ``REPLACE`` does not replace
        one: writing ``None`` twice leaves two rows for one key, and ``len(d)``
        counted it twice where the set the old ``Store.count`` built never
        could. Every other key is unique by the primary key index, so the
        surplus ``NULL`` rows are the whole correction.

        Subtracted rather than taken from ``COUNT(DISTINCT key)``, which is
        wrong in the other direction -- it ignores ``NULL`` entirely and would
        report 0 for a store whose ``keys()`` reports ``[None]`` -- and is a
        scan where this is not. ``NULL``s sort first in the index, so the
        second half is a seek, and the measured cost stays flat: 3.6µs at
        N=100 and 5.8µs at N=40000, against 7µs and 1450µs for the scan.

        That ``keys()`` still lists such a key once per row is the same quirk
        from the write side, and goes to issue 7.1 with the rest of the
        keyspace.
        """
        self.cursor.execute(
            "SELECT (SELECT COUNT(*) FROM data), "
            "(SELECT COUNT(*) FROM data WHERE key IS NULL)"
        )
        rows, nulls = self.cursor.fetchone()
        return rows - max(nulls - 1, 0)
    
    def load_from_dict(self, dictionary):
        self._refuse_write()
        with self.conn:
            items_to_insert = [
                (key, json.dumps(value)) for key, value in dictionary.items()
            ]
            self.cursor.executemany(
                "REPLACE INTO data (key, value) VALUES (?, ?)",
                items_to_insert,
            )

    def close(self) -> None:
        """Close the connection. ``sqlite3`` tolerates a second call.

        Through ``__dict__`` rather than the property: a backend that has been
        unpickled and never read has no connection, and opening one here to
        close it would create the WAL sidecars this is meant to clean up.
        Which is why the flag is set either way: there may be no handle to
        carry the fact that this store is over.
        """
        conn = self.__dict__.get("_conn")
        if conn is not None:
            conn.close()
        self._closed = True

    def destroy(self):
        """Remove the store, which WAL makes more than one file.

        SQLite deletes its own sidecars when the last connection closes
        cleanly, and that covers the ordinary case. It does not cover a second
        handle on the same path -- the one an unpickled copy opens -- still
        being open when the database file goes, which leaves the sidecars
        behind with nothing to belong to. Removed explicitly, from
        :data:`SIDECAR_SUFFIXES` rather than a list spelled out here, so
        "destroy" means the whole store whichever order the handles close in.

        A sidecar has to be *named*, which is the one thing here that cannot
        take ``storage_path`` as it came: every other use hands it to ``os`` or
        to the SQLite driver, both of which accept any ``os.PathLike``, so a
        caller may well have passed a ``Path``. Decoded once rather than
        assumed to be a string.
        """
        self._refuse_destroy()
        self.close()
        path = os.fsdecode(self.storage_path)
        # Not through a link. SQLite resolves one, so a store opened as
        # ``alias.db`` keeps its sidecars beside ``real.db``: appending to the
        # alias names two files this store never created, and removing them
        # destroys whatever a neighbour happens to have called that. The
        # target's own sidecars are no better a target, because ``os.remove``
        # below unlinks the alias and leaves the database standing -- and a
        # ``-wal`` holds committed transactions until it is checkpointed, so
        # taking it from a database that survives is how data is lost rather
        # than merely left behind. Removing the sidecars is only ever right
        # when the database goes with them.
        if not os.path.islink(path):
            for sidecar in (path + suffix for suffix in self.SIDECAR_SUFFIXES):
                # Only something SQLite could have written. A directory or a
                # link wearing the name is a neighbour, and ``os.remove``
                # raises on one -- after ``close()`` and before the database
                # goes, which leaves the store half destroyed by a file that
                # was never part of it. The same rule the containment oracle
                # applies to the same three names.
                if not _is_contained_entry(sidecar):
                    continue
                try:
                    os.remove(sidecar)
                except FileNotFoundError:
                    pass
        os.remove(self.storage_path)


class PickleBackend(DiskBackend):
    def __init__(self, storage_path, mode: str = "a"):
        super().__init__(storage_path, mode)
        self._open_directory(mode)

    def serialize(self, key, value):
        """Write the key's entry, never through a link wearing its name.

        ``_open_contained_entry`` is about what is *at* the path, not about
        where the key sent it. Both rules are needed and neither substitutes
        for the other: issue 7.1 would not have stopped a link called ``"k"``,
        and this does not stop ``"../escaped"``.

        **The key is still joined on unsanitised, and that still escapes.**
        Measured, in a store one directory down: ``serialize("../escaped", v)``
        writes ``escaped`` beside the store, and an absolute key writes
        wherever it points -- ``os.path.join`` discards everything before an
        absolute segment. ``has``, ``deserialize`` and ``del_item`` all refuse
        such a key through :meth:`_entry_path`, so what is written is
        unreachable afterwards: measured, ``keys()`` stayed empty and ``has``
        answered ``False`` about the key just written.

        Not closed here, and the reason is what issue 7.1 is for.
        ``test_empty_and_overlong_keys`` fixes the direction: 7.1 sanitises
        the *storage name* and leaves the keyspace alone, because every one of
        these is a valid ``dict`` key and refusing it would be a deviation
        from ``dict`` rather than a fix. Routing this through
        :meth:`_entry_path` would refuse it, which is the one answer that
        direction rules out, and silently dropping the write would lose the
        value instead of misplacing it. What closes it is an encoding of the
        key into a name that cannot leave the directory, which is a change to
        how every entry is stored. ``test_key_traversal_is_neutralised`` and
        ``test_keys_cannot_write_outside_the_storage_tree`` hold it, strict,
        until then.
        """
        self._refuse_write()
        with _open_contained_entry(os.path.join(self.storage_path, key), "wb") as f:
            pickle.dump(value, f)

    def _entry_path(self, key):
        """Where this key's entry lives, or ``None`` if the key names none.

        ``None`` for exactly the keys :func:`_names_one_entry` rejects, which
        is the answer ``has`` already gives about them: a key that cannot name
        an entry in this store cannot have one, so there is nothing to read
        and nothing to remove. Joining the path anyway is how
        ``del_item("../outsider")`` **removed a file a directory above the
        store** while ``has`` reported the key absent -- measured, on a
        neighbour's file that had nothing to do with any store. The containment
        rule was applied to the probe and to nothing else, so the one call
        that acts on a key went on deriving a location from it unchecked.

        The write side is deliberately not routed through here, and
        ``serialize("../escaped", v)`` still escapes because of it. Refusing
        is the right answer for a *read*, where there is nothing to return
        either way, and the wrong one for a write: issue 7.1 sanitises the
        storage name and keeps the keyspace, so a key that is legal for
        ``dict`` has to stay legal here. ``serialize`` says what that leaves
        open and what closes it.
        """
        if not _names_one_entry(key):
            return None
        return os.path.join(self.storage_path, key)

    def deserialize(self, key):
        path = self._entry_path(key)
        if path is None:
            raise KeyError(key)
        try:
            with _open_contained_entry(path, "rb") as f:
                return pickle.load(f)
        except (FileNotFoundError, FileExistsError):
            # Nothing there, or something there that is not this store's
            # entry. Both are the same answer to a caller asking for a key,
            # and both are what ``has`` reports about it.
            self._refuse_if_the_store_is_gone()
            raise KeyError(key)

    def del_item(self, key):
        self._refuse_write()
        path = self._entry_path(key)
        if path is None or not _is_contained_entry(path):
            # Not this store's to remove. ``os.remove`` would take the link
            # itself rather than its target, so this is not a containment
            # hole -- it is the same rule as everywhere else: ``del_item``
            # acts on the key ``has`` reports.
            return
        try:
            os.remove(path)
        except FileNotFoundError:
            pass

    def keys(self):
        with os.scandir(self.storage_path) as entries:
            return [e.name for e in entries if _is_contained_dir_entry(e)]

    def has(self, key) -> bool:
        """Whether this key's file is there -- one ``stat``, not a listing.

        The miss is checked, not the hit: :func:`_is_contained_entry` answers
        ``False`` for a key of a store that is no longer there, which is the
        shape of HDF5's ``in`` from issue 2.2's fifth finding. Refusing from
        inside the probe lets ``_absent_if_unnameable`` decide as it does
        everywhere else.
        """
        def probe():
            present = _is_contained_entry(os.path.join(self.storage_path, key))
            if not present:
                self._refuse_if_the_store_is_gone()
            return present

        return _names_one_entry(key) and _absent_if_unnameable(
            probe, lambda: os.stat(self.storage_path)
        )

    def count(self) -> int:
        """``scandir``, not ``len(listdir())``: the entries are not collected.

        Counts what :meth:`keys` lists, by the same test, so a planted
        directory, symlink or hard link is not an entry here either.
        :func:`_is_contained_dir_entry` says what that costs.
        """
        with os.scandir(self.storage_path) as entries:
            return sum(1 for e in entries if _is_contained_dir_entry(e))

    def destroy(self):
        self._refuse_destroy()
        shutil.rmtree(self.storage_path)


class Hdf5Backend(DiskBackend):
    _STORAGE_IS_DIRECTORY = False

    def __init__(self, storage_path, mode: str = "a"):
        """Open the HDF5 file in the mode the caller's intent implies.

        The mode is load-bearing here in a way it is not for the other three.
        This used to be ``"w"`` unconditionally, which truncates: opening an
        existing store destroyed it, so the data was lost by the act of looking
        for it. ``"w-"`` creates and refuses to clobber, ``"r+"`` opens and
        refuses to create, ``"a"`` accepts either -- which makes the three
        classmethods atomic rather than check-then-open -- and ``"r"`` opens
        without allowing a write, which is what an unpickled store gets.

        **Across processes this backend is readers-only, and only while
        nothing writes.** HDF5 has no multi-process consistency story that
        covers what this backend does. SWMR is the one it offers, and it does
        not fit: its guarantee is about appending to an existing dataset,
        while every write here creates or deletes a link in the root group.
        Measured under a writer doing that, a SWMR reader failed 200 times out
        of 200 with ``Link iteration failed (fractal heap object offset too
        large)`` -- ``keys()`` walks the group's fractal heap, which is
        precisely what is not covered. It would also be a create-time
        decision: the superblock version is fixed when the file is made, no
        existing store can be converted, and new ones would carry an HDF5 1.10
        floor. So this backend does not use it, and a reader that overlaps a
        writer remains out of contract.

        What holds that line is the read-only mode an unpickled store carries
        and HDF5's own lock, which refuses a second *writer* on the same path.
        What the lock does not distinguish is a writer with work left from one
        merely holding a handle, and it refused readers for both --
        :meth:`DiskBackend.__getstate__` releases the handle so the second of
        those two is allowed, since it is the supported arrangement.
        """
        if h5py is None:
            raise ImportError("h5py is required for Hdf5Backend but is not installed.")
        super().__init__(storage_path, mode)
        # Guards ``_file`` against the one thing that takes it away while
        # another thread is using it. :meth:`DiskBackend.__getstate__` calls
        # :meth:`_release_handle` from wherever ``pickle`` was called, which is
        # not under :class:`Store`'s lock and cannot be made to run under it:
        # measured, ``Store.__getstate__`` has returned before this backend's
        # is entered, so a lock taken there covers the state copy and nothing
        # else. Unsynchronised, a reader that had already reached through
        # :attr:`file` went on using a handle the pickling thread closed --
        # four reader threads against one ``pickle.dumps`` failed on the first
        # pickle with ``RuntimeError: Unable to synchronously get dataspace
        # (identifier is not of specified type)``.
        #
        # A plain lock, as in :class:`Store` and for the same kind of reason:
        # nothing here re-acquires it. Each operation below takes it once,
        # across its whole body, and calls none of the others; the property
        # that hands the handle out takes nothing, so reaching :attr:`file`
        # three times inside one operation is three plain attribute lookups.
        # A reentrant one was written and measured to change no answer.
        #
        # HDF5-only, like the handle itself: the other three backends hold
        # nothing between calls, which is the same reason ``_release_handle``
        # is a no-op for them.
        self._handle_lock = threading.Lock()
        self._file = self._open()

    def __setstate__(self, state):
        """Take the path and the mode as the base class does, and a new lock.

        A lock is not picklable, and would mean nothing on the other side of a
        process boundary if it were. The copy arrives with no handle to guard
        -- :meth:`DiskBackend.__getstate__` sends three plain values -- but it
        will open one of its own at its first read, so the lock that guards it
        has to be made here.
        """
        super().__setstate__(state)
        self._handle_lock = threading.Lock()

    @property
    def file(self):
        """The open file, reopened on first use when there is none.

        Not lazy construction, for the reason :attr:`SqliteBackend.conn`
        gives: ``__init__`` is where ``mode`` is enforced, and a deferred open
        would let ``Hdf5Backend(path, mode="r+")`` succeed on a missing store.

        Reopening here is what makes :meth:`_release_handle` safe to call on a
        store that is still in use. The parent lets go of its handle when the
        store is pickled and takes another one at its next read or write,
        which is the whole mechanism -- there is no close, and nothing to
        undo.

        An ``h5py.File`` cannot be pickled, so an unpickled instance arrives
        without one and opens it here -- in the process that is about to read.
        A file that has been *closed* stays closed, as with SQLite: a caller
        ended it deliberately, and ``_closed`` is what remembers it, since an
        instance closed before its first read has no handle to say so. The
        refusal is h5py's own class for a file that is no longer open, which
        is also what ``_absent_if_unnameable`` reads as "the handle, not the
        key" -- so ``has`` refuses here rather than reporting absence.

        ``_handle_lock`` is the caller's to hold, not this property's. What
        comes back outlives the lookup -- every operation below goes on to use
        datasets reached through it, and closing the file invalidates those
        too -- so a lock taken and dropped inside these few lines would guard
        the one step that was never in danger. Each operation holds it across
        its whole body instead, which is also what keeps two threads from
        reaching the reopen below at the same time.
        """
        if self._closed:
            raise ValueError(f"the HDF5 file at {self.storage_path!r} is closed")
        if self.__dict__.get("_file") is None:
            self._file = self._open()
        return self._file

    def _release_handle(self) -> None:
        """Close the file, so a reader in another process can get in.

        Closing is also what makes the data safe to read, and no separate
        flush is needed for it: nothing else in this backend flushes, and a
        store of 50 keys measured 8976 bytes on disk with the handle open and
        25152 after the close, with a child seeing all 50. Reaching the same
        arrangement by *unlocking* an open handle rather than closing it is
        the version that is not safe -- measured, the first cross-process read
        came back ``OSError: Unable to synchronously open file (bad object
        header version number)``, a half-written header read as data.

        ``_file`` is cleared rather than left as a closed handle, because
        :attr:`file` reads ``None`` as "open one" and a closed handle as
        nothing of the kind -- leaving one in place sends the next read
        through a file that is no longer open.

        Read through ``__dict__`` rather than the property, which would open a
        handle in order to let go of it. Nothing checks whether that handle is
        already closed: ``h5py`` tolerates a second ``close``, and a closed
        handle only ever accompanies ``_closed``, which refuses before the
        property can reopen anything. An explicit check for it was written
        here and measured to change no answer, which is the argument for not
        having one.

        Under ``_handle_lock``, because this is the only place that takes a
        handle away from an operation that may be part-way through using it,
        and it runs from ``__getstate__`` on whichever thread called
        ``pickle`` -- see where the lock is made for what that measured.
        Waiting here is the whole of the fix: a read already in flight
        finishes against the handle it has, and the release follows it.
        """
        with self._handle_lock:
            handle = self.__dict__.get("_file")
            if handle is None:
                return
            handle.close()
            self._file = None

    def _open(self):
        """Open the file, translating h5py's refusals as ``__init__`` always has.

        Factored out only so an unpickled backend can do it again in another
        process, by the same rules.
        """
        mode = self.mode
        try:
            return h5py.File(self.storage_path, mode)
        except OSError as exc:
            # h5py reports both refusals as a bare OSError. Translated so the
            # four backends are distinguishable by behaviour rather than by
            # which exception type the caller has to be ready for.
            occupied = _exists(self.storage_path)
            if occupied and not _is_regular_file(self.storage_path):
                # A directory, or a symlink pointing at nothing: the path is
                # taken, but not by anything this backend could have written.
                # True whichever mode asked -- create cannot have the path and
                # open cannot read it -- and h5py's own answer for a dangling
                # link is ENOENT, which would report an occupied path as an
                # empty one.
                if _is_directory(self.storage_path):
                    raise IsADirectoryError(
                        _obstructed_at(self.storage_path)
                    ) from exc
                raise FileExistsError(_obstructed_at(self.storage_path)) from exc
            if mode == "w-" and occupied:
                raise FileExistsError(_store_already_at(self.storage_path)) from exc
            if mode in ("r+", "r") and not occupied:
                raise FileNotFoundError(_no_store_at(self.storage_path)) from exc
            raise

    def serialize(self, key, value):
        """
        Store data and its Python type as an HDF5 attribute.
        """
        with self._handle_lock:
            self._refuse_write()
            if key in self.file:
                del self.file[key] 

            type_name = type(value).__name__
        
            if value is None:
                ds = self.file.create_dataset(key, data=h5py.Empty("f"))
            elif isinstance(value, (dict, list, tuple)):
                ds = self.file.create_dataset(key, data=repr(value))
            else:
                ds = self.file.create_dataset(key, data=value)
            
            ds.attrs['python_type'] = type_name

    def deserialize(self, key):
        """
        Read data and use the 'python_type' attribute to cast it back correctly.
        """
        with self._handle_lock:
            if not _names_one_hdf5_dataset(key):
                # The same rule ``has`` answers by. Without it ``"a/b"`` reached a
                # member of group ``"a"`` that ``keys()`` -- root members only --
                # does not list, so a key the backend reports absent could still
                # be read, and ``del_item`` could still remove it. Contained
                # inside the file, unlike the two file-per-key backends, and the
                # same disagreement.
                raise KeyError(key)
            try:
                dataset = self.file[key]
                type_name = dataset.attrs.get('python_type')

                if type_name is None:
                    raise TypeError(f"Dataset for key '{key}' is missing 'python_type' attribute.")

                if type_name == 'NoneType':
                    return None
                elif type_name in ('dict', 'list', 'tuple'):
                    str_data = dataset.asstr()[()]
                    return ast.literal_eval(str_data)
                elif type_name == 'str':
                    return dataset.asstr()[()]
                else: 
                    return dataset[()]

            except KeyError:
                raise KeyError(key)
        
    def del_item(self, key):
        with self._handle_lock:
            self._refuse_write()
            if not _names_one_hdf5_dataset(key):
                return
            try:
                del self.file[key]
            except KeyError:
                pass

    def keys(self):
        with self._handle_lock:
            return list(self.file.keys())

    def has(self, key) -> bool:
        """One membership test on the open file -- no listing of its members.

        ``_names_one_hdf5_dataset`` because h5py reads a separator as a path
        inside the file, so ``"a/b"`` can be found while ``keys()`` -- top-level
        members only -- reports ``"a"``. Contained, unlike the two
        file-per-key backends, but the same disagreement -- and by HDF5's
        naming rules rather than the filesystem's, which do not apply here and
        cost ``".."`` its answer when they were borrowed.

        The closed-file check is not redundant: h5py's ``in`` answers ``False``
        on a closed file instead of refusing, which is the predicate issue
        2.1's fifth finding removed wearing a different coat -- ``keys()``
        raises there, so the two would disagree about a store neither can read.
        """
        with self._handle_lock:
            def probe():
                if not self.file:
                    raise ValueError(f"no open HDF5 file at {self.storage_path!r}")
                return key in self.file

            return _names_one_hdf5_dataset(key) and _absent_if_unnameable(
                probe, lambda: len(self.file)
            )

    def count(self) -> int:
        with self._handle_lock:
            return len(self.file)
    
    def close(self) -> None:
        """Close the file. ``h5py`` tolerates a second call.

        Through ``__dict__`` rather than the property, so closing a store that
        was unpickled and never read does not open it first -- and the flag is
        set either way, because that store has no handle to carry the fact.

        The one handle operation that does **not** take ``_handle_lock``, and
        deliberately. This is a caller saying the store is over; the lock is
        there for :meth:`_release_handle`, which takes the handle away behind
        an operation's back while the store goes on being used. Excluding a
        read from a close would only change which refusal reaches a caller who
        ended their own store underneath themselves, since the read after it
        is refused anyway -- and measured, the lock was written here and no
        spec could tell the difference. A close racing a release is safe in
        its own right: ``h5py`` tolerates the second ``close``.
        """
        handle = self.__dict__.get("_file")
        if handle is not None:
            handle.close()
        self._closed = True

    def destroy(self):
        self._refuse_destroy()
        self.close()
        os.remove(self.storage_path)


class JSONBackend(DiskBackend):
    def __init__(self, storage_path, mode: str = "a"):
        super().__init__(storage_path, mode)
        self._open_directory(mode)

    def _file_path(self, key):
        return os.path.join(self.storage_path, f"{key}.json")

    def _entry_path(self, key):
        """Where this key's entry lives, or ``None`` if the key names none.

        ``None`` for exactly the keys :func:`_names_one_entry` rejects, which
        is the answer ``has`` already gives about them: a key that cannot name
        an entry in this store cannot have one, so there is nothing to read
        and nothing to remove. Joining the path anyway is how
        ``del_item("../outsider")`` **removed a file a directory above the
        store** while ``has`` reported the key absent -- measured, on a
        neighbour's file that had nothing to do with any store. The containment
        rule was applied to the probe and to nothing else, so the one call
        that acts on a key went on deriving a location from it unchecked.

        The write side is deliberately not routed through here, and
        ``serialize("../escaped", v)`` still escapes because of it. Refusing
        is the right answer for a *read*, where there is nothing to return
        either way, and the wrong one for a write: issue 7.1 sanitises the
        storage name and keeps the keyspace, so a key that is legal for
        ``dict`` has to stay legal here. ``serialize`` says what that leaves
        open and what closes it.
        """
        if not _names_one_entry(key):
            return None
        return self._file_path(key)

    def serialize(self, key, value):
        """The same no-follow write as Pickle's, and the same live escape.

        ``self._file_path`` rather than :meth:`_entry_path`, so a ``".."`` or
        absolute key still leaves the store -- measured, ``escaped.json``
        beside it. Pickle's ``serialize`` says why that waits for issue 7.1.
        """
        self._refuse_write()
        with _open_contained_entry(self._file_path(key), "w") as f:
            json.dump(value, f)

    def deserialize(self, key):
        path = self._entry_path(key)
        if path is None:
            raise KeyError(key)
        try:
            with _open_contained_entry(path, "r") as f:
                return json.load(f)
        except (FileNotFoundError, FileExistsError):
            # Nothing there, or something there that is not this store's
            # entry. Both are the same answer to a caller asking for a key,
            # and both are what ``has`` reports about it.
            self._refuse_if_the_store_is_gone()
            raise KeyError(key)

    def del_item(self, key):
        self._refuse_write()
        path = self._entry_path(key)
        if path is None or not _is_contained_entry(path):
            # Not this store's to remove; see Pickle's.
            return
        try:
            os.remove(path)
        except FileNotFoundError:
            pass

    def keys(self):
        with os.scandir(self.storage_path) as entries:
            return [
                os.path.splitext(e.name)[0]
                for e in entries
                if _is_contained_dir_entry(e)
            ]

    def has(self, key) -> bool:
        """The same miss-side check as Pickle's, for the same reason."""
        def probe():
            present = _is_contained_entry(self._file_path(key))
            if not present:
                self._refuse_if_the_store_is_gone()
            return present

        return _names_one_entry(key) and _absent_if_unnameable(
            probe, lambda: os.stat(self.storage_path)
        )

    def count(self) -> int:
        """Counts what :meth:`keys` lists, by the same test. See Pickle's."""
        with os.scandir(self.storage_path) as entries:
            return sum(1 for e in entries if _is_contained_dir_entry(e))

    def destroy(self):
        self._refuse_destroy()
        shutil.rmtree(self.storage_path)
