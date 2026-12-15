"""The sentences about an object label whose pixels are in disconnected pieces.

An instance is one 8-connected piece: the measurement layer follows one
centerline per cilium and one outline per nucleus, and a label in two
pieces has neither. Three places meet such a label and each says so in the
words built here, so a person reads the same thing wherever it happens:

* the mask tools, when an object being drawn or one already on the canvas
  is in more than one piece (:func:`disconnected_fragments_sentence`);
* a stored copy read back (a working copy restored, an image reopened),
  where each extra piece is given a label of its own
  (:func:`separate_labels_sentence`);
* the command line, which does not relabel anything and says what would
  have to be done (:func:`stored_label_in_pieces_refusal`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

from ciliascope.instance_edit.normalize import SplitRecord
from ciliascope.name_lists import some_names

SEPARATE_LABELS_SAVED = "The masks are saved this way."

# The action that gives each disconnected piece a label of its own, as the
# mask tools name it wherever they offer it.
SPLIT_FRAGMENTS_ACTION = "Split fragments"
SPLIT_FRAGMENTS_TOOLTIP = "Give each disconnected piece of an object a label of its own."
# Said when the action is asked for while an object is being edited.
SPLIT_FRAGMENTS_WAITS_FOR_EDIT = "Save or discard the open edit before splitting fragments."


def split_fragments_helper(target: str) -> str:
    """What Split fragments does to the records of the object it splits.

    Shown under the action before it is pressed. For a cilium: the label
    that keeps the largest piece keeps its parent link and basal-body mark
    unless the point where either was made lies on a piece that is split off,
    a new label starts with neither, an accepted label goes back to
    needing review and a new one starts unreviewed. For a nucleus: each
    link to it goes to the piece its cilium is nearest and is cleared when
    two pieces are equally near, with the same review rule.

    Each text is two sentences of at most 220 characters together, which
    is what a banner shows before it cuts its text.
    """

    if target == "nucleus":
        return (
            "The largest piece keeps the label, and a cilium linked to this "
            "nucleus is linked to the piece nearest it, or loses the link when "
            "two pieces are equally near. Every piece needs review again."
        )
    return (
        "The largest piece keeps the label, with its parent link and basal-body "
        "mark unless either was made on a piece that is split off. Each other "
        "piece is a new cilium without them, and every piece needs review again."
    )


def _noun(target: str) -> str:
    return "nucleus" if target == "nucleus" else "cilium"


def _plural(target: str) -> str:
    return "nuclei" if target == "nucleus" else "cilia"


def _named(ids: Sequence[int]) -> str:
    """The first few ids, then a count of the rest."""

    return some_names(int(value) for value in ids)


def _objects_named(target: str, ids: Sequence[int]) -> str:
    """Objects as the dock names them: ``Cilium 3``, ``Cilia 3, 5 and 8``,
    ``Nuclei 1, 2, 3 and 3 more``."""

    if len(ids) == 1:
        return f"{_noun(target).capitalize()} {int(ids[0])}"
    return f"{_plural(target).capitalize()} {_named(ids)}"


def disconnected_fragments_sentence(
    target: str, pieces: Sequence[tuple[int, int]]
) -> str:
    """Say which objects of ``target`` are in disconnected pieces.

    ``pieces`` holds ``(object id, piece count)`` for each such object. One
    object is named with its count; several are named without counts.
    """

    if not pieces:
        return ""
    noun = _noun(target)
    rule = f"A single {noun} should be one connected piece."
    if len(pieces) == 1:
        object_id, count = pieces[0]
        return (
            f"{_objects_named(target, [object_id])} has split into {int(count)} "
            f"disconnected fragments. {rule}"
        )
    names = _objects_named(target, [object_id for object_id, _count in pieces])
    return f"{names} have each split into disconnected fragments. {rule}"


def separate_labels_sentence(
    splits_by_target: Mapping[str, Sequence[SplitRecord]],
) -> str:
    """Say that disconnected pieces of a label were given labels of their own.

    ``splits_by_target`` maps ``"cilium"`` or ``"nucleus"`` to the split
    records of that mask. Each sentence names the labels that kept their
    largest piece and the labels that are new. Empty when nothing was split.
    """

    sentences: list[str] = []
    for target in sorted(splits_by_target):
        records = tuple(splits_by_target[target])
        if not records:
            continue
        noun = _noun(target)
        kept = [int(record.surviving_id) for record in records]
        new = [int(new_id) for record in records for new_id in record.new_ids]
        new_names = _objects_named(target, new)
        new_names = new_names[:1].lower() + new_names[1:]
        verb = "is" if len(new) == 1 else "are"
        if len(records) == 1:
            sentences.append(
                f"{noun.capitalize()} {kept[0]} was in disconnected pieces, so each "
                f"piece is now its own {noun}: {noun} {kept[0]} keeps the largest "
                f"piece, and {new_names} {verb} new."
            )
            continue
        kept_names = _objects_named(target, kept)
        sentences.append(
            f"{kept_names} were each in disconnected pieces, so each piece is now "
            f"its own {noun}: {kept_names[:1].lower()}{kept_names[1:]} keep their "
            f"largest piece, and {new_names} {verb} new."
        )
    return " ".join(sentences)


def cleared_records_sentence(
    link_cilium_ids: Iterable[int], basal_body_cilium_ids: Iterable[int]
) -> str:
    """Name the reviewed records a split cleared, by the cilium they belonged to.

    A parent link or a basal-body mark is cleared when the point it was
    made at lies on the piece that was split away, so it no longer
    describes the cilium that kept the label. Both are a person's work,
    and the sentence says whose were cleared so they can be made again.
    Empty when nothing was cleared.
    """

    links = {int(value) for value in link_cilium_ids}
    basal = {int(value) for value in basal_body_cilium_ids}
    parts: list[str] = []
    for ids, one, several in (
        (
            links & basal,
            "the parent link and basal-body mark",
            "the parent links and basal-body marks",
        ),
        (links - basal, "the parent link", "the parent links"),
        (basal - links, "the basal-body mark", "the basal-body marks"),
    ):
        if not ids:
            continue
        ordered = sorted(ids)
        owner = "cilium" if len(ordered) == 1 else "cilia"
        records = one if len(ordered) == 1 else several
        parts.append(f"{records} of {owner} {_named(ordered)}")
    if not parts:
        return ""
    return f"Cleared for re-review: {'; '.join(parts)}."


def relinked_parents_sentence(nucleus_by_cilium: Mapping[int, int]) -> str:
    """Name the parent links that moved to another piece of a split nucleus.

    ``nucleus_by_cilium`` maps a cilium to the nucleus label its link names
    after the split. Empty when no link moved.
    """

    moved = {int(cilium): int(nucleus) for cilium, nucleus in nucleus_by_cilium.items()}
    if not moved:
        return ""
    if len(moved) == 1:
        ((cilium, nucleus),) = moved.items()
        return (
            f"The parent link of cilium {cilium} goes to nucleus {nucleus}, "
            "the piece nearest it."
        )
    names = _named(sorted(moved))
    return f"The parent links of cilia {names} go to the pieces nearest them."


def equally_near_pieces_sentence(cilium_ids: Iterable[int]) -> str:
    """Name the cilia whose parent link was cleared because two pieces were equally near.

    A link to a split nucleus goes to the piece its cilium is nearest. A
    cilium exactly as near to a second piece has no piece to prefer, so
    its link is cleared and a person decides. Empty when there is none.
    """

    ids = sorted({int(value) for value in cilium_ids})
    if not ids:
        return ""
    if len(ids) == 1:
        return (
            f"Cilium {ids[0]} is equally near two pieces of its nucleus, so its "
            "parent link was cleared for re-review."
        )
    names = _named(ids)
    return (
        f"Cilia {names} are each equally near two pieces of their nucleus, so "
        "their parent links were cleared for re-review."
    )


def stroke_not_kept_sentence(
    target: str, sharing_ids: Iterable[int], other_ids: Iterable[int] = ()
) -> str:
    """Say that part of a stroke on an object with its own mask was not kept.

    Such an object is one connected piece, and a stroke that would leave it
    in two is kept only as far as one piece allows. ``sharing_ids`` are the
    objects that share pixels with another object of the same kind, or that
    the stroke drew over one; ``other_ids`` are objects that share none.
    Empty when both are empty.
    """

    noun = _noun(target)
    sentences: list[str] = []
    sharing = sorted({int(value) for value in sharing_ids})
    others = sorted({int(value) for value in other_ids} - set(sharing))
    if len(sharing) == 1:
        sentences.append(
            f"{_objects_named(target, sharing)} shares pixels with another {noun} "
            "and has to stay one piece, so part of this stroke was not kept."
        )
    elif sharing:
        names = _objects_named(target, sharing)
        sentences.append(
            f"{names} each share pixels with another {noun} and have to stay one "
            "piece, so part of this stroke was not kept."
        )
    if len(others) == 1:
        sentences.append(
            f"{_objects_named(target, others)} has to stay one piece, so part of "
            "this stroke was not kept."
        )
    elif others:
        names = _objects_named(target, others)
        sentences.append(
            f"{names} each have to stay one piece, so part of this stroke was "
            "not kept."
        )
    return " ".join(sentences)


def stored_label_in_pieces_refusal(
    sources: Sequence[str], *, action: str = "measured"
) -> str:
    """Why a stored sample with a label in disconnected pieces is refused.

    ``sources`` names each mask that holds such a label, with how many, and
    ``action`` is what the command was asked to do, as a past participle
    ("measured", "linked"). The command line does not rewrite a sample's
    masks, so it cannot give the pieces labels of their own; opening the
    image in the plugin does, and stores the result.
    """

    return (
        "the stored masks hold an object label in disconnected pieces "
        f"({', '.join(sources)}), and one object must be one connected piece "
        f"to be {action}; opening the image in the CiliaSCOPE plugin gives each "
        "piece a label of its own and saves the masks, after which the sample "
        f"can be {action}."
    )
