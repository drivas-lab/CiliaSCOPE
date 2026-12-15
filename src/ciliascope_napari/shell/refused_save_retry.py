"""Repeat a save that Windows refused because another program was reading the workspace folder.

The durable writes of the workspace end in a rename, and Windows refuses a
rename while another process has something inside the folder open. The
rename is already repeated for about a tenth of a second inside the call.
A handle that outlasts that (a sync program uploading a file, a file left
open in another program) makes the save fail, and nothing would write the
edit until the next one. The working copy save and the folder package write
each use one of these to start their own timer again, with a longer wait
each time, until the save lands or the tries are used up.
"""

from __future__ import annotations

from typing import Any

# Waits before the first to the last repeat, in milliseconds. No measurement
# says how long another program keeps a file open: an indexer or antivirus
# lets go within the rename's own repeats, and an upload can take any time.
# The waits double so that a handle held for a few seconds costs a few
# writes and one held for a minute costs six; after 63 s in all the save
# is left to the next edit, a Save, or the question asked on leaving the
# image, and the notice of the refused save stays up until then.
REFUSED_SAVE_RETRY_WAITS_MS: tuple[int, ...] = (1000, 2000, 4000, 8000, 16000, 32000)


class RefusedSaveRetry:
    """Start a single-shot save timer again after a refused save, a bounded number of times.

    ``timer`` is the timer whose timeout already writes the save; its
    interval at construction is the one an edit starts it with. A repeat
    starts it with the next wait of :data:`REFUSED_SAVE_RETRY_WAITS_MS`;
    :meth:`reset` puts the interval back and makes all the repeats available
    again, which a save that lands and a new edit both do. :meth:`cancel`
    stops a waiting repeat when the dock closes.

    The timer belongs to the dock and is deleted with it, while a save can
    still be running on a worker thread. What that save reports afterwards
    reaches these methods, so each of them leaves a deleted timer alone.
    """

    def __init__(self, timer: Any) -> None:
        self._timer = timer
        self._edit_interval_ms = int(timer.interval())
        self._used = 0
        # Set by cancel(): no repeat is started until an edit or a landed
        # save calls reset().
        self._cancelled = False

    @property
    def repeats_left(self) -> int:
        if self._cancelled:
            return 0
        return len(REFUSED_SAVE_RETRY_WAITS_MS) - self._used

    def schedule(self) -> bool:
        """Start the timer for the next repeat; False when none is left."""

        if self.repeats_left <= 0:
            return False
        wait_ms = REFUSED_SAVE_RETRY_WAITS_MS[self._used]
        try:
            self._timer.setInterval(wait_ms)
            self._timer.start()
        except RuntimeError:
            return False
        self._used += 1
        return True

    def reset(self) -> None:
        """Forget the repeats made and restore the interval an edit uses.

        The timer is touched only when a repeat changed its interval.
        """

        self._cancelled = False
        if self._used:
            self._used = 0
            self._restore_edit_interval()

    def cancel(self) -> None:
        """Stop a repeat that is waiting and start no other: the dock is closing."""

        self._cancelled = True
        try:
            self._timer.stop()
        except RuntimeError:
            return
        if self._used:
            self._used = 0
            self._restore_edit_interval()

    def _restore_edit_interval(self) -> None:
        try:
            self._timer.setInterval(self._edit_interval_ms)
        except RuntimeError:
            pass
