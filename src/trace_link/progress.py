import sys
import time
from typing import Iterator, Optional, Sequence, TextIO, TypeVar

T = TypeVar("T")


def progress(items: Sequence[T], label: str, stream: Optional[TextIO] = None, interval: float = 0.1) -> Iterator[T]:
    """
    Yield each item and show "label: 45% (221/493)" on one line of stream, sys.stderr by default.

    The line changes at most once in each interval (seconds), and always after the first and the last item. When the
    stream is not a terminal, nothing is written, so log files do not change.
    """
    stream = sys.stderr if stream is None else stream
    if stream is None or not stream.isatty():
        yield from items
        return
    total = len(items)
    line_open = False
    last = 0.0
    try:
        for n, item in enumerate(items, 1):
            yield item
            now = time.monotonic()
            if n == 1 or n == total or now - last >= interval:
                stream.write(f"\r{label}: {100 * n // total}% ({n}/{total})")
                line_open = n < total
                if not line_open:
                    stream.write("\n")
                stream.flush()
                last = now
    finally:
        # Left early (an exception or a break): end the line, so that the next output starts on a new line.
        if line_open:
            stream.write("\n")
            stream.flush()
