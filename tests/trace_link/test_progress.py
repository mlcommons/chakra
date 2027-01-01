import io

import pytest
from chakra.src.trace_link.progress import progress


def test_a_terminal_shows_each_frame_and_ends_the_line(tty):
    assert list(progress(["a", "b", "c"], "Label", stream=tty, interval=0)) == ["a", "b", "c"]
    assert tty.getvalue() == "\rLabel: 33% (1/3)\rLabel: 66% (2/3)\rLabel: 100% (3/3)\n"


def test_frames_are_limited_to_one_in_each_interval(tty):
    assert list(progress(list("abcde"), "Label", stream=tty, interval=float("inf"))) == list("abcde")
    assert tty.getvalue() == "\rLabel: 20% (1/5)\rLabel: 100% (5/5)\n"


def test_a_stream_that_is_not_a_terminal_gets_nothing():
    stream = io.StringIO()
    assert list(progress(["a", "b", "c"], "Label", stream=stream, interval=0)) == ["a", "b", "c"]
    assert stream.getvalue() == ""


def test_an_exception_in_the_loop_ends_the_line(tty):
    def run_loop():
        for item in progress([1, 2, 3, 4, 5], "Label", stream=tty, interval=0):
            if item == 2:
                raise ValueError("item 2")

    with pytest.raises(ValueError, match="item 2"):
        run_loop()
    assert tty.getvalue() == "\rLabel: 20% (1/5)\n"


def test_a_loop_left_early_ends_the_line(tty):
    for item in progress([1, 2, 3, 4, 5], "Label", stream=tty, interval=0):
        if item == 2:
            break
    assert tty.getvalue() == "\rLabel: 20% (1/5)\n"


def test_no_items_write_nothing(tty):
    assert list(progress([], "Label", stream=tty)) == []
    assert tty.getvalue() == ""
