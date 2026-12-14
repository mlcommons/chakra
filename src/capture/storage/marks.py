# Copyright (c) 2026 Keysight Technologies, Inc.

"""
Generic marks: small events that hook code sends and listeners receive.

A mark has a kind (a string) and fields. ``enter`` and ``exit`` mark the
start and end of a region that has an integer ident. ``scope`` marks a
one-time fact with no ident. The hooks send marks. A listener, subscribed
elsewhere, decides what to do with them. This module knows no listener.
"""

from __future__ import annotations

import threading


class Listener:
    """Base class; each method does nothing by default."""

    def on_enter(self, kind: str, ident: int, fields: dict) -> None:
        pass

    def on_exit(self, kind: str, ident: int, fields: dict) -> None:
        pass

    def on_scope(self, kind: str, fields: dict) -> None:
        pass


# Copy on write: subscribe/unsubscribe build a new tuple under the lock and
# rebind the name. Senders read the tuple once and need no lock.
_listeners: tuple = ()
_lock = threading.Lock()


def subscribe(listener) -> None:
    """Add a listener. Does nothing if this same object is already subscribed."""
    global _listeners
    with _lock:
        if any(existing is listener for existing in _listeners):
            return
        _listeners = (*_listeners, listener)


def unsubscribe(listener) -> None:
    """Remove a listener. Does nothing if it is not subscribed."""
    global _listeners
    with _lock:
        _listeners = tuple(item for item in _listeners if item is not listener)


def enter(kind, ident, **fields) -> None:
    for listener in _listeners:
        listener.on_enter(kind, ident, fields)


# Shadows the builtin ``exit`` inside this module on purpose:
# callers write ``marks.exit(...)``.
def exit(kind, ident, **fields) -> None:
    for listener in _listeners:
        listener.on_exit(kind, ident, fields)


def scope(kind, **fields) -> None:
    for listener in _listeners:
        listener.on_scope(kind, fields)
