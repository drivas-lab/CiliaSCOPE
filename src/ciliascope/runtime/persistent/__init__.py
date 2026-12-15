"""The persistent inference worker: the parent-side worker, the child process it
keeps warm, and the message protocol between them.

This package imports nothing at package level; the child entry point must start
without numpy.
"""
