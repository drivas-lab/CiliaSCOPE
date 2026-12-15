"""Qt-free render state for the sample-loader section."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LoadActionViewState:
    text: str
    tooltip: str


@dataclass(frozen=True)
class LoadActionsViewState:
    new_run: LoadActionViewState
    load_prior_run: LoadActionViewState
    other_sources: LoadActionViewState
    load_files: LoadActionViewState
    reopen_package: LoadActionViewState


@dataclass(frozen=True)
class SampleLoaderViewState:
    load_actions: LoadActionsViewState


def default_sample_loader_view_state() -> SampleLoaderViewState:
    return SampleLoaderViewState(
        load_actions=LoadActionsViewState(
            new_run=LoadActionViewState(
                text="New run…",
                tooltip="Open a folder of images under a name you give it.",
            ),
            load_prior_run=LoadActionViewState(
                text="Load prior run…",
                tooltip="Open a run this workspace already holds.",
            ),
            other_sources=LoadActionViewState(
                text="Other ways to open…",
                tooltip="Open image files, or an image saved for training.",
            ),
            load_files=LoadActionViewState(
                text="Open image files…",
                tooltip="Pick one image's TIFF files; its other channels are found automatically.",
            ),
            reopen_package=LoadActionViewState(
                text="Open saved annotation folder…",
                tooltip="Continue a single image saved for training.",
            ),
        ),
    )
