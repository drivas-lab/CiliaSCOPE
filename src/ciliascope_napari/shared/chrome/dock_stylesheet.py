"""Shared Qt stylesheet for CiliaSCOPE dock widgets."""

from __future__ import annotations

from qtpy.QtWidgets import (
    QFrame,
    QGroupBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QToolButton,
    QWidget,
)

from ciliascope_napari.shared.chrome import visual_tokens as tokens
from ciliascope_napari.shared.chrome.theme_colors import (
    banner_colors_for_theme,
    text_colors_for_theme,
    ReviewRowColors,
    review_row_colors_for_theme,
)

BUTTON_ROLES = frozenset(("primary", "secondary", "destructive"))
# ``error`` is the heading of a failed or refused result outside a banner:
# the theme's error red at full strength. ``warning`` is paler, tuned to be
# read on the warning banner's fill.
STATUS_TIERS = frozenset(("warning", "error", "success", "neutral", "idle"))
# Frame tiers the inline-banner stylesheet paints. ``warning`` is the
# refusal/blocked strip; ``neutral`` is a quiet informational strip that
# borrows the section-group border with no alarm color. Each name is also
# a valid status-text tier, so a banner's message follows its frame tier.
BANNER_TIERS = frozenset(("warning", "neutral"))


def dock_stylesheet(
    *,
    section_header_text: str | None = None,
    muted_text: str | None = None,
    subdued_text: str | None = None,
    placeholder_text: str | None = None,
    body_font_size: str | None = None,
    section_title_background: str | None = None,
    warning_banner_bg: str | None = None,
    warning_banner_text: str | None = None,
    error_text: str | None = None,
    success_text: str | None = None,
    table_background: str | None = None,
    table_alternate_background: str | None = None,
    table_header_background: str | None = None,
    review_rows: ReviewRowColors | None = None,
) -> str:
    """Return the dock stylesheet applied across the Workbench dock."""

    theme_colors = text_colors_for_theme("dark")
    banner_colors = banner_colors_for_theme("dark")
    section_header_text = section_header_text or theme_colors.foreground
    muted_text = muted_text or theme_colors.muted
    subdued_text = subdued_text or theme_colors.subdued
    placeholder_text = placeholder_text or theme_colors.placeholder
    body_font_size = body_font_size or theme_colors.body_font_size
    section_title_background = (
        section_title_background or tokens.section_group_title_background
    )
    warning_banner_bg = warning_banner_bg or banner_colors.warning_bg
    warning_banner_text = warning_banner_text or banner_colors.warning_text
    error_text = error_text or banner_colors.error_text
    success_text = success_text or banner_colors.success_text
    table_background = table_background or tokens.section_group_title_background
    table_alternate_background = (
        table_alternate_background or tokens.review_queue_row_background
    )
    table_header_background = (
        table_header_background or tokens.review_queue_state_pill_background
    )
    review_rows = review_rows or review_row_colors_for_theme("dark")
    button_padding = (
        f"{tokens.button_padding_vertical_px}px "
        f"{tokens.button_padding_horizontal_px}px"
    )
    section_title_padding = (
        f"{tokens.section_title_padding_vertical_px}px "
        f"{tokens.section_title_padding_horizontal_px}px"
    )
    section_group_padding = (
        f"{tokens.section_group_padding_top_px}px "
        f"{tokens.section_group_padding_horizontal_px}px "
        f"{tokens.section_group_padding_bottom_px}px "
        f"{tokens.section_group_padding_horizontal_px}px"
    )
    hint_card_padding = (
        f"{tokens.hint_card_padding_vertical_px}px "
        f"{tokens.hint_card_padding_horizontal_px}px"
    )
    warning_banner_padding = (
        f"{tokens.warning_banner_padding_vertical_px}px "
        f"{tokens.warning_banner_padding_horizontal_px}px"
    )
    invalid_input_padding = (
        f"{tokens.input_invalid_padding_vertical_px}px "
        f"{tokens.input_invalid_padding_horizontal_px}px"
    )
    return f"""
QPushButton[role="primary"] {{
    background-color: {tokens.primary_button_bg};
    color: {tokens.primary_button_fg};
    border: 1px solid {tokens.primary_button_bg};
    border-radius: {tokens.button_radius_px}px;
    font-weight: 600;
    padding: {button_padding};
}}
QPushButton[role="primary"]:hover {{
    background-color: {tokens.primary_button_hover_bg};
    border-color: {tokens.primary_button_hover_bg};
}}
QPushButton[role="primary"]:pressed {{
    background-color: {tokens.primary_button_pressed_bg};
    border-color: {tokens.primary_button_pressed_bg};
}}
QPushButton[role="secondary"] {{
    background-color: transparent;
    border: 1px solid {tokens.secondary_button_outline};
    border-radius: {tokens.button_radius_px}px;
    padding: {button_padding};
}}
QPushButton[role="secondary"]:hover {{
    background-color: {tokens.secondary_button_hover_bg};
}}
QPushButton[role="secondary"]:pressed {{
    background-color: {tokens.secondary_button_pressed_bg};
    color: {tokens.secondary_button_pressed_fg};
}}
QPushButton[role="destructive"] {{
    background-color: transparent;
    border: 1px solid {tokens.destructive_button_outline};
    border-radius: {tokens.button_radius_px}px;
    padding: {button_padding};
}}
QPushButton[role="destructive"]:hover {{
    background-color: {tokens.destructive_button_hover_bg};
}}
QPushButton[role="destructive"]:pressed {{
    background-color: {tokens.destructive_button_pressed_bg};
    color: {tokens.destructive_button_pressed_fg};
}}
QPushButton[role="primary"]:focus,
QPushButton[role="secondary"]:focus,
QPushButton[role="destructive"]:focus {{
    outline: none;
    border: 1px solid {tokens.button_focus_outline};
}}
QPushButton[role="primary"]:disabled,
QPushButton[role="secondary"]:disabled,
QPushButton[role="destructive"]:disabled {{
    background-color: transparent;
    color: {subdued_text};
    border-color: {tokens.disabled_button_ghost};
}}
QCheckBox:disabled,
QRadioButton:disabled {{
    color: {subdued_text};
}}
QPushButton[compactActionText="true"] {{
    font-size: {tokens.compact_action_button_font_size_px}px;
}}
QToolButton[foldoutHeader="true"] {{
    font-size: {_button_font_size(body_font_size)};
}}
QCheckBox#cohortAnalysisEdgeCheckbox::indicator {{
    width: {tokens.checkbox_indicator_size_px}px;
    height: {tokens.checkbox_indicator_size_px}px;
    border: 1px solid {tokens.secondary_button_outline};
    border-radius: {tokens.checkbox_indicator_radius_px}px;
    background-color: transparent;
    image: none;
}}
QCheckBox#cohortAnalysisEdgeCheckbox::indicator:checked {{
    background-color: {tokens.primary_button_bg};
    border-color: {tokens.primary_button_bg};
}}
QGroupBox[sectionHeader="true"]::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: {tokens.section_title_left_px}px;
    top: {tokens.section_title_top_px}px;
    color: {section_header_text};
    background-color: {section_title_background};
    padding: {section_title_padding};
}}
QGroupBox[sectionHeader="true"] {{
    border: 1px solid {tokens.section_group_border};
    border-radius: {tokens.section_group_radius_px}px;
    margin-top: {tokens.section_group_margin_top_px}px;
    padding: {section_group_padding};
    font-size: {tokens.section_header_font_size_px}px;
    font-weight: {tokens.section_header_font_weight};
}}
QGroupBox[ciliascope_disclosure="true"]::indicator,
QGroupBox[ciliascope_disclosure="true"]::indicator:checked,
QGroupBox[ciliascope_disclosure="true"]::indicator:unchecked,
QGroupBox[ciliascope_disclosure="true"]::indicator:hover {{
    width: 0px;
    height: 0px;
    padding: 0px;
    margin: 0px;
    border: none;
    background: transparent;
    image: none;
}}
QGroupBox[sectionHeader="true"][ciliascope_folded="true"] {{
    padding-top: 0px;
    padding-bottom: 0px;
}}
QLineEdit:disabled,
QComboBox:disabled,
QAbstractSpinBox:disabled {{
    color: {subdued_text};
}}
QLineEdit,
QComboBox,
QAbstractSpinBox {{
    placeholder-text-color: {placeholder_text};
}}
QAbstractSpinBox[ciliascope_placeholder="true"] {{
    color: {placeholder_text};
    font-style: italic;
}}
QLineEdit {{
    font-size: {body_font_size};
}}
QLabel[ciliascope_run_name="true"],
QLineEdit[ciliascope_run_name="true"] {{
    font-size: {tokens.run_name_font_size_px}px;
    font-weight: {tokens.run_name_font_weight};
}}
QGroupBox[sectionHeader="true"][sectionCompactTop="true"] {{
    padding-top: {tokens.field_gap_px}px;
}}
QGroupBox[sectionHeader="true"][sectionInner="true"] {{
    border: none;
    margin-top: 0px;
    padding: {tokens.field_gap_px}px 0px 0px 0px;
    font-size: {tokens.subsection_caption_font_size_px}px;
    font-weight: {tokens.subsection_caption_font_weight};
}}
QGroupBox[sectionHeader="true"][sectionInner="true"]::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 0px;
    top: 0px;
    color: {muted_text};
    background-color: transparent;
    padding: 0px;
}}
QLabel[provenance="true"] {{
    color: {tokens.provenance_suffix_color};
    font-size: {tokens.provenance_suffix_font_size_px}px;
}}
QLabel[subsection_caption="true"] {{
    color: {muted_text};
    font-size: {tokens.subsection_caption_font_size_px}px;
    font-weight: {tokens.subsection_caption_font_weight};
}}
QFrame[role="hint"] {{
    background-color: {tokens.hint_card_bg};
    border: none;
    border-left: 3px solid {tokens.hint_card_accent};
    border-radius: 0px;
    padding: {hint_card_padding};
}}
QLabel#hintCardText {{
    color: {tokens.hint_card_text};
    font-style: italic;
}}
QLabel#multiInstanceSplitHint {{
    color: {muted_text};
    font-style: italic;
}}
QFrame[ciliascope_banner_tier="warning"] {{
    background-color: {warning_banner_bg};
    border: 1px solid {tokens.warning_banner_border};
    border-radius: {tokens.warning_banner_radius_px}px;
    padding: {warning_banner_padding};
}}
QFrame[ciliascope_banner_tier="neutral"] {{
    background-color: {section_title_background};
    border: 1px solid {tokens.section_group_border};
    border-radius: {tokens.warning_banner_radius_px}px;
    padding: {warning_banner_padding};
}}
QLineEdit[ciliascope_input_state="invalid"] {{
    border: 1px solid {tokens.warning_red_orange};
    border-radius: {tokens.input_invalid_radius_px}px;
    padding: {invalid_input_padding};
}}
QLabel[ciliascope_status_tier="warning"] {{
    color: {warning_banner_text};
}}
QLabel[ciliascope_status_tier="error"] {{
    color: {error_text};
}}
QLabel[ciliascope_status_tier="success"] {{
    color: {success_text};
}}
QLabel[ciliascope_status_tier="neutral"] {{
    color: {section_header_text};
}}
QLabel[ciliascope_status_tier="idle"] {{
    color: {muted_text};
}}
QLabel[ciliascope_text_role="helper"] {{
    font-size: {tokens.warning_banner_helper_font_size_px}px;
}}
QTableWidget {{
    background-color: {table_background};
    alternate-background-color: {table_alternate_background};
    color: {section_header_text};
    gridline-color: {tokens.section_group_border};
    selection-background-color: {tokens.secondary_button_pressed_bg};
    selection-color: {tokens.secondary_button_pressed_fg};
}}
QTableWidget::item {{
    padding: {tokens.dense_row_gap_px}px {tokens.control_gap_px}px;
}}
QHeaderView::section {{
    background-color: {table_header_background};
    color: {section_header_text};
    border: 1px solid {tokens.section_group_border};
    padding: {tokens.dense_row_gap_px}px {tokens.control_gap_px}px;
}}
QTableWidget#folderSummaryTable::item,
QTableWidget#folderSummaryTable QHeaderView::section,
QTableWidget#perObjectTable::item,
QTableWidget#perObjectTable QHeaderView::section {{
    padding: {tokens.dense_row_gap_px}px 1px;
}}
QFrame#reviewQueueRow {{
    background: {review_rows.background};
    border: 1px solid {review_rows.border};
    border-radius: 4px;
}}
QFrame#reviewQueueRow:hover {{
    background: {review_rows.hover_background};
}}
QFrame#reviewQueueRow[selected="true"] {{
    border: 1px solid {tokens.review_queue_row_selected_border};
}}
QLabel#reviewQueueTitle {{
    background: transparent;
    color: {review_rows.text};
    font-weight: 600;
}}
QLabel#reviewQueueSecondary {{
    background: transparent;
    color: {review_rows.text};
}}
QLabel#reviewQueueState {{
    background: {review_rows.pill_background};
    border: 1px solid {review_rows.pill_border};
    border-radius: 4px;
    color: {review_rows.text};
    padding: 1px 5px;
}}
QWidget#annotateEditContextBar[selection_bar_active="true"] {{
    background: {review_rows.background};
    border: 1px solid {tokens.review_queue_row_selected_border};
    border-radius: {tokens.section_group_radius_px}px;
}}
QWidget[ciliascope_result_block="true"] {{
    background-color: transparent;
    border: none;
    color: {section_header_text};
    selection-background-color: {tokens.secondary_button_pressed_bg};
    selection-color: {tokens.secondary_button_pressed_fg};
    padding: 0px;
}}
""".strip()


def apply_dock_stylesheet(
    widget: QWidget,
    *,
    theme_name: str | None = None,
) -> None:
    theme_colors = (
        text_colors_for_theme(theme_name) if theme_name is not None else None
    )
    banner_colors = (
        banner_colors_for_theme(theme_name) if theme_name is not None else None
    )
    section_header_text = (
        theme_colors.foreground if theme_colors is not None else None
    )
    muted_text = theme_colors.muted if theme_colors is not None else None
    subdued_text = theme_colors.subdued if theme_colors is not None else None
    placeholder_text = (
        theme_colors.placeholder if theme_colors is not None else None
    )
    body_font_size = (
        theme_colors.body_font_size if theme_colors is not None else None
    )
    section_title_background = (
        theme_colors.background if theme_colors is not None else None
    )
    light_table_background = (
        theme_colors.background
        if theme_name == "light" and theme_colors is not None
        else None
    )
    light_table_alternate_background = (
        "rgba(106, 115, 128, 0.12)" if theme_name == "light" else None
    )
    light_table_header_background = (
        "rgba(106, 115, 128, 0.16)" if theme_name == "light" else None
    )
    for group in widget.findChildren(QGroupBox):
        # Preserve any sectionInner property that the section's own
        # constructor set; ``style_section_group`` only writes the
        # sectionHeader marker so an inner-section QGroupBox retains
        # its caption-style override after this sweep.
        if group.property("sectionHeader") is not True:
            style_section_group(group)
        if bool(group.property("sectionInner")):
            _apply_inner_section_stylesheet(
                group,
                caption_color=muted_text or tokens.subsection_caption_color,
                body_font_size=body_font_size,
            )
    widget.setStyleSheet(
        dock_stylesheet(
            section_header_text=section_header_text,
            muted_text=muted_text,
            subdued_text=subdued_text,
            placeholder_text=placeholder_text,
            body_font_size=body_font_size,
            section_title_background=section_title_background,
            warning_banner_bg=(
                banner_colors.warning_bg if banner_colors is not None else None
            ),
            warning_banner_text=(
                banner_colors.warning_text if banner_colors is not None else None
            ),
            error_text=(
                banner_colors.error_text if banner_colors is not None else None
            ),
            success_text=(
                banner_colors.success_text if banner_colors is not None else None
            ),
            table_background=light_table_background,
            table_alternate_background=light_table_alternate_background,
            table_header_background=light_table_header_background,
            review_rows=(
                review_row_colors_for_theme(theme_name)
                if theme_name is not None
                else None
            ),
        )
    )


def set_button_role(button: QPushButton, role: str) -> QPushButton:
    if role not in BUTTON_ROLES:
        raise ValueError(f"unknown button role {role!r}")
    button.setProperty("role", role)
    button.style().unpolish(button)
    button.style().polish(button)
    button.update()
    return button


def set_status_tier(label: QLabel, tier: str) -> QLabel:
    """Assign a shared status-text tier to a label and re-polish it."""

    if tier not in STATUS_TIERS:
        raise ValueError(f"unknown status tier {tier!r}")
    label.setProperty("ciliascope_status_tier", tier)
    label.style().unpolish(label)
    label.style().polish(label)
    label.update()
    return label


def style_section_group(group: QGroupBox) -> QGroupBox:
    """Mark a QGroupBox as a top-level dock section.

    The shared dock stylesheet draws a 1 px border, integrated title bar,
    and consistent padding around any QGroupBox carrying the
    ``sectionHeader`` property. The title text is preserved as the
    constructor passed it; top-level sections use title/sentence case
    so the visual ramp from section header to sub-section caption to
    field label reads as three distinct ranks at the dock width floor.
    """

    group.setProperty("sectionHeader", True)
    return group


_INNER_SECTION_QSS = (
    "QGroupBox[sectionHeader=\"true\"][sectionInner=\"true\"] {{"
    " border: none;"
    " margin-top: 0px;"
    " padding: {field_gap}px 0px 0px 0px;"
    " font-size: {caption_size};"
    " font-weight: {caption_weight};"
    "}}"
    "QGroupBox[sectionHeader=\"true\"][sectionInner=\"true\"]::title {{"
    " subcontrol-origin: margin;"
    " subcontrol-position: top left;"
    " left: 0px;"
    " top: 0px;"
    " color: {caption_color};"
    " background-color: transparent;"
    " padding: 0px;"
    "}}"
)


def _apply_inner_section_stylesheet(
    group: QGroupBox,
    *,
    caption_color: str,
    body_font_size: str | None = None,
) -> None:
    # A control group's title heads buttons and fields and is set at the
    # buttons' size; every other inner section keeps the smaller caption size.
    if bool(group.property("sectionControlGroup")):
        caption_size = _button_font_size(
            body_font_size or text_colors_for_theme("dark").body_font_size
        )
    else:
        caption_size = f"{tokens.subsection_caption_font_size_px}px"
    group.setStyleSheet(
        _INNER_SECTION_QSS.format(
            field_gap=tokens.field_gap_px,
            caption_color=caption_color,
            caption_size=caption_size,
            caption_weight=tokens.subsection_caption_font_weight,
        )
    )


def _button_font_size(theme_font_size: str) -> str:
    """The size napari's stylesheet sets push buttons at: the theme size plus one.

    napari derives its ``QPushButton``, ``QLabel`` and ``QGroupBox`` rules
    from the theme's ``font_size`` increased by one unit (9pt themes give
    10pt buttons).
    """

    text = theme_font_size.strip()
    for unit in ("pt", "px"):
        if text.endswith(unit):
            try:
                return f"{float(text[: -len(unit)]) + 1:g}{unit}"
            except ValueError:
                break
    raise ValueError(f"theme font size {theme_font_size!r} is not in pt or px")


def style_inner_section(group: QGroupBox) -> QGroupBox:
    """Mark a QGroupBox as a nested sub-section inside a top-level box.

    Use for a grouping that is logically a sub-section rather than its own
    scientific surface. The border is dropped so the cluster reads as
    caption-plus-spacing inside the parent box, while the group box keeps
    its widget interface (``setVisible``, ``setCheckable``, ``toggled``) so
    it can still drive disclosure.

    Two Qt behaviours shape the implementation. ``setFlat(True)`` is the
    engine-level switch that drops the frame independent of any QSS
    cascade, but on its own it leaves the title at section-header weight,
    so a per-widget stylesheet pins the title to the caption ramp. And the
    font declarations sit on the ``QGroupBox[sectionInner="true"]`` rule
    rather than the ``::title`` subcontrol, because Qt paints the
    integrated title with the widget's resolved font and ignores a
    ``font-size`` set on ``::title``; napari's dark stylesheet sets
    ``QGroupBox { font-size: 13pt; }`` application-wide, which the title
    inherits unless the more specific rule overrides it.
    """

    group.setProperty("sectionHeader", True)
    group.setProperty("sectionInner", True)
    group.setFlat(True)
    _apply_inner_section_stylesheet(
        group,
        caption_color=tokens.subsection_caption_color,
    )
    return group


def style_control_group(group: QGroupBox) -> QGroupBox:
    """Mark a QGroupBox as an inner section that heads buttons and fields.

    It is drawn as :func:`style_inner_section` draws any inner section,
    unframed with a muted medium-weight title, but the title is set at the
    size of the buttons below it, the size of a review tab's other headings
    and fold-out headers (see :func:`style_foldout_header`). At the caption
    size it read smaller than the controls it names.
    """

    group.setProperty("sectionControlGroup", True)
    return style_inner_section(group)


def style_foldout_header(button: QToolButton) -> QToolButton:
    """Mark the arrow button that folds a sub-section open or shut.

    Its text is set at the size napari draws push buttons, the size of the
    control-group titles beside it; napari gives tool buttons the smaller
    theme base size.
    """

    button.setProperty("foldoutHeader", True)
    _repolish(button)
    return button


def set_input_invalid(line_edit: QLineEdit, invalid: bool) -> QLineEdit:
    """Flag a QLineEdit as semantically invalid; re-polishes the widget."""

    state = "invalid" if invalid else ""
    if line_edit.property("ciliascope_input_state") == state:
        return line_edit
    line_edit.setProperty("ciliascope_input_state", state)
    line_edit.style().unpolish(line_edit)
    line_edit.style().polish(line_edit)
    line_edit.update()
    return line_edit


def _repolish(widget: QWidget) -> None:
    """Re-run the Qt style pass so a changed dynamic property takes effect."""

    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()


def set_banner_tier(frame: QFrame, tier: str) -> QFrame:
    """Assign an inline-banner frame tier and re-polish the frame."""

    if tier not in BANNER_TIERS:
        raise ValueError(f"unknown banner tier {tier!r}")
    frame.setProperty("ciliascope_banner_tier", tier)
    _repolish(frame)
    return frame


def set_hint_role(frame: QFrame) -> QFrame:
    """Mark a frame as a hint card so the ``role="hint"`` stylesheet applies."""

    frame.setProperty("role", "hint")
    _repolish(frame)
    return frame


def set_compact_action_text(button: QPushButton) -> QPushButton:
    """Shrink a button's label to the compact action-text size and re-polish."""

    button.setProperty("compactActionText", True)
    _repolish(button)
    return button
