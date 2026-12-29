"""Names shared by the tool schemas and the UI Automation service. No heavy imports."""

# Public action name -> pattern that provides it (used by the "action" search filter).
ACTION_PATTERN = {
    "invoke": "invoke",
    "set_checked": "toggle",
    "set_value": "value",
    "set_number": "range",
    "select": "selection_item",
    "expand": "expand",
    "collapse": "expand",
    "scroll_into_view": "scroll_item",
    "scroll": "scroll",
    "set_window": "window",
}
ACTIONS = [*ACTION_PATTERN, "choose", "focus"]
WAIT_STATES = [
    "exists", "gone", "enabled", "disabled", "checked", "unchecked", "selected", "expanded", "collapsed", "text",
    "window", "window_gone",
]  # fmt: skip
