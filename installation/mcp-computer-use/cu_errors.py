"""Structured errors shared by the computer-use modules.

Every error carries a stable code, a short message and one concrete next step, so
a small local model can recover without rediscovering how the backend works.
"""

from __future__ import annotations

from typing import Any

NEXT_STEP: dict[str, str] = {
    "unsupported_pattern": "Use one of the listed actions. If none fits, focus the window and use physical input.",
    "element_stale": "Search again with computer_find_elements and use the new ref.",
    "element_disabled": "Find out why it is disabled (required field, modal dialog). Do not repeat the action.",
    "element_not_found": "Try a shorter name, drop the role filter, or read computer_ui_tree once.",
    "target_ambiguous": "Pick one candidate by its ref or hwnd.",
    "state_mismatch": "Read the current state and decide again.",
    "requires_foreground": "Call computer_focus_window with this hwnd, then repeat the call.",
    "focus_changed": "Nothing was sent. Prefer computer_element_action, which needs no focus. Otherwise focus the intended window by hwnd first.",
    "window_unavailable": "List windows again and use a current hwnd.",
    "blocked_by_modal": "Handle the listed dialog first, using its hwnd.",
    "capture_unsupported": "Use computer_ui_tree or computer_find_elements for this window instead.",
    "permission_denied": "Do not work around this. Ask the user to do this step.",
    "operation_timeout": "The app is slow or not responding. Wait, then retry this read once.",
    "outcome_unknown": "The action may have happened. Do NOT repeat it. Inspect the current state first.",
    "app_not_found": "Search with computer_find_apps using another name.",
    "launch_failed": "Report the failure. Do not try to start it, or type into it, through a shell.",
    "capture_stale": "Take a new screenshot and use its capture_id.",
    "approval_needed": "Nothing was done. Read the current state, then repeat the call. The user is asked if needed.",
    "invalid_argument": "Correct the argument. The same call will fail again.",
    "emergency_stop": "Stop all desktop work until the user clears the emergency stop.",
    "failsafe": "Stop. The user parked the pointer in the top-left corner.",
}


class ToolError(RuntimeError):
    def __init__(self, code: str, message: str, *, next_step: str | None = None, **extra: Any) -> None:
        super().__init__(message)
        self.code = code
        self.next_step = next_step or NEXT_STEP.get(code)
        self.extra = {k: v for k, v in extra.items() if v is not None}

    def payload(self) -> dict[str, Any]:
        out: dict[str, Any] = {"error": self.code, "message": str(self)}
        out.update(self.extra)
        if self.next_step:
            out["next"] = self.next_step
        return out
