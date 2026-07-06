"""Tool registry for `type: tool` workflow steps."""

from orchard.tools.calendar import create_calendar_event
from orchard.tools.files import search_files
from orchard.tools.mail import draft_email
from orchard.tools.reminders import create_reminder

REGISTRY = {
    "search_files": search_files,
    "create_calendar_event": create_calendar_event,
    "create_reminder": create_reminder,
    "draft_email": draft_email,
}

__all__ = ["REGISTRY", "search_files", "create_calendar_event", "create_reminder", "draft_email"]
