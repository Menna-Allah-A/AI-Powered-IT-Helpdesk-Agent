"""Tests for the TicketDraft extraction (src/tools/ticket_draft.py).

The behaviour of the draft and of the Coordinator's ticket tools is pinned by
test_stage2b_golden.py. These tests cover what the extraction itself adds:
the old import paths still work and give the SAME objects, the new module
does not need LlamaIndex, and drafts stay independent of the Coordinator's
module-level draft.
"""

import subprocess
import sys
from pathlib import Path

import src.agents.coordinator_agent as coordinator_agent
import src.agents.ticket_agent as ticket_agent
import src.tools.ticket_draft as ticket_draft_module
from src.tools.ticket_draft import FIELD_VALIDATORS, TicketDraft

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Backward-compatible imports
# ---------------------------------------------------------------------------

def test_old_import_paths_give_the_same_objects_as_the_new_module():
    assert coordinator_agent.TicketDraft is ticket_draft_module.TicketDraft
    assert coordinator_agent.FIELD_VALIDATORS is ticket_draft_module.FIELD_VALIDATORS


def test_the_old_from_import_style_still_works():
    namespace = {}

    exec(
        "from src.agents.coordinator_agent import "
        "TicketDraft, FIELD_VALIDATORS, YES_WORDS, ticket_draft, "
        "begin_user_turn, ensure_summary_shown, create_coordinator_agent",
        namespace,
    )

    assert namespace["TicketDraft"] is TicketDraft
    assert namespace["FIELD_VALIDATORS"] is FIELD_VALIDATORS
    assert namespace["ticket_draft"] is coordinator_agent.ticket_draft


def test_the_class_now_lives_in_the_new_module():
    assert TicketDraft.__module__ == "src.tools.ticket_draft"


def test_the_module_level_draft_is_still_created_in_the_coordinator_module():
    # One shared draft, owned by the Coordinator module. The new module must
    # not create a second one.
    assert isinstance(coordinator_agent.ticket_draft, TicketDraft)
    assert not hasattr(ticket_draft_module, "ticket_draft")
    assert not hasattr(ticket_draft_module, "begin_user_turn")
    assert not hasattr(ticket_draft_module, "ensure_summary_shown")


# ---------------------------------------------------------------------------
# FIELD_VALIDATORS
# ---------------------------------------------------------------------------

def test_field_validators_keep_their_order_and_functions():
    assert list(FIELD_VALIDATORS) == [
        "employee_id", "issue_description", "category", "priority",
    ]
    assert FIELD_VALIDATORS["employee_id"] is ticket_agent.validate_employee_id
    assert FIELD_VALIDATORS["issue_description"] is ticket_agent.validate_issue_description
    assert FIELD_VALIDATORS["category"] is ticket_agent.validate_category
    assert FIELD_VALIDATORS["priority"] is ticket_agent.validate_priority


def test_a_drafts_fields_follow_the_validators():
    assert list(TicketDraft().fields) == list(FIELD_VALIDATORS)


# ---------------------------------------------------------------------------
# Independence
# ---------------------------------------------------------------------------

def test_a_new_draft_is_independent_of_the_coordinators_module_level_draft(draft):
    shared_before = (dict(draft.fields), draft.summary_turn, draft.turn, draft.last_message)
    own = TicketDraft()

    own.fields.update(
        employee_id="EMP622",
        issue_description="My laptop keeps shutting down",
        category="Hardware",
        priority="High",
    )
    own.turn = 3
    own.last_message = "yes"
    own.summary_turn = 2
    own.reset()
    own.turn = 4

    assert (dict(draft.fields), draft.summary_turn, draft.turn, draft.last_message) == shared_before
    assert own.fields == {name: None for name in FIELD_VALIDATORS}
    assert (own.summary_turn, own.turn, own.last_message) == (None, 4, "yes")


def test_reset_on_one_draft_does_not_change_another():
    first, second = TicketDraft(), TicketDraft()
    first.fields["priority"] = "High"
    second.fields["priority"] = "Low"
    second.summary_turn = 5

    first.reset()

    assert first.fields["priority"] is None
    assert second.fields["priority"] == "Low"
    assert second.summary_turn == 5


# ---------------------------------------------------------------------------
# Framework independence
# ---------------------------------------------------------------------------

def test_the_new_module_does_not_import_llamaindex():
    code = (
        "import sys\n"
        "import src.tools.ticket_draft\n"
        "loaded = sorted(m for m in sys.modules if m.split('.')[0] == 'llama_index')\n"
        "print(loaded)\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT, capture_output=True, text=True, check=True,
    )

    assert result.stdout.strip() == "[]"
