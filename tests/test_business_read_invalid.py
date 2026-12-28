"""A business read that fails is not a record that says nothing.

The live stack answered "سياسة الاسترجاع مش مسجلة عندي" on a store that records a policy, because the business
read came back INVALID and every reader took the missing value as an empty record. These two assertions keep the
two apart: the failure is logged as INVALID, and no reply built from it claims what her shop does or does not hold.
"""
import logging
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools")]

from test_live_readout_conversation import her_store, send


def _invalid_store():
    """Her real store with the one field typed wrong, which is what made get_business_info come back INVALID."""
    h = her_store()
    settings = dict(h.backend.business_info[1]["settings"])
    # A fee that is not a number at all: a NUMBER is now read as its decimal string (and logged), because a shape
    # change on money must not turn every reply into "can't verify". What is still refused is a value that cannot
    # be a price, and this test needs a genuinely invalid record to keep the INVALID path covered.
    settings["deliveryFee"] = "fifty"
    settings["returnPolicy"] = "الاسترجاع خلال 14 يوم بشرط إن المنتج بحالته."
    h.backend.business_info[1]["settings"] = settings
    return h


def test_a_failed_business_read_is_logged_as_invalid(caplog):
    h = _invalid_store()
    with caplog.at_level(logging.ERROR):
        send(h, "الاسترجاع ازاي؟")
    logged = [record.getMessage() for record in caplog.records if record.levelno >= logging.ERROR]
    assert any("business_read status=invalid" in line for line in logged), logged


def test_a_failed_read_never_claims_her_record_is_empty():
    h = _invalid_store()
    for message in ("الاسترجاع ازاي؟", "لو المقاس مش عاجبني ارجعه؟"):
        reply = send(h, message)["reply"]
        assert "مش مسجلة" not in reply and "مش مسجل" not in reply, (message, reply)
        assert "مش قادر أتأكد من السجل" in reply, (message, reply)


def test_a_number_for_the_fee_is_read_as_its_decimal_string_and_logged(caplog):
    """A shape change on money must not blank the whole record: a number becomes its decimal string, the amount is
    unchanged, and it is logged with the business id so a real change is seen rather than absorbed."""
    from app.schemas.backend import PublicBusinessSettings
    with caplog.at_level(logging.WARNING):
        settings = PublicBusinessSettings(businessId="00000001-0000-4000-8000-000000000001",
                                          deliveryEnabled=True, deliveryFee=50)
    assert str(settings.deliveryFee) == "50.00"
    logged = [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]
    assert any("00000001-0000-4000-8000-000000000001" in line and "50" in line for line in logged), logged
