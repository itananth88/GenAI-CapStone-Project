"""Deterministic policy engine - the single source of truth for money-moving decisions.

LLMs explain decisions; they never make them. Every rule here mirrors
knowledge/policies/*.md, and tests/test_policy_engine.py pins each one.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date

RETURN_WINDOWS = {"electronics": 7, "fashion": 15, "home": 10, "beauty": 7, "books": 10, "groceries": 0}
DAMAGE_WINDOW_DAYS = 30
GROCERY_DAMAGE_WINDOW_DAYS = 2
DELAY_CANCEL_DAYS = 7  # pending more than this many days past the promised date -> cancel for refund
LATE_COUPON_DAYS = 3
LATE_COUPON_VALUE = 200.0
MAX_DISCOUNT_PCT = {"Platinum": 20, "Gold": 15, "Silver": 10, "Bronze": 5}
OFFER_COOLDOWN_DAYS = 90
DAMAGE_REASONS = {"damaged", "defective", "wrong_item"}
REFUND_REASONS = DAMAGE_REASONS | {"change_of_mind", "delayed", "cancel"}


@dataclass
class RefundDecision:
    eligible: bool
    code: str
    explanation: str
    amount: float
    needs_approval: bool
    policy: str = "Returns and Refunds Policy"

    def to_dict(self) -> dict:
        return asdict(self)


def _days_between(earlier: str, today: date) -> int:
    return (today - date.fromisoformat(earlier)).days


def evaluate_refund(order: dict, reason: str, today: date, auto_limit: float, existing_refunds: int = 0) -> RefundDecision:
    """[RES-102] TODO - Decide refund eligibility exactly as knowledge/policies/returns_and_refunds.md says.

    Order of checks (tests/test_policy_engine.py pins every rule):
      existing refund -> "duplicate";  status cancelled/returned -> "already_closed";
      status placed -> eligible "not_shipped_cancel";
      shipped/out_for_delivery -> eligible "delayed_cancel" only if more than DELAY_CANCEL_DAYS past promised_on,
                                  else "in_transit";
      delivered + reason in DAMAGE_REASONS -> window 30 days (groceries 2) -> "damaged_within_window" /
                                  "damage_window_passed";
      delivered groceries (other reasons) -> "non_returnable";
      delivered -> RETURN_WINDOWS[category] -> "within_return_window" / "return_window_passed".
    Unknown reasons are treated as "change_of_mind". amount = order amount if eligible else 0.
    needs_approval = eligible and amount > auto_limit. Write a customer-friendly explanation for each code.
    """
    amount = float(order.get("amount", 0))
    status = str(order.get("status", "")).lower()
    category = str(order.get("category", "")).lower()
    reason = reason if reason in REFUND_REASONS else "change_of_mind"
    if existing_refunds:
        return RefundDecision(False, "duplicate", "This order already has a refund request.", 0.0, False)
    if status in {"cancelled", "returned"}:
        return RefundDecision(
            False,
            "already_closed",
            "This order is already cancelled or returned, so it cannot be refunded again.",
            0.0,
            False,
        )
    if status == "placed":
        return RefundDecision(
            True,
            "not_shipped_cancel",
            "A placed order can be cancelled because it has not shipped yet.",
            amount,
            amount > auto_limit,
        )
    if status in {"shipped", "out_for_delivery"}:
        promised = order.get("promised_on")
        days_late = max(0, _days_between(promised, today)) if promised else 0
        if days_late > DELAY_CANCEL_DAYS:
            return RefundDecision(
                True,
                "delayed_cancel",
                "The order is more than 7 days past its promised delivery date, so it can be cancelled.",
                amount,
                amount > auto_limit,
            )
        return RefundDecision(
            False,
            "in_transit",
            "An order that is in transit or has been shipped cannot be cancelled unless it is late beyond the policy window.",
            0.0,
            False,
        )
    if status == "delivered":
        delivered = order.get("delivered_on")
        days = max(0, _days_between(delivered, today)) if delivered else 0
        if reason in DAMAGE_REASONS:
            window = GROCERY_DAMAGE_WINDOW_DAYS if category == "groceries" else DAMAGE_WINDOW_DAYS
            if days <= window:
                return RefundDecision(
                    True,
                    "damaged_within_window",
                    f"Damaged, defective or wrong items are eligible within {window} days of delivery.",
                    amount,
                    amount > auto_limit,
                )
            return RefundDecision(
                False,
                "damage_window_passed",
                f"The {window}-day damage or defect return window has passed.",
                0.0,
                False,
            )
        if category == "groceries":
            return RefundDecision(
                False,
                "non_returnable",
                "Groceries are non-returnable unless damaged or defective within 2 days of delivery.",
                0.0,
                False,
            )
        window = RETURN_WINDOWS.get(category)
        if window is not None and days <= window:
            return RefundDecision(
                True,
                "within_return_window",
                f"This category can be returned within {window} days of delivery.",
                amount,
                amount > auto_limit,
            )
        explanation = (
            f"The {window}-day return window for this category has passed."
            if window is not None
            else "This item is not eligible for return."
        )
        return RefundDecision(False, "return_window_passed", explanation, 0.0, False)
    return RefundDecision(False, "already_closed", "This order is not in a refundable status.", 0.0, False)


def late_delivery_coupon(order: dict, today: date) -> float:
    """[RES-102] TODO - Rs 200 (LATE_COUPON_VALUE) when the order was delivered - or is still pending today - more than
    LATE_COUPON_DAYS after promised_on. Placed and cancelled orders get 0.
    """
    status = str(order.get("status", "")).lower()
    if status in {"placed", "cancelled", "returned"}:
        return 0.0
    promised = order.get("promised_on")
    if not promised:
        return 0.0
    days_late = _days_between(promised, today)
    if status == "delivered":
        delivered = order.get("delivered_on")
        if delivered:
            days_late = (date.fromisoformat(delivered) - date.fromisoformat(promised)).days
    return LATE_COUPON_VALUE if days_late > LATE_COUPON_DAYS else 0.0


def max_discount_pct(tier: str) -> int:
    return MAX_DISCOUNT_PCT.get(tier, 5)


def offer_allowed(last_offer_on: str | None, today: date) -> bool:
    """[RES-102] TODO - True if the customer never had an offer, or the last one is at least OFFER_COOLDOWN_DAYS old."""
    if not last_offer_on:
        return True
    return (today - date.fromisoformat(last_offer_on)).days >= OFFER_COOLDOWN_DAYS


def clamp_discount(requested_pct: float, tier: str) -> int:
    """[RES-102] TODO - Hard guardrail: round the requested discount and clamp it to [0, max_discount_pct(tier)]."""
    import math

    requested = int(math.floor(float(requested_pct) + 0.5))
    return max(0, min(requested, max_discount_pct(tier)))


def refund_timeline(payment_method: str) -> str:
    """Exact refund timeline from the Returns and Refunds Policy - quoted verbatim to customers."""
    if payment_method == "Cash on delivery":
        return "within 24 hours to your Zyrovo Wallet (or 5-7 business days to a bank account)"
    return "within 5-7 business days to your original payment method"
