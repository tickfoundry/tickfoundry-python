"""Fee ESTIMATES from the venues' published fee rules.

These are estimates, never the fee actually charged. Where a fill's real fee
is recorded it is authoritative: Polymarket's on-chain ``fee_usdc`` in
``trades_onchain``, Hyperliquid's ``fee`` / ``fee_token`` on every fill. Use
these functions to price a hypothetical order, such as a simulated walk.

- Polymarket: a taker pays ``shares x rate x price x (1 - price)`` with the
  market's ``fee_schedule`` (``rate``, ``exponent``, ``takerOnly``,
  ``rebateRate``), published when the market is created. On one series-day
  we measured, 95.4% of 4,874 fee-paying fills matched this estimate within
  2%; on Protocol V2 markets the fee is set when the order is matched. Only
  the ``exponent = 1`` schedule is implemented; any other raises.
- Kalshi: ``0.07 x contracts x price x (1 - price)`` for a taker, times the
  series' ``fee_multiplier``, and ``0.0175 x ...`` for a maker times a maker
  multiplier, as in Kalshi's published fee schedule (effective 7 July 2026).
  Checked against that schedule: both coefficients, and ``fee_multiplier`` as
  the schedule's taker multiplier. Derived: the maker multiplier from the
  series' ``fee_type`` (``quadratic`` 0, ``quadratic_with_maker_fees`` 1,
  ``quadratic_with_combo_maker_fees`` 2; the 2 is inferred from the schedule's
  combo row, maker 2 and taker 1). Not verified: whether ``fee_multiplier``
  also scales the maker fee (the estimate multiplies it in), and Kalshi's
  rounding (the schedule rounds up so that fee plus position cost is a whole
  centicent, its worked example rounds to the cent, and Kalshi's API
  documentation rounds each fill to $0.000001 with a per-order rebate to
  $0.01). The estimate is the unrounded amount and warns on use, naming what
  in that estimate is not verified (``KALSHI_RULE_VERIFIED = False``).
- Hyperliquid: no estimate here; the fee is on every recorded fill.

Rebates and volume tiers are not modelled.
"""
from __future__ import annotations

import warnings
from decimal import Decimal, localcontext
from typing import Any, Iterable, Mapping

from .numeric import DECIMAL_CONTEXT, as_decimal


def _dec(value: Any, name: str) -> Decimal:
    if isinstance(value, float):
        value = repr(value)
    return as_decimal(value, name=name)


def polymarket_fee_estimate(quantity: Any, price: Any, schedule: Mapping[str, Any] | None, *, taker: bool = True) -> Decimal:
    """Estimated fee in USDC for ``quantity`` shares filled at ``price`` under a market's ``fee_schedule``.

    No schedule (a fee-free market) or a maker fill under a ``takerOnly``
    schedule is 0.
    """
    with localcontext(DECIMAL_CONTEXT):
        q = _dec(quantity, "quantity")
        p = _dec(price, "price")
        if q < 0 or not (0 <= p <= 1):
            raise ValueError("quantity must be >= 0 and price within [0, 1]")
        if not schedule:
            return Decimal(0)
        if not taker and schedule.get("takerOnly", True):
            return Decimal(0)
        exponent = schedule.get("exponent", 1)
        if Decimal(str(exponent)) != 1:
            raise ValueError(f"fee_schedule exponent {exponent} is not implemented (only 1)")
        rate = _dec(schedule.get("rate", 0), "rate")
        return q * rate * p * (1 - p)


KALSHI_TAKER_RATE = Decimal("0.07")
KALSHI_MAKER_RATE = Decimal("0.0175")
#: Maker multiplier by the series' ``fee_type``; 0 and 1 follow the schedule, 2 (combos) is inferred from its combo row.
KALSHI_MAKER_MULTIPLIER = {
    "quadratic": Decimal(0),
    "quadratic_with_maker_fees": Decimal(1),
    "quadratic_with_combo_maker_fees": Decimal(2),
}
#: 0.07 taker and 0.0175 maker, as in Kalshi's published fee schedule.
KALSHI_COEFFICIENTS_VERIFIED = True
#: ``fee_multiplier`` is the schedule's taker multiplier.
KALSHI_TAKER_MULTIPLIER_VERIFIED = True
#: Derived from the schedule (the combo multiplier 2 inferred), not stated per ``fee_type`` by Kalshi.
KALSHI_MAKER_BY_FEE_TYPE_VERIFIED = False
#: Whether ``fee_multiplier`` also scales the maker fee is not known; the estimate multiplies it in.
KALSHI_MAKER_SCALING_VERIFIED = False
#: Kalshi's rounding is not applied; the estimate is the unrounded amount.
KALSHI_ROUNDING_VERIFIED = False
KALSHI_RULE_VERIFIED = all((KALSHI_COEFFICIENTS_VERIFIED, KALSHI_TAKER_MULTIPLIER_VERIFIED, KALSHI_MAKER_BY_FEE_TYPE_VERIFIED,
                            KALSHI_MAKER_SCALING_VERIFIED, KALSHI_ROUNDING_VERIFIED))
KALSHI_UNVERIFIED = ("Kalshi fee estimate: not verified against Kalshi's published fee schedule: the maker multiplier by "
                     "fee_type (the combo multiplier 2 is inferred), whether fee_multiplier scales the maker fee, and "
                     "Kalshi's rounding (the estimate is before it)")


def _kalshi_unverified(maker_mult: Decimal | None, fee_type: str, multiplier: Decimal, taker: bool) -> str:
    """The warning for one estimate: only the parts of the rule that estimate depends on and that are not verified."""
    parts = []
    if not taker:
        if maker_mult is None:
            parts.append(f"fee_type {fee_type!r} is not a known Kalshi fee type (a maker is charged x1 only if it contains 'maker')")
        elif maker_mult == 2 and not KALSHI_MAKER_BY_FEE_TYPE_VERIFIED:
            parts.append("the combo maker multiplier 2 (inferred from the schedule's combo row)")
        if multiplier != 1 and not KALSHI_MAKER_SCALING_VERIFIED:
            parts.append("whether fee_multiplier scales the maker fee")
    if not KALSHI_ROUNDING_VERIFIED:
        parts.append("Kalshi's rounding (the estimate is before it)")
    return "Kalshi fee estimate: not verified against Kalshi's published fee schedule: " + "; ".join(parts)


def kalshi_fee_estimate(contracts: Any, price: Any, *, fee_multiplier: Any = 1, fee_type: str = "quadratic", taker: bool = True) -> Decimal:
    """Estimate in dollars for ``contracts`` filled at YES ``price`` (dollars), before Kalshi's rounding.

    A taker pays ``0.07 x fee_multiplier``; a maker ``0.0175 x`` the ``fee_type``'s maker multiplier
    ``x fee_multiplier``. An unknown ``fee_type`` keeps the older rule (a maker pays x1 only if the
    type contains ``maker``). Warns (``UserWarning``) while ``KALSHI_RULE_VERIFIED`` is False, naming
    the unverified parts this estimate depends on.
    """
    fee_type = fee_type or ""
    with localcontext(DECIMAL_CONTEXT):
        c = _dec(contracts, "contracts")
        p = _dec(price, "price")
        m = _dec(fee_multiplier, "fee_multiplier")
        if c < 0 or not (0 <= p <= 1) or m < 0:
            raise ValueError("contracts and fee_multiplier must be >= 0 and price within [0, 1]")
        maker_mult = KALSHI_MAKER_MULTIPLIER.get(fee_type)
        if not KALSHI_RULE_VERIFIED:
            warnings.warn(_kalshi_unverified(maker_mult, fee_type, m, taker), UserWarning, stacklevel=2)
        if taker:
            return KALSHI_TAKER_RATE * c * p * (1 - p) * m
        if maker_mult is None:
            maker_mult = Decimal(1) if "maker" in fee_type else Decimal(0)
        if maker_mult == 0:
            return Decimal(0)
        return KALSHI_MAKER_RATE * maker_mult * c * p * (1 - p) * m


def walk_fee_estimate(fills: Iterable[Any], *, venue: str, schedule: Mapping[str, Any] | None = None, fee_multiplier: Any = 1,
                      fee_type: str = "quadratic", taker: bool = True) -> Decimal:
    """Estimated fee for a simulated walk (``SimulationResult.fills``): the sum over the levels it consumed.

    Polymarket takes the market's ``fee_schedule``; Kalshi the series' ``fee_multiplier`` and ``fee_type``.
    """
    fills = list(fills)
    with localcontext(DECIMAL_CONTEXT):
        if venue == "polymarket":
            return sum((polymarket_fee_estimate(f.quantity, f.price, schedule, taker=taker) for f in fills), Decimal(0))
        if venue == "kalshi":
            return sum((kalshi_fee_estimate(f.quantity, f.price, fee_multiplier=fee_multiplier, fee_type=fee_type, taker=taker) for f in fills), Decimal(0))
        if venue == "hyperliquid":
            raise ValueError("hyperliquid fees are recorded on every fill (trades.fee); no estimate")
        raise ValueError(f"unknown venue {venue!r}")
