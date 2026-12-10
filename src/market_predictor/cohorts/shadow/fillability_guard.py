"""Pre-paper deployment, ADV/opening-bar participation, weight-distortion, and biotech veto guard."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

from market_predictor.cohorts.shadow.contracts import (
    FILLABILITY_GUARD_SCHEMA,
    _opt_positive_finite_float,
)
from market_predictor.cohorts.shadow.fillability_contracts import (
    FillabilityGuardConfig,
    FillabilityGuardReport,
    OrderFillabilityCheck,
    ProposedOrder,
)


def evaluate_fillability_guard(
    *,
    orders: Sequence[ProposedOrder],
    actionable_flag: bool,
    roster_fresh: bool,
    sec_coverage_complete: bool,
    config: FillabilityGuardConfig = FillabilityGuardConfig(),
) -> FillabilityGuardReport:
    """Evaluate pre-paper fillability, liquidity participation, and basket parity gates."""
    blocking_reasons: list[str] = []
    is_actionable = actionable_flag is True
    is_roster_fresh = roster_fresh is True
    is_sec_complete = sec_coverage_complete is True

    if not is_actionable:
        blocking_reasons.append(
            "Observational shadow mode only (actionable_flag=False): paper and live order emission is blocked."
        )
    if not is_roster_fresh:
        blocking_reasons.append(
            "Universe roster is stale (roster_fresh=False): point-in-time universe membership must be refreshed before order admission."
        )
    if not is_sec_complete:
        blocking_reasons.append(
            "SEC filing coverage is incomplete (sec_coverage_complete=False): "
            "required SEC submissions and facts must be complete before order admission."
        )

    orders_tuple = tuple(orders)
    if not orders_tuple:
        blocking_reasons.append("No proposed orders supplied: an empty basket cannot be admitted.")
        return FillabilityGuardReport(
            schema=FILLABILITY_GUARD_SCHEMA,
            admitted=False,
            actionable_flag=is_actionable,
            roster_fresh=is_roster_fresh,
            sec_coverage_complete=is_sec_complete,
            total_target_usd=0.0,
            total_fillable_usd=0.0,
            idle_unfillable_usd=0.0,
            expected_deployment_ratio=None,
            max_weight_distortion_pp=None,
            config=config,
            orders=(),
            blocking_reasons=tuple(blocking_reasons),
        )

    pre_rows: list[dict[str, Any]] = []
    for order in orders_tuple:
        if not isinstance(order, ProposedOrder):
            raise ValueError(f"every order must be a ProposedOrder instance, got {type(order).__name__}")

        adv = _opt_positive_finite_float(order.median_dollar_volume_20d)
        adv_valid = adv is not None

        opening_bar_usd: float | None
        opening_bar_source: str
        if order.estimated_opening_bar_usd is not None:
            direct_open = _opt_positive_finite_float(order.estimated_opening_bar_usd)
            if direct_open is not None:
                opening_bar_usd = direct_open
                opening_bar_source = "direct_opening_bar_usd"
            else:
                opening_bar_usd = None
                opening_bar_source = "invalid_direct_opening_bar_usd"
        elif adv_valid:
            assert adv is not None
            opening_bar_usd = config.opening_liquidity_fraction * adv
            opening_bar_source = "adv_fraction_proxy"
        else:
            opening_bar_usd = None
            opening_bar_source = "unavailable"

        adv_cap_usd = (config.max_adv_participation * adv) if adv is not None else None
        opening_bar_cap_usd = (
            config.max_opening_bar_participation * opening_bar_usd if opening_bar_usd is not None else None
        )
        adv_participation = (order.target_usd / adv) if adv is not None else None
        opening_bar_participation = (order.target_usd / opening_bar_usd) if opening_bar_usd is not None else None
        biotech_vetoed = bool(order.binary_biotech and config.veto_binary_biotech)

        order_issues: list[str] = []
        if biotech_vetoed:
            order_issues.append(
                f"{order.ticker} ({order.security_id}) is flagged as binary biotech and vetoed under current policy."
            )
        if not adv_valid:
            order_issues.append(
                f"{order.ticker} ({order.security_id}) lacks a valid positive 20-day median dollar volume "
                f"(observed {order.median_dollar_volume_20d!r})."
            )
        if order.estimated_opening_bar_usd is not None and opening_bar_usd is None:
            order_issues.append(
                f"{order.ticker} ({order.security_id}) has an invalid opening-bar dollar volume estimate "
                f"(observed {order.estimated_opening_bar_usd!r})."
            )
        if opening_bar_cap_usd is not None and order.target_usd > opening_bar_cap_usd + 1e-12:
            order_issues.append(
                f"{order.ticker} ({order.security_id}) target order ${order.target_usd:,.2f} exceeds "
                f"{100.0 * config.max_opening_bar_participation:.2f}% of opening-bar liquidity "
                f"(safe cap ${opening_bar_cap_usd:,.2f})."
            )
        if adv_cap_usd is not None and order.target_usd > adv_cap_usd + 1e-12:
            order_issues.append(
                f"{order.ticker} ({order.security_id}) target order ${order.target_usd:,.2f} exceeds "
                f"{100.0 * config.max_adv_participation:.3f}% of 20-day median ADV "
                f"(safe cap ${adv_cap_usd:,.2f})."
            )

        if biotech_vetoed or not adv_valid or opening_bar_cap_usd is None or adv_cap_usd is None:
            safe_fillable_usd = 0.0
        else:
            safe_fillable_usd = min(order.target_usd, opening_bar_cap_usd, adv_cap_usd)

        pre_rows.append(
            {
                "order": order,
                "adv": adv,
                "opening_bar_usd": opening_bar_usd,
                "opening_bar_source": opening_bar_source,
                "biotech_vetoed": biotech_vetoed,
                "opening_bar_cap_usd": opening_bar_cap_usd,
                "adv_cap_usd": adv_cap_usd,
                "opening_bar_participation": opening_bar_participation,
                "adv_participation": adv_participation,
                "safe_fillable_usd": safe_fillable_usd,
                "issues": tuple(order_issues),
            }
        )

    total_target_usd = sum(float(item["order"].target_usd) for item in pre_rows)
    total_fillable_usd = sum(float(item["safe_fillable_usd"]) for item in pre_rows)
    idle_unfillable_usd = max(0.0, total_target_usd - total_fillable_usd)
    expected_deployment_ratio = total_fillable_usd / total_target_usd if total_target_usd > 0.0 else None

    order_checks: list[OrderFillabilityCheck] = []
    for item in pre_rows:
        order = cast(ProposedOrder, item["order"])
        safe_fillable = float(item["safe_fillable_usd"])
        target_w = order.target_usd / total_target_usd
        fillable_w = (safe_fillable / total_fillable_usd) if total_fillable_usd > 0.0 else 0.0
        distortion_pp = abs(fillable_w - target_w) * 100.0
        issues_tuple = cast(tuple[str, ...], item["issues"])
        order_checks.append(
            OrderFillabilityCheck(
                security_id=order.security_id,
                ticker=order.ticker,
                cohort=order.cohort,
                target_usd=float(order.target_usd),
                median_dollar_volume_20d=cast(float | None, item["adv"]),
                opening_bar_usd=cast(float | None, item["opening_bar_usd"]),
                opening_bar_source=str(item["opening_bar_source"]),
                binary_biotech=order.binary_biotech,
                binary_biotech_vetoed=bool(item["biotech_vetoed"]),
                opening_bar_cap_usd=cast(float | None, item["opening_bar_cap_usd"]),
                adv_cap_usd=cast(float | None, item["adv_cap_usd"]),
                opening_bar_participation=cast(float | None, item["opening_bar_participation"]),
                adv_participation=cast(float | None, item["adv_participation"]),
                safe_fillable_usd=safe_fillable,
                fillable_ratio=safe_fillable / order.target_usd,
                target_weight=target_w,
                fillable_weight=fillable_w,
                weight_distortion_pp=distortion_pp,
                order_admitted=len(issues_tuple) == 0,
                issues=issues_tuple,
            )
        )
        blocking_reasons.extend(issues_tuple)

    max_weight_distortion_pp = max(check.weight_distortion_pp for check in order_checks)

    if expected_deployment_ratio is not None and expected_deployment_ratio < config.min_deployment_ratio - 1e-12:
        blocking_reasons.append(
            f"Expected capital deployment is {100.0 * expected_deployment_ratio:.2f}% "
            f"(${total_fillable_usd:,.2f} of ${total_target_usd:,.2f}), below the required "
            f"{100.0 * config.min_deployment_ratio:.2f}% minimum."
        )
    if max_weight_distortion_pp > config.max_weight_distortion_pp + 1e-12:
        blocking_reasons.append(
            f"Maximum single-name weight distortion is {max_weight_distortion_pp:.2f} percentage points, "
            f"exceeding the {config.max_weight_distortion_pp:.2f} percentage-point limit."
        )

    return FillabilityGuardReport(
        schema=FILLABILITY_GUARD_SCHEMA,
        admitted=len(blocking_reasons) == 0,
        actionable_flag=is_actionable,
        roster_fresh=is_roster_fresh,
        sec_coverage_complete=is_sec_complete,
        total_target_usd=total_target_usd,
        total_fillable_usd=total_fillable_usd,
        idle_unfillable_usd=idle_unfillable_usd,
        expected_deployment_ratio=expected_deployment_ratio,
        max_weight_distortion_pp=max_weight_distortion_pp,
        config=config,
        orders=tuple(order_checks),
        blocking_reasons=tuple(blocking_reasons),
    )


__all__ = ["evaluate_fillability_guard"]
