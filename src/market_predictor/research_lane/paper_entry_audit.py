"""Compare one approved paper basket's archived broker orders with its exact-session SIP opens."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime, time, timedelta
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from market_predictor.config import get_settings
from market_predictor.research_lane.panel import file_sha256
from market_predictor.research_lane.shortlist_forward import read_decision, save_json
from market_predictor.sources.alpaca import AlpacaSource

NY = ZoneInfo("America/New_York")


def order_evidence(directory, entry, now):
    """Count POST attempts separately from unique accepted orders and cumulative fill observations."""
    attempts = Counter()
    observations = {}
    issues = []
    if not directory.is_dir():
        return attempts, observations, ["Broker receipt directory unavailable"]
    for path in sorted(directory.glob(f"{entry:%Y%m%d}T*.json")):
        try:
            receipt = json.loads(path.read_bytes())
        except (OSError, ValueError):
            issues.append(f"Unreadable receipt {path.name}")
            continue
        uri = urlsplit(receipt["Uri"])
        if uri.netloc != "paper-api.alpaca.markets":
            continue
        post = receipt["Method"] == "POST" and uri.path == "/v2/orders"
        lookup = receipt["Method"] == "GET" and uri.path == "/v2/orders:by_client_order_id"
        if not (post or lookup):
            continue
        stamp = datetime.fromisoformat(receipt.get("ReceivedAtUtc") or receipt["RequestedAtUtc"])
        if stamp > now:
            continue
        if receipt["Kind"] == "request":
            if post:
                order = json.loads(receipt["Body"])
                if order["side"] == "buy":
                    attempts[order["symbol"]] += 1
            continue
        if receipt["Kind"] == "response" and 200 <= receipt["StatusCode"] < 300:
            order = json.loads(receipt["Body"])
            if order["side"] == "buy":
                order["observed_at"] = stamp.isoformat()
                observations[order["id"]] = order
    return attempts, observations, issues


def raw_session_opens(symbols, entry, now):
    """A fill is in traded dollars. Fetch unadjusted opens even when a later corporate action changes the research series."""
    if not symbols or now < entry:
        return {}
    session = entry.astimezone(NY).date()
    start = datetime.combine(session, time.min, NY)
    end = min(start + timedelta(days=1), now)
    bars = AlpacaSource(get_settings()).fetch_bars_page(
        tuple(sorted(symbols)),
        start,
        end,
        timeframe="1Day",
        asof="-",
        adjustment="raw",
    )
    if bars.next_page_token:
        raise ValueError("Unexpected additional page for a single session of paper entry opens")
    opens = {}
    for symbol, items in bars.bars.items():
        for bar in items:
            if datetime.fromisoformat(bar["t"]).astimezone(NY).date() == session and bar["o"] > 0:
                opens[symbol] = bar["o"]
    return opens


def audit_pick(symbol, attempts, observations, entry, now, budget, research_leg, raw_open):
    orders = [o for o in observations.values() if o["symbol"] == symbol]
    flags = []
    quantity = Decimal(0)
    cost = Decimal(0)
    priced = True
    ids = []
    for order in orders:
        filled = Decimal(str(order["filled_qty"]))
        quantity += filled
        if filled > 0 and not order["filled_avg_price"]:
            priced = False
        elif filled > 0:
            cost += filled * Decimal(str(order["filled_avg_price"]))
        ids.append(
            {
                "broker_id": order["id"],
                "client_id": order["client_order_id"],
                "status": order["status"],
                "filled_qty": str(filled),
                "filled_avg_price": order["filled_avg_price"],
            }
        )
        if Decimal(str(order.get("notional") or 0)) != budget:
            flags.append("unexpected_order_notional")
    if len(orders) > 1:
        flags.append("duplicate_accepted_orders")
    if attempts > 1:
        flags.append("multiple_submission_attempts")
    if orders and not attempts:
        flags.append("missing_submission_receipt")
    if not orders:
        if now < entry:
            status = "pending_open"
        elif now < entry + timedelta(minutes=5):
            status = "awaiting_order"
        else:
            status = "unconfirmed_submission" if attempts else "missing_order"
    elif len(orders) != 1:
        status = "duplicate"
    elif orders[0]["status"] == "filled" and quantity > 0:
        status = "filled"
    elif quantity > 0:
        status = "partial"
    else:
        status = "unfilled"
    if now >= entry and raw_open is None:
        flags.append("missing_verified_entry_open")
    if not priced:
        flags.append("missing_fill_price")
    average = cost / quantity if quantity and priced else None
    reference = Decimal(str(raw_open)) if raw_open else None
    difference = average - reference if average is not None and reference is not None else None
    if status == "filled" and priced and abs(cost - budget) > Decimal("0.01"):
        flags.append("filled_value_differs_from_target_by_over_one_cent")
    return {
        "symbol": symbol,
        "target_usd": float(budget),
        "status": status,
        "submission_attempts": attempts,
        "accepted_orders": len(orders),
        "orders": ids,
        "filled_shares": str(quantity),
        "filled_usd": float(cost) if priced else None,
        "avg_fill_usd": float(average) if average is not None else None,
        "raw_entry_open_usd": raw_open,
        "research_adjusted_open_usd": research_leg.get("open_usd"),
        "buy_fill_minus_open_bps": float(10000 * difference / reference) if difference is not None else None,
        "buy_fill_minus_open_usd_total": float(difference * quantity) if difference is not None else None,
        "flags": flags,
    }


def execution_parity_summary(
    rows,
    total_budget,
    *,
    min_deployed_share=0.95,
    max_weight_distortion_pp=2.0,
):
    """Quantify capital deployment and equal-weight distortion across one paper basket.

    Flags baskets whose partial/missing fills leave excess idle cash or skew realized
    weights away from the equal-weight research specification.
    """
    target_total = float(total_budget)
    n_picks = len(rows)
    target_weight_pct = (100.0 / n_picks) if n_picks else 0.0
    priced_rows = [r for r in rows if r.get("filled_usd") is not None]
    all_priced = len(priced_rows) == n_picks and n_picks > 0
    deployed_usd = sum(float(r["filled_usd"]) for r in priced_rows) if all_priced else None
    deployed_share = (deployed_usd / target_total) if (deployed_usd is not None and target_total > 0) else None
    idle_unfilled_usd = (target_total - deployed_usd) if deployed_usd is not None else None

    actual_weights_pct = {}
    max_distortion_pp = None
    if deployed_usd is not None and deployed_usd > 0:
        for r in rows:
            actual_weights_pct[r["symbol"]] = 100.0 * float(r["filled_usd"]) / deployed_usd
        max_distortion_pp = max(abs(w - target_weight_pct) for w in actual_weights_pct.values())
    elif all_priced:
        for r in rows:
            actual_weights_pct[r["symbol"]] = 0.0
        max_distortion_pp = target_weight_pct

    parity_issues = []
    if not all_priced:
        parity_issues.append("unpriced_or_empty_basket")
    if deployed_share is not None and deployed_share < min_deployed_share:
        parity_issues.append(
            f"deployed_capital_below_threshold:{deployed_share * 100:.2f}%<{min_deployed_share * 100:.2f}%"
        )
    if max_distortion_pp is not None and max_distortion_pp > max_weight_distortion_pp:
        parity_issues.append(
            f"weight_distortion_exceeds_threshold:{max_distortion_pp:.2f}pp>{max_weight_distortion_pp:.2f}pp"
        )
    return {
        "target_total_usd": target_total,
        "deployed_usd": deployed_usd,
        "idle_unfilled_usd": idle_unfilled_usd,
        "deployed_share": deployed_share,
        "target_equal_weight_pct": target_weight_pct,
        "actual_weights_pct": actual_weights_pct,
        "max_weight_distortion_pp": max_distortion_pp,
        "min_deployed_share_threshold": min_deployed_share,
        "max_weight_distortion_pp_threshold": max_weight_distortion_pp,
        "parity_gradeable": all_priced and not parity_issues,
        "parity_issues": parity_issues,
    }


def exit_reconciliation(rows, saved_orders, exit_time, now, period, completed):
    """Reconcile cumulative broker sell fills to actual entry quantities; leave outstanding shares open."""
    details = []
    gross_pnl = Decimal(0)
    for row in rows:
        buys = Decimal(row["filled_shares"])
        sells = {o["Id"]: o for o in saved_orders if o["Side"] == "sell" and o["Symbol"] == row["symbol"]}
        sold = sum((Decimal(str(o["FilledQuantity"])) for o in sells.values()), Decimal(0))
        priced = all(not o["FilledQuantity"] or o["FilledAveragePrice"] is not None for o in sells.values())
        proceeds = sum(Decimal(str(o["FilledQuantity"])) * Decimal(str(o["FilledAveragePrice"] or 0)) for o in sells.values())
        remaining = buys - sold
        if remaining < 0:
            status = "excess_sells"
        elif not priced or row["filled_usd"] is None:
            status = "missing_fill_price"
        elif now < exit_time:
            status = "early_sale" if sold else "pending_exit"
        elif remaining:
            status = "partial_exit" if sold else "missing_exit_fill"
        else:
            status = "flat" if buys else "no_entry_fill"
        if row["filled_usd"] is not None:
            gross_pnl += proceeds - Decimal(str(row["filled_usd"]))
        details.append(
            {
                "symbol": row["symbol"],
                "status": status,
                "sold_shares": str(sold),
                "remaining_shares": str(remaining),
                "broker_sell_ids": sorted(sells),
                "sell_proceeds_usd": float(proceeds) if priced else None,
            }
        )
    closed = completed and now >= exit_time and all(r["status"] in {"flat", "no_entry_fill"} for r in details)
    return {
        "scheduled_exit": exit_time.isoformat(),
        "broker_reconciled_flat": closed,
        "realized_order_pnl_before_fees_usd": float(gross_pnl) if closed else None,
        "picks": details,
        "matched_research_net": {a: r["net"] for a, r in period.get("arms", {}).items()},
        "matched_spy": period.get("spy"),
        "research_comparisons": period.get("comparisons"),
    }


def publish_audit(run_file, now):
    review = json.loads(run_file.read_bytes())
    decision_path = Path(review["DecisionPath"])
    output = decision_path.parent.parent
    worker_file = run_file.parent / "state" / "worker-status.json"
    worker = json.loads(worker_file.read_bytes()) if worker_file.exists() else {}
    destination = output / "paper_entry_audit.json"
    audit_cycle(review, run_file.parent / "state", output, worker, now, destination)
    history_file = run_file.parent / "rolling-state" / "rolling-manifest.json"
    if history_file.exists():
        history = json.loads(history_file.read_bytes())
        index = []
        for cycle in history["Cycles"]:
            spec = cycle.get("Spec")
            summary = {
                "entry": cycle["Entry"],
                "exit": cycle["Exit"],
                "status": cycle["Status"],
                "sleeve_cash_after_usd": cycle.get("CashAfterUsd"),
            }
            if spec and spec["DecisionHash"] == review["DecisionHash"]:
                summary["report"] = destination.name
            elif spec:
                frozen = {
                    "DecisionPath": cycle["DecisionPath"],
                    "DecisionFileSha256": cycle["DecisionFileSha256"],
                    "DecisionHash": spec["DecisionHash"],
                    "PerSymbolUsd": spec["PerSymbolUsd"],
                    "TotalUsd": Decimal(str(spec["PerSymbolUsd"])) * len(spec["Symbols"]),
                }
                target = output / "paper_audits" / f"{cycle['Entry'][:10]}.json"
                audit_cycle(frozen, Path(spec["StateDirectory"]), output, worker, now, target)
                summary["report"] = target.relative_to(output).as_posix()
            index.append(summary)
        save_json(
            output / "rolling_paper_audits.json",
            {"as_of_utc": now.isoformat(), "mandate_sha256": history["MandateSha256"], "cycles": index},
        )
    return destination


def audit_cycle(review, state, output, worker, now, destination):
    decision_path = Path(review["DecisionPath"])
    if file_sha256(decision_path).lower() != review["DecisionFileSha256"].lower():
        raise ValueError("Paper run and frozen decision digest differ")
    decision = read_decision(decision_path)
    if json.loads(decision_path.read_bytes())["sha256"] != review["DecisionHash"]:
        raise ValueError("Paper run and model decision identity differ")
    entry = datetime.fromisoformat(decision["entry"])
    symbols = {sid: decision["picks"][sid]["ticker"] for sid in decision["lists"]["sector"]}
    budget = Decimal(str(review["PerSymbolUsd"]))
    if len(symbols) * budget != Decimal(str(review["TotalUsd"])):
        raise ValueError("Paper budget does not match the selected basket")
    attempts, observations, issues = order_evidence(state / "receipts", entry, now)
    # Later cycles can update an order from pending to a terminal fill after the entry-day archive ends.
    cycle = worker.get("Cycle", {})
    if not cycle:
        issues.append("Worker reports an error; inspect worker-status.json")
    # A rolling worker may already be watching another basket. Read only this decision's ledger.
    state_file = state / ("state-" + sha256(review["DecisionHash"].encode()).hexdigest() + ".json")
    ledger = json.loads(state_file.read_bytes()) if state_file.is_file() else {}
    state_time = datetime.fromtimestamp(state_file.stat().st_mtime, UTC) if ledger else None
    saved_orders = [r["Observation"] for r in ledger.get("Orders", []) if r.get("Observation")]
    for o in saved_orders:
        if o["Side"] == "buy" and state_time <= now:
            # An archived same-day observation may be newer than the last successfully completed worker cycle.
            archive = observations.get(o["Id"])
            if archive and datetime.fromisoformat(archive["observed_at"]) >= state_time:
                continue
            observations[o["Id"]] = dict(
                id=o["Id"],
                client_order_id=o["ClientOrderId"],
                symbol=o["Symbol"],
                status=o["Status"],
                notional=o["Notional"],
                filled_qty=o["FilledQuantity"],
                filled_avg_price=o["FilledAveragePrice"],
                observed_at=state_time.isoformat(),
            )
    unexpected = (set(attempts) | {o["symbol"] for o in observations.values()}) - set(symbols.values())
    if unexpected:
        issues.append("Unexpected buy symbols: " + ", ".join(sorted(unexpected)))
    comparison = output / "comparison.json"
    period = json.loads(comparison.read_bytes())["periods"].get(decision["decision_session"], {}) if comparison.exists() else {}
    if period and datetime.fromisoformat(period["entry"]) != entry:
        raise ValueError("Entry session differs between the decision and research comparison")
    legs = {leg["security_id"]: leg for leg in period.get("entry_opens", [])}
    matched = {sid: leg["entry_ticker"] for sid, leg in legs.items() if sid in symbols and leg["status"] == "verified"}
    try:
        opens = raw_session_opens(set(matched.values()), entry, now)
    except Exception as exc:
        opens = {}
        issues.append(f"Raw SIP opens unavailable ({type(exc).__name__}); retry on next evaluation")
    rows = []
    for sid, symbol in symbols.items():
        # An identity/symbol change needs explicit unit reconciliation before comparing a broker fill to a bar.
        raw = opens.get(symbol) if matched.get(sid) == symbol else None
        row = audit_pick(symbol, attempts[symbol], observations, entry, now, budget, legs.get(sid, {}), raw)
        if sid in matched and matched[sid] != symbol:
            row["flags"].append("entry_symbol_changed")
        rows.append(row)
    parity = execution_parity_summary(rows, Decimal(str(review["TotalUsd"])))
    complete = (
        not issues
        and parity["parity_gradeable"]
        and all(r["status"] == "filled" and r["accepted_orders"] == 1 and not r["flags"] for r in rows)
    )
    report = {
        "as_of_utc": now.isoformat(),
        "decision_sha256": review["DecisionHash"],
        "entry": decision["entry"],
        "scheduled_exit": decision["exit"],
        "worker_status": cycle.get("Status"),
        "worker_observed": cycle.get("TimestampUtc"),
        "status": "pending_open" if now < entry else "verified" if complete else "review_required",
        "issues": issues,
        "execution_parity": parity,
        "picks": rows,
        "exit_comparison": exit_reconciliation(
            rows, saved_orders, datetime.fromisoformat(decision["exit"]), now, period, ledger.get("Completed", False)
        ),
    }
    save_json(destination, report)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-file", type=Path, required=True)
    print(publish_audit(parser.parse_args().run_file, datetime.now(UTC)))
