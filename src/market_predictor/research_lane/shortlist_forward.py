"""Publish the paired sector experiment from sealed decision-date inputs."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from market_predictor.config import get_settings
from market_predictor.evidence.hashing import json_sha256
from market_predictor.evidence.paths import EvidencePaths
from market_predictor.heavy_jobs import HEAVY_JOB_BUSY_EXIT_CODE, HeavyJobBusyError, heavy_job_lease
from market_predictor.research_lane.forward_evaluate import _fetch_post_holdout_bars
from market_predictor.research_lane.panel import file_sha256
from market_predictor.research_lane.predictors import centered_rank
from market_predictor.research_lane.prospective_contracts import (
    SessionClock,
    audit_snapshot_admission,
    get_xnys_calendar,
    latest_settled_xnys_session,
)
from market_predictor.research_lane.sec_catalyst_model import LoadedSecCatalystBundle, verify_and_load_sec_catalyst_bundle

RULE = json.loads(Path(__file__).with_name("shortlist_rule.json").read_text(encoding="utf-8"))
REPLAY = Path("forward_evaluations/backtest_20260601_20261127")
ARMS = ("sector", "unfiltered")


def save_json(path: Path, value: Any, *, create_only: bool = False, deadline: datetime | None = None) -> None:
    """Stage on the same volume. A competing writer cannot replace a published decision."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(json.dumps(value, indent=2, allow_nan=False).encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        if deadline and datetime.now(UTC) >= deadline:
            raise ValueError("publication missed the entry open")
        if create_only:
            if os.name == "nt":
                os.rename(tmp, path)  # Windows rejects an existing destination.
            else:
                os.link(tmp, path)
        else:
            os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_decision(path: Path) -> dict[str, Any]:
    record = json.loads(path.read_text(encoding="utf-8"))
    if json_sha256(record["decision"]) != record["sha256"] or record["decision"]["rule"] != RULE:
        raise ValueError(f"decision or rule changed: {path}")
    decision: dict[str, Any] = record["decision"]
    return decision


def publication_receipt(
    path: Path, record: dict[str, Any], clock: SessionClock, *, verify_only: bool = False,
) -> dict[str, Any]:
    """Pin the exact decision bytes for consumers before its scheduled entry.

    Each receipt is create-only. A retry may finish an interrupted publication
    before entry, but must never manufacture an earlier observation afterward.
    """
    receipt_path = path.parent.parent / "publications" / path.name
    pinned = {
        "schema": "market_predictor.research_lane.shortlist_publication.v1",
        "decision_session": str(clock.as_of_date),
        "decision_path": f"decisions/{path.name}",
        "decision_sha256": json_sha256(record),
        "decision_file_sha256": file_sha256(path),
        "source_manifest_sha256": record["source_manifest_sha256"],
        "rule_sha256": json_sha256(RULE),
        "entry": clock.next_tradable_open_utc.isoformat(),
    }
    if not (
        record["decision_session"] == pinned["decision_session"]
        and pd.Timestamp(record["entry"]) == clock.next_tradable_open_utc
        and clock.settlement_ready_utc <= pd.Timestamp(record["published_at_utc"]) < clock.next_tradable_open_utc
    ):
        raise ValueError("decision timing does not match its publication receipt")

    def read_receipt() -> dict[str, Any]:
        envelope = json.loads(receipt_path.read_text(encoding="utf-8"))
        receipt: dict[str, Any] = envelope["publication"]
        observed = pd.Timestamp(receipt["published_at_utc"])
        if not (
            json_sha256(receipt) == envelope["sha256"]
            and {key: receipt.get(key) for key in pinned} == pinned
            and pd.Timestamp(record["published_at_utc"]) <= observed < clock.next_tradable_open_utc
        ):
            raise ValueError(f"publication receipt changed or was late: {receipt_path}")
        return receipt

    if receipt_path.exists():
        return read_receipt()
    if verify_only:
        raise ValueError("missing immutable publication receipt")
    now = datetime.now(UTC)
    if not clock.settlement_ready_utc <= now < clock.next_tradable_open_utc:
        raise ValueError("cannot create a publication receipt outside its entry window")
    receipt = {**pinned, "published_at_utc": now.isoformat()}
    try:
        save_json(receipt_path, {"publication": receipt, "sha256": json_sha256(receipt)},
                  create_only=True, deadline=clock.next_tradable_open_utc)
    except FileExistsError:
        return read_receipt()
    return receipt


def rescored(frame: pd.DataFrame, bundle: LoadedSecCatalystBundle) -> Any:
    matrix = frame[["s2__" + name for name in bundle.feature_names]].to_numpy(dtype=np.float32)
    raw = frame.score_equal_rank_24_beta_neutral.to_numpy() + bundle.predict_residual(10, matrix)
    return centered_rank(raw[None, :], np.isfinite(raw)[None, :])[0]


def verified_inputs(folder: Path, clock: SessionClock, lane: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    manifest = json.loads((folder / "_manifest.json").read_text(encoding="utf-8"))
    if not any(json.loads(line) == manifest for line in (folder.parent / "forward_log.jsonl").read_text().splitlines()):
        raise ValueError("snapshot is absent from publication log")
    if not (
        manifest["live_prospective"]
        and manifest["status"] == "recorded"
        and manifest["scored_session"] == str(clock.as_of_date)
        and pd.Timestamp(manifest["source_cutoff_utc"]) == clock.source_cutoff_utc
        and clock.settlement_ready_utc <= pd.Timestamp(manifest["published_at_utc"]) < clock.next_tradable_open_utc
        and not manifest["decision_holdings_summary"]["mid_small_bn_sec_xgb_10d"]["abstained"]
    ):
        raise ValueError("unusable prospective score publication")
    scores = pd.read_parquet(folder / "scores.parquet")
    admission = audit_snapshot_admission(folder, scores, manifest)["candidate_admissions"]["mid_small_bn_sec_xgb_10d"]
    if not admission["admitted"]:
        raise ValueError(f"inadmissible source snapshot: {admission['rejection_reasons']}")
    model = manifest["catalyst_summary"]["sec_xgb_model"]
    if not (
        scores.security_id.is_unique
        and scores.session_date.astype(str).eq(str(clock.as_of_date)).all()
        and scores.sec_submissions_sha256.str.fullmatch("[0-9a-f]{64}").fillna(False).all()
        and scores.sec_query_status.isin(["queried_with_filings", "queried_zero_filings"]).all()
        and len(scores) == model["sec_queried_eligible_stocks"] == model["eligible_cohort_stocks"]
        and model["feature_contract_sha256"] == RULE["feature_contract_sha256"]
    ):
        raise ValueError("incomplete peer inputs or different feature contract")
    original = verify_and_load_sec_catalyst_bundle(
        lane / "models/mid_small_beta_neutral_sec_xgb", expected_manifest_sha256=model["manifest_sha256"]
    )
    if not np.allclose(rescored(scores, original), scores.score_mid_small_bn_sec_xgb_10d, rtol=0, atol=1e-9, equal_nan=True):
        raise ValueError("archived features do not reproduce the published model ranks")
    frozen = verify_and_load_sec_catalyst_bundle(lane / REPLAY / "may29_model", expected_manifest_sha256=RULE["model_manifest_sha256"])
    scores["score"] = rescored(scores, frozen)
    return scores, manifest


def sector_returns(bars: pd.DataFrame, start: Any, day: Any) -> tuple[Any, dict[str, Any]]:
    prices = bars.pivot(index="session", columns="ticker", values="close")
    endpoints = prices.reindex(index=[str(start), str(day)], columns=["SPY", *RULE["sector_etfs"].values()])
    if not (np.isfinite(endpoints) & endpoints.gt(0)).all().all():
        raise ValueError("missing exact ETF close")
    returns = endpoints.iloc[1] / endpoints.iloc[0] - 1
    return returns - returns["SPY"], endpoints.to_dict(orient="index")


def select(scores: pd.DataFrame, strength: Any) -> dict[str, pd.DataFrame]:
    pool = scores.loc[scores.score.rank(pct=True).gt(RULE["decile"])].copy()
    pool["sector_etf"] = pool.sector.map(RULE["sector_etfs"])
    pool["sector_excess"] = pool.sector_etf.map(strength)
    if pool.sector_excess.isna().any():
        raise ValueError("missing sector in eligible top decile")
    ordered = pool.sort_values(["score", "security_id"], ascending=[False, True])
    size = RULE["max_names"]
    return {"sector": ordered[ordered.sector_excess.gt(0)].head(size), "unfiltered": ordered.head(size)}


def evidence(events: pd.DataFrame, start: Any, clock: SessionClock, sid: Any, news_coverage: str) -> dict[str, Any]:
    subset = events.loc[events.security_id.eq(sid)].copy()
    stamp = pd.to_datetime(subset.feature_available_at_utc, utc=True)
    subset = subset.loc[stamp.le(clock.source_cutoff_utc) & subset.event_session.astype(str).between(str(start), str(clock.as_of_date))]
    subset = subset.sort_values(["feature_available_at_utc", "event_id"])
    filings = subset[subset.source_family.eq("sec")]
    earnings = filings[filings.structured_catalyst.eq("rx_earnings_202")]
    articles = subset[subset.source_family.isin(["alpaca", "finviz"])]
    cols = ["event_id", "source_family", "structured_catalyst", "feature_available_at_utc", "event_session", "rx_1d", "title", "url"]
    rows = json.loads(subset[cols].to_json(orient="records", double_precision=12))
    for row in rows:
        if row["source_family"] == "sec" and not row["url"]:
            _, cik, accession = row["event_id"].split(":")
            row["url"] = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/{accession}-index.htm"
    earnings_rx = earnings.iloc[-1].rx_1d if len(earnings) else np.nan
    return {
        "sec_filing": bool(len(filings)),
        "earnings_8k": bool(len(earnings)),
        "positive_earnings_reaction": (False if earnings.empty else bool(earnings_rx > 0) if pd.notna(earnings_rx) else None),
        "news_coverage": news_coverage,
        "provider_linked_news": True if len(articles) else False if news_coverage == "queried" else None,
        "events": rows,
    }


def publish(lane: Path, snapshots: Path, output: Path, clock: SessionClock) -> dict[str, Any]:
    day = clock.as_of_date
    path = output / "decisions" / f"{day}.json"
    if path.exists():
        record = read_decision(path)
        receipt_path = output / "publications" / path.name
        if not receipt_path.exists():
            # A crash between the two create-only writes may be retried only
            # while the source publication is still verifiable before entry.
            verified_inputs(snapshots / str(day), clock, lane)
            if file_sha256(snapshots / str(day) / "_manifest.json") != record["source_manifest_sha256"]:
                raise ValueError("source manifest changed before receipt publication")
        publication_receipt(path, record, clock)
        return record
    if not clock.settlement_ready_utc <= datetime.now(UTC) < clock.next_tradable_open_utc:
        raise ValueError(f"outside publication window for {day}")
    calendar = get_xnys_calendar()
    start = calendar.session_offset(pd.Timestamp(day), -RULE["sector_sessions"]).date()
    folder = snapshots / str(day)
    scores, manifest = verified_inputs(folder, clock, lane)
    if str(day) == RULE["first_decision"]:
        cache = lane / REPLAY / "portfolio_evaluation/niche_research/sector_prices.parquet"
        sector_source = file_sha256(cache)
        if sector_source != "ae9f5fb97399141c6a9eab127dafce8abd2bd828ed14a64a0c9bb4fd75dcc9cd":
            raise ValueError("opening sector price archive changed")
        bars = pd.read_parquet(cache)
    else:
        sector_source = "Alpaca SIP adjusted all, literal symbols"
        bars = _fetch_post_holdout_bars(tuple(RULE["sector_etfs"].values()), start, day, get_settings(), cutoff_utc=clock.source_cutoff_utc)
    strength, endpoints = sector_returns(bars, start, day)
    arms = select(scores, strength)
    events = pd.read_parquet(folder / "catalysts.parquet")
    summary = manifest["catalyst_summary"]
    news_rank = "score_beta_neutral_price_12" if scores.score_beta_neutral_price_12.notna().any() else "score_price_equal_12"
    queried = set(scores.sort_values(news_rank, ascending=False).head(summary["candidate_stocks_queried"]).security_id)
    news_complete = (
        summary["alpaca_news_enabled"]
        and summary["finviz_elite_enabled"]
        and not any(summary["source_errors"][provider] for provider in ("alpaca", "finviz"))
    )
    picks = {}
    for sid, r in pd.concat(arms.values()).drop_duplicates("security_id").set_index("security_id").iterrows():
        coverage = ("queried" if news_complete else "partial") if sid in queried else "unqueried"
        picks[sid] = {
            "ticker": r.ticker,
            "sector": r.sector,
            "sector_etf": r.sector_etf,
            "sector_excess": r.sector_excess,
            "score": r.score,
            **evidence(events, start, clock, sid, coverage),
        }
    exit_day = calendar.session_offset(pd.Timestamp(clock.next_tradable_session), RULE["holding_sessions"])
    record = {
        "rule": RULE,
        "source_manifest_sha256": file_sha256(folder / "_manifest.json"),
        "decision_session": str(day),
        "cutoff": clock.source_cutoff_utc.isoformat(),
        "published_at_utc": datetime.now(UTC).isoformat(),
        "entry": clock.next_tradable_open_utc.isoformat(),
        "exit": calendar.session_open(exit_day).isoformat(),
        "eligible": len(scores),
        "scored": int(scores.score.notna().sum()),
        "sector_prices_source": sector_source,
        "etf_closes": endpoints,
        "lists": {arm: frame.security_id.tolist() for arm, frame in arms.items()},
        "picks": picks,
    }
    save_json(path, {"decision": record, "sha256": json_sha256(record)}, create_only=True, deadline=clock.next_tradable_open_utc)
    publication_receipt(path, record, clock)
    return record


def main() -> None:
    from market_predictor.research_lane.shortlist_outcomes import evaluate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--forward-dir", type=Path, default=Path("data/research/research_lane/forward_records_prospective"))
    args = parser.parse_args()
    paths = EvidencePaths(args.root, args.data_root)
    lane = paths.data_root / "research/research_lane"
    output = lane / RULE["version"]
    clock = latest_settled_xnys_session(datetime.now(UTC))
    sessions = get_xnys_calendar().sessions_in_range(RULE["first_decision"], pd.Timestamp(clock.as_of_date))
    with heavy_job_lease("sector-five-forward"):
        try:
            if len(sessions) and (len(sessions) - 1) % RULE["holding_sessions"] == 0:
                publish(lane, paths.write(args.forward_dir), output, clock)
        finally:
            result = evaluate(paths, output, datetime.now(UTC))
    print(json.dumps({"output": str(output), "periods": {k: v["status"] for k, v in result["periods"].items()}}))


if __name__ == "__main__":
    try:
        main()
    except HeavyJobBusyError as exc:
        print(str(exc))
        raise SystemExit(HEAVY_JOB_BUSY_EXIT_CODE) from exc
