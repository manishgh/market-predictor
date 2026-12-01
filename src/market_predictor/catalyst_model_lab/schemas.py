"""Typed, immutable data contracts for Milestone 1 coverage auditing and causal feature building."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from typing import Any, Final, Literal

from market_predictor.catalyst_model_lab.calendar_clock import ensure_utc, parse_utc_timestamp

SCHEMA_VERSION: Final = "catalyst_model_lab.milestone1.v3"


def _require_strict_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(f"{field_name} must be a boolean, got {type(value).__name__}")


def _require_strict_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer, got {type(value).__name__}")
    return int(value)


ClockSemantics = Literal[
    "historical_exchange_time_diagnostic",
    "prospective_local_receipt",
    "provider_publication_proxy",
    "exchange_session_close_date_diagnostic",
    "retrospective_download_timestamp",
]

OptionSourceType = Literal[
    "raw_two_sided_quote",
    "daily_option_vwap",
    "option_trade_bar",
    "undated_iv_estimate",
    "retrospective_download_quote",
]

SpotSourceType = Literal["sip_spot_quote"]

SUPPORTED_SPOT_SOURCE_TYPES: Final[frozenset[str]] = frozenset({"sip_spot_quote"})

PriceBasis = Literal[
    "raw_as_traded",
    "split_adjusted",
    "total_return_adjusted",
    "unknown",
]

CorporateActionType = Literal[
    "split",
    "reverse_split",
    "spin_off",
    "cash_merger",
    "stock_merger",
    "special_dividend",
    "symbol_change",
    "unknown",
]

IssuerIdStatus = Literal[
    "verified_permanent_id",
    "expired_identity_mapping",
    "unverified_ticker_only",
    "missing_identity_mapping",
]

MembershipStatus = Literal[
    "verified_member",
    "not_member",
    "expired_membership_span",
    "unverified_membership",
]

ReleaseConfirmationBasis = Literal[
    "independent_issuer_confirmation",
    "news_proxy_only",
    "calendar_only_unconfirmed",
    "non_confirming_headline",
]


@dataclass(frozen=True, slots=True)
class FeatureConfig:
    """Frozen pre-outcome feature parameters matching PLAN.md Section 1."""

    option_window_minutes: int = 5
    closing_anchor_offset_seconds: float = 0.0
    decision_cutoff_offset_minutes: int = 5
    min_dte_calendar_days: int = 1  # strictly after entry_session_date
    max_dte_calendar_days: int = 14
    required_multiplier: int = 100
    max_leg_skew_seconds: float = 60.0
    max_spot_skew_seconds: float = 60.0
    max_relative_spread: float = 0.20
    spread_epsilon: float = 1e-12
    require_prospective_local_receipt: bool = False
    require_verified_identity_and_membership: bool = True
    require_independent_release_confirmation: bool = True
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class HeadlineRevision:
    """One immutable revision of an issuer earnings headline/release."""

    revision_id: str
    published_at_utc: datetime
    updated_at_utc: datetime | None = None
    local_receipt_utc: datetime | None = None
    confirms_earnings_release: bool = True
    headline: str = ""
    source: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "published_at_utc", ensure_utc(self.published_at_utc))
        if self.updated_at_utc is not None:
            object.__setattr__(self, "updated_at_utc", ensure_utc(self.updated_at_utc))
        if self.local_receipt_utc is not None:
            object.__setattr__(self, "local_receipt_utc", ensure_utc(self.local_receipt_utc))

    @property
    def effective_available_at_utc(self) -> datetime:
        """Latest causal timestamp at which this revision's facts became usable (never backdated)."""
        candidates = [self.published_at_utc]
        if self.updated_at_utc is not None:
            candidates.append(self.updated_at_utc)
        if self.local_receipt_utc is not None:
            candidates.append(self.local_receipt_utc)
        return max(candidates)

    def to_dict(self) -> dict[str, Any]:
        return {
            "revision_id": self.revision_id,
            "published_at_utc": self.published_at_utc.isoformat(),
            "updated_at_utc": self.updated_at_utc.isoformat() if self.updated_at_utc else None,
            "local_receipt_utc": self.local_receipt_utc.isoformat() if self.local_receipt_utc else None,
            "confirms_earnings_release": self.confirms_earnings_release,
            "headline": self.headline,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> HeadlineRevision:
        pub = parse_utc_timestamp(raw["published_at_utc"])
        if pub is None:
            raise ValueError("HeadlineRevision.published_at_utc is required")
        confirms = (
            _require_strict_bool(raw["confirms_earnings_release"], "HeadlineRevision.confirms_earnings_release")
            if "confirms_earnings_release" in raw
            else False
        )
        return cls(
            revision_id=str(raw["revision_id"]),
            published_at_utc=pub,
            updated_at_utc=parse_utc_timestamp(raw.get("updated_at_utc")),
            local_receipt_utc=parse_utc_timestamp(raw.get("local_receipt_utc")),
            confirms_earnings_release=confirms,
            headline=str(raw.get("headline", "")),
            source=str(raw.get("source", "")),
        )


@dataclass(frozen=True, slots=True)
class EarningsEvent:
    """One issuer/earnings-period episode anchored to a scheduled XNYS entry session."""

    event_id: str
    issuer_id: str  # Permanent issuer/security ID (e.g., cik:0000320193)
    ticker: str
    entry_session_date: date
    first_public_release_utc: datetime
    issuer_confirmation_utc: datetime | None
    catalyst_source: str
    clock_semantics: ClockSemantics = "historical_exchange_time_diagnostic"
    local_receipt_utc: datetime | None = None
    liquidity_bucket: str = "unknown"
    is_xnys_member: bool = True
    is_confirmed_release: bool = True
    issuer_id_status: IssuerIdStatus = "verified_permanent_id"
    membership_status: MembershipStatus = "verified_member"
    release_confirmation_basis: ReleaseConfirmationBasis = "independent_issuer_confirmation"
    observation_anchor_utc: datetime | None = None
    revisions: tuple[HeadlineRevision, ...] = ()
    input_provenance_sha256: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "first_public_release_utc", ensure_utc(self.first_public_release_utc))
        if self.issuer_confirmation_utc is not None:
            object.__setattr__(self, "issuer_confirmation_utc", ensure_utc(self.issuer_confirmation_utc))
        if self.local_receipt_utc is not None:
            object.__setattr__(self, "local_receipt_utc", ensure_utc(self.local_receipt_utc))
        if self.observation_anchor_utc is not None:
            object.__setattr__(self, "observation_anchor_utc", ensure_utc(self.observation_anchor_utc))

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "issuer_id": self.issuer_id,
            "ticker": self.ticker,
            "entry_session_date": self.entry_session_date.isoformat(),
            "first_public_release_utc": self.first_public_release_utc.isoformat(),
            "issuer_confirmation_utc": (self.issuer_confirmation_utc.isoformat() if self.issuer_confirmation_utc else None),
            "catalyst_source": self.catalyst_source,
            "clock_semantics": self.clock_semantics,
            "local_receipt_utc": self.local_receipt_utc.isoformat() if self.local_receipt_utc else None,
            "liquidity_bucket": self.liquidity_bucket,
            "is_xnys_member": self.is_xnys_member,
            "is_confirmed_release": self.is_confirmed_release,
            "issuer_id_status": self.issuer_id_status,
            "membership_status": self.membership_status,
            "release_confirmation_basis": self.release_confirmation_basis,
            "observation_anchor_utc": (self.observation_anchor_utc.isoformat() if self.observation_anchor_utc else None),
            "revisions": [r.to_dict() for r in self.revisions],
            "input_provenance_sha256": self.input_provenance_sha256,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> EarningsEvent:
        """Deserialize an external event dict failing closed when verification evidence is omitted."""
        pub = parse_utc_timestamp(raw["first_public_release_utc"])
        if pub is None:
            raise ValueError("EarningsEvent.first_public_release_utc is required")
        revs = tuple(HeadlineRevision.from_dict(r) for r in raw.get("revisions", ()))
        return cls(
            event_id=str(raw["event_id"]),
            issuer_id=str(raw["issuer_id"]),
            ticker=str(raw["ticker"]),
            entry_session_date=date.fromisoformat(str(raw["entry_session_date"])),
            first_public_release_utc=pub,
            issuer_confirmation_utc=parse_utc_timestamp(raw.get("issuer_confirmation_utc")),
            catalyst_source=str(raw["catalyst_source"]),
            clock_semantics=raw.get("clock_semantics", "historical_exchange_time_diagnostic"),
            local_receipt_utc=parse_utc_timestamp(raw.get("local_receipt_utc")),
            liquidity_bucket=str(raw.get("liquidity_bucket", "unknown")),
            is_xnys_member=(
                _require_strict_bool(raw["is_xnys_member"], "EarningsEvent.is_xnys_member") if "is_xnys_member" in raw else False
            ),
            is_confirmed_release=(
                _require_strict_bool(raw["is_confirmed_release"], "EarningsEvent.is_confirmed_release")
                if "is_confirmed_release" in raw
                else False
            ),
            issuer_id_status=(raw["issuer_id_status"] if raw.get("issuer_id_status") is not None else "missing_identity_mapping"),
            membership_status=(raw["membership_status"] if raw.get("membership_status") is not None else "unverified_membership"),
            release_confirmation_basis=(
                raw["release_confirmation_basis"] if raw.get("release_confirmation_basis") is not None else "calendar_only_unconfirmed"
            ),
            observation_anchor_utc=parse_utc_timestamp(raw.get("observation_anchor_utc")),
            revisions=revs,
            input_provenance_sha256=str(raw.get("input_provenance_sha256", "")),
        )


@dataclass(frozen=True, slots=True)
class OptionContractSpec:
    """Contract-level specification for an option leg."""

    contract_symbol: str
    underlying_ticker: str
    expiration_date: date
    option_type: Literal["call", "put"]
    strike: float
    multiplier: int = 100
    is_standard: bool = True
    is_adjusted: bool = False
    share_unit_basis: PriceBasis = "raw_as_traded"
    underlying_issuer_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_symbol": self.contract_symbol,
            "underlying_ticker": self.underlying_ticker,
            "expiration_date": self.expiration_date.isoformat(),
            "option_type": self.option_type,
            "strike": self.strike,
            "multiplier": self.multiplier,
            "is_standard": self.is_standard,
            "is_adjusted": self.is_adjusted,
            "share_unit_basis": self.share_unit_basis,
            "underlying_issuer_id": self.underlying_issuer_id,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> OptionContractSpec:
        opt_type = raw["option_type"]
        if not isinstance(opt_type, str) or opt_type not in ("call", "put"):
            raise ValueError(f"OptionContractSpec.option_type must be 'call' or 'put', got {opt_type!r}")
        return cls(
            contract_symbol=str(raw["contract_symbol"]),
            underlying_ticker=str(raw["underlying_ticker"]),
            expiration_date=date.fromisoformat(str(raw["expiration_date"])),
            option_type=opt_type,  # type: ignore[arg-type]
            strike=float(raw["strike"]),
            multiplier=_require_strict_int(raw["multiplier"], "OptionContractSpec.multiplier"),
            is_standard=_require_strict_bool(raw["is_standard"], "OptionContractSpec.is_standard"),
            is_adjusted=_require_strict_bool(raw["is_adjusted"], "OptionContractSpec.is_adjusted"),
            share_unit_basis=raw["share_unit_basis"],
            underlying_issuer_id=(str(raw["underlying_issuer_id"]) if raw.get("underlying_issuer_id") is not None else None),
        )


@dataclass(frozen=True, slots=True)
class OptionQuoteSnapshot:
    """A timestamped raw two-sided option quote (or non-quote input to be audited/rejected)."""

    contract: OptionContractSpec
    quote_timestamp_utc: datetime
    bid: float
    ask: float
    bid_size: int
    ask_size: int
    source_type: OptionSourceType = "raw_two_sided_quote"
    clock_semantics: ClockSemantics = "historical_exchange_time_diagnostic"
    local_receipt_utc: datetime | None = None
    quote_id: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "quote_timestamp_utc", ensure_utc(self.quote_timestamp_utc))
        if self.local_receipt_utc is not None:
            object.__setattr__(self, "local_receipt_utc", ensure_utc(self.local_receipt_utc))

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract": self.contract.to_dict(),
            "quote_timestamp_utc": self.quote_timestamp_utc.isoformat(),
            "bid": self.bid,
            "ask": self.ask,
            "bid_size": self.bid_size,
            "ask_size": self.ask_size,
            "source_type": self.source_type,
            "clock_semantics": self.clock_semantics,
            "local_receipt_utc": self.local_receipt_utc.isoformat() if self.local_receipt_utc else None,
            "quote_id": self.quote_id,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> OptionQuoteSnapshot:
        qts = parse_utc_timestamp(raw["quote_timestamp_utc"])
        if qts is None:
            raise ValueError("OptionQuoteSnapshot.quote_timestamp_utc is required")
        return cls(
            contract=OptionContractSpec.from_dict(raw["contract"]),
            quote_timestamp_utc=qts,
            bid=float(raw["bid"]),
            ask=float(raw["ask"]),
            bid_size=_require_strict_int(raw["bid_size"], "OptionQuoteSnapshot.bid_size"),
            ask_size=_require_strict_int(raw["ask_size"], "OptionQuoteSnapshot.ask_size"),
            source_type=raw["source_type"],
            clock_semantics=raw.get("clock_semantics", "historical_exchange_time_diagnostic"),
            local_receipt_utc=parse_utc_timestamp(raw.get("local_receipt_utc")),
            quote_id=str(raw.get("quote_id", "")),
        )


@dataclass(frozen=True, slots=True)
class UnderlyingSpotObservation:
    """Timestamped synchronized SIP underlying spot observation during the closing option window."""

    ticker: str
    spot_timestamp_utc: datetime
    spot_price: float
    price_basis: PriceBasis = "raw_as_traded"
    source_type: str = "sip_spot_quote"
    clock_semantics: ClockSemantics = "historical_exchange_time_diagnostic"
    local_receipt_utc: datetime | None = None
    issuer_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "spot_timestamp_utc", ensure_utc(self.spot_timestamp_utc))
        if self.local_receipt_utc is not None:
            object.__setattr__(self, "local_receipt_utc", ensure_utc(self.local_receipt_utc))

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker,
            "spot_timestamp_utc": self.spot_timestamp_utc.isoformat(),
            "spot_price": self.spot_price,
            "price_basis": self.price_basis,
            "source_type": self.source_type,
            "clock_semantics": self.clock_semantics,
            "local_receipt_utc": self.local_receipt_utc.isoformat() if self.local_receipt_utc else None,
            "issuer_id": self.issuer_id,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> UnderlyingSpotObservation:
        sts = parse_utc_timestamp(raw["spot_timestamp_utc"])
        if sts is None:
            raise ValueError("UnderlyingSpotObservation.spot_timestamp_utc is required")
        raw_src = raw.get("source_type")
        src_type = raw_src.strip() if isinstance(raw_src, str) else ""
        raw_basis = raw.get("price_basis")
        basis = raw_basis if isinstance(raw_basis, str) and raw_basis else "unknown"
        return cls(
            ticker=str(raw["ticker"]),
            spot_timestamp_utc=sts,
            spot_price=float(raw["spot_price"]),
            price_basis=basis,  # type: ignore[arg-type]
            source_type=src_type,
            clock_semantics=raw.get("clock_semantics", "historical_exchange_time_diagnostic"),
            local_receipt_utc=parse_utc_timestamp(raw.get("local_receipt_utc")),
            issuer_id=str(raw["issuer_id"]) if raw.get("issuer_id") is not None else None,
        )


@dataclass(frozen=True, slots=True)
class UnderlyingBar:
    """SIP underlying daily session bar providing prior close or realized entry open."""

    ticker: str
    session_date: date
    open_price: float | None
    close_price: float | None
    price_basis: PriceBasis = "raw_as_traded"
    price_feed: str = "sip"
    open_available_at_utc: datetime | None = None
    close_available_at_utc: datetime | None = None
    clock_semantics: ClockSemantics = "historical_exchange_time_diagnostic"
    issuer_id: str | None = None

    def __post_init__(self) -> None:
        if self.open_available_at_utc is not None:
            object.__setattr__(self, "open_available_at_utc", ensure_utc(self.open_available_at_utc))
        if self.close_available_at_utc is not None:
            object.__setattr__(self, "close_available_at_utc", ensure_utc(self.close_available_at_utc))

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker,
            "session_date": self.session_date.isoformat(),
            "open_price": self.open_price,
            "close_price": self.close_price,
            "price_basis": self.price_basis,
            "price_feed": self.price_feed,
            "open_available_at_utc": (self.open_available_at_utc.isoformat() if self.open_available_at_utc else None),
            "close_available_at_utc": (self.close_available_at_utc.isoformat() if self.close_available_at_utc else None),
            "clock_semantics": self.clock_semantics,
            "issuer_id": self.issuer_id,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> UnderlyingBar:
        return cls(
            ticker=str(raw["ticker"]),
            session_date=date.fromisoformat(str(raw["session_date"])),
            open_price=float(raw["open_price"]) if raw.get("open_price") is not None else None,
            close_price=float(raw["close_price"]) if raw.get("close_price") is not None else None,
            price_basis=raw.get("price_basis", "unknown"),
            price_feed=str(raw.get("price_feed", "sip")),
            open_available_at_utc=parse_utc_timestamp(raw.get("open_available_at_utc")),
            close_available_at_utc=parse_utc_timestamp(raw.get("close_available_at_utc")),
            clock_semantics=raw.get("clock_semantics", "historical_exchange_time_diagnostic"),
            issuer_id=str(raw["issuer_id"]) if raw.get("issuer_id") is not None else None,
        )


@dataclass(frozen=True, slots=True)
class CorporateAction:
    """Intervening corporate action affecting share-unit comparability between prior close and entry open."""

    ticker: str
    ex_date: date
    action_type: CorporateActionType
    split_ratio: float | None = None  # new_shares / old_shares, e.g. 2.0 for a 2-for-1 split
    reconciled: bool = False
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker,
            "ex_date": self.ex_date.isoformat(),
            "action_type": self.action_type,
            "split_ratio": self.split_ratio,
            "reconciled": self.reconciled,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CorporateAction:
        reconciled = _require_strict_bool(raw["reconciled"], "CorporateAction.reconciled") if "reconciled" in raw else False
        return cls(
            ticker=str(raw["ticker"]),
            ex_date=date.fromisoformat(str(raw["ex_date"])),
            action_type=raw["action_type"],
            split_ratio=float(raw["split_ratio"]) if raw.get("split_ratio") is not None else None,
            reconciled=reconciled,
            description=str(raw.get("description", "")),
        )


@dataclass(frozen=True, slots=True)
class VixObservation:
    """Market-wide CBOE VIX and VIX3M prior-session close observation."""

    session_date: date
    vix_close: float | None
    vix3m_close: float | None
    available_at_utc: datetime | None = None
    source: str = "cboe_daily_close"
    clock_semantics: ClockSemantics = "exchange_session_close_date_diagnostic"

    def __post_init__(self) -> None:
        if self.available_at_utc is not None:
            object.__setattr__(self, "available_at_utc", ensure_utc(self.available_at_utc))

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_date": self.session_date.isoformat(),
            "vix_close": self.vix_close,
            "vix3m_close": self.vix3m_close,
            "available_at_utc": self.available_at_utc.isoformat() if self.available_at_utc else None,
            "source": self.source,
            "clock_semantics": self.clock_semantics,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> VixObservation:
        return cls(
            session_date=date.fromisoformat(str(raw["session_date"])),
            vix_close=float(raw["vix_close"]) if raw.get("vix_close") is not None else None,
            vix3m_close=float(raw["vix3m_close"]) if raw.get("vix3m_close") is not None else None,
            available_at_utc=parse_utc_timestamp(raw.get("available_at_utc")),
            source=str(raw.get("source", "cboe_daily_close")),
            clock_semantics=raw.get("clock_semantics", "exchange_session_close_date_diagnostic"),
        )


@dataclass(frozen=True, slots=True)
class EventFeatureRow:
    """Deterministic output row for one earnings event with full provenance, clocks, and separate missingness."""

    # Identity & provenance
    event_id: str
    issuer_id: str
    issuer_id_status: str
    membership_status: str
    release_confirmation_basis: str
    ticker: str
    catalyst_source: str
    liquidity_bucket: str
    clock_semantics: str
    input_provenance_sha256: str
    config_sha256: str

    # Event window & clocks
    entry_session_date: str
    prior_session_date: str | None
    prior_session_is_early_close: bool | None
    prior_close_utc: str | None
    predetermined_close_anchor_utc: str | None
    entry_open_utc: str | None
    decision_cutoff_utc: str | None
    first_public_release_utc: str
    confirmation_available_utc: str | None
    revision_count: int

    # Separate source statuses (preserve independent missingness)
    event_status: str
    gap_status: str
    options_status: str
    vix_status: str
    row_status: str
    exclusion_reasons: tuple[str, ...] = field(default_factory=tuple)

    # Diagnostic coverage flags (explicitly separated from evidence-qualified executable arms)
    diagnostic_overnight_window: bool = False
    diagnostic_gap_covered: bool = False
    diagnostic_vix_covered: bool = False
    diagnostic_gap_and_vix_covered: bool = False

    # Evidence-qualified executable arm eligibility flags (Arms A, B, C, D in PLAN.md Section 2)
    eligible_arm_a: bool = False
    eligible_arm_b: bool = False
    eligible_arm_c: bool = False
    eligible_arm_d: bool = False

    # Underlying gap values
    prior_close_raw: float | None = None
    prior_close_reconciled: float | None = None
    entry_session_open: float | None = None
    price_basis_reconciliation: str | None = None
    signed_gap: float | None = None

    # Pre-release straddle-implied move proxy values (explicitly NOT a probability)
    straddle_proxy_label: str = "straddle_implied_move_proxy"
    selected_expiry_date: str | None = None
    selected_dte_calendar_days: int | None = None
    selected_strike: float | None = None
    call_contract_symbol: str | None = None
    put_contract_symbol: str | None = None
    call_quote_utc: str | None = None
    put_quote_utc: str | None = None
    spot_utc: str | None = None
    call_receipt_utc: str | None = None
    put_receipt_utc: str | None = None
    spot_receipt_utc: str | None = None
    observation_anchor_utc: str | None = None
    call_mid: float | None = None
    put_mid: float | None = None
    call_relative_spread: float | None = None
    put_relative_spread: float | None = None
    synchronized_spot: float | None = None
    implied_move: float | None = None
    gap_in_implied_moves: float | None = None

    # Market-wide VIX term-structure context (prior-session aligned)
    vix_session_date: str | None = None
    vix_close: float | None = None
    vix3m_close: float | None = None
    vix_term_ratio: float | None = None
    signed_gap_x_vix_term_ratio: float | None = None

    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["exclusion_reasons"] = list(self.exclusion_reasons)
        return d
