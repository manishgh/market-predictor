from __future__ import annotations

import ast
from pathlib import Path

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "src" / "market_predictor"
REPOSITORY_ROOT = PACKAGE_ROOT.parents[1]
TEST_ROOT = REPOSITORY_ROOT / "tests"
SCRIPT_ROOT = REPOSITORY_ROOT / "scripts"
PRODUCTION_PACKAGES = (
    "core",
    "sources",
    "evidence",
    "universe",
    "collection",
    "catalysts",
    "features",
    "modeling",
    "cohorts",
    "swing",
    "investment",
    "governance",
    "serving",
)
RETIRED_LEGACY_PACKAGES = (
    "research_lane",
    "catalyst_model_lab",
    "research",
    "edge_rebuild",
    "intraday",
)
RETIRED_LEGACY_MODULE_PREFIXES = tuple(f"market_predictor.{name}" for name in RETIRED_LEGACY_PACKAGES)
FORBIDDEN_DEPENDENCIES = ("market_predictor.research", "market_predictor.commands")
MODELING_FORBIDDEN_DEPENDENCIES = (
    "market_predictor.swing",
    "market_predictor.investment",
    "market_predictor.intraday",
    "market_predictor.research",
    "market_predictor.research_lane",
    "market_predictor.catalyst_model_lab",
    "market_predictor.serving",
    "market_predictor.governance",
    "market_predictor.cohorts",
)
GOVERNANCE_FORBIDDEN_DEPENDENCIES = (
    "market_predictor.serving",
    "market_predictor.edge_rebuild.serving",
    "market_predictor.edge_rebuild.swing_live",
    "market_predictor.edge_rebuild.policy",
    "market_predictor.prediction_service",
)
INTRADAY_FORBIDDEN_DEPENDENCIES = ("market_predictor.governance",)
SERVING_FORBIDDEN_DEPENDENCIES = (
    "market_predictor.edge_rebuild",
    "market_predictor.research_api",
    "market_predictor.cohorts",
)
COHORTS_ALLOWED_DEPENDENCIES = (
    "market_predictor.catalysts",
    "market_predictor.cohorts",
    "market_predictor.core",
    "market_predictor.evidence",
    "market_predictor.features",
    "market_predictor.heavy_jobs",
    "market_predictor.modeling",
    "market_predictor.process_memory",
    "market_predictor.resources",
    "market_predictor.universe",
)
RESEARCH_API_FORBIDDEN_DEPENDENCIES = (
    "market_predictor.research_lane",
)
# Governance maturation calls into swing evaluation; any swing import of governance would form a cycle.
SWING_FORBIDDEN_DEPENDENCIES = ("market_predictor.edge_rebuild", "market_predictor.governance")
INVESTMENT_FORBIDDEN_DEPENDENCIES = (
    "market_predictor.edge_rebuild", "market_predictor.governance", "market_predictor.serving",
)
UNIVERSE_ALLOWED_DEPENDENCIES = (
    "market_predictor.core",
    "market_predictor.evidence",
    "market_predictor.sources",
    "market_predictor.universe",
    "market_predictor.canonical",
    "market_predictor.locking",
    "market_predictor.resources",
)
COLLECTION_ALLOWED_DEPENDENCIES = (
    "market_predictor.canonical",
    "market_predictor.collection",
    "market_predictor.core",
    "market_predictor.evidence",
    "market_predictor.heavy_jobs",
    "market_predictor.locking",
    "market_predictor.resources",
    "market_predictor.sources",
    "market_predictor.universe",
)
SOURCES_ALLOWED_DEPENDENCIES = (
    "market_predictor.config",
    "market_predictor.core",
    "market_predictor.evidence",
    "market_predictor.locking",
    "market_predictor.resources",
    "market_predictor.schemas",
    "market_predictor.sources",
)
CATALYSTS_ALLOWED_DEPENDENCIES = (
    "market_predictor.canonical",
    "market_predictor.catalysts",
    "market_predictor.core",
    "market_predictor.evidence",
    "market_predictor.resources",
    "market_predictor.sources",
    "market_predictor.universe",
)
FEATURES_ALLOWED_DEPENDENCIES = (
    "market_predictor.canonical",
    "market_predictor.catalysts",
    "market_predictor.config",
    "market_predictor.core",
    "market_predictor.evidence",
    "market_predictor.features",
    "market_predictor.resources",
    "market_predictor.sources",
    "market_predictor.universe",
)
FEATURES_FORBIDDEN_EXTERNAL_DEPENDENCIES = (
    "sklearn",
    "xgboost",
)
REMOVED_PRODUCTION_MODULES = (
    "market_predictor.intraday.datasets.history_collection",
    "market_predictor.intraday.datasets.prospective_sip_session",
    "market_predictor.intraday.datasets.prospective_broker_actions",
    "market_predictor.intraday_confirmation",
    "market_predictor.intraday_enrichment",
    "market_predictor.intraday_catalysts",
    "market_predictor.intraday_universe",
    "market_predictor.research.intraday_cross_sectional",
    "market_predictor.catalysts.issuer_events.initial_fit_derivation",
    "market_predictor.catalysts.issuer_events.monthly_authority",
    "market_predictor.catalysts.issuer_events.monthly_preparation",
    "market_predictor.edge_rebuild.swing_history_collection",
    "market_predictor.edge_rebuild.serving",
    "market_predictor.edge_rebuild.swing_live",
    "market_predictor.edge_rebuild.policy",
    "market_predictor.prediction_service",
    "market_predictor.prediction_contracts",
    "market_predictor.prediction_snapshot",
    "market_predictor.serving_bundle",
    "market_predictor.serving_context",
    "market_predictor.edge_rebuild.swing_features",
    "market_predictor.edge_rebuild.swing_selection",
    "market_predictor.edge_rebuild.swing_catalyst_features",
    "market_predictor.edge_rebuild.swing_filters",
    "market_predictor.edge_rebuild.swing_pipeline_steps",
    "market_predictor.serving.contracts",
    "market_predictor.outcome_intents",
    "market_predictor.investment_replay",
    "market_predictor.drift",
    "market_predictor.drift_policy",
    "market_predictor.prediction_policy",
    "market_predictor.outcome_contracts",
    "market_predictor.outcome_maturation",
    "market_predictor.outcome_repository",
    "market_predictor.outcome_worker",
    "market_predictor.performance_monitoring",
    "market_predictor.swing.contracts.prediction_policy",
    "market_predictor.edge_rebuild.benchmark_history",
    "market_predictor.edge_rebuild.broad_intraday_history",
    "market_predictor.edge_rebuild.extended_session_context",
    "market_predictor.edge_rebuild.prospective_analyst_revision_horizon",
    "market_predictor.edge_rebuild.prospective_broker_actions",
    "market_predictor.edge_rebuild.prospective_sip_session",
    "market_predictor.edge_rebuild.contracts",
    "market_predictor.edge_rebuild.readiness",
    "market_predictor.edge_rebuild.catalyst_authority",
    "market_predictor.edge_rebuild.corpus_integrity",
    "market_predictor.edge_rebuild.cross_sectional",
    "market_predictor.edge_rebuild.global_event_authority",
    "market_predictor.edge_rebuild.global_event_collection",
    "market_predictor.edge_rebuild.history_collection",
    "market_predictor.edge_rebuild.history_materialization",
    "market_predictor.edge_rebuild.history_contracts",
    "market_predictor.edge_rebuild.issuer_event_family_authority",
    "market_predictor.edge_rebuild.issuer_event_precision_audit",
    "market_predictor.edge_rebuild.labeling",
    "market_predictor.edge_rebuild.one_minute_coverage",
    "market_predictor.edge_rebuild.pipeline",
    "market_predictor.edge_rebuild.sec_filing_authority",
    "market_predictor.edge_rebuild.sec_filing_collection",
    "market_predictor.edge_rebuild.sec_identity_authority",
    "market_predictor.edge_rebuild.selected_session_history",
    "market_predictor.edge_rebuild.sp500_memberships",
    "market_predictor.edge_rebuild.sp500_observed_memberships",
    "market_predictor.edge_rebuild.sp500_transitions",
    "market_predictor.edge_rebuild.strategy_contract",
    "market_predictor.edge_rebuild.swing_artifact_contracts",
    "market_predictor.edge_rebuild.technical_relationships",
    "market_predictor.edge_rebuild.universe_identity",
    "market_predictor.edge_rebuild.volume_bars",
    "market_predictor.swing.news_history",
    "market_predictor.swing.news_history_audit",
    "market_predictor.swing.event_attribution",
    "market_predictor.swing.event_attribution_history",
    "market_predictor.swing.event_families",
    "market_predictor.swing.event_relevance",
    "market_predictor.symbols",
    # Day-trading prediction retirement; intraday.contracts stays pinned until its evidence is re-issued.
    "market_predictor.evidence.readiness_authority",
    "market_predictor.readiness",
    "market_predictor.governance.readiness",
    "market_predictor.serving.decision_policy",
    "market_predictor.serving.model_context",
    "market_predictor.intraday.audits",
    "market_predictor.intraday.contracts.dataset_schemas",
    "market_predictor.intraday.contracts.history_collection",
    "market_predictor.intraday.contracts.lineage",
    "market_predictor.intraday.dataset",
    "market_predictor.intraday.datasets",
    "market_predictor.intraday.evaluation",
    "market_predictor.intraday.features",
    "market_predictor.intraday.labels",
    "market_predictor.intraday.model",
    "market_predictor.intraday.promotion",
    "market_predictor.intraday.specialist_collection",
    "market_predictor.intraday.specialist_contracts",
    "market_predictor.intraday.specialist_coverage",
    "market_predictor.intraday.specialist_dataset",
    "market_predictor.intraday.specialist_experiments",
    "market_predictor.intraday.specialist_model",
    "market_predictor.intraday.specialist_training_data",
    "market_predictor.intraday.training",
    "market_predictor.sources.ictax",
)
REMOVED_EDGE_REBUILD_FILES = (
    "benchmark_history.py",
    "broad_intraday_history.py",
    "extended_session_context.py",
    "prospective_analyst_revision_horizon.py",
    "prospective_broker_actions.py",
    "prospective_sip_session.py",
    "contracts.py",
    "readiness.py",
    "catalyst_authority.py",
    "corpus_integrity.py",
    "cross_sectional.py",
    "global_event_authority.py",
    "global_event_collection.py",
    "history_collection.py",
    "history_materialization.py",
    "history_contracts.py",
    "issuer_event_family_authority.py",
    "issuer_event_precision_audit.py",
    "labeling.py",
    "one_minute_coverage.py",
    "pipeline.py",
    "sec_filing_authority.py",
    "sec_filing_collection.py",
    "sec_identity_authority.py",
    "selected_session_history.py",
    "sp500_memberships.py",
    "sp500_observed_memberships.py",
    "sp500_transitions.py",
    "strategy_contract.py",
    "swing_artifact_contracts.py",
    "technical_relationships.py",
    "universe_identity.py",
    "volume_bars.py",
    "serving.py",
    "swing_live.py",
    "policy.py",
    "swing_features.py",
    "swing_selection.py",
    "swing_catalyst_features.py",
    "swing_filters.py",
    "swing_pipeline_steps.py",
)
REMOVED_MIGRATED_FILES = (
    "symbols.py",
    "swing/news_history.py",
    "swing/news_history_audit.py",
    "swing/event_attribution.py",
    "swing/event_attribution_history.py",
    "swing/event_families.py",
    "swing/event_relevance.py",
    "swing/contracts.py",
    "swing/labels.py",
    "prediction_service.py",
    "prediction_contracts.py",
    "prediction_snapshot.py",
    "serving_bundle.py",
    "serving_context.py",
    "outcome_intents.py",
    "investment_replay.py",
    "serving/contracts.py",
    "drift.py",
    "drift_policy.py",
    "prediction_policy.py",
    "outcome_contracts.py",
    "outcome_maturation.py",
    "outcome_repository.py",
    "outcome_worker.py",
    "performance_monitoring.py",
    "sources/ictax.py",
)
REMOVED_ACTIVE_SYMBOLS = (
    "GLOBAL_EVENT_QUERY_POLICY_V1",
    "GdeltCollectionRequest",
    "GdeltFetchResult",
    "GdeltFetcher",
    "fetch_gdelt_doc_api",
    "validate_gdelt_collection_request",
)


def test_production_packages_do_not_depend_on_research_or_command_adapters() -> None:
    violations: list[str] = []
    for package_name in PRODUCTION_PACKAGES:
        package = PACKAGE_ROOT / package_name
        if not package.exists():
            continue
        for path in package.rglob("*.py"):
            violations.extend(_forbidden_imports(path))

    assert not violations, "Production dependency violations:\n" + "\n".join(sorted(violations))


def test_chronology_named_v3_package_is_absent() -> None:
    assert not (PACKAGE_ROOT / "v3").exists()


def test_production_tree_has_no_module_package_name_collisions() -> None:
    assert not _module_package_collisions(PACKAGE_ROOT)


def test_modeling_package_is_horizon_neutral() -> None:
    violations: list[str] = []
    for path in (PACKAGE_ROOT / "modeling").rglob("*.py"):
        for node, imported_name in _module_imports(path):
            if _matches_any_dependency(
                imported_name,
                MODELING_FORBIDDEN_DEPENDENCIES,
            ):
                relative_path = path.relative_to(PACKAGE_ROOT.parent)
                violations.append(f"{relative_path}:{node.lineno}: {imported_name}")

    assert not violations, "Modeling horizon violations:\n" + "\n".join(sorted(violations))


@pytest.mark.parametrize(
    ("package_name", "forbidden_dependencies"),
    (
        ("governance", GOVERNANCE_FORBIDDEN_DEPENDENCIES),
        ("serving", SERVING_FORBIDDEN_DEPENDENCIES),
        ("swing", SWING_FORBIDDEN_DEPENDENCIES),
        ("investment", INVESTMENT_FORBIDDEN_DEPENDENCIES),
    ),
)
def test_production_dependency_direction_is_enforced(
    package_name: str,
    forbidden_dependencies: tuple[str, ...],
) -> None:
    violations: list[str] = []
    for path in (PACKAGE_ROOT / package_name).rglob("*.py"):
        for node, imported_name in _module_imports(path):
            if _matches_any_dependency(imported_name, forbidden_dependencies):
                relative_path = path.relative_to(PACKAGE_ROOT.parent)
                violations.append(f"{relative_path}:{node.lineno}: {imported_name}")
    assert not violations, f"{package_name} dependency violations:\n" + "\n".join(sorted(violations))


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.governance.outcomes.sessions",
        "from market_predictor.governance.outcomes import sessions",
        "from market_predictor.governance.outcomes.sessions import horizon_last_close",
        "from market_predictor.governance import outcomes",
        "import market_predictor.governance",
    ),
)
def test_swing_governance_guard_recognizes_every_import_form(statement: str) -> None:
    imported_names = tuple(name for node in ast.walk(ast.parse(statement)) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, SWING_FORBIDDEN_DEPENDENCIES) for name in imported_names)


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.edge_rebuild.contracts",
        "from market_predictor.edge_rebuild import contracts",
        "from market_predictor.edge_rebuild.contracts import EdgeRebuildReadinessConfig",
        "import market_predictor.edge_rebuild.readiness",
        "from market_predictor.edge_rebuild import readiness",
        "from market_predictor.edge_rebuild.readiness import run_edge_rebuild_readiness_audit",
    ),
)
def test_removed_readiness_import_guard_recognizes_every_import_form(
    statement: str,
) -> None:
    imported_names = tuple(name for node in ast.walk(ast.parse(statement)) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, REMOVED_PRODUCTION_MODULES) for name in imported_names)


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.edge_rebuild.serving",
        "from market_predictor.edge_rebuild import serving",
        "from market_predictor.edge_rebuild.serving import SwingInferenceEngine",
        "import market_predictor.edge_rebuild.swing_live",
        "from market_predictor.edge_rebuild import swing_live",
        "from market_predictor.edge_rebuild.swing_live import build_live_swing_features",
        "import market_predictor.edge_rebuild.policy",
        "from market_predictor.edge_rebuild import policy",
        "from market_predictor.edge_rebuild.policy import determine_final_signal",
        "import market_predictor.prediction_service",
        "from market_predictor import prediction_service",
        "from market_predictor.prediction_service import PredictionService",
        "import market_predictor.prediction_contracts",
        "from market_predictor.prediction_contracts import PredictionRequest",
        "import market_predictor.prediction_snapshot",
        "from market_predictor.prediction_snapshot import PredictionSnapshotStore",
        "import market_predictor.serving_bundle",
        "from market_predictor.serving_bundle import load_active_serving_bundle",
        "import market_predictor.serving_context",
        "from market_predictor.serving_context import ActiveModelContext",
        "import market_predictor.edge_rebuild.swing_features",
        "from market_predictor.edge_rebuild.swing_features import build_swing_feature_rows",
        "import market_predictor.edge_rebuild.swing_selection",
        "from market_predictor.edge_rebuild.swing_selection import select_swing_candidates",
        "import market_predictor.edge_rebuild.swing_catalyst_features",
        "from market_predictor.edge_rebuild.swing_catalyst_features import aggregate_catalyst_features",
        "import market_predictor.edge_rebuild.swing_filters",
        "from market_predictor.edge_rebuild.swing_filters import apply_swing_filters",
        "import market_predictor.edge_rebuild.swing_pipeline_steps",
        "from market_predictor.edge_rebuild.swing_pipeline_steps import SetupComponentsStep",
        "import market_predictor.serving.contracts",
        "from market_predictor.serving.contracts import PredictionRequest",
        "import market_predictor.outcome_intents",
        "from market_predictor.outcome_intents import register_snapshot_intents",
        "import market_predictor.investment_replay",
        "from market_predictor.investment_replay import InvestmentReplayService",
        "import market_predictor.drift",
        "from market_predictor.drift import audit_feature_drift",
        "import market_predictor.drift_policy",
        "from market_predictor.drift_policy import DriftPolicyV2",
        "import market_predictor.prediction_policy",
        "from market_predictor.prediction_policy import PredictionSelectionPolicy",
        "import market_predictor.outcome_contracts",
        "from market_predictor.outcome_contracts import MaturedOutcomeV1",
        "import market_predictor.outcome_maturation",
        "from market_predictor.outcome_maturation import mature_prediction",
        "import market_predictor.outcome_repository",
        "from market_predictor.outcome_repository import OutcomeRepository",
        "import market_predictor.outcome_worker",
        "from market_predictor.outcome_worker import mature_pending_intents",
        "import market_predictor.performance_monitoring",
        "from market_predictor.performance_monitoring import build_performance_cohorts",
        "from market_predictor.swing.contracts.prediction_policy import SwingPredictionPolicy",
    ),
)
def test_removed_serving_import_guard_recognizes_every_import_form(
    statement: str,
) -> None:
    imported_names = tuple(name for node in ast.walk(ast.parse(statement)) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, REMOVED_PRODUCTION_MODULES) for name in imported_names)


@pytest.mark.parametrize(
    ("statement", "package_name"),
    (
        ("import market_predictor.swing", "market_predictor.modeling"),
        (
            "import market_predictor.intraday.features as features",
            "market_predictor.modeling",
        ),
        ("from market_predictor import swing", "market_predictor.modeling"),
        (
            "from market_predictor.intraday import dataset",
            "market_predictor.modeling",
        ),
        ("from .. import swing", "market_predictor.modeling"),
        (
            "from ..intraday.features import labels",
            "market_predictor.modeling",
        ),
    ),
)
def test_modeling_horizon_guard_recognizes_every_import_form(
    statement: str,
    package_name: str,
) -> None:
    imported_names = tuple(name for node in ast.walk(ast.parse(statement)) for name in _imported_names(node, package_name=package_name))
    assert any(_matches_any_dependency(name, MODELING_FORBIDDEN_DEPENDENCIES) for name in imported_names)


def test_module_package_collision_guard_detects_shadow_module(tmp_path: Path) -> None:
    package = tmp_path / "example"
    package.mkdir()
    (package / "signals.py").write_text("VALUE = 1\n", encoding="utf-8")
    (package / "signals").mkdir()
    (package / "signals" / "__init__.py").write_text("VALUE = 2\n", encoding="utf-8")

    assert _module_package_collisions(package) == ("signals.py <-> signals/",)


def test_removed_intraday_shadow_modules_are_absent() -> None:
    assert not (PACKAGE_ROOT / "intraday" / "contracts.py").exists()
    assert not (PACKAGE_ROOT / "intraday" / "evaluation.py").exists()


def test_universe_package_uses_only_approved_dependency_layers() -> None:
    violations: list[str] = []
    for path in (PACKAGE_ROOT / "universe").rglob("*.py"):
        for node, imported_name in _module_imports(path):
            if not imported_name.startswith("market_predictor."):
                continue
            if _matches_any_dependency(imported_name, UNIVERSE_ALLOWED_DEPENDENCIES):
                continue
            relative_path = path.relative_to(PACKAGE_ROOT.parent)
            violations.append(f"{relative_path}:{node.lineno}: {imported_name}")

    assert not violations, "Universe dependency violations:\n" + "\n".join(sorted(violations))


def test_collection_package_uses_only_approved_dependency_layers() -> None:
    violations: list[str] = []
    for path in (PACKAGE_ROOT / "collection").rglob("*.py"):
        for node, imported_name in _module_imports(path):
            if not imported_name.startswith("market_predictor."):
                continue
            if _matches_any_dependency(imported_name, COLLECTION_ALLOWED_DEPENDENCIES):
                continue
            relative_path = path.relative_to(PACKAGE_ROOT.parent)
            violations.append(f"{relative_path}:{node.lineno}: {imported_name}")

    assert not violations, "Collection dependency violations:\n" + "\n".join(sorted(violations))


def test_source_package_uses_only_approved_dependency_layers() -> None:
    violations: list[str] = []
    for path in (PACKAGE_ROOT / "sources").rglob("*.py"):
        for node, imported_name in _module_imports(path):
            if not imported_name.startswith("market_predictor."):
                continue
            if _matches_any_dependency(imported_name, SOURCES_ALLOWED_DEPENDENCIES):
                continue
            relative_path = path.relative_to(PACKAGE_ROOT.parent)
            violations.append(f"{relative_path}:{node.lineno}: {imported_name}")

    assert not violations, "Source dependency violations:\n" + "\n".join(sorted(violations))


def test_catalyst_package_uses_only_approved_dependency_layers() -> None:
    violations: list[str] = []
    for path in (PACKAGE_ROOT / "catalysts").rglob("*.py"):
        for node, imported_name in _module_imports(path):
            if not imported_name.startswith("market_predictor."):
                continue
            if _matches_any_dependency(imported_name, CATALYSTS_ALLOWED_DEPENDENCIES):
                continue
            relative_path = path.relative_to(PACKAGE_ROOT.parent)
            violations.append(f"{relative_path}:{node.lineno}: {imported_name}")

    assert not violations, "Catalyst dependency violations:\n" + "\n".join(sorted(violations))


def test_features_package_uses_only_approved_dependency_layers_and_zero_ml_deps() -> None:
    violations: list[str] = []
    for path in (PACKAGE_ROOT / "features").rglob("*.py"):
        for node, imported_name in _module_imports(path):
            if _matches_any_dependency(imported_name, FEATURES_FORBIDDEN_EXTERNAL_DEPENDENCIES):
                relative_path = path.relative_to(PACKAGE_ROOT.parent)
                violations.append(f"{relative_path}:{node.lineno}: {imported_name}")
                continue
            if not imported_name.startswith("market_predictor."):
                continue
            if _matches_any_dependency(imported_name, FEATURES_ALLOWED_DEPENDENCIES):
                continue
            relative_path = path.relative_to(PACKAGE_ROOT.parent)
            violations.append(f"{relative_path}:{node.lineno}: {imported_name}")

    assert not violations, "Features dependency violations:\n" + "\n".join(sorted(violations))


@pytest.mark.parametrize(
    "statement",
    (
        "import sklearn",
        "from sklearn.linear_model import Ridge",
        "import xgboost as xgb",
        "from xgboost import XGBRegressor",
        "from market_predictor.research_lane import panel",
        "import market_predictor.catalyst_model_lab.schemas",
        "from market_predictor.serving import service",
        "import market_predictor.governance",
        "from market_predictor.research import investment_features",
    ),
)
def test_features_dependency_guard_recognizes_forbidden_import_forms(statement: str) -> None:
    tree = ast.parse(statement)
    imported_names = tuple(name for node in ast.walk(tree) for name in _imported_names(node))
    is_forbidden = any(
        _matches_any_dependency(name, FEATURES_FORBIDDEN_EXTERNAL_DEPENDENCIES)
        or (name.startswith("market_predictor.") and not _matches_any_dependency(name, FEATURES_ALLOWED_DEPENDENCIES))
        for name in imported_names
    )
    assert is_forbidden


def test_removed_production_modules_have_no_imports_or_files() -> None:
    violations: list[str] = []
    for root in (PACKAGE_ROOT, TEST_ROOT, SCRIPT_ROOT):
        if not root.exists():
            continue
        for path in root.rglob("*.py"):
            for node, imported_name in _module_imports(path):
                if _matches_any_dependency(imported_name, REMOVED_PRODUCTION_MODULES):
                    relative_path = path.relative_to(REPOSITORY_ROOT)
                    violations.append(f"{relative_path}:{node.lineno}: {imported_name}")

    old_package = PACKAGE_ROOT / "edge_rebuild"
    remaining_files = [str(old_package / name) for name in REMOVED_EDGE_REBUILD_FILES if (old_package / name).exists()]
    remaining_files.extend(
        str(PACKAGE_ROOT / relative_path) for relative_path in REMOVED_MIGRATED_FILES if (PACKAGE_ROOT / relative_path).exists()
    )
    assert not remaining_files, "Removed production files still exist:\n" + "\n".join(remaining_files)
    assert not violations, "Removed production imports remain:\n" + "\n".join(sorted(violations))


def test_retired_day_trading_helpers_and_research_have_no_source_files() -> None:
    for name in ("intraday_confirmation", "intraday_enrichment", "intraday_catalysts", "intraday_universe"):
        assert not (PACKAGE_ROOT / f"{name}.py").exists()
    assert not list((PACKAGE_ROOT / "research" / "intraday_cross_sectional").glob("*.py"))


def test_retired_legacy_packages_have_no_files_or_imports() -> None:
    remaining_files: list[str] = []
    for package_name in RETIRED_LEGACY_PACKAGES:
        package_dir = PACKAGE_ROOT / package_name
        if package_dir.exists():
            remaining_files.extend(str(path.relative_to(REPOSITORY_ROOT)) for path in sorted(package_dir.rglob("*.py")))
        module_file = PACKAGE_ROOT / f"{package_name}.py"
        if module_file.exists():
            remaining_files.append(str(module_file.relative_to(REPOSITORY_ROOT)))

    violations: list[str] = []
    for root in (PACKAGE_ROOT, TEST_ROOT, SCRIPT_ROOT):
        if not root.exists():
            continue
        for path in root.rglob("*.py"):
            for node, imported_name in _module_imports(path):
                if _matches_any_dependency(imported_name, RETIRED_LEGACY_MODULE_PREFIXES):
                    relative_path = path.relative_to(REPOSITORY_ROOT)
                    violations.append(f"{relative_path}:{node.lineno}: {imported_name}")

    assert not remaining_files, "Retired legacy package files still exist:\n" + "\n".join(remaining_files)
    assert not violations, "Retired legacy package imports remain:\n" + "\n".join(sorted(violations))


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.edge_rebuild.corpus_integrity",
        "import market_predictor.edge_rebuild.corpus_integrity as integrity",
        "from market_predictor.edge_rebuild import corpus_integrity",
        "from market_predictor.edge_rebuild.corpus_integrity import IntegrityThresholds",
    ),
)
def test_removed_authority_import_guard_recognizes_every_import_form(statement: str) -> None:
    tree = ast.parse(statement)
    imported_names = tuple(name for node in ast.walk(tree) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, REMOVED_PRODUCTION_MODULES) for name in imported_names)


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.edge_rebuild.sec_filing_collection",
        "import market_predictor.edge_rebuild.sec_filing_collection as collection",
        "from market_predictor.edge_rebuild import sec_filing_collection",
        "from market_predictor.edge_rebuild.sec_filing_collection import SecFilingCollection",
        "import market_predictor.edge_rebuild.sec_filing_authority",
        "import market_predictor.edge_rebuild.sec_filing_authority as authority",
        "from market_predictor.edge_rebuild import sec_filing_authority",
        "from market_predictor.edge_rebuild.sec_filing_authority import SecFilingDecisionAuthority",
    ),
)
def test_removed_sec_filing_import_guard_recognizes_every_import_form(statement: str) -> None:
    tree = ast.parse(statement)
    imported_names = tuple(name for node in ast.walk(tree) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, REMOVED_PRODUCTION_MODULES) for name in imported_names)


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.edge_rebuild.global_event_collection",
        "from market_predictor.edge_rebuild import global_event_collection",
        "from market_predictor.edge_rebuild.global_event_collection import GdeltGlobalEventCollection",
        "import market_predictor.edge_rebuild.global_event_authority",
        "from market_predictor.edge_rebuild import global_event_authority",
        "from market_predictor.edge_rebuild.global_event_authority import GlobalEventAuthority",
    ),
)
def test_removed_global_event_import_guard_recognizes_every_import_form(statement: str) -> None:
    tree = ast.parse(statement)
    imported_names = tuple(name for node in ast.walk(tree) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, REMOVED_PRODUCTION_MODULES) for name in imported_names)


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.symbols",
        "from market_predictor import symbols",
        "from market_predictor.symbols import canonical_symbol",
        "import market_predictor.swing.news_history",
        "from market_predictor.swing import news_history",
        "from market_predictor.swing.news_history import collect_alpaca_news_history",
        "import market_predictor.swing.news_history_audit",
        "from market_predictor.swing.news_history_audit import audit_alpaca_news_history",
    ),
)
def test_removed_issuer_news_import_guard_recognizes_every_import_form(statement: str) -> None:
    tree = ast.parse(statement)
    imported_names = tuple(name for node in ast.walk(tree) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, REMOVED_PRODUCTION_MODULES) for name in imported_names)


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.swing.event_families",
        "from market_predictor.swing import event_families",
        "from market_predictor.swing.event_families import classify_event_families",
        "import market_predictor.swing.event_relevance",
        "from market_predictor.swing.event_relevance import add_event_relevance",
        "import market_predictor.swing.event_attribution",
        "from market_predictor.swing.event_attribution import build_event_security_relations",
        "import market_predictor.swing.event_attribution_history",
        "from market_predictor.swing.event_attribution_history import load_event_attribution_history",
    ),
)
def test_removed_issuer_event_foundation_import_guard_recognizes_every_import_form(statement: str) -> None:
    tree = ast.parse(statement)
    imported_names = tuple(name for node in ast.walk(tree) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, REMOVED_PRODUCTION_MODULES) for name in imported_names)


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.edge_rebuild.catalyst_authority",
        "import market_predictor.edge_rebuild.catalyst_authority as authority",
        "from market_predictor.edge_rebuild import catalyst_authority",
        "from market_predictor.edge_rebuild.catalyst_authority import CatalystDecisionAuthority",
    ),
)
def test_removed_catalyst_decision_authority_import_guard_recognizes_every_import_form(statement: str) -> None:
    tree = ast.parse(statement)
    imported_names = tuple(name for node in ast.walk(tree) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, REMOVED_PRODUCTION_MODULES) for name in imported_names)


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.edge_rebuild.issuer_event_family_authority",
        "import market_predictor.edge_rebuild.issuer_event_family_authority as authority",
        "from market_predictor.edge_rebuild import issuer_event_family_authority",
        "from market_predictor.edge_rebuild.issuer_event_family_authority import IssuerEventFamilyAuthority",
    ),
)
def test_removed_issuer_family_authority_import_guard_recognizes_every_import_form(statement: str) -> None:
    tree = ast.parse(statement)
    imported_names = tuple(name for node in ast.walk(tree) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, REMOVED_PRODUCTION_MODULES) for name in imported_names)


def test_swing_and_intraday_packages_do_not_import_each_other() -> None:
    violations: list[str] = []
    assert not (PACKAGE_ROOT / "intraday").exists()
    for path in (PACKAGE_ROOT / "swing").rglob("*.py"):
        for node, imported_name in _module_imports(path):
            if _matches_any_dependency(imported_name, ("market_predictor.intraday",)):
                relative_path = path.relative_to(REPOSITORY_ROOT)
                violations.append(f"{relative_path}:{node.lineno}: {imported_name}")

    assert not violations, "Cross-horizon dependency violations:\n" + "\n".join(sorted(violations))


@pytest.mark.parametrize(
    ("statement", "forbidden_dependency"),
    (
        ("import market_predictor.intraday", "market_predictor.intraday"),
        ("from market_predictor import intraday", "market_predictor.intraday"),
        ("from market_predictor.intraday.datasets import event_preflight", "market_predictor.intraday"),
        ("import market_predictor.swing", "market_predictor.swing"),
        ("from market_predictor import swing", "market_predictor.swing"),
        ("from market_predictor.swing.features import catalyst_decision_authority", "market_predictor.swing"),
    ),
)
def test_cross_horizon_dependency_guard_recognizes_import_forms(
    statement: str,
    forbidden_dependency: str,
) -> None:
    tree = ast.parse(statement)
    imported_names = tuple(name for node in ast.walk(tree) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, (forbidden_dependency,)) for name in imported_names)


def test_rule_variant_helper_has_one_semantic_owner() -> None:
    expected_owner = PACKAGE_ROOT / "catalysts" / "issuer_events" / "classification.py"
    definitions: list[Path] = []
    forbidden_imports: list[str] = []
    for root in (PACKAGE_ROOT, TEST_ROOT, SCRIPT_ROOT):
        if not root.exists():
            continue
        for path in root.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
            if any(
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "issuer_event_rule_variant"
                for node in ast.walk(tree)
            ):
                definitions.append(path)
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom):
                    continue
                if node.module != "market_predictor.edge_rebuild.issuer_event_precision_audit":
                    continue
                if any(alias.name == "issuer_event_rule_variant" for alias in node.names):
                    forbidden_imports.append(f"{path.relative_to(REPOSITORY_ROOT)}:{node.lineno}")

    assert definitions == [expected_owner]
    assert not forbidden_imports, "Rule-variant consumers import the old owner:\n" + "\n".join(forbidden_imports)


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.edge_rebuild.issuer_event_precision_audit",
        "import market_predictor.edge_rebuild.issuer_event_precision_audit as precision",
        "from market_predictor.edge_rebuild import issuer_event_precision_audit",
        "from market_predictor.edge_rebuild.issuer_event_precision_audit import IssuerEventPrecisionAudit",
    ),
)
def test_removed_precision_audit_import_guard_recognizes_every_import_form(
    statement: str,
) -> None:
    imported_names = tuple(name for node in ast.walk(ast.parse(statement)) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, REMOVED_PRODUCTION_MODULES) for name in imported_names)


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.edge_rebuild.strategy_contract",
        "import market_predictor.edge_rebuild.strategy_contract as contract",
        "from market_predictor.edge_rebuild import strategy_contract",
        "from market_predictor.edge_rebuild.strategy_contract import StrategyContract",
    ),
)
def test_removed_strategy_contract_import_guard_recognizes_every_import_form(
    statement: str,
) -> None:
    imported_names = tuple(name for node in ast.walk(ast.parse(statement)) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, REMOVED_PRODUCTION_MODULES) for name in imported_names)


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.edge_rebuild.pipeline",
        "import market_predictor.edge_rebuild.pipeline as pipeline",
        "from market_predictor.edge_rebuild import pipeline",
        "from market_predictor.edge_rebuild.pipeline import FeaturePipeline",
    ),
)
def test_removed_feature_pipeline_import_guard_recognizes_every_import_form(
    statement: str,
) -> None:
    imported_names = tuple(name for node in ast.walk(ast.parse(statement)) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, REMOVED_PRODUCTION_MODULES) for name in imported_names)


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.edge_rebuild.history_contracts",
        "import market_predictor.edge_rebuild.history_contracts as contracts",
        "from market_predictor.edge_rebuild import history_contracts",
        "from market_predictor.edge_rebuild.history_contracts import IntradayHistoryConfig",
    ),
)
def test_removed_intraday_history_contract_import_guard_recognizes_every_import_form(
    statement: str,
) -> None:
    imported_names = tuple(name for node in ast.walk(ast.parse(statement)) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, REMOVED_PRODUCTION_MODULES) for name in imported_names)


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.edge_rebuild.swing_artifact_contracts",
        "import market_predictor.edge_rebuild.swing_artifact_contracts as contracts",
        "from market_predictor.edge_rebuild import swing_artifact_contracts",
        "from market_predictor.edge_rebuild.swing_artifact_contracts import SWING_MATERIALIZATION_AUTHORITY_SCHEMA",
    ),
)
def test_removed_swing_materialization_contract_import_guard_recognizes_every_import_form(
    statement: str,
) -> None:
    imported_names = tuple(name for node in ast.walk(ast.parse(statement)) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, REMOVED_PRODUCTION_MODULES) for name in imported_names)


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.edge_rebuild.technical_relationships",
        "import market_predictor.edge_rebuild.technical_relationships as relationships",
        "from market_predictor.edge_rebuild import technical_relationships",
        "from market_predictor.edge_rebuild.technical_relationships import TechnicalRelationshipSpec",
    ),
)
def test_removed_swing_technical_relationship_import_guard_recognizes_every_import_form(
    statement: str,
) -> None:
    imported_names = tuple(name for node in ast.walk(ast.parse(statement)) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, REMOVED_PRODUCTION_MODULES) for name in imported_names)


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.edge_rebuild.cross_sectional",
        "import market_predictor.edge_rebuild.cross_sectional as cross_sectional",
        "from market_predictor.edge_rebuild import cross_sectional",
        "from market_predictor.edge_rebuild.cross_sectional import CrossSectionSpec",
    ),
)
def test_removed_swing_cross_sectional_import_guard_recognizes_every_import_form(
    statement: str,
) -> None:
    imported_names = tuple(name for node in ast.walk(ast.parse(statement)) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, REMOVED_PRODUCTION_MODULES) for name in imported_names)


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.edge_rebuild.labeling",
        "import market_predictor.edge_rebuild.labeling as labels",
        "from market_predictor.edge_rebuild import labeling",
        "from market_predictor.edge_rebuild.labeling import BarrierSpec",
    ),
)
def test_removed_labeling_import_guard_recognizes_every_import_form(
    statement: str,
) -> None:
    imported_names = tuple(name for node in ast.walk(ast.parse(statement)) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, REMOVED_PRODUCTION_MODULES) for name in imported_names)


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.edge_rebuild.volume_bars",
        "import market_predictor.edge_rebuild.volume_bars as volume_bars",
        "from market_predictor.edge_rebuild import volume_bars",
        "from market_predictor.edge_rebuild.volume_bars import VolumeBarBuildResult",
    ),
)
def test_removed_volume_bar_import_guard_recognizes_every_import_form(
    statement: str,
) -> None:
    imported_names = tuple(name for node in ast.walk(ast.parse(statement)) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, REMOVED_PRODUCTION_MODULES) for name in imported_names)


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.edge_rebuild.selected_session_history",
        "import market_predictor.edge_rebuild.selected_session_history as history",
        "from market_predictor.edge_rebuild import selected_session_history",
        "from market_predictor.edge_rebuild.selected_session_history import SelectedSession",
    ),
)
def test_removed_selected_session_history_import_guard_recognizes_every_import_form(
    statement: str,
) -> None:
    imported_names = tuple(name for node in ast.walk(ast.parse(statement)) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, REMOVED_PRODUCTION_MODULES) for name in imported_names)


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.edge_rebuild.history_materialization",
        "import market_predictor.edge_rebuild.history_materialization as materialization",
        "from market_predictor.edge_rebuild import history_materialization",
        "from market_predictor.edge_rebuild.history_materialization import SessionBounds",
    ),
)
def test_removed_history_materialization_import_guard_recognizes_every_import_form(
    statement: str,
) -> None:
    imported_names = tuple(name for node in ast.walk(ast.parse(statement)) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, REMOVED_PRODUCTION_MODULES) for name in imported_names)


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.edge_rebuild.history_collection",
        "import market_predictor.edge_rebuild.history_collection as collection",
        "from market_predictor.edge_rebuild import history_collection",
        "from market_predictor.edge_rebuild.history_collection import collect_intraday_history",
    ),
)
def test_removed_history_collection_import_guard_recognizes_every_import_form(
    statement: str,
) -> None:
    imported_names = tuple(name for node in ast.walk(ast.parse(statement)) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, REMOVED_PRODUCTION_MODULES) for name in imported_names)


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.edge_rebuild.one_minute_coverage",
        "import market_predictor.edge_rebuild.one_minute_coverage as coverage",
        "from market_predictor.edge_rebuild import one_minute_coverage",
        "from market_predictor.edge_rebuild.one_minute_coverage import load_complete_one_minute_coverage",
    ),
)
def test_removed_one_minute_coverage_import_guard_recognizes_every_import_form(
    statement: str,
) -> None:
    imported_names = tuple(name for node in ast.walk(ast.parse(statement)) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, REMOVED_PRODUCTION_MODULES) for name in imported_names)


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.edge_rebuild.benchmark_history",
        "import market_predictor.edge_rebuild.benchmark_history as benchmark",
        "from market_predictor.edge_rebuild import benchmark_history",
        "from market_predictor.edge_rebuild.benchmark_history import build_selected_session_benchmark_plan",
    ),
)
def test_removed_benchmark_history_import_guard_recognizes_every_import_form(
    statement: str,
) -> None:
    imported_names = tuple(name for node in ast.walk(ast.parse(statement)) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, REMOVED_PRODUCTION_MODULES) for name in imported_names)


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.edge_rebuild.broad_intraday_history",
        "import market_predictor.edge_rebuild.broad_intraday_history as broad_history",
        "from market_predictor.edge_rebuild import broad_intraday_history",
        "from market_predictor.edge_rebuild.broad_intraday_history import build_broad_intraday_history_plan",
    ),
)
def test_removed_broad_intraday_history_import_guard_recognizes_every_import_form(
    statement: str,
) -> None:
    imported_names = tuple(name for node in ast.walk(ast.parse(statement)) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, REMOVED_PRODUCTION_MODULES) for name in imported_names)


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.edge_rebuild.extended_session_context",
        "import market_predictor.edge_rebuild.extended_session_context as context",
        "from market_predictor.edge_rebuild import extended_session_context",
        "from market_predictor.edge_rebuild.extended_session_context import build_extended_session_context_plan",
    ),
)
def test_removed_extended_session_context_import_guard_recognizes_every_import_form(
    statement: str,
) -> None:
    imported_names = tuple(name for node in ast.walk(ast.parse(statement)) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, REMOVED_PRODUCTION_MODULES) for name in imported_names)


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.edge_rebuild.prospective_sip_session",
        "import market_predictor.edge_rebuild.prospective_sip_session as session",
        "from market_predictor.edge_rebuild import prospective_sip_session",
        "from market_predictor.edge_rebuild.prospective_sip_session import collect_prospective_sip_session",
    ),
)
def test_removed_prospective_sip_session_import_guard_recognizes_every_import_form(
    statement: str,
) -> None:
    imported_names = tuple(name for node in ast.walk(ast.parse(statement)) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, REMOVED_PRODUCTION_MODULES) for name in imported_names)


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.edge_rebuild.prospective_broker_actions",
        "import market_predictor.edge_rebuild.prospective_broker_actions as actions",
        "from market_predictor.edge_rebuild import prospective_broker_actions",
        "from market_predictor.edge_rebuild.prospective_broker_actions import collect_prospective_broker_action_poll",
    ),
)
def test_removed_prospective_broker_actions_import_guard_recognizes_every_import_form(
    statement: str,
) -> None:
    imported_names = tuple(name for node in ast.walk(ast.parse(statement)) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, REMOVED_PRODUCTION_MODULES) for name in imported_names)


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.edge_rebuild.prospective_analyst_revision_horizon",
        "import market_predictor.edge_rebuild.prospective_analyst_revision_horizon as horizon",
        "from market_predictor.edge_rebuild import prospective_analyst_revision_horizon",
        "from market_predictor.edge_rebuild.prospective_analyst_revision_horizon import publish_prospective_analyst_revision_horizon",
    ),
)
def test_removed_prospective_analyst_horizon_import_guard_recognizes_every_import_form(
    statement: str,
) -> None:
    imported_names = tuple(name for node in ast.walk(ast.parse(statement)) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, REMOVED_PRODUCTION_MODULES) for name in imported_names)


def test_issuer_event_precision_governance_is_horizon_neutral() -> None:
    violations: list[str] = []
    package = PACKAGE_ROOT / "governance" / "issuer_event_precision"
    for path in package.rglob("*.py"):
        for node, imported_name in _module_imports(path):
            if imported_name.startswith(("market_predictor.swing", "market_predictor.intraday")):
                relative = path.relative_to(PACKAGE_ROOT.parent)
                violations.append(f"{relative}:{node.lineno}: {imported_name}")
    assert not violations, "Precision governance depends on a trading horizon:\n" + "\n".join(violations)


@pytest.mark.parametrize(
    "statement",
    (
        "issuer_event_rule_variant = classification.issuer_event_rule_variant",
        "issuer_event_rule_variant: object = classification.issuer_event_rule_variant",
        "import market_predictor.catalysts.issuer_events.classification as issuer_event_rule_variant",
        "from market_predictor.catalysts.issuer_events.classification import issuer_event_rule_variant",
        "from market_predictor.catalysts.issuer_events.classification import classify_event_families as issuer_event_rule_variant",
        "def issuer_event_rule_variant(row):\n    return row",
    ),
)
def test_rule_variant_owner_guard_detects_module_scope_rebinding(statement: str) -> None:
    assert _top_level_binding_lines(ast.parse(statement), "issuer_event_rule_variant")


def test_removed_global_event_api_names_are_absent_from_python_code() -> None:
    violations: list[str] = []
    for root in (PACKAGE_ROOT, TEST_ROOT, SCRIPT_ROOT):
        if not root.exists():
            continue
        for path in root.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            for node in ast.walk(tree):
                identifier = node.id if isinstance(node, ast.Name) else None
                attribute = node.attr if isinstance(node, ast.Attribute) else None
                matched = identifier or attribute
                if matched in REMOVED_ACTIVE_SYMBOLS:
                    relative_path = path.relative_to(REPOSITORY_ROOT)
                    violations.append(f"{relative_path}:{node.lineno}: {matched}")

    assert not violations, "Removed global-event API names remain:\n" + "\n".join(violations)


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.universe",
        "import market_predictor.universe as universe",
        "from market_predictor import universe",
        "from market_predictor.universe.sp500 import membership_authority",
        "from market_predictor.universe.sp500.membership_authority import publish_sp500_membership_authority",
    ),
)
def test_source_dependency_guard_recognizes_every_universe_import_form(statement: str) -> None:
    tree = ast.parse(statement)
    imported_names = tuple(name for node in ast.walk(tree) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, ("market_predictor.universe",)) for name in imported_names)
    assert not any(_matches_any_dependency(name, SOURCES_ALLOWED_DEPENDENCIES) for name in imported_names)


def test_serving_package_never_imports_research_api() -> None:
    violations: list[str] = []
    for path in (PACKAGE_ROOT / "serving").rglob("*.py"):
        for node, imported_name in _module_imports(path):
            if _matches_any_dependency(
                imported_name,
                ("market_predictor.research_api", "market_predictor.cohorts"),
            ):
                relative_path = path.relative_to(PACKAGE_ROOT.parent)
                violations.append(f"{relative_path}:{node.lineno}: {imported_name}")

    assert not violations, "Serving package must never import research_api or cohorts:\n" + "\n".join(sorted(violations))


@pytest.mark.parametrize(
    "statement",
    (
        "import market_predictor.research_api",
        "import market_predictor.research_api as research_api",
        "from market_predictor import research_api",
        "from market_predictor.research_api import routes",
        "from market_predictor.research_api.three_cohort_service import ThreeCohortResearchService",
        "import market_predictor.cohorts",
        "from market_predictor import cohorts",
        "from market_predictor.cohorts.shadow import snapshot_reader",
    ),
)
def test_serving_research_api_guard_recognizes_every_import_form(statement: str) -> None:
    tree = ast.parse(statement)
    imported_names = tuple(name for node in ast.walk(tree) for name in _imported_names(node))
    assert any(_matches_any_dependency(name, SERVING_FORBIDDEN_DEPENDENCIES) for name in imported_names)


def test_cohorts_package_uses_only_approved_dependency_layers() -> None:
    violations: list[str] = []
    for path in (PACKAGE_ROOT / "cohorts").rglob("*.py"):
        for node, imported_name in _module_imports(path):
            if not imported_name.startswith("market_predictor."):
                continue
            if _matches_any_dependency(imported_name, COHORTS_ALLOWED_DEPENDENCIES):
                continue
            relative_path = path.relative_to(PACKAGE_ROOT.parent)
            violations.append(f"{relative_path}:{node.lineno}: {imported_name}")

    assert not violations, "Cohorts dependency violations:\n" + "\n".join(sorted(violations))


def test_research_api_never_imports_research_lane() -> None:
    violations: list[str] = []
    for path in (PACKAGE_ROOT / "research_api").rglob("*.py"):
        for node, imported_name in _module_imports(path):
            if _matches_any_dependency(imported_name, RESEARCH_API_FORBIDDEN_DEPENDENCIES):
                relative_path = path.relative_to(PACKAGE_ROOT.parent)
                violations.append(f"{relative_path}:{node.lineno}: {imported_name}")

    assert not violations, "research_api must never import research_lane:\n" + "\n".join(sorted(violations))


def test_modeling_bundles_and_shadow_reader_never_import_ml_libraries() -> None:
    targets = [
        *(PACKAGE_ROOT / "modeling" / "bundles").rglob("*.py"),
        PACKAGE_ROOT / "cohorts" / "shadow" / "snapshot_reader.py",
    ]
    violations: list[str] = []
    for path in targets:
        for node, imported_name in _module_imports(path):
            if _matches_any_dependency(imported_name, FEATURES_FORBIDDEN_EXTERNAL_DEPENDENCIES):
                relative_path = path.relative_to(PACKAGE_ROOT.parent)
                violations.append(f"{relative_path}:{node.lineno}: {imported_name}")

    assert not violations, "Lightweight bundle/snapshot readers must never import ML libraries:\n" + "\n".join(
        sorted(violations)
    )


def _forbidden_imports(path: Path) -> list[str]:
    violations: list[str] = []
    for node, imported_name in _module_imports(path):
        if _matches_any_dependency(imported_name, FORBIDDEN_DEPENDENCIES):
            relative_path = path.relative_to(PACKAGE_ROOT.parent)
            violations.append(f"{relative_path}:{node.lineno}: {imported_name}")
    return violations


def _module_package_collisions(root: Path) -> tuple[str, ...]:
    collisions: list[str] = []
    for module_path in root.rglob("*.py"):
        if module_path.name == "__init__.py":
            continue
        package_path = module_path.with_suffix("")
        if (package_path / "__init__.py").is_file():
            module_relative = module_path.relative_to(root).as_posix()
            package_relative = package_path.relative_to(root).as_posix()
            collisions.append(f"{module_relative} <-> {package_relative}/")
    return tuple(sorted(collisions))


def _top_level_binding_lines(tree: ast.Module, name: str) -> list[int]:
    lines: list[int] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
            lines.append(node.lineno)
        elif isinstance(node, ast.Import):
            if any((alias.asname or alias.name.split(".", 1)[0]) == name for alias in node.names):
                lines.append(node.lineno)
        elif isinstance(node, ast.ImportFrom):
            if any((alias.asname or alias.name) == name for alias in node.names):
                lines.append(node.lineno)
        elif isinstance(node, ast.Assign):
            if any(isinstance(target, ast.Name) and target.id == name for target in node.targets):
                lines.append(node.lineno)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            lines.append(node.lineno)
    return lines


def _module_imports(path: Path) -> tuple[tuple[ast.AST, str], ...]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    except SyntaxError as exc:
        pytest.fail(f"Cannot inspect invalid Python module {path}: {exc}")

    imports: list[tuple[ast.AST, str]] = []
    package_name = _package_name_for_path(path)
    for node in ast.walk(tree):
        imports.extend(
            (node, imported_name)
            for imported_name in _imported_names(
                node,
                package_name=package_name,
            )
        )
    return tuple(imports)


def _package_name_for_path(path: Path) -> str | None:
    try:
        relative = path.relative_to(PACKAGE_ROOT.parent).with_suffix("")
    except ValueError:
        return None
    package_parts = relative.parts[:-1]
    return ".".join(package_parts) if package_parts else None


def _imported_names(
    node: ast.AST,
    *,
    package_name: str | None = None,
) -> tuple[str, ...]:
    if isinstance(node, ast.Import):
        return tuple(alias.name for alias in node.names)
    if isinstance(node, ast.ImportFrom):
        module = node.module or ""
        if node.level:
            if package_name is None:
                return ()
            package_parts = package_name.split(".")
            retained = len(package_parts) - node.level + 1
            if retained < 1:
                return ()
            module_parts = module.split(".") if module else []
            module = ".".join((*package_parts[:retained], *module_parts))
        if module == "market_predictor":
            return tuple(f"{module}.{alias.name}" for alias in node.names)
        return (module, *(f"{module}.{alias.name}" for alias in node.names))
    return ()


def _matches_any_dependency(imported_name: str, prefixes: tuple[str, ...]) -> bool:
    return any(imported_name == prefix or imported_name.startswith(f"{prefix}.") for prefix in prefixes)
