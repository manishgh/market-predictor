"""Synthetic unit tests only; not real-data source or model admission evidence."""
from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from market_predictor.cli_surface import command_names
from market_predictor.collection_cli import app as collection_app
from market_predictor.heavy_jobs import HeavyJobBusyError
from market_predictor.research_cli import app as research_app
from market_predictor.sources.sec import SecSource


def test_sec_company_facts_identity_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    source = object.__new__(SecSource)
    monkeypatch.setattr(source, "_get_archived_json", lambda url: ({"cik": 1, "facts": {}}, None))
    payload, _ = source.fetch_cik_company_facts("1")
    assert payload["cik"] == 1
    for cik in ("../1", "", "12345678901", "\u0661"):
        with pytest.raises(ValueError, match="ASCII digits"):
            source.fetch_cik_company_facts(cik)
    with pytest.raises(ValueError, match="differs"):
        source.fetch_cik_company_facts("2")


@pytest.mark.parametrize("command,attribute,app,arguments", [
    ("collect-ictax-distributions", "collect_ictax_archive", collection_app,
     ["--request", "request.json", "--request-sha256", "a" * 64, "--output", "out"]),
    ("verify-ictax-distributions", "verify_ictax_archive", research_app,
     ["--manifest", "manifest.json", "--manifest-sha256", "b" * 64]),
])
def test_ictax_command_arguments_and_refusal(monkeypatch, command, attribute, app, arguments):
    from market_predictor.commands import investment_research as commands

    captured = {}

    def run(**kwargs):
        captured.update(kwargs)
        return {"status": "unit_fixture"}

    monkeypatch.setattr(commands, attribute, run)
    result = CliRunner().invoke(app, [command, "--root", ".", *arguments])
    assert result.exit_code == 0, result.output
    assert captured["root"] == Path(".")
    if attribute == "collect_ictax_archive":
        assert captured == {"root": Path("."), "request": Path("request.json"),
                            "request_sha256": "a" * 64, "output": Path("out")}
        assert command not in command_names(research_app)
    else:
        assert captured == {"root": Path("."), "manifest": Path("manifest.json"), "manifest_sha256": "b" * 64}
        assert command not in command_names(collection_app)

    def busy(**kwargs):
        raise HeavyJobBusyError("unit fixture owner")

    monkeypatch.setattr(commands, attribute, busy)
    assert CliRunner().invoke(app, [command, "--root", ".", *arguments]).exit_code == 75


@pytest.mark.parametrize("command,attribute,app,extra", [
    ("plan-investment-raw-candles", "publish_investment_raw_acquisition_plan", research_app, ["--output", "plan"]),
    ("collect-investment-raw-candles", "collect_investment_raw_acquisition", collection_app,
     ["--plan", "plan", "--plan-authority-sha256", "a" * 64, "--output", "archive"]),
    ("verify-investment-raw-candles", "verify_investment_raw_acquisition", research_app,
     ["--plan", "plan", "--plan-authority-sha256", "a" * 64, "--archive", "archive"]),
])
def test_raw_candle_command_passes_paths_and_refuses_busy_job(monkeypatch, command, attribute, app, extra):
    from market_predictor.commands import investment_research as commands

    captured = []

    def run(*args, **kwargs):
        captured.append((args, kwargs))
        return {"status": "unit_fixture"}

    monkeypatch.setattr(commands, attribute, run)
    result = CliRunner().invoke(app, [command, "--root", ".", "--request", "request.json", *extra])
    assert result.exit_code == 0, result.output
    assert captured[0][0][:2] == (Path("."), Path("request.json"))
    if attribute != "publish_investment_raw_acquisition_plan":
        assert captured[0][1]["expected_plan_authority_sha256"] == "a" * 64

    def busy(*args, **kwargs):
        raise HeavyJobBusyError("unit fixture")

    monkeypatch.setattr(commands, attribute, busy)
    assert CliRunner().invoke(app, [command, "--root", ".", "--request", "request.json", *extra]).exit_code == 75


def test_dividend_resolution_command_passes_pinned_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    from market_predictor.commands import investment_research as commands
    from market_predictor.swing.contracts.holding_materialization import SourcePin

    captured = {}

    def run(**kwargs):
        captured.update(kwargs)
        return {"status": "unit_fixture"}

    monkeypatch.setattr(commands, "resolve_investment_dividends", run)
    args = ["resolve-investment-dividends", "--root", ".", "--request", "request.json",
        "--request-sha256", "a" * 64, "--output", "out"]
    result = CliRunner().invoke(research_app, args)
    assert result.exit_code == 0, result.output
    assert captured == {"root": Path("."), "request": SourcePin(path="request.json", sha256="a" * 64), "output": Path("out")}
    assert "resolve-investment-dividends" not in command_names(collection_app)

    def busy(**kwargs):
        raise HeavyJobBusyError("unit fixture")

    monkeypatch.setattr(commands, "resolve_investment_dividends", busy)
    assert CliRunner().invoke(research_app, args).exit_code == 75
