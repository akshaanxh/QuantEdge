"""API smoke tests for QuantEdge FastAPI Research Terminal."""

from quantedge.api.main import BacktestRequest, health, run_backtest, serve_index


def test_health_and_index() -> None:
    assert health() == {"status": "ok"}
    resp = serve_index()
    assert resp.path.name == "index.html"
    assert resp.path.exists()


def test_backtest_endpoint() -> None:
    data = run_backtest(
        BacktestRequest(
            optimizer="mvo",
            long_short=True,
            risk_aversion=2.0,
            turnover_penalty=0.0025,
            models=["ridge"],
        )
    )
    assert "summary" in data
    assert "series" in data
    assert len(data["series"]["dates"]) > 100
