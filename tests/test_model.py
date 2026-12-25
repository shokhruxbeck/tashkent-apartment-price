def test_model_beats_baseline(trained_model):
    _, result = trained_model
    assert result["model"]["mape_pct"] < result["baseline"]["mape_pct"]
    assert 70 < result["range_coverage_pct"] < 90
