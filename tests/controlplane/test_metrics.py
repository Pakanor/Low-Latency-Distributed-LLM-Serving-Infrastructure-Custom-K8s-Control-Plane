from controlplane.metrics import EngineMetrics, parse


def test_parse_skips_comments_labels_timestamps_and_garbage():
    text = """
# HELP kv_cache_active_streams Running sequences
# TYPE kv_cache_active_streams gauge
kv_cache_active_streams 3
with_labels{path="/a b",code="200"} 1.5e2 1700000000000
not_finite NaN
broken
also broken value
"""
    assert parse(text) == {"kv_cache_active_streams": 3.0, "with_labels": 150.0}


def test_engine_metrics_tolerate_missing_names():
    assert EngineMetrics.from_text("") == EngineMetrics(None, None, None)
    assert EngineMetrics.from_text("kv_cache_active_streams 2\n") == EngineMetrics(active=2)


def test_free_ratio_falls_back_to_block_counts():
    text = "kv_cache_total_blocks 200\nkv_cache_free_blocks 50\n"
    assert EngineMetrics.from_text(text).free_ratio == 0.25
    assert EngineMetrics.from_text("kv_cache_total_blocks 0\nkv_cache_free_blocks 0\n").free_ratio is None
