from scripts.hf_canonicalise import resource_settings


def test_job_cpu_budget_is_bounded_by_the_runtime_and_memory_headroom():
    settings = resource_settings({"CPU_CORES": "16", "MEMORY": "124.0G"}, 64)
    assert settings == {"EEE_VALIDATION_WORKERS": "15", "CANONICALISE_DUCKDB_THREADS": "16",
                        "CANONICALISE_MEMORY_LIMIT": "93000MB"}
    assert resource_settings({"CPU_CORES": "32", "MEMORY": "256G"}, 8)["EEE_VALIDATION_WORKERS"] == "7"
    low_ram = resource_settings({"CPU_CORES": "16", "MEMORY": "8GiB"}, 16)
    assert low_ram["EEE_VALIDATION_WORKERS"] == "1"
    assert low_ram["CANONICALISE_MEMORY_LIMIT"] == "6442MB"
    tight = resource_settings({"CPU_CORES": "16", "MEMORY": "32G",
                               "CANONICALISE_MEMORY_LIMIT": "29GB"}, 16)
    assert tight["EEE_VALIDATION_WORKERS"] == "2"


def test_unavailable_memory_and_explicit_resource_settings():
    assert resource_settings({}, 1) == {"EEE_VALIDATION_WORKERS": "1", "CANONICALISE_DUCKDB_THREADS": "1"}
    overrides = {"EEE_VALIDATION_WORKERS": "2", "CANONICALISE_DUCKDB_THREADS": "4",
                 "CANONICALISE_MEMORY_LIMIT": "10GB"}
    assert resource_settings({"CPU_CORES": "16", "MEMORY": "124G", **overrides}, 16) == overrides
