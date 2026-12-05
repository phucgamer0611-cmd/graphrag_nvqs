from pathlib import Path

import config


def test_default_paths_are_project_relative():
    assert config.RAW_PDF == Path(config.ROOT_DIR, "data", "raw", "nvqs.pdf")
    assert config.PROCESSED_DIR == Path(config.ROOT_DIR, "data", "processed")
