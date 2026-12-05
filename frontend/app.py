"""Khởi tạo ứng dụng Flask."""

from flask import Flask

import config
from frontend.routes import main


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.from_mapping(
        RAW_DATA_DIR=config.RAW_DATA_DIR,
        PROCESSED_DIR=config.PROCESSED_DIR,
        EDA_DIR=config.EDA_DIR,
        CHUNK_EVAL_DIR=config.CHUNK_EVAL_DIR,
        GRAPH_STATS_PATH=config.ROOT_DIR / "evaluate" / "results" / "graph_stats.json",
        EVALUATION_DIR=config.ROOT_DIR / "evaluate" / "results",
        PAPER_REFERENCE_PATH=config.ROOT_DIR / "evaluate" / "paper_reference.json",
        ASK_TIMEOUT_SECONDS=config.ASK_TIMEOUT_SECONDS,
        USE_FAKE_SERVICE=config.USE_FAKE_SERVICE,
    )
    if test_config:
        app.config.update(test_config)
    app.register_blueprint(main)
    return app


def main_cli() -> None:
    app = create_app()
    app.run(debug=True)


if __name__ == "__main__":
    main_cli()
