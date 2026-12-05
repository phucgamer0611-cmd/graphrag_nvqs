"""Lệnh quản trị Neo4j cho môi trường phát triển cục bộ."""

import argparse
import shutil
import subprocess
import sys
import time

import config
from backend.graph.neo4j_client import Neo4jClient


def _docker_compose(*arguments: str) -> None:
    docker = shutil.which("docker")
    if not docker:
        raise RuntimeError("Không tìm thấy Docker CLI. Hãy cài Docker Desktop và bật dịch vụ.")
    command = [docker, "compose", *arguments]
    print(f"Đang chạy: docker compose {' '.join(arguments)}")
    subprocess.run(command, cwd=config.ROOT_DIR, check=True)


def neo4j_up(timeout_seconds: int = 180) -> None:
    if not config.NEO4J_PASSWORD:
        raise RuntimeError("NEO4J_PASSWORD chưa được đặt trong .env. Hãy sao chép .env.example và đặt mật khẩu.")
    _docker_compose("up", "-d", "--wait")
    deadline = time.monotonic() + timeout_seconds
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        client = None
        try:
            client = Neo4jClient()
            client.verify_connectivity()
            client.read_only_query("RETURN 1 AS ready")
            print("Neo4j đã sẵn sàng tại", config.NEO4J_URI)
            return
        except Exception as error:
            last_error = error
            time.sleep(2)
        finally:
            if client is not None:
                client.close()
    raise RuntimeError(f"Neo4j chưa sẵn sàng sau {timeout_seconds} giây: {last_error}")


def neo4j_reset(confirm: bool = False) -> None:
    if not confirm:
        try:
            answer = input("Xóa toàn bộ nút và quan hệ trong cơ sở dữ liệu Neo4j của dự án? Gõ YES để xác nhận: ")
        except EOFError as error:
            raise RuntimeError("Không nhận được xác nhận. Không có dữ liệu nào bị xóa.") from error
        confirm = answer == "YES"
    if not confirm:
        print("Đã hủy. Không có dữ liệu nào bị xóa.")
        return
    with Neo4jClient() as client:
        client.reset_project_graph()
        client.ensure_schema()
    print("Đã xóa đồ thị của dự án và tạo lại lược đồ.")


def neo4j_stats() -> None:
    with Neo4jClient() as client:
        client.verify_connectivity()
        stats = client.stats()
    print("Nút:")
    for label, count in stats["nodes"].items():
        print(f"  {label}: {count}")
    print("Quan hệ:")
    for relationship, count in stats["relationships"].items():
        print(f"  {relationship}: {count}")
    if not stats["nodes"] and not stats["relationships"]:
        print("  Đồ thị hiện chưa có dữ liệu.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Quản trị Neo4j cho dự án GraphRAG.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("neo4j-up", help="Khởi động Neo4j bằng Docker Compose.")
    subparsers.add_parser("neo4j-reset", help="Xóa dữ liệu Neo4j sau khi xác nhận.")
    subparsers.add_parser("neo4j-stats", help="Đếm nút và quan hệ theo loại.")
    args = parser.parse_args(argv)
    try:
        if args.command == "neo4j-up":
            neo4j_up()
        elif args.command == "neo4j-reset":
            neo4j_reset()
        elif args.command == "neo4j-stats":
            neo4j_stats()
    except (RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Lỗi: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
