from pathlib import Path
from shutil import copyfile
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from yumemi.data.sources import hf_parquet


class FakeHub:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.files: dict[tuple[str, str | None, str], Path] = {}
        self.listings: list[tuple[str, str | None]] = []
        self.downloads: list[tuple[str, str | None, str]] = []

    def add(
        self, repo_id: str, filename: str, rows: list[dict[str, Any]], revision: str | None = None,
    ) -> None:
        path = self.directory / f"{len(self.files)}.parquet"
        pq.write_table(pa.Table.from_pylist(rows), path)
        self.files[repo_id, revision, filename] = path

    def list_repo_files(self, repo_id: str, *, repo_type: str, revision: str | None) -> list[str]:
        assert repo_type == "dataset"
        self.listings.append((repo_id, revision))
        return [
            filename for repo, rev, filename in reversed(self.files) if (repo, rev) == (repo_id, revision)
        ]

    def download(
        self, repo_id: str, filename: str, *, repo_type: str, revision: str | None, local_dir: Path, **options: Any,
    ) -> str:
        assert repo_type == "dataset"
        assert local_dir.is_relative_to(options["cache_dir"])
        key = (repo_id, revision, filename)
        self.downloads.append(key)
        path = local_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        copyfile(self.files[key], path)
        return str(path)


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeHub:
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    fake = FakeHub(upstream)
    monkeypatch.setattr(hf_parquet, "list_repo_files", fake.list_repo_files)
    monkeypatch.setattr(hf_parquet, "hf_hub_download", fake.download)
    return fake
