from pathlib import Path

import pytest

from yumemi.data.context import SourceContext
from yumemi.data.sources.base import text_sources


@pytest.mark.network
def test_download_tiny_shakespeare_and_fineweb(tmp_path: Path) -> None:
    ctx = SourceContext(tmp_path)
    shakespeare = text_sources.build({"kind": "tiny_shakespeare"})
    assert "First Citizen:" in next(shakespeare.documents(ctx)).text

    fineweb = text_sources.build({
        "kind": "hf_parquet",
        "params": {
            "repo_id": "HuggingFaceFW/fineweb-edu",
            "data_files": "sample/10BT/*.parquet",
            "max_docs": 50,
            "delete_after_read": True,
            "batch_rows": 50,
        },
    })
    docs = list(fineweb.documents(ctx))
    assert len(docs) == len({doc.id for doc in docs}) == 50
    assert all(doc.text.strip() for doc in docs)
    assert all("/sample/10BT/000_00000.parquet:" in doc.id for doc in docs)
