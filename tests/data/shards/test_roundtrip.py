import numpy as np

from yumemi.data.shards import ShardWriter, TokenDataset


def test_documents_roundtrip_across_shards(tmp_path):
    docs = [[1, 2, 3], [4, 5], [6, 7, 8, 9], [10]]
    writer = ShardWriter(tmp_path, vocab_size=100, eos_id=0, shard_tokens=5)
    for doc in docs:
        writer.add(doc)
    manifest = writer.close()

    assert manifest["dtype"] == "uint16"
    assert manifest["docs"] == 4
    assert manifest["tokens"] == sum(len(d) + 1 for d in docs)
    assert len(manifest["shards"]) > 1
    dataset = TokenDataset(tmp_path)
    assert [d.tolist() for d in dataset.documents()] == docs
    assert [dataset.document(i).tolist() for i in range(len(dataset))] == docs


def test_large_vocab_uses_uint32(tmp_path):
    writer = ShardWriter(tmp_path, vocab_size=151_000, eos_id=150_000)
    writer.add([70_000])
    assert writer.close()["dtype"] == "uint32"
    assert next(TokenDataset(tmp_path).documents()).tolist() == [70_000]


def test_random_windows_are_shifted_targets(tmp_path):
    writer = ShardWriter(tmp_path, vocab_size=1000, eos_id=0)
    writer.add(list(range(1, 200)))
    writer.close()
    x, y = TokenDataset(tmp_path).random_windows(4, 16, np.random.default_rng(0))
    assert x.shape == y.shape == (4, 16)
    assert (x[:, 1:] == y[:, :-1]).all()
