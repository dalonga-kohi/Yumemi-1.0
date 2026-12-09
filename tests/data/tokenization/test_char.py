from yumemi.data.tokenization import CharTokenizer, tokenizers


def test_fit_encode_decode_roundtrip(tmp_path):
    tok = CharTokenizer.fit(["ngl my cat pixel xd", "Zażółć gęślą jaźń"])
    text = "ngl gęś xd"
    assert tok.decode(tok.encode(text)) == text
    tok.save(tmp_path)
    loaded = tokenizers.build({"kind": "char", "params": {"path": str(tmp_path)}})
    assert loaded.encode(text) == tok.encode(text)
    assert loaded.vocab_size == tok.vocab_size


def test_unknown_chars_map_to_unk():
    tok = CharTokenizer.fit(["abc"])
    assert tok.encode("aZ") == [tok.encode("a")[0], tok.unk_id]
