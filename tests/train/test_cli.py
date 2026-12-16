import subprocess
import sys

import yaml
from typer.testing import CliRunner

from yumemi.cli.app import app
from yumemi.data.pipeline import DatasetLayout
from yumemi.data.shards import ShardWriter
from yumemi.data.tokenization.char import CharTokenizer


def test_cli_loads_without_importing_torch():
    code = "import sys, yumemi.cli.app; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_train_command_reports_bits_and_writes_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("YUMEMI_HOME", str(tmp_path))
    layout = DatasetLayout(tmp_path / "dataset")
    for split, docs in (("train", 40), ("val", 6)):
        writer = ShardWriter(layout.tokens("general", split), vocab_size=12, eos_id=0)
        for i in range(docs):
            writer.add([(i + j) % 11 + 1 for j in range(40)])
        writer.close()
    CharTokenizer(list("abcdefghij")).save(layout.tokenizer)
    config = tmp_path / "train.yaml"
    config.write_text(yaml.safe_dump({
        "name": "cli", "dataset": str(layout.root), "steps": 4, "batch_size": 4, "device": "cpu",
        "model": {"block_size": 8, "n_layer": 1, "n_head": 1, "n_embd": 8}, "eval_every": 2,
        "checkpoint_every": 2, "sample_tokens": 5, "trace": {"level": "info", "resource_interval_s": None},
    }))

    result = CliRunner().invoke(app, ["train", str(config)])

    assert result.exit_code == 0, result.output
    assert "general/val" in result.output
    assert (tmp_path / "data" / "checkpoints" / "cli" / "last.pt").exists()
    assert list((tmp_path / "runs").glob("*-train-cli/metrics.json"))

    sampled = CliRunner().invoke(app, ["sample", str(tmp_path / "data" / "checkpoints" / "cli"),
                                       "--prompt", "abc", "--tokens", "6", "--device", "cpu"])

    assert sampled.exit_code == 0, sampled.output
    assert "step 4" in sampled.output
    assert "abc" in sampled.output
