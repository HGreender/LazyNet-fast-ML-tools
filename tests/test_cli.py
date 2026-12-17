"""Тесты CLI: корректная передача аргументов в фасад."""
import lazyvision as lv
import lazyvision.cli as cli


def test_cli_train_passes_data_as_named_kwarg(monkeypatch):
    """Регрессия: `lazyvision train <папка> --task ...` не должен падать с
    'train() got multiple values for argument task' (data — именованный)."""
    captured: dict = {}

    class FakeNet:
        model_path = "fake.pth"

        def fit(self):
            pass

    def fake_train(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return FakeNet()

    monkeypatch.setattr(lv, "train", fake_train)
    parser = cli.build_parser()
    args = parser.parse_args(["train", "some_dir", "--task", "segmentation",
                              "--model", "efficientnetb4_unet", "--epochs", "1"])
    rc = cli._cmd_train(args)
    assert rc == 0
    assert captured["args"] == ()
    assert captured["kwargs"]["data"] == "some_dir"
    assert captured["kwargs"]["task"] == "segmentation"
    assert captured["kwargs"]["model"] == "efficientnetb4_unet"
    assert captured["kwargs"]["epochs"] == 1


def test_cli_run_passes_data_positionally(monkeypatch):
    """`lazyvision run` — data позиционный (первый параметр run() — data)."""
    captured: dict = {}

    class FakeResult:
        def get(self, key, default=None):
            return default

    def fake_run(data, **kwargs):
        captured["data"] = data
        captured["kwargs"] = kwargs
        return FakeResult()

    monkeypatch.setattr(lv, "run", fake_run)
    parser = cli.build_parser()
    args = parser.parse_args(["run", "some_dir", "--task", "classification",
                              "--name", "exp", "--test-dir", "test_dir"])
    rc = cli._cmd_run(args)
    assert rc == 0
    assert captured["data"] == "some_dir"
    assert captured["kwargs"]["task"] == "classification"
    assert captured["kwargs"]["name"] == "exp"
    assert captured["kwargs"]["test_dir"] == "test_dir"
