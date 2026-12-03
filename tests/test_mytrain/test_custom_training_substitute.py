from anylabeling.services.auto_training.mytrain.custom_training import (
    substitute_custom_command,
)


def test_substitute_placeholders_only():
    tpl = "python train.py --weights {model} --data {data}"
    paths = {
        "model": "/w.pt",
        "data": "/d.yaml",
        "project": "/p",
        "name": "exp",
        "run_dir": "/p/exp",
        "device": "0",
    }
    out = substitute_custom_command(tpl, paths)
    assert out == "python train.py --weights /w.pt --data /d.yaml"
    assert "exist_ok" not in out
    assert "project=" not in out


def test_substitute_does_not_call_enforce():
    tpl = "yolo detect train"
    paths = {"model": "m.pt", "data": "d.yaml", "project": "p", "name": "n", "run_dir": "p/n", "device": "cpu"}
    out = substitute_custom_command(tpl, paths)
    assert out == "yolo detect train"