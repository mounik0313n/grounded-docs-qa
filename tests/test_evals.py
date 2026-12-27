from evals import run


def test_eval_suite_passes_offline(monkeypatch, capsys):
    monkeypatch.setenv("GDQA_PROVIDER", "extractive")
    assert run.main([]) == 0
    out = capsys.readouterr().out
    assert "hit@1" in out and "p95" in out


def test_eval_exits_non_zero_under_threshold(monkeypatch, capsys):
    monkeypatch.setenv("GDQA_PROVIDER", "extractive")
    monkeypatch.setitem(run.THRESHOLDS, "refusal_accuracy", 1.01)
    assert run.main([]) == 1
    assert "FAILED" in capsys.readouterr().out
