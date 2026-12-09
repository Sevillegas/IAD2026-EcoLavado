import run_all


def test_stage_order():
    names = [n.split()[0] for n, _ in run_all.STAGES]
    assert names == ["P1", "P2", "P3", "P4", "App"]


def test_main_runs_stages_in_order(monkeypatch):
    calls = []
    fake = [(n, lambda n=n: calls.append(n)) for n, _ in run_all.STAGES]
    monkeypatch.setattr(run_all, "STAGES", fake)
    assert run_all.main([]) == 0
    assert calls == [n for n, _ in fake]


def test_p1_only(monkeypatch):
    calls = []
    fake = [(n, lambda n=n: calls.append(n)) for n, _ in run_all.STAGES]
    monkeypatch.setattr(run_all, "STAGES", fake)
    assert run_all.main(["--p1-only"]) == 0
    assert calls == [fake[0][0]]
