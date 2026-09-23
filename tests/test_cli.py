from sql_rag_router import cli


def test_cli_ask_offline(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SALES_DB_PATH", str(tmp_path / "sales.db"))
    assert cli.main(["--provider", "offline", "ask", "How many orders were cancelled?"]) == 0
    out = capsys.readouterr().out
    assert "route: sql" in out and "assistant>" in out


def test_cli_ask_auto_rejects_refund(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SALES_DB_PATH", str(tmp_path / "sales.db"))
    assert cli.main(["--provider", "offline", "ask", "Refund 10 EUR on order 25", "--reject"]) == 0
    assert "rejected" in capsys.readouterr().out


def test_cli_graph_writes_markdown(tmp_path, monkeypatch):
    monkeypatch.setenv("SALES_DB_PATH", str(tmp_path / "sales.db"))
    out = tmp_path / "graph.md"
    assert cli.main(["--provider", "offline", "graph", "--out", str(out)]) == 0
    assert out.read_text().startswith("```mermaid")


def test_missing_key_gives_friendly_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SALES_DB_PATH", str(tmp_path / "sales.db"))
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert cli.main(["--provider", "gemini", "ask", "hi"]) == 2
    assert "GOOGLE_API_KEY" in capsys.readouterr().err
