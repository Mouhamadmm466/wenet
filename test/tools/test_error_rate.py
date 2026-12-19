import runpy
from pathlib import Path

import pytest


@pytest.mark.parametrize("script", ["compute-wer.py", "compute-cer.py"])
def test_reuse_alignment_space_across_utterances(script):
    path = Path(__file__).resolve().parents[2] / "tools" / script
    calculator = runpy.run_path(str(path))["Calculator"]
    scorer = calculator()

    for ref, hyp in [("abcde", "a"), ("a", "abcde"), ("", "ab"),
                     ("abc", ""), ("", ""), ("abc", "axc")]:
        result = scorer.calculate(list(ref), list(hyp))
        assert result == calculator().calculate(list(ref), list(hyp))

    # Only the first two rows were needed for the long hypothesis.
    assert len(scorer.space[-1]) == 2


@pytest.mark.parametrize("script", ["compute-wer.py", "compute-cer.py"])
@pytest.mark.parametrize("cluster_text", ["<Keyword> A C </Keyword>\n",
                                          "<Keyword> a c </Keyword>\n"])
def test_cluster_file(script, cluster_text, tmp_path, monkeypatch, capsys):
    path = Path(__file__).resolve().parents[2] / "tools" / script
    ref = tmp_path / "ref.txt"
    hyp = tmp_path / "hyp.txt"
    cluster = tmp_path / "cluster.txt"
    ref.write_text("utt1 a b c\n", encoding="utf-8")
    hyp.write_text("utt1 a x c\n", encoding="utf-8")
    cluster.write_text(cluster_text, encoding="utf-8")
    monkeypatch.setattr("sys.argv", [
        script, "--cluster=" + str(cluster), str(ref), str(hyp)])

    runpy.run_path(str(path), run_name="__main__")

    out = capsys.readouterr().out
    assert "Keyword -> 0.00 % N=2 C=2 S=0 D=0 I=0" in out
