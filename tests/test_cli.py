import pytest

from monte_carlo.cli import main


def test_demo_prints_the_range_and_saves_a_report(capsys, tmp_path):
    output = tmp_path / "out.html"
    assert main(["--demo", "--target", "200", "--output", str(output)]) == 0
    text = capsys.readouterr().out
    assert "in 90% of simulations" in text
    assert "finish at or above ₹200" in text
    assert "Past check" in text
    assert output.exists()


def test_errors_are_short(capsys):
    assert main(["--demo", "--years", "50"]) == 1
    assert capsys.readouterr().err.startswith("error: Only")


def test_paths_must_be_positive(capsys):
    with pytest.raises(SystemExit):
        main(["--demo", "--paths", "0"])
    assert "1 or more" in capsys.readouterr().err
