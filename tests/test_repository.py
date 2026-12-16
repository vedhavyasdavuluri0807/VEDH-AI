from scripts.check_repository import violation


def test_repository_policy(tmp_path):
    sample = tmp_path / "fixture"
    sample.write_bytes(b"\r\n")
    assert violation("data/raw/.gitkeep", sample) is None
    for name in ("data/raw/nested/.gitkeep", "logs/run", "model.PT", "nested/.env"):
        assert violation(name, sample)
    sample.write_bytes(b"ghp_" + b"x" * 24)
    assert violation("logs/.gitkeep", sample)
    assert violation("settings.py", sample)
