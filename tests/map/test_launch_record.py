"""af.map.build --launch-config: the config that launched a drawing, in its provenance (Q626)."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

from af.map import build as map_build


def test_launch_of_records_the_config_and_the_drawing_af(tmp_path: Path) -> None:
    config = tmp_path / "round.toml"
    config.write_text('release = "0123456789ab"\n')
    record = map_build.launch_of(config)
    assert record["config"] == {
        "path": str(config.resolve()),
        "sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
    }
    assert {"version", "commit", "release"} <= set(record["af"])


def test_the_command_line_passes_the_launch_record_to_every_map(
    tmp_path: Path, monkeypatch
) -> None:
    seen: dict = {}
    monkeypatch.setattr(
        "af.map.roundconfig.load_maps_config",
        lambda path: (SimpleNamespace(vaccine_defaults=None), tmp_path / "v.py"),
    )
    monkeypatch.setattr("af.map.roundconfig.load_vaccine_list", lambda path: [])
    monkeypatch.setattr(map_build, "load_vaccine_defaults", lambda path: {})
    monkeypatch.setattr(map_build, "build", lambda config, **kw: seen.update(kw) or [])
    config = tmp_path / "round.toml"
    config.write_text("x = 1\n")
    argv = ["--config", str(tmp_path / "maps.toml"), "--out", str(tmp_path / "f")]
    assert map_build.main([*argv, "--launch-config", str(config)]) == 0
    assert seen["launch"]["config"]["sha256"] == hashlib.sha256(b"x = 1\n").hexdigest()
    assert map_build.main(argv) == 0
    assert seen["launch"] is None  # without the option, figures are as before
