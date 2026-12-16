"""Unit tests for personal fork nightly version calculation and branding injection."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import nightly_custom as nc  # noqa: E402


def test_compute_nightly_version_prerelease_and_same_day_increment() -> None:
    v1 = nc.compute_nightly_version("0.2.6-beta.7", date_str="20261216")
    assert v1 == "0.2.6-nightly.20261216.1"

    v2 = nc.compute_nightly_version(
        "0.2.6-beta.7",
        date_str="20261216",
        existing_tags={"v0.2.6-nightly.20261216.1", "0.2.6-nightly.20261216.2"},
    )
    assert v2 == "0.2.6-nightly.20261216.3"


def test_compute_nightly_version_stable_bumps_patch() -> None:
    v = nc.compute_nightly_version("0.2.6", date_str="20261216")
    assert v == "0.2.7-nightly.20261216.1"

    # If upstream prerelease is lexically >= nightly (e.g. rc.1), also bump patch.
    v_rc = nc.compute_nightly_version("0.2.6-rc.1", date_str="20261216")
    assert v_rc == "0.2.7-nightly.20261216.1"


def test_apply_branding_updates_interface_and_mirrors(tmp_path: Path) -> None:
    (tmp_path / "build").mkdir()
    (tmp_path / "interface.json").write_text(
        json.dumps(
            {
                "version": "0.2.6-beta.7",
                "github": "https://github.com/architect9331/MaaPetit",
                "mirrorchyan_rid": "MaaPetit",
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "build/update-mirrors.json").write_text(
        json.dumps(
            {
                "repository": "architect9331/MaaPetit",
                "github_proxies": ["https://example.invalid"],
                "sourceforge_project": "maapetit",
            }
        ),
        encoding="utf-8",
    )

    nc.apply_branding(tmp_path, version="0.2.6-nightly.20261216.1", repository="drnarika/MaaPetit")

    iface = json.loads((tmp_path / "interface.json").read_text(encoding="utf-8"))
    assert iface["version"] == "0.2.6-nightly.20261216.1"
    assert iface["github"] == "https://github.com/drnarika/MaaPetit"
    assert iface["mirrorchyan_rid"] == ""

    mirrors = json.loads((tmp_path / "build/update-mirrors.json").read_text(encoding="utf-8"))
    assert mirrors["repository"] == "drnarika/MaaPetit"
    assert mirrors["github_proxies"] == []
    assert mirrors["sourceforge_project"] is None
