"""Helpers for personal fork nightly rebase, branding injection, and macOS self-update.

Keeps all fork-specific version/update-source mutations ephemeral inside CI build checkouts so
daily rebases onto upstream `architect9331/MaaPetit:main` stay conflict-free.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
SEMVER_RE = re.compile(r"^v?(?P<major>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)(?:-(?P<pre>[0-9A-Za-z.-]+))?$")


def compute_nightly_version(
    upstream_version: str,
    *,
    date_str: str | None = None,
    existing_tags: set[str] | None = None,
) -> str:
    """Compute a strictly-greater valid SemVer nightly version for the given upstream version.

    - Upstream prerelease (e.g. `0.2.6-beta.7`): `0.2.6-nightly.<YYYYMMDD>.<seq>`
      (`nightly` > `beta` in SemVer prerelease lexical order, and `<seq>` breaks same-day ties).
    - Upstream stable (e.g. `0.2.6`): bumps patch to `0.2.7-nightly.<YYYYMMDD>.<seq>` so it is
      strictly newer than the upstream stable tag.
    """
    match = SEMVER_RE.fullmatch(upstream_version.strip())
    if not match:
        raise ValueError(f"Unsupported upstream version format: {upstream_version!r}")

    major = int(match.group("major"))
    minor = int(match.group("minor"))
    patch = int(match.group("patch"))
    pre = match.group("pre")

    if pre is None:
        patch += 1
    else:
        first_ident = pre.split(".", 1)[0].lower()
        # Ensure lexical prerelease ordering stays strictly > upstream prerelease identifier.
        if first_ident >= "nightly":
            patch += 1

    day = date_str or datetime.now(timezone.utc).strftime("%Y%m%d")
    if not re.fullmatch(r"\d{8}", day):
        raise ValueError(f"date_str must be YYYYMMDD, got {day!r}")

    tags = {t.strip().lstrip("vV") for t in (existing_tags or set()) if t.strip()}
    seq = 1
    while True:
        candidate = f"{major}.{minor}.{patch}-nightly.{day}.{seq}"
        if candidate not in tags:
            return candidate
        seq += 1


def apply_branding(
    root: Path,
    *,
    version: str,
    repository: str,
    clear_mirrorchyan: bool = True,
) -> None:
    """Temporarily point `interface.json` and `build/update-mirrors.json` to the personal fork."""
    repo = repository.strip().strip("/")
    if "/" not in repo or repo.count("/") != 1:
        raise ValueError(f"Expected 'owner/repo', got {repository!r}")
    if not SEMVER_RE.fullmatch(version.strip()):
        raise ValueError(f"Invalid SemVer version: {version!r}")

    interface_path = root / "interface.json"
    interface = json.loads(interface_path.read_text(encoding="utf-8"))
    interface["version"] = version.strip().lstrip("vV")
    interface["github"] = f"https://github.com/{repo}"
    if clear_mirrorchyan:
        interface["mirrorchyan_rid"] = ""
    interface_path.write_text(json.dumps(interface, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    mirrors_path = root / "build/update-mirrors.json"
    mirrors = json.loads(mirrors_path.read_text(encoding="utf-8"))
    mirrors["repository"] = repo
    mirrors["github_proxies"] = []
    mirrors["sourceforge_project"] = None
    mirrors_path.write_text(json.dumps(mirrors, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _extract_existing_tags(tags_file: Path | None) -> set[str]:
    if tags_file is None or not tags_file.is_file():
        return set()
    raw = tags_file.read_text(encoding="utf-8").strip()
    if not raw:
        return set()
    if raw.startswith("["):
        data = json.loads(raw)
        if isinstance(data, list):
            return {str(item) for item in data}
    return {line.strip() for line in raw.splitlines() if line.strip()}


def _is_macho(path: Path) -> bool:
    if path.is_symlink() or not path.is_file():
        return False
    with path.open("rb") as fh:
        return fh.read(4) in {b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca"}


def _resign_app(app: Path, identity: str) -> None:
    entitlements = ROOT / "client/src-tauri/Entitlements.macos.plist"
    for path in sorted(app.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if _is_macho(path):
            cmd = ["codesign", "--force", "--sign", identity]
            if path.name in {"MaaPetit", "python3.12"} and entitlements.is_file():
                cmd += ["--entitlements", str(entitlements)]
            subprocess.run([*cmd, str(path)], check=True, capture_output=True)
    outer_cmd = ["codesign", "--force", "--sign", identity]
    if entitlements.is_file():
        outer_cmd += ["--entitlements", str(entitlements)]
    subprocess.run([*outer_cmd, str(app)], check=True, capture_output=True)
    subprocess.run(["codesign", "--verify", "--deep", "--strict", str(app)], check=True)


def update_macos_app(
    *,
    repository: str,
    install_path: Path = Path("/Applications/MaaPetit.app"),
    identity: str = "MaaPetit Local Dev",
    relaunch: bool = True,
) -> str:
    """Download the latest macOS ARM64 nightly ZIP from `repository`, re-sign if needed, and replace the app."""
    api_url = f"https://api.github.com/repos/{repository}/releases?per_page=10"
    req = urllib.request.Request(api_url, headers={"User-Agent": "MaaPetit-nightly-updater"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        releases = json.loads(resp.read().decode("utf-8"))

    target_release = None
    target_asset = None
    for rel in releases:
        if rel.get("draft"):
            continue
        for asset in rel.get("assets") or []:
            name = str(asset.get("name") or "")
            if name.endswith("-macos-aarch64.zip"):
                target_release = rel
                target_asset = asset
                break
        if target_asset is not None:
            break

    if target_release is None or target_asset is None:
        raise RuntimeError(f"No macOS ARM64 ZIP asset found in recent releases of {repository}")

    tag = str(target_release["tag_name"])
    url = str(target_asset["browser_download_url"])
    print(f"Downloading {tag}: {target_asset['name']} ...", flush=True)

    with tempfile.TemporaryDirectory(prefix="maapetit-nightly-update-") as tmp:
        tmp_dir = Path(tmp)
        zip_path = tmp_dir / str(target_asset["name"])
        dl_req = urllib.request.Request(url, headers={"User-Agent": "MaaPetit-nightly-updater"})
        with urllib.request.urlopen(dl_req, timeout=300) as resp, zip_path.open("wb") as out:
            shutil.copyfileobj(resp, out)

        extract_dir = tmp_dir / "extracted"
        extract_dir.mkdir()
        subprocess.run(["ditto", "-x", "-k", str(zip_path), str(extract_dir)], check=True)
        new_app = extract_dir / "MaaPetit.app"
        if not new_app.is_dir():
            raise RuntimeError("Downloaded archive does not contain MaaPetit.app")

        # Re-sign with local certificate when requested and the downloaded bundle isn't already signed by it.
        if identity:
            sig_info = subprocess.run(
                ["codesign", "-dvv", str(new_app)],
                capture_output=True,
                text=True,
            ).stderr
            if f"Authority={identity}" not in sig_info:
                print(f"Re-signing MaaPetit.app with '{identity}' to preserve macOS permissions...", flush=True)
                _resign_app(new_app, identity)

        subprocess.run(["osascript", "-e", 'tell application "MaaPetit" to quit'], capture_output=True)
        subprocess.run(["pkill", "-f", f"{install_path}/Contents/"], capture_output=True)

        staged = install_path.with_name(install_path.name + ".new")
        backup = install_path.with_name(install_path.name + ".old")
        shutil.rmtree(staged, ignore_errors=True)
        shutil.rmtree(backup, ignore_errors=True)
        subprocess.run(["ditto", str(new_app), str(staged)], check=True)
        if install_path.exists():
            install_path.rename(backup)
        staged.rename(install_path)
        shutil.rmtree(backup, ignore_errors=True)

    if relaunch:
        subprocess.run(["open", "-a", str(install_path)], check=True)
    print(f"Updated {install_path} to {tag}.", flush=True)
    return tag


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    cv = sub.add_parser("compute-version")
    cv.add_argument("--date", default=None, help="UTC date YYYYMMDD (defaults to today UTC)")
    cv.add_argument("--tags-file", type=Path, default=None, help="File listing existing tags (newline or JSON list)")
    cv.add_argument("--root", type=Path, default=ROOT)

    ab = sub.add_parser("apply-branding")
    ab.add_argument("--version", required=True)
    ab.add_argument("--repo", required=True, help="owner/repo for GitHub Releases")
    ab.add_argument("--keep-mirrorchyan", action="store_true")
    ab.add_argument("--root", type=Path, default=ROOT)

    um = sub.add_parser("update-macos")
    um.add_argument("--repo", default="drnarika/MaaPetit")
    um.add_argument("--install-path", type=Path, default=Path("/Applications/MaaPetit.app"))
    um.add_argument("--identity", default="MaaPetit Local Dev")
    um.add_argument("--no-relaunch", action="store_true")

    args = parser.parse_args()
    if args.command == "compute-version":
        interface = json.loads((args.root / "interface.json").read_text(encoding="utf-8"))
        ver = compute_nightly_version(
            str(interface["version"]),
            date_str=args.date,
            existing_tags=_extract_existing_tags(args.tags_file),
        )
        print(ver)
    elif args.command == "apply-branding":
        apply_branding(
            args.root,
            version=args.version,
            repository=args.repo,
            clear_mirrorchyan=not args.keep_mirrorchyan,
        )
        print(f"Applied fork branding: version={args.version}, repo={args.repo}")
    else:
        update_macos_app(
            repository=args.repo,
            install_path=args.install_path,
            identity=args.identity,
            relaunch=not args.no_relaunch,
        )


if __name__ == "__main__":
    main()
