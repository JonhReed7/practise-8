"""Build the track B ZIP from a Git revision and private team metadata."""

import argparse
import hashlib
import json
import subprocess
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

FILES = (
    "README.md",
    "RUN.md",
    "report.md",
    "requirements.txt",
    "src",
    "tests",
    "docs",
    "examples",
    "weights/heatmap.safetensors",
    "weights/verifier.safetensors",
)


def new_manifest():
    contributions = [
        (
            "arturA34 — подготовка эталонов, сеть Heatmap, локальные повороты, "
            "классификатор по пяти кадрам, оценка и проверка воспроизводимости."
        ),
        (
            "JonhReed7 — радиальный и гибридный методы, пакетный запуск, экспорт, "
            "сравнение, визуализация, ревью и документация."
        ),
    ]
    return {
        "team_name": "",
        "members": [
            {
                "full_name": "",
                "group": "",
                "responsible_for_submission": False,
                "contribution": contribution,
            }
            for contribution in contributions
        ],
        "tracks": ["B"],
        "method": "heatmap-verified, threshold 0.40, four rotations",
        "report_path": "report.md",
        "run_instructions": "RUN.md",
        "entrypoint": "src/predict.py",
        "repository": "https://github.com/JonhReed7/practise-8",
        "commit": None,
        "artifacts": [],
        "examples": "examples/verified/S0052.json, examples/verified/motility_assay_sequence_01.json",
    }


def validate_team(info):
    members = info["members"]
    if len(members) != 2 or not info["team_name"].strip():
        raise ValueError("Provide the team name and both members")
    for member in members:
        for field in ("full_name", "group", "contribution"):
            if not member[field].strip() or "<" in member[field]:
                raise ValueError(f"Fill in {field} for both members")
    flags = [m["responsible_for_submission"] for m in members]
    if any(type(flag) is not bool for flag in flags) or sum(flags) != 1:
        raise ValueError("Choose exactly one person responsible for submission")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--draft", action="store_true", help="Allow incomplete team details"
    )
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    snapshot = subprocess.check_output(
        ["git", "archive", "--format=zip", revision, *FILES]
    )
    manifest = Path("submission.local.json")
    if not manifest.exists() and args.draft:
        manifest.write_text(
            json.dumps(new_manifest(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
    info = json.loads(manifest.read_text(encoding="utf-8-sig"))
    info["commit"] = revision
    if not args.draft:
        validate_team(info)
    target = Path("runs/submission.draft.zip" if args.draft else "submission.local.zip")
    target.parent.mkdir(exist_ok=True)
    result = BytesIO()
    with ZipFile(BytesIO(snapshot)) as src, ZipFile(result, "w", ZIP_DEFLATED) as out:
        for entry in src.infolist():
            if entry.is_dir():
                continue
            data = src.read(entry)
            if entry.filename == "report.md":
                report = Path("report.local.md")
                if not args.draft or report.exists():
                    data = report.read_bytes()
                if (
                    not args.draft
                    and "необходимо подтвердить перед сдачей" in data.decode("utf-8")
                ):
                    raise ValueError("Complete the AI disclosure in report.local.md")
            out.writestr(entry.filename, data)
        out.writestr("submission.json", json.dumps(info, ensure_ascii=False, indent=2))
    payload = result.getvalue()
    target.write_bytes(payload)
    print(
        f"{target}: {len(payload)} bytes, SHA-256 {hashlib.sha256(payload).hexdigest()}"
    )


if __name__ == "__main__":
    main()
