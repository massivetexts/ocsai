"""Build the archived code copy for the Ocsai 2 OSF project (code/ folder) from a GitHub tag.

The zip is `git archive` of the tag in massivetexts/ocsai (local checkout ~/workprojects/ocs/ocsai-py), so it
matches GitHub byte for byte. README.md is filled from code_snapshot_README.md with the tag and commit.

    python3 scripts/build_code_snapshot.py [--tag ocsai2-paper-v1]

Output: ocsai-py/data/release/ocsai2-code-osf/code/{README.md, ocsai-<tag>.zip}
(outside the dataset build folder; upload with `publish_ocsai2_data.py osf --extra <that code folder>`).
"""
import argparse
import shutil
import subprocess
from pathlib import Path

PY = Path.home() / "workprojects/ocs/ocsai-py"
OUT = PY / "data/release/ocsai2-code-osf/code"
TEMPLATE = Path(__file__).with_name("code_snapshot_README.md")


def git(*args):
    return subprocess.run(["git", "-C", str(PY), *args], check=True, capture_output=True, text=True).stdout.strip()


def main(tag):
    commit = git("rev-list", "-n", "1", tag)
    name = f"ocsai-{tag}"
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    git("archive", "--format=zip", f"--prefix={name}/", "-o", str(OUT / f"{name}.zip"), tag)
    readme = TEMPLATE.read_text().format(tag=tag, commit=commit, zip=f"{name}.zip")
    (OUT / "README.md").write_text(readme)
    print(f"{tag} = {commit}\n{OUT / (name + '.zip')}: {(OUT / (name + '.zip')).stat().st_size:,} bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="ocsai2-paper-v1")
    main(p.parse_args().tag)
