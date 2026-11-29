"""Fetch the public demo weights linked by GrabNet's own prepare_data.sh.

No account credentials, third-party mirrors, training dataset or MANO extraction.
The alternative website download requires sign-in; this official script's Drive
archive is publicly accessible at the pinned revision. Verify the actual bytes.
"""

import argparse
import hashlib
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import urllib.parse
import urllib.request
import zipfile

SOURCE = "https://github.com/otaheri/GrabNet/blob/c90ce891952e251bed5fd37bf054d2272bad59ee/scripts/prepare_data.sh"
DRIVE_ID = "1OQdyZv05ohWQ2bl3sZ09jwAaY6HbQtfQ"
ARCHIVE_SHA = "3d946f8d0d6627f909d50bf390cc4ae0752316c75a2e604a44a29a5d9aaad39d"
MODELS = {
    "coarsenet.pt": "e91f0ec0688161d26ecfdc2830153e17fed0ae39b44f6f7885aa20c12da454a7",
    "refinenet.pt": "1bc09c2ead6a2ae84ca21e1a5bedaf1d3bb4364c919d41483e4a1be123a0c192",
}


class DownloadForm(HTMLParser):
    def __init__(self):
        super().__init__()
        self.action = None
        self.params = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "form" and attrs.get("id") == "download-form":
            self.action = attrs.get("action")
        if tag == "input" and attrs.get("type") == "hidden":
            self.params[attrs["name"]] = attrs.get("value", "")


def read_bounded(response, limit=100 * 1024 * 1024):
    blocks, size = [], 0
    while True:
        block = response.read(1024 * 1024)
        if not block:
            break
        size += len(block)
        if size > limit:
            raise ValueError("Unexpectedly large response; refusing dataset download")
        blocks.append(block)
    return b"".join(blocks)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--archive", type=Path, help="Reuse an already downloaded official ZIP"
    )
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    missing = []
    for name, expected in MODELS.items():
        file = args.output / name
        if file.exists():
            if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
                raise ValueError(
                    "Existing checkpoint differs; will not overwrite " + str(file)
                )
        else:
            missing.append(name)
    if not missing:
        print("Both official checkpoints already present and verified; no download")
        return
    if args.archive:
        data = args.archive.read_bytes()
    else:
        url = "https://drive.google.com/uc?export=download&id=" + DRIVE_ID
        with urllib.request.urlopen(url, timeout=60) as response:
            data = read_bounded(response)
            is_html = "text/html" in response.headers.get("Content-Type", "")
        if is_html:
            form = DownloadForm()
            form.feed(data.decode())
            if (
                form.action != "https://drive.usercontent.google.com/download"
                or form.params.get("id") != DRIVE_ID
            ):
                raise RuntimeError(
                    "Public download unavailable; use the official GRAB login page"
                )
            url = form.action + "?" + urllib.parse.urlencode(form.params)
            with urllib.request.urlopen(url, timeout=60) as response:
                data = read_bounded(response)
    if hashlib.sha256(data).hexdigest() != ARCHIVE_SHA:
        raise ValueError(
            "Official demo archive differs from verified release; review it first"
        )
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for name in missing:
            content = archive.read("grabnet_data/" + name)
            if hashlib.sha256(content).hexdigest() != MODELS[name]:
                raise ValueError("Checkpoint hash mismatch: " + name)
            with (args.output / name).open("xb") as file:
                file.write(content)
    provenance = dict(
        source=SOURCE, drive_id=DRIVE_ID, archive_sha256=ARCHIVE_SHA, models=MODELS
    )
    (args.output / "official-demo-download.json").write_text(
        json.dumps(provenance, indent=2)
    )
    print("Official weights verified:", ", ".join(MODELS))


if __name__ == "__main__":
    main()
