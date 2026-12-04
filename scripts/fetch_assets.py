"""Download the pinned model revision and the sample images (Apache-2.0, from Mistral's repository)."""

import sys
import urllib.request

from common import ASSETS_DIR, ASSETS_URL, MODEL_DIR, MODEL_ID, MODEL_REVISION, N_IMAGES, get_logger

log = get_logger("fetch")


def main() -> None:
    from huggingface_hub import snapshot_download

    log.info("model %s@%s -> %s", MODEL_ID, MODEL_REVISION, MODEL_DIR)
    snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_dir=MODEL_DIR)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    for i in range(N_IMAGES):
        dest = ASSETS_DIR / f"image_{i:02d}.jpg"
        if not dest.exists():
            urllib.request.urlretrieve(f"{ASSETS_URL}/image_{i:02d}.jpg", dest)
        log.info("image %s (%d bytes)", dest.name, dest.stat().st_size)


if __name__ == "__main__":
    sys.exit(main())
