# Built and pushed by brick-cicd-config's build-image Jenkins job (a
# reproducible rootless BuildKit build on bricktop, multi-arch):
# IMAGE=whitepatrick/lidlesseye-watch, REF=<full commit>, TAG=<version>.
#
# amd64 gets PyTorch built for CUDA 12.6 (bricktop's RTX 2060, driver 550);
# arm64 gets PyTorch for the CPU (pyproject.toml). The base image is pinned by
# digest, dependencies come from poetry.lock, and both models' weights are
# fetched at a fixed sha256. Bump the base deliberately, with the digest from:
#   docker buildx imagetools inspect python:3.11-slim-bookworm
ARG PYTHON=python:3.11-slim-bookworm@sha256:a36c24f9cbdf4fd0f52d67f0823eeac19c2028c637cecc392d97f980d4fec56b

# Poetry installs the locked dependencies (the model's too) into /venv; only /venv is kept.
FROM ${PYTHON} AS deps
ARG POETRY_VERSION=2.1.2
ENV PIP_DEFAULT_TIMEOUT=120 POETRY_NO_INTERACTION=1 VIRTUAL_ENV=/venv PATH=/venv/bin:$PATH
# One package at a time: the parallel installer races on the umask (wigle-sync).
ENV POETRY_INSTALLER_PARALLEL=false
RUN pip install --no-cache-dir "poetry==${POETRY_VERSION}"
WORKDIR /code
COPY pyproject.toml poetry.lock /code/
# Poetry leaves its clone of a git dependency in /venv/src. The package itself is
# in site-packages, and the clone's .git/index changes every build, and so the digest.
RUN python -m venv --without-pip /venv && poetry install --no-root --only main,detect && rm -rf /venv/src

# YOLOv8x trained on Open Images V7 (600 kinds of object), from Ultralytics'
# release assets; the build fails if the file isn't exactly this one.
FROM ${PYTHON} AS model
ARG WEIGHTS_URL=https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8x-oiv7.pt
ARG WEIGHTS_SHA256=89acc72b5b4d765a06dcb86c6b34a8b965e63b97c50b04d43fb8634dd27cee5a
RUN python - <<EOF
import hashlib, pathlib, urllib.request
data = urllib.request.urlopen("${WEIGHTS_URL}", timeout=300).read()
got = hashlib.sha256(data).hexdigest()
assert got == "${WEIGHTS_SHA256}", f"weights sha256 {got}"
pathlib.Path("/models").mkdir()
pathlib.Path("/models/yolov8x-oiv7.pt").write_bytes(data)
EOF

# CLIP ViT-L-14 trained on LAION-2B (open_clip), the verifier: 1.7 GB, so
# streamed to disk and hashed as it comes, never held whole in memory (the
# build container has 2 GiB). Pinned to the model repository's commit and the
# file's sha256 (Hugging Face's LFS pointer for it).
FROM ${PYTHON} AS clip
ARG CLIP_URL=https://huggingface.co/laion/CLIP-ViT-L-14-laion2B-s32B-b82K/resolve/1627032197142fbe2a7cfec626f4ced3ae60d07a/open_clip_pytorch_model.bin
ARG CLIP_SHA256=5ddb47339f44e4fd9cace3d3960d38af1b51a25857440cfae90afc44706d7e2b
RUN python - <<EOF
import hashlib, pathlib, urllib.request
pathlib.Path("/models").mkdir()
out = pathlib.Path("/models/clip-vit-l-14-laion2b.bin")
digest = hashlib.sha256()
with urllib.request.urlopen("${CLIP_URL}", timeout=300) as r, out.open("wb") as f:
    while chunk := r.read(1 << 20):
        digest.update(chunk)
        f.write(chunk)
assert digest.hexdigest() == "${CLIP_SHA256}", f"clip sha256 {digest.hexdigest()}"
EOF

FROM ${PYTHON}
# libGL and GLib for OpenCV (Ultralytics needs the full opencv-python).
# Reproducible: apt reads a fixed snapshot.debian.org date (not the live
# mirrors, whose versions move), and the logs and caches apt and dpkg write
# (stamped with the build's clock) are removed. Bump SNAPSHOT deliberately.
ARG SNAPSHOT=20261013T000000Z
RUN rm -f /etc/apt/sources.list.d/debian.sources \
    && echo "deb http://snapshot.debian.org/archive/debian/${SNAPSHOT} bookworm main" > /etc/apt/sources.list \
    && echo "deb http://snapshot.debian.org/archive/debian-security/${SNAPSHOT} bookworm-security main" >> /etc/apt/sources.list \
    && apt-get -o Acquire::Check-Valid-Until=false update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* /var/log/* /var/cache/ldconfig/aux-cache /var/cache/debconf/*-old /var/lib/dpkg/*-old
COPY --from=deps /venv /venv
COPY --from=model /models /models
COPY --from=clip /models /models
# Read-only root filesystem in the cluster, so no .pyc files; Ultralytics
# writes its settings under /tmp (an emptyDir) and never goes online.
ENV VIRTUAL_ENV=/venv PATH=/venv/bin:$PATH PYTHONPATH=/code PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics YOLO_OFFLINE=1 WEIGHTS=/models/yolov8x-oiv7.pt \
    CLIP_WEIGHTS=/models/clip-vit-l-14-laion2b.bin HF_HUB_OFFLINE=1
WORKDIR /code
COPY lidless_watch/ /code/lidless_watch/

USER 1000:1000
EXPOSE 8080
ENTRYPOINT ["python", "-m", "lidless_watch"]
