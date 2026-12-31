# Run in Docker

Use a Linux x86-64 host with NVIDIA Container Toolkit, working peer access across the four GPUs, and the checkpoint already downloaded. The multi-stage `docker/Dockerfile` builds TensorFold (`sm_80`), the direct mailbox fatbin, and `libtfgrammar.so` (`xgrammar v0.2.8`) at **image-build time**, producing a lean `cuda:13.3.1-runtime` image (~5.7 GB) with no Zig toolchain or build cache inside. First startup verifies the mounted checkpoint, generates the RoPE and Engram map files, and loads weights straight onto the GPUs without compiling. The named volume retains the verification receipt and generated assets. The checkpoint mount is read-only.

Set `MODEL_DIR` and `API_KEY` in the calling shell. The container listens on all its interfaces and requires a key. Publish only to loopback for local use.

### Build this fork for untiled decode

Follow the [Compose instructions](../README.md#serve-the-optimized-build) to enable the 16-slot profile and untiled exchange. With a manual source build, pass `-e TF_DSV41_MHC_UNTILED=1` to `docker run`. All ranks in the container share the selection. The upstream prebuilt image below lacks this patch.

### Pull the upstream prebuilt image

```bash
docker run --rm --init --name fitq-dsv41 \
  --gpus '"device=0,1,2,3"' --shm-size=1g --ulimit memlock=-1 \
  -v "$MODEL_DIR:/model:ro" -v fitq-serve:/opt/recipe/.runtime \
  -p 127.0.0.1:8000:8000 -e API_KEY \
  ghcr.io/morrowmake/dsv41-fitq2-4x170hx:latest
```

### Or build locally from source

```bash
PHASH=$(sha256sum patches/SHA256SUMS | awk '{print $1}')
docker build -f docker/Dockerfile --label "tf.patches=$PHASH" -t fitq-dsv41 .

docker run --rm --init --name fitq-dsv41 \
  --gpus '"device=0,1,2,3"' --shm-size=1g --ulimit memlock=-1 \
  -v "$MODEL_DIR:/model:ro" -v fitq-serve:/opt/recipe/.runtime \
  -p 127.0.0.1:8000:8000 -e API_KEY fitq-dsv41
```

Pass overrides such as `-e EDIT_LEARNER=0` or `-e CONCURRENT_DRAFT=1` before the image name. Stop with `docker stop --time 100 fitq-dsv41`. A forced container shutdown can leave stale rank records in the volume. After confirming that no other container uses the volume, run the same command with `stop` appended to the image name to clear inactive records.

To push a locally built image to a container registry (for example GHCR) so other machines can pull it without building from source, run `GHCR_IMAGE=ghcr.io/<owner>/<name> ./scripts/publish-image.sh`.

All ranks run in one PID namespace. A host policy that prevents sibling access to procfs file descriptors will prevent shared Engram initialization. Use the [native instructions](../README.md) if those permissions are unavailable.

### Many long-running sessions

With an image built from this checkout, add `-e FITQ_PROFILE=long-sessions` before the image name in either run command. For a prebuilt image that predates the profile, also mount this checkout's config with `-v "$PWD/scripts/config.sh:/opt/recipe/scripts/config.sh:ro"` from the recipe root. The startup banner should show `Shared KV  7340032 tokens`. See [profile trade-offs](../README.md#many-long-running-sessions).

For a second tier of cache, you can store displaced snapshots on a private tmpfs. We used the following optional Docker arguments alongside the profile when testing 25 clients. Add them before the image name.

```bash
--tmpfs /run/fitq-kv:rw,nosuid,nodev,noexec,size=36g,mode=0700 \
-e TF_DSV41_SESSION_DISK=/run/fitq-kv \
-e TF_DSV41_SESSION_DISK_GIB=8 -e TF_DSV41_SESSION_DISK_MIN=4096 \
-e TF_DSV41_SESSION_SKIP_COVERED=1 -e TF_SESSIONS_DISK_URING=0
```

The tmpfs uses host memory on demand and loses its contents when the container stops. Allow 8 GiB per rank plus headroom for pending writes. Omit these arguments if the host lacks that headroom.
