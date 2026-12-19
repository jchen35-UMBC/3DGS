# GSPLAT and PUP source fixes

`replacement_files.zip` contains the five source files changed to get the
WSL/CUDA build working. The original working installation already has these
changes.

## Copy the files

1. Extract the ZIP somewhere temporary.
2. Open `versions.json` in the ZIP and check the commits against your source
   checkouts. These replacement files were taken from those versions.
3. Back up the matching original files, then copy in the replacements.
   `gsplat/` in the ZIP is the gsplat checkout root. `gaussian-splatting-pup/`
   is the PUP checkout root. Keep the paths below those folders the same.
4. Rebuild the packages in the Python environment used to run the project.

The ZIP's `files.json` has checksums for the five files. Both JSON files are for
reference; they do not need to be copied into gsplat or PUP.

## What changed

| Checkout | File to replace | Fix |
|---|---|---|
| gsplat | `gsplat/cuda/csrc/Utils.cpp` | Change the two event calls to `cudaEventCreateWithFlags`, since they pass flags |
| PUP | `submodules/compress-diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h` | Add missing integer and size headers |
| PUP | `submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h` | Same header fix |
| PUP | `submodules/rasterization_and_pup_fisher/cuda_rasterizer/rasterizer_impl.h` | Same header fix in the Fisher renderer |
| PUP | `submodules/simple-knn/simple_knn.cu` | Add missing floating-point limit headers |

Check the versions first. Replacing a file from a different version can overwrite
other changes in that file.

## Rebuild

Activate your WSL Python environment. Change the paths below to your checkouts:

```bash
GSPLAT_SRC=/path/to/gsplat
PUP_SRC=/path/to/gaussian-splatting-pup

python -m pip install --no-build-isolation -e "$GSPLAT_SRC"
python -m pip install --no-build-isolation "$PUP_SRC/submodules/compress-diff-gaussian-rasterization"
python -m pip install --no-build-isolation "$PUP_SRC/submodules/diff-gaussian-rasterization"
python -m pip install --no-build-isolation "$PUP_SRC/submodules/rasterization_and_pup_fisher"
python -m pip install --no-build-isolation "$PUP_SRC/submodules/simple-knn"
```

Go back to the submission folder, set your paths in `settings.toml`, then run:

```bash
python run.py --smoke
```

These files were used with WSL/Linux. NVIDIA drivers and the CUDA build tools
need to be installed already.
