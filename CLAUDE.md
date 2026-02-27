# CLAUDE.md

## Environment
- Conda env: `onnx_env` — activate with `conda activate onnx_env && export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH`
- Python 3.12, CUDA 12.8, onnxruntime-gpu, onnx-asr
- Hardware: 2x NVIDIA 24GB GPUs

## Run
`python onnx.py` — processes all `files/*.wav`, saves `.srt` alongside each input file

## Architecture (onnx.py)
- `multiprocessing` with `spawn` start method — required for CUDA; `fork` corrupts CUDA contexts
- `WORKERS_PER_GPU` workers per GPU, each loads its own model instance on the same `device_id`
- `model.recognize()` with VAD returns a **lazy generator** — not picklable; must be fully consumed inside the worker (e.g. `for seg in model.recognize(...)`) before putting results on queue
- SRT written incrementally with `f.flush()` per segment — not held in memory
- `arena_extend_strategy: kSameAsRequested` — prevents GPU arena from hoarding memory when multiple workers share a GPU

## Tuning
- `WORKERS_PER_GPU`: increase for higher GPU utilisation; decrease if OOM (benchmark: 2 workers/GPU ≈ 7.9s/file, higher counts risk OOM on 24GB)
- `NUM_GPUS`: set to number of available CUDA devices
- CUDA MPS (`nvidia-cuda-mps-control -d`) enables true kernel-level concurrency between workers on same GPU — no code changes needed
