import gc
import multiprocessing as mp
import glob
import time
from pathlib import Path

import onnx_asr
from huggingface_hub import snapshot_download

MODEL_NAME = "nemo-parakeet-tdt-0.6b-v2"
MODEL_REPO = "istupakov/parakeet-tdt-0.6b-v2-onnx"
MODEL_DIR  = "models/parakeet-tdt-0.6b-v2-onnx"
FILES_GLOB       = "files/*.wav"
NUM_GPUS         = 2
WORKERS_PER_GPU  = 2  # concurrent workers per GPU; increase if VRAM allows


def to_srt_time(seconds: float) -> str:
    ms = int(seconds * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1_000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def worker(device_id: int, model_dir: str, task_queue: mp.Queue, result_queue: mp.Queue) -> None:
    vad = onnx_asr.load_vad("silero")
    model = onnx_asr.load_model(
        MODEL_NAME,
        providers=[("CUDAExecutionProvider", {
            "device_id": device_id,
            "arena_extend_strategy": "kSameAsRequested",
        })],
        path=model_dir,
    ).with_vad(vad)
    print(f"[GPU {device_id}] Ready.", flush=True)

    while True:
        filepath = task_queue.get()
        if filepath is None:
            break
        print(f"[GPU {device_id}] Processing: {Path(filepath).name}", flush=True)
        srt_path = str(Path(filepath).with_suffix(".srt"))
        try:
            with open(srt_path, "w", encoding="utf-8") as f:
                for i, seg in enumerate(model.recognize(filepath), start=1):
                    f.write(f"{i}\n")
                    f.write(f"{to_srt_time(seg.start)} --> {to_srt_time(seg.end)}\n")
                    f.write(f"{seg.text.strip()}\n\n")
                    f.flush()
            gc.collect()
            result_queue.put(("ok", filepath, srt_path))
        except Exception as exc:
            result_queue.put(("error", filepath, str(exc)))


def main() -> None:
    # Download/locate model once before workers start to avoid race conditions
    model_dir = snapshot_download(MODEL_REPO, local_dir=MODEL_DIR)

    files = sorted(glob.glob(FILES_GLOB))
    if not files:
        print(f"No .wav files found matching {FILES_GLOB!r}")
        return
    print(f"Found {len(files)} file(s) to process across {NUM_GPUS} GPUs")

    task_queue   = mp.Queue()
    result_queue = mp.Queue()

    total_workers = NUM_GPUS * WORKERS_PER_GPU
    workers = [
        mp.Process(
            target=worker,
            args=(i // WORKERS_PER_GPU, model_dir, task_queue, result_queue),
            daemon=True,
        )
        for i in range(total_workers)
    ]
    for w in workers:
        w.start()

    for filepath in files:
        task_queue.put(filepath)
    for _ in range(total_workers):   # one poison pill per worker
        task_queue.put(None)

    start_time = time.perf_counter()

    srt_paths: dict = {}
    errors:    dict = {}
    for _ in range(len(files)):
        status, filepath, payload = result_queue.get()
        if status == "ok":
            srt_paths[filepath] = payload
        else:
            errors[filepath] = payload

    for w in workers:
        w.join(timeout=30)

    elapsed = time.perf_counter() - start_time
    print(f"\nElapsed: {elapsed:.4f}s\n")

    for filepath in files:
        if filepath in errors:
            print(f"ERROR {Path(filepath).name}: {errors[filepath]}")
        else:
            print(f"Saved: {srt_paths[filepath]}")


if __name__ == "__main__":
    mp.set_start_method("spawn")   # must be before any mp.Process/Queue creation
    main()
