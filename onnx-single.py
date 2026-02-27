import onnx_asr
from huggingface_hub import snapshot_download
import time
from pathlib import Path
import glob

files = glob.glob("files/*.wav")
model_dir = snapshot_download(
    "istupakov/parakeet-tdt-0.6b-v2-onnx",
    local_dir="models/parakeet-tdt-0.6b-v2-onnx",
)
provider_options = [{
    'device_id': 0,
    "arena_extend_strategy": "kSameAsRequested",
}, {
    'device_id': 1,
    "arena_extend_strategy": "kSameAsRequested",
}]

vad = onnx_asr.load_vad("silero")
model = onnx_asr.load_model(
    "nemo-parakeet-tdt-0.6b-v2",
    providers=[('CUDAExecutionProvider', provider_options[1])],
    path=model_dir,
).with_vad(vad)

start_time = time.perf_counter()
for file in files:
    srt_path = str(Path(file).with_suffix(".srt"))
    with open(srt_path, "w", encoding="utf-8") as f:
        for res in model.recognize(file):
            print(res)
            f.write(f"{res}\n")
        
end_time = time.perf_counter()
elapsed_time = end_time - start_time
print(f"Elapsed time: {elapsed_time:.4f} seconds")
