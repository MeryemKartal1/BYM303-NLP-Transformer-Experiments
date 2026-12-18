import platform, subprocess, sys, psutil, torch, cpuinfo, pynvml
import transformers, datasets, sklearn, codecarbon

lines = []
lines.append(f"OS: {platform.platform()}")
lines.append(f"Python: {sys.version}")
lines.append(f"CPU: {cpuinfo.get_cpu_info().get('brand_raw')}")
lines.append(f"CPU cekirdek (fiziksel/mantiksal): {psutil.cpu_count(False)}/{psutil.cpu_count(True)}")
lines.append(f"RAM: {psutil.virtual_memory().total/1024**3:.1f} GB")
lines.append(f"GPU: {torch.cuda.get_device_name(0)}")
lines.append(f"VRAM: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB")
pynvml.nvmlInit()
lines.append(f"NVIDIA surucu: {pynvml.nvmlSystemGetDriverVersion()}")
lines.append(f"CUDA (torch): {torch.version.cuda}")
for m in (torch, transformers, datasets, sklearn, codecarbon, psutil):
    lines.append(f"{m.__name__}: {m.__version__}")
open("hardware_info.txt", "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(lines))