"""Read the host configuration once at local server startup."""
import ctypes
import os
import platform
import shutil
import subprocess

import torch


def machine_info():
    cpu = platform.processor() or platform.machine()
    memory_gib = None
    if os.name == "nt":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
        memory_kib = ctypes.c_ulonglong()
        memory = ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory
        if memory(ctypes.byref(memory_kib)):
            memory_gib = round(memory_kib.value / (1024 ** 2), 1)
    gpus = []
    nvidia = shutil.which("nvidia-smi")
    if nvidia:
        try:
            query = subprocess.run(
                [nvidia, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, errors="replace", timeout=3, check=True,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            for line in query.stdout.splitlines():
                name, mib = line.rsplit(",", 1)
                gpus.append({"name": name.strip(), "vramGiB": round(int(mib) / 1024, 1)})
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return {
        "cpu": cpu, "memoryGiB": memory_gib, "gpus": gpus, "device": "CPU",
        "threads": torch.get_num_threads(), "torch": str(torch.__version__), "python": platform.python_version(),
    }
