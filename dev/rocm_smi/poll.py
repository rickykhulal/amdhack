#!/usr/bin/env python3
"""
Poll NVIDIA GPUs and emit JSON in the rocm-smi style.
Requires: nvidia-ml-py (pip install nvidia-ml-py)
"""

import json
import time
from datetime import datetime, timezone
from IPython.display import clear_output
from pynvml import (
    nvmlInit,
    nvmlShutdown,
    nvmlSystemGetDriverVersion,
    nvmlDeviceGetHandleByIndex,
    nvmlDeviceGetCount,
    nvmlDeviceGetName,
    nvmlDeviceGetPciInfo,
    nvmlDeviceGetUUID,
    nvmlDeviceGetPowerUsage,
    nvmlDeviceGetPowerManagementLimit,
    nvmlDeviceGetPowerManagementLimitConstraints,
    nvmlDeviceGetClockInfo,
    nvmlDeviceGetTemperature,
    nvmlDeviceGetMemoryInfo,
    nvmlDeviceGetUtilizationRates,
    nvmlDeviceGetEccMode,
    nvmlDeviceGetTotalEccErrors,
)

# NVML constant values (from nvml.h) – stable across versions
NVML_TEMPERATURE_GPU = 0
NVML_TEMPERATURE_MEM = 1
NVML_CLOCK_GRAPHICS = 0
NVML_CLOCK_MEMORY = 1
NVML_ECC_SINGLE_BIT = 0
NVML_ECC_DOUBLE_BIT = 1
NVML_FEATURE_ENABLED = 1


class NvidiaPolling:
  def __init__(self):
    nvmlInit()
    self.driver_version = nvmlSystemGetDriverVersion()
    self.device_count = nvmlDeviceGetCount()
    self.handles = [nvmlDeviceGetHandleByIndex(
      i) for i in range(self.device_count)]

  def close(self):
    nvmlShutdown()

  def get_temperature(self, handle, sensor_id, default=0):
    try:
      return nvmlDeviceGetTemperature(handle, sensor_id)
    except:
      return default

  def poll(self):
    """Return a dictionary in the rocm-smi style for all GPUs."""
    timestamp = datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')
    system_info = {
        "rocm_version": "N/A",
        "driver_version": self.driver_version,
        "timestamp": timestamp
    }

    devices = {}
    for i, handle in enumerate(self.handles):
      # ---------- Identifiers ----------
      name = nvmlDeviceGetName(handle)
      pci_info = nvmlDeviceGetPciInfo(handle)
      device_id = hex(pci_info.pciDeviceId) if pci_info.pciDeviceId else "0x0"
      unique_id = nvmlDeviceGetUUID(handle)
      bdf = pci_info.busId

      # ---------- Power ----------
      power_usage = nvmlDeviceGetPowerUsage(handle) / 1000.0
      power_limit = nvmlDeviceGetPowerManagementLimit(handle) / 1000.0
      min_lim, max_lim = nvmlDeviceGetPowerManagementLimitConstraints(handle)
      power_limit_max = max_lim / 1000.0

      # ---------- Clocks ----------
      try:
        sclk = nvmlDeviceGetClockInfo(handle, NVML_CLOCK_GRAPHICS)
      except:
        sclk = 0
      try:
        mclk = nvmlDeviceGetClockInfo(handle, NVML_CLOCK_MEMORY)
      except:
        mclk = 0
      socclk = 0

      # ---------- Temperatures ----------
      edge_temp = self.get_temperature(handle, NVML_TEMPERATURE_GPU)
      mem_temp = self.get_temperature(
        handle, NVML_TEMPERATURE_MEM, default=edge_temp)
      junction_temp = edge_temp
      hbm_temp = mem_temp

      # ---------- Memory ----------
      mem_info = nvmlDeviceGetMemoryInfo(handle)
      vram_total = mem_info.total
      vram_used = mem_info.used
      vram_free = mem_info.free
      vis_vram_total = 0
      vis_vram_used = 0

      # ---------- Utilization ----------
      util = nvmlDeviceGetUtilizationRates(handle)
      gpu_busy = util.gpu
      mem_activity = util.memory

      # ---------- ECC ----------
      try:
        ecc_mode = nvmlDeviceGetEccMode(handle)
        if ecc_mode != NVML_FEATURE_ENABLED:
          single_bit = double_bit = 0
        else:
          single_bit = nvmlDeviceGetTotalEccErrors(handle, NVML_ECC_SINGLE_BIT)
          double_bit = nvmlDeviceGetTotalEccErrors(handle, NVML_ECC_DOUBLE_BIT)
      except:
        single_bit = double_bit = 0
      pages_decommissioned = 0

      device_entry = {
          "identifiers": {
              "card_id": i,
              "device_id": device_id,
              "unique_id": unique_id,
              "bdf": bdf,
              "model": name
          },
          "power": {
              "average_socket_power_w": power_usage,
              "power_cap_w": power_limit,
              "power_limit_max_w": power_limit_max
          },
          "clocks": {
              "sclk_mhz": sclk,
              "mclk_mhz": mclk,
              "socclk_mhz": socclk
          },
          "temperature": {
              "edge_c": edge_temp,
              "junction_c": junction_temp,
              "memory_c": mem_temp,
              "hbm_c": hbm_temp
          },
          "memory": {
              "vram_total_bytes": vram_total,
              "vram_used_bytes": vram_used,
              "vram_free_bytes": vram_free,
              "vis_vram_total_bytes": vis_vram_total,
              "vis_vram_used_bytes": vis_vram_used
          },
          "utilization": {
              "gpu_busy_percent": gpu_busy,
              "memory_activity_percent": mem_activity
          },
          "ecc": {
              "single_bit_errors": single_bit,
              "double_bit_errors": double_bit,
              "pages_decommissioned": pages_decommissioned
          }
      }
      devices[f"device_{i}"] = device_entry

    return {"system": system_info, **devices}


# Example Usage
if __name__ == "__main__":
  # Currently use Nvidia polling because google colab
  # TODO: Later swap this to AMD polling when running on AMD GPUs
  poller = NvidiaPolling()
  try:
    n = 200
    # poll repeatedly for 200 seconds
    while n:
      data = poller.poll()
      clear_output()
      print(json.dumps(data, indent=2))   # or send to a metrics system
      time.sleep(1)  # adjust interval as needed
      n -= 1
  finally:
    poller.close()
