//! NVML live GPU telemetry, energy accounting, and KS-2 VRAM hard-cap guard (`10.5 GiB`).

use anyhow::{Context, Result, anyhow};
use libloading::{Library, Symbol};
use serde::{Deserialize, Serialize};
use std::ffi::c_void;
use std::sync::Arc;

/// KS-2 VRAM hard cap: 10.5 GiB (`10,752 MiB`).
pub const VRAM_HARD_CAP_BYTES: u64 = 10_752 * 1024 * 1024;
/// Target peak VRAM on RTX 3060 12 GB (`6.11 GiB` = `6,260 MiB`).
pub const TARGET_PEAK_VRAM_MIB: f64 = 6_260.0;

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
struct NvmlMemory {
    total: u64,
    free: u64,
    used: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
struct NvmlUtilization {
    gpu: u32,
    memory: u32,
}

type NvmlReturn = u32;
type NvmlDevice = *mut c_void;

const NVML_SUCCESS: NvmlReturn = 0;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NvmlSnapshot {
    pub total_vram_mib: f64,
    pub used_vram_mib: f64,
    pub free_vram_mib: f64,
    pub power_watts: f64,
    pub total_energy_joules: Option<f64>,
    pub gpu_util_pct: u32,
    pub mem_util_pct: u32,
    pub temp_c: u32,
}

pub struct NvmlMonitor {
    _lib: Arc<Library>,
    device: NvmlDevice,
    fn_shutdown: unsafe extern "C" fn() -> NvmlReturn,
    fn_mem_info: unsafe extern "C" fn(NvmlDevice, *mut NvmlMemory) -> NvmlReturn,
    fn_power_usage: unsafe extern "C" fn(NvmlDevice, *mut u32) -> NvmlReturn,
    fn_total_energy: Option<unsafe extern "C" fn(NvmlDevice, *mut u64) -> NvmlReturn>,
    fn_util_rates: unsafe extern "C" fn(NvmlDevice, *mut NvmlUtilization) -> NvmlReturn,
    fn_temperature: unsafe extern "C" fn(NvmlDevice, u32, *mut u32) -> NvmlReturn,
}

unsafe impl Send for NvmlMonitor {}
unsafe impl Sync for NvmlMonitor {}

impl NvmlMonitor {
    pub fn init(device_index: u32) -> Result<Self> {
        let candidates = [
            "/run/opengl-driver/lib/libnvidia-ml.so.1",
            "libnvidia-ml.so.1",
            "libnvidia-ml.so",
        ];
        let mut last_err = None;
        let mut loaded = None;
        for path in candidates {
            match unsafe { Library::new(path) } {
                Ok(lib) => {
                    loaded = Some(Arc::new(lib));
                    break;
                }
                Err(e) => last_err = Some(e),
            }
        }
        let lib = loaded.ok_or_else(|| anyhow!("Failed to dlopen libnvidia-ml.so.1: {last_err:?}"))?;

        unsafe {
            let fn_init: Symbol<unsafe extern "C" fn() -> NvmlReturn> = lib
                .get(b"nvmlInit_v2\0")
                .or_else(|_| lib.get(b"nvmlInit\0"))
                .context("nvmlInit_v2 symbol missing")?;
            let rc = fn_init();
            if rc != NVML_SUCCESS {
                return Err(anyhow!("nvmlInit_v2 failed with code {rc}"));
            }

            let fn_shutdown: Symbol<unsafe extern "C" fn() -> NvmlReturn> =
                lib.get(b"nvmlShutdown\0")?;
            let fn_get_handle: Symbol<
                unsafe extern "C" fn(u32, *mut NvmlDevice) -> NvmlReturn,
            > = lib
                .get(b"nvmlDeviceGetHandleByIndex_v2\0")
                .or_else(|_| lib.get(b"nvmlDeviceGetHandleByIndex\0"))?;
            let fn_mem_info: Symbol<
                unsafe extern "C" fn(NvmlDevice, *mut NvmlMemory) -> NvmlReturn,
            > = lib.get(b"nvmlDeviceGetMemoryInfo\0")?;
            let fn_power_usage: Symbol<
                unsafe extern "C" fn(NvmlDevice, *mut u32) -> NvmlReturn,
            > = lib.get(b"nvmlDeviceGetPowerUsage\0")?;
            let fn_total_energy: Option<
                unsafe extern "C" fn(NvmlDevice, *mut u64) -> NvmlReturn,
            > = lib
                .get::<unsafe extern "C" fn(NvmlDevice, *mut u64) -> NvmlReturn>(
                    b"nvmlDeviceGetTotalEnergyConsumption\0",
                )
                .ok()
                .map(|s| *s);
            let fn_util_rates: Symbol<
                unsafe extern "C" fn(NvmlDevice, *mut NvmlUtilization) -> NvmlReturn,
            > = lib.get(b"nvmlDeviceGetUtilizationRates\0")?;
            let fn_temperature: Symbol<
                unsafe extern "C" fn(NvmlDevice, u32, *mut u32) -> NvmlReturn,
            > = lib.get(b"nvmlDeviceGetTemperature\0")?;

            let mut device: NvmlDevice = std::ptr::null_mut();
            let rc = fn_get_handle(device_index, &mut device);
            if rc != NVML_SUCCESS {
                return Err(anyhow!("nvmlDeviceGetHandleByIndex failed with code {rc}"));
            }

            Ok(Self {
                fn_shutdown: *fn_shutdown,
                fn_mem_info: *fn_mem_info,
                fn_power_usage: *fn_power_usage,
                fn_total_energy,
                fn_util_rates: *fn_util_rates,
                fn_temperature: *fn_temperature,
                device,
                _lib: lib,
            })
        }
    }

    pub fn snapshot(&self) -> Result<NvmlSnapshot> {
        let mut mem = NvmlMemory::default();
        let mut power_mw: u32 = 0;
        let mut util = NvmlUtilization::default();
        let mut temp: u32 = 0;

        unsafe {
            let rc = (self.fn_mem_info)(self.device, &mut mem);
            if rc != NVML_SUCCESS {
                return Err(anyhow!("nvmlDeviceGetMemoryInfo failed: {rc}"));
            }
            let _ = (self.fn_power_usage)(self.device, &mut power_mw);
            let _ = (self.fn_util_rates)(self.device, &mut util);
            let _ = (self.fn_temperature)(self.device, 0, &mut temp);
        }

        let total_energy_joules = self.fn_total_energy.and_then(|f| {
            let mut mj: u64 = 0;
            let rc = unsafe { f(self.device, &mut mj) };
            if rc == NVML_SUCCESS {
                Some(mj as f64 / 1000.0)
            } else {
                None
            }
        });

        Ok(NvmlSnapshot {
            total_vram_mib: mem.total as f64 / (1024.0 * 1024.0),
            used_vram_mib: mem.used as f64 / (1024.0 * 1024.0),
            free_vram_mib: mem.free as f64 / (1024.0 * 1024.0),
            power_watts: power_mw as f64 / 1000.0,
            total_energy_joules,
            gpu_util_pct: util.gpu,
            mem_util_pct: util.memory,
            temp_c: temp,
        })
    }

    /// Fast memory-only KS-2 VRAM hard-cap check (1 ioctl, avoids power/temp/util overhead).
    pub fn check_vram_cap_mem_only(&self) -> Result<u64> {
        let mut mem = NvmlMemory::default();
        let rc = unsafe { (self.fn_mem_info)(self.device, &mut mem) };
        if rc != NVML_SUCCESS {
            return Err(anyhow!("nvmlDeviceGetMemoryInfo failed: {rc}"));
        }
        if mem.used > VRAM_HARD_CAP_BYTES {
            return Err(anyhow!(
                "KS-2 VRAM_HARD_CAP tripped: {:.1} MiB used > {:.1} MiB cap",
                mem.used as f64 / (1024.0 * 1024.0),
                VRAM_HARD_CAP_BYTES as f64 / (1024.0 * 1024.0)
            ));
        }
        Ok(mem.used)
    }

    /// Enforces KS-2 VRAM hard cap (10.5 GiB). Returns Err if exceeded.
    pub fn check_vram_cap(&self) -> Result<NvmlSnapshot> {
        let snap = self.snapshot()?;
        let used_bytes = (snap.used_vram_mib * 1024.0 * 1024.0) as u64;
        if used_bytes > VRAM_HARD_CAP_BYTES {
            return Err(anyhow!(
                "KS-2 VRAM_HARD_CAP tripped: {:.1} MiB used > {:.1} MiB cap",
                snap.used_vram_mib,
                VRAM_HARD_CAP_BYTES as f64 / (1024.0 * 1024.0)
            ));
        }
        Ok(snap)
    }
}

impl Drop for NvmlMonitor {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.fn_shutdown)();
        }
    }
}
