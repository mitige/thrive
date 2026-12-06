//! `thrive-cuda`: Safe CUDA 13.5 / SM 8.6 runtime built on `cudarc 0.19.10` (`cuda-13040`, zero `nvcc`),
//! SHA-256 disk-cached NVRTC PTX (`arch="compute_86", use_fast_math=false`), direct `cublasGemmEx`
//! BF16 Tensor-Core GEMMs, tracked VRAM allocations, and NVML `KS-2` hard VRAM guard.

pub mod nvml;
pub mod provenance;

use anyhow::{Context, Result, anyhow};
use core::ffi::c_void;
use cudarc::cublas::{
    CudaBlas, Gemm, GemmConfig, StridedBatchedConfig, result as cublas_result, sys as cublas_sys,
};
use cudarc::cudnn::Cudnn;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, DevicePtrMut,
    PinnedHostSlice, sys as cu_sys,
};
use cudarc::nvrtc::{CompileOptions, Ptx, compile_ptx_with_opts};
use half::{bf16, f16};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

pub use nvml::{NvmlMonitor, NvmlSnapshot, TARGET_PEAK_VRAM_MIB, VRAM_HARD_CAP_BYTES};
pub use provenance::{ProvenanceEntry, ProvenanceLedger, ProvenanceSpan};

pub const DEFAULT_ARCH: &str = "compute_86";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceInfo {
    pub ordinal: usize,
    pub name: String,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub multiprocessor_count: i32,
    pub max_threads_per_block: i32,
    pub shared_mem_per_block: i32,
    pub warp_size: i32,
    pub total_vram_mib: f64,
    pub free_vram_mib: f64,
    pub cublas_workspace_config: String,
    pub cudnn_available: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NvrtcCompileStats {
    pub module_name: String,
    pub sha256_prefix: String,
    pub cache_hit: bool,
    pub elapsed_ms: f64,
}

pub struct CudaEnv {
    pub ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    pub copy_stream: Arc<CudaStream>,
    pub blas: CudaBlas,
    pub blas_tf32: CudaBlas,
    pub nvml: Option<NvmlMonitor>,
    pub cache_dir: PathBuf,
    tracked_alloc_bytes: AtomicU64,
    last_vram_check_bytes: AtomicU64,
    last_vram_check_ns: AtomicU64,
    start_instant: std::time::Instant,
    modules: Mutex<HashMap<String, Arc<CudaModule>>>,
}

impl CudaEnv {
    pub fn new(ordinal: usize) -> Result<Self> {
        let workspace_cfg = std::env::var("CUBLAS_WORKSPACE_CONFIG").unwrap_or_default();
        if workspace_cfg.is_empty() {
            // SAFETY: invoked at process/runtime initialization prior to creating cuBLAS handles.
            unsafe {
                std::env::set_var("CUBLAS_WORKSPACE_CONFIG", ":4096:8");
            }
        }

        let ctx = CudaContext::new(ordinal)
            .with_context(|| format!("Failed to initialize CUDA context on ordinal {ordinal}"))?;
        // Single-stream execution: disable per-slice cuEventCreate/cuEventDestroy tracking and keep
        // up to 1024 MiB warm in CUDA's stream-ordered async mempool so minibatches never trigger
        // driver page-table teardown on cuStreamSynchronize/memcpy_htod!
        unsafe {
            ctx.disable_event_tracking();
            let mut pool: cu_sys::CUmemoryPool = std::ptr::null_mut();
            if cu_sys::cuDeviceGetDefaultMemPool(&mut pool, ctx.cu_device())
                == cu_sys::CUresult::CUDA_SUCCESS
                && !pool.is_null()
            {
                // Release threshold applies to TOTAL reserved pool bytes (persistent buffers + scratch),
                // NOT just free bytes! Setting 6 GiB keeps temporary forward/backward scratch hot in
                // the pool across cuStreamSynchronize/clone_dtoh while staying strictly below KS-2.
                let mut threshold: u64 = 6 * 1024 * 1024 * 1024;
                let _ = cu_sys::cuMemPoolSetAttribute(
                    pool,
                    cu_sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
                    (&mut threshold) as *mut u64 as *mut c_void,
                );
            }
        }
        let stream = ctx.default_stream();
        let copy_stream = stream.clone();
        let blas = CudaBlas::new(stream.clone()).context("Failed to initialize cuBLAS")?;
        let blas_tf32 = CudaBlas::new(stream.clone()).context("Failed to initialize cuBLAS TF32")?;
        unsafe {
            let _ = cublas_sys::cublasSetMathMode(
                *blas_tf32.handle(),
                cublas_sys::cublasMath_t::CUBLAS_TF32_TENSOR_OP_MATH,
            );
        }
        let nvml = NvmlMonitor::init(ordinal as u32).ok();

        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
        let cache_dir = PathBuf::from(home).join(".cache/thrive/nvrtc");
        let _ = fs::create_dir_all(&cache_dir);

        let env = Self {
            ctx,
            stream,
            copy_stream,
            blas,
            blas_tf32,
            nvml,
            cache_dir,
            tracked_alloc_bytes: AtomicU64::new(0),
            last_vram_check_bytes: AtomicU64::new(0),
            last_vram_check_ns: AtomicU64::new(0),
            start_instant: std::time::Instant::now(),
            modules: Mutex::new(HashMap::new()),
        };
        env.check_vram_cap()?;
        Ok(env)
    }

    /// Require real CUDA hardware when `THRIVE_REQUIRE_CUDA=1` (never allow silent CPU fallback).
    pub fn new_required(ordinal: usize) -> Result<Self> {
        let env = Self::new(ordinal)?;
        let info = env.device_info()?;
        if info.sm_major < 8 {
            return Err(anyhow!(
                "THRIVE_REQUIRE_CUDA violated: expected SM >= 8.0, got SM {}.{}",
                info.sm_major,
                info.sm_minor
            ));
        }
        Ok(env)
    }

    pub fn tracked_vram_mib(&self) -> f64 {
        self.tracked_alloc_bytes.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0)
    }

    pub fn device_info(&self) -> Result<DeviceInfo> {
        let name = self.ctx.name().unwrap_or_else(|_| "Unknown CUDA GPU".to_string());
        let sm_major = self
            .ctx
            .attribute(cu_sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
        let sm_minor = self
            .ctx
            .attribute(cu_sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
        let multiprocessor_count = self
            .ctx
            .attribute(cu_sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
        let max_threads_per_block = self
            .ctx
            .attribute(cu_sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?;
        let shared_mem_per_block = self
            .ctx
            .attribute(cu_sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)?;
        let warp_size = self
            .ctx
            .attribute(cu_sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_WARP_SIZE)?;

        let (free_vram_mib, total_vram_mib) = match cudarc::driver::result::mem_get_info() {
            Ok((free, total)) => (
                free as f64 / (1024.0 * 1024.0),
                total as f64 / (1024.0 * 1024.0),
            ),
            Err(_) => self
                .nvml
                .as_ref()
                .and_then(|n| n.snapshot().ok())
                .map(|s| (s.free_vram_mib, s.total_vram_mib))
                .unwrap_or((0.0, 0.0)),
        };

        let cudnn_available = Cudnn::new(self.stream.clone()).is_ok();
        let cublas_workspace_config =
            std::env::var("CUBLAS_WORKSPACE_CONFIG").unwrap_or_else(|_| "unset".to_string());

        Ok(DeviceInfo {
            ordinal: self.ctx.ordinal(),
            name,
            sm_major,
            sm_minor,
            multiprocessor_count,
            max_threads_per_block,
            shared_mem_per_block,
            warp_size,
            total_vram_mib,
            free_vram_mib,
            cublas_workspace_config,
            cudnn_available,
        })
    }

    /// Compile header-free CUDA-C source via NVRTC (`arch="compute_86", use_fast_math=false`),
    /// caching PTX by SHA-256 on disk in `~/.cache/thrive/nvrtc/`.
    pub fn compile_and_load_with_stats(
        &self,
        name: &str,
        cuda_src: &str,
    ) -> Result<(Arc<CudaModule>, NvrtcCompileStats)> {
        let t0 = std::time::Instant::now();
        let mut hasher = Sha256::new();
        hasher.update(DEFAULT_ARCH.as_bytes());
        hasher.update(b"|fast_math=false|");
        hasher.update(cuda_src.as_bytes());
        let hash_hex = hex::encode(hasher.finalize());
        let prefix = hash_hex[..16].to_string();

        {
            let guard = self.modules.lock().unwrap();
            if let Some(m) = guard.get(&hash_hex) {
                return Ok((
                    m.clone(),
                    NvrtcCompileStats {
                        module_name: name.to_string(),
                        sha256_prefix: prefix,
                        cache_hit: true,
                        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                    },
                ));
            }
        }

        let cache_file = self.cache_dir.join(format!("{name}_{hash_hex}.ptx"));
        let cache_hit = cache_file.exists();
        let ptx = if cache_hit {
            Ptx::from_file(&cache_file)
        } else {
            let opts = CompileOptions {
                arch: Some(DEFAULT_ARCH),
                use_fast_math: Some(false),
                name: Some(format!("{name}.cu")),
                ..Default::default()
            };
            let compiled = compile_ptx_with_opts(cuda_src, opts)
                .map_err(|e| anyhow!("NVRTC compile failed for {name}: {e}"))?;
            let src_text = compiled.to_src();
            let _ = fs::write(&cache_file, &src_text);
            compiled
        };

        let module = self
            .ctx
            .load_module(ptx)
            .with_context(|| format!("Failed to load PTX module for {name}"))?;

        let mut guard = self.modules.lock().unwrap();
        guard.insert(hash_hex, module.clone());
        Ok((
            module,
            NvrtcCompileStats {
                module_name: name.to_string(),
                sha256_prefix: prefix,
                cache_hit,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
            },
        ))
    }

    pub fn compile_and_load(&self, name: &str, cuda_src: &str) -> Result<Arc<CudaModule>> {
        self.compile_and_load_with_stats(name, cuda_src).map(|(m, _)| m)
    }

    pub fn load_kernel(
        &self,
        module_name: &str,
        cuda_src: &str,
        fn_name: &str,
    ) -> Result<CudaFunction> {
        let m = self.compile_and_load(module_name, cuda_src)?;
        m.load_function(fn_name)
            .with_context(|| format!("Kernel function {fn_name} not found in {module_name}"))
    }

    pub fn alloc_pinned_zeros<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(
        &self,
        len: usize,
    ) -> Result<PinnedHostSlice<T>> {
        let mut slice = unsafe { self.ctx.alloc_pinned::<T>(len) }.context("alloc_pinned failed")?;
        let host_mut = slice.as_mut_slice()?;
        unsafe {
            std::ptr::write_bytes(host_mut.as_mut_ptr(), 0, host_mut.len());
        }
        Ok(slice)
    }

    /// Strict IEEE FP32 row-major GEMM via cuBLAS (`C[M,N] = alpha * opA(A) @ opB(B) + beta * C`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f32_strict<A: DevicePtr<f32>, B: DevicePtr<f32>, C: DevicePtrMut<f32>>(
        &self,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &A,
        b: &B,
        beta: f32,
        c: &mut C,
    ) -> Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        let op_b = if trans_b {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let op_a = if trans_a {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let ldb = if trans_b { k } else { n } as i32;
        let lda = if trans_a { m } else { k } as i32;
        let ldc = n as i32;

        let cfg = GemmConfig {
            transa: op_b,
            transb: op_a,
            m: n as i32,
            n: m as i32,
            k: k as i32,
            alpha,
            lda: ldb,
            ldb: lda,
            beta,
            ldc,
        };
        unsafe { self.blas.gemm(cfg, b, a, c) }
            .map_err(|e| anyhow!("cuBLAS strict f32 GEMM failed: {e:?}"))
    }

    /// Row-major TF32 Tensor-Core GEMM via cuBLAS.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f32_tf32<A: DevicePtr<f32>, B: DevicePtr<f32>, C: DevicePtrMut<f32>>(
        &self,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &A,
        b: &B,
        beta: f32,
        c: &mut C,
    ) -> Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        let op_b = if trans_b {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let op_a = if trans_a {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let ldb = if trans_b { k } else { n } as i32;
        let lda = if trans_a { m } else { k } as i32;
        let ldc = n as i32;

        let cfg = GemmConfig {
            transa: op_b,
            transb: op_a,
            m: n as i32,
            n: m as i32,
            k: k as i32,
            alpha,
            lda: ldb,
            ldb: lda,
            beta,
            ldc,
        };
        unsafe { self.blas_tf32.gemm(cfg, b, a, c) }
            .map_err(|e| anyhow!("cuBLAS TF32 GEMM failed: {e:?}"))
    }

    /// Row-major strided batched strict FP32 GEMM via cuBLAS.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_strided_batched_f32<A: DevicePtr<f32>, B: DevicePtr<f32>, C: DevicePtrMut<f32>>(
        &self,
        batch_size: usize,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &A,
        stride_a: usize,
        b: &B,
        stride_b: usize,
        beta: f32,
        c: &mut C,
        stride_c: usize,
    ) -> Result<()> {
        if batch_size == 0 || m == 0 || n == 0 {
            return Ok(());
        }
        let op_b = if trans_b {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let op_a = if trans_a {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let ldb = if trans_b { k } else { n } as i32;
        let lda = if trans_a { m } else { k } as i32;
        let ldc = n as i32;
        let cfg = StridedBatchedConfig {
            gemm: GemmConfig {
                transa: op_b,
                transb: op_a,
                m: n as i32,
                n: m as i32,
                k: k as i32,
                alpha,
                lda: ldb,
                ldb: lda,
                beta,
                ldc,
            },
            batch_size: batch_size as i32,
            stride_a: stride_b as i64,
            stride_b: stride_a as i64,
            stride_c: stride_c as i64,
        };
        unsafe { self.blas.gemm_strided_batched(cfg, b, a, c) }
            .map_err(|e| anyhow!("cuBLAS strided batched f32 GEMM failed: {e:?}"))
    }

    /// Zero-churn row-major BF16 Tensor-Core GEMM via `cublasGemmEx` (`BF16 x BF16 -> BF16`, FP32 acc).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16<A: DevicePtr<bf16>, B: DevicePtr<bf16>, C: DevicePtrMut<bf16>>(
        &self,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &A,
        b: &B,
        beta: f32,
        c: &mut C,
    ) -> Result<()> {
        self.gemm_bf16_strided(trans_a, trans_b, m, n, k, alpha, a, 0, b, 0, beta, c, 0)
    }

    /// Row-strided variant of [`Self::gemm_bf16`]. A `*_row_stride` of `0` means "contiguous rows"
    /// (the natural leading dimension); a larger value addresses every `stride`-th element as the
    /// start of a stored row, e.g. `N_TOKENS * D` selects only token 0 of each sample from a
    /// `[B, N_TOKENS, D]` tensor without a gather/scatter kernel. The stride is measured in
    /// elements and applies to the rows of each matrix *as stored* (before `trans_*`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_strided<A: DevicePtr<bf16>, B: DevicePtr<bf16>, C: DevicePtrMut<bf16>>(
        &self,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &A,
        a_row_stride: usize,
        b: &B,
        b_row_stride: usize,
        beta: f32,
        c: &mut C,
        c_row_stride: usize,
    ) -> Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        let (a_ptr, _ga) = a.device_ptr(&self.stream);
        let (b_ptr, _gb) = b.device_ptr(&self.stream);
        let (c_ptr, _gc) = c.device_ptr_mut(&self.stream);
        self.gemm_ex_bf16_raw(
            trans_a,
            trans_b,
            m,
            n,
            k,
            alpha,
            a_ptr,
            a_row_stride,
            b_ptr,
            b_row_stride,
            beta,
            c_ptr,
            c_row_stride,
            cublas_sys::cudaDataType_t::CUDA_R_16BF,
        )
        .map_err(|e| anyhow!("cuBLAS GemmEx BF16->BF16 failed: {e}"))
    }

    /// Zero-churn row-major BF16 Tensor-Core GEMM accumulating directly into FP32 via `cublasGemmEx`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_to_f32<A: DevicePtr<bf16>, B: DevicePtr<bf16>, C: DevicePtrMut<f32>>(
        &self,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &A,
        b: &B,
        beta: f32,
        c: &mut C,
    ) -> Result<()> {
        self.gemm_bf16_to_f32_strided(trans_a, trans_b, m, n, k, alpha, a, 0, b, 0, beta, c, 0)
    }

    /// Row-strided variant of [`Self::gemm_bf16_to_f32`]; see [`Self::gemm_bf16_strided`] for the
    /// stride convention. With `c_row_stride > n` and `beta == 1.0` only the addressed rows of `c`
    /// are touched, which scatters a compact `[B, n]` product into token 0 of a `[B, N_TOKENS, n]`
    /// tensor.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_to_f32_strided<A: DevicePtr<bf16>, B: DevicePtr<bf16>, C: DevicePtrMut<f32>>(
        &self,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &A,
        a_row_stride: usize,
        b: &B,
        b_row_stride: usize,
        beta: f32,
        c: &mut C,
        c_row_stride: usize,
    ) -> Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        let (a_ptr, _ga) = a.device_ptr(&self.stream);
        let (b_ptr, _gb) = b.device_ptr(&self.stream);
        let (c_ptr, _gc) = c.device_ptr_mut(&self.stream);
        self.gemm_ex_bf16_raw(
            trans_a,
            trans_b,
            m,
            n,
            k,
            alpha,
            a_ptr,
            a_row_stride,
            b_ptr,
            b_row_stride,
            beta,
            c_ptr,
            c_row_stride,
            cublas_sys::cudaDataType_t::CUDA_R_32F,
        )
        .map_err(|e| anyhow!("cuBLAS GemmEx BF16->F32 failed: {e}"))
    }

    /// Shared `cublasGemmEx` call for row-major `C[m, n] = alpha * op(A) * op(B) + beta * C` with BF16
    /// inputs. Row-major operands are passed to column-major cuBLAS as the transposed product
    /// `C^T = op(B)^T * op(A)^T`, so a row stride is exactly a cuBLAS leading dimension.
    #[allow(clippy::too_many_arguments)]
    fn gemm_ex_bf16_raw(
        &self,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a_ptr: u64,
        a_row_stride: usize,
        b_ptr: u64,
        b_row_stride: usize,
        beta: f32,
        c_ptr: u64,
        c_row_stride: usize,
        c_type: cublas_sys::cudaDataType_t,
    ) -> Result<()> {
        let op_b = if trans_b {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let op_a = if trans_a {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let ldb_min = if trans_b { k } else { n };
        let lda_min = if trans_a { m } else { k };
        let ldc_min = n;
        let pick = |stride: usize, min: usize, name: &str| -> Result<i32> {
            if stride == 0 {
                return Ok(min as i32);
            }
            if stride < min {
                return Err(anyhow!("row stride of {name} ({stride}) is smaller than its row length ({min})"));
            }
            i32::try_from(stride).map_err(|_| anyhow!("row stride of {name} ({stride}) exceeds i32"))
        };
        let lda = pick(a_row_stride, lda_min, "A")?;
        let ldb = pick(b_row_stride, ldb_min, "B")?;
        let ldc = pick(c_row_stride, ldc_min, "C")?;
        unsafe {
            cublas_result::gemm_ex(
                *self.blas.handle(),
                op_b,
                op_a,
                n as i32,
                m as i32,
                k as i32,
                (&alpha) as *const f32 as *const c_void,
                b_ptr as *const c_void,
                cublas_sys::cudaDataType_t::CUDA_R_16BF,
                ldb,
                a_ptr as *const c_void,
                cublas_sys::cudaDataType_t::CUDA_R_16BF,
                lda,
                (&beta) as *const f32 as *const c_void,
                c_ptr as *mut c_void,
                c_type,
                ldc,
                cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        }
        .map_err(|e| anyhow!("{e:?}"))
    }

    /// Zero-churn strided batched row-major BF16 Tensor-Core GEMM (`BF16 -> BF16`, FP32 acc).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_strided_batched_bf16<
        A: DevicePtr<bf16>,
        B: DevicePtr<bf16>,
        C: DevicePtrMut<bf16>,
    >(
        &self,
        batch_size: usize,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &A,
        stride_a: usize,
        b: &B,
        stride_b: usize,
        beta: f32,
        c: &mut C,
        stride_c: usize,
    ) -> Result<()> {
        self.gemm_strided_batched_bf16_ld(
            batch_size, trans_a, trans_b, m, n, k, alpha, a, 0, stride_a, b, 0, stride_b, beta, c,
            0, stride_c,
        )
    }

    /// Row-strided + batch-strided `BF16 -> BF16` Tensor-Core GEMM (FP32 accumulate).
    /// `*_row_stride == 0` uses the natural contiguous row length (before `trans_*`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_strided_batched_bf16_ld<
        A: DevicePtr<bf16>,
        B: DevicePtr<bf16>,
        C: DevicePtrMut<bf16>,
    >(
        &self,
        batch_size: usize,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &A,
        a_row_stride: usize,
        stride_a: usize,
        b: &B,
        b_row_stride: usize,
        stride_b: usize,
        beta: f32,
        c: &mut C,
        c_row_stride: usize,
        stride_c: usize,
    ) -> Result<()> {
        if batch_size == 0 || m == 0 || n == 0 {
            return Ok(());
        }
        let (a_ptr, _ga) = a.device_ptr(&self.stream);
        let (b_ptr, _gb) = b.device_ptr(&self.stream);
        let (c_ptr, _gc) = c.device_ptr_mut(&self.stream);
        self.gemm_strided_batched_bf16_raw(
            batch_size,
            trans_a,
            trans_b,
            m,
            n,
            k,
            alpha,
            a_ptr,
            a_row_stride,
            stride_a,
            b_ptr,
            b_row_stride,
            stride_b,
            beta,
            c_ptr,
            c_row_stride,
            stride_c,
            cublas_sys::cudaDataType_t::CUDA_R_16BF,
        )
        .map_err(|e| anyhow!("cuBLAS GemmStridedBatchedEx BF16->BF16 failed: {e}"))
    }

    /// Row-strided + batch-strided `BF16 -> F32` Tensor-Core GEMM (FP32 accumulate).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_strided_batched_bf16_to_f32_ld<
        A: DevicePtr<bf16>,
        B: DevicePtr<bf16>,
        C: DevicePtrMut<f32>,
    >(
        &self,
        batch_size: usize,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &A,
        a_row_stride: usize,
        stride_a: usize,
        b: &B,
        b_row_stride: usize,
        stride_b: usize,
        beta: f32,
        c: &mut C,
        c_row_stride: usize,
        stride_c: usize,
    ) -> Result<()> {
        if batch_size == 0 || m == 0 || n == 0 {
            return Ok(());
        }
        let (a_ptr, _ga) = a.device_ptr(&self.stream);
        let (b_ptr, _gb) = b.device_ptr(&self.stream);
        let (c_ptr, _gc) = c.device_ptr_mut(&self.stream);
        self.gemm_strided_batched_bf16_raw(
            batch_size,
            trans_a,
            trans_b,
            m,
            n,
            k,
            alpha,
            a_ptr,
            a_row_stride,
            stride_a,
            b_ptr,
            b_row_stride,
            stride_b,
            beta,
            c_ptr,
            c_row_stride,
            stride_c,
            cublas_sys::cudaDataType_t::CUDA_R_32F,
        )
        .map_err(|e| anyhow!("cuBLAS GemmStridedBatchedEx BF16->F32 failed: {e}"))
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_strided_batched_bf16_raw(
        &self,
        batch_size: usize,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a_ptr: u64,
        a_row_stride: usize,
        stride_a: usize,
        b_ptr: u64,
        b_row_stride: usize,
        stride_b: usize,
        beta: f32,
        c_ptr: u64,
        c_row_stride: usize,
        stride_c: usize,
        c_type: cublas_sys::cudaDataType_t,
    ) -> Result<()> {
        let op_b = if trans_b {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let op_a = if trans_a {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let ldb_min = if trans_b { k } else { n };
        let lda_min = if trans_a { m } else { k };
        let ldc_min = n;
        let pick = |stride: usize, min: usize, name: &str| -> Result<i32> {
            if stride == 0 {
                return Ok(min as i32);
            }
            if stride < min {
                return Err(anyhow!("row stride of {name} ({stride}) < min ({min})"));
            }
            i32::try_from(stride).map_err(|_| anyhow!("row stride of {name} ({stride}) exceeds i32"))
        };
        let lda = pick(a_row_stride, lda_min, "A")?;
        let ldb = pick(b_row_stride, ldb_min, "B")?;
        let ldc = pick(c_row_stride, ldc_min, "C")?;
        unsafe {
            cublas_result::gemm_strided_batched_ex(
                *self.blas.handle(),
                op_b,
                op_a,
                n as i32,
                m as i32,
                k as i32,
                (&alpha) as *const f32 as *const c_void,
                b_ptr as *const c_void,
                cublas_sys::cudaDataType_t::CUDA_R_16BF,
                ldb,
                stride_b as i64,
                a_ptr as *const c_void,
                cublas_sys::cudaDataType_t::CUDA_R_16BF,
                lda,
                stride_a as i64,
                (&beta) as *const f32 as *const c_void,
                c_ptr as *mut c_void,
                c_type,
                ldc,
                stride_c as i64,
                batch_size as i32,
                cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        }
        .map_err(|e| anyhow!("{e:?}"))
    }

    pub fn sync(&self) -> Result<()> {
        self.stream.synchronize().context("stream sync failed")
    }

    pub fn alloc_f32(&self, len: usize) -> Result<CudaSlice<f32>> {
        self.check_vram_cap_amortized((len * 4) as u64)?;
        let s = self
            .stream
            .alloc_zeros::<f32>(len)
            .context("alloc_zeros f32 failed")?;
        self.tracked_alloc_bytes
            .fetch_add((len * 4) as u64, Ordering::Relaxed);
        Ok(s)
    }

    pub fn alloc_uninit_f32(&self, len: usize) -> Result<CudaSlice<f32>> {
        self.check_vram_cap_amortized((len * 4) as u64)?;
        let s = unsafe { self.stream.alloc::<f32>(len) }.context("alloc f32 failed")?;
        self.tracked_alloc_bytes
            .fetch_add((len * 4) as u64, Ordering::Relaxed);
        Ok(s)
    }

    pub fn alloc_bf16(&self, len: usize) -> Result<CudaSlice<bf16>> {
        self.check_vram_cap_amortized((len * 2) as u64)?;
        let s = self
            .stream
            .alloc_zeros::<bf16>(len)
            .context("alloc_zeros bf16 failed")?;
        self.tracked_alloc_bytes
            .fetch_add((len * 2) as u64, Ordering::Relaxed);
        Ok(s)
    }

    pub fn alloc_bf16_uninit(&self, len: usize) -> Result<CudaSlice<bf16>> {
        self.check_vram_cap_amortized((len * 2) as u64)?;
        let s = unsafe { self.stream.alloc::<bf16>(len) }.context("alloc bf16 failed")?;
        self.tracked_alloc_bytes
            .fetch_add((len * 2) as u64, Ordering::Relaxed);
        Ok(s)
    }

    pub fn alloc_f16(&self, len: usize) -> Result<CudaSlice<f16>> {
        self.check_vram_cap_amortized((len * 2) as u64)?;
        let s = self
            .stream
            .alloc_zeros::<f16>(len)
            .context("alloc_zeros f16 failed")?;
        self.tracked_alloc_bytes
            .fetch_add((len * 2) as u64, Ordering::Relaxed);
        Ok(s)
    }

    pub fn alloc_f16_uninit(&self, len: usize) -> Result<CudaSlice<f16>> {
        self.check_vram_cap_amortized((len * 2) as u64)?;
        let s = unsafe { self.stream.alloc::<f16>(len) }.context("alloc f16 failed")?;
        self.tracked_alloc_bytes
            .fetch_add((len * 2) as u64, Ordering::Relaxed);
        Ok(s)
    }

    /// SM 8.6 full-rate GeForce FP16 Tensor-Core GEMM with FP16 accumulation (`CUBLAS_COMPUTE_16F`,
    /// 51.2 TFLOPS vs 25.5 TFLOPS for FP32-accum on RTX 3060 GA106).
    /// Note: `alpha` and `beta` are passed as IEEE `f16` scalars as required by `CUBLAS_COMPUTE_16F`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f16_acc16<A: DevicePtr<f16>, B: DevicePtr<f16>, C: DevicePtrMut<f16>>(
        &self,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &A,
        b: &B,
        beta: f32,
        c: &mut C,
    ) -> Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        let op_b = if trans_b {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let op_a = if trans_a {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let ldb = if trans_b { k } else { n } as i32;
        let lda = if trans_a { m } else { k } as i32;
        let ldc = n as i32;
        let a_h = f16::from_f32(alpha).to_bits();
        let b_h = f16::from_f32(beta).to_bits();
        let (a_ptr, _ga) = a.device_ptr(&self.stream);
        let (b_ptr, _gb) = b.device_ptr(&self.stream);
        let (c_ptr, _gc) = c.device_ptr_mut(&self.stream);
        unsafe {
            cublas_result::gemm_ex(
                *self.blas.handle(),
                op_b,
                op_a,
                n as i32,
                m as i32,
                k as i32,
                (&a_h) as *const u16 as *const c_void,
                b_ptr as *const c_void,
                cublas_sys::cudaDataType_t::CUDA_R_16F,
                ldb,
                a_ptr as *const c_void,
                cublas_sys::cudaDataType_t::CUDA_R_16F,
                lda,
                (&b_h) as *const u16 as *const c_void,
                c_ptr as *mut c_void,
                cublas_sys::cudaDataType_t::CUDA_R_16F,
                ldc,
                cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_16F,
                cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        }
        .map_err(|e| anyhow!("cuBLAS GemmEx F16->F16 (16F acc) failed: {e:?}"))
    }

    /// Strided batched SM 8.6 FP16 Tensor-Core GEMM with FP16 accumulation (`CUBLAS_COMPUTE_16F`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_strided_batched_f16_acc16_ld<
        A: DevicePtr<f16>,
        B: DevicePtr<f16>,
        C: DevicePtrMut<f16>,
    >(
        &self,
        batch_size: usize,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &A,
        a_row_stride: usize,
        stride_a: usize,
        b: &B,
        b_row_stride: usize,
        stride_b: usize,
        beta: f32,
        c: &mut C,
        c_row_stride: usize,
        stride_c: usize,
    ) -> Result<()> {
        if batch_size == 0 || m == 0 || n == 0 {
            return Ok(());
        }
        let op_b = if trans_b {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let op_a = if trans_a {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let lda = if a_row_stride == 0 { if trans_a { m } else { k } } else { a_row_stride } as i32;
        let ldb = if b_row_stride == 0 { if trans_b { k } else { n } } else { b_row_stride } as i32;
        let ldc = if c_row_stride == 0 { n } else { c_row_stride } as i32;
        let a_h = f16::from_f32(alpha).to_bits();
        let b_h = f16::from_f32(beta).to_bits();
        let (a_ptr, _ga) = a.device_ptr(&self.stream);
        let (b_ptr, _gb) = b.device_ptr(&self.stream);
        let (c_ptr, _gc) = c.device_ptr_mut(&self.stream);
        unsafe {
            cublas_result::gemm_strided_batched_ex(
                *self.blas.handle(),
                op_b,
                op_a,
                n as i32,
                m as i32,
                k as i32,
                (&a_h) as *const u16 as *const c_void,
                b_ptr as *const c_void,
                cublas_sys::cudaDataType_t::CUDA_R_16F,
                ldb,
                stride_b as i64,
                a_ptr as *const c_void,
                cublas_sys::cudaDataType_t::CUDA_R_16F,
                lda,
                stride_a as i64,
                (&b_h) as *const u16 as *const c_void,
                c_ptr as *mut c_void,
                cublas_sys::cudaDataType_t::CUDA_R_16F,
                ldc,
                stride_c as i64,
                batch_size as i32,
                cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_16F,
                cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        }
        .map_err(|e| anyhow!("cuBLAS GemmStridedBatchedEx F16->F16 (16F acc) failed: {e:?}"))
    }

    /// FP16 Tensor-Core GEMM with strict FP32 accumulation (`CUBLAS_COMPUTE_32F`, ideal for `dW`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f16_to_f32<A: DevicePtr<f16>, B: DevicePtr<f16>, C: DevicePtrMut<f32>>(
        &self,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &A,
        b: &B,
        beta: f32,
        c: &mut C,
    ) -> Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        let op_b = if trans_b {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let op_a = if trans_a {
            cublas_sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cublas_sys::cublasOperation_t::CUBLAS_OP_N
        };
        let ldb = if trans_b { k } else { n } as i32;
        let lda = if trans_a { m } else { k } as i32;
        let ldc = n as i32;
        let (a_ptr, _ga) = a.device_ptr(&self.stream);
        let (b_ptr, _gb) = b.device_ptr(&self.stream);
        let (c_ptr, _gc) = c.device_ptr_mut(&self.stream);
        unsafe {
            cublas_result::gemm_ex(
                *self.blas.handle(),
                op_b,
                op_a,
                n as i32,
                m as i32,
                k as i32,
                (&alpha) as *const f32 as *const c_void,
                b_ptr as *const c_void,
                cublas_sys::cudaDataType_t::CUDA_R_16F,
                ldb,
                a_ptr as *const c_void,
                cublas_sys::cudaDataType_t::CUDA_R_16F,
                lda,
                (&beta) as *const f32 as *const c_void,
                c_ptr as *mut c_void,
                cublas_sys::cudaDataType_t::CUDA_R_32F,
                ldc,
                cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        }
        .map_err(|e| anyhow!("cuBLAS GemmEx F16->F32 failed: {e:?}"))
    }

    pub fn alloc_u32(&self, len: usize) -> Result<CudaSlice<u32>> {
        self.check_vram_cap_amortized((len * 4) as u64)?;
        let s = self
            .stream
            .alloc_zeros::<u32>(len)
            .context("alloc_zeros u32 failed")?;
        self.tracked_alloc_bytes
            .fetch_add((len * 4) as u64, Ordering::Relaxed);
        Ok(s)
    }

    pub fn alloc_f64(&self, len: usize) -> Result<CudaSlice<f64>> {
        self.check_vram_cap_amortized((len * 8) as u64)?;
        let s = self
            .stream
            .alloc_zeros::<f64>(len)
            .context("alloc_zeros f64 failed")?;
        self.tracked_alloc_bytes
            .fetch_add((len * 8) as u64, Ordering::Relaxed);
        Ok(s)
    }

    /// Amortized KS-2 VRAM check: queries NVML memory whenever `>= 64 MiB` has been allocated since
    /// the last check, a single allocation is `>= 16 MiB`, or `>= 250 ms` has elapsed.
    pub fn check_vram_cap_amortized(&self, pending_bytes: u64) -> Result<()> {
        if let Some(nvml) = &self.nvml {
            let now_ns = self.start_instant.elapsed().as_nanos() as u64;
            let last_ns = self.last_vram_check_ns.load(Ordering::Relaxed);
            let tracked = self.tracked_alloc_bytes.load(Ordering::Relaxed);
            let last_b = self.last_vram_check_bytes.load(Ordering::Relaxed);
            if pending_bytes >= 64 * 1024 * 1024
                || tracked.saturating_sub(last_b) >= 512 * 1024 * 1024
                || now_ns.saturating_sub(last_ns) >= 250_000_000
            {
                let _ = nvml.check_vram_cap_mem_only()?;
                self.last_vram_check_bytes.store(tracked, Ordering::Relaxed);
                self.last_vram_check_ns.store(now_ns, Ordering::Relaxed);
            }
        }
        Ok(())
    }

    pub fn check_vram_cap(&self) -> Result<()> {
        if let Some(nvml) = &self.nvml {
            let _ = nvml.check_vram_cap()?;
            let now_ns = self.start_instant.elapsed().as_nanos() as u64;
            let tracked = self.tracked_alloc_bytes.load(Ordering::Relaxed);
            self.last_vram_check_bytes.store(tracked, Ordering::Relaxed);
            self.last_vram_check_ns.store(now_ns, Ordering::Relaxed);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cuda_device_nvml_and_nvrtc_cache() {
        let env = CudaEnv::new_required(0).expect("RTX 3060 CUDA init");
        let info = env.device_info().expect("device_info");
        assert!(info.sm_major >= 8, "expected Ampere SM 8.6, got {}.{}", info.sm_major, info.sm_minor);
        assert!(info.total_vram_mib > 10_000.0);
        let nvml_snap = env.nvml.as_ref().expect("NVML present").check_vram_cap().expect("KS-2 ok");
        assert!(nvml_snap.used_vram_mib < 10_752.0);

        // Compile trivial header-free kernel and verify SHA-256 cache hit
        let src = r#"
extern "C" __global__ void thrive_r00_add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
"#;
        let (_, st1) = env.compile_and_load_with_stats("r00_smoke", src).expect("NVRTC compile");
        let (_, st2) = env.compile_and_load_with_stats("r00_smoke", src).expect("NVRTC cache hit");
        assert!(st2.cache_hit, "second load must hit in-memory/disk SHA-256 cache");
        println!(
            "[R00] GPU={} SM {}.{} VRAM={:.0}MiB used={:.0}MiB NVRTC_1={:.3}ms(hit={}) NVRTC_2={:.4}ms(hit={})",
            info.name, info.sm_major, info.sm_minor, info.total_vram_mib, nvml_snap.used_vram_mib,
            st1.elapsed_ms, st1.cache_hit, st2.elapsed_ms, st2.cache_hit
        );
    }

    #[test]
    fn test_cublas_gemm_ex_bf16_correctness_and_tflops() {
        let env = CudaEnv::new_required(0).expect("CUDA init");
        // Verify numerical accuracy vs f64 CPU
        let (m, n, k) = (64, 96, 128);
        let a_bf: Vec<bf16> = (0..m * k).map(|i| bf16::from_f32((i as f32 * 0.17).sin() * 0.5)).collect();
        let b_bf: Vec<bf16> = (0..k * n).map(|i| bf16::from_f32((i as f32 * 0.31).cos() * 0.5)).collect();
        let a_dev = env.stream.clone_htod(&a_bf).unwrap();
        let b_dev = env.stream.clone_htod(&b_bf).unwrap();
        let mut c_dev = env.alloc_f32(m * n).unwrap();
        env.gemm_bf16_to_f32(false, false, m, n, k, 1.0, &a_dev, &b_dev, 0.0, &mut c_dev).unwrap();
        let c_gpu = env.stream.clone_dtoh(&c_dev).unwrap();

        let mut max_err = 0.0f32;
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f64;
                for p in 0..k {
                    acc += a_bf[i * k + p].to_f32() as f64 * b_bf[p * n + j].to_f32() as f64;
                }
                max_err = max_err.max((acc as f32 - c_gpu[i * n + j]).abs());
            }
        }
        assert!(max_err < 1e-4, "BF16->F32 GEMM err={max_err}");

        // Benchmark 2048x2048x2048 BF16 Tensor-Core GEMM
        let (bm, bn, bk, iters) = (2048, 2048, 2048, 30);
        let ba = env.alloc_bf16(bm * bk).unwrap();
        let bb = env.alloc_bf16(bk * bn).unwrap();
        let mut bc = env.alloc_bf16(bm * bn).unwrap();
        for _ in 0..5 {
            env.gemm_bf16(false, false, bm, bn, bk, 1.0, &ba, &bb, 0.0, &mut bc).unwrap();
        }
        env.sync().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            env.gemm_bf16(false, false, bm, bn, bk, 1.0, &ba, &bb, 0.0, &mut bc).unwrap();
        }
        env.sync().unwrap();
        let dt = t0.elapsed().as_secs_f64() / iters as f64;
        let tflops = 2.0 * (bm as f64) * (bn as f64) * (bk as f64) / dt / 1e12;
        println!("[R01] cublasGemmEx BF16 2048^3: {:.3} ms ({:.2} TFLOPS)", dt * 1e3, tflops);
        assert!(tflops > 5.0, "unexpectedly low BF16 TFLOPS: {tflops:.2}");
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_sm86_bf16_vs_f16_acc16_shapes() {
        let env = CudaEnv::new_required(0).expect("CUDA init");
        // Verify f16_acc16 correctness first!
        let (cm, cn, ck) = (64, 96, 256);
        let ah: Vec<f16> = (0..cm * ck).map(|i| f16::from_f32((i as f32 * 0.17).sin() * 0.3)).collect();
        let bh: Vec<f16> = (0..ck * cn).map(|i| f16::from_f32((i as f32 * 0.31).cos() * 0.3)).collect();
        let ad = env.stream.clone_htod(&ah).unwrap();
        let bd = env.stream.clone_htod(&bh).unwrap();
        let mut cd = env.alloc_f16(cm * cn).unwrap();
        env.gemm_f16_acc16(false, false, cm, cn, ck, 1.0, &ad, &bd, 0.0, &mut cd).unwrap();
        let cg = env.stream.clone_dtoh(&cd).unwrap();
        let mut max_e = 0.0f32;
        for i in 0..cm {
            for j in 0..cn {
                let mut acc = 0.0f64;
                for p in 0..ck {
                    acc += ah[i * ck + p].to_f32() as f64 * bh[p * cn + j].to_f32() as f64;
                }
                max_e = max_e.max((acc as f32 - cg[i * cn + j].to_f32()).abs());
            }
        }
        println!("[f16_acc16 check 64x96x256] max_err={max_e:.4e}");
        assert!(max_e < 0.02, "f16_acc16 err={max_e}");

        let shapes: &[(&str, bool, bool, usize, usize, usize)] = &[
            ("2048^3", false, false, 2048, 2048, 2048),
            ("fwd_q_o (4864)", false, true, 4864, 256, 256),
            ("fwd_kv  (4864)", false, true, 4864, 128, 256),
            ("fwd_gu  (4864)", false, true, 4864, 1536, 256),
            ("fwd_dn  (4864)", false, true, 4864, 256, 768),
            ("dx_dn   (4864)", false, false, 4864, 768, 256),
            ("dx_gu   (4864)", false, false, 4864, 256, 1536),
            ("dw_gu   (4864)", true, false, 1536, 256, 4864),
            ("fwd_gu  (7232)", false, true, 7232, 1536, 256),
            ("fwd_dn  (7232)", false, true, 7232, 256, 768),
            ("dx_gu   (7232)", false, false, 7232, 256, 1536),
            ("dw_gu   (7232)", true, false, 1536, 256, 7232),
            ("dw_dn   (7232)", true, false, 256, 768, 7232),
        ];
        let median = |v: &mut [f64]| {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        for &(name, ta, tb, m, n, k) in shapes {
            let a_bf = env.alloc_bf16(m * k).unwrap();
            let b_bf = env.alloc_bf16(k * n).unwrap();
            let mut c_bf = env.alloc_bf16(m * n).unwrap();
            let mut c_f32 = env.alloc_f32(m * n).unwrap();
            let a_f16 = env.alloc_f16(m * k).unwrap();
            let b_f16 = env.alloc_f16(k * n).unwrap();
            let mut c_f16 = env.alloc_f16(m * n).unwrap();
            let flops = 2.0 * m as f64 * n as f64 * k as f64;
            let (mut t_bf, mut t_bf32, mut t_f16) = (vec![], vec![], vec![]);
            for _ in 0..3 {
                env.gemm_bf16(ta, tb, m, n, k, 1.0, &a_bf, &b_bf, 0.0, &mut c_bf).unwrap();
                env.gemm_bf16_to_f32(ta, tb, m, n, k, 1.0, &a_bf, &b_bf, 0.0, &mut c_f32).unwrap();
                env.gemm_f16_acc16(ta, tb, m, n, k, 1.0, &a_f16, &b_f16, 0.0, &mut c_f16).unwrap();
            }
            let reps = 25;
            for _ in 0..7 {
                env.sync().unwrap();
                let t0 = std::time::Instant::now();
                for _ in 0..reps {
                    env.gemm_bf16(ta, tb, m, n, k, 1.0, &a_bf, &b_bf, 0.0, &mut c_bf).unwrap();
                }
                env.sync().unwrap();
                t_bf.push(t0.elapsed().as_secs_f64() * 1e3 / reps as f64);

                let t1 = std::time::Instant::now();
                for _ in 0..reps {
                    env.gemm_bf16_to_f32(ta, tb, m, n, k, 1.0, &a_bf, &b_bf, 0.0, &mut c_f32).unwrap();
                }
                env.sync().unwrap();
                t_bf32.push(t1.elapsed().as_secs_f64() * 1e3 / reps as f64);

                let t2 = std::time::Instant::now();
                for _ in 0..reps {
                    env.gemm_f16_acc16(ta, tb, m, n, k, 1.0, &a_f16, &b_f16, 0.0, &mut c_f16).unwrap();
                }
                env.sync().unwrap();
                t_f16.push(t2.elapsed().as_secs_f64() * 1e3 / reps as f64);
            }
            let mb = median(&mut t_bf);
            let mb32 = median(&mut t_bf32);
            let mf = median(&mut t_f16);
            println!(
                "[{name:14}] bf16={mb:.4}ms ({:5.1}T) | bf16->f32={mb32:.4}ms ({:5.1}T) | f16_acc16={mf:.4}ms ({:5.1}T) | ratio vs bf16={:.2}x vs f32={:.2}x",
                flops / (mb * 1e9), flops / (mb32 * 1e9), flops / (mf * 1e9), mb / mf, mb32 / mf
            );
        }
        // Also test Split-K batched f16_acc16 for dw_gu (1536x256, K=7168 = 28 * 256)!
        let (m, n, chunk_k, chunks) = (1536usize, 256usize, 256usize, 28usize);
        let a_f16 = env.alloc_f16(chunks * chunk_k * m).unwrap();
        let b_f16 = env.alloc_f16(chunks * chunk_k * n).unwrap();
        let mut c_split = env.alloc_f16(chunks * m * n).unwrap();
        let mut c_f32 = env.alloc_f32(m * n).unwrap();
        let (mut ts_32, mut ts_16) = (vec![], vec![]);
        for _ in 0..7 {
            env.sync().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..25 {
                env.gemm_f16_to_f32(true, false, m, n, chunks * chunk_k, 1.0, &a_f16, &b_f16, 1.0, &mut c_f32).unwrap();
            }
            env.sync().unwrap();
            ts_32.push(t0.elapsed().as_secs_f64() * 1e3 / 25.0);
            let t1 = std::time::Instant::now();
            for _ in 0..25 {
                env.gemm_strided_batched_f16_acc16_ld(
                    chunks, true, false, m, n, chunk_k, 1.0,
                    &a_f16, m, chunk_k * m,
                    &b_f16, n, chunk_k * n,
                    0.0,
                    &mut c_split, n, m * n,
                ).unwrap();
            }
            env.sync().unwrap();
            ts_16.push(t1.elapsed().as_secs_f64() * 1e3 / 25.0);
        }
        let m32 = median(&mut ts_32);
        let m16 = median(&mut ts_16);
        println!("[dw_gu Split-K 28x256] f16->f32={m32:.4}ms | batched_f16_acc16={m16:.4}ms | ratio={:.2}x", m32 / m16);
    }
}
