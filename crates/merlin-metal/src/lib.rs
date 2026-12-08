//! Safe Apple Silicon Metal backend for Merlin.
//!
//! Exposes both:
//! - Single-command-buffer zero-allocation encoding (`CommandBatch` + `ComputeEncoder`)
//!   so `merlin-model` can encode an entire 32-layer decode token in one `MTLCommandBuffer`.
//! - Convenience standalone runners for `~0.1s` differential GPU tests against `merlin-ops::cpu_ref`.

pub mod attention;
pub mod bf12;
pub mod deltanet;
pub mod inkling2;
pub mod mlp_head;
pub mod quant;
pub mod sample;

use std::ffi::c_void;
use std::ptr::NonNull;
use std::time::Instant;

use dispatch2::DispatchData;
use half::bf16;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary, MTLResourceOptions, MTLSize,
};
use thiserror::Error;

const MERLIN_METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/merlin.metallib"));

#[derive(Debug, Error)]
pub enum MetalError {
    #[error("no Metal device available on this machine")]
    NoDevice,
    #[error("failed to create Metal command queue")]
    NoCommandQueue,
    #[error("failed to load embedded metallib: {0}")]
    LibraryLoad(String),
    #[error("Metal function not found in metallib: {0}")]
    MissingFunction(String),
    #[error("failed to build compute pipeline for {name}: {reason}")]
    PipelineBuild { name: String, reason: String },
    #[error("failed to allocate Metal buffer of {0} bytes")]
    BufferAlloc(usize),
    #[error("failed to create command buffer or compute encoder")]
    CommandEncode,
    #[error("Metal command buffer execution failed: {0}")]
    CommandFailed(String),
    #[error("dimension mismatch: {0}")]
    Shape(String),
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub name: String,
    pub has_unified_memory: bool,
    pub recommended_max_working_set_bytes: u64,
    pub max_buffer_length: u64,
    pub max_threads_per_threadgroup: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct GpuTiming {
    pub gpu_ms: f64,
    pub wall_ms: f64,
}

#[derive(Debug, Clone)]
pub struct BandwidthResult {
    pub bytes_moved: usize,
    pub median_gpu_ms: f64,
    pub median_gb_s: f64,
    pub samples_gb_s: Vec<f64>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RmsNormParams {
    pub cols: u32,
    pub eps: f32,
    pub add_one: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GemvParams {
    pub rows: u32,
    pub cols: u32,
    pub aligned_vec4: u32,
}

/// Compiled Metal compute pipeline state.
pub struct ComputePipeline {
    raw: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

// SAFETY: `MTLComputePipelineState` is immutable after creation and thread-safe in Metal.
unsafe impl Send for ComputePipeline {}
unsafe impl Sync for ComputePipeline {}

impl ComputePipeline {
    pub fn max_threads_per_threadgroup(&self) -> usize {
        self.raw.maxTotalThreadsPerThreadgroup()
    }

    pub fn thread_execution_width(&self) -> usize {
        self.raw.threadExecutionWidth()
    }
}

/// Owned Metal buffer (`StorageModeShared` or `StorageModePrivate`).
pub struct MetalBuffer {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    len_bytes: usize,
    is_shared: bool,
    is_writable: bool,
}

// SAFETY: `MTLBuffer` handles are safe to transfer across threads when exclusively owned;
// callers ensure no GPU command buffer is actively using the buffer during mutation or drop.
unsafe impl Send for MetalBuffer {}

impl MetalBuffer {
    pub fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    pub fn is_empty(&self) -> bool {
        self.len_bytes == 0
    }

    pub fn is_shared(&self) -> bool {
        self.is_shared
    }

    pub fn as_slice<T: Copy>(&self) -> &[T] {
        assert!(
            self.is_shared,
            "cannot read CPU slice of StorageModePrivate buffer"
        );
        assert_eq!(self.len_bytes % std::mem::size_of::<T>(), 0);
        let count = self.len_bytes / std::mem::size_of::<T>();
        if count == 0 {
            return &[];
        }
        let ptr = self.raw.contents().as_ptr().cast::<T>();
        // SAFETY: StorageModeShared buffer is host-accessible and sized for `count` elements.
        unsafe { std::slice::from_raw_parts(ptr, count) }
    }

    pub fn as_mut_slice<T: Copy>(&mut self) -> &mut [T] {
        assert!(
            self.is_shared && self.is_writable,
            "cannot write CPU slice of StorageModePrivate or read-only NoCopy buffer"
        );
        assert_eq!(self.len_bytes % std::mem::size_of::<T>(), 0);
        let count = self.len_bytes / std::mem::size_of::<T>();
        if count == 0 {
            return &mut [];
        }
        let ptr = self.raw.contents().as_ptr().cast::<T>();
        // SAFETY: Exclusive mutable borrow guarantees no concurrent host alias; caller ensures GPU idle.
        unsafe { std::slice::from_raw_parts_mut(ptr, count) }
    }
}

/// A single Metal command buffer supporting multi-dispatch encoding before commit.
pub struct CommandBatch {
    cmd: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
}

impl CommandBatch {
    /// Start a serial compute command encoder. Consecutive dispatches inside a serial
    /// encoder automatically enforce buffer read-after-write ordering in Metal.
    pub fn compute_encoder(&self) -> Result<ComputeEncoder, MetalError> {
        let enc = self
            .cmd
            .computeCommandEncoder()
            .ok_or(MetalError::CommandEncode)?;
        Ok(ComputeEncoder { enc })
    }

    /// Encode a GPU blit copy between two Metal buffers (supports Private <-> Shared).
    pub fn blit_copy(
        &self,
        src: &MetalBuffer,
        src_offset: usize,
        dst: &MetalBuffer,
        dst_offset: usize,
        len_bytes: usize,
    ) -> Result<(), MetalError> {
        if len_bytes == 0 {
            return Ok(());
        }
        let blit = self
            .cmd
            .blitCommandEncoder()
            .ok_or(MetalError::CommandEncode)?;
        unsafe {
            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                src.raw.as_ref(),
                src_offset,
                dst.raw.as_ref(),
                dst_offset,
                len_bytes,
            );
        }
        blit.endEncoding();
        Ok(())
    }

    /// Fill a byte range of a Metal buffer (Shared or Private) with a constant byte.
    pub fn blit_fill(
        &self,
        dst: &MetalBuffer,
        offset: usize,
        len_bytes: usize,
        value: u8,
    ) -> Result<(), MetalError> {
        if len_bytes == 0 {
            return Ok(());
        }
        let blit = self
            .cmd
            .blitCommandEncoder()
            .ok_or(MetalError::CommandEncode)?;
        let range = objc2_foundation::NSRange::new(offset, len_bytes);
        blit.fillBuffer_range_value(dst.raw.as_ref(), range, value);
        blit.endEncoding();
        Ok(())
    }

    /// Commit the command buffer, block until GPU completion, and return GPU/wall timestamps.
    pub fn commit_and_wait(self) -> Result<GpuTiming, MetalError> {
        commit_and_time(&self.cmd)
    }
}

/// Active serial compute command encoder inside a `CommandBatch`.
pub struct ComputeEncoder {
    enc: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
}

impl ComputeEncoder {
    #[inline]
    pub fn set_pipeline(&self, pso: &ComputePipeline) {
        self.enc.setComputePipelineState(&pso.raw);
    }

    #[inline]
    pub fn set_buffer(&self, index: usize, buf: &MetalBuffer, offset: usize) {
        unsafe {
            self.enc
                .setBuffer_offset_atIndex(Some(buf.raw.as_ref()), offset, index);
        }
    }

    #[inline]
    pub fn set_bytes<T>(&self, index: usize, value: &T) {
        unsafe {
            set_bytes(&self.enc, value, index);
        }
    }

    #[inline]
    pub fn set_threadgroup_memory(&self, index: usize, len_bytes: usize) {
        unsafe {
            self.enc
                .setThreadgroupMemoryLength_atIndex(len_bytes, index);
        }
    }

    #[inline]
    pub fn dispatch_threadgroups(&self, groups: (usize, usize, usize), tg: (usize, usize, usize)) {
        self.enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: groups.0,
                height: groups.1,
                depth: groups.2,
            },
            MTLSize {
                width: tg.0,
                height: tg.1,
                depth: tg.2,
            },
        );
    }

    #[inline]
    pub fn dispatch_threads(&self, grid: (usize, usize, usize), tg: (usize, usize, usize)) {
        self.enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: grid.0,
                height: grid.1,
                depth: grid.2,
            },
            MTLSize {
                width: tg.0,
                height: tg.1,
                depth: tg.2,
            },
        );
    }

    #[inline]
    pub fn end(self) {
        self.enc.endEncoding();
    }
}

pub struct MetalContext {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    copy_pso: ComputePipeline,
    rmsnorm_pso: ComputePipeline,
    gemv_bf16_pso: ComputePipeline,
}

// SAFETY: Apple Metal's `MTLDevice`, `MTLCommandQueue`, `MTLLibrary`, and compiled
// `MTLComputePipelineState` are thread-safe for concurrent resource and command-buffer creation.
unsafe impl Send for MetalContext {}
unsafe impl Sync for MetalContext {}

impl MetalContext {
    pub fn new() -> Result<Self, MetalError> {
        let device = MTLCreateSystemDefaultDevice().ok_or(MetalError::NoDevice)?;
        let queue = device.newCommandQueue().ok_or(MetalError::NoCommandQueue)?;

        let data = DispatchData::from_bytes(MERLIN_METALLIB);
        let library = device
            .newLibraryWithData_error(&data)
            .map_err(|e| MetalError::LibraryLoad(e.localizedDescription().to_string()))?;

        let copy_pso = build_pipeline(&device, &library, "copy_bandwidth_f4")?;
        let rmsnorm_pso = build_pipeline(&device, &library, "rmsnorm_f32")?;
        let gemv_bf16_pso = build_pipeline(&device, &library, "gemv_bf16")?;

        Ok(Self {
            device,
            queue,
            library,
            copy_pso,
            rmsnorm_pso,
            gemv_bf16_pso,
        })
    }

    /// Compile a pipeline for any kernel function linked into `merlin.metallib`.
    pub fn build_pipeline(&self, name: &str) -> Result<ComputePipeline, MetalError> {
        build_pipeline(&self.device, &self.library, name)
    }

    /// Begin a new single-command-buffer batch for multi-kernel encoding.
    pub fn begin_batch(&self) -> Result<CommandBatch, MetalError> {
        let cmd = self
            .queue
            .commandBuffer()
            .ok_or(MetalError::CommandEncode)?;
        Ok(CommandBatch { cmd })
    }

    pub fn device_info(&self) -> DeviceInfo {
        DeviceInfo {
            name: self.device.name().to_string(),
            has_unified_memory: self.device.hasUnifiedMemory(),
            recommended_max_working_set_bytes: self.device.recommendedMaxWorkingSetSize(),
            max_buffer_length: self.device.maxBufferLength() as u64,
            max_threads_per_threadgroup: self.device.maxThreadsPerThreadgroup().width,
        }
    }

    pub fn alloc_shared(&self, len_bytes: usize) -> Result<MetalBuffer, MetalError> {
        let alloc_len = len_bytes.max(16);
        let raw = self
            .device
            .newBufferWithLength_options(alloc_len, MTLResourceOptions::StorageModeShared)
            .ok_or(MetalError::BufferAlloc(alloc_len))?;
        Ok(MetalBuffer {
            raw,
            len_bytes,
            is_shared: true,
            is_writable: true,
        })
    }

    /// Allocate a `StorageModeShared` buffer with `HazardTrackingModeUntracked`.
    /// Intended for immutable weight slabs populated on CPU before GPU reads begin.
    pub fn alloc_shared_untracked(&self, len_bytes: usize) -> Result<MetalBuffer, MetalError> {
        let alloc_len = len_bytes.max(16);
        let opts =
            MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked;
        let raw = self
            .device
            .newBufferWithLength_options(alloc_len, opts)
            .ok_or(MetalError::BufferAlloc(alloc_len))?;
        Ok(MetalBuffer {
            raw,
            len_bytes,
            is_shared: true,
            is_writable: true,
        })
    }

    pub fn alloc_private(&self, len_bytes: usize) -> Result<MetalBuffer, MetalError> {
        let alloc_len = len_bytes.max(16);
        let raw = self
            .device
            .newBufferWithLength_options(alloc_len, MTLResourceOptions::StorageModePrivate)
            .ok_or(MetalError::BufferAlloc(alloc_len))?;
        Ok(MetalBuffer {
            raw,
            len_bytes,
            is_shared: false,
            is_writable: false,
        })
    }

    /// Allocate a `StorageModePrivate` buffer with `HazardTrackingModeUntracked`.
    /// Intended for immutable weight slabs blitted once with `commit_and_wait` at load time.
    pub fn alloc_private_untracked(&self, len_bytes: usize) -> Result<MetalBuffer, MetalError> {
        let alloc_len = len_bytes.max(16);
        let opts = MTLResourceOptions::StorageModePrivate
            | MTLResourceOptions::HazardTrackingModeUntracked;
        let raw = self
            .device
            .newBufferWithLength_options(alloc_len, opts)
            .ok_or(MetalError::BufferAlloc(alloc_len))?;
        Ok(MetalBuffer {
            raw,
            len_bytes,
            is_shared: false,
            is_writable: false,
        })
    }

    /// Zero-copy wrap a page-aligned read-only host allocation (e.g., `mmap`ped safetensors)
    /// into a `StorageModeShared` Metal buffer.
    ///
    /// # Safety
    /// Caller must ensure `ptr` remains valid and immutable/live for the entire lifetime
    /// of the returned `MetalBuffer`, and that `ptr` and `page_aligned_len` are aligned
    /// to the system page size (`16384` bytes on Apple Silicon).
    pub unsafe fn buffer_from_page_aligned_nocopy(
        &self,
        ptr: NonNull<c_void>,
        page_aligned_len: usize,
        logical_len: usize,
    ) -> Result<MetalBuffer, MetalError> {
        const PAGE_SIZE: usize = 16384;
        if !(ptr.as_ptr() as usize).is_multiple_of(PAGE_SIZE)
            || page_aligned_len == 0
            || !page_aligned_len.is_multiple_of(PAGE_SIZE)
            || logical_len > page_aligned_len
        {
            return Err(MetalError::Shape(format!(
                "NoCopy buffer requires 16KiB alignment and logical_len <= page_aligned_len (ptr={:p}, aligned_len={}, logical_len={})",
                ptr.as_ptr(),
                page_aligned_len,
                logical_len
            )));
        }
        let raw = unsafe {
            self.device
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    ptr,
                    page_aligned_len,
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
        }
        .ok_or(MetalError::BufferAlloc(page_aligned_len))?;
        Ok(MetalBuffer {
            raw,
            len_bytes: logical_len,
            is_shared: true,
            is_writable: false,
        })
    }

    pub fn buffer_from_slice<T: Copy>(&self, data: &[T]) -> Result<MetalBuffer, MetalError> {
        let len_bytes = std::mem::size_of_val(data);
        let mut buf = self.alloc_shared(len_bytes)?;
        if !data.is_empty() {
            buf.as_mut_slice::<T>().copy_from_slice(data);
        }
        Ok(buf)
    }

    pub fn buffer_from_bytes(&self, data: &[u8]) -> Result<MetalBuffer, MetalError> {
        let mut buf = self.alloc_shared(data.len())?;
        if !data.is_empty() {
            buf.as_mut_slice::<u8>().copy_from_slice(data);
        }
        Ok(buf)
    }

    /// Upload host slice into a GPU-resident `StorageModePrivate` buffer via blit copy.
    pub fn upload_private<T: Copy>(&self, data: &[T]) -> Result<MetalBuffer, MetalError> {
        let staging = self.buffer_from_slice(data)?;
        let private = self.alloc_private(staging.len_bytes())?;
        if !data.is_empty() {
            let batch = self.begin_batch()?;
            batch.blit_copy(&staging, 0, &private, 0, staging.len_bytes())?;
            batch.commit_and_wait()?;
        }
        Ok(private)
    }

    /// Encode `rmsnorm_f32` into an active compute encoder (zero allocation, no commit).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_rmsnorm_f32(
        &self,
        enc: &ComputeEncoder,
        x: &MetalBuffer,
        x_offset: usize,
        w: &MetalBuffer,
        w_offset: usize,
        out: &MetalBuffer,
        out_offset: usize,
        rows: usize,
        cols: usize,
        eps: f32,
        add_one: bool,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        let params = RmsNormParams {
            cols: cols as u32,
            eps,
            add_one: u32::from(add_one),
        };
        enc.set_pipeline(&self.rmsnorm_pso);
        enc.set_buffer(0, x, x_offset);
        enc.set_buffer(1, w, w_offset);
        enc.set_buffer(2, out, out_offset);
        enc.set_bytes(3, &params);
        enc.dispatch_threadgroups((rows, 1, 1), (256, 1, 1));
    }

    /// Encode `gemv_bf16` into an active compute encoder (zero allocation, no commit).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gemv_bf16(
        &self,
        enc: &ComputeEncoder,
        w: &MetalBuffer,
        w_offset: usize,
        x: &MetalBuffer,
        x_offset: usize,
        y: &MetalBuffer,
        y_offset: usize,
        rows: usize,
        cols: usize,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        let aligned_vec4 = u32::from(
            w_offset.is_multiple_of(8) && x_offset.is_multiple_of(16) && cols.is_multiple_of(4),
        );
        let params = GemvParams {
            rows: rows as u32,
            cols: cols as u32,
            aligned_vec4,
        };
        enc.set_pipeline(&self.gemv_bf16_pso);
        enc.set_buffer(0, w, w_offset);
        enc.set_buffer(1, x, x_offset);
        enc.set_buffer(2, y, y_offset);
        enc.set_bytes(3, &params);
        enc.dispatch_threadgroups((rows.div_ceil(4), 1, 1), (128, 1, 1));
    }

    /// Measure native Apple Silicon GPU copy bandwidth (`read + write = 2 * bytes`).
    pub fn bench_copy_bandwidth(
        &self,
        bytes: usize,
        iters: usize,
    ) -> Result<BandwidthResult, MetalError> {
        if bytes < 16 || !bytes.is_multiple_of(16) {
            return Err(MetalError::Shape(
                "copy bytes must be a non-zero multiple of 16".into(),
            ));
        }
        let count_f4 = (bytes / 16) as u32;
        let mut src = self.alloc_shared(bytes)?;
        let dst = self.alloc_shared(bytes)?;
        // High-entropy fill prevents Apple Silicon hardware DRAM lossless compression
        // from artificially inflating reported copy bandwidth above physical DRAM BW.
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        for chunk in src.as_mut_slice::<u64>().iter_mut() {
            rng = splitmix64(rng);
            *chunk = rng;
        }

        // Warmup run to bring pages resident.
        let _ = self.dispatch_copy(&src, &dst, count_f4)?;

        let bytes_moved = bytes * 2;
        let mut gpu_ms_samples = Vec::with_capacity(iters.max(1));
        let mut gb_s_samples = Vec::with_capacity(iters.max(1));
        for _ in 0..iters.max(1) {
            let t = self.dispatch_copy(&src, &dst, count_f4)?;
            let ms = if t.gpu_ms > 0.0 { t.gpu_ms } else { t.wall_ms };
            gpu_ms_samples.push(ms);
            gb_s_samples.push((bytes_moved as f64) / (ms * 1e6));
        }

        let median_gpu_ms = median(&gpu_ms_samples);
        let median_gb_s = median(&gb_s_samples);
        Ok(BandwidthResult {
            bytes_moved,
            median_gpu_ms,
            median_gb_s,
            samples_gb_s: gb_s_samples,
        })
    }

    fn dispatch_copy(
        &self,
        src: &MetalBuffer,
        dst: &MetalBuffer,
        count_f4: u32,
    ) -> Result<GpuTiming, MetalError> {
        let batch = self.begin_batch()?;
        let enc = batch.compute_encoder()?;
        enc.set_pipeline(&self.copy_pso);
        enc.set_buffer(0, src, 0);
        enc.set_buffer(1, dst, 0);
        enc.set_bytes(2, &count_f4);
        enc.dispatch_threads((count_f4 as usize, 1, 1), (256, 1, 1));
        enc.end();
        batch.commit_and_wait()
    }

    /// Execute RMSNorm on GPU: `out[r, c] = x[r, c] / rms * (w[c] + (1 if add_one else 0))`.
    pub fn rmsnorm_f32(
        &self,
        x: &[f32],
        w: &[f32],
        rows: usize,
        cols: usize,
        eps: f32,
        add_one: bool,
    ) -> Result<(Vec<f32>, GpuTiming), MetalError> {
        if x.len() != rows * cols || w.len() != cols || rows == 0 || cols == 0 {
            return Err(MetalError::Shape(format!(
                "rmsnorm shape mismatch: x={}, w={}, rows={}, cols={}",
                x.len(),
                w.len(),
                rows,
                cols
            )));
        }

        let x_buf = self.buffer_from_slice(x)?;
        let w_buf = self.buffer_from_slice(w)?;
        let out_buf = self.alloc_shared(std::mem::size_of_val(x))?;

        let batch = self.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_rmsnorm_f32(
            &enc, &x_buf, 0, &w_buf, 0, &out_buf, 0, rows, cols, eps, add_one,
        );
        enc.end();

        let timing = batch.commit_and_wait()?;
        Ok((out_buf.as_slice::<f32>().to_vec(), timing))
    }

    /// Execute BF16 matrix-vector multiply `y = W @ x` on GPU.
    pub fn gemv_bf16(
        &self,
        w_bf16: &[bf16],
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<(Vec<f32>, GpuTiming), MetalError> {
        if w_bf16.len() != rows * cols || x.len() != cols || rows == 0 || cols == 0 {
            return Err(MetalError::Shape(format!(
                "gemv_bf16 shape mismatch: w={}, x={}, rows={}, cols={}",
                w_bf16.len(),
                x.len(),
                rows,
                cols
            )));
        }

        let w_buf = self.buffer_from_slice(w_bf16)?;
        let x_buf = self.buffer_from_slice(x)?;
        let y_buf = self.alloc_shared(rows * std::mem::size_of::<f32>())?;
        let batch = self.begin_batch()?;
        let enc = batch.compute_encoder()?;
        self.encode_gemv_bf16(&enc, &w_buf, 0, &x_buf, 0, &y_buf, 0, rows, cols);
        enc.end();
        let timing = batch.commit_and_wait()?;
        Ok((y_buf.as_slice::<f32>().to_vec(), timing))
    }

    /// Benchmark BF16 GEMV bandwidth on realistic LLM projection dimensions (e.g., 12288 x 4096).
    pub fn bench_gemv_bf16(
        &self,
        rows: usize,
        cols: usize,
        iters: usize,
    ) -> Result<BandwidthResult, MetalError> {
        let mut w_buf = self.alloc_shared(rows * cols * std::mem::size_of::<bf16>())?;
        let mut x_buf = self.alloc_shared(cols * std::mem::size_of::<f32>())?;
        let y_buf = self.alloc_shared(rows * std::mem::size_of::<f32>())?;

        // High-entropy non-NaN BF16 weights (varying signs, exponents in ~[2^-8, 2^0],
        // and mantissas) defeat Apple Silicon hardware DRAM compression for honest GB/s.
        let mut rng = 0xD1B5_4A32_D192_ED03u64;
        for chunk in w_buf.as_mut_slice::<u64>().iter_mut() {
            rng = splitmix64(rng);
            // Mask exponent bits of each 16-bit lane into [0x3B..0x3E] (~0.06..0.5, never Inf/NaN).
            let mut packed = 0u64;
            for lane in 0..4 {
                let bits = ((rng >> (lane * 16)) as u16) & 0x807F; // random sign + 7 mantissa bits
                let exp = 0x3B80u16.wrapping_add((((rng >> (lane * 16 + 7)) as u16) & 0x07) << 7);
                packed |= ((bits | exp) as u64) << (lane * 16);
            }
            *chunk = packed;
        }
        for (i, v) in x_buf.as_mut_slice::<f32>().iter_mut().enumerate() {
            *v = ((i % 17) as f32 - 8.0) * 0.01;
        }

        let run_once = || -> Result<GpuTiming, MetalError> {
            let batch = self.begin_batch()?;
            let enc = batch.compute_encoder()?;
            self.encode_gemv_bf16(&enc, &w_buf, 0, &x_buf, 0, &y_buf, 0, rows, cols);
            enc.end();
            batch.commit_and_wait()
        };

        // Warmup.
        let _ = run_once()?;

        let bytes_moved = rows * cols * 2 + cols * 4 + rows * 4;
        let mut gpu_ms_samples = Vec::with_capacity(iters.max(1));
        let mut gb_s_samples = Vec::with_capacity(iters.max(1));
        for _ in 0..iters.max(1) {
            let t = run_once()?;
            let ms = if t.gpu_ms > 0.0 { t.gpu_ms } else { t.wall_ms };
            gpu_ms_samples.push(ms);
            gb_s_samples.push((bytes_moved as f64) / (ms * 1e6));
        }

        Ok(BandwidthResult {
            bytes_moved,
            median_gpu_ms: median(&gpu_ms_samples),
            median_gb_s: median(&gb_s_samples),
            samples_gb_s: gb_s_samples,
        })
    }
}

fn build_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    name: &str,
) -> Result<ComputePipeline, MetalError> {
    let ns_name = NSString::from_str(name);
    let func = library
        .newFunctionWithName(&ns_name)
        .ok_or_else(|| MetalError::MissingFunction(name.to_string()))?;
    let raw = device
        .newComputePipelineStateWithFunction_error(&func)
        .map_err(|e| MetalError::PipelineBuild {
            name: name.to_string(),
            reason: e.localizedDescription().to_string(),
        })?;
    Ok(ComputePipeline { raw })
}

unsafe fn set_bytes<T>(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    value: &T,
    index: usize,
) {
    let ptr = NonNull::from(value).cast::<c_void>();
    unsafe {
        enc.setBytes_length_atIndex(ptr, std::mem::size_of::<T>(), index);
    }
}

fn commit_and_time(cmd: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<GpuTiming, MetalError> {
    let t0 = Instant::now();
    cmd.commit();
    cmd.waitUntilCompleted();
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    let status = cmd.status();
    if status != MTLCommandBufferStatus::Completed {
        let detail = cmd
            .error()
            .map(|e| e.localizedDescription().to_string())
            .unwrap_or_else(|| format!("status={status:?}"));
        return Err(MetalError::CommandFailed(detail));
    }
    let start = cmd.GPUStartTime();
    let end = cmd.GPUEndTime();
    let gpu_ms = if end > start {
        (end - start) * 1e3
    } else {
        0.0
    };
    Ok(GpuTiming { gpu_ms, wall_ms })
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RusageInfoV4 {
    ri_uuid: [u8; 16],
    ri_user_time: u64,
    ri_system_time: u64,
    ri_pkg_idle_wkups: u64,
    ri_interrupt_wkups: u64,
    ri_pageins: u64,
    ri_wired_size: u64,
    ri_resident_size: u64,
    ri_phys_footprint: u64,
    ri_proc_start_abstime: u64,
    ri_proc_exit_abstime: u64,
    ri_child_user_time: u64,
    ri_child_system_time: u64,
    ri_child_pkg_idle_wkups: u64,
    ri_child_interrupt_wkups: u64,
    ri_child_pageins: u64,
    ri_child_elapsed_abstime: u64,
    ri_diskio_bytesread: u64,
    ri_diskio_byteswritten: u64,
    ri_cpu_time_qos_default: u64,
    ri_cpu_time_qos_maintenance: u64,
    ri_cpu_time_qos_background: u64,
    ri_cpu_time_qos_utility: u64,
    ri_cpu_time_qos_legacy: u64,
    ri_cpu_time_qos_user_initiated: u64,
    ri_cpu_time_qos_user_interactive: u64,
    ri_billed_system_time: u64,
    ri_serviced_system_time: u64,
    ri_logical_writes: u64,
    ri_lifetime_max_phys_footprint: u64,
    ri_instructions: u64,
    ri_cycles: u64,
    ri_billed_energy: u64,
    ri_serviced_energy: u64,
    ri_interval_max_phys_footprint: u64,
    ri_runnable_time: u64,
}

fn read_rusage_v4() -> Option<RusageInfoV4> {
    #[link(name = "proc")]
    unsafe extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut RusageInfoV4) -> i32;
    }
    const RUSAGE_INFO_V4: i32 = 4;
    let mut info = std::mem::MaybeUninit::<RusageInfoV4>::zeroed();
    let pid = std::process::id() as i32;
    // SAFETY: `info` matches macOS `struct rusage_info_v4` (`296` bytes).
    let rc = unsafe { proc_pid_rusage(pid, RUSAGE_INFO_V4, info.as_mut_ptr()) };
    if rc == 0 {
        Some(unsafe { info.assume_init() })
    } else {
        None
    }
}

/// Native macOS current `phys_footprint` (includes Metal wired allocations) via `proc_pid_rusage`.
pub fn current_phys_footprint_bytes() -> Option<u64> {
    read_rusage_v4()
        .map(|i| i.ri_phys_footprint)
        .filter(|&b| b > 0)
}

/// Native macOS lifetime peak `phys_footprint` (`ri_lifetime_max_phys_footprint`).
pub fn peak_phys_footprint_bytes() -> Option<u64> {
    read_rusage_v4()
        .map(|i| i.ri_lifetime_max_phys_footprint)
        .filter(|&b| b > 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use merlin_ops::cpu_ref;

    #[test]
    fn rmsnorm_standard_and_qwen35_zero_centered_match_cpu_ref() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let rows = 3;
        let cols = 517; // intentionally non-power-of-two
        let x: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32 * 0.37).sin()) * 2.5)
            .collect();
        let w: Vec<f32> = (0..cols)
            .map(|i| ((i as f32 * 0.13).cos()) * 0.25)
            .collect();

        for add_one in [false, true] {
            let (gpu, _) = ctx
                .rmsnorm_f32(&x, &w, rows, cols, 1e-6, add_one)
                .expect("rmsnorm failed");
            let mut cpu = vec![0.0f32; x.len()];
            cpu_ref::rmsnorm(&x, &w, rows, cols, 1e-6, add_one, &mut cpu).unwrap();
            let max_err = gpu
                .iter()
                .zip(cpu.iter())
                .map(|(&g, &c)| (g - c).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-5,
                "rmsnorm add_one={add_one} max_err={max_err}"
            );
        }
    }

    #[test]
    fn gemv_bf16_matches_cpu_ref_including_tail_cols() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        for (rows, cols) in [(13, 131), (256, 4096)] {
            let w: Vec<bf16> = (0..rows * cols)
                .map(|i| bf16::from_f32((((i * 31) % 97) as f32 - 48.0) * 0.015))
                .collect();
            let x: Vec<f32> = (0..cols)
                .map(|i| (((i * 17) % 53) as f32 - 26.0) * 0.03)
                .collect();

            let (gpu, _) = ctx.gemv_bf16(&w, &x, rows, cols).expect("gemv_bf16 failed");
            let mut cpu = vec![0.0f32; rows];
            cpu_ref::linear_bf16(&x, &w, 1, rows, cols, &mut cpu).unwrap();
            let max_err = gpu
                .iter()
                .zip(cpu.iter())
                .map(|(&g, &c)| (g - c).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-3,
                "gemv_bf16 ({rows}x{cols}) max_err={max_err}"
            );
        }
    }

    #[test]
    fn copy_bandwidth_runs_and_reports_positive_throughput() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let res = ctx
            .bench_copy_bandwidth(16 * 1024 * 1024, 3)
            .expect("copy bench failed");
        assert!(
            res.median_gb_s > 10.0,
            "unexpectedly low BW: {}",
            res.median_gb_s
        );
    }

    #[test]
    fn single_command_buffer_chains_rmsnorm_and_gemv_with_private_weight() {
        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");
        let rows = 16;
        let cols = 64;
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.11).sin()).collect();
        let norm_w: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.07).cos() * 0.2).collect();
        let proj_w: Vec<bf16> = (0..rows * cols)
            .map(|i| bf16::from_f32(((i % 19) as f32 - 9.0) * 0.05))
            .collect();

        let x_buf = ctx.buffer_from_slice(&x).unwrap();
        let norm_w_buf = ctx.upload_private(&norm_w).unwrap();
        let proj_w_buf = ctx.upload_private(&proj_w).unwrap();
        let mid_buf = ctx.alloc_private(cols * 4).unwrap();
        let out_buf = ctx.alloc_shared(rows * 4).unwrap();

        let batch = ctx.begin_batch().unwrap();
        let enc = batch.compute_encoder().unwrap();
        ctx.encode_rmsnorm_f32(
            &enc,
            &x_buf,
            0,
            &norm_w_buf,
            0,
            &mid_buf,
            0,
            1,
            cols,
            1e-6,
            true,
        );
        ctx.encode_gemv_bf16(&enc, &proj_w_buf, 0, &mid_buf, 0, &out_buf, 0, rows, cols);
        enc.end();
        batch.commit_and_wait().unwrap();

        let mut cpu_mid = vec![0.0f32; cols];
        let mut cpu_out = vec![0.0f32; rows];
        cpu_ref::rmsnorm(&x, &norm_w, 1, cols, 1e-6, true, &mut cpu_mid).unwrap();
        cpu_ref::linear_bf16(&cpu_mid, &proj_w, 1, rows, cols, &mut cpu_out).unwrap();

        let max_err = out_buf
            .as_slice::<f32>()
            .iter()
            .zip(cpu_out.iter())
            .map(|(&g, &c)| (g - c).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "chained rmsnorm+gemv max_err={max_err}");
    }
}
