//! Tensor backend wrapper (Candle CPU + optional CUDA) and memory-mapped Safetensors loader.

use candle_core::{DType, Device, Tensor};
use memmap2::Mmap;
use safetensors::{Dtype as StDtype, SafeTensors};
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use vedh_core::{Result, VedhError};

/// Wrapper around Candle compute device (pure-Rust CPU by default).
#[derive(Debug, Clone)]
pub struct BackendDevice {
    inner: Device,
}

impl BackendDevice {
    pub fn cpu() -> Self {
        Self { inner: Device::Cpu }
    }

    pub fn inner(&self) -> &Device {
        &self.inner
    }

    pub fn name(&self) -> &'static str {
        match self.inner {
            Device::Cpu => "cpu (candle pure-rust)",
            Device::Cuda(_) => "cuda",
            Device::Metal(_) => "metal",
        }
    }
}

/// Zero-copy memory-mapped `.safetensors` archive.
pub struct MmapSafetensors {
    mmap: Mmap,
}

impl MmapSafetensors {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: Read-only mmap of an immutable model weight file.
        let mmap = unsafe { Mmap::map(&file)? };
        // Validate header immediately upon open
        SafeTensors::deserialize(&mmap)
            .map_err(|e| VedhError::Tensor(format!("Invalid safetensors header: {e}")))?;
        Ok(Self { mmap })
    }

    pub fn byte_len(&self) -> usize {
        self.mmap.len()
    }

    pub fn tensor_names(&self) -> Result<Vec<String>> {
        let st = SafeTensors::deserialize(&self.mmap)
            .map_err(|e| VedhError::Tensor(format!("Safetensors deserialize failed: {e}")))?;
        Ok(st.names().into_iter().map(ToString::to_string).collect())
    }

    /// Read tensor as a contiguous F32 Vec (converting F16/BF16 if needed).
    pub fn read_f32_vec(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let st = SafeTensors::deserialize(&self.mmap)
            .map_err(|e| VedhError::Tensor(format!("Safetensors deserialize failed: {e}")))?;
        let view = st
            .tensor(name)
            .map_err(|e| VedhError::Tensor(format!("Missing tensor '{name}': {e}")))?;
        let shape = view.shape().to_vec();
        let bytes = view.data();
        let vals = match view.dtype() {
            StDtype::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            StDtype::F16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
                .collect(),
            other => {
                return Err(VedhError::Tensor(format!(
                    "Unsupported dtype {other:?} for tensor '{name}'"
                )))
            }
        };
        Ok((shape, vals))
    }

    /// Load a tensor into Candle on `device`.
    pub fn load_candle_tensor(&self, name: &str, device: &BackendDevice) -> Result<Tensor> {
        let (shape, vals) = self.read_f32_vec(name)?;
        Tensor::from_vec(vals, shape.as_slice(), device.inner())
            .map_err(|e| VedhError::Tensor(format!("Candle tensor load error for '{name}': {e}")))
    }

    /// Read raw Safetensors metadata key-value pairs if present.
    pub fn metadata(&self) -> Result<HashMap<String, String>> {
        let (_, header) = SafeTensors::read_metadata(&self.mmap)
            .map_err(|e| VedhError::Tensor(format!("Safetensors metadata error: {e}")))?;
        Ok(header.metadata().clone().unwrap_or_default())
    }
}

/// Convert IEEE-754 half-precision float bits to f32 without external dependencies.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16 -> normalize
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        let norm_mant = (m & 0x03FF) << 13;
        return f32::from_bits(sign | (e << 23) | norm_mant);
    }
    if exp == 31 {
        let f_mant = mant << 13;
        return f32::from_bits(sign | 0x7F80_0000 | f_mant);
    }
    let f_exp = (exp + (127 - 15)) << 23;
    let f_mant = mant << 13;
    f32::from_bits(sign | f_exp | f_mant)
}

/// Convert a Candle F32 tensor back to a flat Vec<f32>.
pub fn tensor_to_f32_vec(t: &Tensor) -> Result<Vec<f32>> {
    t.to_dtype(DType::F32)
        .and_then(|x| x.flatten_all())
        .and_then(|x| x.to_vec1::<f32>())
        .map_err(|e| VedhError::Tensor(format!("Candle tensor read error: {e}")))
}
