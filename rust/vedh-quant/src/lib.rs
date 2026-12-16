//! Symmetric per-row INT8 and per-group INT4 weight quantization with mmap archive support.

use memmap2::Mmap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use vedh_core::{Result, VedhError};

const MAGIC_VEDHQ8: &[u8; 8] = b"VEDHQ8\0\0";
const MAGIC_VEDHQ4: &[u8; 8] = b"VEDHQ4\0\0";
pub const INT4_GROUP_SIZE: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantFormat {
    Int8,
    Int4,
}

#[derive(Debug, Clone)]
pub struct QuantizedMatrixI8 {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<i8>,
    pub scales: Vec<f32>,
}

impl QuantizedMatrixI8 {
    pub fn quantize_f32(weights: &[f32], rows: usize, cols: usize) -> Result<Self> {
        if weights.len() != rows * cols {
            return Err(VedhError::Quant(format!(
                "Weight length {} != {}x{}",
                weights.len(),
                rows,
                cols
            )));
        }
        let mut data = vec![0i8; rows * cols];
        let mut scales = vec![1.0f32; rows];

        for r in 0..rows {
            let row = &weights[r * cols..(r + 1) * cols];
            let max_abs = row.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            let inv_scale = 1.0 / scale;
            scales[r] = scale;
            let dst = &mut data[r * cols..(r + 1) * cols];
            for (d, &w) in dst.iter_mut().zip(row.iter()) {
                *d = (w * inv_scale).round().clamp(-127.0, 127.0) as i8;
            }
        }
        Ok(Self {
            rows,
            cols,
            data,
            scales,
        })
    }

    pub fn byte_size(&self) -> usize {
        self.data.len() + self.scales.len() * std::mem::size_of::<f32>()
    }

    /// Allocation-free fused INT8 x F32 matrix-vector product: `out[r] = dot(W_i8[r], x) * scale[r]`.
    pub fn matvec_into(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(out.len(), self.rows);
        let cols = self.cols;

        if self.rows >= 64 {
            out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                let row = &self.data[r * cols..(r + 1) * cols];
                *dst = dot_i8_f32(row, x) * self.scales[r];
            });
        } else {
            for (r, dst) in out.iter_mut().enumerate() {
                let row = &self.data[r * cols..(r + 1) * cols];
                *dst = dot_i8_f32(row, x) * self.scales[r];
            }
        }
    }

    /// Dequantize a single embedding row directly into `out` without expanding the full table.
    pub fn dequantize_row_into(&self, row_idx: usize, out: &mut [f32]) {
        debug_assert!(row_idx < self.rows);
        debug_assert_eq!(out.len(), self.cols);
        let scale = self.scales[row_idx];
        let row = &self.data[row_idx * self.cols..(row_idx + 1) * self.cols];
        for (dst, &q) in out.iter_mut().zip(row.iter()) {
            *dst = (q as f32) * scale;
        }
    }
}

#[inline]
fn dot_i8_f32(row: &[i8], x: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let chunks = row.len() / 4;
    let r4 = &row[..chunks * 4];
    let x4 = &x[..chunks * 4];
    for i in 0..chunks {
        let base = i * 4;
        s0 += (r4[base] as f32) * x4[base];
        s1 += (r4[base + 1] as f32) * x4[base + 1];
        s2 += (r4[base + 2] as f32) * x4[base + 2];
        s3 += (r4[base + 3] as f32) * x4[base + 3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..row.len() {
        sum += (row[i] as f32) * x[i];
    }
    sum
}

#[derive(Debug, Clone)]
pub struct QuantizedMatrixI4 {
    pub rows: usize,
    pub cols: usize,
    pub group_size: usize,
    pub packed_cols: usize,
    pub groups_per_row: usize,
    /// Two signed 4-bit ints [-7..=7] offset by +8 packed as (high << 4) | low.
    pub packed_data: Vec<u8>,
    pub scales: Vec<f32>,
}

impl QuantizedMatrixI4 {
    pub fn quantize_f32(weights: &[f32], rows: usize, cols: usize) -> Result<Self> {
        if weights.len() != rows * cols {
            return Err(VedhError::Quant(format!(
                "Weight length {} != {}x{}",
                weights.len(),
                rows,
                cols
            )));
        }
        let group_size = INT4_GROUP_SIZE;
        let groups_per_row = cols.div_ceil(group_size);
        let packed_cols = cols.div_ceil(2);
        let mut packed_data = vec![0u8; rows * packed_cols];
        let mut scales = vec![1.0f32; rows * groups_per_row];

        for r in 0..rows {
            let row = &weights[r * cols..(r + 1) * cols];
            for g in 0..groups_per_row {
                let c_start = g * group_size;
                let c_end = (c_start + group_size).min(cols);
                let slice = &row[c_start..c_end];
                let max_abs = slice.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
                let scale = if max_abs > 0.0 { max_abs / 7.0 } else { 1.0 };
                scales[r * groups_per_row + g] = scale;
            }
            let dst_row = &mut packed_data[r * packed_cols..(r + 1) * packed_cols];
            for (pair_idx, dst_byte) in dst_row.iter_mut().enumerate().take(packed_cols) {
                let c0 = pair_idx * 2;
                let g0 = c0 / group_size;
                let q0 = ((row[c0] / scales[r * groups_per_row + g0])
                    .round()
                    .clamp(-7.0, 7.0) as i8
                    + 8) as u8;
                let c1 = c0 + 1;
                let q1 = if c1 < cols {
                    let g1 = c1 / group_size;
                    ((row[c1] / scales[r * groups_per_row + g1])
                        .round()
                        .clamp(-7.0, 7.0) as i8
                        + 8) as u8
                } else {
                    8u8
                };
                *dst_byte = (q1 << 4) | (q0 & 0x0F);
            }
        }
        Ok(Self {
            rows,
            cols,
            group_size,
            packed_cols,
            groups_per_row,
            packed_data,
            scales,
        })
    }

    pub fn byte_size(&self) -> usize {
        self.packed_data.len() + self.scales.len() * std::mem::size_of::<f32>()
    }

    pub fn matvec_into(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(out.len(), self.rows);
        let cols = self.cols;
        let pcols = self.packed_cols;
        let gpr = self.groups_per_row;
        let gsz = self.group_size;

        let compute_row = |r: usize| -> f32 {
            let row_bytes = &self.packed_data[r * pcols..(r + 1) * pcols];
            let row_scales = &self.scales[r * gpr..(r + 1) * gpr];
            let mut acc = 0.0f32;
            for (g, &g_scale) in row_scales.iter().enumerate().take(gpr) {
                let c_start = g * gsz;
                let c_end = (c_start + gsz).min(cols);
                let mut g_sum = 0.0f32;
                let mut c = c_start;
                while c + 1 < c_end {
                    let byte = row_bytes[c / 2];
                    let q0 = ((byte & 0x0F) as i8 - 8) as f32;
                    let q1 = (((byte >> 4) & 0x0F) as i8 - 8) as f32;
                    g_sum += q0 * x[c] + q1 * x[c + 1];
                    c += 2;
                }
                if c < c_end {
                    let byte = row_bytes[c / 2];
                    let q0 = ((byte & 0x0F) as i8 - 8) as f32;
                    g_sum += q0 * x[c];
                }
                acc += g_sum * g_scale;
            }
            acc
        };

        if self.rows >= 64 {
            out.par_iter_mut()
                .enumerate()
                .for_each(|(r, dst)| *dst = compute_row(r));
        } else {
            for (r, dst) in out.iter_mut().enumerate() {
                *dst = compute_row(r);
            }
        }
    }

    pub fn dequantize_row_into(&self, row_idx: usize, out: &mut [f32]) {
        debug_assert!(row_idx < self.rows);
        debug_assert_eq!(out.len(), self.cols);
        let row_bytes =
            &self.packed_data[row_idx * self.packed_cols..(row_idx + 1) * self.packed_cols];
        let row_scales =
            &self.scales[row_idx * self.groups_per_row..(row_idx + 1) * self.groups_per_row];
        for (c, dst) in out.iter_mut().enumerate() {
            let byte = row_bytes[c / 2];
            let nib = if (c & 1) == 0 {
                byte & 0x0F
            } else {
                (byte >> 4) & 0x0F
            };
            let q = (nib as i8 - 8) as f32;
            *dst = q * row_scales[c / self.group_size];
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizedTensorEntry {
    pub name: String,
    pub kind: String, // "i8", "i4", or "f32"
    pub shape: Vec<usize>,
    pub data_offset: usize,
    pub data_len: usize,
    pub scale_offset: usize,
    pub scale_len: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizedArchiveHeader {
    pub format: String,
    pub entries: Vec<QuantizedTensorEntry>,
}

/// Write quantized matrices + remaining F32 norms/biases to a mmap-friendly `.vedhq` / `.vedhq4` archive.
pub fn write_quantized_archive(
    path: impl AsRef<Path>,
    format: QuantFormat,
    f32_tensors: &HashMap<String, (Vec<usize>, Vec<f32>)>,
    i8_tensors: &HashMap<String, QuantizedMatrixI8>,
    i4_tensors: &HashMap<String, QuantizedMatrixI4>,
) -> Result<()> {
    let magic = match format {
        QuantFormat::Int8 => MAGIC_VEDHQ8,
        QuantFormat::Int4 => MAGIC_VEDHQ4,
    };

    let mut entries = Vec::new();
    let mut payload: Vec<u8> = Vec::new();

    let mut push_aligned_bytes = |bytes: &[u8]| -> (usize, usize) {
        let pad = (4 - (payload.len() % 4)) % 4;
        payload.resize(payload.len() + pad, 0);
        let offset = payload.len();
        payload.extend_from_slice(bytes);
        (offset, bytes.len())
    };

    let mut names: Vec<String> = f32_tensors
        .keys()
        .chain(i8_tensors.keys())
        .chain(i4_tensors.keys())
        .cloned()
        .collect();
    names.sort();
    names.dedup();

    for name in names {
        if let Some(m) = i8_tensors.get(&name) {
            let data_u8: &[u8] =
                unsafe { std::slice::from_raw_parts(m.data.as_ptr() as *const u8, m.data.len()) };
            let (doff, dlen) = push_aligned_bytes(data_u8);
            let scale_u8: &[u8] = unsafe {
                std::slice::from_raw_parts(
                    m.scales.as_ptr() as *const u8,
                    std::mem::size_of_val(m.scales.as_slice()),
                )
            };
            let (soff, slen) = push_aligned_bytes(scale_u8);
            entries.push(QuantizedTensorEntry {
                name,
                kind: "i8".to_string(),
                shape: vec![m.rows, m.cols],
                data_offset: doff,
                data_len: dlen,
                scale_offset: soff,
                scale_len: slen,
            });
        } else if let Some(m) = i4_tensors.get(&name) {
            let (doff, dlen) = push_aligned_bytes(&m.packed_data);
            let scale_u8: &[u8] = unsafe {
                std::slice::from_raw_parts(
                    m.scales.as_ptr() as *const u8,
                    std::mem::size_of_val(m.scales.as_slice()),
                )
            };
            let (soff, slen) = push_aligned_bytes(scale_u8);
            entries.push(QuantizedTensorEntry {
                name,
                kind: "i4".to_string(),
                shape: vec![m.rows, m.cols],
                data_offset: doff,
                data_len: dlen,
                scale_offset: soff,
                scale_len: slen,
            });
        } else if let Some((shape, vals)) = f32_tensors.get(&name) {
            let f32_u8: &[u8] = unsafe {
                std::slice::from_raw_parts(
                    vals.as_ptr() as *const u8,
                    std::mem::size_of_val(vals.as_slice()),
                )
            };
            let (doff, dlen) = push_aligned_bytes(f32_u8);
            entries.push(QuantizedTensorEntry {
                name,
                kind: "f32".to_string(),
                shape: shape.clone(),
                data_offset: doff,
                data_len: dlen,
                scale_offset: 0,
                scale_len: 0,
            });
        }
    }

    let header = QuantizedArchiveHeader {
        format: match format {
            QuantFormat::Int8 => "vedhq-i8-v1".to_string(),
            QuantFormat::Int4 => "vedhq-i4-v1".to_string(),
        },
        entries,
    };
    let header_bytes = serde_json::to_vec(&header)?;
    let header_len = header_bytes.len() as u64;

    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    writer.write_all(magic)?;
    writer.write_all(&header_len.to_le_bytes())?;
    writer.write_all(&header_bytes)?;
    // Pad before payload to 4-byte boundary
    let pre_len = 8 + 8 + header_bytes.len();
    let pad = (4 - (pre_len % 4)) % 4;
    if pad > 0 {
        writer.write_all(&vec![0u8; pad])?;
    }
    writer.write_all(&payload)?;
    writer.flush()?;
    Ok(())
}

pub struct MmapQuantizedArchive {
    mmap: Mmap,
    pub format: QuantFormat,
    pub header: QuantizedArchiveHeader,
    payload_start: usize,
}

impl MmapQuantizedArchive {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 16 {
            return Err(VedhError::Quant("Truncated quantized archive".to_string()));
        }
        let format = if &mmap[..8] == MAGIC_VEDHQ8 {
            QuantFormat::Int8
        } else if &mmap[..8] == MAGIC_VEDHQ4 {
            QuantFormat::Int4
        } else {
            return Err(VedhError::Quant(
                "Invalid quantized archive magic".to_string(),
            ));
        };
        let header_len = u64::from_le_bytes(mmap[8..16].try_into().unwrap()) as usize;
        let header_end = 16 + header_len;
        if header_end > mmap.len() {
            return Err(VedhError::Quant(
                "Corrupted quantized header length".to_string(),
            ));
        }
        let header: QuantizedArchiveHeader = serde_json::from_slice(&mmap[16..header_end])?;
        let pad = (4 - (header_end % 4)) % 4;
        let payload_start = header_end + pad;
        Ok(Self {
            mmap,
            format,
            header,
            payload_start,
        })
    }

    pub fn byte_len(&self) -> usize {
        self.mmap.len()
    }

    pub fn entry(&self, name: &str) -> Result<&QuantizedTensorEntry> {
        self.header
            .entries
            .iter()
            .find(|e| e.name == name)
            .ok_or_else(|| VedhError::Quant(format!("Missing quantized tensor '{name}'")))
    }

    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let e = self.entry(name)?;
        let start = self.payload_start + e.data_offset;
        let bytes = &self.mmap[start..start + e.data_len];
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    pub fn read_i8(&self, name: &str) -> Result<QuantizedMatrixI8> {
        let e = self.entry(name)?;
        let rows = e.shape[0];
        let cols = e.shape[1];
        let d_start = self.payload_start + e.data_offset;
        let data: Vec<i8> = self.mmap[d_start..d_start + e.data_len]
            .iter()
            .map(|&b| b as i8)
            .collect();
        let s_start = self.payload_start + e.scale_offset;
        let scales: Vec<f32> = self.mmap[s_start..s_start + e.scale_len]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        Ok(QuantizedMatrixI8 {
            rows,
            cols,
            data,
            scales,
        })
    }

    pub fn read_i4(&self, name: &str) -> Result<QuantizedMatrixI4> {
        let e = self.entry(name)?;
        let rows = e.shape[0];
        let cols = e.shape[1];
        let d_start = self.payload_start + e.data_offset;
        let packed_data = self.mmap[d_start..d_start + e.data_len].to_vec();
        let s_start = self.payload_start + e.scale_offset;
        let scales: Vec<f32> = self.mmap[s_start..s_start + e.scale_len]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        Ok(QuantizedMatrixI4 {
            rows,
            cols,
            group_size: INT4_GROUP_SIZE,
            packed_cols: cols.div_ceil(2),
            groups_per_row: cols.div_ceil(INT4_GROUP_SIZE),
            packed_data,
            scales,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int8_quantize_matvec_and_mmap_round_trip() {
        let rows = 8;
        let cols = 64;
        let weights: Vec<f32> = (0..(rows * cols))
            .map(|i| ((i as f32) * 0.013 - 2.5).sin())
            .collect();
        let x: Vec<f32> = (0..cols).map(|c| ((c as f32) * 0.1).cos()).collect();

        let mut expected = vec![0.0f32; rows];
        for r in 0..rows {
            expected[r] = weights[r * cols..(r + 1) * cols]
                .iter()
                .zip(x.iter())
                .map(|(&w, &xv)| w * xv)
                .sum();
        }

        let q8 = QuantizedMatrixI8::quantize_f32(&weights, rows, cols).unwrap();
        let mut out8 = vec![0.0f32; rows];
        q8.matvec_into(&x, &mut out8);
        for (e, a) in expected.iter().zip(out8.iter()) {
            assert!((e - a).abs() < 0.08, "INT8 error too high: {e} vs {a}");
        }

        let q4 = QuantizedMatrixI4::quantize_f32(&weights, rows, cols).unwrap();
        let mut out4 = vec![0.0f32; rows];
        q4.matvec_into(&x, &mut out4);
        for (e, a) in expected.iter().zip(out4.iter()) {
            assert!((e - a).abs() < 0.65, "INT4 error too high: {e} vs {a}");
        }

        let tmp_path = std::env::temp_dir().join("vedh_test_q8.vedhq");
        let mut i8_map = HashMap::new();
        i8_map.insert("w".to_string(), q8.clone());
        let mut f32_map = HashMap::new();
        f32_map.insert("b".to_string(), (vec![2], vec![1.5f32, -2.5f32]));
        write_quantized_archive(
            &tmp_path,
            QuantFormat::Int8,
            &f32_map,
            &i8_map,
            &HashMap::new(),
        )
        .unwrap();

        let arch = MmapQuantizedArchive::open(&tmp_path).unwrap();
        let q8_loaded = arch.read_i8("w").unwrap();
        assert_eq!(q8_loaded.data, q8.data);
        assert_eq!(arch.read_f32("b").unwrap(), vec![1.5f32, -2.5f32]);
        let _ = std::fs::remove_file(tmp_path);
    }
}
