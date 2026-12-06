//! A reader for GGUF files (the llama.cpp model format, version 2 and 3): the metadata and the tensors this engine
//! uses (F32, F16, BF16, Q8_0, and the llama.cpp block types Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K).
//! The file is treated as untrusted data: every length and offset is checked against the file.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

#[derive(Clone, Debug)]
pub enum Value {
    U(u64),
    I(i64),
    F(f64),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U(v) => Some(v),
            Value::I(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F(v) => Some(v),
            Value::U(v) => Some(v as f64),
            Value::I(v) => Some(v as f64),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[Value]> {
        match self {
            Value::Arr(a) => Some(a),
            _ => None,
        }
    }
}

/// A tensor's element type. Q8_0 matrices are used as they are; every other type is read as f32 (block types
/// dequantised exactly as ggml's scalar reference code does it) and requantised to Q8_0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum DType {
    F32,
    F16,
    BF16,
    Q8_0,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
}

impl DType {
    fn from_ggml(t: u32) -> Option<DType> {
        match t {
            0 => Some(DType::F32),
            1 => Some(DType::F16),
            2 => Some(DType::Q4_0),
            3 => Some(DType::Q4_1),
            6 => Some(DType::Q5_0),
            7 => Some(DType::Q5_1),
            8 => Some(DType::Q8_0),
            10 => Some(DType::Q2_K),
            11 => Some(DType::Q3_K),
            12 => Some(DType::Q4_K),
            13 => Some(DType::Q5_K),
            14 => Some(DType::Q6_K),
            30 => Some(DType::BF16),
            _ => None,
        }
    }

    /// For the block types other than Q8_0: the values per block and the bytes per block.
    fn block(self) -> Option<(u64, u64)> {
        match self {
            DType::Q4_0 => Some((32, 18)),
            DType::Q4_1 => Some((32, 20)),
            DType::Q5_0 => Some((32, 22)),
            DType::Q5_1 => Some((32, 24)),
            DType::Q2_K => Some((QK_K, 84)),
            DType::Q3_K => Some((QK_K, 110)),
            DType::Q4_K => Some((QK_K, 144)),
            DType::Q5_K => Some((QK_K, 176)),
            DType::Q6_K => Some((QK_K, 210)),
            DType::F32 | DType::F16 | DType::BF16 | DType::Q8_0 => None,
        }
    }
}

/// Values per K-type super-block.
const QK_K: u64 = 256;

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
}

impl TensorInfo {
    pub fn n_elems(&self) -> u64 {
        self.dims.iter().product()
    }
}

pub struct Gguf {
    pub meta: HashMap<String, Value>,
    pub tensors: HashMap<String, TensorInfo>,
    data_start: u64,
    file_len: u64,
    file: File,
}

use crate::Error;

fn bad(s: impl Into<String>) -> Error {
    Error::Format(s.into())
}

const MAX_STR: u64 = 1 << 24;
const MAX_ARR: u64 = 1 << 24;

fn rd<const N: usize>(r: &mut impl Read) -> Result<[u8; N], Error> {
    let mut b = [0u8; N];
    r.read_exact(&mut b).map_err(|e| bad(format!("truncated ({e})")))?;
    Ok(b)
}
fn u32_(r: &mut impl Read) -> Result<u32, Error> {
    Ok(u32::from_le_bytes(rd(r)?))
}
fn u64_(r: &mut impl Read) -> Result<u64, Error> {
    Ok(u64::from_le_bytes(rd(r)?))
}
fn string(r: &mut impl Read) -> Result<String, Error> {
    let n = u64_(r)?;
    if n > MAX_STR {
        return Err(bad("string too long"));
    }
    let mut b = vec![0u8; n as usize];
    r.read_exact(&mut b).map_err(|e| bad(format!("truncated ({e})")))?;
    Ok(String::from_utf8_lossy(&b).into_owned())
}

fn value(r: &mut impl Read, t: u32, depth: u32) -> Result<Value, Error> {
    Ok(match t {
        0 => Value::U(rd::<1>(r)?[0] as u64),
        1 => Value::I(rd::<1>(r)?[0] as i8 as i64),
        2 => Value::U(u16::from_le_bytes(rd(r)?) as u64),
        3 => Value::I(i16::from_le_bytes(rd(r)?) as i64),
        4 => Value::U(u32_(r)? as u64),
        5 => Value::I(i32::from_le_bytes(rd(r)?) as i64),
        6 => Value::F(f32::from_le_bytes(rd(r)?) as f64),
        7 => Value::Bool(rd::<1>(r)?[0] != 0),
        8 => Value::Str(string(r)?),
        9 => {
            if depth > 2 {
                return Err(bad("nested arrays too deep"));
            }
            let et = u32_(r)?;
            let n = u64_(r)?;
            if n > MAX_ARR {
                return Err(bad("array too long"));
            }
            let mut v = Vec::with_capacity(n as usize);
            for _ in 0..n {
                v.push(value(r, et, depth + 1)?);
            }
            Value::Arr(v)
        }
        10 => Value::U(u64_(r)?),
        11 => Value::I(i64::from_le_bytes(rd(r)?)),
        12 => Value::F(f64::from_le_bytes(rd(r)?)),
        _ => return Err(bad(format!("unknown value type {t}"))),
    })
}

impl Gguf {
    /// Reads a GGUF file's header: its metadata and tensor directory (the tensors themselves are read on demand).
    pub fn open(path: impl AsRef<Path>) -> Result<Gguf, Error> {
        let path = path.as_ref();
        let file = File::open(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        let file_len = file.metadata()?.len();
        let mut r = BufReader::new(file.try_clone()?);
        if &rd::<4>(&mut r)? != b"GGUF" {
            return Err(bad("not a GGUF file"));
        }
        let version = u32_(&mut r)?;
        if !(2..=3).contains(&version) {
            return Err(Error::Unsupported(format!("gguf version {version}")));
        }
        let n_tensors = u64_(&mut r)?;
        let n_kv = u64_(&mut r)?;
        if n_tensors > 1 << 20 || n_kv > 1 << 20 {
            return Err(bad("implausible counts"));
        }
        let mut meta = HashMap::new();
        for _ in 0..n_kv {
            let k = string(&mut r)?;
            let t = u32_(&mut r)?;
            meta.insert(k, value(&mut r, t, 0)?);
        }
        let mut tensors = HashMap::new();
        for _ in 0..n_tensors {
            let name = string(&mut r)?;
            let nd = u32_(&mut r)?;
            if nd > 4 {
                return Err(bad("too many dims"));
            }
            let mut dims = Vec::new();
            for _ in 0..nd {
                dims.push(u64_(&mut r)?);
            }
            let ggml_type = u32_(&mut r)?;
            let offset = u64_(&mut r)?;
            tensors.insert(name, TensorInfo { dims, ggml_type, offset });
        }
        let align = meta.get("general.alignment").and_then(|v| v.as_u64()).unwrap_or(32).max(1);
        let pos = r.stream_position()?;
        let data_start = pos.div_ceil(align) * align;
        Ok(Gguf { meta, tensors, data_start, file_len, file })
    }

    /// A metadata value (`general.architecture`, `tokenizer.ggml.tokens`, ...).
    pub fn get(&self, k: &str) -> Option<&Value> {
        self.meta.get(k)
    }
    /// An unsigned integer metadata value.
    pub fn u(&self, k: &str) -> Result<u64, Error> {
        self.get(k).and_then(|v| v.as_u64()).ok_or_else(|| bad(format!("missing {k}")))
    }
    /// A numeric metadata value.
    pub fn f(&self, k: &str) -> Result<f64, Error> {
        self.get(k).and_then(|v| v.as_f64()).ok_or_else(|| bad(format!("missing {k}")))
    }
    /// A string metadata value.
    pub fn s(&self, k: &str) -> Result<&str, Error> {
        self.get(k).and_then(|v| v.as_str()).ok_or_else(|| bad(format!("missing {k}")))
    }

    /// A tensor's element type.
    pub fn dtype(&self, name: &str) -> Result<DType, Error> {
        let t = self.tensors.get(name).ok_or_else(|| bad(format!("missing tensor {name}")))?;
        DType::from_ggml(t.ggml_type)
            .ok_or_else(|| Error::Unsupported(format!("tensor {name}: ggml type {}", t.ggml_type)))
    }

    /// The raw bytes of a tensor.
    pub fn raw(&self, name: &str) -> Result<(TensorInfo, DType, Vec<u8>), Error> {
        let t = self.tensors.get(name).ok_or_else(|| bad(format!("missing tensor {name}")))?.clone();
        let dt = self.dtype(name)?;
        let n = t.n_elems();
        let bytes = match dt {
            DType::F32 => n * 4,
            DType::F16 | DType::BF16 => n * 2,
            DType::Q8_0 => {
                if n % 32 != 0 {
                    return Err(bad(format!("tensor {name}: Q8_0 with {n} elements")));
                }
                n / 32 * 34
            }
            _ => {
                let (blk, size) = dt.block().ok_or_else(|| bad("no block size"))?;
                // ggml blocks never cross a row, so the row length must be a whole number of blocks too.
                let row = t.dims.first().copied().unwrap_or(n);
                if !n.is_multiple_of(blk) || !row.is_multiple_of(blk) {
                    return Err(bad(format!("tensor {name}: {dt:?} with {n} elements in rows of {row}")));
                }
                (n / blk).checked_mul(size).ok_or_else(|| bad(format!("tensor {name}: too large")))?
            }
        };
        let start = self.data_start.checked_add(t.offset).ok_or_else(|| bad("offset overflow"))?;
        if start.checked_add(bytes).map_or(true, |e| e > self.file_len) {
            return Err(bad(format!("tensor {name}: outside the file")));
        }
        let mut f = &self.file;
        f.seek(SeekFrom::Start(start))?;
        let mut buf = vec![0u8; bytes as usize];
        f.read_exact(&mut buf)?;
        Ok((t, dt, buf))
    }

    /// A tensor as f32 (exact for F32, F16 and BF16; Q8_0 dequantised as `q * d`; the other block types as ggml's
    /// `dequantize_row_*` reference code does it, with the same operations in the same order).
    pub fn f32s(&self, name: &str) -> Result<Vec<f32>, Error> {
        let (_, dt, b) = self.raw(name)?;
        Ok(match dt {
            DType::F32 => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            DType::F16 => b.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            DType::BF16 => b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
            DType::Q8_0 => {
                let mut v = Vec::with_capacity(b.len() / 34 * 32);
                for blk in b.chunks_exact(34) {
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    v.extend(blk[2..].iter().map(|&q| (q as i8) as f32 * d));
                }
                v
            }
            _ => dequantize(dt, &b),
        })
    }
}

/// The f16 at `b[i..i + 2]`, as f32.
fn h(b: &[u8], i: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[i], b[i + 1]]))
}

/// The 6-bit scale and min of sub-block `j` (0..8) in the 12 packed bytes of a Q4_K or Q5_K block (ggml's
/// `get_scale_min_k4`).
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// Dequantises whole blocks of a type that has `DType::block`, following ggml's scalar `dequantize_row_*`: every
/// value is computed with the same f32 operations in the same order (products of a small integer and an f32 are
/// exact conversions followed by one rounded multiply). Bytes after the last whole block are ignored.
fn dequantize(dt: DType, b: &[u8]) -> Vec<f32> {
    let Some((blk, size)) = dt.block() else { return Vec::new() };
    let (blk, size) = (blk as usize, size as usize);
    let mut y = Vec::with_capacity(b.len() / size * blk);
    for x in b.chunks(size).filter(|x| x.len() == size) {
        match dt {
            DType::Q4_0 => {
                let d = h(x, 0);
                let qs = &x[2..18];
                y.extend(qs.iter().map(|&q| ((q & 0xF) as i32 - 8) as f32 * d));
                y.extend(qs.iter().map(|&q| ((q >> 4) as i32 - 8) as f32 * d));
            }
            DType::Q4_1 => {
                let (d, m) = (h(x, 0), h(x, 2));
                let qs = &x[4..20];
                y.extend(qs.iter().map(|&q| (q & 0xF) as f32 * d + m));
                y.extend(qs.iter().map(|&q| (q >> 4) as f32 * d + m));
            }
            DType::Q5_0 | DType::Q5_1 => {
                // Q5_0: d, qh, qs, value (q - 16) * d. Q5_1: d, m, qh, qs, value q * d + m.
                let (d, m, at) = if dt == DType::Q5_0 { (h(x, 0), 0.0, 2) } else { (h(x, 0), h(x, 2), 4) };
                let qh = u32::from_le_bytes([x[at], x[at + 1], x[at + 2], x[at + 3]]);
                let qs = &x[at + 4..at + 20];
                let q5 = |j: usize, hi: bool| {
                    if hi {
                        ((qs[j] >> 4) as u32 | ((qh >> (j + 12)) & 0x10)) as i32
                    } else {
                        ((qs[j] & 0xF) as u32 | (((qh >> j) << 4) & 0x10)) as i32
                    }
                };
                for hi in [false, true] {
                    for j in 0..16 {
                        y.push(if dt == DType::Q5_0 { (q5(j, hi) - 16) as f32 * d } else { q5(j, hi) as f32 * d + m });
                    }
                }
            }
            DType::Q2_K => {
                // scales[16], qs[64], d, dmin.
                let (d, min) = (h(x, 80), h(x, 82));
                let mut is = 0;
                for n in 0..2 {
                    let q = &x[16 + 32 * n..16 + 32 * n + 32];
                    for shift in [0, 2, 4, 6] {
                        for half in 0..2 {
                            let sc = x[is];
                            is += 1;
                            let dl = d * (sc & 0xF) as f32;
                            let ml = min * (sc >> 4) as f32;
                            y.extend(q[16 * half..16 * half + 16].iter().map(|&q| dl * ((q >> shift) & 3) as f32 - ml));
                        }
                    }
                }
            }
            DType::Q3_K => {
                // hmask[32], qs[64], scales[12], d. Scale j is 6 bits: the low 4 from scales[j % 8] (low or high
                // nibble), the high 2 from scales[8 + j % 4].
                let d_all = h(x, 108);
                let sb = &x[96..108];
                let scale = |j: usize| {
                    let lo = if j < 8 { sb[j] & 0xF } else { sb[j - 8] >> 4 };
                    let hi = (sb[8 + j % 4] >> (2 * (j / 4))) & 3;
                    (lo | (hi << 4)) as i32 - 32
                };
                let hm = &x[0..32];
                let mut is = 0;
                let mut m = 1u8;
                for n in 0..2 {
                    let q = &x[32 + 32 * n..32 + 32 * n + 32];
                    for shift in [0, 2, 4, 6] {
                        for half in 0..2 {
                            let dl = d_all * scale(is) as f32;
                            is += 1;
                            for l in 16 * half..16 * half + 16 {
                                let v = ((q[l] >> shift) & 3) as i32 - if hm[l] & m != 0 { 0 } else { 4 };
                                y.push(dl * v as f32);
                            }
                        }
                        m <<= 1;
                    }
                }
            }
            DType::Q4_K | DType::Q5_K => {
                // d, dmin, scales[12], then Q4_K: qs[128]; Q5_K: qh[32], qs[128].
                let (d, min) = (h(x, 0), h(x, 2));
                let scales = &x[4..16];
                let (qh, qs) = if dt == DType::Q4_K { (&x[0..0], &x[16..144]) } else { (&x[16..48], &x[48..176]) };
                let high = |l: usize, bit: u32| if dt == DType::Q5_K && qh[l] & (1 << bit) != 0 { 16 } else { 0 };
                for (k, q) in qs.chunks(32).enumerate() {
                    let (sc, m) = scale_min_k4(2 * k, scales);
                    let (d1, m1) = (d * sc as f32, min * m as f32);
                    let (sc, m) = scale_min_k4(2 * k + 1, scales);
                    let (d2, m2) = (d * sc as f32, min * m as f32);
                    let bit = 2 * k as u32;
                    y.extend((0..32).map(|l| d1 * ((q[l] & 0xF) as i32 + high(l, bit)) as f32 - m1));
                    y.extend((0..32).map(|l| d2 * ((q[l] >> 4) as i32 + high(l, bit + 1)) as f32 - m2));
                }
            }
            DType::Q6_K => {
                // ql[128], qh[64], scales[16] (i8), d.
                let d = h(x, 208);
                for n in 0..2 {
                    let ql = &x[64 * n..64 * n + 64];
                    let qh = &x[128 + 32 * n..128 + 32 * n + 32];
                    let sc = &x[192 + 8 * n..192 + 8 * n + 8];
                    let mut out = [0f32; 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        out[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                        out[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                        out[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                        out[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                    }
                    y.extend_from_slice(&out);
                }
            }
            DType::F32 | DType::F16 | DType::BF16 | DType::Q8_0 => unreachable!(),
        }
    }
    y
}

/// IEEE half to single: exact, done with integer operations only.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            // Subnormal half: normalise.
            let mut e = 127 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn half_conversion() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 5.960_464_5e-8);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert!(f16_to_f32(0x7c00).is_infinite());
    }

    // The block tests pack logical quants and scales the way ggml's quantize_row_*_ref stores them, dequantise, and
    // compare every value with ggml's formula, plus a few values worked out by hand. f16 bits used: 0x3c00 = 1,
    // 0xbc00 = -1, 0xbe00 = -1.5, 0x4000 = 2, 0xc000 = -2, 0x3800 = 0.5, 0xb800 = -0.5, 0x3400 = 0.25, 0x3000 = 0.125,
    // 0x2c00 = 0.0625, 0xc800 = -8.

    fn put16(b: &mut [u8], at: usize, h: u16) {
        b[at..at + 2].copy_from_slice(&h.to_le_bytes());
    }

    /// Legacy 32-value blocks: `qs[j]` holds value j (low nibble) and j + 16 (high nibble); Q5 types keep bit 4 of
    /// value j in bit j of `qh`.
    fn pack_legacy(dt: DType, d: u16, m: u16, q: &[u8; 32]) -> Vec<u8> {
        let (size, at) = match dt {
            DType::Q4_0 => (18, 2),
            DType::Q4_1 => (20, 4),
            DType::Q5_0 => (22, 6),
            _ => (24, 8),
        };
        let mut b = vec![0u8; size];
        put16(&mut b, 0, d);
        if matches!(dt, DType::Q4_1 | DType::Q5_1) {
            put16(&mut b, 2, m);
        }
        let mut qh = 0u32;
        for j in 0..16 {
            b[at + j] = (q[j] & 0xF) | ((q[j + 16] & 0xF) << 4);
            qh |= ((q[j] >> 4) as u32) << j | ((q[j + 16] >> 4) as u32) << (j + 16);
        }
        if matches!(dt, DType::Q5_0 | DType::Q5_1) {
            b[at - 4..at].copy_from_slice(&qh.to_le_bytes());
        }
        b
    }

    #[test]
    fn q4_0() {
        let qa: [u8; 32] = std::array::from_fn(|k| (k % 16) as u8);
        let qb: [u8; 32] = std::array::from_fn(|k| 15 - (k % 16) as u8);
        let mut b = pack_legacy(DType::Q4_0, 0xb800, 0, &qa);
        b.extend(pack_legacy(DType::Q4_0, 0x4000, 0, &qb));
        let y = dequantize(DType::Q4_0, &b);
        assert_eq!(y.len(), 64);
        for k in 0..32 {
            assert_eq!(y[k], (qa[k] as i32 - 8) as f32 * -0.5);
            assert_eq!(y[32 + k], (qb[k] as i32 - 8) as f32 * 2.0);
        }
        assert_eq!((y[0], y[15], y[16], y[32], y[47]), (4.0, -3.5, 4.0, 14.0, -16.0));
    }

    #[test]
    fn q4_1() {
        let q: [u8; 32] = std::array::from_fn(|k| (k * 7 % 16) as u8);
        let y = dequantize(DType::Q4_1, &pack_legacy(DType::Q4_1, 0x3400, 0xbc00, &q));
        for k in 0..32 {
            assert_eq!(y[k], q[k] as f32 * 0.25 + -1.0);
        }
        // q = 0, 7, 14, 5, then q[16] = 0 and q[25] = 15.
        assert_eq!((y[0], y[1], y[2], y[3], y[16], y[25]), (-1.0, 0.75, 2.5, 0.25, -1.0, 2.75));
    }

    #[test]
    fn q5_0() {
        let qa: [u8; 32] = std::array::from_fn(|k| k as u8);
        let qb: [u8; 32] = std::array::from_fn(|k| 31 - k as u8);
        let mut b = pack_legacy(DType::Q5_0, 0x3000, 0, &qa);
        b.extend(pack_legacy(DType::Q5_0, 0xbe00, 0, &qb));
        let y = dequantize(DType::Q5_0, &b);
        for k in 0..32 {
            assert_eq!(y[k], (qa[k] as i32 - 16) as f32 * 0.125);
            assert_eq!(y[32 + k], (qb[k] as i32 - 16) as f32 * -1.5);
        }
        assert_eq!((y[0], y[15], y[16], y[31], y[32], y[63]), (-2.0, -0.125, 0.0, 1.875, -22.5, 24.0));
    }

    #[test]
    fn q5_1() {
        let q: [u8; 32] = std::array::from_fn(|k| (k * 13 % 32) as u8);
        let y = dequantize(DType::Q5_1, &pack_legacy(DType::Q5_1, 0x3800, 0xc800, &q));
        for k in 0..32 {
            assert_eq!(y[k], q[k] as f32 * 0.5 + -8.0);
        }
        // q = 0, 13, 26, 7 (39 - 32), and q[27] = 31.
        assert_eq!((y[0], y[1], y[2], y[3], y[27]), (-8.0, -1.5, 5.0, -4.5, 7.5));
    }

    /// The 2-bit quants of a Q2_K or Q3_K block: byte l of each 32-byte group holds values l, l + 32, l + 64 and
    /// l + 96 of its 128-value half.
    fn pack_2bit(l2: &[u8; 256]) -> [u8; 64] {
        let mut q = [0u8; 64];
        for h in 0..2 {
            for l in 0..32 {
                let v = |i: usize| l2[128 * h + l + 32 * i] & 3;
                q[32 * h + l] = v(0) | (v(1) << 2) | (v(2) << 4) | (v(3) << 6);
            }
        }
        q
    }

    #[test]
    fn q2_k() {
        // 16 sub-blocks of 16: scale s, min 15 - s, quants 0..3; the min's super-scale is negative.
        let q: [u8; 256] = std::array::from_fn(|k| (k % 4) as u8);
        let mut b = vec![0u8; 84];
        for (s, x) in b[..16].iter_mut().enumerate() {
            *x = s as u8 | ((15 - s as u8) << 4);
        }
        b[16..80].copy_from_slice(&pack_2bit(&q));
        put16(&mut b, 80, 0x3800);
        put16(&mut b, 82, 0xb400);
        let y = dequantize(DType::Q2_K, &b);
        assert_eq!(y.len(), 256);
        for k in 0..256 {
            let s = k / 16;
            assert_eq!(y[k], 0.5 * s as f32 * q[k] as f32 - -0.25 * (15 - s) as f32, "{k}");
        }
        assert_eq!((y[0], y[17], y[255]), (3.75, 4.0, 22.5));
    }

    #[test]
    fn q3_k() {
        // Stored 6-bit scales include 0 and 63 (-32 and 31 after the offset); quants -4..3.
        let sc: [u8; 16] = std::array::from_fn(|j| match j {
            0 => 0,
            1 => 63,
            _ => 4 * j as u8,
        });
        let l: [u8; 256] = std::array::from_fn(|k| (k % 8) as u8);
        let mut b = vec![0u8; 110];
        // hmask: bit h of byte i is the high bit of value 32 * h + i.
        for k in 0..256 {
            if l[k] > 3 {
                b[k % 32] |= 1 << (k / 32);
            }
        }
        b[32..96].copy_from_slice(&pack_2bit(&l));
        for j in 0..16 {
            if j < 8 {
                b[96 + j] = sc[j] & 0xF;
            } else {
                b[96 + j - 8] |= (sc[j] & 0xF) << 4;
            }
            b[96 + 8 + j % 4] |= (sc[j] >> 4) << (2 * (j / 4));
        }
        put16(&mut b, 108, 0x3400);
        let y = dequantize(DType::Q3_K, &b);
        for k in 0..256 {
            assert_eq!(y[k], 0.25 * (sc[k / 16] as i32 - 32) as f32 * (l[k] as i32 - 4) as f32, "{k}");
        }
        assert_eq!((y[0], y[7], y[23], y[16]), (32.0, -24.0, 23.25, -31.0));
    }

    /// The 12 scale bytes of a Q4_K or Q5_K block from eight 6-bit scales and mins.
    fn pack_k4(sc: &[u8; 8], m: &[u8; 8]) -> [u8; 12] {
        let mut b = [0u8; 12];
        for j in 0..8 {
            if j < 4 {
                b[j] = sc[j];
                b[j + 4] = m[j];
            } else {
                b[j + 4] = (sc[j] & 0xF) | ((m[j] & 0xF) << 4);
                b[j - 4] |= (sc[j] >> 4) << 6;
                b[j] |= (m[j] >> 4) << 6;
            }
        }
        b
    }

    const SC: [u8; 8] = [0, 63, 1, 62, 31, 32, 7, 48];
    const MN: [u8; 8] = [63, 0, 62, 1, 32, 31, 48, 7];

    fn q4_k_block(d: u16, dmin: u16, q: &[u8; 256]) -> Vec<u8> {
        let mut b = vec![0u8; 144];
        put16(&mut b, 0, d);
        put16(&mut b, 2, dmin);
        b[4..16].copy_from_slice(&pack_k4(&SC, &MN));
        for j in 0..4 {
            for l in 0..32 {
                b[16 + 32 * j + l] = q[64 * j + l] | (q[64 * j + l + 32] << 4);
            }
        }
        b
    }

    #[test]
    fn q4_k() {
        let q: [u8; 256] = std::array::from_fn(|k| (k % 16) as u8);
        let mut b = q4_k_block(0x3800, 0x3000, &q);
        b.extend(q4_k_block(0xc000, 0xbc00, &q));
        let y = dequantize(DType::Q4_K, &b);
        assert_eq!(y.len(), 512);
        for (blk, (d, dmin)) in [(0.5f32, 0.125f32), (-2.0, -1.0)].into_iter().enumerate() {
            for k in 0..256 {
                let s = k / 32;
                assert_eq!(y[256 * blk + k], d * SC[s] as f32 * q[k] as f32 - dmin * MN[s] as f32, "{blk} {k}");
            }
        }
        assert_eq!((y[0], y[47], y[79]), (-7.875, 472.5, -0.25));
        assert_eq!((y[256], y[256 + 47]), (63.0, -1890.0));
    }

    #[test]
    fn q5_k() {
        let q: [u8; 256] = std::array::from_fn(|k| (k % 32) as u8);
        let mut b = vec![0u8; 176];
        put16(&mut b, 0, 0x3800);
        put16(&mut b, 2, 0x3000);
        b[4..16].copy_from_slice(&pack_k4(&SC, &MN));
        // Value 64 * j + l + 32 * i (i = 0, 1) has its low 4 bits in qs and its bit 4 in bit 2 * j + i of qh[l].
        for j in 0..4 {
            for l in 0..32 {
                let (a, c) = (q[64 * j + l], q[64 * j + l + 32]);
                b[48 + 32 * j + l] = (a & 0xF) | ((c & 0xF) << 4);
                b[16 + l] |= ((a >> 4) << (2 * j)) | ((c >> 4) << (2 * j + 1));
            }
        }
        let y = dequantize(DType::Q5_K, &b);
        for k in 0..256 {
            let s = k / 32;
            assert_eq!(y[k], 0.5 * SC[s] as f32 * q[k] as f32 - 0.125 * MN[s] as f32, "{k}");
        }
        assert_eq!((y[0], y[31], y[63], y[95]), (-7.875, -7.875, 976.5, 7.75));
    }

    #[test]
    fn q6_k() {
        let sc: [i8; 16] = [-128, 127, 0, 1, -1, 64, -64, 2, 3, -3, 100, -100, 5, -5, 10, -10];
        let l: [u8; 256] = std::array::from_fn(|k| (k % 64) as u8);
        let mut b = vec![0u8; 210];
        // Per 128-value half: ql[l] holds values l and l + 64 (low 4 bits), ql[l + 32] values l + 32 and l + 96,
        // and qh[l] the top 2 bits of all four.
        for h in 0..2 {
            for i in 0..32 {
                let v = |j: usize| l[128 * h + i + 32 * j];
                b[64 * h + i] = (v(0) & 0xF) | ((v(2) & 0xF) << 4);
                b[64 * h + i + 32] = (v(1) & 0xF) | ((v(3) & 0xF) << 4);
                b[128 + 32 * h + i] = (v(0) >> 4) | ((v(1) >> 4) << 2) | ((v(2) >> 4) << 4) | ((v(3) >> 4) << 6);
            }
        }
        for s in 0..16 {
            b[192 + s] = sc[s] as u8;
        }
        put16(&mut b, 208, 0x2c00);
        let y = dequantize(DType::Q6_K, &b);
        for k in 0..256 {
            assert_eq!(y[k], 0.0625 * sc[k / 16] as f32 * (l[k] as i32 - 32) as f32, "{k}");
        }
        assert_eq!((y[0], y[16], y[31], y[63], y[170]), (256.0, -127.0, -7.9375, 1.9375, 62.5));
    }

    /// A GGUF file with one 2-D tensor and no metadata, in the temp directory.
    fn one_tensor_file(tag: &str, cols: u64, rows: u64, ggml_type: u32, data: &[u8]) -> std::path::PathBuf {
        let mut f = b"GGUF".to_vec();
        f.extend(3u32.to_le_bytes());
        f.extend(1u64.to_le_bytes());
        f.extend(0u64.to_le_bytes());
        f.extend(1u64.to_le_bytes());
        f.push(b't');
        f.extend(2u32.to_le_bytes());
        f.extend(cols.to_le_bytes());
        f.extend(rows.to_le_bytes());
        f.extend(ggml_type.to_le_bytes());
        f.extend(0u64.to_le_bytes());
        f.resize(f.len().div_ceil(32) * 32, 0);
        f.extend(data);
        let p = std::env::temp_dir().join(format!("groundhog-gguf-test-{}-{tag}.gguf", std::process::id()));
        std::fs::write(&p, f).unwrap();
        p
    }

    #[test]
    fn block_tensors_in_a_file() {
        // Two Q4_K rows read through `raw` and `f32s`.
        let q: [u8; 256] = std::array::from_fn(|k| (k % 16) as u8);
        let mut data = q4_k_block(0x3800, 0x3000, &q);
        data.extend(q4_k_block(0xc000, 0xbc00, &q));
        let p = one_tensor_file("ok", 256, 2, 12, &data);
        let g = Gguf::open(&p).unwrap();
        assert_eq!(g.dtype("t").unwrap(), DType::Q4_K);
        assert_eq!(g.f32s("t").unwrap(), dequantize(DType::Q4_K, &data));
        std::fs::remove_file(&p).unwrap();
        // A row of 128 values is not a whole Q4_K block, even though the tensor has 256 values.
        let p = one_tensor_file("rows", 128, 2, 12, &data[..144]);
        assert!(matches!(Gguf::open(&p).unwrap().raw("t"), Err(Error::Format(_))));
        std::fs::remove_file(&p).unwrap();
        // A truncated Q6_K tensor.
        let p = one_tensor_file("short", 256, 1, 14, &[0u8; 209]);
        assert!(matches!(Gguf::open(&p).unwrap().raw("t"), Err(Error::Format(_))));
        std::fs::remove_file(&p).unwrap();
        // 48 Q5_0 values are not a whole number of 32-value blocks.
        let p = one_tensor_file("q5", 48, 1, 6, &[0u8; 64]);
        assert!(matches!(Gguf::open(&p).unwrap().raw("t"), Err(Error::Format(_))));
        std::fs::remove_file(&p).unwrap();
    }
}
