//! Packed model files: only the tensors a decoder reads, as plain little-endian bytes.
//!
//! The upstream `.pth` checkpoints carry encoder-side tensors and, in places, optimizer state:
//! the four files one (model, operating point) pair needs add up to tens of megabytes of which
//! the decoder reads a fraction. Two containers, both little-endian, both lossless (tensor bytes
//! are copied, never re-quantised, so decoded pixels are bit-identical to the `.pth` path):
//!
//! **`ZJM1`**: one checkpoint. [`super::Checkpoint::parse`] accepts it wherever it accepts a
//! `.pth` file.
//!
//! ```text
//! 0   "ZJM1"
//! 4   u32 version (1)
//! 8   u32 tensor count
//! 12  u32 integer-entry count
//! 16  per tensor:  u16 name length, name (UTF-8), u8 dtype code, u8 rank, rank x u64 dims,
//!                  u64 byte offset from the start of the file (a multiple of 64), u64 byte length
//!     per integer: u16 name length, name, i64 value
//!     zero padding to a multiple of 64, then the tensor bytes (row-major, contiguous), each
//!     tensor zero-padded to a multiple of 64
//! ```
//!
//! **`ZJB1`**: a bundle of files addressed by their path relative to the reference `models/`
//! directory (`VM_common_int/Y_0.012.pth`, ...), plus a notice text (the upstream licence, which
//! has to travel with redistributed weights). [`PackedBundle`] serves it as a
//! [`crate::model::ModelSource`] without copying.
//!
//! ```text
//! 0   "ZJB1"
//! 4   u32 version (1)
//! 8   u32 file count
//! 12  u32 notice length, then the notice (UTF-8)
//!     per file: u16 path length, path, u64 byte offset (multiple of 64), u64 byte length
//!     zero padding to a multiple of 64, then the files, each padded to a multiple of 64
//! ```
//!
//! **`ZJB2`** (`pack-models --f16`): the same bundle layout, but the `ZJM1` members store every
//! f32 network weight as `f16` ([`write_zjm_f16`], round to nearest even) — half the weight
//! bytes, lossy by that rounding only. Integer tensors (the int8 hyper-scale weights,
//! `hyper_entropy.freqs_int`, the `is_quantized` flags) are copied untouched, and so is
//! `vr_vec.c`, the one f32 tensor that feeds an integer table (`gain_vector_log`), so the
//! whole entropy stage stays bit-exact. [`Checkpoint::f32`] upcasts on read.

use alloc::borrow::Cow;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use super::dtype::{DType, TensorRef};
use super::{Checkpoint, model_err};
use crate::error::{Error, Result};

pub const ZJM_MAGIC: &[u8; 4] = b"ZJM1";
/// Checkpoint magic of the lossless `mlz`-compressed variant (`write_zjm_mlz`, `pack-models --mlz`).
pub const ZJM_MLZ_MAGIC: &[u8; 4] = b"ZJM2";
pub const ZJB_MAGIC: &[u8; 4] = b"ZJB1";
/// Bundle magic of the f16-weight variant ([`write_zjm_f16`], `pack-models --f16`).
pub const ZJB_F16_MAGIC: &[u8; 4] = b"ZJB2";
/// Bundle magic of the lossless `mlz`-compressed variant ([`write_bundle_mlz`], `pack-models --mlz`).
pub const ZJB_MLZ_MAGIC: &[u8; 4] = b"ZJB3";
const VERSION: u32 = 1;
const ALIGN: usize = 64;
/// Bounds on table sizes, against hostile inputs.
const MAX_ENTRIES: u32 = 1 << 20;
const MAX_RANK: usize = 8;
/// Hard per-tensor uncompressed cap (256 MiB) for `ZJM2` decompression.
const MAX_MLZ_TENSOR_BYTES: usize = 256 * 1024 * 1024;

const ZJM2_MODE_RAW: u8 = 0;
const ZJM2_MODE_ZSPLIT_F32: u8 = 1;
const ZJM2_MODE_BSS2_F16: u8 = 2;
const ZJM2_MODE_ZIGZAG_I8: u8 = 3;
const ZJM2_MODE_ZZ_BSS4_I32: u8 = 4;
const ZJM2_MODE_ZZ_BSS8_I64: u8 = 5;

const ZJM2_PLANE_RAW: u8 = 0;
const ZJM2_PLANE_PIVCO: u8 = 1;
const ZJM2_PLANE_CLASSIC: u8 = 2;

fn dtype_code(d: DType) -> u8 {
    match d {
        DType::F64 => 0,
        DType::F32 => 1,
        DType::F16 => 2,
        DType::I64 => 3,
        DType::I32 => 4,
        DType::I16 => 5,
        DType::I8 => 6,
        DType::U8 => 7,
        DType::Bool => 8,
    }
}

fn dtype_from_code(c: u8) -> Result<DType> {
    Ok(match c {
        0 => DType::F64,
        1 => DType::F32,
        2 => DType::F16,
        3 => DType::I64,
        4 => DType::I32,
        5 => DType::I16,
        6 => DType::I8,
        7 => DType::U8,
        8 => DType::Bool,
        _ => return Err(model_err("packed model: unknown dtype code")),
    })
}

/// Bounds-checked little-endian cursor.
struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.data.len())
            .ok_or_else(|| model_err("packed model: truncated table"))?;
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Result<u64> {
        let mut a = [0u8; 8];
        a.copy_from_slice(self.take(8)?);
        Ok(u64::from_le_bytes(a))
    }
    fn usize(&mut self) -> Result<usize> {
        usize::try_from(self.u64()?).map_err(|_| model_err("packed model: offset exceeds usize"))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u16()? as usize;
        core::str::from_utf8(self.take(n)?)
            .map(ToString::to_string)
            .map_err(|_| model_err("packed model: name is not UTF-8"))
    }
}

fn header<'a>(file: &'a [u8], magic: &[u8; 4]) -> Result<Reader<'a>> {
    let mut r = Reader { data: file, pos: 0 };
    if r.take(4)? != magic {
        return Err(model_err("packed model: bad magic"));
    }
    if r.u32()? != VERSION {
        return Err(model_err("packed model: unsupported version"));
    }
    Ok(r)
}

/// A tensor table entry and the integer entries of a `ZJM1` file.
pub(super) type ZjmTables = (Vec<(String, TensorRef)>, Vec<(String, i64)>);

/// Parse the tables of a `ZJM1` file. Tensors come back as contiguous [`TensorRef`]s whose
/// `storage_offset` (in elements) indexes the file itself.
pub(super) fn parse_zjm(file: &[u8]) -> Result<ZjmTables> {
    let mut r = header(file, ZJM_MAGIC)?;
    let (nt, ni) = (r.u32()?, r.u32()?);
    if nt > MAX_ENTRIES || ni > MAX_ENTRIES {
        return Err(Error::LimitExceeded("packed model: too many entries"));
    }
    let mut tensors = Vec::new();
    for _ in 0..nt {
        let name = r.string()?;
        let dtype = dtype_from_code(r.u8()?)?;
        let rank = r.u8()? as usize;
        if rank > MAX_RANK {
            return Err(model_err("packed model: tensor rank above 8"));
        }
        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            shape.push(r.usize()?);
        }
        let (offset, len) = (r.usize()?, r.usize()?);
        let es = dtype.size();
        let numel = shape
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
            .and_then(|n| n.checked_mul(es))
            .ok_or_else(|| model_err("packed model: tensor size overflow"))?;
        let in_file = offset.checked_add(len).is_some_and(|e| e <= file.len());
        if numel != len || !offset.is_multiple_of(ALIGN) || !in_file {
            return Err(model_err(alloc::format!(
                "packed model: tensor `{name}` has an invalid extent"
            )));
        }
        let mut stride = alloc::vec![1usize; rank];
        for ax in (0..rank.saturating_sub(1)).rev() {
            stride[ax] = stride[ax + 1].saturating_mul(shape[ax + 1]);
        }
        tensors.push((
            name,
            TensorRef {
                storage_key: String::new(),
                dtype,
                storage_offset: offset / es,
                shape,
                stride,
            },
        ));
    }
    let mut ints = Vec::new();
    for _ in 0..ni {
        let name = r.string()?;
        ints.push((name, r.u64()? as i64));
    }
    Ok((tensors, ints))
}

fn pad(out: &mut Vec<u8>) {
    out.resize(out.len().next_multiple_of(ALIGN), 0);
}

fn put_str(out: &mut Vec<u8>, s: &str) -> Result<()> {
    let n = u16::try_from(s.len()).map_err(|_| model_err("packed model: name too long"))?;
    out.extend_from_slice(&n.to_le_bytes());
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

/// f32 tensors that keep f32 storage inside an f16 bundle. `vr_vec.c` is not a network weight
/// but the source of `gain_vector_log`: the common model rounds it to a Q7 integer per channel,
/// and an f16 rounding could move a value across one of those quantisation boundaries and shift
/// a channel's gain step. Keeping it f32 keeps the entropy stage bit-identical; it is a few
/// hundred bytes per common checkpoint.
const F16_KEEP_F32: &[&str] = &["vr_vec.c"];

/// Write the tensors `names` of `ck` (plus all of its integer entries) as a `ZJM1` file.
/// Tensor bytes are copied unchanged (strided views are made contiguous).
pub fn write_zjm(ck: &Checkpoint<'_>, names: &[String]) -> Result<Vec<u8>> {
    write_zjm_impl(ck, names, false)
}

/// `f16` variant of [`write_zjm`]: f32 tensors are stored as f16 ([`super::f16`], round to
/// nearest even), halving their bytes; integer tensors and `F16_KEEP_F32` are copied
/// unchanged.
pub fn write_zjm_f16(ck: &Checkpoint<'_>, names: &[String]) -> Result<Vec<u8>> {
    write_zjm_impl(ck, names, true)
}

fn write_zjm_impl(ck: &Checkpoint<'_>, names: &[String], f16: bool) -> Result<Vec<u8>> {
    let mut payloads = Vec::with_capacity(names.len());
    for name in names {
        let (dtype, shape, bytes) = ck.raw(name)?;
        if f16 && dtype == DType::F32 && !F16_KEEP_F32.contains(&name.as_str()) {
            let mut half = Vec::with_capacity(bytes.len() / 2);
            for c in bytes.as_chunks::<4>().0 {
                let h = super::f16::f32_to_f16(f32::from_le_bytes(*c));
                half.extend_from_slice(&h.to_le_bytes());
            }
            payloads.push((DType::F16, shape, half));
        } else {
            payloads.push((dtype, shape, bytes));
        }
    }
    // Table size first: offsets are absolute.
    let mut table = 16usize;
    for (name, (_, shape, _)) in names.iter().zip(&payloads) {
        table += 2 + name.len() + 2 + 8 * shape.len() + 16;
    }
    for (name, _) in ck.ints() {
        table += 2 + name.len() + 8;
    }
    let mut offset = table.next_multiple_of(ALIGN);
    let mut out = Vec::new();
    out.extend_from_slice(ZJM_MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(names.len() as u32).to_le_bytes());
    out.extend_from_slice(&(ck.ints().len() as u32).to_le_bytes());
    for (name, (dtype, shape, bytes)) in names.iter().zip(&payloads) {
        if shape.len() > MAX_RANK {
            return Err(model_err("packed model: tensor rank above 8"));
        }
        put_str(&mut out, name)?;
        out.push(dtype_code(*dtype));
        out.push(shape.len() as u8);
        for &d in shape {
            out.extend_from_slice(&(d as u64).to_le_bytes());
        }
        out.extend_from_slice(&(offset as u64).to_le_bytes());
        out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        offset = (offset + bytes.len()).next_multiple_of(ALIGN);
    }
    for (name, v) in ck.ints() {
        put_str(&mut out, name)?;
        out.extend_from_slice(&v.to_le_bytes());
    }
    debug_assert_eq!(out.len(), table);
    pad(&mut out);
    for (_, _, bytes) in &payloads {
        out.extend_from_slice(bytes);
        pad(&mut out);
    }
    Ok(out)
}

/// Write a `ZJB1` bundle of `(relative path, file bytes)` pairs. Files are usually `ZJM1`
/// checkpoints but any bytes work.
pub fn write_bundle(files: &[(String, Vec<u8>)], notice: &str) -> Result<Vec<u8>> {
    write_bundle_with(files, notice, ZJB_MAGIC)
}

/// `ZJB2` variant of [`write_bundle`]: same layout, different magic. The marker matters
/// because a bundle built of [`write_zjm_f16`] files is lossy (the f16 rounding) where `ZJB1`
/// is lossless — the magic is the only place that difference is signalled.
pub fn write_bundle_f16(files: &[(String, Vec<u8>)], notice: &str) -> Result<Vec<u8>> {
    write_bundle_with(files, notice, ZJB_F16_MAGIC)
}

fn write_bundle_with(
    files: &[(String, Vec<u8>)],
    notice: &str,
    magic: &[u8; 4],
) -> Result<Vec<u8>> {
    let mut table = 16 + notice.len();
    for (rel, _) in files {
        table += 2 + rel.len() + 16;
    }
    let mut offset = table.next_multiple_of(ALIGN);
    let mut out = Vec::new();
    out.extend_from_slice(magic);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(files.len() as u32).to_le_bytes());
    let n = u32::try_from(notice.len()).map_err(|_| model_err("bundle: notice too long"))?;
    out.extend_from_slice(&n.to_le_bytes());
    out.extend_from_slice(notice.as_bytes());
    for (rel, bytes) in files {
        put_str(&mut out, rel)?;
        out.extend_from_slice(&(offset as u64).to_le_bytes());
        out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        offset = (offset + bytes.len()).next_multiple_of(ALIGN);
    }
    pad(&mut out);
    for (_, bytes) in files {
        out.extend_from_slice(bytes);
        pad(&mut out);
    }
    Ok(out)
}

/// A `ZJB1` bundle held in memory, served as a [`crate::model::ModelSource`] without copying.
/// Several bundles can be merged into one source with [`PackedBundle::add`] (a page that needs a
/// second (model, operating point) pair fetches a second bundle).
#[derive(Clone, Debug, Default)]
pub struct PackedBundle {
    parts: Vec<Part>,
}

#[derive(Clone, Debug)]
struct Part {
    data: Vec<u8>,
    notice: core::ops::Range<usize>,
    /// (relative path, byte range in `data`), sorted by path.
    files: Vec<(String, core::ops::Range<usize>)>,
}

impl PackedBundle {
    pub fn new() -> Self {
        Self::default()
    }

    /// Parse a `ZJB1` / `ZJB2` / `ZJB3` file.
    pub fn parse(data: Vec<u8>) -> Result<Self> {
        let mut b = Self::new();
        b.add(data)?;
        Ok(b)
    }

    /// Add the files of another bundle (`ZJB1`, `ZJB2`, or `ZJB3`). A path already present keeps
    /// its first copy (bundles of the same model share the common checkpoints, byte for byte).
    pub fn add(&mut self, data: Vec<u8>) -> Result<()> {
        let magic = if data.starts_with(ZJB_MAGIC) {
            ZJB_MAGIC
        } else if data.starts_with(ZJB_F16_MAGIC) {
            ZJB_F16_MAGIC
        } else if data.starts_with(ZJB_MLZ_MAGIC) {
            ZJB_MLZ_MAGIC
        } else {
            return Err(model_err("packed model: bad magic"));
        };
        let mut r = header(&data, magic)?;
        let count = r.u32()?;
        if count > MAX_ENTRIES {
            return Err(Error::LimitExceeded("bundle: too many files"));
        }
        let notice_len = r.u32()? as usize;
        let notice = r.pos..r.pos + r.take(notice_len)?.len();
        if core::str::from_utf8(&data[notice.clone()]).is_err() {
            return Err(model_err("bundle: notice is not UTF-8"));
        }
        let mut files = Vec::new();
        for _ in 0..count {
            let rel = r.string()?;
            let (offset, len) = (r.usize()?, r.usize()?);
            let end = offset
                .checked_add(len)
                .filter(|&e| e <= data.len() && offset.is_multiple_of(ALIGN))
                .ok_or_else(|| {
                    model_err(alloc::format!("bundle: `{rel}` has an invalid extent"))
                })?;
            files.push((rel, offset..end));
        }
        files.sort_by(|a, b| a.0.cmp(&b.0));
        self.parts.push(Part {
            data,
            notice,
            files,
        });
        Ok(())
    }

    /// Relative paths of the files held.
    pub fn paths(&self) -> impl Iterator<Item = &str> {
        self.parts
            .iter()
            .flat_map(|p| p.files.iter().map(|(n, _)| n.as_str()))
    }

    pub fn contains(&self, rel: &str) -> bool {
        self.get(rel).is_some()
    }

    fn get(&self, rel: &str) -> Option<&[u8]> {
        self.parts.iter().find_map(|p| {
            let i = p
                .files
                .binary_search_by(|(n, _)| n.as_str().cmp(rel))
                .ok()?;
            Some(&p.data[p.files[i].1.clone()])
        })
    }

    /// The notice text of the first bundle added (the upstream licence of the weights).
    pub fn notice(&self) -> &str {
        self.parts
            .first()
            .and_then(|p| core::str::from_utf8(&p.data[p.notice.clone()]).ok())
            .unwrap_or("")
    }
}

impl crate::model::ModelSource for PackedBundle {
    fn read(&self, rel: &str) -> Result<Cow<'_, [u8]>> {
        self.get(rel)
            .map(Cow::Borrowed)
            .ok_or_else(|| Error::Model(alloc::format!("{rel}: not in the model bundle")))
    }
}

/// A [`crate::model::ModelSource`] wrapper that notes which tensors of which files the loaders
/// look up; [`Recorder::pack`] then writes exactly those into a `ZJB1` bundle.
#[cfg(feature = "std")]
pub struct Recorder<S> {
    inner: S,
    seen: std::sync::Mutex<
        alloc::collections::BTreeMap<String, alloc::collections::BTreeSet<String>>,
    >,
}

#[cfg(feature = "std")]
impl<S: crate::model::ModelSource> Recorder<S> {
    pub fn new(inner: S) -> Self {
        Self {
            inner,
            seen: Default::default(),
        }
    }

    /// Pack every file read so far, reduced to the tensors looked up in it. Tensors keep their
    /// file order.
    pub fn pack(&self, notice: &str) -> Result<Vec<u8>> {
        self.pack_impl(notice, false, false)
    }

    /// The `ZJB2` variant of [`Recorder::pack`]: float weights are stored as f16
    /// ([`write_zjm_f16`]) — half the bytes, lossy by the f16 rounding only.
    pub fn pack_f16(&self, notice: &str) -> Result<Vec<u8>> {
        self.pack_impl(notice, false, true)
    }

    /// The `ZJB3` variant of [`Recorder::pack`]: lossless `mlz`-compressed (`ZJM2` members using
    /// `zsplit_f32`/`bss2`/`zigzag` + `pivco`/`classic`), bit-identical to `ZJB1` and `.pth`.
    #[cfg(feature = "pack-mlz")]
    pub fn pack_mlz(&self, notice: &str) -> Result<Vec<u8>> {
        self.pack_impl(notice, true, false)
    }

    fn pack_impl(&self, notice: &str, mlz: bool, f16: bool) -> Result<Vec<u8>> {
        let seen = self
            .seen
            .lock()
            .map_err(|_| model_err("recorder poisoned"))?;
        let mut files = Vec::new();
        for (rel, names) in seen.iter() {
            let file = self.inner.read(rel)?;
            let ck = Checkpoint::parse(&file)?;
            let ordered: Vec<String> = ck
                .tensor_names()
                .filter(|n| names.contains(*n))
                .map(ToString::to_string)
                .collect();
            let zjm = if mlz {
                #[cfg(feature = "pack-mlz")]
                {
                    write_zjm_mlz(&ck, &ordered)?
                }
                #[cfg(not(feature = "pack-mlz"))]
                {
                    unreachable!("pack_mlz requires the `pack-mlz` feature")
                }
            } else if f16 {
                write_zjm_f16(&ck, &ordered)?
            } else {
                write_zjm(&ck, &ordered)?
            };
            files.push((rel.clone(), zjm));
        }
        if mlz {
            #[cfg(feature = "pack-mlz")]
            {
                write_bundle_mlz(&files, notice)
            }
            #[cfg(not(feature = "pack-mlz"))]
            {
                unreachable!("pack_mlz requires the `pack-mlz` feature")
            }
        } else if f16 {
            write_bundle_f16(&files, notice)
        } else {
            write_bundle(&files, notice)
        }
    }
}

/// Parse the tables of a `ZJM2` (`mlz`-compressed lossless) checkpoint. Returns the standard
/// `ZjmTables` plus per-tensor `(offset, stored_len)` extents inside `file`.
pub(super) fn parse_zjm_mlz(file: &[u8]) -> Result<(ZjmTables, Vec<(usize, usize)>)> {
    let mut r = header(file, ZJM_MLZ_MAGIC)?;
    let (nt, ni) = (r.u32()?, r.u32()?);
    if nt > MAX_ENTRIES || ni > MAX_ENTRIES {
        return Err(Error::LimitExceeded("packed model: too many entries"));
    }
    let mut tensors = Vec::new();
    let mut extents = Vec::new();
    for _ in 0..nt {
        let name = r.string()?;
        let dtype = dtype_from_code(r.u8()?)?;
        let rank = r.u8()? as usize;
        if rank > MAX_RANK {
            return Err(model_err("packed model: tensor rank above 8"));
        }
        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            shape.push(r.usize()?);
        }
        let (offset, stored_len) = (r.usize()?, r.usize()?);
        let es = dtype.size();
        let raw_bytes = shape
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
            .and_then(|n| n.checked_mul(es))
            .ok_or_else(|| model_err("packed model: tensor size overflow"))?;
        if raw_bytes > MAX_MLZ_TENSOR_BYTES {
            return Err(Error::LimitExceeded(
                "packed model: ZJM2 tensor exceeds 256 MiB limit",
            ));
        }
        let in_file = offset
            .checked_add(stored_len)
            .is_some_and(|e| e <= file.len());
        if stored_len == 0 || !offset.is_multiple_of(ALIGN) || !in_file {
            return Err(model_err(alloc::format!(
                "packed model: ZJM2 tensor `{name}` has an invalid extent"
            )));
        }
        let mut stride = alloc::vec![1usize; rank];
        for ax in (0..rank.saturating_sub(1)).rev() {
            stride[ax] = stride[ax + 1].saturating_mul(shape[ax + 1]);
        }
        tensors.push((
            name,
            TensorRef {
                storage_key: String::new(),
                dtype,
                storage_offset: 0,
                shape,
                stride,
            },
        ));
        extents.push((offset, stored_len));
    }
    let mut ints = Vec::new();
    for _ in 0..ni {
        let name = r.string()?;
        ints.push((name, r.u64()? as i64));
    }
    Ok(((tensors, ints), extents))
}

fn alloc_zeroed_buf(len: usize) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| Error::LimitExceeded("out of memory decoding ZJM2 tensor"))?;
    v.resize(len, 0);
    Ok(v)
}

fn map_mlz_err(e: mlz::Error) -> Error {
    match e {
        mlz::Error::AllocationFailed
        | mlz::Error::OutputLimitExceeded { .. }
        | mlz::Error::BlockSizeLimitExceeded { .. } => {
            Error::LimitExceeded("mlz decode limit or OOM")
        }
        mlz::Error::UnsupportedFeature(msg) | mlz::Error::InvalidConfig(msg) => model_err(msg),
        _ => model_err("packed model: corrupt mlz payload"),
    }
}

fn decode_zjm2_plane(
    r: &mut Reader<'_>,
    expected_len: usize,
    pv_dec: &mut mlz::pivco::FramedDecoder,
) -> Result<Vec<u8>> {
    let codec = r.u8()?;
    match codec {
        ZJM2_PLANE_RAW => {
            let sl = r.take(expected_len)?;
            let mut out = Vec::new();
            out.try_reserve_exact(expected_len)
                .map_err(|_| Error::LimitExceeded("out of memory decoding ZJM2 plane"))?;
            out.extend_from_slice(sl);
            Ok(out)
        }
        ZJM2_PLANE_PIVCO => {
            let wire_len = r.u32()? as usize;
            let wire = r.take(wire_len)?;
            let mut out = alloc_zeroed_buf(expected_len)?;
            pv_dec.set_limits(
                mlz::Limits::new()
                    .with_max_output_size(Some(expected_len as u64))
                    .with_max_expansion_ratio(None),
            );
            let outcome = pv_dec
                .decode_into(wire, &mut out, None)
                .map_err(|e| map_mlz_err(*e.error()))?;
            if outcome.output_written() != expected_len {
                return Err(model_err("packed model: ZJM2 pivco plane length mismatch"));
            }
            Ok(out)
        }
        ZJM2_PLANE_CLASSIC => {
            let n_blocks = r.u32()? as usize;
            let mut out = alloc_zeroed_buf(expected_len)?;
            let mut off = 0usize;
            for _ in 0..n_blocks {
                let raw_len = r.u32()? as usize;
                let wire_len = r.u32()? as usize;
                let wire = r.take(wire_len)?;
                let end = off
                    .checked_add(raw_len)
                    .filter(|&e| e <= expected_len)
                    .ok_or_else(|| model_err("packed model: ZJM2 classic block overflow"))?;
                let dec = mlz::ClassicDecoder::new().with_limits(
                    mlz::Limits::new()
                        .with_max_block_size(mlz::MAX_BLOCK_SIZE)
                        .with_max_output_size(Some(raw_len as u64)),
                );
                let outcome = dec
                    .decode_into(wire, &mut out[off..end], None)
                    .map_err(map_mlz_err)?;
                if outcome.output_written() != raw_len {
                    return Err(model_err("packed model: ZJM2 classic short decode"));
                }
                off = end;
            }
            if off != expected_len {
                return Err(model_err(
                    "packed model: ZJM2 classic plane length mismatch",
                ));
            }
            Ok(out)
        }
        _ => Err(model_err("packed model: unknown ZJM2 plane codec")),
    }
}

/// Decode a single compressed tensor payload from a `ZJM2` checkpoint into its exact
/// little-endian row-major bytes (bit-identical to `ZJM1`).
pub(super) fn decode_zjm2_tensor(dtype: DType, numel: usize, payload: &[u8]) -> Result<Vec<u8>> {
    use mlz::ext::transforms::{
        BytePlaneOrder, bss2_decode_planes, bss4_decode, bss8_decode, zigzag_decode_i8,
        zigzag_decode_i32, zigzag_decode_i64, zjoin_f32,
    };

    let raw_len = numel
        .checked_mul(dtype.size())
        .ok_or_else(|| model_err("packed model: tensor size overflow"))?;
    if raw_len > MAX_MLZ_TENSOR_BYTES {
        return Err(Error::LimitExceeded(
            "packed model: ZJM2 tensor exceeds 256 MiB limit",
        ));
    }
    let mut r = Reader {
        data: payload,
        pos: 0,
    };
    let mode = r.u8()?;
    let mut pv_dec = mlz::pivco::FramedDecoder::new();
    let out = match (dtype, mode) {
        (_, ZJM2_MODE_RAW) => {
            let sl = r.take(raw_len)?;
            let mut v = Vec::new();
            v.try_reserve_exact(raw_len)
                .map_err(|_| Error::LimitExceeded("out of memory decoding ZJM2 tensor"))?;
            v.extend_from_slice(sl);
            v
        }
        (DType::F32, ZJM2_MODE_ZSPLIT_F32) => {
            let p0 = decode_zjm2_plane(&mut r, numel, &mut pv_dec)?;
            let p1 = decode_zjm2_plane(&mut r, numel, &mut pv_dec)?;
            let p2 = decode_zjm2_plane(&mut r, numel, &mut pv_dec)?;
            let p3 = decode_zjm2_plane(&mut r, numel, &mut pv_dec)?;
            let mut dst = alloc_zeroed_buf(raw_len)?;
            zjoin_f32(&p0, &p1, &p2, &p3, &mut dst).map_err(map_mlz_err)?;
            dst
        }
        (DType::F16, ZJM2_MODE_BSS2_F16) => {
            let hi = decode_zjm2_plane(&mut r, numel, &mut pv_dec)?;
            let lo = decode_zjm2_plane(&mut r, numel, &mut pv_dec)?;
            let mut dst = alloc_zeroed_buf(raw_len)?;
            bss2_decode_planes([&hi, &lo], &mut dst, BytePlaneOrder::MsbFirst)
                .map_err(map_mlz_err)?;
            dst
        }
        (DType::I8, ZJM2_MODE_ZIGZAG_I8) => {
            let zz = decode_zjm2_plane(&mut r, raw_len, &mut pv_dec)?;
            let mut dst = alloc_zeroed_buf(raw_len)?;
            zigzag_decode_i8(&zz, &mut dst).map_err(map_mlz_err)?;
            dst
        }
        (DType::I32, ZJM2_MODE_ZZ_BSS4_I32) => {
            let bss = decode_zjm2_plane(&mut r, raw_len, &mut pv_dec)?;
            let mut zz = alloc_zeroed_buf(raw_len)?;
            bss4_decode(&bss, &mut zz, BytePlaneOrder::LsbFirst).map_err(map_mlz_err)?;
            let mut dst = alloc_zeroed_buf(raw_len)?;
            zigzag_decode_i32(&zz, &mut dst).map_err(map_mlz_err)?;
            dst
        }
        (DType::I64, ZJM2_MODE_ZZ_BSS8_I64) => {
            let bss = decode_zjm2_plane(&mut r, raw_len, &mut pv_dec)?;
            let mut zz = alloc_zeroed_buf(raw_len)?;
            bss8_decode(&bss, &mut zz, BytePlaneOrder::LsbFirst).map_err(map_mlz_err)?;
            let mut dst = alloc_zeroed_buf(raw_len)?;
            zigzag_decode_i64(&zz, &mut dst).map_err(map_mlz_err)?;
            dst
        }
        _ => return Err(model_err("packed model: invalid ZJM2 mode for dtype")),
    };
    if r.pos != payload.len() {
        return Err(model_err("packed model: trailing bytes in ZJM2 tensor"));
    }
    Ok(out)
}

#[cfg(feature = "pack-mlz")]
fn encode_zjm2_plane(
    src: &[u8],
    pv_enc: &mut mlz::pivco::FramedEncoder,
    classic_enc: &mut mlz::BlockEncoder,
) -> Result<Vec<u8>> {
    // 1. Candidate: Framed PivCo (auto-chunking, table reuse, Shaper, RLE/raw bypass)
    let pv_wire = pv_enc
        .encode_to_vec(src, None)
        .map_err(|e| map_mlz_err(*e.error()))?;
    let mut cand_pv = Vec::with_capacity(5 + pv_wire.len());
    cand_pv.push(ZJM2_PLANE_PIVCO);
    cand_pv.extend_from_slice(&(pv_wire.len() as u32).to_le_bytes());
    cand_pv.extend_from_slice(&pv_wire);

    // 2. Candidate: Classic Ultra LZ77 (wins huge on sparse/repetitive integer planes)
    let mut cand_cl = Vec::new();
    cand_cl.push(ZJM2_PLANE_CLASSIC);
    let n_blocks = src.len().div_ceil(mlz::MAX_BLOCK_SIZE);
    cand_cl.extend_from_slice(&(n_blocks as u32).to_le_bytes());
    for blk in src.chunks(mlz::MAX_BLOCK_SIZE) {
        let wire = classic_enc
            .encode_to_vec(blk, None)
            .map_err(|e| map_mlz_err(*e.error()))?;
        cand_cl.extend_from_slice(&(blk.len() as u32).to_le_bytes());
        cand_cl.extend_from_slice(&(wire.len() as u32).to_le_bytes());
        cand_cl.extend_from_slice(&wire);
    }

    let raw_len = 1 + src.len();
    if cand_pv.len() <= cand_cl.len() && cand_pv.len() < raw_len {
        Ok(cand_pv)
    } else if cand_cl.len() < raw_len {
        Ok(cand_cl)
    } else {
        let mut raw = Vec::with_capacity(raw_len);
        raw.push(ZJM2_PLANE_RAW);
        raw.extend_from_slice(src);
        Ok(raw)
    }
}

#[cfg(feature = "pack-mlz")]
fn encode_zjm2_tensor(
    dtype: DType,
    raw: &[u8],
    pv_enc: &mut mlz::pivco::FramedEncoder,
    classic_enc: &mut mlz::BlockEncoder,
) -> Result<Vec<u8>> {
    use mlz::ext::transforms::{
        BytePlaneOrder, bss2_encode, bss4_encode, bss8_encode, zigzag_encode_i8, zigzag_encode_i32,
        zigzag_encode_i64, zsplit_f32,
    };

    let mut cand = Vec::new();
    match dtype {
        DType::F32 if raw.len() >= 256 => {
            let n = raw.len() / 4;
            let mut p0 = alloc::vec![0u8; n];
            let mut p1 = alloc::vec![0u8; n];
            let mut p2 = alloc::vec![0u8; n];
            let mut p3 = alloc::vec![0u8; n];
            zsplit_f32(raw, &mut p0, &mut p1, &mut p2, &mut p3).map_err(map_mlz_err)?;
            cand.push(ZJM2_MODE_ZSPLIT_F32);
            for p in [&p0, &p1, &p2, &p3] {
                cand.extend_from_slice(&encode_zjm2_plane(p, pv_enc, classic_enc)?);
            }
        }
        DType::F16 if raw.len() >= 256 => {
            let n = raw.len() / 2;
            let mut bss = alloc::vec![0u8; raw.len()];
            bss2_encode(raw, &mut bss, BytePlaneOrder::MsbFirst).map_err(map_mlz_err)?;
            cand.push(ZJM2_MODE_BSS2_F16);
            cand.extend_from_slice(&encode_zjm2_plane(&bss[..n], pv_enc, classic_enc)?);
            cand.extend_from_slice(&encode_zjm2_plane(&bss[n..], pv_enc, classic_enc)?);
        }
        DType::I8 if raw.len() >= 64 => {
            let mut zz = alloc::vec![0u8; raw.len()];
            zigzag_encode_i8(raw, &mut zz).map_err(map_mlz_err)?;
            cand.push(ZJM2_MODE_ZIGZAG_I8);
            cand.extend_from_slice(&encode_zjm2_plane(&zz, pv_enc, classic_enc)?);
        }
        DType::I32 if raw.len() >= 64 => {
            let mut zz = alloc::vec![0u8; raw.len()];
            zigzag_encode_i32(raw, &mut zz).map_err(map_mlz_err)?;
            let mut bss = alloc::vec![0u8; raw.len()];
            bss4_encode(&zz, &mut bss, BytePlaneOrder::LsbFirst).map_err(map_mlz_err)?;
            cand.push(ZJM2_MODE_ZZ_BSS4_I32);
            cand.extend_from_slice(&encode_zjm2_plane(&bss, pv_enc, classic_enc)?);
        }
        DType::I64 if raw.len() >= 64 => {
            let mut zz = alloc::vec![0u8; raw.len()];
            zigzag_encode_i64(raw, &mut zz).map_err(map_mlz_err)?;
            let mut bss = alloc::vec![0u8; raw.len()];
            bss8_encode(&zz, &mut bss, BytePlaneOrder::LsbFirst).map_err(map_mlz_err)?;
            cand.push(ZJM2_MODE_ZZ_BSS8_I64);
            cand.extend_from_slice(&encode_zjm2_plane(&bss, pv_enc, classic_enc)?);
        }
        _ => {}
    }

    if !cand.is_empty() && cand.len() < 1 + raw.len() {
        Ok(cand)
    } else {
        let mut fallback = Vec::with_capacity(1 + raw.len());
        fallback.push(ZJM2_MODE_RAW);
        fallback.extend_from_slice(raw);
        Ok(fallback)
    }
}

/// Write the tensors `names` of `ck` (plus all of its integer entries) as a lossless
/// `mlz`-compressed `ZJM2` checkpoint (bit-identical to `ZJM1` on read).
#[cfg(feature = "pack-mlz")]
pub fn write_zjm_mlz(ck: &Checkpoint<'_>, names: &[String]) -> Result<Vec<u8>> {
    let mut pv_enc = mlz::pivco::FramedEncoder::with_config(
        mlz::pivco::FramedConfig::new().with_shape_tables(true),
    );
    let mut classic_enc = mlz::BlockEncoder::new(mlz::Level::Ultra);

    let mut payloads = Vec::with_capacity(names.len());
    for name in names {
        let (dtype, shape, bytes) = ck.raw(name)?;
        let enc = encode_zjm2_tensor(dtype, &bytes, &mut pv_enc, &mut classic_enc)?;
        payloads.push((dtype, shape, enc));
    }

    let mut table = 16usize;
    for (name, (_, shape, _)) in names.iter().zip(&payloads) {
        table += 2 + name.len() + 2 + 8 * shape.len() + 16;
    }
    for (name, _) in ck.ints() {
        table += 2 + name.len() + 8;
    }
    let mut offset = table.next_multiple_of(ALIGN);
    let mut out = Vec::new();
    out.extend_from_slice(ZJM_MLZ_MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(names.len() as u32).to_le_bytes());
    out.extend_from_slice(&(ck.ints().len() as u32).to_le_bytes());
    for (name, (dtype, shape, bytes)) in names.iter().zip(&payloads) {
        if shape.len() > MAX_RANK {
            return Err(model_err("packed model: tensor rank above 8"));
        }
        put_str(&mut out, name)?;
        out.push(dtype_code(*dtype));
        out.push(shape.len() as u8);
        for &d in shape {
            out.extend_from_slice(&(d as u64).to_le_bytes());
        }
        out.extend_from_slice(&(offset as u64).to_le_bytes());
        out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        offset = (offset + bytes.len()).next_multiple_of(ALIGN);
    }
    for (name, v) in ck.ints() {
        put_str(&mut out, name)?;
        out.extend_from_slice(&v.to_le_bytes());
    }
    debug_assert_eq!(out.len(), table);
    pad(&mut out);
    for (_, _, bytes) in &payloads {
        out.extend_from_slice(bytes);
        pad(&mut out);
    }
    Ok(out)
}

/// `ZJB3` variant of [`write_bundle`]: lossless `mlz`-compressed bundle containing `ZJM2` members.
#[cfg(feature = "pack-mlz")]
pub fn write_bundle_mlz(files: &[(String, Vec<u8>)], notice: &str) -> Result<Vec<u8>> {
    write_bundle_with(files, notice, ZJB_MLZ_MAGIC)
}

#[cfg(feature = "std")]
impl<S: crate::model::ModelSource> crate::model::ModelSource for Recorder<S> {
    fn read(&self, rel: &str) -> Result<Cow<'_, [u8]>> {
        self.inner.read(rel)
    }

    fn accessed(&self, rel: &str, tensors: &[String]) {
        if let Ok(mut seen) = self.seen.lock() {
            seen.entry(rel.to_string())
                .or_default()
                .extend(tensors.iter().cloned());
        }
    }
}

#[cfg(all(test, feature = "pack-mlz"))]
mod mlz_tests {
    use super::*;
    use crate::model::ModelSource;

    fn make_synthetic_zjm1() -> Vec<u8> {
        let mut f32_bytes = Vec::new();
        for i in 0..4096usize {
            let v = ((i as f32) * 0.017).sin() * 0.125;
            f32_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut f16_bytes = Vec::new();
        for i in 0..2048usize {
            let h = (((i & 1) as u16) << 15)
                | ((12 + (i % 5) as u16) << 10)
                | ((i * 29) & 0x3ff) as u16;
            f16_bytes.extend_from_slice(&h.to_le_bytes());
        }
        let mut i8_bytes = Vec::new();
        for i in 0..2048usize {
            i8_bytes.push((((i % 19) as i8) - 9) as u8);
        }
        let mut i32_bytes = Vec::new();
        for i in 0..1024usize {
            let v: i32 = if i % 8 == 0 { (i as i32) - 512 } else { 0 };
            i32_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut i64_bytes = Vec::new();
        for i in 0..512usize {
            let v: i64 = if i % 6 == 0 { (i as i64) - 200 } else { 0 };
            i64_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut tiny_bytes = Vec::new();
        for v in [1.5f32, -0.25, 0.0] {
            tiny_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let items: Vec<(&str, DType, Vec<usize>, Vec<u8>)> = alloc::vec![
            ("conv.w_f32", DType::F32, alloc::vec![64, 64], f32_bytes),
            ("conv.w_f16", DType::F16, alloc::vec![32, 64], f16_bytes),
            ("hyper.w_i8", DType::I8, alloc::vec![32, 64], i8_bytes),
            ("freqs_i32", DType::I32, alloc::vec![1024], i32_bytes),
            ("table_i64", DType::I64, alloc::vec![512], i64_bytes),
            ("vr_vec.c", DType::F32, alloc::vec![3], tiny_bytes),
        ];
        let ints: [(&str, i64); 2] = [("epoch", 42), ("is_quantized", 1)];

        let mut table = 16usize;
        for (nm, _, sh, _) in &items {
            table += 2 + nm.len() + 2 + 8 * sh.len() + 16;
        }
        for (nm, _) in &ints {
            table += 2 + nm.len() + 8;
        }
        let mut off = table.next_multiple_of(ALIGN);
        let mut out = Vec::new();
        out.extend_from_slice(ZJM_MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(items.len() as u32).to_le_bytes());
        out.extend_from_slice(&(ints.len() as u32).to_le_bytes());
        for (nm, dt, sh, b) in &items {
            put_str(&mut out, nm).unwrap();
            out.push(dtype_code(*dt));
            out.push(sh.len() as u8);
            for &d in sh {
                out.extend_from_slice(&(d as u64).to_le_bytes());
            }
            out.extend_from_slice(&(off as u64).to_le_bytes());
            out.extend_from_slice(&(b.len() as u64).to_le_bytes());
            off = (off + b.len()).next_multiple_of(ALIGN);
        }
        for (nm, v) in &ints {
            put_str(&mut out, nm).unwrap();
            out.extend_from_slice(&v.to_le_bytes());
        }
        pad(&mut out);
        for (_, _, _, b) in &items {
            out.extend_from_slice(b);
            pad(&mut out);
        }
        out
    }

    #[test]
    fn zjm2_and_zjb3_lossless_roundtrip_and_merge() {
        let zjm1_bytes = make_synthetic_zjm1();
        let ck1 = Checkpoint::parse(&zjm1_bytes).unwrap();
        let names: Vec<String> = ck1.tensor_names().map(ToString::to_string).collect();
        let zjm2_bytes = write_zjm_mlz(&ck1, &names).unwrap();
        assert!(
            zjm2_bytes.len() < zjm1_bytes.len(),
            "expected ZJM2 compression: {} vs {}",
            zjm2_bytes.len(),
            zjm1_bytes.len()
        );
        let ck2 = Checkpoint::parse(&zjm2_bytes).unwrap();
        assert_eq!(ck1.ints(), ck2.ints());
        for nm in &names {
            let (dt1, sh1, b1) = ck1.raw(nm).unwrap();
            let (dt2, sh2, b2) = ck2.raw(nm).unwrap();
            assert_eq!(dt1, dt2, "{nm}");
            assert_eq!(sh1, sh2, "{nm}");
            assert_eq!(b1, b2, "{nm}: ZJM2 bytes differ from ZJM1");
        }

        // Bundle ZJB3 and merge with ZJB1.
        let zjb3 = write_bundle_mlz(&[(String::from("a.pth"), zjm2_bytes)], "notice").unwrap();
        let zjb1 = write_bundle(&[(String::from("b.pth"), zjm1_bytes)], "notice").unwrap();
        let mut merged = PackedBundle::parse(zjb3).unwrap();
        merged.add(zjb1).unwrap();
        assert_eq!(merged.paths().count(), 2);
        let a_bytes = merged.read("a.pth").unwrap();
        let b_bytes = merged.read("b.pth").unwrap();
        let a_ck = Checkpoint::parse(&a_bytes).unwrap();
        let b_ck = Checkpoint::parse(&b_bytes).unwrap();
        assert_eq!(
            a_ck.raw("conv.w_f32").unwrap(),
            b_ck.raw("conv.w_f32").unwrap()
        );
    }

    #[test]
    fn zjm2_and_zjb3_reject_damaged_inputs() {
        let zjm1_bytes = make_synthetic_zjm1();
        let ck1 = Checkpoint::parse(&zjm1_bytes).unwrap();
        let names: Vec<String> = ck1.tensor_names().map(ToString::to_string).collect();
        let zjm2 = write_zjm_mlz(&ck1, &names).unwrap();

        // Truncated ZJM2 rejected on parse.
        assert!(Checkpoint::parse(&zjm2[..zjm2.len() - 64]).is_err());

        // Corrupt mode tag and plane codec inside the first tensor (`conv.w_f32`).
        let ((_, _), extents) = parse_zjm_mlz(&zjm2).unwrap();
        let (off0, len0) = extents[0];
        assert!(len0 > 16);

        let mut bad_mode = zjm2.clone();
        bad_mode[off0] = 0xff;
        assert!(
            Checkpoint::parse(&bad_mode)
                .unwrap()
                .raw("conv.w_f32")
                .is_err()
        );

        let mut bad_plane = zjm2.clone();
        bad_plane[off0 + 1] = 0xff;
        assert!(
            Checkpoint::parse(&bad_plane)
                .unwrap()
                .raw("conv.w_f32")
                .is_err()
        );

        // Corrupt PivCo chunk count / header bytes so decompression rejects it.
        let mut bad_hdr = zjm2.clone();
        bad_hdr[off0 + 2..off0 + 10].fill(0xff);
        assert!(
            Checkpoint::parse(&bad_hdr)
                .unwrap()
                .raw("conv.w_f32")
                .is_err()
        );

        // Bad version on ZJB3 rejected.
        let mut zjb3 = write_bundle_mlz(&[(String::from("a.pth"), zjm1_bytes)], "n").unwrap();
        zjb3[4] = 9;
        assert!(PackedBundle::parse(zjb3).is_err());
        assert!(PackedBundle::parse(b"ZJB3".to_vec()).is_err());
    }
}
