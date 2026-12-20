//! Pure-Rust `.oxf` (Oxide-Flash) packed MoE expert format, versions 1 and 2.
//!
//! The format is designed for 4096-byte `O_DIRECT` NVMe bursts. Experts are
//! fused: the gate, up, and down tensors of one expert become a single
//! page-aligned block. Within a layer experts are written in the greedy
//! co-activation order from a [`SavedProfile`], so experts that the router
//! selects together sit physically adjacent on disk and can be read back with
//! one sequential io_uring operation instead of `3 * k` scattered reads.
//!
//! Version 2 extends every slot with the explicit GGML tensor type of each
//! fused tensor plus a per-slot flag byte, and adds a header flag word. Version
//! 1 files (28-byte slots, no flags) are still read back: their slots inherit
//! the layer's native tensor types.
//!
//! Layout:
//!
//! ```text
//! 0..4096          header (magic, geometry, flags, slot-table location)
//! table_offset     slot table, one packed OxfSlot per (layer_idx, expert_id)
//!                  in expert-id order; each slot records the expert's
//!                  physical `slot_index`, offset, and tensor types
//!                  (28 bytes per slot in v1, 32 bytes in v2)
//! data_offset      first 4096-byte boundary after the slot table;
//!                  one page-aligned fused block per expert
//! ```

use crate::gguf::{align_up, FileSlice, GgufModel};
use crate::profile::SavedProfile;
use crate::quant::{
    qk_for_ttype, requantize_matrix_streaming, row_bytes_for, TTYPE_IQ2_S, TTYPE_IQ3_S,
    TTYPE_Q2_K, TTYPE_Q3_K,
};
use anyhow::{anyhow, bail, Context, Result};
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::{Duration, Instant};

pub const OXF_MAGIC: [u8; 4] = *b"OXF1";
pub const OXF_VERSION_V1: u32 = 1;
pub const OXF_VERSION_V2: u32 = 2;
pub const OXF_VERSION: u32 = OXF_VERSION_V2;
pub const OXF_PAGE_SIZE: u32 = 4096;
/// Serialized header size; the rest of the first page is zero padding.
pub const OXF_HEADER_SIZE: u64 = OXF_PAGE_SIZE as u64;
/// Packed on-disk size of one v1 [`OxfSlot`] (no tensor types or flags).
pub const OXF_SLOT_SIZE_V1: u64 = 28;
/// Packed on-disk size of one v2 [`OxfSlot`].
pub const OXF_SLOT_SIZE_V2: u64 = 32;
/// Packed on-disk size of one [`OxfSlot`] written by this build.
pub const OXF_SLOT_SIZE: u64 = OXF_SLOT_SIZE_V2;
/// Sentinel tensor type used only when decoding v1 slots: inherit the layer's
/// native GGML tensor type instead of an explicitly stored one.
pub const OXF_TTYPE_INHERIT: u8 = 0xFF;
/// Header flag: every slot's tensors match the layer's native tensor types.
pub const OXF_FLAG_ALL_NATIVE: u32 = 1 << 0;
/// Slot flag: the expert is not part of the hot set.
#[allow(dead_code)]
pub const OXF_SLOT_FLAG_COLD: u8 = 1 << 0;
/// Reusable streaming buffer for `pack_oxf` (bounded memory).
const COPY_BUF_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColdQuant {
    Iq3S,
    Q3K,
    Q2K,
    Iq2S,
}

impl ColdQuant {
    pub fn ttype(&self) -> u32 {
        match self {
            ColdQuant::Iq3S => TTYPE_IQ3_S,
            ColdQuant::Q3K => TTYPE_Q3_K,
            ColdQuant::Q2K => TTYPE_Q2_K,
            ColdQuant::Iq2S => TTYPE_IQ2_S,
        }
    }
}

impl std::fmt::Display for ColdQuant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ColdQuant::Iq3S => "iq3_s",
            ColdQuant::Q3K => "q3_k",
            ColdQuant::Q2K => "q2_k",
            ColdQuant::Iq2S => "iq2_s",
        })
    }
}

impl std::str::FromStr for ColdQuant {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "iq3_s" => Ok(ColdQuant::Iq3S),
            "q3_k" => Ok(ColdQuant::Q3K),
            "q2_k" => Ok(ColdQuant::Q2K),
            "iq2_s" => Ok(ColdQuant::Iq2S),
            other => Err(format!(
                "invalid cold quant '{other}' (expected iq3_s, q3_k, q2_k, or iq2_s)"
            )),
        }
    }
}

#[derive(Debug, Clone)]
pub struct PackPolicy {
    pub cold_quant: Option<ColdQuant>,
    pub hot_mass_frac: f64,
    pub native_first_layers: u32,
    pub quantize_down: bool,
}

impl Default for PackPolicy {
    fn default() -> Self {
        Self {
            cold_quant: None,
            hot_mass_frac: 0.80,
            native_first_layers: 4,
            quantize_down: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MixedPrecisionReport {
    pub cold_quant: ColdQuant,
    pub hot_mass_frac: f64,
    pub native_first_layers: u32,
    pub quantize_down: bool,
    pub hot_experts: u64,
    pub cold_experts: u64,
    pub unprofiled_experts: u64,
    pub router_mass_preserved_pct: f64,
    pub native_payload_bytes: u64,
    pub mixed_payload_bytes: u64,
    pub native_padded_bytes: u64,
    pub mixed_padded_bytes: u64,
}

impl MixedPrecisionReport {
    pub fn format_summary(&self) -> String {
        let payload_saved = self
            .native_payload_bytes
            .saturating_sub(self.mixed_payload_bytes);
        let payload_saved_pct = if self.native_payload_bytes > 0 {
            payload_saved as f64 * 100.0 / self.native_payload_bytes as f64
        } else {
            0.0
        };
        let padded_saved = self
            .native_padded_bytes
            .saturating_sub(self.mixed_padded_bytes);
        let padded_saved_pct = if self.native_padded_bytes > 0 {
            padded_saved as f64 * 100.0 / self.native_padded_bytes as f64
        } else {
            0.0
        };
        format!(
            "mixed-precision report:\n  \
             cold_quant: {}\n  \
             hot_mass_frac: {:.3}\n  \
             native_first_layers: {}\n  \
             quantize_down: {}\n  \
             hot_experts: {}\n  \
             cold_experts: {}\n  \
             unprofiled_experts: {}\n  \
             router_mass_preserved_pct: {:.2}\n  \
             native_payload_bytes: {}\n  \
             mixed_payload_bytes: {}\n  \
             payload_saved_bytes: {} ({:.2}%)\n  \
             native_padded_bytes: {}\n  \
             mixed_padded_bytes: {}\n  \
             padded_saved_bytes: {} ({:.2}%)",
            self.cold_quant,
            self.hot_mass_frac,
            self.native_first_layers,
            self.quantize_down,
            self.hot_experts,
            self.cold_experts,
            self.unprofiled_experts,
            self.router_mass_preserved_pct,
            self.native_payload_bytes,
            self.mixed_payload_bytes,
            payload_saved,
            payload_saved_pct,
            self.native_padded_bytes,
            self.mixed_padded_bytes,
            padded_saved,
            padded_saved_pct,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OxfHeader {
    pub version: u32,
    pub page_size: u32,
    pub first_layer: u32,
    pub num_layers: u32,
    pub expert_count: u32,
    pub expert_used_count: u32,
    pub table_offset: u64,
    pub table_entries: u64,
    /// Version 2 flag word; always zero in v1 files.
    pub flags: u32,
}

impl OxfHeader {
    /// Packed on-disk slot size implied by the file version.
    pub fn slot_size(&self) -> Result<u64> {
        match self.version {
            OXF_VERSION_V1 => Ok(OXF_SLOT_SIZE_V1),
            OXF_VERSION_V2 => Ok(OXF_SLOT_SIZE_V2),
            other => bail!(
                "unsupported .oxf version {other} (expected {OXF_VERSION_V1} or {OXF_VERSION_V2})"
            ),
        }
    }

    /// True when every slot's tensors match the layer's native tensor types.
    ///
    /// Version 1 files have no per-slot tensor types, so they are always
    /// considered all-native.
    #[allow(dead_code)]
    pub fn is_all_native(&self) -> bool {
        self.version == OXF_VERSION_V1 || (self.flags & OXF_FLAG_ALL_NATIVE) != 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OxfSlot {
    /// 4096-byte-aligned byte offset of the fused expert block.
    pub offset: u64,
    pub gate_len: u32,
    pub up_len: u32,
    pub down_len: u32,
    /// `gate_len + up_len + down_len` rounded up to 4096 bytes.
    pub padded_len: u32,
    /// Physical position of the expert inside its layer.
    pub slot_index: u32,
    /// GGML tensor type of the fused gate tensor, or [`OXF_TTYPE_INHERIT`].
    pub gate_ttype: u8,
    /// GGML tensor type of the fused up tensor, or [`OXF_TTYPE_INHERIT`].
    pub up_ttype: u8,
    /// GGML tensor type of the fused down tensor, or [`OXF_TTYPE_INHERIT`].
    pub down_ttype: u8,
    /// Per-slot flags ([`OXF_SLOT_FLAG_COLD`]).
    pub flags: u8,
}

impl OxfSlot {
    /// Real tensor payload bytes, excluding page padding.
    pub fn payload_len(&self) -> u64 {
        self.gate_len as u64 + self.up_len as u64 + self.down_len as u64
    }

    #[allow(dead_code)]
    pub fn resolved_gate_ttype(&self, native: u32) -> u32 {
        if self.gate_ttype == OXF_TTYPE_INHERIT {
            native
        } else {
            self.gate_ttype as u32
        }
    }

    #[allow(dead_code)]
    pub fn resolved_up_ttype(&self, native: u32) -> u32 {
        if self.up_ttype == OXF_TTYPE_INHERIT {
            native
        } else {
            self.up_ttype as u32
        }
    }

    #[allow(dead_code)]
    pub fn resolved_down_ttype(&self, native: u32) -> u32 {
        if self.down_ttype == OXF_TTYPE_INHERIT {
            native
        } else {
            self.down_ttype as u32
        }
    }

    /// True when all three fused tensors use their layer's native tensor types.
    #[allow(dead_code)]
    pub fn is_native(&self, native_gate: u32, native_up: u32, native_down: u32) -> bool {
        self.resolved_gate_ttype(native_gate) == native_gate
            && self.resolved_up_ttype(native_up) == native_up
            && self.resolved_down_ttype(native_down) == native_down
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OxfPackStats {
    pub first_layer: u32,
    pub num_layers: u32,
    pub experts: u64,
    pub bytes_written: u64,
    pub elapsed: Duration,
    pub mb_per_sec: f64,
    pub report: Option<MixedPrecisionReport>,
}

#[derive(Debug, Clone)]
pub struct OxfFile {
    pub header: OxfHeader,
    pub slots: Vec<OxfSlot>,
    pub file_size: u64,
}

impl OxfFile {
    /// Read and validate the header and slot table of an `.oxf` file.
    pub fn open_header(path: &Path) -> Result<Self> {
        let mut file = File::open(path)
            .with_context(|| format!("failed to open .oxf file {}", path.display()))?;
        let file_size = file
            .metadata()
            .with_context(|| format!("failed to stat .oxf file {}", path.display()))?
            .len();

        let mut page = vec![0u8; OXF_HEADER_SIZE as usize];
        file.read_exact(&mut page)
            .with_context(|| format!("failed to read .oxf header {}", path.display()))?;
        let header = decode_header(&page)
            .with_context(|| format!("invalid .oxf header in {}", path.display()))?;

        if header.version != OXF_VERSION && header.version != OXF_VERSION_V1 {
            bail!(
                "unsupported .oxf version {} (expected {} or {})",
                header.version,
                OXF_VERSION_V1,
                OXF_VERSION_V2
            );
        }
        let slot_size = header.slot_size()?;
        if header.page_size != OXF_PAGE_SIZE {
            bail!(
                "unsupported .oxf page size {} (expected {})",
                header.page_size,
                OXF_PAGE_SIZE
            );
        }
        let expected_entries = (header.num_layers as u64)
            .checked_mul(header.expert_count as u64)
            .ok_or_else(|| anyhow!("slot table entry count overflow"))?;
        if expected_entries != header.table_entries {
            bail!(
                ".oxf header table_entries {} does not match num_layers * expert_count = {}",
                header.table_entries,
                expected_entries
            );
        }
        if header.table_offset < OXF_HEADER_SIZE {
            bail!(
                ".oxf slot table offset {} overlaps the header",
                header.table_offset
            );
        }
        let table_bytes = header
            .table_entries
            .checked_mul(slot_size)
            .ok_or_else(|| anyhow!("slot table size overflow"))?;
        let table_end = header
            .table_offset
            .checked_add(table_bytes)
            .ok_or_else(|| anyhow!("slot table end overflow"))?;
        if table_end > file_size {
            bail!(
                ".oxf slot table [{}..{}) exceeds file size {}",
                header.table_offset,
                table_end,
                file_size
            );
        }

        let mut table = vec![0u8; table_bytes as usize];
        file.seek(SeekFrom::Start(header.table_offset))
            .with_context(|| format!("failed to seek .oxf slot table {}", path.display()))?;
        file.read_exact(&mut table)
            .with_context(|| format!("failed to read .oxf slot table {}", path.display()))?;

        let mut slots = Vec::with_capacity(header.table_entries as usize);
        for chunk in table.chunks_exact(slot_size as usize) {
            let slot = decode_slot(chunk, header.version);
            if slot.offset % OXF_PAGE_SIZE as u64 != 0 {
                bail!(".oxf slot offset {} is not page aligned", slot.offset);
            }
            if slot.padded_len as u64 % OXF_PAGE_SIZE as u64 != 0 {
                bail!(
                    ".oxf slot padded length {} is not page aligned",
                    slot.padded_len
                );
            }
            if slot.payload_len() > slot.padded_len as u64 {
                bail!(
                    ".oxf slot payload length {} exceeds padded length {}",
                    slot.payload_len(),
                    slot.padded_len
                );
            }
            let end = slot
                .offset
                .checked_add(slot.padded_len as u64)
                .ok_or_else(|| anyhow!(".oxf slot end overflow"))?;
            if end > file_size {
                bail!(
                    ".oxf slot [{}..{}) exceeds file size {}",
                    slot.offset,
                    end,
                    file_size
                );
            }
            if header.version == OXF_VERSION_V2
                && (slot.gate_ttype == OXF_TTYPE_INHERIT
                    || slot.up_ttype == OXF_TTYPE_INHERIT
                    || slot.down_ttype == OXF_TTYPE_INHERIT)
            {
                bail!(
                    ".oxf v2 slot at offset {} has an inherit tensor type (0xFF)",
                    slot.offset
                );
            }
            slots.push(slot);
        }

        Ok(Self {
            header,
            slots,
            file_size,
        })
    }

    /// Slot for a model layer and expert id, independent of physical order.
    pub fn slot(&self, layer: u32, expert: u32) -> Option<&OxfSlot> {
        if expert >= self.header.expert_count {
            return None;
        }
        let layer_idx = layer.checked_sub(self.header.first_layer)?;
        if layer_idx >= self.header.num_layers {
            return None;
        }
        let index = layer_idx as u64 * self.header.expert_count as u64 + expert as u64;
        self.slots.get(index as usize)
    }

    /// True when every slot of `layer` uses the given native tensor types.
    ///
    /// Returns `false` for layers outside the file and when any expert's fused
    /// tensor types differ from the native ones (mixed-precision slots).
    #[allow(dead_code)]
    pub fn is_layer_uniform_native(
        &self,
        layer: u32,
        native_gate: u32,
        native_up: u32,
        native_down: u32,
    ) -> bool {
        let Some(layer_idx) = layer.checked_sub(self.header.first_layer) else {
            return false;
        };
        if layer_idx >= self.header.num_layers {
            return false;
        }
        let Some(start) = (layer_idx as usize).checked_mul(self.header.expert_count as usize) else {
            return false;
        };
        let Some(end) = start.checked_add(self.header.expert_count as usize) else {
            return false;
        };
        let Some(slots) = self.slots.get(start..end) else {
            return false;
        };
        slots
            .iter()
            .all(|slot| slot.is_native(native_gate, native_up, native_down))
    }
}

/// Merge adjacent or near-adjacent slices into larger sequential reads.
///
/// Slices are sorted by offset; a slice is merged into its predecessor when
/// `next.offset <= cur_end + max_gap_bytes`. Zero-length slices are dropped.
/// With `max_gap_bytes = 0` this fuses exactly adjacent experts.
pub fn coalesce_slices(mut slices: Vec<FileSlice>, max_gap_bytes: u64) -> Vec<FileSlice> {
    slices.retain(|slice| slice.len > 0);
    slices.sort_by_key(|slice| slice.offset);

    let mut merged: Vec<FileSlice> = Vec::with_capacity(slices.len());
    for slice in slices {
        if let Some(last) = merged.last_mut() {
            let cur_end = last.offset.saturating_add(last.len);
            if last.shard_index == slice.shard_index
                && slice.offset <= cur_end.saturating_add(max_gap_bytes)
            {
                let next_end = slice.offset.saturating_add(slice.len);
                last.len = next_end.max(cur_end) - last.offset;
                continue;
            }
        }
        merged.push(slice);
    }
    merged
}

fn put_u32(buf: &mut [u8], offset: usize, value: u32) {
    buf[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(buf: &mut [u8], offset: usize, value: u64) {
    buf[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn get_u32(buf: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(buf[offset..offset + 4].try_into().expect("u32 slice"))
}

fn get_u64(buf: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(buf[offset..offset + 8].try_into().expect("u64 slice"))
}

fn encode_header(header: &OxfHeader) -> Vec<u8> {
    let mut page = vec![0u8; OXF_HEADER_SIZE as usize];
    page[0..4].copy_from_slice(&OXF_MAGIC);
    put_u32(&mut page, 4, header.version);
    put_u32(&mut page, 8, header.page_size);
    put_u32(&mut page, 12, header.first_layer);
    put_u32(&mut page, 16, header.num_layers);
    put_u32(&mut page, 20, header.expert_count);
    put_u32(&mut page, 24, header.expert_used_count);
    put_u64(&mut page, 28, header.table_offset);
    put_u64(&mut page, 36, header.table_entries);
    put_u32(&mut page, 44, header.flags);
    page
}

fn decode_header(page: &[u8]) -> Result<OxfHeader> {
    if page.len() < OXF_HEADER_SIZE as usize {
        bail!(".oxf header is truncated");
    }
    if page[0..4] != OXF_MAGIC {
        bail!("not an .oxf file: bad magic {:?}", &page[0..4]);
    }
    Ok(OxfHeader {
        version: get_u32(page, 4),
        page_size: get_u32(page, 8),
        first_layer: get_u32(page, 12),
        num_layers: get_u32(page, 16),
        expert_count: get_u32(page, 20),
        expert_used_count: get_u32(page, 24),
        table_offset: get_u64(page, 28),
        table_entries: get_u64(page, 36),
        flags: get_u32(page, 44),
    })
}

fn encode_slot(slot: &OxfSlot) -> [u8; OXF_SLOT_SIZE_V2 as usize] {
    let mut buf = [0u8; OXF_SLOT_SIZE_V2 as usize];
    put_u64(&mut buf, 0, slot.offset);
    put_u32(&mut buf, 8, slot.gate_len);
    put_u32(&mut buf, 12, slot.up_len);
    put_u32(&mut buf, 16, slot.down_len);
    put_u32(&mut buf, 20, slot.padded_len);
    put_u32(&mut buf, 24, slot.slot_index);
    buf[28] = slot.gate_ttype;
    buf[29] = slot.up_ttype;
    buf[30] = slot.down_ttype;
    buf[31] = slot.flags;
    buf
}

/// Decode one slot. Version 1 slots are 28 bytes and carry no tensor types, so
/// they inherit the layer's native types; version 2 slots add four bytes.
fn decode_slot(buf: &[u8], version: u32) -> OxfSlot {
    let mut slot = OxfSlot {
        offset: get_u64(buf, 0),
        gate_len: get_u32(buf, 8),
        up_len: get_u32(buf, 12),
        down_len: get_u32(buf, 16),
        padded_len: get_u32(buf, 20),
        slot_index: get_u32(buf, 24),
        gate_ttype: OXF_TTYPE_INHERIT,
        up_ttype: OXF_TTYPE_INHERIT,
        down_ttype: OXF_TTYPE_INHERIT,
        flags: 0,
    };
    if version == OXF_VERSION_V2 {
        slot.gate_ttype = buf[28];
        slot.up_ttype = buf[29];
        slot.down_ttype = buf[30];
        slot.flags = buf[31];
    }
    slot
}

fn copy_range(
    src: &mut File,
    dst: &mut impl Write,
    offset: u64,
    len: u64,
    buf: &mut [u8],
) -> Result<()> {
    src.seek(SeekFrom::Start(offset))
        .with_context(|| format!("failed to seek source at {offset}"))?;
    let mut remaining = len;
    while remaining > 0 {
        let chunk = remaining.min(buf.len() as u64) as usize;
        src.read_exact(&mut buf[..chunk])
            .with_context(|| format!("failed to read {chunk} bytes at {}", offset + len - remaining))?;
        dst.write_all(&buf[..chunk]).context("failed to write .oxf data")?;
        remaining -= chunk as u64;
    }
    Ok(())
}

/// Open (once) and return the GGUF shard that owns `shard_index`.
///
/// `shard_paths` is empty for callers that build a model without going through
/// [`crate::gguf::load`], so fall back to the primary `gguf_path`.
fn shard_file<'a>(
    files: &'a mut Vec<Option<File>>,
    model: &GgufModel,
    gguf_path: &Path,
    shard_index: u32,
) -> Result<&'a mut File> {
    let idx = shard_index as usize;
    if files.len() <= idx {
        files.resize_with(idx + 1, || None);
    }
    if files[idx].is_none() {
        let path = model
            .shard_paths
            .get(idx)
            .map(|p| p.as_path())
            .unwrap_or(gguf_path);
        let file = File::open(path)
            .with_context(|| format!("failed to open source GGUF {}", path.display()))?;
        files[idx] = Some(file);
    }
    Ok(files[idx].as_mut().expect("shard file was just opened"))
}

fn write_padding(dst: &mut impl Write, bytes: u64) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let zeros = [0u8; OXF_PAGE_SIZE as usize];
    let mut remaining = bytes;
    while remaining > 0 {
        let chunk = remaining.min(zeros.len() as u64) as usize;
        dst.write_all(&zeros[..chunk])
            .context("failed to write .oxf padding")?;
        remaining -= chunk as u64;
    }
    Ok(())
}

fn permutation_for_layer(
    layer: u32,
    expert_count: u32,
    profile: Option<&SavedProfile>,
) -> Result<Vec<u32>> {
    let Some(profile) = profile else {
        return Ok((0..expert_count).collect());
    };
    let Some(perm) = profile.perms.get(&layer) else {
        return Ok((0..expert_count).collect());
    };
    if perm.len() != expert_count as usize {
        bail!(
            "profile layer {layer} permutation has {} entries, expected {expert_count}",
            perm.len()
        );
    }
    let mut seen = vec![false; expert_count as usize];
    for &expert in perm {
        if expert >= expert_count {
            bail!("profile layer {layer} permutation contains out-of-range expert {expert}");
        }
        if seen[expert as usize] {
            bail!("profile layer {layer} permutation repeats expert {expert}");
        }
        seen[expert as usize] = true;
    }
    Ok(perm.clone())
}

/// Look up a layer's native gate/up/down GGML tensor types from the GGUF
/// tensor table. Version 2 slots store these explicitly.
fn native_layer_ttypes(model: &GgufModel, layer: u32) -> Result<(u8, u8, u8)> {
    let lookup = |suffix: &str| -> Result<u8> {
        let name = format!("blk.{layer}.{suffix}");
        let tensor = model
            .tensors
            .iter()
            .find(|tensor| tensor.name == name)
            .ok_or_else(|| anyhow!("missing GGUF tensor {name}"))?;
        if tensor.ttype >= OXF_TTYPE_INHERIT as u32 {
            bail!(
                "GGUF tensor {name} has unsupported tensor type {}",
                tensor.ttype
            );
        }
        Ok(tensor.ttype as u8)
    };
    Ok((
        lookup("ffn_gate_exps.weight")?,
        lookup("ffn_up_exps.weight")?,
        lookup("ffn_down_exps.weight")?,
    ))
}

fn source_row_bytes_for(ttype: u32, n_per_row: usize) -> Result<usize> {
    match ttype {
        0 => n_per_row
            .checked_mul(4)
            .ok_or_else(|| anyhow!("F32 source row size overflow")),
        1 => n_per_row
            .checked_mul(2)
            .ok_or_else(|| anyhow!("F16 source row size overflow")),
        _ => row_bytes_for(ttype, n_per_row),
    }
}

fn layer_expert_dims(model: &GgufModel, layer: u32) -> Result<(usize, usize)> {
    let gate_name = format!("blk.{layer}.ffn_gate_exps.weight");
    let gate = model
        .tensors
        .iter()
        .find(|tensor| tensor.name == gate_name)
        .ok_or_else(|| anyhow!("missing GGUF tensor {gate_name}"))?;
    if gate.dims.len() < 2 {
        bail!("GGUF tensor {gate_name} has fewer than 2 dimensions");
    }
    let hidden_dim = usize::try_from(gate.dims[0])
        .with_context(|| format!("{gate_name} hidden dimension {} does not fit usize", gate.dims[0]))?;
    let inter_dim = usize::try_from(gate.dims[1])
        .with_context(|| format!("{gate_name} inter dimension {} does not fit usize", gate.dims[1]))?;

    let down_name = format!("blk.{layer}.ffn_down_exps.weight");
    let down = model
        .tensors
        .iter()
        .find(|tensor| tensor.name == down_name)
        .ok_or_else(|| anyhow!("missing GGUF tensor {down_name}"))?;
    if down.dims.len() < 2 || down.dims[0] != gate.dims[1] || down.dims[1] != gate.dims[0] {
        bail!(
            "GGUF tensor {down_name} dims {:?} do not match {gate_name} dims {:?}",
            down.dims,
            gate.dims
        );
    }
    Ok((hidden_dim, inter_dim))
}

fn cold_target(
    cold_ttype: u32,
    cold_qk: usize,
    nrows: usize,
    n_per_row: usize,
    src_row_bytes: usize,
) -> Result<Option<(u8, u32)>> {
    if n_per_row % cold_qk != 0 {
        return Ok(None);
    }
    let dst_row_bytes = row_bytes_for(cold_ttype, n_per_row)?;
    if dst_row_bytes >= src_row_bytes {
        return Ok(None);
    }
    let dst_len = nrows
        .checked_mul(dst_row_bytes)
        .ok_or_else(|| anyhow!("cold tensor byte length overflow"))?;
    let dst_len = u32::try_from(dst_len)
        .with_context(|| format!("cold tensor of {dst_len} bytes is too large"))?;
    Ok(Some((cold_ttype as u8, dst_len)))
}

fn read_exact_at(src: &mut File, offset: u64, buf: &mut [u8]) -> Result<()> {
    src.seek(SeekFrom::Start(offset))
        .with_context(|| format!("failed to seek source at {offset}"))?;
    src.read_exact(buf)
        .with_context(|| format!("failed to read {} bytes at {offset}", buf.len()))?;
    Ok(())
}

/// Pack the routed experts of the trailing `layers` transformer blocks into a
/// new `.oxf` file.
///
/// Experts are streamed with a single reusable ~4 MiB buffer, so packing a
/// multi-GiB model never spikes RAM. When a profile is supplied, each layer's
/// experts are written in the profile's greedy co-activation permutation so
/// co-activated experts land next to each other on disk.
pub fn pack_oxf(
    model: &GgufModel,
    gguf_path: &Path,
    out_path: &Path,
    layers: usize,
    profile: Option<&SavedProfile>,
) -> Result<OxfPackStats> {
    pack_oxf_with_policy(
        model,
        gguf_path,
        out_path,
        layers,
        profile,
        &PackPolicy::default(),
    )
}

/// Pack routed experts into an `.oxf` v2 file using profile-guided
/// mixed-precision policy.
pub fn pack_oxf_with_policy(
    model: &GgufModel,
    gguf_path: &Path,
    out_path: &Path,
    layers: usize,
    profile: Option<&SavedProfile>,
    policy: &PackPolicy,
) -> Result<OxfPackStats> {
    if policy.cold_quant.is_some() && profile.is_none() {
        bail!("--cold-quant requires --profile-file (Profile v2 with router mass)");
    }
    let expert_count = model.info.expert_count;
    if expert_count == 0 {
        bail!("model has no MoE experts (expert_count is 0)");
    }
    if model.info.block_count == 0 {
        bail!("model has block_count == 0");
    }
    let layers = layers.min(model.info.block_count as usize);
    if layers == 0 {
        bail!("layers must be greater than zero");
    }
    let start_layer = model.info.block_count - layers as u32;
    let active_layers: Vec<u32> = (start_layer..model.info.block_count)
        .filter(|&layer| model.experts.has_layer(layer))
        .collect();
    if active_layers.is_empty() {
        bail!("no routed MoE layers found in the last {layers} layers");
    }
    for pair in active_layers.windows(2) {
        if pair[1] != pair[0] + 1 {
            bail!(
                "routed MoE layers are not contiguous ({} then {})",
                pair[0],
                pair[1]
            );
        }
    }
    let first_layer = active_layers[0];
    let num_layers = active_layers.len() as u32;

    if let Some(profile) = profile {
        if profile.expert_count != expert_count {
            bail!(
                "profile expert_count {} does not match model expert_count {expert_count}",
                profile.expert_count
            );
        }
    }

    // Plan every slot before touching the data region: offsets depend only on
    // tensor lengths, which the GGUF layout already knows.
    let table_offset = OXF_HEADER_SIZE;
    let table_entries = num_layers as u64 * expert_count as u64;
    let table_bytes = table_entries
        .checked_mul(OXF_SLOT_SIZE)
        .ok_or_else(|| anyhow!("slot table size overflow"))?;
    let data_offset = align_up(table_offset + table_bytes, OXF_PAGE_SIZE as u64)?;

    struct LayerPlan {
        layer: u32,
        order: Vec<u32>,
        slots: Vec<OxfSlot>,
        native_ttypes: [u8; 3],
        dims: Option<(usize, usize)>,
    }

    let cold_quant = policy.cold_quant;
    let cold_ttype = cold_quant.map(|quant| quant.ttype());
    let cold_qk = match cold_ttype {
        Some(ttype) => Some(
            qk_for_ttype(ttype)
                .ok_or_else(|| anyhow!("cold quantization type {ttype} has no block size"))?,
        ),
        None => None,
    };

    let mut plans: Vec<LayerPlan> = Vec::with_capacity(num_layers as usize);
    let mut cursor = data_offset;
    let mut any_compressed = false;
    let mut hot_experts = 0u64;
    let mut cold_experts = 0u64;
    let mut unprofiled_experts = 0u64;
    let mut native_payload_bytes = 0u64;
    let mut mixed_payload_bytes = 0u64;
    let mut native_padded_bytes = 0u64;
    let mut mixed_padded_bytes = 0u64;
    let mut total_router_mass = 0.0f64;
    let mut preserved_router_mass = 0.0f64;

    for &layer in &active_layers {
        let order = permutation_for_layer(layer, expert_count, profile)?;
        let (gate_ttype, up_ttype, down_ttype) = native_layer_ttypes(model, layer)?;
        let native_ttypes = [gate_ttype, up_ttype, down_ttype];
        let dims = if cold_quant.is_some() {
            Some(layer_expert_dims(model, layer)?)
        } else {
            None
        };
        let dims_rows = match dims {
            Some((hidden_dim, inter_dim)) => Some((
                hidden_dim,
                inter_dim,
                source_row_bytes_for(gate_ttype as u32, hidden_dim)?,
                source_row_bytes_for(up_ttype as u32, hidden_dim)?,
                source_row_bytes_for(down_ttype as u32, inter_dim)?,
            )),
            None => None,
        };

        let mut native_layer = cold_quant.is_none() || layer < policy.native_first_layers;
        let mut hot_set: HashSet<u32> = HashSet::new();
        if cold_quant.is_some() && !native_layer {
            let prof = profile.expect("profile checked when cold_quant is set");
            let has_stats = prof.expert_stats.keys().any(|(l, _)| *l == layer);
            let has_perm = prof.perms.contains_key(&layer);
            if !has_stats && !has_perm {
                unprofiled_experts += expert_count as u64;
                native_layer = true;
            } else {
                hot_set = prof
                    .hot_experts_by_mass(layer, policy.hot_mass_frac)
                    .into_iter()
                    .collect();
            }
        }

        if cold_quant.is_some() {
            if let Some(prof) = profile {
                for ((l, _), (_count, mass)) in &prof.expert_stats {
                    if *l == layer {
                        total_router_mass += mass.max(0.0);
                    }
                }
            }
        }

        // Table rows are indexed by expert id; `slot_index` records where the
        // expert physically lives inside the layer's data region.
        let placeholder = OxfSlot {
            offset: 0,
            gate_len: 0,
            up_len: 0,
            down_len: 0,
            padded_len: 0,
            slot_index: 0,
            gate_ttype,
            up_ttype,
            down_ttype,
            flags: 0,
        };
        let mut slots = vec![placeholder; expert_count as usize];
        for (slot_index, &expert) in order.iter().enumerate() {
            let slices = model
                .experts
                .expert_slices(layer, expert)
                .ok_or_else(|| anyhow!("missing expert slices for layer {layer}, expert {expert}"))?;
            let original_total = slices.total_len();
            let gate_len = u32::try_from(slices.gate.len)
                .with_context(|| format!("gate tensor of {layer}/{expert} is too large"))?;
            let up_len = u32::try_from(slices.up.len)
                .with_context(|| format!("up tensor of {layer}/{expert} is too large"))?;
            let down_len = u32::try_from(slices.down.len)
                .with_context(|| format!("down tensor of {layer}/{expert} is too large"))?;

            let mut dst_gate_ttype = gate_ttype;
            let mut dst_up_ttype = up_ttype;
            let mut dst_down_ttype = down_ttype;
            let mut dst_gate_len = gate_len;
            let mut dst_up_len = up_len;
            let mut dst_down_len = down_len;

            let is_native = native_layer || hot_set.contains(&expert);
            if !is_native {
                let target_ttype = cold_ttype.expect("cold ttype set for cold experts");
                let target_qk = cold_qk.expect("cold qk set for cold experts");
                let (hidden_dim, inter_dim, gate_src_row_bytes, up_src_row_bytes, down_src_row_bytes) =
                    dims_rows.expect("cold dims set for cold experts");
                if let Some((ttype, len)) = cold_target(
                    target_ttype,
                    target_qk,
                    inter_dim,
                    hidden_dim,
                    gate_src_row_bytes,
                )? {
                    dst_gate_ttype = ttype;
                    dst_gate_len = len;
                }
                if let Some((ttype, len)) = cold_target(
                    target_ttype,
                    target_qk,
                    inter_dim,
                    hidden_dim,
                    up_src_row_bytes,
                )? {
                    dst_up_ttype = ttype;
                    dst_up_len = len;
                }
                if policy.quantize_down {
                    if let Some((ttype, len)) = cold_target(
                        target_ttype,
                        target_qk,
                        hidden_dim,
                        inter_dim,
                        down_src_row_bytes,
                    )? {
                        dst_down_ttype = ttype;
                        dst_down_len = len;
                    }
                }
            }

            let changed = dst_gate_ttype != gate_ttype
                || dst_up_ttype != up_ttype
                || dst_down_ttype != down_ttype;
            if cold_quant.is_some() {
                if changed {
                    cold_experts += 1;
                    any_compressed = true;
                } else {
                    hot_experts += 1;
                }
                if !changed {
                    if let Some(prof) = profile {
                        if let Some((_count, mass)) = prof.expert_stats.get(&(layer, expert)) {
                            preserved_router_mass += mass.max(0.0);
                        }
                    }
                }
            }
            let flags = if changed { OXF_SLOT_FLAG_COLD } else { 0 };
            let mixed_total =
                dst_gate_len as u64 + dst_up_len as u64 + dst_down_len as u64;
            let padded = align_up(mixed_total, OXF_PAGE_SIZE as u64)?;
            let padded_len = u32::try_from(padded)
                .with_context(|| format!("expert block of {padded} bytes is too large"))?;
            let native_padded = align_up(original_total, OXF_PAGE_SIZE as u64)?;
            native_payload_bytes += original_total;
            mixed_payload_bytes += mixed_total;
            native_padded_bytes += native_padded;
            mixed_padded_bytes += padded;

            slots[expert as usize] = OxfSlot {
                offset: cursor,
                gate_len: dst_gate_len,
                up_len: dst_up_len,
                down_len: dst_down_len,
                padded_len,
                slot_index: slot_index as u32,
                gate_ttype: dst_gate_ttype,
                up_ttype: dst_up_ttype,
                down_ttype: dst_down_ttype,
                flags,
            };
            cursor = cursor
                .checked_add(padded)
                .ok_or_else(|| anyhow!(".oxf data region size overflow"))?;
        }
        plans.push(LayerPlan {
            layer,
            order,
            slots,
            native_ttypes,
            dims,
        });
    }
    let total_bytes = cursor;

    let start = Instant::now();
    let out = File::create(out_path)
        .with_context(|| format!("failed to create .oxf file {}", out_path.display()))?;
    let mut writer = BufWriter::with_capacity(1024 * 1024, out);

    let header = OxfHeader {
        version: OXF_VERSION_V2,
        page_size: OXF_PAGE_SIZE,
        first_layer,
        num_layers,
        expert_count,
        expert_used_count: model.info.expert_used_count,
        table_offset,
        table_entries,
        flags: if any_compressed {
            0
        } else {
            OXF_FLAG_ALL_NATIVE
        },
    };
    writer
        .write_all(&encode_header(&header))
        .context("failed to write .oxf header")?;
    for plan in &plans {
        for slot in &plan.slots {
            writer
                .write_all(&encode_slot(slot))
                .context("failed to write .oxf slot table")?;
        }
    }
    // Pad the gap between the end of the slot table and the page-aligned data
    // region so the first expert block starts exactly at `data_offset`.
    write_padding(&mut writer, data_offset - (table_offset + table_bytes))?;

    // Stream expert tensors in slot order, fusing gate + up + down. Shard
    // files are opened lazily and cached so split GGUFs are read from the
    // right file without reopening per tensor.
    let mut shard_files: Vec<Option<File>> = Vec::new();
    let mut buf = vec![0u8; COPY_BUF_BYTES];
    let mut raw_tensor_buf: Vec<u8> = Vec::new();
    let mut quant_buf: Vec<u8> = Vec::new();
    let mut experts = 0u64;
    for plan in &plans {
        for &expert in &plan.order {
            let slices = model
                .experts
                .expert_slices(plan.layer, expert)
                .ok_or_else(|| {
                    anyhow!(
                        "missing expert slices for layer {}, expert {expert}",
                        plan.layer
                    )
                })?;
            let slot = &plan.slots[expert as usize];
            let dst_lengths = [slot.gate_len, slot.up_len, slot.down_len];
            let dst_ttypes = [slot.gate_ttype, slot.up_ttype, slot.down_ttype];
            let src_slices = slices.as_array();
            for idx in 0..3 {
                let slice = src_slices[idx];
                let src_ttype = plan.native_ttypes[idx] as u32;
                let dst_ttype = dst_ttypes[idx] as u32;
                let expected_dst_len = dst_lengths[idx] as u64;
                if dst_ttype == src_ttype {
                    let src = shard_file(
                        &mut shard_files,
                        model,
                        gguf_path,
                        slice.shard_index,
                    )?;
                    copy_range(src, &mut writer, slice.offset, slice.len, &mut buf)?;
                } else {
                    let (hidden_dim, inter_dim) = plan
                        .dims
                        .ok_or_else(|| anyhow!("missing layer dimensions for requantization"))?;
                    let (nrows, n_per_row) = if idx == 2 {
                        (hidden_dim, inter_dim)
                    } else {
                        (inter_dim, hidden_dim)
                    };
                    let src = shard_file(
                        &mut shard_files,
                        model,
                        gguf_path,
                        slice.shard_index,
                    )?;
                    let raw_len = usize::try_from(slice.len)
                        .context("expert tensor length does not fit usize")?;
                    raw_tensor_buf.resize(raw_len, 0);
                    read_exact_at(src, slice.offset, &mut raw_tensor_buf)?;
                    quant_buf.clear();
                    let written = requantize_matrix_streaming(
                        src_ttype,
                        dst_ttype,
                        &raw_tensor_buf,
                        nrows,
                        n_per_row,
                        &mut quant_buf,
                    )?;
                    if quant_buf.len() as u64 != expected_dst_len
                        || written as u64 != expected_dst_len
                    {
                        bail!(
                            "requantized tensor length {} (reported {written}) does not match expected {expected_dst_len}",
                            quant_buf.len()
                        );
                    }
                    writer
                        .write_all(&quant_buf)
                        .context("failed to write requantized expert tensor")?;
                }
            }
            let padded = slot.padded_len as u64;
            write_padding(&mut writer, padded - slot.payload_len())?;
            experts += 1;
        }
    }
    writer.flush().context("failed to flush .oxf file")?;
    drop(writer);

    let elapsed = start.elapsed();
    let secs = elapsed.as_secs_f64();
    let mb_per_sec = if secs > 0.0 {
        total_bytes as f64 / 1e6 / secs
    } else {
        0.0
    };

    let report = match policy.cold_quant {
        Some(cold_quant) => {
            let router_mass_preserved_pct = if total_router_mass > 0.0 {
                (preserved_router_mass / total_router_mass * 100.0).clamp(0.0, 100.0)
            } else {
                0.0
            };
            Some(MixedPrecisionReport {
                cold_quant,
                hot_mass_frac: policy.hot_mass_frac,
                native_first_layers: policy.native_first_layers,
                quantize_down: policy.quantize_down,
                hot_experts,
                cold_experts,
                unprofiled_experts,
                router_mass_preserved_pct,
                native_payload_bytes,
                mixed_payload_bytes,
                native_padded_bytes,
                mixed_padded_bytes,
            })
        }
        None => None,
    };

    Ok(OxfPackStats {
        first_layer,
        num_layers,
        experts,
        bytes_written: total_bytes,
        elapsed,
        mb_per_sec,
        report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "oxide-flash-oxf-{}-{}.tmp",
            std::process::id(),
            name
        ))
    }

    #[test]
    fn coalesce_merges_adjacent_and_keeps_distant_slices() {
        let slices = vec![
            FileSlice { offset: 0, len: 4096, shard_index: 0 },
            FileSlice { offset: 4096, len: 4096, shard_index: 0 },
            FileSlice { offset: 8192, len: 4096, shard_index: 0 },
            FileSlice { offset: 65536, len: 4096, shard_index: 0 },
        ];
        let merged = coalesce_slices(slices.clone(), 0);
        assert_eq!(
            merged,
            vec![
                FileSlice { offset: 0, len: 12288, shard_index: 0 },
                FileSlice { offset: 65536, len: 4096, shard_index: 0 },
            ]
        );

        // A non-zero gap budget fuses near-adjacent slices too.
        let merged_gap = coalesce_slices(slices, 65536 - 12288);
        assert_eq!(
            merged_gap,
            vec![FileSlice {
                offset: 0,
                len: 65536 + 4096, shard_index: 0 }]
        );

        // Sorting happens before merging, and empty slices are dropped.
        let unsorted = vec![
            FileSlice { offset: 8192, len: 0, shard_index: 0 },
            FileSlice { offset: 4096, len: 4096, shard_index: 0 },
            FileSlice { offset: 0, len: 4096, shard_index: 0 },
        ];
        assert_eq!(
            coalesce_slices(unsorted, 0),
            vec![FileSlice { offset: 0, len: 8192, shard_index: 0 }]
        );
        assert!(coalesce_slices(Vec::new(), 0).is_empty());
    }

    /// Write a minimal GGUF v3 file with two MoE layers, four experts per
    /// layer and 8-byte gate/up/down tensors per expert.
    fn write_test_gguf(path: &Path) {
        const EXPERTS: u32 = 4;
        const LAYERS: u32 = 2;
        const TENSOR_LEN: u64 = 8;
        const ALIGNMENT: u64 = 32;

        let mut out = Vec::new();
        let put_u32 = |out: &mut Vec<u8>, v: u32| out.extend_from_slice(&v.to_le_bytes());
        let put_u64 = |out: &mut Vec<u8>, v: u64| out.extend_from_slice(&v.to_le_bytes());
        let put_str = |out: &mut Vec<u8>, s: &str| {
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        };

        out.extend_from_slice(b"GGUF");
        put_u32(&mut out, 3);
        put_u64(&mut out, (LAYERS * 3) as u64); // tensor count
        put_u64(&mut out, 6); // metadata count

        put_str(&mut out, "general.architecture");
        put_u32(&mut out, 8); // string
        put_str(&mut out, "testmoe");

        for (key, value) in [
            ("testmoe.block_count", LAYERS),
            ("testmoe.expert_count", EXPERTS),
            ("testmoe.expert_used_count", 2),
            ("testmoe.embedding_length", 16),
        ] {
            put_str(&mut out, key);
            put_u32(&mut out, 4); // u32
            put_u32(&mut out, value);
        }

        put_str(&mut out, "general.alignment");
        put_u32(&mut out, 4); // u32
        put_u32(&mut out, ALIGNMENT as u32);

        // Tensor data: one contiguous region per tensor, in rel_offset order.
        let layer_bytes = TENSOR_LEN * EXPERTS as u64 * 3;
        for layer in 0..LAYERS {
            for (kind, name) in [
                (0, "ffn_gate_exps.weight"),
                (1, "ffn_up_exps.weight"),
                (2, "ffn_down_exps.weight"),
            ] {
                put_str(&mut out, &format!("blk.{layer}.{name}"));
                put_u32(&mut out, 1);
                put_u64(&mut out, TENSOR_LEN * EXPERTS as u64);
                put_u32(&mut out, 0); // F32 (size is derived from offsets)
                let rel = layer as u64 * layer_bytes + kind * TENSOR_LEN * EXPERTS as u64;
                put_u64(&mut out, rel);
            }
        }

        while out.len() as u64 % ALIGNMENT != 0 {
            out.push(0);
        }

        // Match the GGUF tensor layout: per layer, the full gate tensor
        // (all experts), then the full up tensor, then the full down tensor.
        for layer in 0..LAYERS {
            for kind_flag in [0x10u8, 0x40, 0x70] {
                for expert in 0..EXPERTS {
                    let base = (layer * 16 + expert) as u8;
                    out.extend_from_slice(&[kind_flag + base; TENSOR_LEN as usize]);
                }
            }
        }

        let mut file = File::create(path).expect("create test gguf");
        file.write_all(&out).expect("write test gguf");
        file.flush().expect("flush test gguf");
    }

    fn test_profile() -> SavedProfile {
        let mut perms = std::collections::HashMap::new();
        perms.insert(0, vec![2, 0, 3, 1]);
        perms.insert(1, vec![1, 3, 0, 2]);
        SavedProfile {
            first_layer: 0,
            total_layers: 2,
            expert_count: 4,
            perms,
            traces: vec![(0, vec![2, 0]), (1, vec![1, 3])],
            version: 2,
            expert_stats: std::collections::HashMap::new(),
        }
    }

    #[test]
    fn pack_oxf_round_trip_fuses_tensors_in_permutation_order() -> Result<()> {
        let gguf_path = temp_path("pack.gguf");
        let oxf_path = temp_path("pack.oxf");
        write_test_gguf(&gguf_path);

        let result = (|| -> Result<()> {
            let model = crate::gguf::load(&gguf_path)?;
            assert_eq!(model.info.expert_count, 4);
            assert_eq!(model.experts.layer_count(), 2);

            let profile = test_profile();
            let stats = pack_oxf(&model, &gguf_path, &oxf_path, 2, Some(&profile))?;
            assert_eq!(stats.first_layer, 0);
            assert_eq!(stats.num_layers, 2);
            assert_eq!(stats.experts, 8);

            // header 4096 + 8 slots * 32 bytes rounded to a page, then 8 pages.
            let data_offset = 8192u64;
            let expected_size = data_offset + 8 * 4096;
            assert_eq!(stats.bytes_written, expected_size);

            let oxf = OxfFile::open_header(&oxf_path)?;
            assert_eq!(oxf.header.version, OXF_VERSION_V2);
            assert_eq!(oxf.header.flags, OXF_FLAG_ALL_NATIVE);
            assert!(oxf.header.is_all_native());
            assert_eq!(oxf.header.page_size, OXF_PAGE_SIZE);
            assert_eq!(oxf.header.first_layer, 0);
            assert_eq!(oxf.header.num_layers, 2);
            assert_eq!(oxf.header.expert_count, 4);
            assert_eq!(oxf.header.expert_used_count, 2);
            assert_eq!(oxf.header.table_offset, OXF_HEADER_SIZE);
            assert_eq!(oxf.header.table_entries, 8);
            assert_eq!(oxf.file_size, expected_size);
            assert_eq!(oxf.slots.len(), 8);
            assert_eq!(oxf.header.slot_size()?, OXF_SLOT_SIZE_V2);

            // Physical order follows the profile permutation.
            assert_eq!(oxf.slot(0, 2).unwrap().slot_index, 0);
            assert_eq!(oxf.slot(0, 0).unwrap().slot_index, 1);
            assert_eq!(oxf.slot(0, 3).unwrap().slot_index, 2);
            assert_eq!(oxf.slot(0, 1).unwrap().slot_index, 3);
            assert_eq!(oxf.slot(1, 1).unwrap().slot_index, 0);
            assert_eq!(oxf.slot(1, 3).unwrap().slot_index, 1);
            assert!(oxf.slot(2, 0).is_none());
            assert!(oxf.slot(0, 4).is_none());

            let bytes = std::fs::read(&oxf_path)?;
            for (layer, order) in [(0u32, vec![2u32, 0, 3, 1]), (1u32, vec![1u32, 3, 0, 2])] {
                for (slot_index, &expert) in order.iter().enumerate() {
                    let slot = oxf.slot(layer, expert).unwrap();
                    assert_eq!(slot.slot_index, slot_index as u32);
                    assert_eq!(slot.offset % OXF_PAGE_SIZE as u64, 0);
                    assert_eq!(slot.gate_len, 8);
                    assert_eq!(slot.up_len, 8);
                    assert_eq!(slot.down_len, 8);
                    assert_eq!(slot.padded_len, OXF_PAGE_SIZE);
                    assert_eq!(slot.payload_len(), 24);
                    assert_eq!(slot.gate_ttype, 0, "native F32 gate ttype stored explicitly");
                    assert_eq!(slot.up_ttype, 0, "native F32 up ttype stored explicitly");
                    assert_eq!(slot.down_ttype, 0, "native F32 down ttype stored explicitly");
                    assert_eq!(slot.flags, 0);
                    assert!(slot.is_native(0, 0, 0));
                    assert_eq!(slot.resolved_gate_ttype(9), 0);
                    assert_eq!(slot.resolved_up_ttype(9), 0);
                    assert_eq!(slot.resolved_down_ttype(9), 0);

                    let base = (layer * 16 + expert) as u8;
                    let block = &bytes[slot.offset as usize..(slot.offset + slot.padded_len as u64) as usize];
                    assert_eq!(&block[0..8], &[0x10 + base; 8], "gate fused first");
                    assert_eq!(&block[8..16], &[0x40 + base; 8], "up follows gate");
                    assert_eq!(&block[16..24], &[0x70 + base; 8], "down follows up");
                    assert!(
                        block[24..].iter().all(|&b| b == 0),
                        "rest of the block is zero padding"
                    );
                }
            }

            assert!(oxf.is_layer_uniform_native(0, 0, 0, 0));
            assert!(oxf.is_layer_uniform_native(1, 0, 0, 0));
            assert!(!oxf.is_layer_uniform_native(0, 1, 0, 0));
            assert!(!oxf.is_layer_uniform_native(2, 0, 0, 0));

            // The fused blocks of consecutive physical slots coalesce into one
            // sequential read per layer.
            let layer0: Vec<FileSlice> = order_slices(&oxf, 0);
            let merged = coalesce_slices(layer0, 0);
            assert_eq!(merged.len(), 1);
            assert_eq!(merged[0].len, 4 * OXF_PAGE_SIZE as u64);
            Ok(())
        })();

        let _ = std::fs::remove_file(&gguf_path);
        let _ = std::fs::remove_file(&oxf_path);
        result
    }

    fn make_slot(
        offset: u64,
        gate_len: u32,
        up_len: u32,
        down_len: u32,
        padded_len: u32,
        gate_ttype: u8,
        up_ttype: u8,
        down_ttype: u8,
        flags: u8,
    ) -> OxfSlot {
        OxfSlot {
            offset,
            gate_len,
            up_len,
            down_len,
            padded_len,
            slot_index: 0,
            gate_ttype,
            up_ttype,
            down_ttype,
            flags,
        }
    }

    /// Serialize a raw `.oxf` image with the given version/flags and slot list.
    fn raw_oxf_bytes(
        version: u32,
        flags: u32,
        first_layer: u32,
        num_layers: u32,
        expert_count: u32,
        slots: &[OxfSlot],
    ) -> Vec<u8> {
        let slot_size = match version {
            OXF_VERSION_V1 => OXF_SLOT_SIZE_V1,
            _ => OXF_SLOT_SIZE_V2,
        };
        let table_offset = OXF_HEADER_SIZE;
        let table_bytes = slots.len() as u64 * slot_size;
        let data_offset =
            align_up(table_offset + table_bytes, OXF_PAGE_SIZE as u64).expect("align table end");
        let file_size = slots
            .iter()
            .map(|slot| slot.offset + slot.padded_len as u64)
            .max()
            .unwrap_or(data_offset)
            .max(data_offset);
        let mut bytes = vec![0u8; file_size as usize];
        bytes[0..4].copy_from_slice(&OXF_MAGIC);
        put_u32(&mut bytes, 4, version);
        put_u32(&mut bytes, 8, OXF_PAGE_SIZE);
        put_u32(&mut bytes, 12, first_layer);
        put_u32(&mut bytes, 16, num_layers);
        put_u32(&mut bytes, 20, expert_count);
        put_u32(&mut bytes, 24, 2);
        put_u64(&mut bytes, 28, table_offset);
        put_u64(&mut bytes, 36, slots.len() as u64);
        put_u32(&mut bytes, 44, flags);
        for (i, slot) in slots.iter().enumerate() {
            let start = table_offset as usize + i * slot_size as usize;
            let encoded = encode_slot(slot);
            bytes[start..start + slot_size as usize]
                .copy_from_slice(&encoded[..slot_size as usize]);
        }
        bytes
    }

    #[test]
    fn v1_backward_compatibility_loads_28_byte_slots_with_inherit_ttypes() -> Result<()> {
        let path = temp_path("v1.oxf");
        let result = (|| -> Result<()> {
            let slots = vec![
                make_slot(
                    8192,
                    8,
                    8,
                    8,
                    4096,
                    OXF_TTYPE_INHERIT,
                    OXF_TTYPE_INHERIT,
                    OXF_TTYPE_INHERIT,
                    0,
                ),
                make_slot(
                    12288,
                    16,
                    16,
                    16,
                    4096,
                    OXF_TTYPE_INHERIT,
                    OXF_TTYPE_INHERIT,
                    OXF_TTYPE_INHERIT,
                    0,
                ),
            ];
            let bytes = raw_oxf_bytes(OXF_VERSION_V1, 0, 3, 1, 2, &slots);
            std::fs::write(&path, &bytes)?;

            let oxf = OxfFile::open_header(&path)?;
            assert_eq!(oxf.header.version, OXF_VERSION_V1);
            assert_eq!(oxf.header.flags, 0);
            assert!(oxf.header.is_all_native());
            assert_eq!(oxf.header.slot_size()?, OXF_SLOT_SIZE_V1);
            assert_eq!(oxf.header.page_size, OXF_PAGE_SIZE);
            assert_eq!(oxf.header.first_layer, 3);
            assert_eq!(oxf.header.num_layers, 1);
            assert_eq!(oxf.header.expert_count, 2);
            assert_eq!(oxf.header.table_entries, 2);
            assert_eq!(oxf.file_size, 16384);
            assert_eq!(oxf.slots.len(), 2);

            let first = oxf.slot(3, 0).expect("layer 3, expert 0");
            assert_eq!(first.offset, 8192);
            assert_eq!(first.gate_ttype, OXF_TTYPE_INHERIT);
            assert_eq!(first.up_ttype, OXF_TTYPE_INHERIT);
            assert_eq!(first.down_ttype, OXF_TTYPE_INHERIT);
            assert_eq!(first.flags, 0);
            assert_eq!(first.resolved_gate_ttype(12), 12);
            assert_eq!(first.resolved_up_ttype(13), 13);
            assert_eq!(first.resolved_down_ttype(14), 14);
            assert!(first.is_native(12, 13, 14));
            // Inherited slots always match whatever native types are passed.
            assert!(first.is_native(1, 2, 3));

            let second = oxf.slot(3, 1).expect("layer 3, expert 1");
            assert_eq!(second.offset, 12288);
            assert_eq!(second.gate_len, 16);
            assert_eq!(second.up_len, 16);
            assert_eq!(second.down_len, 16);
            assert_eq!(second.resolved_gate_ttype(7), 7);
            assert_eq!(second.resolved_up_ttype(8), 8);
            assert_eq!(second.resolved_down_ttype(9), 9);
            assert!(oxf.is_layer_uniform_native(3, 7, 8, 9));
            Ok(())
        })();
        let _ = std::fs::remove_file(&path);
        result
    }

    #[test]
    fn v2_mixed_precision_slots_round_trip_and_validation() -> Result<()> {
        let path = temp_path("mixed.oxf");
        let result = (|| -> Result<()> {
            let slots = vec![
                make_slot(8192, 8, 8, 8, 4096, 2, 2, 2, 0),
                make_slot(12288, 8, 8, 8, 4096, 2, 3, 4, OXF_SLOT_FLAG_COLD),
            ];
            let bytes = raw_oxf_bytes(OXF_VERSION_V2, 0, 0, 1, 2, &slots);
            std::fs::write(&path, &bytes)?;

            let oxf = OxfFile::open_header(&path)?;
            assert_eq!(oxf.header.version, OXF_VERSION_V2);
            assert_eq!(oxf.header.flags, 0);
            assert!(!oxf.header.is_all_native());
            assert_eq!(oxf.header.slot_size()?, OXF_SLOT_SIZE_V2);

            let hot = oxf.slot(0, 0).expect("hot slot");
            assert_eq!((hot.gate_ttype, hot.up_ttype, hot.down_ttype), (2, 2, 2));
            assert_eq!(hot.flags, 0);
            assert!(hot.is_native(2, 2, 2));
            assert_eq!(hot.resolved_gate_ttype(9), 2);
            assert_eq!(hot.resolved_up_ttype(9), 2);
            assert_eq!(hot.resolved_down_ttype(9), 2);

            let cold = oxf.slot(0, 1).expect("cold slot");
            assert_eq!((cold.gate_ttype, cold.up_ttype, cold.down_ttype), (2, 3, 4));
            assert_eq!(cold.flags, OXF_SLOT_FLAG_COLD);
            assert!(!cold.is_native(2, 2, 2));
            assert!(cold.is_native(2, 3, 4));
            assert_eq!(cold.resolved_gate_ttype(9), 2);
            assert_eq!(cold.resolved_up_ttype(9), 3);
            assert_eq!(cold.resolved_down_ttype(9), 4);

            assert!(!oxf.is_layer_uniform_native(0, 2, 2, 2));
            assert!(!oxf.is_layer_uniform_native(0, 2, 3, 4));
            assert!(!oxf.is_layer_uniform_native(1, 2, 2, 2));

            let reject = |name: &str, bytes: Vec<u8>| -> bool {
                let bad_path = temp_path(name);
                let written = std::fs::write(&bad_path, &bytes);
                let rejected = written.is_ok() && OxfFile::open_header(&bad_path).is_err();
                let _ = std::fs::remove_file(&bad_path);
                rejected
            };

            // Version 3 is unsupported.
            assert!(reject(
                "v3.oxf",
                raw_oxf_bytes(
                    3,
                    0,
                    0,
                    1,
                    1,
                    &[make_slot(8192, 8, 8, 8, 4096, 2, 2, 2, 0)],
                )
            ));

            // v2 slots may not inherit tensor types (0xFF).
            for (name, gate, up, down) in [
                ("v2-inherit-gate.oxf", OXF_TTYPE_INHERIT, 2, 2),
                ("v2-inherit-up.oxf", 2, OXF_TTYPE_INHERIT, 2),
                ("v2-inherit-down.oxf", 2, 2, OXF_TTYPE_INHERIT),
            ] {
                assert!(
                    reject(
                        name,
                        raw_oxf_bytes(
                            OXF_VERSION_V2,
                            OXF_FLAG_ALL_NATIVE,
                            0,
                            1,
                            1,
                            &[make_slot(8192, 8, 8, 8, 4096, gate, up, down, 0)],
                        )
                    ),
                    "{name} should be rejected"
                );
            }

            // padded_len must be page aligned.
            assert!(reject(
                "v2-unaligned.oxf",
                raw_oxf_bytes(
                    OXF_VERSION_V2,
                    0,
                    0,
                    1,
                    1,
                    &[make_slot(8192, 8, 8, 8, 4000, 2, 2, 2, 0)],
                )
            ));

            // payload_len must not exceed padded_len.
            assert!(reject(
                "v2-overflow.oxf",
                raw_oxf_bytes(
                    OXF_VERSION_V2,
                    0,
                    0,
                    1,
                    1,
                    &[make_slot(8192, 4096, 4096, 4096, 4096, 2, 2, 2, 0)],
                )
            ));

            Ok(())
        })();
        let _ = std::fs::remove_file(&path);
        result
    }

    fn order_slices(oxf: &OxfFile, layer: u32) -> Vec<FileSlice> {
        let mut slices = Vec::new();
        for expert in 0..oxf.header.expert_count {
            let slot = oxf.slot(layer, expert).expect("slot exists");
            slices.push(FileSlice {
                offset: slot.offset,
                len: slot.padded_len as u64, shard_index: 0 });
        }
        slices
    }

    fn write_q8_mixed_test_gguf(path: &Path) {
        use crate::quant::{BLOCK_Q8_0_BYTES, TTYPE_Q8_0};

        const EXPERTS: u32 = 4;
        const LAYERS: u32 = 2;
        const HIDDEN: u64 = 256;
        const INTER: u64 = 256;
        const ALIGNMENT: u64 = 32;

        let row_bytes = row_bytes_for(TTYPE_Q8_0, HIDDEN as usize).expect("Q8_0 row bytes");
        let tensor_bytes_per_expert = INTER as usize * row_bytes;
        let tensor_bytes = tensor_bytes_per_expert * EXPERTS as usize;
        let mut out = Vec::new();
        let put_u32 = |out: &mut Vec<u8>, v: u32| out.extend_from_slice(&v.to_le_bytes());
        let put_u64 = |out: &mut Vec<u8>, v: u64| out.extend_from_slice(&v.to_le_bytes());
        let put_str = |out: &mut Vec<u8>, s: &str| {
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        };

        out.extend_from_slice(b"GGUF");
        put_u32(&mut out, 3);
        put_u64(&mut out, (LAYERS * 3) as u64);
        put_u64(&mut out, 6);

        put_str(&mut out, "general.architecture");
        put_u32(&mut out, 8);
        put_str(&mut out, "testmoe");

        for (key, value) in [
            ("testmoe.block_count", LAYERS),
            ("testmoe.expert_count", EXPERTS),
            ("testmoe.expert_used_count", 2),
            ("testmoe.embedding_length", HIDDEN as u32),
        ] {
            put_str(&mut out, key);
            put_u32(&mut out, 4);
            put_u32(&mut out, value);
        }

        put_str(&mut out, "general.alignment");
        put_u32(&mut out, 4);
        put_u32(&mut out, ALIGNMENT as u32);

        let layer_bytes = tensor_bytes * 3;
        for layer in 0..LAYERS {
            for (kind, name) in [
                (0u32, "ffn_gate_exps.weight"),
                (1, "ffn_up_exps.weight"),
                (2, "ffn_down_exps.weight"),
            ] {
                let (dim0, dim1) = if kind == 2 {
                    (INTER, HIDDEN)
                } else {
                    (HIDDEN, INTER)
                };
                put_str(&mut out, &format!("blk.{layer}.{name}"));
                put_u32(&mut out, 2);
                put_u64(&mut out, dim0);
                put_u64(&mut out, dim1);
                put_u32(&mut out, TTYPE_Q8_0);
                let rel =
                    layer as u64 * layer_bytes as u64 + kind as u64 * tensor_bytes as u64;
                put_u64(&mut out, rel);
            }
        }

        while out.len() as u64 % ALIGNMENT != 0 {
            out.push(0);
        }

        let blocks_per_expert = tensor_bytes_per_expert / BLOCK_Q8_0_BYTES;
        for layer in 0..LAYERS {
            for kind in 0..3u32 {
                for expert in 0..EXPERTS {
                    for b in 0..blocks_per_expert {
                        let d_bits: u16 =
                            0x2800 + (((layer + kind + expert) % 4) as u16) * 0x0400;
                        out.extend_from_slice(&d_bits.to_le_bytes());
                        for j in 0..32usize {
                            let q = (((b + j * 3 + expert as usize * 5 + layer as usize * 7
                                + kind as usize * 11)
                                % 29) as i32
                                - 14) as i8;
                            out.push(q as u8);
                        }
                    }
                }
            }
        }

        let mut file = File::create(path).expect("create Q8_0 test gguf");
        file.write_all(&out).expect("write Q8_0 test gguf");
        file.flush().expect("flush Q8_0 test gguf");
    }

    fn mixed_test_profile() -> SavedProfile {
        let mut perms = std::collections::HashMap::new();
        perms.insert(0, vec![0, 1, 2, 3]);
        perms.insert(1, vec![0, 1, 2, 3]);
        let mut expert_stats = std::collections::HashMap::new();
        for layer in 0..2u32 {
            expert_stats.insert((layer, 0), (10, 0.3));
            expert_stats.insert((layer, 1), (10, 0.3));
            expert_stats.insert((layer, 2), (5, 0.2));
            expert_stats.insert((layer, 3), (5, 0.2));
        }
        SavedProfile {
            first_layer: 0,
            total_layers: 2,
            expert_count: 4,
            perms,
            traces: Vec::new(),
            version: 2,
            expert_stats,
        }
    }

    #[test]
    fn pack_oxf_mixed_precision_compresses_cold_experts_and_keeps_down_native() -> Result<()> {
        use crate::quant::{TTYPE_Q8_0};

        let gguf_path = temp_path("pack-mixed.gguf");
        let oxf_path = temp_path("pack-mixed.oxf");
        write_q8_mixed_test_gguf(&gguf_path);

        let result = (|| -> Result<()> {
            let model = crate::gguf::load(&gguf_path)?;
            let profile = mixed_test_profile();
            let policy = PackPolicy {
                cold_quant: Some(ColdQuant::Q2K),
                hot_mass_frac: 0.5,
                native_first_layers: 0,
                quantize_down: false,
            };
            let stats = pack_oxf_with_policy(
                &model,
                &gguf_path,
                &oxf_path,
                2,
                Some(&profile),
                &policy,
            )?;

            let oxf = OxfFile::open_header(&oxf_path)?;
            assert_eq!(oxf.header.version, 2);
            assert!(!oxf.header.is_all_native());

            let q8_row = row_bytes_for(TTYPE_Q8_0, 256)?;
            let q2_row = row_bytes_for(TTYPE_Q2_K, 256)?;
            let q8_tensor = (256 * q8_row) as u32;
            let q2_tensor = (256 * q2_row) as u32;
            for layer in 0..2u32 {
                for expert in 0..4u32 {
                    let slot = oxf.slot(layer, expert).expect("expert slot");
                    if expert < 2 {
                        assert_eq!(slot.gate_ttype as u32, TTYPE_Q8_0);
                        assert_eq!(slot.up_ttype as u32, TTYPE_Q8_0);
                        assert_eq!(slot.down_ttype as u32, TTYPE_Q8_0);
                        assert_eq!(slot.gate_len, q8_tensor);
                        assert_eq!(slot.up_len, q8_tensor);
                        assert_eq!(slot.down_len, q8_tensor);
                        assert_eq!(slot.flags, 0);
                    } else {
                        assert_eq!(slot.gate_ttype as u32, TTYPE_Q2_K);
                        assert_eq!(slot.up_ttype as u32, TTYPE_Q2_K);
                        assert_eq!(slot.down_ttype as u32, TTYPE_Q8_0);
                        assert_eq!(slot.gate_len, q2_tensor);
                        assert_eq!(slot.up_len, q2_tensor);
                        assert_eq!(slot.down_len, q8_tensor);
                        assert_eq!(slot.flags, OXF_SLOT_FLAG_COLD);
                    }
                }
            }

            let report = stats.report.as_ref().expect("mixed precision report");
            assert!(report.mixed_payload_bytes < report.native_payload_bytes);
            assert_eq!(report.cold_experts, 4);
            assert_eq!(report.hot_experts, 4);
            Ok(())
        })();

        let _ = std::fs::remove_file(&gguf_path);
        let _ = std::fs::remove_file(&oxf_path);
        result
    }
}
