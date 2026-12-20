//! Pure-Rust `.oxf` (Oxide-Flash) packed MoE expert format, version 1.
//!
//! The format is designed for 4096-byte `O_DIRECT` NVMe bursts. Experts are
//! fused: the gate, up, and down tensors of one expert become a single
//! page-aligned block. Within a layer experts are written in the greedy
//! co-activation order from a [`SavedProfile`], so experts that the router
//! selects together sit physically adjacent on disk and can be read back with
//! one sequential io_uring operation instead of `3 * k` scattered reads.
//!
//! Layout:
//!
//! ```text
//! 0..4096          header (magic, geometry, slot-table location)
//! table_offset     slot table, one packed 28-byte OxfSlot per
//!                  (layer_idx, expert_id) in expert-id order; each slot
//!                  records the expert's physical `slot_index` and offset
//! data_offset      first 4096-byte boundary after the slot table;
//!                  one page-aligned fused block per expert
//! ```

use crate::gguf::{align_up, FileSlice, GgufModel};
use crate::profile::SavedProfile;
use anyhow::{anyhow, bail, Context, Result};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::{Duration, Instant};

pub const OXF_MAGIC: [u8; 4] = *b"OXF1";
pub const OXF_VERSION: u32 = 1;
pub const OXF_PAGE_SIZE: u32 = 4096;
/// Serialized header size; the rest of the first page is zero padding.
pub const OXF_HEADER_SIZE: u64 = OXF_PAGE_SIZE as u64;
/// Packed on-disk size of one [`OxfSlot`].
pub const OXF_SLOT_SIZE: u64 = 28;
/// Reusable streaming buffer for `pack_oxf` (bounded memory).
const COPY_BUF_BYTES: usize = 4 * 1024 * 1024;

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
}

impl OxfSlot {
    /// Real tensor payload bytes, excluding page padding.
    pub fn payload_len(&self) -> u64 {
        self.gate_len as u64 + self.up_len as u64 + self.down_len as u64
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

        if header.version != OXF_VERSION {
            bail!(
                "unsupported .oxf version {} (expected {})",
                header.version,
                OXF_VERSION
            );
        }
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
            .checked_mul(OXF_SLOT_SIZE)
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
        for chunk in table.chunks_exact(OXF_SLOT_SIZE as usize) {
            let slot = decode_slot(chunk);
            if slot.offset % OXF_PAGE_SIZE as u64 != 0 {
                bail!(".oxf slot offset {} is not page aligned", slot.offset);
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
    })
}

fn encode_slot(slot: &OxfSlot) -> [u8; OXF_SLOT_SIZE as usize] {
    let mut buf = [0u8; OXF_SLOT_SIZE as usize];
    put_u64(&mut buf, 0, slot.offset);
    put_u32(&mut buf, 8, slot.gate_len);
    put_u32(&mut buf, 12, slot.up_len);
    put_u32(&mut buf, 16, slot.down_len);
    put_u32(&mut buf, 20, slot.padded_len);
    put_u32(&mut buf, 24, slot.slot_index);
    buf
}

fn decode_slot(buf: &[u8]) -> OxfSlot {
    OxfSlot {
        offset: get_u64(buf, 0),
        gate_len: get_u32(buf, 8),
        up_len: get_u32(buf, 12),
        down_len: get_u32(buf, 16),
        padded_len: get_u32(buf, 20),
        slot_index: get_u32(buf, 24),
    }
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
    }

    let mut plans: Vec<LayerPlan> = Vec::with_capacity(num_layers as usize);
    let mut cursor = data_offset;
    for &layer in &active_layers {
        let order = permutation_for_layer(layer, expert_count, profile)?;
        // Table rows are indexed by expert id; `slot_index` records where the
        // expert physically lives inside the layer's data region.
        let placeholder = OxfSlot {
            offset: 0,
            gate_len: 0,
            up_len: 0,
            down_len: 0,
            padded_len: 0,
            slot_index: 0,
        };
        let mut slots = vec![placeholder; expert_count as usize];
        for (slot_index, &expert) in order.iter().enumerate() {
            let slices = model
                .experts
                .expert_slices(layer, expert)
                .ok_or_else(|| anyhow!("missing expert slices for layer {layer}, expert {expert}"))?;
            let total = slices.total_len();
            let padded = align_up(total, OXF_PAGE_SIZE as u64)?;
            let padded_len = u32::try_from(padded)
                .with_context(|| format!("expert block of {padded} bytes is too large"))?;
            let gate_len = u32::try_from(slices.gate.len)
                .with_context(|| format!("gate tensor of {layer}/{expert} is too large"))?;
            let up_len = u32::try_from(slices.up.len)
                .with_context(|| format!("up tensor of {layer}/{expert} is too large"))?;
            let down_len = u32::try_from(slices.down.len)
                .with_context(|| format!("down tensor of {layer}/{expert} is too large"))?;
            slots[expert as usize] = OxfSlot {
                offset: cursor,
                gate_len,
                up_len,
                down_len,
                padded_len,
                slot_index: slot_index as u32,
            };
            cursor = cursor
                .checked_add(padded)
                .ok_or_else(|| anyhow!(".oxf data region size overflow"))?;
        }
        plans.push(LayerPlan {
            layer,
            order,
            slots,
        });
    }
    let total_bytes = cursor;

    let start = Instant::now();
    let out = File::create(out_path)
        .with_context(|| format!("failed to create .oxf file {}", out_path.display()))?;
    let mut writer = BufWriter::with_capacity(1024 * 1024, out);

    let header = OxfHeader {
        version: OXF_VERSION,
        page_size: OXF_PAGE_SIZE,
        first_layer,
        num_layers,
        expert_count,
        expert_used_count: model.info.expert_used_count,
        table_offset,
        table_entries,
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
    let mut experts = 0u64;
    for plan in &plans {
        for &expert in &plan.order {
            let slices = model
                .experts
                .expert_slices(plan.layer, expert)
                .ok_or_else(|| anyhow!("missing expert slices for layer {}, expert {expert}", plan.layer))?;
            for slice in slices.as_array() {
                let src = shard_file(
                    &mut shard_files,
                    model,
                    gguf_path,
                    slice.shard_index,
                )?;
                copy_range(src, &mut writer, slice.offset, slice.len, &mut buf)?;
            }
            let padded = plan.slots[expert as usize].padded_len as u64;
            write_padding(&mut writer, padded - slices.total_len())?;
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

    Ok(OxfPackStats {
        first_layer,
        num_layers,
        experts,
        bytes_written: total_bytes,
        elapsed,
        mb_per_sec,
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

            // header 4096 + 8 slots * 28 bytes rounded to a page, then 8 pages.
            let data_offset = 8192u64;
            let expected_size = data_offset + 8 * 4096;
            assert_eq!(stats.bytes_written, expected_size);

            let oxf = OxfFile::open_header(&oxf_path)?;
            assert_eq!(oxf.header.version, OXF_VERSION);
            assert_eq!(oxf.header.page_size, OXF_PAGE_SIZE);
            assert_eq!(oxf.header.first_layer, 0);
            assert_eq!(oxf.header.num_layers, 2);
            assert_eq!(oxf.header.expert_count, 4);
            assert_eq!(oxf.header.expert_used_count, 2);
            assert_eq!(oxf.header.table_offset, OXF_HEADER_SIZE);
            assert_eq!(oxf.header.table_entries, 8);
            assert_eq!(oxf.file_size, expected_size);
            assert_eq!(oxf.slots.len(), 8);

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
}
