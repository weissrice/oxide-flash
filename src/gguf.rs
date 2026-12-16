use anyhow::{anyhow, bail, Context, Result};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileSlice {
    pub offset: u64,
    pub len: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertSlices {
    pub gate: FileSlice,
    pub up: FileSlice,
    pub down: FileSlice,
}

impl ExpertSlices {
    pub fn as_array(&self) -> [FileSlice; 3] {
        [self.gate, self.up, self.down]
    }

    pub fn total_len(&self) -> u64 {
        self.gate.len + self.up.len + self.down.len
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ttype: u32,
    pub rel_offset: u64,
    pub abs_offset: u64,
    pub byte_size: u64,
}

#[derive(Debug, Clone, Default)]
pub struct ModelInfo {
    pub arch: String,
    pub block_count: u32,
    pub embedding_length: u32,
    pub expert_count: u32,
    pub expert_used_count: u32,
    pub file_size: u64,
    pub data_offset: u64,
    pub embed_bytes: u64,
    pub shared_bytes: u64,
    pub routed_expert_bytes: u64,
    pub version: u32,
    pub alignment: u64,
    pub tensor_count: usize,
    pub metadata_count: usize,
}

#[derive(Debug, Clone)]
pub struct GgufModel {
    pub info: ModelInfo,
    pub tensors: Vec<TensorInfo>,
    pub experts: ExpertLayout,
    pub metadata: HashMap<String, MetaValue>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<MetaValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

#[derive(Debug, Clone, Default)]
pub struct ExpertLayout {
    pub expert_count: u32,
    layers: HashMap<u32, Vec<ExpertSlices>>,
}

impl ExpertLayout {
    pub fn expert_slices(&self, layer: u32, expert: u32) -> Option<ExpertSlices> {
        if expert >= self.expert_count {
            return None;
        }
        self.layers
            .get(&layer)
            .and_then(|v| v.get(expert as usize))
            .copied()
    }

    pub fn has_layer(&self, layer: u32) -> bool {
        self.layers.contains_key(&layer)
    }

    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    fn from_tensors(tensors: &[TensorInfo], expert_count: u32) -> Self {
        if expert_count == 0 {
            return Self {
                expert_count,
                layers: HashMap::new(),
            };
        }

        // layer -> [gate, up, down] tensor (abs_offset, byte_size)
        let mut per_layer: HashMap<u32, [Option<(u64, u64)>; 3]> = HashMap::new();
        for t in tensors {
            if let Some((layer, kind)) = parse_expert_tensor_name(&t.name) {
                let entry = per_layer.entry(layer).or_insert([None; 3]);
                entry[kind] = Some((t.abs_offset, t.byte_size));
            }
        }

        let mut layers = HashMap::new();
        let mut sorted_layers: Vec<u32> = per_layer.keys().copied().collect();
        sorted_layers.sort_unstable();
        for layer in sorted_layers {
            let parts = per_layer[&layer];
            let (Some((gate_off, gate_size)), Some((up_off, up_size)), Some((down_off, down_size))) =
                (parts[0], parts[1], parts[2])
            else {
                continue;
            };

            let gate_len = gate_size / expert_count as u64;
            let up_len = up_size / expert_count as u64;
            let down_len = down_size / expert_count as u64;

            let mut experts = Vec::with_capacity(expert_count as usize);
            for idx in 0..expert_count as u64 {
                let gate = FileSlice {
                    offset: gate_off + idx * gate_len,
                    len: gate_len,
                };
                let up = FileSlice {
                    offset: up_off + idx * up_len,
                    len: up_len,
                };
                let down = FileSlice {
                    offset: down_off + idx * down_len,
                    len: down_len,
                };
                experts.push(ExpertSlices { gate, up, down });
            }
            layers.insert(layer, experts);
        }

        Self {
            expert_count,
            layers,
        }
    }
}

fn parse_expert_tensor_name(name: &str) -> Option<(u32, usize)> {
    let rest = name.strip_prefix("blk.")?;
    let (layer_str, suffix) = rest.split_once('.')?;
    let layer: u32 = layer_str.parse().ok()?;
    let kind = match suffix {
        "ffn_gate_exps.weight" => 0,
        "ffn_up_exps.weight" => 1,
        "ffn_down_exps.weight" => 2,
        _ => return None,
    };
    Some((layer, kind))
}

pub fn align_up(value: u64, alignment: u64) -> Result<u64> {
    if alignment == 0 || !alignment.is_power_of_two() {
        bail!("invalid alignment {alignment}: must be a non-zero power of two");
    }
    let mask = alignment - 1;
    value
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| anyhow!("alignment overflow for offset {value}"))
}

fn read_exact<R: Read>(r: &mut R, buf: &mut [u8], what: &str) -> Result<()> {
    r.read_exact(buf)
        .with_context(|| format!("failed to read {what}"))
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut b = [0u8; 1];
    read_exact(r, &mut b, "u8")?;
    Ok(b[0])
}

fn read_u16<R: Read>(r: &mut R) -> Result<u16> {
    let mut b = [0u8; 2];
    read_exact(r, &mut b, "u16")?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    read_exact(r, &mut b, "u32")?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    read_exact(r, &mut b, "u64")?;
    Ok(u64::from_le_bytes(b))
}

fn read_i8<R: Read>(r: &mut R) -> Result<i8> {
    Ok(read_u8(r)? as i8)
}

fn read_i16<R: Read>(r: &mut R) -> Result<i16> {
    Ok(read_u16(r)? as i16)
}

fn read_i32<R: Read>(r: &mut R) -> Result<i32> {
    Ok(read_u32(r)? as i32)
}

fn read_i64<R: Read>(r: &mut R) -> Result<i64> {
    Ok(read_u64(r)? as i64)
}

fn read_f32<R: Read>(r: &mut R) -> Result<f32> {
    Ok(f32::from_bits(read_u32(r)?))
}

fn read_f64<R: Read>(r: &mut R) -> Result<f64> {
    Ok(f64::from_bits(read_u64(r)?))
}

fn read_string<R: Read>(r: &mut R, file_size: u64, what: &str) -> Result<String> {
    let len = read_u64(r)?;
    if len > file_size {
        bail!("{what} string length {len} exceeds file size {file_size}");
    }
    let len = usize::try_from(len).context("string length does not fit usize")?;
    let mut buf = vec![0u8; len];
    read_exact(r, &mut buf, what)?;
    String::from_utf8(buf).with_context(|| format!("{what} is not valid UTF-8"))
}

fn read_meta_value<R: Read>(r: &mut R, value_type: u32, file_size: u64) -> Result<MetaValue> {
    let value = match value_type {
        0 => MetaValue::U8(read_u8(r)?),
        1 => MetaValue::I8(read_i8(r)?),
        2 => MetaValue::U16(read_u16(r)?),
        3 => MetaValue::I16(read_i16(r)?),
        4 => MetaValue::U32(read_u32(r)?),
        5 => MetaValue::I32(read_i32(r)?),
        6 => MetaValue::F32(read_f32(r)?),
        7 => {
            let b = read_u8(r)?;
            if b > 1 {
                bail!("invalid boolean metadata value {b}");
            }
            MetaValue::Bool(b != 0)
        }
        8 => MetaValue::String(read_string(r, file_size, "metadata")?),
        9 => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            if count > file_size {
                bail!("metadata array length {count} exceeds file size {file_size}");
            }
            let count = usize::try_from(count).context("array length does not fit usize")?;
            let mut values = Vec::with_capacity(count.min(1_000_000));
            for _ in 0..count {
                values.push(read_meta_value(r, elem_type, file_size)?);
            }
            MetaValue::Array(values)
        }
        10 => MetaValue::U64(read_u64(r)?),
        11 => MetaValue::I64(read_i64(r)?),
        12 => MetaValue::F64(read_f64(r)?),
        other => bail!("unsupported GGUF metadata value type {other}"),
    };
    Ok(value)
}

impl MetaValue {
    pub fn as_str_for_display(&self) -> Option<&str> {
        self.as_str()
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::String(s) => Some(s),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            MetaValue::U8(v) => Some(*v as u64),
            MetaValue::U16(v) => Some(*v as u64),
            MetaValue::U32(v) => Some(*v as u64),
            MetaValue::U64(v) => Some(*v),
            MetaValue::I8(v) if *v >= 0 => Some(*v as u64),
            MetaValue::I16(v) if *v >= 0 => Some(*v as u64),
            MetaValue::I32(v) if *v >= 0 => Some(*v as u64),
            MetaValue::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }
}

pub fn load(path: &Path) -> Result<GgufModel> {
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let file_size = file
        .metadata()
        .with_context(|| format!("failed to stat {}", path.display()))?
        .len();
    let mut reader = BufReader::new(file);

    let mut magic = [0u8; 4];
    read_exact(&mut reader, &mut magic, "GGUF magic")?;
    if &magic != b"GGUF" {
        bail!("not a GGUF file: bad magic {:?}", magic);
    }

    let version = read_u32(&mut reader)?;
    if version != 2 && version != 3 {
        bail!("unsupported GGUF version {version} (expected 2 or 3)");
    }

    let tensor_count = read_u64(&mut reader)?;
    let metadata_count = read_u64(&mut reader)?;
    if tensor_count > file_size || metadata_count > file_size {
        bail!(
            "GGUF counts exceed file size: tensors={tensor_count}, metadata={metadata_count}, file_size={file_size}"
        );
    }

    let mut metadata = HashMap::new();
    for idx in 0..metadata_count {
        let key = read_string(&mut reader, file_size, &format!("metadata key {idx}"))?;
        let value_type = read_u32(&mut reader)?;
        let value = read_meta_value(&mut reader, value_type, file_size)
            .with_context(|| format!("failed to parse metadata key '{key}'"))?;
        metadata.insert(key, value);
    }

    struct RawTensor {
        name: String,
        dims: Vec<u64>,
        ttype: u32,
        rel_offset: u64,
    }

    let tensor_count_usize = usize::try_from(tensor_count).context("tensor count too large")?;
    let mut raw_tensors = Vec::with_capacity(tensor_count_usize.min(1_000_000));
    for idx in 0..tensor_count {
        let name = read_string(&mut reader, file_size, &format!("tensor {idx} name"))?;
        let n_dims = read_u32(&mut reader)?;
        if n_dims > 16 {
            bail!("tensor '{name}' has unreasonable dimension count {n_dims}");
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(read_u64(&mut reader)?);
        }
        let ttype = read_u32(&mut reader)?;
        let rel_offset = read_u64(&mut reader)?;
        raw_tensors.push(RawTensor {
            name,
            dims,
            ttype,
            rel_offset,
        });
    }

    let alignment = metadata
        .get("general.alignment")
        .and_then(MetaValue::as_u64)
        .unwrap_or(32);
    if alignment == 0 || !alignment.is_power_of_two() {
        bail!("invalid general.alignment {alignment}: must be a non-zero power of two");
    }
    let table_end = reader.stream_position()?;
    let data_offset = align_up(table_end, alignment)?;
    if data_offset > file_size {
        bail!(
            "GGUF data offset {data_offset} exceeds file size {file_size} (truncated file?)"
        );
    }

    let mut tensors: Vec<TensorInfo> = Vec::with_capacity(raw_tensors.len());
    for rt in raw_tensors {
        let abs_offset = data_offset
            .checked_add(rt.rel_offset)
            .ok_or_else(|| anyhow!("tensor '{}' offset overflow", rt.name))?;
        if abs_offset > file_size {
            bail!(
                "tensor '{}' offset {abs_offset} exceeds file size {file_size}",
                rt.name
            );
        }
        tensors.push(TensorInfo {
            name: rt.name,
            dims: rt.dims,
            ttype: rt.ttype,
            rel_offset: rt.rel_offset,
            abs_offset,
            byte_size: 0,
        });
    }

    // Compute tensor byte sizes from sorted relative offsets.
    let mut order: Vec<usize> = (0..tensors.len()).collect();
    order.sort_by_key(|&i| tensors[i].rel_offset);
    for (pos, &idx) in order.iter().enumerate() {
        let start = tensors[idx].abs_offset;
        let end = if pos + 1 < order.len() {
            tensors[order[pos + 1]].abs_offset
        } else {
            file_size
        };
        if end < start {
            bail!("overlapping or invalid tensor offsets at '{}'", tensors[idx].name);
        }
        tensors[idx].byte_size = end - start;
    }

    let arch = metadata
        .get("general.architecture")
        .and_then(MetaValue::as_str)
        .unwrap_or("unknown")
        .to_string();
    let block_count = metadata
        .get(&format!("{arch}.block_count"))
        .and_then(MetaValue::as_u64)
        .unwrap_or(0) as u32;
    let embedding_length = metadata
        .get(&format!("{arch}.embedding_length"))
        .and_then(MetaValue::as_u64)
        .unwrap_or(0) as u32;
    let expert_count = metadata
        .get(&format!("{arch}.expert_count"))
        .and_then(MetaValue::as_u64)
        .unwrap_or(0) as u32;
    let expert_used_count = metadata
        .get(&format!("{arch}.expert_used_count"))
        .and_then(MetaValue::as_u64)
        .unwrap_or(0) as u32;

    let mut embed_bytes = 0u64;
    let mut routed_expert_bytes = 0u64;
    for t in &tensors {
        if t.name == "token_embd.weight" {
            embed_bytes = embed_bytes.saturating_add(t.byte_size);
        }
        if parse_expert_tensor_name(&t.name).is_some() {
            routed_expert_bytes = routed_expert_bytes.saturating_add(t.byte_size);
        }
    }
    // Keep the full tensor bytes accounted for, including non-routed shared tensors.
    let total_tensor_bytes = tensors
        .iter()
        .fold(0u64, |acc, t| acc.saturating_add(t.byte_size));
    let shared_bytes = total_tensor_bytes
        .saturating_sub(embed_bytes)
        .saturating_sub(routed_expert_bytes);

    let experts = ExpertLayout::from_tensors(&tensors, expert_count);

    let info = ModelInfo {
        arch,
        block_count,
        embedding_length,
        expert_count,
        expert_used_count,
        file_size,
        data_offset,
        embed_bytes,
        shared_bytes,
        routed_expert_bytes,
        version,
        alignment,
        tensor_count: tensors.len(),
        metadata_count: metadata.len(),
    };

    Ok(GgufModel {
        info,
        tensors,
        experts,
        metadata,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alignment_calculation() {
        assert_eq!(align_up(0, 32).unwrap(), 0);
        assert_eq!(align_up(1, 32).unwrap(), 32);
        assert_eq!(align_up(32, 32).unwrap(), 32);
        assert_eq!(align_up(33, 32).unwrap(), 64);
        assert_eq!(align_up(4097, 4096).unwrap(), 8192);
        assert!(align_up(1, 0).is_err());
        assert!(align_up(1, 24).is_err());
    }

    #[test]
    fn expert_slice_math() {
        let tensors = vec![
            TensorInfo {
                name: "blk.2.ffn_gate_exps.weight".to_string(),
                dims: vec![],
                ttype: 0,
                rel_offset: 0,
                abs_offset: 10_000,
                byte_size: 400,
            },
            TensorInfo {
                name: "blk.2.ffn_up_exps.weight".to_string(),
                dims: vec![],
                ttype: 0,
                rel_offset: 400,
                abs_offset: 10_400,
                byte_size: 800,
            },
            TensorInfo {
                name: "blk.2.ffn_down_exps.weight".to_string(),
                dims: vec![],
                ttype: 0,
                rel_offset: 1_200,
                abs_offset: 11_200,
                byte_size: 1_200,
            },
            TensorInfo {
                name: "blk.2.attn_q.weight".to_string(),
                dims: vec![],
                ttype: 0,
                rel_offset: 2_400,
                abs_offset: 12_400,
                byte_size: 100,
            },
        ];

        let layout = ExpertLayout::from_tensors(&tensors, 4);
        assert_eq!(layout.layer_count(), 1);
        let s0 = layout.expert_slices(2, 0).unwrap();
        assert_eq!(s0.gate, FileSlice { offset: 10_000, len: 100 });
        assert_eq!(s0.up, FileSlice { offset: 10_400, len: 200 });
        assert_eq!(s0.down, FileSlice { offset: 11_200, len: 300 });

        let s3 = layout.expert_slices(2, 3).unwrap();
        assert_eq!(s3.gate, FileSlice { offset: 10_300, len: 100 });
        assert_eq!(s3.up, FileSlice { offset: 11_000, len: 200 });
        assert_eq!(s3.down, FileSlice { offset: 12_100, len: 300 });
        assert_eq!(s3.total_len(), 600);
        assert!(layout.expert_slices(2, 4).is_none());
        assert!(layout.expert_slices(1, 0).is_none());
    }
}
