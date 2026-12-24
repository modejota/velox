//! In-memory FP16 -> FP32 conversion of ONNX models.
//!
//! Some architectures (e.g. HAT) overflow in half precision, so an FP16 export of them produces
//! black or noisy images. This rewrites just the protobuf fields that carry a tensor type.

use anyhow::{Context, Result, bail};
use half::f16;

const FLOAT: u64 = 1;
const FLOAT16: u64 = 10;

#[derive(Clone, Copy)]
enum Message {
    Model,
    Graph,
    Node,
    Attribute,
    Tensor,
    ValueInfo,
    Type,
    TensorType,
}

enum Field<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
    Fixed,
}

pub fn fp16_to_fp32(model: &[u8]) -> Result<Vec<u8>> {
    rewrite(model, Message::Model)
}

fn read_varint(buf: &mut &[u8]) -> Result<u64> {
    let mut value = 0;
    for shift in (0..64).step_by(7) {
        let (&byte, rest) = buf.split_first().context("Truncated ONNX model")?;
        *buf = rest;
        value |= u64::from(byte & 0x7f) << shift;
        if byte < 0x80 {
            return Ok(value);
        }
    }
    bail!("Invalid varint in ONNX model")
}

fn read_field<'a>(buf: &mut &'a [u8]) -> Result<(u64, u64, Field<'a>)> {
    let key = read_varint(buf)?;
    let (number, wire) = (key >> 3, key & 7);
    let len = match wire {
        0 => return Ok((number, wire, Field::Varint(read_varint(buf)?))),
        1 => 8,
        2 => usize::try_from(read_varint(buf)?)?,
        5 => 4,
        _ => bail!("Unsupported protobuf wire type {wire} in ONNX model"),
    };
    let (data, rest) = buf.split_at_checked(len).context("Truncated ONNX model")?;
    *buf = rest;
    let field = if wire == 2 {
        Field::Bytes(data)
    } else {
        Field::Fixed
    };
    Ok((number, wire, field))
}

fn write_varint(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push((value & 0x7f) as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

fn write_bytes(out: &mut Vec<u8>, number: u64, data: &[u8]) {
    write_varint(out, number << 3 | 2);
    write_varint(out, data.len() as u64);
    out.extend_from_slice(data);
}

fn write_int(out: &mut Vec<u8>, number: u64, value: u64) {
    write_varint(out, number << 3);
    write_varint(out, value);
}

/// Field numbers follow `onnx.proto`.
fn rewrite(mut buf: &[u8], message: Message) -> Result<Vec<u8>> {
    use Message::{Attribute, Graph, Model, Node, Tensor, TensorType, Type, ValueInfo};

    match message {
        Tensor => return rewrite_tensor(buf),
        Node if is_cast(buf)? => return rewrite_cast(buf),
        _ => {}
    }

    let mut out = Vec::with_capacity(buf.len());
    while !buf.is_empty() {
        let start = buf;
        let (number, _, field) = read_field(&mut buf)?;
        let raw = &start[..start.len() - buf.len()];
        let child = match (message, number) {
            (Model, 7) | (Attribute, 6) | (Attribute, 11) => Some(Graph),
            (Graph, 1) => Some(Node),
            (Graph, 5) | (Attribute, 5) | (Attribute, 10) => Some(Tensor),
            (Graph, 11..=13) => Some(ValueInfo),
            (Node, 5) => Some(Attribute),
            (ValueInfo, 2) => Some(Type),
            (Type, 1) => Some(TensorType),
            _ => None,
        };
        match (child, field) {
            (Some(child), Field::Bytes(data)) => {
                write_bytes(&mut out, number, &rewrite(data, child)?);
            }
            (_, Field::Varint(FLOAT16)) if matches!(message, TensorType) && number == 1 => {
                write_int(&mut out, number, FLOAT);
            }
            _ => out.extend_from_slice(raw),
        }
    }
    Ok(out)
}

fn is_cast(mut node: &[u8]) -> Result<bool> {
    while !node.is_empty() {
        if let (4, _, Field::Bytes(op_type)) = read_field(&mut node)? {
            return Ok(op_type == b"Cast");
        }
    }
    Ok(false)
}

/// Retargets `Cast(to=FLOAT16)` nodes to FLOAT.
fn rewrite_cast(mut node: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(node.len());
    while !node.is_empty() {
        let start = node;
        let (number, _, field) = read_field(&mut node)?;
        let raw = &start[..start.len() - node.len()];
        let (5, Field::Bytes(attr_bytes)) = (number, field) else {
            out.extend_from_slice(raw);
            continue;
        };
        if !attr_is_named(attr_bytes, b"to")? {
            out.extend_from_slice(raw);
            continue;
        }
        let mut attribute = attr_bytes;
        let mut patched = Vec::with_capacity(attribute.len());
        while !attribute.is_empty() {
            let start = attribute;
            let (attr_number, _, value) = read_field(&mut attribute)?;
            // AttributeProto.i is field 3.
            if attr_number == 3 && matches!(value, Field::Varint(FLOAT16)) {
                write_int(&mut patched, 3, FLOAT);
            } else {
                patched.extend_from_slice(&start[..start.len() - attribute.len()]);
            }
        }
        write_bytes(&mut out, number, &patched);
    }
    Ok(out)
}

fn attr_is_named(mut attr: &[u8], expected: &[u8]) -> Result<bool> {
    while !attr.is_empty() {
        if let (1, _, Field::Bytes(name)) = read_field(&mut attr)? {
            return Ok(name == expected);
        }
    }
    Ok(false)
}

fn rewrite_tensor(tensor: &[u8]) -> Result<Vec<u8>> {
    let mut rest = tensor;
    let mut data_type = 0;
    while !rest.is_empty() {
        if let (2, _, Field::Varint(value)) = read_field(&mut rest)? {
            data_type = value;
        }
    }
    if data_type != FLOAT16 {
        return Ok(tensor.to_vec());
    }

    let mut out = Vec::with_capacity(tensor.len() * 2);
    let mut floats = Vec::new();
    let mut rest = tensor;
    while !rest.is_empty() {
        let start = rest;
        let (number, _, field) = read_field(&mut rest)?;
        match (number, field) {
            (2, _) => write_int(&mut out, 2, FLOAT),
            // raw_data: little-endian FP16.
            (9, Field::Bytes(data)) => {
                if !data.len().is_multiple_of(2) {
                    bail!("Corrupt FP16 raw_data length ({} bytes)", data.len());
                }
                let out_len = data.len() * 2;
                let base = floats.len();
                floats.resize(base + out_len, 0);
                convert_fp16_raw_to_fp32(data, &mut floats[base..]);
            }
            // int32_data: FP16 bit patterns, packed or one per field.
            (5, Field::Bytes(mut packed)) => {
                while !packed.is_empty() {
                    let bits = read_varint(&mut packed)? as u16;
                    floats.extend_from_slice(&f16::from_bits(bits).to_f32().to_le_bytes());
                }
            }
            (5, Field::Varint(bits)) => {
                floats.extend_from_slice(&f16::from_bits(bits as u16).to_f32().to_le_bytes());
            }
            (14, Field::Varint(1)) => bail!("FP32 conversion of external-data models is unsupported"),
            _ => out.extend_from_slice(&start[..start.len() - rest.len()]),
        }
    }
    if !floats.is_empty() {
        write_bytes(&mut out, 9, &floats);
    }
    Ok(out)
}

fn convert_fp16_raw_to_fp32(src: &[u8], dst: &mut [u8]) {
    use rayon::prelude::*;

    // Parallelize large weight tensors (> 64 KiB) across CPU cores.
    if src.len() >= 65_536 {
        src.par_chunks_exact(4096)
            .zip(dst.par_chunks_exact_mut(8192))
            .for_each(|(s_chunk, d_chunk)| {
                for (&pair, out4) in s_chunk.as_chunks::<2>().0.iter().zip(d_chunk.as_chunks_mut::<4>().0.iter_mut()) {
                    *out4 = f16::from_le_bytes(pair).to_f32().to_le_bytes();
                }
            });
        let rem_elems = (src.len() % 4096) / 2;
        if rem_elems > 0 {
            let src_start = src.len() - rem_elems * 2;
            let dst_start = dst.len() - rem_elems * 4;
            let s_rem = &src[src_start..];
            let d_rem = &mut dst[dst_start..];
            for (&pair, out4) in s_rem.as_chunks::<2>().0.iter().zip(d_rem.as_chunks_mut::<4>().0.iter_mut()) {
                *out4 = f16::from_le_bytes(pair).to_f32().to_le_bytes();
            }
        }
    } else {
        for (&pair, out4) in src.as_chunks::<2>().0.iter().zip(dst.as_chunks_mut::<4>().0.iter_mut()) {
            *out4 = f16::from_le_bytes(pair).to_f32().to_le_bytes();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(fields: &[(u64, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        for &(number, data) in fields {
            write_bytes(&mut out, number, data);
        }
        out
    }

    #[test]
    fn converts_fp16_initializers_and_cast_targets() {
        let mut tensor = Vec::new();
        write_int(&mut tensor, 2, FLOAT16);
        write_bytes(&mut tensor, 9, &f16::from_f32(1.5).to_le_bytes());
        let mut attribute = message(&[(1, b"to")]);
        write_int(&mut attribute, 3, FLOAT16);
        let cast = message(&[(4, b"Cast"), (5, &attribute)]);
        let model = message(&[(7, &message(&[(1, &cast), (5, &tensor)]))]);

        let mut expected_tensor = Vec::new();
        write_int(&mut expected_tensor, 2, FLOAT);
        write_bytes(&mut expected_tensor, 9, &1.5f32.to_le_bytes());
        let mut expected_attribute = message(&[(1, b"to")]);
        write_int(&mut expected_attribute, 3, FLOAT);
        let expected_cast = message(&[(4, b"Cast"), (5, &expected_attribute)]);
        let expected = message(&[(
            7,
            &message(&[(1, &expected_cast), (5, &expected_tensor)]),
        )]);

        assert_eq!(fp16_to_fp32(&model).unwrap(), expected);
    }

    #[test]
    fn rejects_truncated_input() {
        assert!(fp16_to_fp32(&[0x3a, 0x7f, 0x00]).is_err());
    }
}
