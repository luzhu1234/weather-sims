//! 最小 PNG 编码器（零依赖）：zlib 只用 stored 块（不压缩），自带 crc32 / adler32。
//! 仅用于无头截图验证：把软件渲染缓冲区存成 PNG 供人工查看，不追求体积。

use std::io;
use std::path::Path;

const fn make_crc_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut n = 0;
    while n < 256 {
        let mut c = n as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        t[n] = c;
        n += 1;
    }
    t
}

const CRC_TABLE: [u32; 256] = make_crc_table();

fn crc_update(state: u32, data: &[u8]) -> u32 {
    let mut c = state;
    for &b in data {
        c = CRC_TABLE[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    c
}

pub fn crc32(data: &[u8]) -> u32 {
    crc_update(0xFFFF_FFFF, data) ^ 0xFFFF_FFFF
}

pub fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let (mut a, mut b) = (1u32, 0u32);
    // 5552 是 u32 不溢出的最大块长，块内不取模
    for chunk in data.chunks(5552) {
        for &x in chunk {
            a += x as u32;
            b += a;
        }
        a %= MOD;
        b %= MOD;
    }
    (b << 16) | a
}

fn push_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    // CRC 覆盖类型 + 数据，不含长度
    let crc = crc_update(crc_update(0xFFFF_FFFF, kind), data) ^ 0xFFFF_FFFF;
    out.extend_from_slice(&crc.to_be_bytes());
}

/// zlib 流：2 字节头 + stored 块（每块 ≤ 65535 字节）+ adler32。
fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    let mut z = Vec::with_capacity(raw.len() + raw.len() / 65535 * 5 + 16);
    z.extend_from_slice(&[0x78, 0x01]);
    if raw.is_empty() {
        z.extend_from_slice(&[0x01, 0, 0, 0xFF, 0xFF]);
    }
    let n = raw.chunks(65535).count();
    for (k, chunk) in raw.chunks(65535).enumerate() {
        z.push(if k + 1 == n { 1 } else { 0 });
        let len = chunk.len() as u16;
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&(!len).to_le_bytes());
        z.extend_from_slice(chunk);
    }
    z.extend_from_slice(&adler32(raw).to_be_bytes());
    z
}

/// 编码 8 位图像。`channels`：1 灰度 / 3 RGB / 4 RGBA，`data` 为行主序紧密排列。
pub fn encode(w: usize, h: usize, channels: usize, data: &[u8]) -> Vec<u8> {
    assert!(matches!(channels, 1 | 3 | 4), "channels 只支持 1/3/4");
    assert_eq!(data.len(), w * h * channels, "像素缓冲区长度与尺寸不符");
    let color_type = match channels {
        1 => 0u8,
        3 => 2,
        _ => 6,
    };
    let stride = w * channels;
    let mut raw = Vec::with_capacity((stride + 1) * h);
    for row in data.chunks(stride.max(1)).take(h) {
        raw.push(0); // 滤波类型 None
        raw.extend_from_slice(row);
    }
    let mut out = Vec::with_capacity(raw.len() + 128);
    out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, color_type, 0, 0, 0]);
    push_chunk(&mut out, b"IHDR", &ihdr);
    push_chunk(&mut out, b"IDAT", &zlib_stored(&raw));
    push_chunk(&mut out, b"IEND", &[]);
    out
}

/// 渲染缓冲区是 RGBA（alpha 恒 255），存 PNG 时丢掉 alpha 省三分之一体积。
pub fn encode_rgba_as_rgb(w: usize, h: usize, rgba: &[u8]) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(w * h * 3);
    for px in rgba.chunks_exact(4) {
        rgb.extend_from_slice(&px[..3]);
    }
    encode(w, h, 3, &rgb)
}

/// 把 RGBA 缓冲区存成 PNG 文件，自动创建父目录。
pub fn save_rgba(path: impl AsRef<Path>, w: usize, h: usize, rgba: &[u8]) -> io::Result<()> {
    let path = path.as_ref();
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, encode_rgba_as_rgb(w, h, rgba))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 测试用最小解码器：校验签名、每个块的 CRC、stored 块结构与 adler32，返回 (w, h, channels, 像素)。
    fn decode(png: &[u8]) -> (usize, usize, usize, Vec<u8>) {
        assert_eq!(&png[..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        let mut pos = 8;
        let (mut w, mut h, mut ch) = (0usize, 0usize, 0usize);
        let mut idat = Vec::new();
        let mut seen_end = false;
        while pos < png.len() {
            let len = u32::from_be_bytes(png[pos..pos + 4].try_into().unwrap()) as usize;
            let kind = &png[pos + 4..pos + 8];
            let body = &png[pos + 8..pos + 8 + len];
            let crc = u32::from_be_bytes(png[pos + 8 + len..pos + 12 + len].try_into().unwrap());
            assert_eq!(crc, crc32(&png[pos + 4..pos + 8 + len]), "块 {:?} CRC 错", kind);
            match kind {
                b"IHDR" => {
                    w = u32::from_be_bytes(body[0..4].try_into().unwrap()) as usize;
                    h = u32::from_be_bytes(body[4..8].try_into().unwrap()) as usize;
                    ch = match body[9] {
                        0 => 1,
                        2 => 3,
                        6 => 4,
                        t => panic!("颜色类型 {t}"),
                    };
                }
                b"IDAT" => idat.extend_from_slice(body),
                b"IEND" => seen_end = true,
                _ => {}
            }
            pos += 12 + len;
        }
        assert!(seen_end);
        assert_eq!(&idat[..2], &[0x78, 0x01]);
        let mut raw = Vec::new();
        let mut p = 2;
        loop {
            let fin = idat[p] & 1 == 1;
            assert_eq!(idat[p] >> 1, 0, "只允许 stored 块");
            let len = u16::from_le_bytes([idat[p + 1], idat[p + 2]]);
            let nlen = u16::from_le_bytes([idat[p + 3], idat[p + 4]]);
            assert_eq!(len, !nlen);
            raw.extend_from_slice(&idat[p + 5..p + 5 + len as usize]);
            p += 5 + len as usize;
            if fin {
                break;
            }
        }
        let ad = u32::from_be_bytes(idat[p..p + 4].try_into().unwrap());
        assert_eq!(ad, adler32(&raw));
        assert_eq!(p + 4, idat.len());
        let stride = w * ch;
        let mut px = Vec::new();
        for row in raw.chunks(stride + 1) {
            assert_eq!(row[0], 0);
            px.extend_from_slice(&row[1..]);
        }
        (w, h, ch, px)
    }

    #[test]
    fn checksums_match_known_vectors() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
        assert_eq!(adler32(b""), 1);
        // 超过 5552 字节的块分段取模不能出错：全 0xFF 的 100000 字节
        let big = vec![0xFFu8; 100_000];
        let (mut a, mut b) = (1u64, 0u64);
        for &x in &big {
            a = (a + x as u64) % 65521;
            b = (b + a) % 65521;
        }
        assert_eq!(adler32(&big), ((b << 16) | a) as u32);
    }

    #[test]
    fn roundtrip_rgb_and_rgba() {
        let (w, h) = (7, 5);
        let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i * 7 % 251) as u8).collect();
        let (dw, dh, dc, px) = decode(&encode(w, h, 3, &rgb));
        assert_eq!((dw, dh, dc), (w, h, 3));
        assert_eq!(px, rgb);
        let rgba: Vec<u8> = (0..w * h * 4).map(|i| (i * 13 % 253) as u8).collect();
        let (_, _, dc, px) = decode(&encode(w, h, 4, &rgba));
        assert_eq!(dc, 4);
        assert_eq!(px, rgba);
    }

    #[test]
    fn large_image_spans_multiple_stored_blocks() {
        // 400×300×3 + 滤波字节远超 65535，必须分多个 stored 块
        let (w, h) = (400, 300);
        let rgb: Vec<u8> = (0..w * h * 3).map(|i| ((i / 3) % 256) as u8).collect();
        let png = encode(w, h, 3, &rgb);
        let (_, _, _, px) = decode(&png);
        assert_eq!(px, rgb);
    }

    #[test]
    fn rgba_to_rgb_drops_alpha() {
        let rgba = [1u8, 2, 3, 255, 4, 5, 6, 255];
        let (w, h, c, px) = decode(&encode_rgba_as_rgb(2, 1, &rgba));
        assert_eq!((w, h, c), (2, 1, 3));
        assert_eq!(px, vec![1, 2, 3, 4, 5, 6]);
    }
}
