//! Qwen4-VL image preprocessing & token-space `<|image_pad|>` expansion (`processing_qwen4.py`).
//! Supports `data:image/...;base64,...`, `file://`, and local paths; performs `smart_resize`
//! (factor = 32 = merge_size(2) * patch_size(16)), bicubic resize, `mean=0.5, std=0.5` normalization,
//! and `[total_patches, 3 * 2 * 16 * 16]` BF16 packing in `2x2` spatial merge-block order.

use base64::Engine;
use image::imageops::FilterType;
use serde_json::{Map, Value};

#[inline]
pub fn f32_to_bf16(f: f32) -> u16 {
    let u = f.to_bits();
    if (u & 0x7fff_ffff) > 0x7f80_0000 {
        return ((u >> 16) as u16) | 0x0040;
    }
    let rounding = 0x7fff_u32 + ((u >> 16) & 1);
    (u.wrapping_add(rounding) >> 16) as u16
}

pub fn smart_resize(
    height: u32,
    width: u32,
    factor: u32,
    min_pixels: u64,
    max_pixels: u64,
) -> (u32, u32) {
    let round_by = |v: f64| -> u32 {
        let r = (v / factor as f64).round() as u32 * factor;
        r.max(factor)
    };
    let floor_by = |v: f64| -> u32 {
        let r = (v / factor as f64).floor() as u32 * factor;
        r.max(factor)
    };
    let ceil_by = |v: f64| -> u32 {
        let r = (v / factor as f64).ceil() as u32 * factor;
        r.max(factor)
    };

    let mut h_bar = round_by(height as f64);
    let mut w_bar = round_by(width as f64);
    if (h_bar as u64) * (w_bar as u64) > max_pixels {
        let beta = ((height as f64 * width as f64) / max_pixels as f64).sqrt();
        h_bar = floor_by(height as f64 / beta);
        w_bar = floor_by(width as f64 / beta);
    } else if (h_bar as u64) * (w_bar as u64) < min_pixels {
        let beta = (min_pixels as f64 / (height as f64 * width as f64)).sqrt();
        h_bar = ceil_by(height as f64 * beta);
        w_bar = ceil_by(width as f64 * beta);
    }
    (h_bar, w_bar)
}

fn load_image_bytes(spec: &str) -> Result<Vec<u8>, String> {
    if let Some(rest) = spec.strip_prefix("data:") {
        let (_, b64_part) = rest
            .split_once(";base64,")
            .ok_or_else(|| "unsupported data: URL (expected ;base64,)".to_string())?;
        base64::engine::general_purpose::STANDARD
            .decode(b64_part.trim())
            .map_err(|e| format!("invalid base64 image data: {e}"))
    } else if let Some(path) = spec.strip_prefix("file://") {
        std::fs::read(path).map_err(|e| format!("cannot read image {path}: {e}"))
    } else if spec.starts_with("http://") || spec.starts_with("https://") {
        Err("remote http(s) image URLs disabled in offline engine; pass data:image/...;base64,... or file:// path".to_string())
    } else {
        std::fs::read(spec).map_err(|e| format!("cannot read image {spec}: {e}"))
    }
}

fn extract_image_ref(part: &Map<String, Value>) -> Option<String> {
    if let Some(iu) = part.get("image_url") {
        if let Some(s) = iu.as_str() {
            return Some(s.to_string());
        }
        if let Some(obj) = iu.as_object() {
            for k in ["url", "image", "path", "base64"] {
                if let Some(s) = obj.get(k).and_then(|v| v.as_str()) {
                    return Some(s.to_string());
                }
            }
        }
    }
    for k in ["image", "url", "path", "base64"] {
        if let Some(s) = part.get(k).and_then(|v| v.as_str()) {
            return Some(s.to_string());
        }
    }
    None
}

#[derive(Default, Clone, Debug)]
pub struct PreparedMultimodal {
    pub grid_thw: Vec<i32>,       // [n_images * 3]
    pub mm_token_types: Vec<u8>,  // [expanded_prompt_len]
    pub patches_bf16: Vec<u16>,   // [total_patches * 1536]
}

/// Harvest images in exact normalized-message order, pack BF16 ViT patches, and expand `<|image_pad|>`
/// tokens in `prompt_ids` in-place.
pub fn prepare_images_and_expand_tokens(
    normalized_messages: &[Map<String, Value>],
    prompt_ids: &mut Vec<u32>,
    image_pad_id: u32,
    merge_size: u32,
) -> Result<Option<PreparedMultimodal>, String> {
    let mut image_refs: Vec<String> = Vec::new();
    for m in normalized_messages {
        if let Some(Value::Array(parts)) = m.get("content") {
            for part in parts {
                if let Some(obj) = part.as_object() {
                    let ptype = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    if matches!(ptype, "image" | "image_url") {
                        let r = extract_image_ref(obj)
                            .ok_or_else(|| "image content part missing url/image/path".to_string())?;
                        image_refs.push(r);
                    }
                }
            }
        }
    }

    if image_refs.is_empty() {
        return Ok(None);
    }

    let patch_sz = 16u32;
    let factor = patch_sz * merge_size;
    // Cap default max_pixels to 1024*1024 (1,048,576 px -> <= 1,024 ViT patches = 256 merged tokens)
    // while keeping preprocessor_config min_pixels = 65536 (256x256).
    let min_pixels = 65_536u64;
    let max_pixels = 1_048_576u64;

    let mut prep = PreparedMultimodal::default();
    let mut merged_counts: Vec<usize> = Vec::with_capacity(image_refs.len());

    for spec in &image_refs {
        let raw_bytes = load_image_bytes(spec)?;
        let dyn_img = image::load_from_memory(&raw_bytes)
            .map_err(|e| format!("failed to decode image: {e}"))?;
        let (orig_w, orig_h) = (dyn_img.width(), dyn_img.height());
        let (tgt_h, tgt_w) = smart_resize(orig_h, orig_w, factor, min_pixels, max_pixels);
        let rgb = dyn_img
            .resize_exact(tgt_w, tgt_h, FilterType::CatmullRom)
            .to_rgb8();

        let gh = tgt_h / patch_sz;
        let gw = tgt_w / patch_sz;
        prep.grid_thw.extend_from_slice(&[1, gh as i32, gw as i32]);
        let n_patches = (gh * gw) as usize;
        merged_counts.push(n_patches / (merge_size * merge_size) as usize);
        prep.patches_bf16.reserve(n_patches * 1536);

        let raw_px = rgb.as_raw();
        let stride_y = (tgt_w * 3) as usize;

        // Pack in 2x2 merge-block order; each patch is [C=3, temporal=2, ph=16, pw=16]
        for bh in 0..(gh / merge_size) {
            for bw in 0..(gw / merge_size) {
                for mh in 0..merge_size {
                    for mw in 0..merge_size {
                        let hp = bh * merge_size + mh;
                        let wp = bw * merge_size + mw;
                        let y0 = (hp * patch_sz) as usize;
                        let x0 = (wp * patch_sz) as usize;
                        for c in 0..3usize {
                            for _tp in 0..2usize {
                                for py in 0..16usize {
                                    let row_base = (y0 + py) * stride_y;
                                    for px in 0..16usize {
                                        let v_u8 = raw_px[row_base + (x0 + px) * 3 + c];
                                        let norm = (v_u8 as f32) * (1.0 / 127.5) - 1.0;
                                        prep.patches_bf16.push(f32_to_bf16(norm));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Expand each single `image_pad_id` in `prompt_ids` to `merged_counts[img_i]` copies!
    let mut expanded_ids = Vec::with_capacity(prompt_ids.len() + merged_counts.iter().sum::<usize>());
    let mut mm_types = Vec::with_capacity(expanded_ids.capacity());
    let mut img_cursor = 0usize;

    for &tok in prompt_ids.iter() {
        if tok == image_pad_id && img_cursor < merged_counts.len() {
            let n_rep = merged_counts[img_cursor];
            img_cursor += 1;
            for _ in 0..n_rep {
                expanded_ids.push(image_pad_id);
                mm_types.push(1u8);
            }
        } else {
            expanded_ids.push(tok);
            mm_types.push(0u8);
        }
    }
    if img_cursor != merged_counts.len() {
        return Err(format!(
            "image placeholder mismatch: expanded {img_cursor} of {} images",
            merged_counts.len()
        ));
    }

    *prompt_ids = expanded_ids;
    prep.mm_token_types = mm_types;
    Ok(Some(prep))
}
