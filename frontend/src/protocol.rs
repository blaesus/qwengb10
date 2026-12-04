//! Binary Unix-socket framing protocol matching `engine/common/protocol.h` byte-for-byte.

use tokio::io::{AsyncRead, AsyncReadExt};

pub const VERSION: u32 = 1;
pub const DEFAULT_SOCKET: &str = "/tmp/qwengb10.sock";
pub const MAX_FRAME: usize = 256 << 20;

pub const T_HELLO: u16 = 0x01;
pub const T_SUBMIT: u16 = 0x02;
pub const T_CANCEL: u16 = 0x03;
pub const T_RESET_CACHE: u16 = 0x04;

pub const T_HELLO_ENGINE: u16 = 0x81;
pub const T_TOKENS: u16 = 0x82;
pub const T_DONE: u16 = 0x83;

pub const FLAG_PREFIX_CACHE: u32 = 1 << 0;
pub const MTP_ENGINE_DEFAULT: u32 = 0xffff_ffff;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DoneReason {
    Stop = 0,
    Length = 1,
    Cancelled = 2,
    Error = 3,
}

impl DoneReason {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Stop,
            1 => Self::Length,
            2 => Self::Cancelled,
            _ => Self::Error,
        }
    }
}

#[derive(Clone, Debug)]
pub struct HelloEngine {
    pub version: u32,
    pub max_context: u32,
    pub vocab_size: u32,
    pub eos_id: u32,
    pub has_mtp: bool,
    pub has_vision: bool,
    pub vision_merge_size: u32,
    pub name: String,
}

#[derive(Clone, Debug)]
pub struct Submit {
    pub req_id: u64,
    pub seed: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub repetition_penalty: f32,
    pub top_k: u32,
    pub max_new_tokens: u32,
    pub mtp_drafts: u32,
    pub flags: u32,
    pub stop_ids: Vec<u32>,
    pub prompt: Vec<u32>,
    pub grid_thw: Vec<i32>,
    pub mm_token_types: Vec<u8>,
    pub patches_bf16: Vec<u16>,
}

#[derive(Clone, Debug)]
pub struct Tokens {
    pub req_id: u64,
    pub ids: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct Done {
    pub req_id: u64,
    pub reason: DoneReason,
    pub prompt_tokens: u32,
    pub cached_tokens: u32,
    pub completion_tokens: u32,
    pub decode_steps: u32,
    pub drafts_proposed: u32,
    pub drafts_accepted: u32,
    pub queue_us: u64,
    pub prefill_us: u64,
    pub decode_us: u64,
    pub error: String,
}

pub enum ClientFrame {
    Hello { version: u32 },
    Submit(Submit),
    Cancel { req_id: u64 },
    ResetCache,
}

pub enum EngineFrame {
    HelloEngine(HelloEngine),
    Tokens(Tokens),
    Done(Done),
}

struct W(Vec<u8>);

impl W {
    fn new(ty: u16, cap: usize) -> Self {
        let mut v = Vec::with_capacity(8 + cap);
        v.extend_from_slice(&0u32.to_le_bytes());
        v.extend_from_slice(&ty.to_le_bytes());
        v.extend_from_slice(&0u16.to_le_bytes());
        W(v)
    }
    fn u32(&mut self, x: u32) -> &mut Self {
        self.0.extend_from_slice(&x.to_le_bytes());
        self
    }
    fn i32(&mut self, x: i32) -> &mut Self {
        self.0.extend_from_slice(&x.to_le_bytes());
        self
    }
    fn u64(&mut self, x: u64) -> &mut Self {
        self.0.extend_from_slice(&x.to_le_bytes());
        self
    }
    fn f32(&mut self, x: f32) -> &mut Self {
        self.0.extend_from_slice(&x.to_le_bytes());
        self
    }
    fn finish(mut self) -> Vec<u8> {
        let sz = (self.0.len() - 8) as u32;
        self.0[..4].copy_from_slice(&sz.to_le_bytes());
        self.0
    }
}

impl ClientFrame {
    pub fn encode(&self) -> Vec<u8> {
        match self {
            ClientFrame::Hello { version } => {
                let mut w = W::new(T_HELLO, 8);
                w.u32(*version).u32(0);
                w.finish()
            }
            ClientFrame::Cancel { req_id } => {
                let mut w = W::new(T_CANCEL, 8);
                w.u64(*req_id);
                w.finish()
            }
            ClientFrame::ResetCache => W::new(T_RESET_CACHE, 0).finish(),
            ClientFrame::Submit(s) => {
                let n_images = (s.grid_thw.len() / 3) as u32;
                let n_patch = if n_images > 0 { s.patches_bf16.len() as u32 } else { 0 };
                let extra = s.stop_ids.len() * 4 + s.prompt.len() * 4 + s.patches_bf16.len() * 2 + 128;
                let mut w = W::new(T_SUBMIT, 68 + extra);
                w.u64(s.req_id)
                    .u64(s.seed)
                    .f32(s.temperature)
                    .f32(s.top_p)
                    .f32(s.min_p)
                    .f32(s.presence_penalty)
                    .f32(s.repetition_penalty)
                    .u32(s.top_k)
                    .u32(s.max_new_tokens)
                    .u32(s.mtp_drafts)
                    .u32(s.flags)
                    .u32(s.stop_ids.len() as u32)
                    .u32(s.prompt.len() as u32)
                    .u32(n_images)
                    .u32(n_patch);
                debug_assert_eq!(w.0.len() - 8, 68);

                for &id in &s.stop_ids {
                    w.u32(id);
                }
                for &id in &s.prompt {
                    w.u32(id);
                }
                if n_images > 0 {
                    for &v in &s.grid_thw {
                        w.i32(v);
                    }
                    w.0.extend_from_slice(&s.mm_token_types);
                    let pad = (4 - (s.mm_token_types.len() % 4)) % 4;
                    for _ in 0..pad {
                        w.0.push(0);
                    }
                    for &bf in &s.patches_bf16 {
                        w.0.extend_from_slice(&bf.to_le_bytes());
                    }
                }
                w.finish()
            }
        }
    }
}

struct R<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> R<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.i + n > self.b.len() {
            return Err("truncated engine frame".to_string());
        }
        let s = &self.b[self.i..self.i + n];
        self.i += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

impl EngineFrame {
    pub fn decode(ty: u16, payload: &[u8]) -> Result<Self, String> {
        let mut r = R { b: payload, i: 0 };
        match ty {
            T_HELLO_ENGINE => {
                let version = r.u32()?;
                let max_context = r.u32()?;
                let vocab_size = r.u32()?;
                let eos_id = r.u32()?;
                let has_mtp = r.u32()? != 0;
                let has_vision = r.u32()? != 0;
                let vision_merge_size = r.u32()?;
                let name_len = r.u32()? as usize;
                let name = String::from_utf8_lossy(r.take(name_len)?).into_owned();
                Ok(EngineFrame::HelloEngine(HelloEngine {
                    version,
                    max_context,
                    vocab_size,
                    eos_id,
                    has_mtp,
                    has_vision,
                    vision_merge_size,
                    name,
                }))
            }
            T_TOKENS => {
                let req_id = r.u64()?;
                let n_ids = r.u32()? as usize;
                let mut ids = Vec::with_capacity(n_ids);
                for _ in 0..n_ids {
                    ids.push(r.u32()?);
                }
                Ok(EngineFrame::Tokens(Tokens { req_id, ids }))
            }
            T_DONE => {
                let req_id = r.u64()?;
                let reason = DoneReason::from_u32(r.u32()?);
                let prompt_tokens = r.u32()?;
                let cached_tokens = r.u32()?;
                let completion_tokens = r.u32()?;
                let decode_steps = r.u32()?;
                let drafts_proposed = r.u32()?;
                let drafts_accepted = r.u32()?;
                let queue_us = r.u64()?;
                let prefill_us = r.u64()?;
                let decode_us = r.u64()?;
                let err_len = r.u32()? as usize;
                let error = String::from_utf8_lossy(r.take(err_len)?).into_owned();
                Ok(EngineFrame::Done(Done {
                    req_id,
                    reason,
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                    decode_steps,
                    drafts_proposed,
                    drafts_accepted,
                    queue_us,
                    prefill_us,
                    decode_us,
                    error,
                }))
            }
            other => Err(format!("unknown engine frame type 0x{other:04x}")),
        }
    }
}

pub async fn read_frame<R: AsyncRead + Unpin>(rd: &mut R) -> std::io::Result<Option<(u16, Vec<u8>)>> {
    let mut hdr = [0u8; 8];
    match rd.read_exact(&mut hdr).await {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let size = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
    let ty = u16::from_le_bytes(hdr[4..6].try_into().unwrap());
    if size > MAX_FRAME {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("frame too large: {size}"),
        ));
    }
    let mut buf = vec![0u8; size];
    if size > 0 {
        rd.read_exact(&mut buf).await?;
    }
    Ok(Some((ty, buf)))
}
