//! Multiplexed async Unix-domain socket client to `qwengb10`.
//! Reconnects automatically with exponential backoff and sends `Cancel` automatically if a caller drops its stream.

use crate::protocol::{
    read_frame, ClientFrame, Done, DoneReason, EngineFrame, HelloEngine, Submit, Tokens, VERSION,
};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::AsyncWriteExt;
use tokio::net::UnixStream;
use tokio::sync::{mpsc, watch};

#[derive(Debug)]
pub enum Event {
    Tokens(Tokens),
    Done(Done),
}

#[derive(Default)]
struct Conn {
    tx: Option<mpsc::UnboundedSender<Vec<u8>>>,
    pending: HashMap<u64, mpsc::UnboundedSender<Event>>,
}

struct Inner {
    path: PathBuf,
    conn: Mutex<Conn>,
    next_req: AtomicU64,
    info: watch::Sender<Option<HelloEngine>>,
}

#[derive(Clone)]
pub struct EngineClient {
    inner: Arc<Inner>,
}

/// RAII guard that sends `Cancel` to `qwengb10` if dropped before `Done` arrives!
pub struct RequestStream {
    pub req_id: u64,
    pub rx: mpsc::UnboundedReceiver<Event>,
    client: EngineClient,
    finished: bool,
}

impl RequestStream {
    pub async fn next_event(&mut self) -> Option<Event> {
        let ev = self.rx.recv().await;
        if matches!(ev, Some(Event::Done(_)) | None) {
            self.finished = true;
        }
        ev
    }
}

impl Drop for RequestStream {
    fn drop(&mut self) {
        if !self.finished {
            self.client.cancel(self.req_id);
        }
    }
}

impl EngineClient {
    pub fn start(path: PathBuf) -> Self {
        let (info, _) = watch::channel(None);
        let inner = Arc::new(Inner {
            path,
            conn: Mutex::new(Conn::default()),
            next_req: AtomicU64::new(1),
            info,
        });
        tokio::spawn(run_loop(inner.clone()));
        Self { inner }
    }

    pub fn info(&self) -> Option<HelloEngine> {
        self.inner.info.borrow().clone()
    }

    pub async fn wait_connected(&self, timeout: Duration) -> Option<HelloEngine> {
        let mut rx = self.inner.info.subscribe();
        let _ = tokio::time::timeout(timeout, rx.wait_for(|i| i.is_some())).await;
        self.info()
    }

    pub fn submit(&self, mut s: Submit) -> Result<RequestStream, String> {
        let req_id = self.inner.next_req.fetch_add(1, Ordering::Relaxed);
        s.req_id = req_id;
        let (tx, rx) = mpsc::unbounded_channel();
        let encoded = ClientFrame::Submit(s).encode();
        {
            let mut c = self.inner.conn.lock().unwrap();
            let wtx = c.tx.clone().ok_or_else(|| "engine not connected".to_string())?;
            c.pending.insert(req_id, tx);
            if wtx.send(encoded).is_err() {
                c.pending.remove(&req_id);
                return Err("engine connection closed".to_string());
            }
        }
        Ok(RequestStream {
            req_id,
            rx,
            client: self.clone(),
            finished: false,
        })
    }

    pub fn cancel(&self, req_id: u64) {
        let mut c = self.inner.conn.lock().unwrap();
        c.pending.remove(&req_id);
        if let Some(tx) = &c.tx {
            let _ = tx.send(ClientFrame::Cancel { req_id }.encode());
        }
    }

    pub async fn reset_cache(&self) -> Result<(), String> {
        let (tx, mut rx) = mpsc::unbounded_channel();
        {
            let mut c = self.inner.conn.lock().unwrap();
            let wtx = c.tx.clone().ok_or_else(|| "engine not connected".to_string())?;
            c.pending.insert(0, tx);
            wtx.send(ClientFrame::ResetCache.encode())
                .map_err(|_| "engine connection closed".to_string())?;
        }
        let _ = rx.recv().await;
        Ok(())
    }
}

async fn run_loop(inner: Arc<Inner>) {
    let mut backoff = Duration::from_millis(100);
    let mut logged_down = false;
    loop {
        match UnixStream::connect(&inner.path).await {
            Ok(stream) => {
                backoff = Duration::from_millis(100);
                logged_down = false;
                if let Err(e) = handle_conn(&inner, stream).await {
                    eprintln!("[qwenfront] engine connection lost: {e}");
                }
                inner.info.send_replace(None);
                let pending = {
                    let mut c = inner.conn.lock().unwrap();
                    c.tx = None;
                    std::mem::take(&mut c.pending)
                };
                for (req_id, ptx) in pending {
                    let _ = ptx.send(Event::Done(Done {
                        req_id,
                        reason: DoneReason::Error,
                        prompt_tokens: 0,
                        cached_tokens: 0,
                        completion_tokens: 0,
                        decode_steps: 0,
                        drafts_proposed: 0,
                        drafts_accepted: 0,
                        queue_us: 0,
                        prefill_us: 0,
                        decode_us: 0,
                        error: "engine connection lost".to_string(),
                    }));
                }
            }
            Err(e) => {
                if !logged_down {
                    eprintln!(
                        "[qwenfront] waiting for qwengb10 socket {}: {e}",
                        inner.path.display()
                    );
                    logged_down = true;
                }
            }
        }
        tokio::time::sleep(backoff).await;
        backoff = (backoff * 2).min(Duration::from_secs(2));
    }
}

async fn handle_conn(inner: &Arc<Inner>, stream: UnixStream) -> Result<(), String> {
    let (mut rd, mut wr) = stream.into_split();
    wr.write_all(&ClientFrame::Hello { version: VERSION }.encode())
        .await
        .map_err(|e| e.to_string())?;

    let (ty, payload) = read_frame(&mut rd)
        .await
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "closed before HelloEngine".to_string())?;
    let hello = match EngineFrame::decode(ty, &payload)? {
        EngineFrame::HelloEngine(h) => h,
        _ => return Err("expected HelloEngine frame".to_string()),
    };
    if hello.version != VERSION {
        return Err(format!("protocol mismatch: engine={}, front={VERSION}", hello.version));
    }
    eprintln!(
        "[qwenfront] connected to {} (model={}, max_seq={}, vocab={}, mtp={}, vision={})",
        inner.path.display(),
        hello.name,
        hello.max_context,
        hello.vocab_size,
        hello.has_mtp,
        hello.has_vision
    );

    let (tx, mut rx) = mpsc::unbounded_channel::<Vec<u8>>();
    inner.conn.lock().unwrap().tx = Some(tx);
    inner.info.send_replace(Some(hello));

    let writer = tokio::spawn(async move {
        while let Some(buf) = rx.recv().await {
            if wr.write_all(&buf).await.is_err() {
                break;
            }
        }
    });

    let res = loop {
        match read_frame(&mut rd).await {
            Ok(None) => break Ok(()),
            Err(e) => break Err(e.to_string()),
            Ok(Some((ty, pl))) => match EngineFrame::decode(ty, &pl)? {
                EngineFrame::HelloEngine(_) => {}
                EngineFrame::Tokens(t) => {
                    let ptx = inner.conn.lock().unwrap().pending.get(&t.req_id).cloned();
                    if let Some(tx) = ptx {
                        let _ = tx.send(Event::Tokens(t));
                    }
                }
                EngineFrame::Done(d) => {
                    let ptx = inner.conn.lock().unwrap().pending.remove(&d.req_id);
                    if let Some(tx) = ptx {
                        let _ = tx.send(Event::Done(d));
                    }
                }
            },
        }
    };
    writer.abort();
    res
}
