//! One HTTP/1.1 exchange over an open connection.

use std::io;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use torajs_http1::{
    BodyDecoder, BodyKind, Framing, Limits, Progress, ResponseHead, Version, encode_request_head,
};

use super::tls::Tls;
use super::url::Url;
use crate::transport::HttpRequest;

/// Most interim (1xx) responses read before the final one.
const MAX_INTERIM: usize = 16;
const MAX_HEAD: usize = 64 * 1024;
/// A request body up to this size goes out in one write with its head.
const JOIN_BODY: usize = 16 * 1024;

pub(super) enum Stream {
    Plain(TcpStream),
    Tls(Box<Tls>),
}

impl Stream {
    /// Append what arrives to `out`; 0 at the end of the stream.
    async fn read(&mut self, out: &mut Vec<u8>) -> io::Result<usize> {
        match self {
            Stream::Plain(tcp) => {
                out.reserve(16 * 1024);
                tcp.read_buf(out).await
            }
            Stream::Tls(tls) => tls.read(out).await,
        }
    }

    async fn write_all(&mut self, data: &[u8]) -> io::Result<()> {
        match self {
            Stream::Plain(tcp) => tcp.write_all(data).await,
            Stream::Tls(tls) => tls.write_all(data).await,
        }
    }

    /// An idle connection that has bytes waiting or was closed cannot
    /// carry another request.
    pub(super) fn is_stale(&self) -> bool {
        let tcp = match self {
            Stream::Plain(tcp) => tcp,
            Stream::Tls(tls) => tls.tcp(),
        };
        !matches!(tcp.try_read(&mut [0u8; 1]), Err(e) if e.kind() == io::ErrorKind::WouldBlock)
    }
}

/// Why an exchange failed, and whether any byte of a response had arrived:
/// a reused connection that the server closed in the meantime fails with
/// none, and the request can go out again on a new one.
pub(super) struct Failed {
    pub(super) error: io::Error,
    pub(super) nothing_received: bool,
}

pub(super) struct Answer {
    pub(super) status: u16,
    pub(super) headers: Vec<(String, String)>,
    pub(super) body: Vec<u8>,
    pub(super) reusable: bool,
}

fn invalid(what: impl std::fmt::Debug) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("http: {what:?}"))
}

fn head(req: &HttpRequest, url: &Url<'_>) -> io::Result<Vec<u8>> {
    let method = req.method.as_str();
    let mut headers: Vec<(&str, &[u8])> = Vec::with_capacity(req.headers.len() + 1);
    headers.push(("host", url.authority().as_bytes()));
    for (k, v) in &req.headers {
        headers.push((k, v.as_bytes()));
    }
    let framing = if req.body.is_empty() && method == "GET" {
        Framing::Unframed
    } else {
        Framing::Length(req.body.len() as u64)
    };
    let mut out = Vec::with_capacity(512 + req.body.len().min(JOIN_BODY));
    encode_request_head(
        &mut out,
        method,
        url.target(),
        Version::Http11,
        &headers,
        framing,
    )
    .map_err(invalid)?;
    Ok(out)
}

/// Send `req` and read the answer. With a `sink`, the body of a 2xx answer
/// is written there as it arrives and the returned body is empty.
pub(super) async fn exchange(
    stream: &mut Stream,
    req: &HttpRequest,
    url: &Url<'_>,
    sink: &mut Option<&mut (dyn io::Write + Send)>,
) -> Result<Answer, Failed> {
    let mut received = false;
    let r = run(stream, req, url, sink, &mut received).await;
    r.map_err(|error| Failed {
        error,
        nothing_received: !received,
    })
}

async fn run(
    stream: &mut Stream,
    req: &HttpRequest,
    url: &Url<'_>,
    sink: &mut Option<&mut (dyn io::Write + Send)>,
    received: &mut bool,
) -> io::Result<Answer> {
    let mut out = head(req, url)?;
    if req.body.len() <= JOIN_BODY {
        out.extend_from_slice(&req.body);
        stream.write_all(&out).await?;
    } else {
        stream.write_all(&out).await?;
        stream.write_all(&req.body).await?;
    }

    let method = req.method.as_str();
    let limits = Limits::new().max_head_len(MAX_HEAD);
    let mut buf: Vec<u8> = Vec::new();
    let mut interim = 0;
    let head = loop {
        match ResponseHead::parse(&buf, &limits).map_err(invalid)? {
            Progress::Complete { consumed, value } => {
                buf.drain(..consumed);
                let status = value.status();
                if !(100..200).contains(&status) {
                    break value;
                }
                interim += 1;
                if status == 101 || interim > MAX_INTERIM {
                    return Err(invalid("unexpected interim response"));
                }
            }
            Progress::Incomplete => {
                if stream.read(&mut buf).await? == 0 {
                    return Err(io::ErrorKind::UnexpectedEof.into());
                }
                *received = true;
            }
        }
    };

    let status = head.status();
    let kind = head.body_kind(method);
    let mut sink = sink.as_deref_mut().filter(|_| (200..300).contains(&status));
    let mut decoder = BodyDecoder::with_limits(kind, &limits);
    let mut body = Vec::new();
    if let BodyKind::Length(n) = kind
        && sink.is_none()
    {
        body.reserve_exact(usize::try_from(n).unwrap_or(0).min(1 << 30));
    }
    let mut leftover = false;
    loop {
        let done = match decoder.decode(&buf, &mut body).map_err(invalid)? {
            Progress::Complete { consumed, .. } => {
                leftover = consumed < buf.len();
                true
            }
            Progress::Incomplete => false,
        };
        buf.clear();
        if let Some(sink) = sink.as_deref_mut() {
            sink.write_all(&body)?;
            body.clear();
        }
        if done {
            break;
        }
        if stream.read(&mut buf).await? == 0 {
            decoder.finish().map_err(invalid)?;
            break;
        }
    }

    let headers = head
        .headers()
        .iter()
        .filter_map(|h| {
            let v = std::str::from_utf8(h.value()).ok()?;
            Some((h.name().to_owned(), v.to_owned()))
        })
        .collect();
    Ok(Answer {
        status,
        headers,
        body,
        reusable: head.keep_alive() && kind != BodyKind::UntilClose && !leftover,
    })
}
