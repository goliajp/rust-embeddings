//! [`Transport`] over tokio sockets with the Torajs HTTP/1.1 and TLS codecs.

mod http;
mod os;
mod tls;
mod url;

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::io;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tokio::net::TcpStream;

use self::http::{Answer, Stream, exchange};
use self::tls::Tls;
use self::url::Url;
use super::{
    BoxFuture, HttpRequest, HttpResponse, ResponseHead, Transport, TransportError,
    TransportErrorKind,
};

/// How long an idle connection is kept for another request.
const IDLE: Duration = Duration::from_secs(60);
/// Most idle connections kept per host.
const MAX_IDLE: usize = 8;

type Key = (bool, String, u16);

/// [`Transport`] on tokio with HTTP/1.1 and TLS 1.3 / 1.2 from the Torajs
/// codecs and the platform's trusted roots (feature `torajs`, Unix only).
///
/// Connections are kept alive and reused per host; certificates are checked
/// against the system's trusted roots (`SSL_CERT_FILE` and `SSL_CERT_DIR`
/// are honoured on Linux). TLS 1.2 servers must support the extended
/// master secret. It does not follow redirects, and has no proxy support,
/// no HTTP/2 and no response decompression; use `ReqwestTransport` where
/// those are needed. The named constructors (`Client::openai`, …) belong
/// to the `reqwest` feature; without it, build the client with
/// [`Client::new`](crate::Client::new).
///
/// ```rust,no_run
/// use std::sync::Arc;
/// use embedrs::transport::TorajsTransport;
///
/// let client = embedrs::Client::new(
///     embedrs::Endpoint::openai("sk-..."),
///     Arc::new(TorajsTransport::new()),
/// );
/// ```
#[derive(Debug, Default)]
pub struct TorajsTransport {
    idle: Mutex<HashMap<Key, Vec<Idle>>>,
}

struct Idle {
    stream: Stream,
    since: Instant,
}

impl std::fmt::Debug for Idle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Idle").field("since", &self.since).finish()
    }
}

fn connect_error(e: io::Error) -> TransportError {
    TransportError::new(TransportErrorKind::Connect, e)
}

fn io_error(e: io::Error) -> TransportError {
    let kind = match e.kind() {
        io::ErrorKind::InvalidData | io::ErrorKind::Other => TransportErrorKind::Other,
        _ => TransportErrorKind::Io,
    };
    TransportError::new(kind, e)
}

async fn open(url: &Url<'_>) -> Result<Stream, TransportError> {
    let mut last = None;
    let addrs = tokio::net::lookup_host((url.host, url.port))
        .await
        .map_err(connect_error)?;
    for addr in addrs {
        match TcpStream::connect(addr).await {
            Ok(tcp) => {
                tcp.set_nodelay(true).map_err(connect_error)?;
                if !url.tls {
                    return Ok(Stream::Plain(tcp));
                }
                let tls = Tls::connect(tcp, url.host).await.map_err(connect_error)?;
                return Ok(Stream::Tls(Box::new(tls)));
            }
            Err(e) => last = Some(e),
        }
    }
    Err(connect_error(last.unwrap_or_else(|| {
        io::Error::new(io::ErrorKind::NotFound, "the host has no address")
    })))
}

impl TorajsTransport {
    /// A transport with its own connection pool.
    pub fn new() -> Self {
        Self::default()
    }

    fn checkout(&self, key: &Key) -> Option<Stream> {
        let mut idle = self.idle.lock().unwrap_or_else(|e| e.into_inner());
        let list = idle.get_mut(key)?;
        while let Some(c) = list.pop() {
            if c.since.elapsed() < IDLE && !c.stream.is_stale() {
                return Some(c.stream);
            }
        }
        None
    }

    fn checkin(&self, key: Key, stream: Stream) {
        let mut idle = self.idle.lock().unwrap_or_else(|e| e.into_inner());
        let list = idle.entry(key).or_default();
        if list.len() < MAX_IDLE {
            list.push(Idle {
                stream,
                since: Instant::now(),
            });
        }
    }

    async fn round_trip(
        &self,
        req: &HttpRequest,
        mut sink: Option<&mut (dyn io::Write + Send)>,
    ) -> Result<Answer, TransportError> {
        let url =
            Url::parse(&req.url).map_err(|e| TransportError::new(TransportErrorKind::Other, e))?;
        let key: Key = (url.tls, url.host.to_owned(), url.port);
        if let Some(mut stream) = self.checkout(&key) {
            match exchange(&mut stream, req, &url, &mut sink).await {
                Ok(answer) => {
                    if answer.reusable {
                        self.checkin(key, stream);
                    }
                    return Ok(answer);
                }
                // the server closed the idle connection: once more on a new one
                Err(f) if f.nothing_received => {}
                Err(f) => return Err(io_error(f.error)),
            }
        }
        let mut stream = open(&url).await?;
        let answer = exchange(&mut stream, req, &url, &mut sink)
            .await
            .map_err(|f| io_error(f.error))?;
        if answer.reusable {
            self.checkin(key, stream);
        }
        Ok(answer)
    }
}

impl Transport for TorajsTransport {
    fn send(&self, req: HttpRequest) -> BoxFuture<'_, Result<HttpResponse, TransportError>> {
        Box::pin(async move {
            let a = self.round_trip(&req, None).await?;
            Ok(HttpResponse::new(a.status, a.headers, a.body))
        })
    }

    fn sleep(&self, d: Duration) -> BoxFuture<'static, ()> {
        Box::pin(tokio::time::sleep(d))
    }

    fn download<'a>(
        &'a self,
        req: HttpRequest,
        sink: &'a mut (dyn io::Write + Send),
    ) -> BoxFuture<'a, Result<ResponseHead, TransportError>> {
        Box::pin(async move {
            let a = self.round_trip(&req, Some(sink)).await?;
            Ok(ResponseHead::new(a.status, a.headers))
        })
    }
}
