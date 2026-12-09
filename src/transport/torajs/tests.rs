use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

use super::TorajsTransport;
use crate::transport::{HttpRequest, Method, Transport, TransportErrorKind};

fn get(url: String) -> HttpRequest {
    HttpRequest {
        method: Method::Get,
        url,
        headers: vec![("accept", "*/*".into())],
        body: Vec::new(),
    }
}

/// Read one request; its head and body, or `None` when the client closed.
async fn request(sock: &mut TcpStream) -> Option<(String, Vec<u8>)> {
    let mut buf = Vec::new();
    let end = loop {
        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break i + 4;
        }
        if sock.read_buf(&mut buf).await.ok()? == 0 {
            return None;
        }
    };
    let head = String::from_utf8(buf[..end].to_vec()).unwrap();
    let len = head
        .lines()
        .find_map(|l| {
            l.to_ascii_lowercase()
                .strip_prefix("content-length: ")?
                .parse()
                .ok()
        })
        .unwrap_or(0usize);
    while buf.len() < end + len {
        sock.read_buf(&mut buf).await.ok()?;
    }
    Some((head, buf[end..end + len].to_vec()))
}

/// A server that answers by request path; returns its address and the
/// count of connections it accepted.
async fn serve() -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = format!("http://{}", listener.local_addr().unwrap());
    let accepted = Arc::new(AtomicUsize::new(0));
    let count = accepted.clone();
    tokio::spawn(async move {
        loop {
            let (mut sock, _) = listener.accept().await.unwrap();
            count.fetch_add(1, Ordering::SeqCst);
            tokio::spawn(async move {
                while let Some((head, body)) = request(&mut sock).await {
                    let path = head.split(' ').nth(1).unwrap().to_owned();
                    let answer: Vec<u8> = match path.as_str() {
                        "/echo" => {
                            let mut a = format!(
                                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nX-Head-Len: {}\r\n\r\n",
                                body.len(),
                                head.len()
                            )
                            .into_bytes();
                            a.extend_from_slice(&body);
                            a
                        }
                        "/chunked" => b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n\
                            5\r\nhello\r\n1;x=y\r\n \r\n5\r\nworld\r\n0\r\nT: 1\r\n\r\n"
                            .to_vec(),
                        "/interim" => b"HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 103 Early Hints\r\n\
                            Link: </x>\r\n\r\nHTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok"
                            .to_vec(),
                        "/short" => {
                            let a = b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\nabc";
                            sock.write_all(a).await.unwrap();
                            return;
                        }
                        "/once" => {
                            let a = b"HTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\n1";
                            sock.write_all(a).await.unwrap();
                            return;
                        }
                        "/until-close" => {
                            sock.write_all(b"HTTP/1.1 200 OK\r\n\r\nall of it")
                                .await
                                .unwrap();
                            return;
                        }
                        "/hang" => std::future::pending().await,
                        "/missing" => {
                            b"HTTP/1.1 404 Not Found\r\nContent-Length: 4\r\n\r\nnope".to_vec()
                        }
                        "/redirect" => b"HTTP/1.1 302 Found\r\nLocation: /echo\r\n\
                            Content-Length: 0\r\n\r\n"
                            .to_vec(),
                        _ => b"HTTP/1.1 500 Oops\r\nContent-Length: 0\r\n\r\n".to_vec(),
                    };
                    if sock.write_all(&answer).await.is_err() {
                        return;
                    }
                }
            });
        }
    });
    (addr, accepted)
}

#[tokio::test]
async fn reuses_the_connection_and_frames_bodies() {
    let (addr, accepted) = serve().await;
    let t = TorajsTransport::new();
    for n in [0usize, 3, 40_000] {
        let body: Vec<u8> = (0..n).map(|i| (i % 251) as u8).collect();
        let req = HttpRequest {
            method: Method::Post,
            url: format!("{addr}/echo"),
            headers: vec![("content-type", "application/octet-stream".into())],
            body: body.clone(),
        };
        let r = t.send(req).await.unwrap();
        assert_eq!(r.status, 200);
        assert_eq!(r.body, body);
        assert!(r.header("x-head-len").is_some());
    }
    let r = t.send(get(format!("{addr}/chunked"))).await.unwrap();
    assert_eq!(r.body, b"hello world");
    let r = t.send(get(format!("{addr}/interim"))).await.unwrap();
    assert_eq!((r.status, r.body.as_slice()), (200, &b"ok"[..]));
    let r = t.send(get(format!("{addr}/redirect"))).await.unwrap();
    assert_eq!((r.status, r.header("location")), (302, Some("/echo")));
    assert_eq!(accepted.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_closed_idle_connection_is_replaced() {
    let (addr, accepted) = serve().await;
    let t = TorajsTransport::new();
    for _ in 0..3 {
        let r = t.send(get(format!("{addr}/once"))).await.unwrap();
        assert_eq!(r.body, b"1");
        // let the server's close arrive
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    assert_eq!(accepted.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn a_cut_off_body_is_an_error_and_a_body_to_the_close_is_whole() {
    let (addr, _) = serve().await;
    let t = TorajsTransport::new();
    let e = t.send(get(format!("{addr}/short"))).await.unwrap_err();
    assert_ne!(e.kind(), TransportErrorKind::Connect, "{e}");
    let r = t.send(get(format!("{addr}/until-close"))).await.unwrap();
    assert_eq!(r.body, b"all of it");
}

#[tokio::test]
async fn download_streams_only_a_success() {
    let (addr, _) = serve().await;
    let t = TorajsTransport::new();
    let mut sink = Vec::new();
    let head = t
        .download(get(format!("{addr}/chunked")), &mut sink)
        .await
        .unwrap();
    assert_eq!((head.status, sink.as_slice()), (200, &b"hello world"[..]));
    let mut sink = Vec::new();
    let head = t
        .download(get(format!("{addr}/missing")), &mut sink)
        .await
        .unwrap();
    assert_eq!((head.status, sink.len()), (404, 0));
}

#[tokio::test]
async fn refused_connections_and_bad_urls() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let t = TorajsTransport::new();
    let e = t
        .send(get(format!("http://127.0.0.1:{port}/")))
        .await
        .unwrap_err();
    assert_eq!(e.kind(), TransportErrorKind::Connect);
    let e = t.send(get("ftp://x/".into())).await.unwrap_err();
    assert_eq!(e.kind(), TransportErrorKind::Other);
}

#[tokio::test]
async fn a_dropped_call_leaves_no_connection_behind() {
    let (addr, accepted) = serve().await;
    let t = TorajsTransport::new();
    let call = t.send(get(format!("{addr}/hang")));
    let timed_out = tokio::time::timeout(std::time::Duration::from_millis(50), call).await;
    assert!(timed_out.is_err());
    let r = t.send(get(format!("{addr}/chunked"))).await.unwrap();
    assert_eq!(r.body, b"hello world");
    assert_eq!(accepted.load(Ordering::SeqCst), 2);
}

/// Needs the network: real servers, their certificates checked against
/// the system roots. Run with `--ignored`.
#[tokio::test]
#[ignore]
async fn live_tls() {
    let t = TorajsTransport::new();
    for url in [
        "https://www.rust-lang.org/",
        "https://api.openai.com/v1/models",
        "https://huggingface.co/api/models/sentence-transformers/all-MiniLM-L6-v2",
    ] {
        let r = t
            .send(get(url.into()))
            .await
            .unwrap_or_else(|e| panic!("{url}: {e}"));
        assert!((200..500).contains(&r.status), "{url}: {}", r.status);
        // a second request on the kept connection
        let r = t
            .send(get(url.into()))
            .await
            .unwrap_or_else(|e| panic!("{url} again: {e}"));
        assert!((200..500).contains(&r.status), "{url}: {}", r.status);
    }
    for url in [
        "https://expired.badssl.com/",
        "https://wrong.host.badssl.com/",
        "https://self-signed.badssl.com/",
        "https://untrusted-root.badssl.com/",
    ] {
        let e = t.send(get(url.into())).await.expect_err(url);
        assert_eq!(e.kind(), TransportErrorKind::Connect, "{url}: {e}");
    }
}
