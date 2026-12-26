// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! How a response body ends when the forced shutdown after the drain timeout cuts it off.
//! A body that just stops is a regular end of the response to the client: an SSE stream without
//! its terminal events then reads like a short, successful generation.

use std::io;

use axum::body::Bytes;
use futures::FutureExt;
use futures::stream::{self, Stream, StreamExt};
use serde_json::json;
use tokio::sync::watch;

use crate::ops_middleware::wait_for_force_shutdown;

pub(crate) const SHUTDOWN_ERR_TYPE: &str = "server_shutting_down";
pub(crate) const SHUTDOWN_ERR_MSG: &str = "Server forced shutdown after drain timeout elapsed";

/// One frame for every API served here: OpenAI clients raise on the `error` object in `data`,
/// Anthropic clients on the `error` event name.
fn shutdown_sse_event() -> Bytes {
    let data = json!({
        "type": "error",
        "error": {"type": SHUTDOWN_ERR_TYPE, "message": SHUTDOWN_ERR_MSG}
    });
    Bytes::from(format!("event: error\ndata: {data}\n\n"))
}

/// The last item of a cut body. An SSE stream that stands between two events gets the error
/// event; any other body is aborted, so that the transfer itself fails.
fn last_item(is_sse: bool, tail: [u8; 2]) -> io::Result<Bytes> {
    if is_sse && tail == *b"\n\n" {
        Ok(shutdown_sse_event())
    } else {
        Err(io::Error::new(
            io::ErrorKind::ConnectionAborted,
            SHUTDOWN_ERR_MSG,
        ))
    }
}

/// The last two bytes sent once `chunk` follows `tail`; chunks of a proxied stream may split an
/// event anywhere.
fn advance_tail(tail: [u8; 2], chunk: &[u8]) -> [u8; 2] {
    match chunk {
        [] => tail,
        [only] => [tail[1], *only],
        [.., first, second] => [*first, *second],
    }
}

/// Passes `body` through until it ends or the forced shutdown cuts it off. The cut drops `body`,
/// and with it everything it holds, before the last item goes out. A body that has ended by then
/// keeps its regular end.
pub(crate) fn cut_on_forced_shutdown<S>(
    body: S,
    is_sse: bool,
    force_rx: watch::Receiver<bool>,
) -> impl Stream<Item = io::Result<Bytes>> + Send
where
    S: Stream<Item = io::Result<Bytes>> + Send + Unpin,
{
    // Nothing sent yet counts as standing between two events.
    let state = (Some(body), force_rx, *b"\n\n");
    stream::unfold(state, move |(body, mut rx, tail)| async move {
        let mut body = body?;
        tokio::select! {
            biased;
            _ = wait_for_force_shutdown(&mut rx) => {
                // Everything was sent and only the end was not read yet: the response is complete.
                if let Some(None) = body.next().now_or_never() {
                    return None;
                }
                drop(body);
                Some((last_item(is_sse, tail), (None, rx, tail)))
            }
            item = body.next() => item.map(|item| {
                let tail = match &item {
                    Ok(chunk) => advance_tail(tail, chunk),
                    Err(_) => tail,
                };
                (item, (Some(body), rx, tail))
            }),
        }
    })
}

#[cfg(test)]
#[path = "shutdown_cut_tests.rs"]
mod tests;
