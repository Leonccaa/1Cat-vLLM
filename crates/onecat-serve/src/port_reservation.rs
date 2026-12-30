// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! The HTTP port, taken before the model is loaded and served after it.
//!
//! Until [`ReservedPort::listen`] the socket is bound but not listening: a connect is refused at
//! once, so a health probe sees the same "nothing there yet" as without a reservation and nothing
//! waits in a queue for minutes. No other server can listen on the port meanwhile.

use std::io;
use std::net::{SocketAddr, ToSocketAddrs};

use anyhow::{Context, Result};
use tokio::net::{TcpListener, TcpSocket};

/// Pending connections the listener keeps, as `TcpListener::bind` does.
const LISTEN_BACKLOG: u32 = 1024;

/// A bound, not yet listening HTTP port.
#[derive(Debug)]
pub struct ReservedPort {
    socket: TcpSocket,
}

impl ReservedPort {
    /// Binds the first address of `host` that takes `port`. Must be called within a Tokio runtime.
    pub fn bind(host: &str, port: u16) -> Result<Self> {
        let mut last = None;
        let addresses = (host, port)
            .to_socket_addrs()
            .with_context(|| format!("cannot resolve the HTTP host {host}"))?;
        for address in addresses {
            match bound_socket(address) {
                Ok(socket) => return Ok(Self { socket }),
                Err(error) => last = Some(error),
            }
        }
        match last {
            Some(error) => Err(error),
            None => Err(io::Error::from(io::ErrorKind::AddrNotAvailable)),
        }
        .with_context(|| {
            format!(
                "cannot bind the HTTP port {host}:{port}; another server, or a process left over \
                 from an earlier run, may hold it"
            )
        })
    }

    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.socket.local_addr()
    }

    /// Starts to accept connections.
    pub fn listen(self) -> io::Result<TcpListener> {
        self.socket.set_reuseaddr(true)?;
        self.socket.listen(LISTEN_BACKLOG)
    }
}

fn bound_socket(address: SocketAddr) -> io::Result<TcpSocket> {
    // Some kernels let a second socket bind a port that is only held; all of them refuse to let
    // it listen. So the port is free only if a socket can listen on it, which is closed at once.
    drop(bind_reusable(address)?.listen(1)?);
    let socket = bind_reusable(address)?;
    // Off while the port is only held, since two sockets with it on may both bind one port.
    socket.set_reuseaddr(false)?;
    Ok(socket)
}

/// Binds with `SO_REUSEADDR`, so that connections of an earlier run in TIME_WAIT do not stop it.
fn bind_reusable(address: SocketAddr) -> io::Result<TcpSocket> {
    let socket = match address {
        SocketAddr::V4(_) => TcpSocket::new_v4()?,
        SocketAddr::V6(_) => TcpSocket::new_v6()?,
    };
    socket.set_reuseaddr(true)?;
    socket.bind(address)?;
    Ok(socket)
}

#[cfg(test)]
mod tests {
    use std::net::TcpStream;

    use super::*;

    #[tokio::test]
    async fn a_reserved_port_refuses_connects_and_other_servers_until_it_listens() {
        let reserved = ReservedPort::bind("127.0.0.1", 0).unwrap();
        let address = reserved.local_addr().unwrap();
        let refused = TcpStream::connect(address).unwrap_err();
        assert_eq!(refused.kind(), io::ErrorKind::ConnectionRefused);
        // Both bind as servers do, with SO_REUSEADDR on.
        assert!(TcpListener::bind(address).await.is_err());
        assert!(ReservedPort::bind("127.0.0.1", address.port()).is_err());
        let listener = reserved.listen().unwrap();
        TcpStream::connect(address).unwrap();
        listener.accept().await.unwrap();
    }

    #[tokio::test]
    async fn a_port_with_connections_of_an_earlier_server_can_be_reserved() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let client = TcpStream::connect(address).unwrap();
        // The server closes first: its side of the connection stays in TIME_WAIT.
        drop(listener.accept().await.unwrap());
        drop(listener);
        drop(client);
        let reserved = ReservedPort::bind("127.0.0.1", address.port()).unwrap();
        reserved.listen().unwrap();
    }
}
