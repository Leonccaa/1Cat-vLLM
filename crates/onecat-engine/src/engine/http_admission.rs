// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! RAII tracking for HTTP generation requests in pre-submit parsing/tokenization.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::OnecatEngine;
use super::types::SharedState;

struct HttpAdmissionInner {
    shared: Arc<SharedState>,
    released: AtomicBool,
}

impl HttpAdmissionInner {
    #[inline]
    fn release(&self) {
        if !self.released.swap(true, Ordering::AcqRel)
            && self
                .shared
                .pending_http_admissions
                .fetch_sub(1, Ordering::AcqRel)
                == 1
        {
            let _g = self.shared.incoming.lock();
            self.shared.wake.notify_all();
        }
    }
}

impl Drop for HttpAdmissionInner {
    fn drop(&mut self) {
        self.release();
    }
}

/// RAII ticket tracking an in-flight HTTP generation request before engine submission
/// (body read + JSON parse + chat template + tokenization). Used by the DP coordinator
/// to pair simultaneous bursts without imposing blind idle waits on true solo requests.
#[derive(Clone)]
pub struct HttpAdmissionTicket {
    inner: Arc<HttpAdmissionInner>,
}

impl HttpAdmissionTicket {
    pub(crate) fn acquire(shared: Arc<SharedState>) -> Self {
        shared
            .pending_http_admissions
            .fetch_add(1, Ordering::AcqRel);
        Self {
            inner: Arc::new(HttpAdmissionInner {
                shared,
                released: AtomicBool::new(false),
            }),
        }
    }

    /// Explicitly marks this HTTP request as submitted (or rejected) so the DP coordinator
    /// wakes immediately if it was waiting for peer arrivals. Idempotent.
    #[inline]
    pub fn release(&self) {
        self.inner.release();
    }
}

impl OnecatEngine {
    /// Acquires an RAII ticket marking an HTTP request in pre-submit parsing/tokenization.
    pub fn begin_http_admission(&self) -> HttpAdmissionTicket {
        HttpAdmissionTicket::acquire(Arc::clone(&self.shared))
    }
}
