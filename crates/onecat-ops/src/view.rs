// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// A byte range of a device allocation: the way one allocation is cut into
// several buffers (a caller's scratch arena, where buffers that are never live together share
// memory).

use std::sync::Arc;

use anyhow::{Result, bail};
use onecat_sys::DeviceBuffer;

use crate::mem::{DeviceMutPtr, DevicePtr};

/// `len` bytes at `offset` of a shared device allocation. A view keeps its allocation alive, so
/// it cannot dangle; it does not stop two views from overlapping (that is the point of an arena),
/// so the owner of the layout decides which views may be used at the same time.
#[derive(Clone)]
pub struct DeviceView {
    buffer: Arc<DeviceBuffer>,
    offset: usize,
    len: usize,
}

impl DeviceView {
    /// The whole allocation.
    pub fn of(buffer: Arc<DeviceBuffer>) -> Self {
        let len = buffer.len();
        Self {
            buffer,
            offset: 0,
            len,
        }
    }

    /// The `len` bytes at `offset` of this view; an error if they reach past its end.
    pub fn sub(&self, offset: usize, len: usize) -> Result<Self> {
        match offset.checked_add(len) {
            Some(end) if end <= self.len => Ok(Self {
                buffer: Arc::clone(&self.buffer),
                offset: self.offset + offset,
                len,
            }),
            _ => bail!(
                "sub-view of {len} bytes at offset {offset} reaches past the view's {} bytes",
                self.len
            ),
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn ptr(&self) -> DevicePtr {
        DevicePtr::from_buf_offset(&self.buffer, self.offset)
    }

    pub fn mut_ptr(&self) -> DeviceMutPtr {
        DeviceMutPtr::from_buf_offset(&self.buffer, self.offset)
    }

    pub fn as_ptr(&self) -> *const std::ffi::c_void {
        self.ptr().as_ptr()
    }

    pub fn as_mut_ptr(&self) -> *mut std::ffi::c_void {
        self.mut_ptr().as_mut_ptr()
    }
}

impl From<&DeviceView> for DevicePtr {
    fn from(view: &DeviceView) -> Self {
        view.ptr()
    }
}

impl From<&DeviceView> for DeviceMutPtr {
    fn from(view: &DeviceView) -> Self {
        view.mut_ptr()
    }
}
