use crate::gguf::FileSlice;
use anyhow::{anyhow, bail, Context, Result};
#[cfg(target_os = "linux")]
use io_uring::{opcode, types, IoUring};
use std::ffi::CString;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::ptr;
use std::slice;

pub const ALIGN: usize = 4096;
pub const RING_DEPTH: u32 = 64;

pub struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
    capacity: usize,
}

// SAFETY: `AlignedBuf` is the unique owner of an exclusive heap allocation
// returned by `posix_memalign`. It never shares that allocation with another
// `AlignedBuf` (no `Clone`, and moving it transfers ownership), and all access
// goes through `&self` / `&mut self` slices derived from the same pointer.
// Sending the owning handle to another thread therefore cannot alias the
// buffer, and sharing `&AlignedBuf` across threads is safe because `&self`
// only ever yields immutable slices. Callers that hand raw pointers to
// io_uring (`DirectReadTarget`) are responsible for keeping the owning
// `AlignedBuf` alive and unmoved until `wait_direct_reads` reaps the CQEs.
unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    pub fn new(capacity: usize) -> Result<Self> {
        if capacity == 0 {
            return Ok(Self {
                ptr: ptr::null_mut(),
                len: 0,
                capacity: 0,
            });
        }
        let mut raw: *mut libc::c_void = ptr::null_mut();
        let ret = unsafe { libc::posix_memalign(&mut raw, ALIGN, capacity) };
        if ret != 0 {
            return Err(anyhow!(
                "posix_memalign({} bytes) failed with error {}",
                capacity,
                ret
            ));
        }
        let ptr = raw.cast::<u8>();
        unsafe {
            ptr::write_bytes(ptr, 0, capacity);
        }
        Ok(Self {
            ptr,
            len: capacity,
            capacity,
        })
    }

    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[allow(dead_code)]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    #[allow(dead_code)]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                libc::free(self.ptr.cast::<libc::c_void>());
            }
        }
    }
}

/// A zero-copy `O_DIRECT` read request aimed straight at caller-owned memory.
///
/// `file_offset` and `read_len` must be multiples of [`ALIGN`], and `buf_ptr`
/// must point at a live, [`ALIGN`]-aligned allocation with at least `read_len`
/// bytes of capacity. The caller guarantees the owning [`AlignedBuf`] stays
/// alive and unmoved until [`DirectUringReader::wait_direct_reads`] reaps the
/// completion, so NVMe DMA writes land directly in the final destination with
/// no intermediate staging buffer or `memcpy`.
#[derive(Debug, Clone, Copy)]
pub struct DirectReadTarget {
    pub file_offset: u64,
    pub read_len: usize,
    pub buf_ptr: *mut u8,
    /// Optional io_uring fixed-buffer index. When set and fixed buffers are
    /// registered, `submit_direct_reads` emits `ReadFixed` for this target.
    pub fixed_buf_index: Option<u16>,
}

#[cfg(target_os = "linux")]
pub struct DirectUringReader {
    fd: libc::c_int,
    ring: IoUring,
    file_size: u64,
    /// Expected byte count per submitted-but-not-yet-reaped direct read,
    /// indexed by the CQE `user_data`. `None` marks an already reaped slot.
    pending_lens: Vec<Option<usize>>,
    pending: usize,
    pub direct_io: bool,
    fixed_file_registered: bool,
    fixed_buffers_registered: bool,
    fixed_buf_lens: Vec<usize>,
    read_fixed_sqes: u64,
    read_normal_sqes: u64,
}

#[cfg(target_os = "linux")]
impl DirectUringReader {
    pub fn open(path: &Path) -> Result<Self> {
        let c_path = CString::new(path.as_os_str().as_bytes())
            .with_context(|| format!("path contains NUL byte: {}", path.display()))?;

        let direct_flags = libc::O_RDONLY | libc::O_DIRECT | libc::O_CLOEXEC;
        let mut fd = unsafe { libc::open(c_path.as_ptr(), direct_flags) };
        let mut direct_io = fd >= 0;
        if fd < 0 {
            fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
            if fd < 0 {
                return Err(std::io::Error::last_os_error())
                    .with_context(|| format!("failed to open {}", path.display()));
            }
            direct_io = false;
        }

        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstat(fd, &mut st) } != 0 {
            let err = std::io::Error::last_os_error();
            unsafe {
                libc::close(fd);
            }
            return Err(err).with_context(|| format!("failed to stat {}", path.display()));
        }

        let ring = {
            let mut builder = IoUring::builder();
            builder.setup_no_sqarray();
            builder
                .build(RING_DEPTH)
                .or_else(|_| IoUring::new(RING_DEPTH))
                .context("failed to create io_uring")?
        };
        let fixed_file_registered = ring.submitter().register_files(&[fd]).is_ok();

        Ok(Self {
            fd,
            ring,
            file_size: st.st_size.max(0) as u64,
            pending_lens: Vec::with_capacity(RING_DEPTH as usize),
            pending: 0,
            direct_io,
            fixed_file_registered,
            fixed_buffers_registered: false,
            fixed_buf_lens: Vec::new(),
            read_fixed_sqes: 0,
            read_normal_sqes: 0,
        })
    }

    /// Number of direct reads that were submitted but not yet reaped.
    #[allow(dead_code)]
    pub fn pending_direct_reads(&self) -> usize {
        self.pending
    }

    /// Register caller-owned buffers as fixed io_uring buffers for `ReadFixed`.
    /// Returns `true` on success; on failure (e.g. ENOMEM from low `ulimit -l`)
    /// returns `false` and leaves the reader usable with normal `Read`.
    pub fn register_fixed_buffers(&mut self, bufs: &[(*mut u8, usize)]) -> bool {
        if bufs.is_empty() {
            return false;
        }
        let mut iovecs: Vec<libc::iovec> = Vec::with_capacity(bufs.len());
        let mut lens: Vec<usize> = Vec::with_capacity(bufs.len());
        for &(ptr, len) in bufs {
            if ptr.is_null() || len == 0 || (ptr as usize) % ALIGN != 0 || len % ALIGN != 0 {
                return false;
            }
            iovecs.push(libc::iovec {
                iov_base: ptr as *mut libc::c_void,
                iov_len: len,
            });
            lens.push(len);
        }
        // SAFETY: iovecs point to caller-owned buffers that remain valid for the
        // lifetime of this reader (or until buffers are unregistered on drop).
        let ok = unsafe { self.ring.submitter().register_buffers(&iovecs) }.is_ok();
        if ok {
            self.fixed_buffers_registered = true;
            self.fixed_buf_lens = lens;
        }
        ok
    }

    #[allow(dead_code)]
    pub fn has_fixed_buffers(&self) -> bool {
        self.fixed_buffers_registered
    }

    pub fn read_fixed_sqes(&self) -> u64 {
        self.read_fixed_sqes
    }

    pub fn read_normal_sqes(&self) -> u64 {
        self.read_normal_sqes
    }

    /// Read `len` bytes at `offset` into a previously registered fixed buffer.
    /// Uses `ReadFixed` when fixed buffers are registered; falls back to a normal
    /// `Read` otherwise. Blocks until the completion is reaped.
    #[allow(dead_code)]
    pub fn read_fixed_into(
        &mut self,
        buf_index: u16,
        dst: *mut u8,
        offset: u64,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        if dst.is_null() {
            bail!("read_fixed_into: dst is null");
        }
        if offset.checked_add(len as u64).is_none() || offset + (len as u64) > self.file_size {
            bail!(
                "read_fixed_into [{}..{}) exceeds file size {}",
                offset,
                offset + len as u64,
                self.file_size
            );
        }

        let use_fixed = self.fixed_buffers_registered
            && (buf_index as usize) < self.fixed_buf_lens.len()
            && len <= self.fixed_buf_lens[buf_index as usize];

        if use_fixed {
            let sqe = if self.fixed_file_registered {
                opcode::ReadFixed::new(types::Fixed(0), dst, len as u32, buf_index)
                    .offset(offset)
                    .build()
                    .user_data(0xFFFF_FFFF_FFFF_FF00u64 | buf_index as u64)
            } else {
                opcode::ReadFixed::new(types::Fd(self.fd), dst, len as u32, buf_index)
                    .offset(offset)
                    .build()
                    .user_data(0xFFFF_FFFF_FFFF_FF00u64 | buf_index as u64)
            };
            unsafe {
                self.ring
                    .submission()
                    .push(&sqe)
                    .map_err(|e| anyhow!("failed to push ReadFixed SQE: {e:?}"))?;
            }
            self.read_fixed_sqes += 1;
        } else {
            let sqe = if self.fixed_file_registered {
                opcode::Read::new(types::Fixed(0), dst, len as u32)
                    .offset(offset)
                    .build()
                    .user_data(0xFFFF_FFFF_FFFF_FE00u64)
            } else {
                opcode::Read::new(types::Fd(self.fd), dst, len as u32)
                    .offset(offset)
                    .build()
                    .user_data(0xFFFF_FFFF_FFFF_FE00u64)
            };
            unsafe {
                self.ring
                    .submission()
                    .push(&sqe)
                    .map_err(|e| anyhow!("failed to push Read SQE: {e:?}"))?;
            }
            self.read_normal_sqes += 1;
        }

        self.ring.submit_and_wait(1).context("io_uring submit_and_wait failed")?;
        let cqe = loop {
            if let Some(cqe) = self.ring.completion().next() {
                break cqe;
            }
            self.ring.submit_and_wait(1).context("io_uring submit_and_wait failed")?;
        };
        let res = cqe.result();
        if res < 0 {
            return Err(std::io::Error::from_raw_os_error(-res))
                .with_context(|| format!("io_uring read_fixed_into failed with errno {}", -res));
        }
        if res as usize != len {
            bail!("short io_uring read_fixed_into: expected {} bytes, got {}", len, res);
        }
        Ok(())
    }

    /// Submit up to the ring capacity of zero-copy `O_DIRECT` reads directly
    /// into caller-owned [`AlignedBuf`] memory and return immediately while the
    /// NVMe DMA runs in the background.
    ///
    /// Returns the number of SQEs accepted (at most [`RING_DEPTH`] minus the
    /// number of already in-flight direct reads; `0` if the ring is currently
    /// full). Callers with more targets than ring capacity must chunk and call
    /// [`DirectUringReader::wait_direct_reads`] in between.
    pub fn submit_direct_reads(&mut self, targets: &[DirectReadTarget]) -> Result<usize> {
        let free = (RING_DEPTH as usize).saturating_sub(self.pending);
        let take = targets.len().min(free);
        if take == 0 {
            return Ok(0);
        }

        let mut fixed_pushed = 0u64;
        let mut normal_pushed = 0u64;
        for (i, target) in targets[..take].iter().enumerate() {
            if target.read_len == 0 {
                bail!("direct read target {i} has zero length");
            }
            if target.read_len % ALIGN != 0 || target.file_offset % ALIGN as u64 != 0 {
                bail!(
                    "direct read target {i} is not page aligned (offset {}, len {})",
                    target.file_offset,
                    target.read_len
                );
            }
            let ptr_align = ALIGN;
            if (target.buf_ptr as usize) % ptr_align != 0 {
                bail!(
                    "direct read target {i} buffer pointer {:p} is not {}-byte aligned",
                    target.buf_ptr,
                    ptr_align
                );
            }
            if target.file_offset.checked_add(target.read_len as u64).is_none()
                || target.file_offset + target.read_len as u64 > self.file_size
            {
                bail!(
                    "direct read target {i} [{}..{}) exceeds file size {}",
                    target.file_offset,
                    target.file_offset + target.read_len as u64,
                    self.file_size
                );
            }

            let slot = self.pending_lens.len();
            let use_fixed = target
                .fixed_buf_index
                .map(|buf_idx| {
                    self.fixed_buffers_registered
                        && (buf_idx as usize) < self.fixed_buf_lens.len()
                        && target.read_len <= self.fixed_buf_lens[buf_idx as usize]
                })
                .unwrap_or(false);

            if use_fixed {
                let buf_idx = target.fixed_buf_index.expect("checked above");
                let sqe = if self.fixed_file_registered {
                    opcode::ReadFixed::new(
                        types::Fixed(0),
                        target.buf_ptr,
                        target.read_len as u32,
                        buf_idx,
                    )
                    .offset(target.file_offset)
                    .build()
                    .user_data(slot as u64)
                } else {
                    opcode::ReadFixed::new(
                        types::Fd(self.fd),
                        target.buf_ptr,
                        target.read_len as u32,
                        buf_idx,
                    )
                    .offset(target.file_offset)
                    .build()
                    .user_data(slot as u64)
                };
                unsafe {
                    self.ring
                        .submission()
                        .push(&sqe)
                        .map_err(|e| anyhow!("failed to push direct-read ReadFixed SQE: {e:?}"))?;
                }
                fixed_pushed += 1;
            } else {
                let sqe = if self.fixed_file_registered {
                    opcode::Read::new(
                        types::Fixed(0),
                        target.buf_ptr,
                        target.read_len as u32,
                    )
                    .offset(target.file_offset)
                    .build()
                    .user_data(slot as u64)
                } else {
                    opcode::Read::new(
                        types::Fd(self.fd),
                        target.buf_ptr,
                        target.read_len as u32,
                    )
                    .offset(target.file_offset)
                    .build()
                    .user_data(slot as u64)
                };
                unsafe {
                    self.ring
                        .submission()
                        .push(&sqe)
                        .map_err(|e| anyhow!("failed to push direct-read SQE: {e:?}"))?;
                }
                normal_pushed += 1;
            }
            self.pending_lens.push(Some(target.read_len));
            self.pending += 1;
        }

        self.ring.submit().context("io_uring submit failed")?;
        self.read_fixed_sqes += fixed_pushed;
        self.read_normal_sqes += normal_pushed;
        Ok(take)
    }

    /// Block until at least `expected` direct reads have completed, reaping
    /// exactly `expected` CQEs. Returns the total number of bytes read.
    ///
    /// Any negative CQE result or short read is reported as an error.
    pub fn wait_direct_reads(&mut self, expected: usize) -> Result<u64> {
        if expected == 0 {
            return Ok(0);
        }
        if expected > self.pending {
            bail!(
                "wait_direct_reads asked for {expected} completions but only {} are in flight",
                self.pending
            );
        }

        let mut total: u64 = 0;
        let mut reaped = 0usize;
        // The first error is remembered but does not stop reaping: caller-owned
        // buffers stay alive until every submitted CQE has been consumed, even
        // if one read failed or returned short.
        let mut first_error: Option<anyhow::Error> = None;
        while reaped < expected {
            {
                let mut cq = self.ring.completion();
                while reaped < expected {
                    match cq.next() {
                        Some(cqe) => {
                            let res = cqe.result();
                            let slot = cqe.user_data() as usize;
                            let want = self
                                .pending_lens
                                .get_mut(slot)
                                .and_then(|entry| entry.take());
                            let result = if res < 0 {
                                Err(anyhow::Error::new(std::io::Error::from_raw_os_error(-res))
                                    .context(format!(
                                        "io_uring direct read failed with errno {}",
                                        -res
                                    )))
                            } else {
                                match want {
                                    Some(want) if res as usize == want => Ok(()),
                                    Some(want) => Err(anyhow!(
                                        "short io_uring direct read: expected {} bytes, got {}",
                                        want,
                                        res
                                    )),
                                    None => Err(anyhow!(
                                        "unexpected direct-read CQE user_data {slot}"
                                    )),
                                }
                            };
                            if result.is_ok() {
                                total += res as u64;
                            } else if first_error.is_none() {
                                first_error = Some(result.expect_err("error branch"));
                            }
                            // Every CQE consumes exactly one pending read even
                            // when its result is an error.
                            self.pending = self.pending.saturating_sub(1);
                            reaped += 1;
                        }
                        None => break,
                    }
                }
            }
            if reaped < expected {
                self.ring
                    .submit_and_wait(expected - reaped)
                    .context("io_uring submit_and_wait failed")?;
            }
        }

        if self.pending == 0 {
            self.pending_lens.clear();
        }
        match first_error {
            Some(err) => Err(err),
            None => Ok(total),
        }
    }

    pub fn read_slices(
        &mut self,
        slices: &[FileSlice],
        scratch: &mut Vec<AlignedBuf>,
    ) -> Result<u64> {
        let mut total_logical: u64 = 0;

        for chunk in slices.chunks(RING_DEPTH as usize) {
            // Precompute transport reads for this batch.
            let mut reads: Vec<(u64, usize)> = Vec::with_capacity(chunk.len());
            for slice in chunk {
                if slice.len == 0 {
                    continue;
                }
                let end = slice
                    .offset
                    .checked_add(slice.len)
                    .ok_or_else(|| anyhow!("slice offset overflow"))?;
                if end > self.file_size {
                    bail!(
                        "slice [{}..{}) exceeds file size {}",
                        slice.offset,
                        end,
                        self.file_size
                    );
                }

                let aligned_start = slice.offset / ALIGN as u64 * ALIGN as u64;
                let rounded_end = (end + ALIGN as u64 - 1) / ALIGN as u64 * ALIGN as u64;
                let aligned_end = rounded_end.min(self.file_size);
                let read_len = (aligned_end - aligned_start) as usize;
                if read_len == 0 {
                    continue;
                }

                while scratch.len() < reads.len() + 1 {
                    scratch.push(AlignedBuf::new(0)?);
                }
                let slot = reads.len();
                if scratch[slot].capacity() < read_len {
                    scratch[slot] = AlignedBuf::new(read_len)?;
                }
                reads.push((aligned_start, read_len));
                total_logical += slice.len;
            }

            if reads.is_empty() {
                continue;
            }

            for (slot, &(aligned_start, read_len)) in reads.iter().enumerate() {
                let buf_ptr = scratch[slot].as_mut_slice().as_mut_ptr();
                let sqe = if self.fixed_file_registered {
                    opcode::Read::new(types::Fixed(0), buf_ptr, read_len as u32)
                        .offset(aligned_start)
                        .build()
                        .user_data(slot as u64)
                } else {
                    opcode::Read::new(types::Fd(self.fd), buf_ptr, read_len as u32)
                        .offset(aligned_start)
                        .build()
                        .user_data(slot as u64)
                };
                unsafe {
                    self.ring
                        .submission()
                        .push(&sqe)
                        .map_err(|e| anyhow!("failed to push SQE: {e:?}"))?;
                }
                self.read_normal_sqes += 1;
            }

            let batch_len = reads.len();
            self.ring.submit().context("io_uring submit failed")?;

            let mut completed = 0usize;
            while completed < batch_len {
                {
                    let mut cq = self.ring.completion();
                    while completed < batch_len {
                        match cq.next() {
                            Some(cqe) => {
                                let res = cqe.result();
                                if res < 0 {
                                    return Err(std::io::Error::from_raw_os_error(-res))
                                        .with_context(|| {
                                            format!("io_uring read failed with errno {}", -res)
                                        });
                                }
                                let slot = cqe.user_data() as usize;
                                let expected = reads
                                    .get(slot)
                                    .map(|r| r.1)
                                    .ok_or_else(|| anyhow!("invalid CQE user_data {slot}"))?;
                                if res as usize != expected {
                                    return Err(anyhow!(
                                        "short io_uring read: expected {} bytes, got {}",
                                        expected,
                                        res
                                    ));
                                }
                                completed += 1;
                            }
                            None => break,
                        }
                    }
                }
                if completed < batch_len {
                    self.ring
                        .submit_and_wait(batch_len - completed)
                        .context("io_uring submit_and_wait failed")?;
                }
            }
        }

        Ok(total_logical)
    }
}

#[cfg(target_os = "linux")]
impl Drop for DirectUringReader {
    fn drop(&mut self) {
        if self.fixed_file_registered {
            let _ = self.ring.submitter().unregister_files();
        }
        if self.fd >= 0 {
            unsafe {
                libc::close(self.fd);
            }
        }
    }
}

/// Non-Linux counterpart of [`DirectUringReader`].
///
/// macOS has no `io_uring`; `F_NOCACHE` gives us the equivalent bypass of the
/// OS page cache, and `pread` performs the positioned reads. The public surface
/// is deliberately identical so the rest of `src/` is platform-agnostic.
#[cfg(not(target_os = "linux"))]
pub struct DirectUringReader {
    fd: libc::c_int,
    /// Queued positioned reads: (file offset, length, destination pointer).
    /// They are executed by `wait_direct_reads`, mirroring io_uring CQEs.
    pending: Vec<(u64, usize, *mut u8)>,
    file_size: u64,
    pub direct_io: bool,
    fixed_file_registered: bool,
    fixed_buffers_registered: bool,
    fixed_buf_lens: Vec<usize>,
    read_fixed_sqes: u64,
    read_normal_sqes: u64,
}

#[cfg(not(target_os = "linux"))]
impl DirectUringReader {
    pub fn open(path: &Path) -> Result<Self> {
        let c_path = CString::new(path.as_os_str().as_bytes())
            .with_context(|| format!("path contains NUL byte: {}", path.display()))?;

        let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
        if fd < 0 {
            return Err(std::io::Error::last_os_error())
                .with_context(|| format!("failed to open {}", path.display()));
        }

        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstat(fd, &mut st) } != 0 {
            let err = std::io::Error::last_os_error();
            unsafe {
                libc::close(fd);
            }
            return Err(err).with_context(|| format!("failed to stat {}", path.display()));
        }

        // On macOS, turn off page caching for this descriptor. A successful
        // fcntl means reads come straight from disk, like Linux O_DIRECT.
        #[allow(unused_mut)]
        let mut direct_io = false;
        #[cfg(target_os = "macos")]
        {
            let ret = unsafe { libc::fcntl(fd, libc::F_NOCACHE, 1) };
            if ret >= 0 {
                direct_io = true;
            }
        }

        Ok(Self {
            fd,
            pending: Vec::with_capacity(RING_DEPTH as usize),
            file_size: st.st_size.max(0) as u64,
            direct_io,
            fixed_buffers_registered: false,
            fixed_buf_lens: Vec::new(),
            read_fixed_sqes: 0,
            read_normal_sqes: 0,
        })
    }

    /// Number of positioned reads that were submitted but not yet completed.
    #[allow(dead_code)]
    pub fn pending_direct_reads(&self) -> usize {
        self.pending.len()
    }

    /// No io_uring on this platform; fixed-buffer registration is unsupported.
    pub fn register_fixed_buffers(&mut self, _bufs: &[(*mut u8, usize)]) -> bool {
        self.fixed_buffers_registered = false;
        self.fixed_buf_lens.clear();
        false
    }

    #[allow(dead_code)]
    pub fn has_fixed_buffers(&self) -> bool {
        self.fixed_buffers_registered
    }

    pub fn read_fixed_sqes(&self) -> u64 {
        self.read_fixed_sqes
    }

    pub fn read_normal_sqes(&self) -> u64 {
        self.read_normal_sqes
    }

    /// Fallback positioned read (no io_uring ReadFixed on this platform).
    #[allow(dead_code)]
    pub fn read_fixed_into(
        &mut self,
        _buf_index: u16,
        dst: *mut u8,
        offset: u64,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        if dst.is_null() {
            bail!("read_fixed_into: dst is null");
        }
        if offset.checked_add(len as u64).is_none() || offset + (len as u64) > self.file_size {
            bail!(
                "read_fixed_into [{}..{}) exceeds file size {}",
                offset,
                offset + len as u64,
                self.file_size
            );
        }
        let mut done = 0usize;
        while done < len {
            let ret = unsafe {
                libc::pread(
                    self.fd,
                    dst.add(done).cast::<libc::c_void>(),
                    len - done,
                    (offset + done as u64) as libc::off_t,
                )
            };
            if ret < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err)
                    .with_context(|| format!("pread failed at offset {}", offset + done as u64));
            }
            if ret == 0 {
                bail!(
                    "short pread: expected {} bytes, got {} at offset {}",
                    len,
                    done,
                    offset
                );
            }
            done += ret as usize;
        }
        Ok(())
    }

    /// Queue up to the ring capacity of positioned reads into caller-owned
    /// [`AlignedBuf`] memory. The reads themselves run in `wait_direct_reads`,
    /// just as io_uring CQEs are reaped there on Linux.
    pub fn submit_direct_reads(&mut self, targets: &[DirectReadTarget]) -> Result<usize> {
        let free = (RING_DEPTH as usize).saturating_sub(self.pending.len());
        let take = targets.len().min(free);
        if take == 0 {
            return Ok(0);
        }

        for (i, target) in targets[..take].iter().enumerate() {
            if target.read_len == 0 {
                bail!("direct read target {i} has zero length");
            }
            if target.read_len % ALIGN != 0 || target.file_offset % ALIGN as u64 != 0 {
                bail!(
                    "direct read target {i} is not page aligned (offset {}, len {})",
                    target.file_offset,
                    target.read_len
                );
            }
            let ptr_align = ALIGN;
            if (target.buf_ptr as usize) % ptr_align != 0 {
                bail!(
                    "direct read target {i} buffer pointer {:p} is not {}-byte aligned",
                    target.buf_ptr,
                    ptr_align
                );
            }
            if target.file_offset.checked_add(target.read_len as u64).is_none()
                || target.file_offset + target.read_len as u64 > self.file_size
            {
                bail!(
                    "direct read target {i} [{}..{}) exceeds file size {}",
                    target.file_offset,
                    target.file_offset + target.read_len as u64,
                    self.file_size
                );
            }
            self.pending
                .push((target.file_offset, target.read_len, target.buf_ptr));
            self.read_normal_sqes += 1;
        }

        Ok(take)
    }

    /// Execute `expected` queued positioned reads and return the total number
    /// of bytes read. `pread` is retried on `EINTR` and on partial reads until
    /// the full requested length has landed in the destination buffer.
    pub fn wait_direct_reads(&mut self, expected: usize) -> Result<u64> {
        if expected == 0 {
            return Ok(0);
        }
        if expected > self.pending.len() {
            bail!(
                "wait_direct_reads asked for {expected} completions but only {} are pending",
                self.pending.len()
            );
        }

        let mut total: u64 = 0;
        for (file_offset, read_len, buf_ptr) in self.pending.drain(..expected) {
            let mut done = 0usize;
            while done < read_len {
                let ret = unsafe {
                    libc::pread(
                        self.fd,
                        buf_ptr.add(done).cast::<libc::c_void>(),
                        read_len - done,
                        (file_offset + done as u64) as libc::off_t,
                    )
                };
                if ret < 0 {
                    let err = std::io::Error::last_os_error();
                    if err.kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    return Err(err).with_context(|| {
                        format!("pread failed at offset {}", file_offset + done as u64)
                    });
                }
                if ret == 0 {
                    bail!(
                        "short pread: expected {} bytes, got {} at offset {}",
                        read_len,
                        done,
                        file_offset
                    );
                }
                done += ret as usize;
            }
            total += read_len as u64;
        }
        Ok(total)
    }

    pub fn read_slices(
        &mut self,
        slices: &[FileSlice],
        scratch: &mut Vec<AlignedBuf>,
    ) -> Result<u64> {
        let mut total_logical: u64 = 0;

        for chunk in slices.chunks(RING_DEPTH as usize) {
            // Precompute positioned reads for this batch.
            let mut reads: Vec<(u64, usize)> = Vec::with_capacity(chunk.len());
            for slice in chunk {
                if slice.len == 0 {
                    continue;
                }
                let end = slice
                    .offset
                    .checked_add(slice.len)
                    .ok_or_else(|| anyhow!("slice offset overflow"))?;
                if end > self.file_size {
                    bail!(
                        "slice [{}..{}) exceeds file size {}",
                        slice.offset,
                        end,
                        self.file_size
                    );
                }

                let aligned_start = slice.offset / ALIGN as u64 * ALIGN as u64;
                let rounded_end = (end + ALIGN as u64 - 1) / ALIGN as u64 * ALIGN as u64;
                let aligned_end = rounded_end.min(self.file_size);
                let read_len = (aligned_end - aligned_start) as usize;
                if read_len == 0 {
                    continue;
                }

                while scratch.len() < reads.len() + 1 {
                    scratch.push(AlignedBuf::new(0)?);
                }
                let slot = reads.len();
                if scratch[slot].capacity() < read_len {
                    scratch[slot] = AlignedBuf::new(read_len)?;
                }
                reads.push((aligned_start, read_len));
                total_logical += slice.len;
            }

            if reads.is_empty() {
                continue;
            }

            let targets: Vec<DirectReadTarget> = reads
                .iter()
                .enumerate()
                .map(|(slot, &(aligned_start, read_len))| DirectReadTarget {
                    file_offset: aligned_start,
                    read_len,
                    buf_ptr: scratch[slot].as_mut_slice().as_mut_ptr(),
                    fixed_buf_index: None,
                })
                .collect();

            let submitted = self.submit_direct_reads(&targets)?;
            if submitted != targets.len() {
                bail!(
                    "submitted {submitted} of {} positioned reads",
                    targets.len()
                );
            }
            let _ = self.wait_direct_reads(submitted)?;
        }

        Ok(total_logical)
    }
}

// SAFETY: queued pointers refer to `AlignedBuf` allocations owned by the same
// backend (held behind a Mutex when serving) and are dereferenced only by the
// thread that calls `wait_direct_reads`, before those buffers are recycled.
#[cfg(not(target_os = "linux"))]
unsafe impl Send for DirectUringReader {}

#[cfg(not(target_os = "linux"))]
impl Drop for DirectUringReader {
    fn drop(&mut self) {
        if self.fd >= 0 {
            unsafe {
                libc::close(self.fd);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn aligned_buf_basics() {
        let mut buf = AlignedBuf::new(8192).unwrap();
        assert_eq!(buf.len(), 8192);
        assert_eq!(buf.capacity(), 8192);
        assert_eq!(buf.as_slice().len(), 8192);
        assert_eq!(buf.as_slice().as_ptr() as usize % ALIGN, 0);
        buf.as_mut_slice()[0] = 42;
        assert_eq!(buf.as_slice()[0], 42);
    }

    #[test]
    fn read_slices_unaligned_offsets() -> Result<()> {
        let data: Vec<u8> = (0..8192u32).map(|v| (v % 251) as u8).collect();
        let mut path = std::env::temp_dir();
        path.push(format!("oxide-flash-io-test-{}.bin", std::process::id()));
        {
            let mut f = std::fs::File::create(&path)?;
            f.write_all(&data)?;
            f.sync_all()?;
        }

        let result = (|| -> Result<()> {
            let mut reader = DirectUringReader::open(&path)?;
            let slices = [
                FileSlice {
                    offset: 13,
                    len: 1000, shard_index: 0 },
                FileSlice {
                    offset: 5000,
                    len: 150, shard_index: 0 },
                FileSlice {
                    offset: 7001,
                    len: 900, shard_index: 0 },
            ];
            let mut scratch = Vec::new();
            let total = reader.read_slices(&slices, &mut scratch)?;
            assert_eq!(total, 1000 + 150 + 900);

            for (idx, s) in slices.iter().enumerate() {
                let needed = ((s.offset as usize + s.len as usize + ALIGN - 1) / ALIGN) * ALIGN;
                // buf_len = min(rounded_end, file_size) - aligned_start
                let aligned_start = s.offset as usize / ALIGN * ALIGN;
                let rounded_end = ((s.offset as usize + s.len as usize + ALIGN - 1) / ALIGN) * ALIGN;
                let aligned_end = rounded_end.min(data.len());
                let read_len = aligned_end - aligned_start;
                assert!(needed >= read_len);
                let buf = &scratch[idx];
                assert_eq!(&buf.as_slice()[..read_len], &data[aligned_start..aligned_end]);
                let shift = s.offset as usize - aligned_start;
                assert_eq!(
                    &buf.as_slice()[shift..shift + s.len as usize],
                    &data[s.offset as usize..s.offset as usize + s.len as usize]
                );
            }
            Ok(())
        })();

        let _ = std::fs::remove_file(&path);
        result
    }

    #[test]
    fn submit_and_wait_direct_reads_into_aligned_bufs() -> Result<()> {
        let data: Vec<u8> = (0..3 * ALIGN).map(|v| (v % 251) as u8).collect();
        let path = std::env::temp_dir().join(format!(
            "oxide-flash-direct-io-test-{}.bin",
            std::process::id()
        ));
        {
            let mut f = std::fs::File::create(&path)?;
            f.write_all(&data)?;
            f.sync_all()?;
        }

        let result = (|| -> Result<()> {
            let mut reader = DirectUringReader::open(&path)?;

            // Final destinations: page-aligned buffers owned by the caller.
            let mut bufs: Vec<AlignedBuf> = (0..3)
                .map(|_| AlignedBuf::new(ALIGN))
                .collect::<Result<Vec<_>>>()?;
            let addrs: Vec<usize> = bufs.iter().map(|b| b.as_ptr() as usize).collect();

            let targets: Vec<DirectReadTarget> = bufs
                .iter_mut()
                .enumerate()
                .map(|(i, buf)| DirectReadTarget {
                    file_offset: (i * ALIGN) as u64,
                    read_len: ALIGN,
                    buf_ptr: buf.as_mut_ptr(),
                    fixed_buf_index: None,
                })
                .collect();

            let submitted = reader.submit_direct_reads(&targets)?;
            assert_eq!(submitted, 3);
            assert_eq!(reader.pending_direct_reads(), 3);

            let read = reader.wait_direct_reads(submitted)?;
            assert_eq!(read, (3 * ALIGN) as u64);
            assert_eq!(reader.pending_direct_reads(), 0);

            // The bytes landed directly in the caller's allocations: no buffer
            // swap, no intermediate staging copy.
            for (i, buf) in bufs.iter().enumerate() {
                assert_eq!(buf.as_ptr() as usize, addrs[i], "buffer pointer changed");
                assert_eq!(&buf.as_slice()[..], &data[i * ALIGN..(i + 1) * ALIGN]);
            }
            Ok(())
        })();

        let _ = std::fs::remove_file(&path);
        result
    }

    #[test]
    fn register_fixed_buffers_and_read_fixed_into_roundtrip() -> Result<()> {
        let data: Vec<u8> = (0..(2 * ALIGN)).map(|v| ((v * 7) % 251) as u8).collect();
        let path = std::env::temp_dir().join(format!(
            "oxide-flash-fixed-read-test-{}.bin",
            std::process::id()
        ));
        {
            let mut f = std::fs::File::create(&path)?;
            f.write_all(&data)?;
            f.sync_all()?;
        }

        let result = (|| -> Result<()> {
            let mut reader = DirectUringReader::open(&path)?;
            let mut bufs: Vec<AlignedBuf> = (0..2)
                .map(|_| AlignedBuf::new(ALIGN))
                .collect::<Result<Vec<_>>>()?;

            let reg: Vec<(*mut u8, usize)> = bufs
                .iter_mut()
                .map(|b| (b.as_mut_ptr(), b.capacity()))
                .collect();
            let registered = reader.register_fixed_buffers(&reg);
            // May succeed (Linux io_uring) or gracefully fall back (non-Linux / ENOMEM).
            assert_eq!(reader.has_fixed_buffers(), registered);

            // Read first page into buf 0.
            let ptr0 = bufs[0].as_mut_ptr();
            reader.read_fixed_into(0, ptr0, 0, ALIGN)?;
            assert_eq!(&bufs[0].as_slice()[..ALIGN], &data[0..ALIGN]);

            // Read second page into buf 1.
            let ptr1 = bufs[1].as_mut_ptr();
            reader.read_fixed_into(1, ptr1, ALIGN as u64, ALIGN)?;
            assert_eq!(&bufs[1].as_slice()[..ALIGN], &data[ALIGN..2 * ALIGN]);

            // Out-of-bounds read should fail cleanly.
            let oob = reader.read_fixed_into(0, ptr0, (3 * ALIGN) as u64, ALIGN);
            assert!(oob.is_err());

            Ok(())
        })();

        let _ = std::fs::remove_file(&path);
        result
    }

    #[test]
    fn submit_direct_reads_mixed_fixed_and_normal_targets() -> Result<()> {
        let data: Vec<u8> = (0..(3 * ALIGN)).map(|v| ((v * 13 + 7) % 251) as u8).collect();
        let path = std::env::temp_dir().join(format!(
            "oxide-flash-mixed-direct-read-test-{}.bin",
            std::process::id()
        ));
        {
            let mut f = std::fs::File::create(&path)?;
            f.write_all(&data)?;
            f.sync_all()?;
        }

        let result = (|| -> Result<()> {
            let mut reader = DirectUringReader::open(&path)?;
            let mut bufs: Vec<AlignedBuf> = (0..2)
                .map(|_| AlignedBuf::new(ALIGN))
                .collect::<Result<Vec<_>>>()?;

            // Register only buf 0 as fixed buffer index 0. Registration may be
            // unsupported (non-Linux / ENOMEM); submit_direct_reads must still work
            // by falling back to normal Read.
            let ptr0 = bufs[0].as_mut_ptr();
            let reg = vec![(ptr0, bufs[0].capacity())];
            let registered = reader.register_fixed_buffers(&reg);
            assert_eq!(reader.has_fixed_buffers(), registered);

            let targets = vec![
                DirectReadTarget {
                    file_offset: 0,
                    read_len: ALIGN,
                    buf_ptr: bufs[0].as_mut_ptr(),
                    fixed_buf_index: Some(0),
                },
                DirectReadTarget {
                    file_offset: ALIGN as u64,
                    read_len: ALIGN,
                    buf_ptr: bufs[1].as_mut_ptr(),
                    fixed_buf_index: None,
                },
            ];

            let submitted = reader.submit_direct_reads(&targets)?;
            assert_eq!(submitted, 2);
            let read = reader.wait_direct_reads(submitted)?;
            assert_eq!(read, (2 * ALIGN) as u64);

            assert_eq!(&bufs[0].as_slice()[..ALIGN], &data[0..ALIGN]);
            assert_eq!(&bufs[1].as_slice()[..ALIGN], &data[ALIGN..2 * ALIGN]);
            if reader.has_fixed_buffers() {
                assert_eq!(reader.read_fixed_sqes(), 1);
                assert_eq!(reader.read_normal_sqes(), 1);
            } else {
                assert_eq!(reader.read_fixed_sqes(), 0);
                assert_eq!(reader.read_normal_sqes(), 2);
            }

            Ok(())
        })();

        let _ = std::fs::remove_file(&path);
        result
    }

    #[test]
    fn fixed_buffers_require_4k_alignment_and_reject_misaligned_targets() -> Result<()> {
        let data: Vec<u8> = (0..(2 * ALIGN)).map(|v| (v % 251) as u8).collect();
        let path = std::env::temp_dir().join(format!(
            "oxide-flash-fixed-align-test-{}.bin",
            std::process::id()
        ));
        {
            let mut f = std::fs::File::create(&path)?;
            f.write_all(&data)?;
            f.sync_all()?;
        }

        let result = (|| -> Result<()> {
            let mut reader = DirectUringReader::open(&path)?;
            let mut buf = AlignedBuf::new(2 * ALIGN)?;

            // Misaligned pointer (offset by 512 bytes) must be rejected by register_fixed_buffers.
            let misaligned_ptr = unsafe { buf.as_mut_ptr().add(512) };
            assert!(!reader.register_fixed_buffers(&[(misaligned_ptr, ALIGN)]));
            assert!(!reader.has_fixed_buffers());

            // Non-4K-multiple length must also be rejected.
            assert!(!reader.register_fixed_buffers(&[(buf.as_mut_ptr(), ALIGN + 512)]));
            assert!(!reader.has_fixed_buffers());

            // submit_direct_reads must enforce 4K pointer alignment even for fixed_buf_index.is_some().
            let bad_target = DirectReadTarget {
                file_offset: 0,
                read_len: ALIGN,
                buf_ptr: misaligned_ptr,
                fixed_buf_index: Some(0),
            };
            let err = reader
                .submit_direct_reads(&[bad_target])
                .expect_err("512B-aligned pointer must be rejected for direct reads");
            assert!(err.to_string().contains("4096-byte aligned"));
            Ok(())
        })();

        let _ = std::fs::remove_file(&path);
        result
    }

    #[test]
    fn reader_works_across_threads_with_registered_fd() -> Result<()> {
        let data: Vec<u8> = (0..(2 * ALIGN)).map(|v| ((v * 7 + 3) % 251) as u8).collect();
        let path = std::env::temp_dir().join(format!(
            "oxide-flash-xthread-io-test-{}.bin",
            std::process::id()
        ));
        {
            let mut f = std::fs::File::create(&path)?;
            f.write_all(&data)?;
            f.sync_all()?;
        }

        let result = (|| -> Result<()> {
            let reader = DirectUringReader::open(&path)?;
            let handle = std::thread::spawn(move || -> Result<Vec<u8>> {
                let mut reader = reader;
                let mut buf = AlignedBuf::new(2 * ALIGN)?;
                let target = DirectReadTarget {
                    file_offset: 0,
                    read_len: 2 * ALIGN,
                    buf_ptr: buf.as_mut_ptr(),
                    fixed_buf_index: None,
                };
                let submitted = reader.submit_direct_reads(&[target])?;
                assert_eq!(submitted, 1);
                let bytes = reader.wait_direct_reads(1)?;
                assert_eq!(bytes as usize, 2 * ALIGN);
                Ok(buf.as_slice().to_vec())
            });
            let got = handle.join().expect("io worker thread panicked")?;
            assert_eq!(got, data);
            Ok(())
        })();

        let _ = std::fs::remove_file(&path);
        result
    }
}
