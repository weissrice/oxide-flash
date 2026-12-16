use crate::gguf::FileSlice;
use anyhow::{anyhow, bail, Context, Result};
use io_uring::{opcode, types, IoUring};
use std::ffi::CString;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::ptr;
use std::slice;

pub const ALIGN: usize = 4096;
const RING_DEPTH: u32 = 64;

pub struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
    capacity: usize,
}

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

pub struct DirectUringReader {
    fd: libc::c_int,
    ring: IoUring,
    file_size: u64,
    pub direct_io: bool,
}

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

        let ring = IoUring::new(RING_DEPTH).context("failed to create io_uring")?;

        Ok(Self {
            fd,
            ring,
            file_size: st.st_size.max(0) as u64,
            direct_io,
        })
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
                let sqe = opcode::Read::new(types::Fd(self.fd), buf_ptr, read_len as u32)
                    .offset(aligned_start)
                    .build()
                    .user_data(slot as u64);
                unsafe {
                    self.ring
                        .submission()
                        .push(&sqe)
                        .map_err(|e| anyhow!("failed to push SQE: {e:?}"))?;
                }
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
                    len: 1000,
                },
                FileSlice {
                    offset: 5000,
                    len: 150,
                },
                FileSlice {
                    offset: 7001,
                    len: 900,
                },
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
}
