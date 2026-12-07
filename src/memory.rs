//! Host RAM cap: `total physical RAM - margin`, or an explicit ceiling.
//!
//! The cap bounds memory the process owns outright (baked tensors, LoRA factors, parked conversation states). The
//! mmapped GGUF is page cache the OS can evict, so a model larger than RAM still loads and streams.

/// Total physical RAM in bytes, or `None` if undetectable. On Linux the memory limit of the process's cgroup when it
/// is lower: a container sees the host's MemTotal (issue #132), and its page cache counts toward the limit.
pub fn total_ram() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let m = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let kb = m.lines().find_map(|l| l.strip_prefix("MemTotal:")?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok());
        if let Some(k) = kb {
            return Some(cgroup_limit().map_or(k << 10, |c| c.min(k << 10)));
        }
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemStatus {
            len: u32,
            load: u32,
            total: u64,
            avail: u64,
            rest: [u64; 5],
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(m: *mut MemStatus) -> i32;
        }
        let mut m = MemStatus { len: size_of::<MemStatus>() as u32, load: 0, total: 0, avail: 0, rest: [0; 5] };
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 && m.total > 0 {
            return Some(m.total);
        }
    }
    None
}

/// RAM that programs can still take (Linux MemAvailable or Windows ullAvailPhys), or `None`.
pub fn available_ram() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let m = std::fs::read_to_string("/proc/meminfo").ok()?;
        return m.lines().find_map(|l| l.strip_prefix("MemAvailable:")?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok()).map(|k| k << 10);
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemStatus {
            len: u32,
            load: u32,
            total: u64,
            avail: u64,
            rest: [u64; 5],
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(m: *mut MemStatus) -> i32;
        }
        let mut m = MemStatus { len: size_of::<MemStatus>() as u32, load: 0, total: 0, avail: 0, rest: [0; 5] };
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 && m.avail > 0 {
            return Some(m.avail);
        }
    }
    #[allow(unreachable_code)]
    None
}

/// This process's memory: working set and commit charge (the numbers Task Manager shows), for the logs and `/stats`.
pub fn process_mem() -> Option<(u64, u64)> {
    #[cfg(windows)]
    {
        // PROCESS_MEMORY_COUNTERS_EX: 2 DWORDs and 9 SIZE_Ts (80 bytes on x64); `private` (PrivateUsage) is the commit.
        #[repr(C)]
        struct Pmc {
            cb: u32, faults: u32, peak_ws: usize, ws: usize, peak_pf: usize, pf: usize,
            peak_paged: usize, paged: usize, peak_np: usize, np: usize, pagefile: usize, private: usize,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn K32GetProcessMemoryInfo(h: isize, m: *mut Pmc, cb: u32) -> i32;
            fn GetCurrentProcess() -> isize;
        }
        let mut m = Pmc { cb: size_of::<Pmc>() as u32, faults: 0, peak_ws: 0, ws: 0, peak_pf: 0, pf: 0,
            peak_paged: 0, paged: 0, peak_np: 0, np: 0, pagefile: 0, private: 0 };
        if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut m, m.cb) } != 0 {
            return Some((m.ws as u64, m.private as u64));
        }
    }
    #[cfg(target_os = "linux")]
    {
        // statm: size resident shared text lib data dt (in pages)
        let m = std::fs::read_to_string("/proc/self/statm").ok()?;
        let rss: u64 = m.split_whitespace().nth(1)?.parse().ok()?;
        return Some((rss * 4096, rss * 4096));
    }
    #[allow(unreachable_code)]
    None
}

/// The RAM this process has committed, for the logs.
pub fn process_ram() -> Option<u64> { process_mem().map(|(_, commit)| commit) }

/// A line for the memory log: process working set and commit, the free and total system RAM.
pub fn mem_log(tag: &str) -> String {
    let (ws, commit) = process_mem().unwrap_or((0, 0));
    let free = available_ram().unwrap_or(0);
    let total = total_ram().unwrap_or(0);
    format!("mem: process ws {} MB, commit {} MB; system RAM {} of {} MB free ({tag})",
        ws >> 20, commit >> 20, free >> 20, total >> 20)
}

/// Log that line every `ms` milliseconds in the background (`STRATA_MEM_LOG`, 0 turns it off).
pub fn mem_log_start(ms: u64) {
    if ms == 0 { return }
    std::thread::spawn(move || loop {
        std::thread::sleep(std::time::Duration::from_millis(ms));
        crate::say!("{}", mem_log("periodic"));
    });
}

/// The memory limit of this process's cgroup: v2 `memory.max` of its own cgroup or one above it (a container sees
/// its own as the root), else v1 `memory.limit_in_bytes`. `None` without a limit.
#[cfg(target_os = "linux")]
fn cgroup_limit() -> Option<u64> {
    let own = std::fs::read_to_string("/proc/self/cgroup").ok()
        .and_then(|c| c.lines().find_map(|l| l.strip_prefix("0::").map(str::to_owned))).unwrap_or_default();
    let mut dir = std::path::PathBuf::from(format!("/sys/fs/cgroup{}", own.trim_end_matches('/')));
    let read = |p: std::path::PathBuf| std::fs::read_to_string(p).ok()?.trim().parse::<u64>().ok();
    let mut lim: Option<u64> = None;
    loop {
        if let Some(v) = read(dir.join("memory.max")) { lim = Some(lim.map_or(v, |l| l.min(v))); }
        if !dir.pop() || !dir.starts_with("/sys/fs/cgroup") { break; }
    }
    lim.or_else(|| read("/sys/fs/cgroup/memory/memory.limit_in_bytes".into()))
}

/// Usable cap in bytes: `max_ram` if nonzero, else `total - margin`. `None` means unlimited (RAM undetectable).
pub fn ram_cap(margin: u64, max_ram: u64) -> Option<u64> {
    if max_ram > 0 {
        return Some(max_ram);
    }
    Some(total_ram()?.saturating_sub(margin))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_max_ram_wins() {
        assert_eq!(ram_cap(512 << 20, 8 << 30), Some(8 << 30));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cgroup_limit_caps_total() {
        if let (Some(t), Some(c)) = (total_ram(), cgroup_limit()) { assert!(t <= c); }
    }

    #[test]
    fn margin_is_subtracted() {
        if let Some(t) = total_ram() {
            assert_eq!(ram_cap(1 << 30, 0), Some(t.saturating_sub(1 << 30)));
        }
    }
}
