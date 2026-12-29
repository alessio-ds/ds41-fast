//! The memory for the pixels of new images (`DS41_VISION_HOST_MIB`). More than the default also needs free RAM, at the
//! start and for each request.

use std::sync::atomic::{AtomicUsize, Ordering};

const MIB: usize = 1 << 20;
pub const DEFAULT_HOST_PATCH_BYTES: usize = 256 * MIB;

static HOST_PATCH_BYTES: AtomicUsize = AtomicUsize::new(DEFAULT_HOST_PATCH_BYTES);

pub fn host_patch_bytes() -> usize {
    HOST_PATCH_BYTES.load(Ordering::Relaxed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub host_patch_bytes: usize,
}

impl Limits {
    pub fn from_env() -> Result<Self, String> {
        Self::parse(|name| std::env::var_os(name).map(|v| v.to_string_lossy().into_owned()))
    }

    fn parse(get: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
        let mib = |name: &str, default: usize, min: usize, max: usize| match get(name) {
            Some(v) if !v.trim().is_empty() => match v.trim().parse::<usize>() {
                Ok(n) if (min..=max).contains(&n) => Ok(n * MIB),
                _ => Err(format!("{name}={v}: expected a whole number of MiB from {min} to {max}")),
            },
            _ => Ok(default),
        };
        Ok(Self { host_patch_bytes: mib("DS41_VISION_HOST_MIB", DEFAULT_HOST_PATCH_BYTES, 256, 1024)? })
    }

    /// `free` is the RAM above the floor of the server once the model is loaded. More than the default must fit there as a
    /// whole, as for each request (`vision::kept_file_limit`). If not, or if nobody knows, the default stays, and the text says why.
    fn that_fit(self, free: Option<u64>) -> (Self, Option<String>) {
        let want = self.host_patch_bytes;
        if want <= DEFAULT_HOST_PATCH_BYTES || free.is_some_and(|free| want as u64 <= free) {
            return (self, None);
        }
        let free = free.map_or("the free RAM is unknown".to_string(), |f| format!("only {} MiB are free above DS41_MIN_FREE_MIB and the work memory of two picture decoders", f >> 20));
        (
            Self { host_patch_bytes: DEFAULT_HOST_PATCH_BYTES },
            Some(format!("DS41_VISION_HOST_MIB={0} needs {0} MiB, but {free}: the default stays", want / MIB)),
        )
    }

    /// Call it once the model is loaded.
    pub fn install(self) {
        let (fit, why) = self.that_fit(free_ram());
        if let Some(why) = why {
            eprintln!("ds41-serve: {why}");
        }
        fit.set();
        eprintln!("ds41-serve limits: vision_host_mib={}", fit.host_patch_bytes / MIB);
    }

    pub fn set(self) {
        HOST_PATCH_BYTES.store(self.host_patch_bytes, Ordering::Relaxed);
    }
}

/// The RAM above the floor of the server and above what the decoders of pictures may need.
fn free_ram() -> Option<u64> {
    crate::vision_cache::mem_available().map(|a| a.saturating_sub(crate::vision_cache::min_free_bytes() + crate::vision::DECODING_BYTES as u64))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(patches: &str) -> Result<Limits, String> {
        Limits::parse(|_| Some(patches.to_string()))
    }

    #[test]
    fn limits_have_a_range_and_need_free_ram() {
        let default = Limits { host_patch_bytes: 256 * MIB };
        assert_eq!(Limits::parse(|_| None), Ok(default));
        assert_eq!(parse(" "), Ok(default));
        let raised = parse("512").unwrap();
        assert_eq!(raised, Limits { host_patch_bytes: 512 * MIB });
        for patches in ["255", "1025", "1g", "-1"] {
            let err = parse(patches).unwrap_err();
            assert!(err.contains("DS41_VISION_HOST_MIB") && err.contains("MiB from"), "{err}");
        }
        assert_eq!(raised.that_fit(None).0, default);
        assert!(raised.that_fit(None).1.unwrap().contains("the free RAM is unknown"));
        assert_eq!(default.that_fit(None), (default, None));
        assert_eq!(raised.that_fit(Some(512 << 20)), (raised, None));
        let (fit, why) = raised.that_fit(Some(511 << 20));
        assert_eq!(fit, default);
        assert!(why.unwrap().contains("DS41_VISION_HOST_MIB=512 needs 512 MiB, but only 511 MiB are free"));
        // What the start accepts, an idle server also gives to one request. Otherwise that request gets a 503 for ever.
        let floor = 4_000u64 << 20;
        for free in (0..1200u64).step_by(16).map(|mib| mib << 20) {
            for want in [256, 257, 512, 1024] {
                let kept = Limits { host_patch_bytes: want * MIB }.that_fit(Some(free)).0.host_patch_bytes;
                assert_eq!(crate::vision::kept_file_limit(0, Some(floor + free), floor, kept), kept, "free {free}, want {want}");
            }
        }
    }
}
