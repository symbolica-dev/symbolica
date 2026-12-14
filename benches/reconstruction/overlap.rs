//! Single-core, cached-oracle benchmark for univariate outputs on Linux.
//! Compile with rustc against an optimized symbolica rlib, without mimalloc.
//! Run once for process CPU time and again with --cfg track for peak live
//! Rust allocation bytes. Each case warms its cache in all modes before
//! recording results. All returned functions are compared exactly.
#![allow(dead_code, unused_imports)]
#[path = "../../tests/reconstruction/common.rs"]
mod common;
use common::*;
use std::alloc::{GlobalAlloc, Layout, System};
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
struct Count;
#[cfg(track)]
#[global_allocator]
static A: Count = Count;
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if p.is_null() {
            return p;
        }
        PEAK.fetch_max(LIVE.fetch_add(l.size(), Relaxed) + l.size(), Relaxed);
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Relaxed);
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, s: usize) -> *mut u8 {
        let p = unsafe { System.realloc(p, l, s) };
        if p.is_null() {
            return p;
        }
        LIVE.fetch_sub(l.size(), Relaxed);
        PEAK.fetch_max(LIVE.fetch_add(s, Relaxed) + s, Relaxed);
        p
    }
}
unsafe extern "C" {
    fn clock() -> i64;
}
fn main() {
    let f = Zp64::new((1 << 61) - 1);
    let v = vars(&["x"]);
    println!(
        "case,outputs,shared_degree,mode,probes,{}",
        if cfg!(track) { "peak_bytes" } else { "cpu_us" }
    );
    for (n, d, k, s) in [
        (100, 100, 4, 100),
        (100, 100, 4, 90),
        (100, 100, 4, 75),
        (100, 100, 4, 50),
        (100, 100, 4, 0),
        (100, 100, 50, 100),
        (100, 100, 50, 90),
        (100, 100, 50, 0),
        (265, 258, 4, 258),
        (265, 258, 4, 200),
        (265, 258, 4, 0),
        (20, 20, 2, 0),
    ] {
        let fs = (0..k)
            .map(|i| {
                fraction(
                    &poly(&f, &v, &format!("(x+{})^{n}+{}*x+7", i + 3, i + 17)),
                    &poly(&f, &v, &format!("(x-4)^{s}*(x+{})^{}", i + 37, d - s)),
                )
            })
            .collect::<Vec<_>>();
        measure(&f, &v, &fs, &format!("{n}/{d}"), s);
    }
    let make = |n: &str, d: &str| fraction(&poly(&f, &v, n), &poly(&f, &v, d));
    measure(
        &f,
        &v,
        &[make("1", "(x-4)^50"), make("1", "(x-4)^100")],
        "powers",
        50,
    );
    measure(
        &f,
        &v,
        &[make("1", "(x-4)^100"), make("1", "(x-4)^50")],
        "powers_reversed",
        50,
    );
    for (s, count) in [(90, 4), (75, 4), (50, 4), (0, 4), (75, 50)] {
        let mut fs = (0..count)
            .map(|i| {
                make(
                    &format!("(x+{})^100+{}*x+7", i + 3, i + 17),
                    &format!("(x-4)^{s}*(x+{})^{}", i + 37, 100 - s),
                )
            })
            .collect::<Vec<_>>();
        fs.insert(0, make("x+3", &format!("(x-4)^{s}*(x-9)^5")));
        fs.insert(0, make("x+7", &format!("(x-4)^{s}*(x-8)^6")));
        measure(&f, &v, &fs, "easy_first", s);
        fs.reverse();
        measure(&f, &v, &fs, "hard_first", s);
    }
}
fn measure(f: &Zp64, v: &Arc<Vec<PolyVariable>>, fs: &[Fraction], case: &str, s: usize) {
    let k = fs.len();
    let cache = Mutex::new(HashMap::new());
    let mut modes = vec!["scalar", "group", "reuse"];
    if k >= 4 {
        modes.push("pairs");
    }
    if k == 50 {
        modes.push("fives");
    }
    let mut data = vec![Vec::new(); modes.len()];
    for j in 0..if cfg!(track) { 2 } else { 16 } {
        for slot in 0..modes.len() {
            let i = (slot + j) % modes.len();
            let start = LIVE.load(Relaxed);
            PEAK.store(start, Relaxed);
            let now = unsafe { clock() };
            let mut r = Fraction::reconstructor(f, v)
                .initial_degree_bound(512)
                .seed(3)
                .cores(1);
            if matches!(modes[i], "group" | "pairs" | "fives") {
                let group = match case {
                    "easy_first" => 2..k,
                    "hard_first" => 0..k - 2,
                    _ => 0..k,
                };
                let width = match modes[i] {
                    "pairs" => 2,
                    "fives" => 5,
                    _ => group.len(),
                };
                for start in group.clone().step_by(width) {
                    r = r.shared_denominator_group(start..(start + width).min(group.end));
                }
            }
            if modes[i] == "reuse" {
                r = r.reuse_output_factors(true);
            }
            let got = r
                .reconstruct_multiple(|f, x| {
                    cache
                        .lock()
                        .unwrap()
                        .entry(x[0])
                        .or_insert_with(|| {
                            fs.iter()
                                .map(|g| ratio(&g.numerator, &g.denominator)(f, x))
                                .collect::<Vec<_>>()
                        })
                        .clone()
                })
                .unwrap();
            let time = unsafe { clock() } - now;
            let peak = PEAK.load(Relaxed) - start;
            if j > 0 {
                data[i].push((
                    if cfg!(track) { peak } else { time as usize },
                    r.stats().probes,
                ));
            }
            assert_eq!(got.into_iter().map(Result::unwrap).collect::<Vec<_>>(), fs);
        }
    }
    for (mut a, mode) in data.into_iter().zip(modes) {
        a.sort();
        let (cost, probes) = a[a.len() / 2];
        println!("{case},{k},{s},{mode},{probes},{cost}");
    }
}
