//! Wide gemvn vs chunked gemvn on the ENGINE's model (IQ2_S shard 1): the same tensor, the same 9-row batch,
//! STRATA_GEMVQ_WIDE on/off against the per-4 chunked path. Bit compare.
mod common;
use common::{down, up};
use rusting_strata::{gguf::Gguf, weights::Weights};

#[test]
fn gemvn_wide_matches_chunked_iq2s() {
    let p = std::path::PathBuf::from("E:/LLM/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf");
    if !p.exists() { eprintln!("SKIP: IQ2_S shard missing"); return; }
    // The sibling shard (the n-gram table alone) is absent locally; the engram file stands in (STRATA_PLE).
    unsafe { std::env::set_var("STRATA_PLE", "E:/LLM/Qwen4-35B-A3B-Unbound-engram-BF16.gguf_file"); };
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        let g = Gguf::open(&p).unwrap();
        let w = Weights::new(&g).unwrap();
        // Every 2-D integer tensor of one layer (plus the output head): the whole set the verify window reads.
        let mut seen = std::collections::BTreeSet::new();
        for (name, info) in &g.tensors {
            let Ok(ty) = rusting_strata::quant::GgmlType::from_u32(info.ty) else { continue };
            if info.dims.len() > 2 || ty.float_x() || info.dims[0] % 32 != 0 || !seen.insert(ty.name()) { continue; }
            let t = w.get(name).unwrap();
            eprintln!("tensor {name} ty={}", t.ty.name());
        let dt = gpu.upload(&t).unwrap();
        const NT: usize = 9;
        let x: Vec<f32> = (0..NT).flat_map(|i| (i..i + t.cols).map(move |j| ((i * 31 + j) as f32 * 0.7548777).fract() - 0.5)).collect();
        let dx = up(gpu, &x);
        let run = |wide: bool| -> Vec<f32> {
            unsafe { std::env::set_var("STRATA_GEMVQ_WIDE", if wide { "1" } else { "0" }); };
            let xq = gpu.zeros::<u8>(NT * t.cols * 9 / 8).unwrap();
            gpu.quant_xq(dx.addr(), t.cols, t.cols, NT, xq.addr()).unwrap();
            let dy = gpu.zeros::<f32>(NT * t.rows).unwrap();
            gpu.gemvq(&dt, dx.addr(), t.cols, xq.addr(), dy.addr(), t.rows, NT).unwrap();
            let v = down::<f32>(gpu, &dy);
            unsafe { std::env::remove_var("STRATA_GEMVQ_WIDE"); };
            v
        };
        let want = run(false);   // chunked: 4-row parts, the engine's pre-wide path
        let got = run(true);     // wide: one launch, the weights read once
        let nd = want.iter().zip(&got).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let ty_name = t.ty.name();
        eprintln!("{bk} {ty_name} wide vs chunked: {nd} of {} differ", want.len());
        assert_eq!(nd, 0, "wide gemvn differs from chunked on {ty_name}");
        }
    }
}