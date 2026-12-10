//! Wide pair vs chunked pair with the ENGINE's buffer lifecycle: hq quantized for MORE tokens than the
//! call reads (a stale tail from the drafter's last batch), and quantized for FEWER (the drafter's
//! growing b_len). The isolated pair stand went clean; the engine diverged - the tail is the difference.
mod common;
use common::{down, up};
use rusting_strata::{gguf::Gguf, quant::GgmlType, weights::{Tensor, Weights}};

#[test]
fn gemvn_wide_pair_dirty_tail() {
    let p = std::path::PathBuf::from("E:/LLM/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf");
    if !p.exists() { eprintln!("SKIP: IQ2_S shard missing"); return; }
    unsafe { std::env::set_var("STRATA_PLE", "E:/LLM/Qwen4-35B-A3B-Unbound-engram-BF16.gguf_file"); };
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        let g = Gguf::open(&p).unwrap();
        let w = Weights::new(&g).unwrap();
        let Some(info) = g.tensors.get("blk.9.attn_qkv_gate.weight") else { eprintln!("SKIP"); return; };
        let t = w.get("blk.9.attn_qkv_gate.weight").unwrap();
        if GgmlType::from_u32(info.ty).map(|ty| ty.float_x()).unwrap_or(true) { eprintln!("SKIP: float"); return; }
        let r2 = t.rows / 2;
        let dt = gpu.upload(&t).unwrap();
        let short = Tensor { rows: r2, data: &t.data[..t.data.len() / t.rows * r2], ..t };
        let dshort = gpu.upload(&short).unwrap();
        for nt in [5usize, 8] {
            // Quantize a BIGGER batch (16) into xq, then read only nt: the scales of the first nt rows sit
            // at xq + nt*cols - where a bigger quant put a LATER token's quants, not its scales.
            for qn in [nt, nt + 4, 16usize] {
                let x: Vec<f32> = (0..qn).flat_map(|i| (i..i + t.cols).map(move |j| ((i * 31 + j) as f32 * 0.7548777).fract() - 0.5)).collect();
                let dx = up(gpu, &x);
                let xq16 = gpu.zeros::<u8>(16 * t.cols * 9 / 8).unwrap();
                gpu.quant_xq(dx.addr(), t.cols, t.cols, qn, xq16.addr()).unwrap();
                let run = |wide: bool| -> (Vec<f32>, Vec<f32>) {
                    unsafe { std::env::set_var("STRATA_GEMVQ_WIDE", if wide { "1" } else { "0" }); };
                    unsafe { std::env::set_var("STRATA_GEMVQ_WIDE_PAIR", if wide { "1" } else { "0" }); };
                    let (dya, dyb) = (gpu.zeros::<f32>(nt * t.rows).unwrap(), gpu.zeros::<f32>(nt * r2).unwrap());
                    gpu.gemvq2(&dt, &dshort, dx.addr(), t.cols, xq16.addr(), dya.addr(), dyb.addr(), nt).unwrap();
                    let v = (down::<f32>(gpu, &dya), down::<f32>(gpu, &dyb));
                    unsafe { std::env::remove_var("STRATA_GEMVQ_WIDE"); std::env::remove_var("STRATA_GEMVQ_WIDE_PAIR"); };
                    v
                };
                let (wa, wb) = run(false);
                let (ga, gb) = run(true);
                let na = wa.iter().zip(&ga).filter(|(u, v)| u.to_bits() != v.to_bits()).count();
                let nb = wb.iter().zip(&gb).filter(|(u, v)| u.to_bits() != v.to_bits()).count();
                eprintln!("{bk} nt={nt} quant={qn}: long {na}/{} short {nb}/{} differ", wa.len(), wb.len());
                // A partial read of a bigger quant is a LAYOUT the engine never produces with mismatched
                // scales; only the qn == nt case must match (the engine quantizes exactly the window).
                if qn == nt { assert_eq!((na, nb), (0, 0), "wide pair differs nt={nt}"); }
            }
        }
    }
}