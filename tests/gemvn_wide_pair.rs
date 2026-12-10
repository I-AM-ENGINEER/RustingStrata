//! Wide gemvn PAIR (z=2) vs the chunked pair: the k/v (gemvq2) and gate/up pairs of the verify window ride
//! gemvq_pair with z=2. The single-matrix wide path is bit-clean (gemvn_wide_iq2s); this pins the pair.
mod common;
use common::{down, up};
use rusting_strata::{gguf::Gguf, quant::GgmlType, weights::{Tensor, Weights}};

#[test]
fn gemvn_wide_pair_matches_chunked_iq2s() {
    let p = std::path::PathBuf::from("E:/LLM/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf");
    if !p.exists() { eprintln!("SKIP: IQ2_S shard missing"); return; }
    unsafe { std::env::set_var("STRATA_PLE", "E:/LLM/Qwen4-35B-A3B-Unbound-engram-BF16.gguf_file"); };
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        let g = Gguf::open(&p).unwrap();
        let w = Weights::new(&g).unwrap();
        // A short second matrix beside a long first (the k/v pair shape): blk.9's own qkv gate vs its own
        // head-truncated copy keeps the type and column width equal, as gemvq2 requires.
        let Some(info) = g.tensors.get("blk.9.attn_qkv_gate.weight") else { eprintln!("SKIP"); return; };
        let t = w.get("blk.9.attn_qkv_gate.weight").unwrap();
        let Ok(ty) = GgmlType::from_u32(info.ty) else { return };
        if ty.float_x() { eprintln!("SKIP: float"); return; }
        let r2 = t.rows / 2;
        let dt = gpu.upload(&t).unwrap();
        for nt in [5usize, 6, 7, 8, 9] {
            let x: Vec<f32> = (0..nt).flat_map(|i| (i..i + t.cols).map(move |j| ((i * 31 + j) as f32 * 0.7548777).fract() - 0.5)).collect();
            let dx = up(gpu, &x);
            let run = |wide: bool| -> (Vec<f32>, Vec<f32>) {
                unsafe { std::env::set_var("STRATA_GEMVQ_WIDE", if wide { "1" } else { "0" }); };
                unsafe { std::env::set_var("STRATA_GEMVQ_WIDE_PAIR", if wide { "1" } else { "0" }); };
                let (mut ya, mut yb) = (vec![], vec![]);
                for chunk_split in [false] {
                    let _ = chunk_split;
                    let xq = gpu.zeros::<u8>(nt * t.cols * 9 / 8).unwrap();
                    gpu.quant_xq(dx.addr(), t.cols, t.cols, nt, xq.addr()).unwrap();
                    // gemvq2 pair: a full t against its head-truncated self (same type, same cols).
                    let (dya, dyb) = (gpu.zeros::<f32>(nt * t.rows).unwrap(), gpu.zeros::<f32>(nt * r2).unwrap());
                    let short = Tensor { rows: r2, data: &t.data[..t.data.len() / t.rows * r2], ..t };
                    let dshort = gpu.upload(&short).unwrap();
                    // order by rows so pair takes (long, short)
                    gpu.gemvq2(&dt, &dshort, dx.addr(), t.cols, xq.addr(), dya.addr(), dyb.addr(), nt).unwrap();
                    ya = down::<f32>(gpu, &dya);
                    yb = down::<f32>(gpu, &dyb);
                }
                unsafe { std::env::remove_var("STRATA_GEMVQ_WIDE"); std::env::remove_var("STRATA_GEMVQ_WIDE_PAIR"); };
                (ya, yb)
            };
            let (wa, wb) = run(false);
            let (ga, gb) = run(true);
            let (na, nb) = (wa.iter().zip(&ga).filter(|(u, v)| u.to_bits() != v.to_bits()).count(),
                             wb.iter().zip(&gb).filter(|(u, v)| u.to_bits() != v.to_bits()).count());
            eprintln!("{bk} nt={nt}: long {na}/{} short {nb}/{} differ", wa.len(), wb.len());
            assert_eq!((na, nb), (0, 0), "wide pair differs at nt {nt}");
        }
    }
}