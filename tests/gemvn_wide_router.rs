//! The engine's first divergent pair (STRATA_GEMVQ_WIDE_TRACE): router (256 rows) + gate_inp (ONE row),
//! both n_embd wide — mv2(router, gi, "rl", "sg") of the MoE block. The long+short stands went clean;
//! rows2 = 1 was never covered.
mod common;
use common::{down, up};
use rusting_strata::{gguf::Gguf, quant::GgmlType, weights::{Tensor, Weights}};

#[test]
fn gemvn_wide_pair_router_1row() {
    let p = std::path::PathBuf::from("E:/LLM/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf");
    if !p.exists() { eprintln!("SKIP: IQ2_S shard missing"); return; }
    unsafe { std::env::set_var("STRATA_PLE", "E:/LLM/Qwen4-35B-A3B-Unbound-engram-BF16.gguf_file"); };
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        let g = Gguf::open(&p).unwrap();
        let w = Weights::new(&g).unwrap();
        // The MoE pair mv2(router, gate_inp): ffn_gate_inp.weight is [n_expert, n_embd];
        // ffn_gate_inp_shexp.weight is [n_embd] (one row) — the shapes the trace showed diverging.
        let Some(ri) = g.tensors.get("blk.0.ffn_gate_inp.weight") else { eprintln!("SKIP: no router"); return };
        let router = w.get("blk.0.ffn_gate_inp.weight").unwrap();
        let gate_full = match g.tensors.get("blk.0.ffn_gate_inp_shexp.weight") {
            Some(_) => w.get("blk.0.ffn_gate_inp_shexp.weight").unwrap(),
            None => { eprintln!("SKIP: no shexp gate_inp (dense shared)"); return }
        };
        let gate1 = Tensor { rows: 1, data: &gate_full.data[..gate_full.data.len() / gate_full.rows], ..gate_full };
        eprintln!("router {}x{} ty={} dims={:?}, gate {}x{}", router.rows, router.cols, router.ty.name(), ri.dims, gate_full.rows, gate_full.cols);
        if GgmlType::from_u32(ri.ty).map(|t| t.float_x()).unwrap_or(true) { eprintln!("SKIP float router"); return; }
        if GgmlType::from_u32(g.tensors.get("blk.0.ffn_gate_inp_shexp.weight").unwrap().ty).map(|t| t.float_x()).unwrap_or(true) { eprintln!("SKIP float gate_inp"); return; }
        let dt = gpu.upload(&router).unwrap();
        let dg1 = gate1;
        let dg = gpu.upload(&dg1).unwrap();
        for nt in [5usize, 6, 7, 8] {
            let x: Vec<f32> = (0..nt).flat_map(|i| (i..i + router.cols).map(move |j| ((i * 31 + j) as f32 * 0.7548777).fract() - 0.5)).collect();
            let dx = up(gpu, &x);
            let run = |wide: bool| -> (Vec<f32>, Vec<f32>) {
                unsafe { std::env::set_var("STRATA_GEMVQ_WIDE", if wide { "1" } else { "0" }); };
                unsafe { std::env::set_var("STRATA_GEMVQ_WIDE_PAIR", if wide { "1" } else { "0" }); };
                let xq = gpu.zeros::<u8>(nt * router.cols * 9 / 8).unwrap();
                gpu.quant_xq(dx.addr(), router.cols, router.cols, nt, xq.addr()).unwrap();
                let (dya, dyb) = (gpu.zeros::<f32>(nt * router.rows).unwrap(), gpu.zeros::<f32>(nt * 1).unwrap());
                gpu.gemvq2(&dt, &dg, dx.addr(), router.cols, xq.addr(), dya.addr(), dyb.addr(), nt).unwrap();
                let v = (down::<f32>(gpu, &dya), down::<f32>(gpu, &dyb));
                unsafe { std::env::remove_var("STRATA_GEMVQ_WIDE"); std::env::remove_var("STRATA_GEMVQ_WIDE_PAIR"); };
                v
            };
            let (wa, wb) = run(false);
            let (ga, gb) = run(true);
            let na = wa.iter().zip(&ga).filter(|(u, v)| u.to_bits() != v.to_bits()).count();
            let nb = wb.iter().zip(&gb).filter(|(u, v)| u.to_bits() != v.to_bits()).count();
            eprintln!("{bk} router nt={nt}: long {na}/{} short {nb}/{} differ", wa.len(), wb.len());
            assert_eq!((na, nb), (0, 0), "wide router pair differs nt={nt}");
        }
    }
}