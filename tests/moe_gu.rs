//! Parity of `moe_gu` (STRATA_MOE_GU: one warp computes row r of BOTH pair matrices from a single
//! activation read, grid.z = 1) against the z = 2 `moe_gemv` pair, bit for bit, over the decode window's
//! id pattern: k hits of (token, expert) slots, x quantized once by quant_xq for the whole batch.
mod common;
use common::{down, up};
use rusting_strata::{gguf::Gguf, quant::GgmlType, weights::Weights};

#[test]
fn moe_gu_matches_pair() {
    let Some(p) = common::model_path() else { return };
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        let g = Gguf::open(&p).unwrap();
        let w = Weights::new(&g).unwrap();
        // gate and up share the type and shape on this model (a pair is valid by construction).
        let Some(info) = g.tensors.get("blk.0.ffn_gate_exps.weight") else { return };
        if GgmlType::from_u32(info.ty).map(|t| t.float_x()).unwrap_or(true) { eprintln!("SKIP float"); return; }
        let t = w.get("blk.0.ffn_gate_exps.weight").unwrap();
        let n_expert = info.dims[2] as usize;
        let rows = t.rows / n_expert;
        let dt = gpu.upload(&t).unwrap();
        let stride = dt.bytes() / n_expert;
        // Two tokens x four experts: ids pick (t, e) pairs with a repeat across tokens (e=3 twice).
        let nt = 2usize;
        let ids: Vec<i32> = [n_expert as i32 - 1, 3, 3, n_expert as i32 - 1, 3, 0, 0, 3].into_iter().take(nt * 4).collect();
        let x: Vec<f32> = (0..nt).flat_map(|i| (i..i + t.cols).map(move |j| ((i * 31 + j) as f32 * 0.7548777).fract() - 0.5)).collect();
        let dx = up(gpu, &x);
        let xq = gpu.zeros::<u8>(nt * t.cols * 9 / 8).unwrap();
        gpu.quant_xq(dx.addr(), t.cols, t.cols, nt, xq.addr()).unwrap();
        let di = up(gpu, &ids);
        // Reference: the z = 2 pair (STRATA_MOE_GU=0), outputs ge (z 0) and ue (z 1).
        unsafe { std::env::set_var("STRATA_MOE_GU", "0"); }
        let (ge, ue) = (gpu.zeros::<f32>(ids.len() * rows).unwrap(), gpu.zeros::<f32>(ids.len() * rows).unwrap());
        let pair = (stride as i64, (4 * ue.len()) as i64);
        gpu.moe_gemv(t.ty, rows, t.cols, dt.ptr, stride, di.addr(), ids.len(), dx.addr(), t.cols, 1, ge.addr(), Some(pair), xq.addr()).unwrap();
        let (want_ge, want_ue) = (down::<f32>(gpu, &ge), down::<f32>(gpu, &ue));
        // moe_gu: one launch, both matrices from one activation read.
        unsafe { std::env::set_var("STRATA_MOE_GU", "1"); }
        let (gg, gu) = (gpu.zeros::<f32>(ids.len() * rows).unwrap(), gpu.zeros::<f32>(ids.len() * rows).unwrap());
        let pair = (stride as i64, (4 * gu.len()) as i64);
        gpu.moe_gemv(t.ty, rows, t.cols, dt.ptr, stride, di.addr(), ids.len(), dx.addr(), t.cols, 1, gg.addr(), Some(pair), xq.addr()).unwrap();
        unsafe { std::env::set_var("STRATA_MOE_GU", "0"); }
        let (got_ge, got_ue) = (down::<f32>(gpu, &gg), down::<f32>(gpu, &gu));
        let cmp = |name: &str, a: &[f32], b: &[f32]| {
            let nd = a.iter().zip(b).filter(|(u, v)| u.to_bits() != v.to_bits()).count();
            eprintln!("{bk} {name}: {nd} of {} differ", a.len());
            nd
        };
        let n1 = cmp("gate", &want_ge, &got_ge);
        let n2 = cmp("up", &want_ue, &got_ue);
        assert_eq!((n1, n2), (0, 0), "{bk}: moe_gu differs from the z=2 pair");
    }
}