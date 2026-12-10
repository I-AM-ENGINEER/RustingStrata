//! Numeric parity of `moe_gemv_sk` (STRATA_MOE_SK: split-K, rpw warps share a row, the partials fold
//! through shared) against the one-warp `moe_gemv` over the decode window's id pattern. NOT bit-identical
//! by construction (the span sums fold), so the stand pins the worst relative error and the ULP noise
//! instead - the fork's moe_hit_parity caught a wrong-pairing kernel at 2.2e+03, a working one sits at
//! the float noise level (1e-06 and below).
mod common;
use common::{down, up};
use rusting_strata::{gguf::Gguf, quant::GgmlType, weights::Weights};

#[test]
fn moe_gemv_sk_numeric() {
    let Some(p) = common::model_path() else { return };
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        let g = Gguf::open(&p).unwrap();
        let w = Weights::new(&g).unwrap();
        // The down shape the split targets: rows 2048, cols 512 (the bench's moe8 down form).
        let Some(info) = g.tensors.get("blk.0.ffn_down_exps.weight") else { return };
        if GgmlType::from_u32(info.ty).map(|t| t.float_x()).unwrap_or(true) { eprintln!("SKIP float"); return; }
        let t = w.get("blk.0.ffn_down_exps.weight").unwrap();
        let n_expert = info.dims[2] as usize;
        let rows = t.rows / n_expert;
        if t.cols != 512 { eprintln!("SKIP: down cols {} (wanted 512)", t.cols); return; }
        let dt = gpu.upload(&t).unwrap();
        let stride = dt.bytes() / n_expert;
        // xg = 1: every hit is its own token, so the xq batch holds ids.len() token rows (the kernel reads
        // scales at xq + gridDim.y * cols, the quant_xq batch layout for that many rows).
        let ids: Vec<i32> = [3i32, 17, 40, 17, 101, 3, 200, 255].into_iter().collect();
        let n_tok = ids.len();
        let x: Vec<f32> = (0..n_tok).flat_map(|i| (i..i + t.cols).map(move |j| ((i * 31 + j) as f32 * 0.7548777).fract() - 0.5)).collect();
        let dx = up(gpu, &x);
        let xq = gpu.zeros::<u8>(n_tok * t.cols * 9 / 8).unwrap();
        gpu.quant_xq(dx.addr(), t.cols, t.cols, n_tok, xq.addr()).unwrap();
        let di = up(gpu, &ids);
        // Reference: the one-warp moe_gemv (STRATA_MOE_SK unset).
        unsafe { std::env::remove_var("STRATA_MOE_SK"); }
        let y_ref = gpu.zeros::<f32>(ids.len() * rows).unwrap();
        gpu.moe_gemv(t.ty, rows, t.cols, dt.ptr, stride, di.addr(), ids.len(), dx.addr(), t.cols, 1, y_ref.addr(), None, xq.addr()).unwrap();
        let want = down::<f32>(gpu, &y_ref);
        for s in [1u32, 2, 4, 8] {
            unsafe { std::env::set_var("STRATA_MOE_SK", format!("{s}")); }
            let y_sk = gpu.zeros::<f32>(ids.len() * rows).unwrap();
            gpu.moe_gemv(t.ty, rows, t.cols, dt.ptr, stride, di.addr(), ids.len(), dx.addr(), t.cols, 1, y_sk.addr(), None, xq.addr()).unwrap();
            unsafe { std::env::remove_var("STRATA_MOE_SK"); }
            let got = down::<f32>(gpu, &y_sk);
            let mut worst = 0f64;
            let (mut n_nan, mut n_nan_ref) = (0usize, 0usize);
            for (&a, &b) in want.iter().zip(&got) {
                if !a.is_finite() { n_nan_ref += 1; continue; }
                if !b.is_finite() { n_nan += 1; continue; }
                let d = ((a - b) as f64).abs();
                let scale = (a.abs() as f64).max(1e-3);
                worst = worst.max(d / scale);
            }
            eprintln!("{bk} sk={s}: worst rel {worst:.2e} ({n_nan} sk / {n_nan_ref} ref nonfinite) over {} rows", got.len());
            assert!(worst < 1e-4, "{bk}: moe_gemv_sk S={s} worst rel {worst:.2e} (a wrong pairing sits at 1e+03, the float noise at 1e-06)");
        }
    }
}