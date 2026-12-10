//! Parity of `moe_gemv_g` (the grouped launch) against `moe_gemv` (the plain launch), bit for bit, over the dedup
//! pattern the decode path produces: duplicate expert ids in `ids`, x quantized once by `quant_xq`.
//! The pair variant pairs gate with gate itself (`w2` = 0): a same-type matrix, valid on every model (gate and up
//! quant types differ on some, e.g. Q4_K gate / Q6_K up, where a real pair launch is invalid by construction).
mod common;
use common::{down, up};
use rusting_strata::{gguf::Gguf, weights::Weights};

/// The verify round's id pattern with duplicates: [e, e, o, e, o, ...].
fn ids_with_dup(n_expert: i32) -> [i32; 8] {
    [n_expert - 1, 3, 3, n_expert - 1, 3, 0, 0, 3]
}

#[test]
fn moe_gemv_g_parity() {
    let Some(p) = common::model_path() else { return };
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        let g = Gguf::open(&p).unwrap();
        let w = Weights::new(&g).unwrap();
        let Some(info) = g.tensors.get("blk.0.ffn_gate_exps.weight") else { return };  // dense model
        let t = w.get("blk.0.ffn_gate_exps.weight").unwrap();
        let u = w.get("blk.0.ffn_up_exps.weight").unwrap();
        let n_expert = info.dims[2] as i32;
        let ids = ids_with_dup(n_expert);
        let rows = t.rows / n_expert as usize;
        // x per token (xg = 1): 8 tokens; ids chosen so gate reads duplicates.
        let xs: Vec<Vec<f32>> = (0..8)
            .map(|i| (0..t.cols).map(|j| ((i * 31 + j) as f32 * 0.7548777).fract() - 0.5).collect())
            .collect();
        let dt = gpu.upload(&t).unwrap();
        let du = gpu.upload(&u).unwrap();
        let (di, dx_flat) = (up(gpu, &ids), up(gpu, &xs.concat()));
        let stride = dt.bytes() / n_expert as usize;
        // xq: the whole 8-token batch quantized in one call, the layout a k=8, xg=1 batch reads back:
        // 8*cols bytes of quants then a (cols/32)-float scale row per token.
        let xq = gpu.zeros::<u8>(t.cols * 8 + t.cols / 32 * 4 * 8).unwrap();
        gpu.quant_xq(dx_flat.addr(), t.cols, t.cols, 8, xq.addr()).unwrap();
        // Plain references: separate launches, gate and up.
        let dg = gpu.zeros::<f32>(8 * rows).unwrap();
        let du_y = gpu.zeros::<f32>(8 * rows).unwrap();
        gpu.moe_gemv(t.ty, rows, t.cols, dt.ptr, stride, di.addr(), 8, 0, 0, 1, dg.addr(), None, xq.addr()).unwrap();
        gpu.moe_gemv(u.ty, rows, u.cols, du.ptr, du.bytes() / n_expert as usize, di.addr(), 8, 0, 0, 1, du_y.addr(), None, xq.addr()).unwrap();
        let plain_gate = down::<f32>(gpu, &dg);
        let plain_up = down::<f32>(gpu, &du_y);
        // Grouped without a pair: one matrix, duplicates deduped.
        let gg = gpu.zeros::<f32>(8 * rows).unwrap();
        gpu.moe_gemv_g(t.ty, rows, t.cols, dt.ptr, stride, di.addr(), 8, 0, 0, 1, gg.addr(), None, xq.addr()).unwrap();
        // Grouped pair of the gate with itself (w2 = 0): both z rows read the same matrix, so both must match
        // the plain gate bit for bit (the up matrix may differ in type, where a pair would be invalid).
        let (gg2, gu2) = (gpu.zeros::<f32>(8 * rows).unwrap(), gpu.zeros::<f32>(8 * rows).unwrap());
        let pair_self = (0i64, gu2.addr() as i64 - gg2.addr() as i64);
        gpu.moe_gemv_g(t.ty, rows, t.cols, dt.ptr, stride, di.addr(), 8, 0, 0, 1, gg2.addr(), Some(pair_self), xq.addr()).unwrap();
        // Grouped on the up matrix (its own type, no pair).
        let gu3 = gpu.zeros::<f32>(8 * rows).unwrap();
        gpu.moe_gemv_g(u.ty, rows, u.cols, du.ptr, du.bytes() / n_expert as usize, di.addr(), 8, 0, 0, 1, gu3.addr(), None, xq.addr()).unwrap();
        let cmp = |name: &str, a: &[f32], b: &[f32]| {
            let nd = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            eprintln!("{bk} {name}: {nd} of {} differ", a.len());
            assert_eq!(nd, 0, "{bk} {name}: grouped differs from plain");
        };
        cmp("gate", &down::<f32>(gpu, &gg), &plain_gate);
        cmp("pair z0", &down::<f32>(gpu, &gg2), &plain_gate);
        cmp("pair z1", &down::<f32>(gpu, &gu2), &plain_gate);
        cmp("up", &down::<f32>(gpu, &gu3), &plain_up);
    }
}