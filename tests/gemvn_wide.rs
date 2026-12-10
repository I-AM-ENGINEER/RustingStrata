//! Parity of the wide gemvn window (STRATA_GEMVQ_WIDE, default on): a pre-quantized x batch of 5..16 rows runs
//! in ONE gemvn launch (the weights read once) instead of a launch per 4-row part. Each row still sums in its
//! own super-block order, so the result is the chunked path's bit for bit. Integer types only (the engine's
//! quantized GEMVs); float weights never ride gemvn on this model (no gemvn_f32 exists).
mod common;
use common::{down, up};
use rusting_strata::{gguf::Gguf, quant::GgmlType, weights::{Tensor, Weights}};

#[test]
fn gemvn_wide_matches_gemv() {
    let Some(p) = common::model_path() else { return };
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        let g = Gguf::open(&p).unwrap();
        let w = Weights::new(&g).unwrap();
        let mut seen = std::collections::BTreeSet::new();
        for (name, info) in &g.tensors {
            let Ok(ty) = GgmlType::from_u32(info.ty) else { continue };
            if info.dims.len() != 2 || info.dims[0] % 256 != 0 || ty.float_x() || !seen.insert(ty.name()) { continue; }
            let t = w.get(name).unwrap();
            let dt = gpu.upload(&t).unwrap();
            const NT: usize = 16;
            let x: Vec<f32> = (0..NT).flat_map(|i| (i..i + t.cols).map(move |j| ((i * 31 + j) as f32 * 0.7548777).fract() - 0.5)).collect();
            let dx = up(gpu, &x);
            // Reference: one gemv per token on the float x (gemv quantizes it with the same quant_x).
            let mut want = vec![];
            for i in 0..NT {
                let dy = gpu.zeros::<f32>(t.rows).unwrap();
                gpu.gemv(&dt, dx.addr() + 4 * i as u64 * t.cols as u64, dy.addr()).unwrap();
                want.extend(down::<f32>(gpu, &dy));
            }
            for nt in 1..=NT {
                // quant_xq lays a batch out as all quants then all scale rows: quantize per nt, or a call that
                // reads fewer tokens than it quantized would find its scales inside another token's quants.
                let xq = gpu.zeros::<u8>(nt * t.cols * 9 / 8).unwrap();
                gpu.quant_xq(dx.addr(), t.cols, t.cols, nt, xq.addr()).unwrap();
                let dy = gpu.zeros::<f32>(nt * t.rows).unwrap();
                gpu.gemvq(&dt, dx.addr(), t.cols, xq.addr(), dy.addr(), t.rows, nt).unwrap();
                assert_eq!(down::<f32>(gpu, &dy), want[..nt * t.rows], "{} {name} gemvq nt {nt}", ty.name());
                // The pair (a shorter first matrix beside the whole one): both halves against the same reference.
                let r2 = t.rows.div_ceil(2);
                let dh = gpu.upload(&Tensor { rows: r2, data: &t.data[..t.data.len() / t.rows * r2], ..t }).unwrap();
                let (dy, dz) = (gpu.zeros::<f32>(nt * r2).unwrap(), gpu.zeros::<f32>(nt * t.rows).unwrap());
                gpu.gemvq2(&dh, &dt, dx.addr(), t.cols, xq.addr(), dy.addr(), dz.addr(), nt).unwrap();
                let short: Vec<f32> = want.chunks(t.rows).take(nt).flat_map(|r| r[..r2].to_vec()).collect();
                assert_eq!(down::<f32>(gpu, &dy), short, "{} {name} gemvq2 short nt {nt}", ty.name());
                assert_eq!(down::<f32>(gpu, &dz), want[..nt * t.rows], "{} {name} gemvq2 long nt {nt}", ty.name());
            }
        }
        assert!(seen.len() >= 5 || !common::is_default_model(&p), "types covered: {seen:?}");
    }
}