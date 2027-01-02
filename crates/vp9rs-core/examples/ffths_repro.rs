// Replicate ffths-run altref chain with quality cfg; compare encoder recs vs libvpx decode.
use vp9rs_core::*;

fn main() {
    let (w, h, nf) = (960u32, 540u32, 30usize);
    let fb = (w * h * 3 / 2) as usize;
    let raw = std::fs::read("/tmp/pj30.yuv").unwrap();
    let q0: u8 = std::env::var("REPRO_Q")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(108);
    let mut cfg = LossyConfig::new(q0);
    cfg.tx_select = std::env::var("REPRO_TXSEL").is_ok();
    cfg.tx_32x32 = std::env::var("REPRO_TX32").is_ok();
    cfg.intra_modes = false;
    cfg.fast_me = std::env::var("REPRO_FAST").is_ok();
    cfg.subpel_me = std::env::var("REPRO_SUBPEL").is_ok();
    cfg.adaptive_split = true;
    cfg.split_8x8 = false;
    if std::env::var("REPRO_NO_LF").is_ok() {
        cfg.loop_filter_level = 0;
    }
    if std::env::var("REPRO_NO_ADAPT").is_ok() {
        cfg.adaptive_probs = false;
    }

    let mut pkts: Vec<(bool, Vec<u8>)> = Vec::new();
    let mut dec_map: Vec<(usize, usize, usize)> = Vec::new(); // (li, dec_idx, rec_idx)
    let mut prev_rec: Option<Yuv420Buf> = None;
    let mut altref_rec: Option<Yuv420Buf> = None;
    let mut altref_target: Option<usize> = None;
    let mut exp = Vec::new();
    let mut recs: Vec<Yuv420Buf> = Vec::new();
    let mut prev_mi_state: Option<PrevFrameMiState> = None;
    let mut hidden_recs: Vec<Yuv420Buf> = Vec::new();
    let mut hidden_rec_map: std::collections::HashMap<usize, usize> =
        std::collections::HashMap::new();

    for li in 0..nf {
        let cur_slice = &raw[li * fb..(li + 1) * fb];
        let cur = Yuv420Frame::from_packed(w, h, cur_slice).unwrap();
        let is_key = li == 0;

        // Show-existing for pending altref target
        if let Some(t) = altref_target {
            if t == li {
                if std::env::var("REPRO_NO_SHOW").is_ok() {
                    altref_rec = None;
                    altref_target = None;
                } else {
                    let show = build_show_existing_frame_packet(2).unwrap();
                    let hrec = hidden_rec_map.get(&t).copied().unwrap_or(usize::MAX);
                    dec_map.push((li, pkts.len(), hrec | 0x8000_0000));
                    pkts.push((false, show));
                    altref_rec = None;
                    altref_target = None;
                    // Show-existing frames return before the decoder updates
                    // prev_frame (ffmpeg REF_FRAME_MVPAIR / libvpx cm->prev_frame),
                    // so the "previous shown frame" for prev_frame_mvs stays the
                    // last DECODED frame (f15 here). The hidden frame's state is
                    // never used: the frame decoded right after the hidden one has
                    // use_prev_frame_mvs off (last shown frame was invisible).
                    continue;
                }
            }
        }

        // Hidden altref
        let alt_lag: usize = std::env::var("REPRO_LAG")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(15);
        let mut hidden: Option<Vec<u8>> = None;
        let max_li: usize = std::env::var("REPRO_MAXLI")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(nf);
        if !is_key && altref_target.is_none() && li + alt_lag < nf && li < max_li {
            let t_slice = &raw[(li + alt_lag) * fb..(li + alt_lag + 1) * fb];
            let t_frame = Yuv420Frame::from_packed(w, h, t_slice).unwrap();
            let mut acfg = cfg;
            acfg.q_idx = cfg.q_idx.saturating_sub(4).max(1);
            let prev = prev_rec.as_ref().unwrap().as_frame();
            // The hidden frame decodes BEFORE the hybrid in the superframe,
            // so its "previous shown frame" is still the keyframe
            // (use_prev_frame_mvs off: last_frame_type == KEY).
            if std::env::var("VP9RS_BITTRACE").is_ok() {
                eprintln!("M li{li} hidden");
            }
            eprintln!("FRMSTART li{li}hidden");
            let (pkt, rec, _st) = encode_inter_frame_lossy_refs_show_state(
                &t_frame,
                &prev,
                None,
                None,
                [0, 1, 2],
                0x04,
                false,
                acfg,
                None,
            )
            .unwrap();
            hidden = Some(pkt);
            altref_rec = Some(rec.clone());
            let arec_idx = hidden_recs.len();
            hidden_recs.push(rec);
            altref_target = Some(li + alt_lag);
            hidden_rec_map.insert(li + alt_lag, arec_idx);
        }

        let (pkt, rec) = if is_key {
            prev_mi_state = None;
            encode_intra_keyframe_lossy_cfg(&cur, cfg).unwrap()
        } else {
            let prev = prev_rec.as_ref().unwrap().as_frame();
            if let Some(a) = &altref_rec {
                if std::env::var("VP9RS_BITTRACE").is_ok() {
                    eprintln!("M li{li} hybrid");
                }
                eprintln!("FRMSTART li{li}");
                let (p, r, st) = encode_inter_frame_lossy_refs_hybrid_state(
                    &cur,
                    &prev,
                    Some(&recs[0].as_frame()),
                    &a.as_frame(),
                    [0, 1, 2],
                    0x01,
                    true,
                    cfg,
                    if std::env::var("REPRO_NO_STATE").is_ok() {
                        None
                    } else {
                        prev_mi_state.as_ref()
                    },
                )
                .unwrap();
                prev_mi_state = Some(st);
                (p, r)
            } else {
                if std::env::var("VP9RS_BITTRACE").is_ok() {
                    eprintln!("M li{li} show");
                }
                eprintln!("FRMSTART li{li}show");
                let (p, r, st) = encode_inter_frame_lossy_refs_show_state(
                    &cur,
                    &prev,
                    None,
                    None,
                    [0, 1, 2],
                    0x01,
                    true,
                    cfg,
                    if std::env::var("REPRO_NO_STATE").is_ok() {
                        None
                    } else {
                        prev_mi_state.as_ref()
                    },
                )
                .unwrap();
                prev_mi_state = Some(st);
                (p, r)
            }
        };
        let final_pkt = if let Some(hp) = hidden {
            let sf = build_superframe(&[&hp, &pkt]).unwrap();
            if std::env::var("VP9RS_BITTRACE").is_ok() {
                eprintln!(
                    "PKT li{li}: sf={} hidden={} main={}",
                    sf.len(),
                    hp.len(),
                    pkt.len()
                );
            }
            sf
        } else {
            if std::env::var("VP9RS_BITTRACE").is_ok() {
                eprintln!("PKT li{li}: single={}", pkt.len());
            }
            pkt
        };
        dec_map.push((li, pkts.len(), recs.len()));
        pkts.push((is_key, final_pkt));
        recs.push(rec.clone());
        exp.extend_from_slice(&rec.y);
        exp.extend_from_slice(&rec.u);
        exp.extend_from_slice(&rec.v);
        prev_rec = Some(rec);
    }

    // Write IVF manually via mux (no webm here): use simple concatenated packets with sf.
    // Hidden recs first (the map's hidden indices are relative to nrecs), then packets.
    for hrec in &hidden_recs {
        exp.extend_from_slice(&hrec.y);
        exp.extend_from_slice(&hrec.u);
        exp.extend_from_slice(&hrec.v);
    }
    for (is_key, p) in &pkts {
        let _ = is_key;
        exp.extend_from_slice(p);
    }
    // Build ivf using mux_ivf
    let refs: Vec<(u64, &[u8])> = pkts
        .iter()
        .enumerate()
        .map(|(i, (_, p))| (i as u64, p.as_slice()))
        .collect();
    let ivf = mux_ivf(w as u16, h as u16, 50, 1, &refs).unwrap();
    std::fs::write("/tmp/repro.ivf", &ivf).unwrap();
    std::fs::write("/tmp/repro_enc.yuv", &exp).unwrap();
    let map_s: String = dec_map
        .iter()
        .map(|(li, d, r)| format!("{li}:{d}:{r}"))
        .collect::<Vec<_>>()
        .join(",");
    std::fs::write("/tmp/repro_map.txt", map_s).unwrap();
    println!(
        "wrote /tmp/repro.ivf ({} pkts), recs={} frames",
        pkts.len(),
        exp.len() / fb
    );
}
