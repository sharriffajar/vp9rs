#![forbid(unsafe_code)]

//! Safe high-level Rust API for `vp9rs`.
//!
//! Provides VP9 boolean arithmetic coding (VP9 spec §9.2), uncompressed/compressed
//! header parsing and writing (§6.2/§6.3), Annex B superframe indexing, IVF container
//! mux/demux, and WebM alpha side-stream pairing.

pub use vp9rs_core::*;

/// Summary produced by inspecting a complete VP9 IVF stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IvfStreamSummary {
    pub header: IvfHeader,
    pub packet_count: usize,
    pub superframe_count: usize,
    pub total_subframes: usize,
    pub visible_frame_count: usize,
    pub keyframe_count: usize,
    pub intra_only_count: usize,
    pub inter_frame_count: usize,
    pub show_existing_count: usize,
    pub profile: u8,
    pub bit_depth: u8,
}

/// Inspects an entire VP9 IVF buffer, tracking reference frame dimensions across
/// superframes, alt-ref frames, inter frames, and `show_existing_frame` references.
pub fn inspect_ivf_stream(data: &[u8]) -> Result<IvfStreamSummary> {
    let (hdr, packets) = demux_ivf(data)?;
    let mut ctx = FrameSizeContext::default();
    let mut superframe_count = 0usize;
    let mut total_subframes = 0usize;
    let mut visible_frame_count = 0usize;
    let mut keyframe_count = 0usize;
    let mut intra_only_count = 0usize;
    let mut inter_frame_count = 0usize;
    let mut show_existing_count = 0usize;
    let mut profile = 0u8;
    let mut bit_depth = 8u8;
    let mut seen_first = false;

    for (_, pkt) in &packets {
        let sf = parse_superframe_index(pkt)?;
        if sf.is_some() {
            superframe_count += 1;
        }
        let subframes = split_superframe(pkt)?;
        for sub in subframes {
            total_subframes += 1;
            let fh = parse_uncompressed_header_with_ctx(sub, Some(&ctx))?;
            if !seen_first {
                profile = fh.profile;
                bit_depth = fh.color_config.bit_depth;
                seen_first = true;
            }
            if fh.show_existing_frame {
                show_existing_count += 1;
                visible_frame_count += 1;
            } else {
                if fh.show_frame {
                    visible_frame_count += 1;
                }
                match fh.frame_type {
                    FrameType::KeyFrame => keyframe_count += 1,
                    FrameType::InterFrame if fh.intra_only => intra_only_count += 1,
                    FrameType::InterFrame => inter_frame_count += 1,
                }
                ctx.update(&fh);
            }
        }
    }

    Ok(IvfStreamSummary {
        header: hdr,
        packet_count: packets.len(),
        superframe_count,
        total_subframes,
        visible_frame_count,
        keyframe_count,
        intra_only_count,
        inter_frame_count,
        show_existing_count,
        profile,
        bit_depth,
    })
}
