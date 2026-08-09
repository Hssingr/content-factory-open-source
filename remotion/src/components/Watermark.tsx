import React from "react";
import { AbsoluteFill, Img, staticFile } from "remotion";
import { WatermarkData } from "../types";

// Channel logo watermark (CLAUDE.md §8.9) — a static, semi-transparent
// image burned into every frame. Format-agnostic: the same component is
// used by both MainVideo.tsx (16:9) and Short.tsx (9:16); only the vertical
// safe-zone clearance differs, since each composition reserves a different
// amount of space at the bottom for its own subtitle track.
//
// No animation, no per-frame computation — this never reads useCurrentFrame,
// so it costs nothing extra per frame beyond the one <Img> paint.

interface Props {
  watermark?: WatermarkData;
  /** Which composition is rendering this — picks the bottom clearance that
   * matches that composition's own subtitle safe-zone (see below). */
  format: "main" | "short";
}

// Mirrors the vertical safe-zone each subtitle track already reserves at
// the bottom of its own composition:
//   - StandardSubtitles.tsx containerStyle.paddingBottom: "6%" (16:9 — no
//     platform UI overlay to avoid, only the caption band itself).
//   - KaraokeSubtitles.tsx containerStyle.paddingBottom: "39.8%" (9:16 —
//     also clears TikTok/Reels/Shorts platform UI, per the operator video-
//     output audit that set that value, CLAUDE.md §11A.4).
// The watermark sits ABOVE that line (a larger bottom offset — higher up
// the frame) plus a small extra clearance, so it never touches the caption
// band or platform UI that occupies the same region.
const SUBTITLE_SAFE_ZONE_BOTTOM_PCT: Record<Props["format"], number> = {
  main:  0.06,
  short: 0.398,
};
const EXTRA_CLEARANCE_ABOVE_SUBTITLES_PCT = 0.04;
const RIGHT_INSET_PCT = 0.04;

export const Watermark: React.FC<Props> = ({ watermark, format }) => {
  if (!watermark || !watermark.src) return null;

  const bottomPct =
    (SUBTITLE_SAFE_ZONE_BOTTOM_PCT[format] + EXTRA_CLEARANCE_ABOVE_SUBTITLES_PCT) * 100;

  return (
    <AbsoluteFill style={{ pointerEvents: "none" }}>
      <Img
        src={staticFile(watermark.src)}
        style={{
          position: "absolute",
          right:    `${RIGHT_INSET_PCT * 100}%`,
          bottom:   `${bottomPct}%`,
          width:    `${watermark.width_pct * 100}%`,
          height:   "auto",
          opacity:  watermark.opacity,
        }}
      />
    </AbsoluteFill>
  );
};
