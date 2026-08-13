// ── Section ───────────────────────────────────────────────────────────────────

export type Effect     = "slow_zoom" | "fade_in" | "cut" | "pan" | "zoom_out"
                       | "push_in" | "shake" | "parallax";
export type ColorGrade = "desaturated" | "cold_blue" | "warm_amber" | "dark_contrast" | "neutral";
export type MediaType  = "image" | "video";

// Storyboard-beat enums — present when the Storyboard Agent designed this section
//
// "dip_to_black" is retired (roadmap Phase A2) — Claude's storyboard schema no
// longer offers it, so no freshly generated beat carries it. Kept in this union
// only so a VideoSection row persisted before this fix (whose stored
// generation_prompt JSON still has the literal string) still type-checks;
// MediaSection.tsx treats it identically to "crossfade" at render time.
export type Transition = "cut" | "crossfade" | "dip_to_black" | "whip_pan"
                       | "zoom_blur" | "match_cut" | "none";
// Subtitles-only rendering (audit G-0/G-8): the retired OverlayPosition /
// TextCardStyle types and the "text_card" visual_type are removed — Remotion
// draws no text except the subtitle track.
export type VisualType = "b-roll" | "action" | "text_overlay" | "document"
                       | "map" | "screenshot" | "generated_visual";

export interface ClipData {
  url:   string;
  thumb: string;
  type:  MediaType;
}

export interface SectionData {
  order:          number;
  clips:          ClipData[];   // 1-3 clips — cycled with crossfades within the section
  media_url:      string;       // legacy: first clip url (backward compat)
  media_thumb:    string;
  media_type:     MediaType;
  effect:         Effect;
  color_grade:    ColorGrade;
  audio_start_ms: number;
  audio_end_ms:   number;
  // Nominal, gap-free frame range computed from shared ms boundaries by the
  // Python props builder. Optional only for backward compatibility with old props.
  render_start_frame?: number;
  render_end_frame?:   number;
  // Storyboard-beat fields — populated by the Storyboard Agent flow; legacy
  // sections carry neutral defaults ("", "b-roll", "cut", "none").
  visual_intent?:      string;
  visual_type?:        VisualType;
  transition_to_next?: Transition;
}

// ── Subtitles ─────────────────────────────────────────────────────────────────

export interface CaptionChunk {
  text:     string;
  start_ms: number;
  end_ms:   number;
}

export interface KaraokeWord {
  w: string; // word
  s: number; // start_ms
  e: number; // end_ms
}

export interface KaraokeChunk {
  words:        KaraokeWord[];
  start_ms:     number;
  end_ms:       number;
  active_color: string;
}

export interface StandardSubtitles {
  style:    "standard";
  captions: CaptionChunk[];
}

export interface KaraokeSubtitles {
  style:    "karaoke";
  captions: KaraokeChunk[];
}

// ── Watermark ────────────────────────────────────────────────────────────────
// Channel logo watermark (CLAUDE.md §8.9) — a static, semi-transparent image
// burned into every render for a channel with a derived logo watermark.
// Never generated per-video; the same derived PNG is reused across every
// render for that channel. Present only when the channel has a logo — see
// remotion_builder._build_watermark_props().

export interface WatermarkData {
  src:        string;              // relative path, resolved via staticFile()
  opacity:    number;
  width_pct:  number;              // fraction of the frame's own width
  corner:     "bottom_right";      // only supported value today
}

// ── Audio design (Phase 4, code_report/elevenlabs_audio_design_roadmap.md) ────
// Music/ambience/SFX — optional tracks alongside the narration <Audio>.
// Phase 4 is render-layer plumbing + a hand-fed-fixture proof-of-concept
// only: these props are threaded and rendered, but nothing yet populates
// them from a real planner (that starts at Phase 5+). Phase 8 adds
// narration-aware volume functions for continuous beds.

export interface MusicData {
  src:    string;   // relative path, resolved via staticFile()
  volume: number;   // base gain; Phase 8 ducking multiplies it per frame
}

export interface AmbienceData {
  src:    string;   // relative path, resolved via staticFile()
  volume: number;   // base gain; Phase 8 ducking multiplies it per frame
  // Always true in practice — ambience beds are <=30s ElevenLabs Sound
  // Effects clips (CLAUDE.md §7.9) tiled across a longer section via
  // Remotion-native <Audio loop> (decided, roadmap §6 Decision 9). Kept as
  // an explicit field (not hardcoded in the component) so a future props
  // version could disable it without a type change.
  loop:   boolean;
  start_ms?: number;
  duration_ms?: number;
}

export interface SfxCueData {
  src:         string;   // relative path, resolved via staticFile()
  start_ms:    number;   // cue's own start within this composition's timeline
  duration_ms: number;   // how long the cue plays for
  volume:      number;   // 0-1, static (no ducking yet — Phase 8)
  // "impact" (discrete/percussive — duck the bed harder to punch through) or
  // "texture" (continuous/ambient-blending — light/no extra bed duck).
  // Live-canary fix (prisoners/forgery counterfeiting review): a flat duck
  // strength for every cue made background intensity read as "changes are
  // noticeable" — see AudioDesignTracks.tsx's sfxBedDuckGainAtFrame().
  // Optional for backward compatibility with a props file written before
  // this field existed; AudioDesignTracks.tsx defaults a missing value to
  // "impact" (the pre-existing flat behavior).
  duck_class?: "impact" | "texture";
}

export interface AudioMixData {
  speech_ranges: Array<{start_ms: number; end_ms: number}>;
  duck_multiplier: number;
  attack_ms: number;
  release_ms: number;
  crossfade_ms: number;
}

// ── Composition props ─────────────────────────────────────────────────────────

// Index signature required by Remotion's CalculateMetadataFunction constraint
interface RemotionProps { [key: string]: unknown }

export interface MainVideoProps extends RemotionProps {
  content_id:  string;
  language:    string;
  audio_file:  string;
  duration_ms: number;
  sections:    SectionData[];
  subtitles:   StandardSubtitles;
  // Chunked rendering only (renderer.py's render_main_video_chunked): each
  // chunk is its own independent Remotion composition, so this chunk's own
  // first section has no local sections[idx - 1] to read an incoming
  // transition off of. leading_transition carries the real
  // transition_to_next of the section that immediately precedes this
  // chunk (the last section of the previous chunk) so it isn't silently
  // discarded as a hard cut. Absent/undefined for a non-chunked render and
  // for the very first chunk, where there is genuinely nothing before it.
  leading_transition?: Transition;
  watermark?: WatermarkData;
  music?:     MusicData;
  ambience?:  AmbienceData | AmbienceData[];
  sfx_cues?:  SfxCueData[];
  audio_mix?: AudioMixData;
}

export interface ShortProps extends RemotionProps {
  content_id:   string;
  language:     string;
  audio_file:   string;
  short_index:  number;
  start_ms:     number;
  end_ms:       number;
  duration_ms:  number;
  sections:     SectionData[];
  subtitles:    KaraokeSubtitles;
  part_label:   string;
  total_parts:  number;
  watermark?: WatermarkData;
  music?:     MusicData;
  ambience?:  AmbienceData | AmbienceData[];
  sfx_cues?:  SfxCueData[];
  audio_mix?: AudioMixData;
}
