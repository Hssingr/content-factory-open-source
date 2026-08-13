import React from "react";
import { Audio, Sequence, staticFile, useVideoConfig } from "remotion";
import { AmbienceData, AudioMixData, MusicData, SfxCueData } from "../types";

// Phase 4 of code_report/elevenlabs_audio_design_roadmap.md — render-layer
// plumbing + hand-fed-fixture proof-of-concept for music/ambience/SFX
// tracks alongside narration. Phase 8 applies Whisper-driven per-frame
// ducking and ambience crossfades. Shared between MainVideo.tsx and Short.tsx,
// mirroring Watermark.tsx's format-agnostic precedent — nothing here
// depends on composition dimensions or aspect ratio.
//
// Agent 4 supplies resolved local paths; Agent 5 supplies speech windows.

interface Props {
  music?:   MusicData;
  ambience?: AmbienceData | AmbienceData[];
  sfxCues?: SfxCueData[];
  audioMix?: AudioMixData;
}

export const duckingGainAtFrame = (frame: number, fps: number, mix?: AudioMixData): number => {
  if (!mix || mix.speech_ranges.length === 0) return 1;
  const timeMs = (frame / fps) * 1000;
  let gain = 1;
  for (const range of mix.speech_ranges) {
    if (timeMs >= range.start_ms && timeMs <= range.end_ms) {
      gain = Math.min(gain, mix.duck_multiplier);
    } else if (timeMs < range.start_ms && timeMs >= range.start_ms - mix.attack_ms) {
      const progress = (timeMs - (range.start_ms - mix.attack_ms)) / Math.max(1, mix.attack_ms);
      gain = Math.min(gain, 1 + (mix.duck_multiplier - 1) * progress);
    } else if (timeMs > range.end_ms && timeMs <= range.end_ms + mix.release_ms) {
      const progress = (timeMs - range.end_ms) / Math.max(1, mix.release_ms);
      gain = Math.min(gain, mix.duck_multiplier + (1 - mix.duck_multiplier) * progress);
    }
  }
  return gain;
};

// Live-canary fix (content 3ff882b4): every SFX cue in a real run played at a
// flat, un-ducked volume regardless of whether narration was actively
// speaking at that instant — cross-checking that run's cue timestamps against
// its own speech ranges showed essentially every cue overlapped active
// narration, where a short (~1s) discrete sound gets psychoacoustically
// masked by continuous speech on top of an already-quieter SFX loudness
// target. Narration itself is never touched (CLAUDE.md §7.9: "sound effects
// play under narration, never over it" — ducking narration down would
// invert that), so the only safe lever is giving the SFX cue a moment of
// extra clearance against the OTHER background beds (music/ambience) —
// applied only to those two, on top of (never replacing) the existing
// narration-driven duckingGainAtFrame.
const _SFX_BED_DUCK_MULTIPLIER = 0.45;
const _SFX_BED_DUCK_ATTACK_MS = 80;
const _SFX_BED_DUCK_RELEASE_MS = 200;

// Live-canary fix (prisoners/forgery counterfeiting review): the single flat
// -7dB (0.45x) duck above was applied to EVERY cue regardless of what kind of
// sound it was — a genuinely discrete/percussive event (a stamp thud, a
// splash) should still punch through, but a continuous/textural cue (a
// machine hum, a paper rustle, an idling press) is meant to blend into the
// bed, not fight it for -7dB every time it plays. Cross-referenced against a
// real review that read this as "background intensity changes are
// noticeable rather than invisible" — especially pronounced in a Short,
// where cues fire proportionally far more often per minute than in
// long-form. `duck_class` is planned deterministically per-cue in
// `audio_design_planner._classify_sfx_duck_class()`; a cue with no
// `duck_class` at all (a props file written before this field existed)
// defaults to `"impact"`, the exact pre-existing flat behavior.
const _SFX_BED_DUCK_MULTIPLIER_BY_CLASS: Record<string, number> = {
  impact: _SFX_BED_DUCK_MULTIPLIER,
  texture: 0.85,
};

const _duckMultiplierForCue = (cue: SfxCueData): number =>
  _SFX_BED_DUCK_MULTIPLIER_BY_CLASS[cue.duck_class ?? "impact"] ?? _SFX_BED_DUCK_MULTIPLIER;

export const sfxBedDuckGainAtFrame = (
  frame: number, fps: number, sfxCues?: SfxCueData[],
): number => {
  if (!sfxCues || sfxCues.length === 0) return 1;
  const timeMs = (frame / fps) * 1000;
  let gain = 1;
  for (const cue of sfxCues) {
    const start = cue.start_ms;
    const end = cue.start_ms + cue.duration_ms;
    const multiplier = _duckMultiplierForCue(cue);
    if (timeMs >= start && timeMs <= end) {
      gain = Math.min(gain, multiplier);
    } else if (timeMs < start && timeMs >= start - _SFX_BED_DUCK_ATTACK_MS) {
      const progress = (timeMs - (start - _SFX_BED_DUCK_ATTACK_MS)) / _SFX_BED_DUCK_ATTACK_MS;
      gain = Math.min(gain, 1 + (multiplier - 1) * progress);
    } else if (timeMs > end && timeMs <= end + _SFX_BED_DUCK_RELEASE_MS) {
      const progress = (timeMs - end) / _SFX_BED_DUCK_RELEASE_MS;
      gain = Math.min(gain, multiplier + (1 - multiplier) * progress);
    }
  }
  return gain;
};

// Live-canary fix (content 3ff882b4): a looped ambience bed
// (AmbienceData.loop=true, roadmap §6 Decision 9's Remotion-native
// <Audio loop>) restarts the SAME ~30s clip from frame 0 with a hard cut —
// no crossfade at the wrap point. A real 87s Short looped its ambience clip
// ~2.9 times with two audible seams; if the generated clip has any natural
// edge amplitude taper (common for an isolated foreground-free ambience
// sample), each wrap reads as a periodic level dip/jump — one contributor to
// "the perceived bed changes noticeably across the video." True crossfaded
// retiling would need re-mounting multiple <Audio> elements per loop cycle
// with the source clip's own length as a hard ceiling (Remotion has no
// native crossfading-loop primitive); instead this masks every wrap point
// with a short, symmetric volume dip centered exactly on the seam — the same
// "duck the seam" trick loop-sample libraries commonly use — which is safe
// (uses only the already-known clip length), simple, and turns a hard,
// audible cut into a brief, deliberate-sounding dip.
const _LOOP_SEAM_MASK_MS = 260;
const _LOOP_SEAM_MASK_MIN_GAIN = 0.4;

export const loopSeamMaskGainAtFrame = (
  frame: number, fps: number, loopDurationMs?: number,
): number => {
  if (!loopDurationMs || loopDurationMs <= 0) return 1;
  const loopFrames = (loopDurationMs / 1000) * fps;
  if (loopFrames <= 1) return 1;
  const seamFrames = Math.max(1, (_LOOP_SEAM_MASK_MS / 1000) * fps);
  const posInLoop = ((frame % loopFrames) + loopFrames) % loopFrames;
  const distanceToSeam = Math.min(posInLoop, loopFrames - posInLoop);
  if (distanceToSeam >= seamFrames) return 1;
  const progress = distanceToSeam / seamFrames; // 0 at the seam itself, 1 at the window edge
  return _LOOP_SEAM_MASK_MIN_GAIN + (1 - _LOOP_SEAM_MASK_MIN_GAIN) * progress;
};

export const AudioDesignTracks: React.FC<Props> = ({ music, ambience, sfxCues, audioMix }) => {
  const { fps } = useVideoConfig();
  const ambienceTracks = ambience ? (Array.isArray(ambience) ? ambience : [ambience]) : [];

  return (
    <>
      {music && music.src && (
        <Audio
          src={staticFile(music.src)}
          volume={(frame) => music.volume
            * duckingGainAtFrame(frame, fps, audioMix)
            * sfxBedDuckGainAtFrame(frame, fps, sfxCues)}
        />
      )}

      {ambienceTracks.map((track, idx) => {
        if (!track.src) return null;
        const startFrame = Math.max(0, Math.round(((track.start_ms ?? 0) / 1000) * fps));
        const nominalDuration = track.duration_ms == null
          ? undefined
          : Math.max(1, Math.round((track.duration_ms / 1000) * fps));
        const fadeFrames = Math.max(0, Math.round(((audioMix?.crossfade_ms ?? 0) / 1000) * fps));
        const fadeIn = idx > 0 ? Math.min(fadeFrames, Math.floor((nominalDuration ?? fadeFrames * 2) / 2)) : 0;
        const fadeOut = idx + 1 < ambienceTracks.length ? Math.min(fadeFrames, Math.floor((nominalDuration ?? fadeFrames * 2) / 2)) : 0;
        const sequenceFrom = Math.max(0, startFrame - fadeIn);
        const durationInFrames = nominalDuration == null ? undefined : nominalDuration + fadeIn + fadeOut;
        return (
          <Sequence key={`ambience-${idx}`} from={sequenceFrom} durationInFrames={durationInFrames}>
            <Audio
              src={staticFile(track.src)}
              volume={(frame) => {
                let fadeGain = 1;
                if (fadeIn > 0 && frame < fadeIn) fadeGain = frame / fadeIn;
                if (fadeOut > 0 && durationInFrames != null && frame > durationInFrames - fadeOut) {
                  fadeGain = Math.min(fadeGain, (durationInFrames - frame) / fadeOut);
                }
                // loopSeamMaskGainAtFrame uses the LOCAL frame (relative to
                // this Sequence's own mount, where the looped <Audio>'s own
                // playback position resets to 0) — every other gain factor
                // here uses absolute composition time.
                return track.volume * Math.max(0, fadeGain)
                  * duckingGainAtFrame(sequenceFrom + frame, fps, audioMix)
                  * sfxBedDuckGainAtFrame(sequenceFrom + frame, fps, sfxCues)
                  * (track.loop ? loopSeamMaskGainAtFrame(frame, fps, track.duration_ms) : 1);
              }}
              loop={track.loop}
            />
          </Sequence>
        );
      })}

      {(sfxCues ?? []).map((cue, idx) => {
        const startFrame = Math.max(0, Math.round((cue.start_ms / 1000) * fps));
        const durFrames  = Math.max(1, Math.round((cue.duration_ms / 1000) * fps));
        return (
          <Sequence key={`sfx-${idx}`} from={startFrame} durationInFrames={durFrames}>
            <Audio src={staticFile(cue.src)} volume={cue.volume} />
          </Sequence>
        );
      })}
    </>
  );
};
