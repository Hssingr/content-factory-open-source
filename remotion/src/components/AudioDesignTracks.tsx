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

export const AudioDesignTracks: React.FC<Props> = ({ music, ambience, sfxCues, audioMix }) => {
  const { fps } = useVideoConfig();
  const ambienceTracks = ambience ? (Array.isArray(ambience) ? ambience : [ambience]) : [];

  return (
    <>
      {music && music.src && (
        <Audio src={staticFile(music.src)} volume={(frame) => music.volume * duckingGainAtFrame(frame, fps, audioMix)} />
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
                return track.volume * Math.max(0, fadeGain)
                  * duckingGainAtFrame(sequenceFrom + frame, fps, audioMix);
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
