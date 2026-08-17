# Content Factory

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![Remotion](https://img.shields.io/badge/Remotion-4.0-0B84F3)
![License](https://img.shields.io/badge/License-MIT-green)

An autonomous, quality-gated pipeline that turns real stories into multilingual long-form videos and standalone vertical Shorts.

## Overview

Content Factory automates the media-production lifecycle: channel configuration, story discovery and approval, scriptwriting, narration, transcription, visual planning, image generation, rendering, metadata, and publishing. An operator defines a channel and schedule, then reviews story candidates through Telegram; the pipeline produces platform-ready videos with synchronized narration, captions, visuals, audio design, thumbnails, and metadata.

Long-form videos and Shorts are treated as related but distinct products. A parent story can produce independently written short episodes with their own hooks and arcs. Shorts reuse suitable parent visuals, but always have their own scripts, narration, timing, and vertical render. Solo Shorts can also pass through the pipeline without a parent.

The central design rule is **LLMs propose; deterministic code decides**. Models perform research, planning, and creative generation, while Python owns state transitions, schema validation, timing, retry limits, quality gates, and paid-call decisions. This makes a probabilistic workflow testable, observable, resumable, and cost-aware.

## Architecture

Content Factory is a staged, database-backed pipeline. FastAPI exposes configuration and approval endpoints, Celery Beat finds eligible work, and independent Celery tasks claim content according to persisted status. PostgreSQL is the source of truth; agents do not call one another directly or depend on another agent's private implementation.

```mermaid
flowchart LR
    UI[React setup UI] --> API[FastAPI]
    TG[Telegram approval] <--> API
    API --> DB[(PostgreSQL)]
    BEAT[Celery Beat] --> Q[(Redis)] --> W[Celery workers]
    W <--> DB

    subgraph Pipeline[Status-gated pipeline]
        A1[1. Channel setup] --> A2[2. Discovery + scripts]
        A2 --> A3[3. TTS + transcription]
        A3 --> A4[4. Storyboard + visuals]
        A4 --> A5[5. Render + verification]
        A5 --> A6[6. Metadata + thumbnail]
        A6 --> A7[7. Publishing]
    end

    W --> Pipeline
    A2 --> LLM[Anthropic / OpenAI]
    A3 --> EL[ElevenLabs]
    A3 --> WH[Whisper]
    A4 --> FAL[fal.ai / Flux]
    A5 --> REM[Remotion + FFmpeg]
    A7 --> TT[TikTok]
```

```mermaid
stateDiagram-v2
    [*] --> PENDING_APPROVAL: discovery
    PENDING_APPROVAL --> APPROVED: Telegram
    APPROVED --> GENERATING_SCRIPTS
    GENERATING_SCRIPTS --> SCRIPTS_VALIDATED
    SCRIPTS_VALIDATED --> GENERATING_AUDIO
    GENERATING_AUDIO --> AUDIO_DONE
    AUDIO_DONE --> GENERATING_VISUALS
    GENERATING_VISUALS --> PARENT_VISUALS_DONE: parent
    GENERATING_VISUALS --> CHILD_SHORT_VISUALS_DONE: short
    PARENT_VISUALS_DONE --> RENDERING
    CHILD_SHORT_VISUALS_DONE --> RENDERING
    RENDERING --> RENDERED
    RENDERED --> GENERATING_METADATA
    GENERATING_METADATA --> METADATA_PENDING_APPROVAL
    METADATA_PENDING_APPROVAL --> METADATA_APPROVED
    METADATA_APPROVED --> [*]: publish
```

A child Short can generate audio as soon as its own scripts are validated. It waits only for the parent's persisted visual set before remapping visuals—never for the parent MP4—and never uses parent audio. Stage-specific statuses form durable hand-off contracts, while stale-state recovery redispatches work after interrupted workers.

| Agent | Responsibility | Output contract |
|---|---|---|
| 1 — Setup | Channel identity, niche, languages, voices, platforms, OAuth, logo, and schedule | Validated channel configuration snapshot |
| 2 — Editorial | Discovery, deduplication, scoring, rights checks, approval, blueprints, long scripts, and Short scripts | Complete validated script set per language |
| 3 — Audio | ElevenLabs narration, pause control, processing, and Whisper transcription | Audio, transcript, word timestamps, and section boundaries |
| 4 — Visuals | Visual bible, character continuity, storyboards, image routing/generation, and audio-design plans | Gap-free visual timeline and validated assets |
| 5 — Render | Remotion props, subtitles, audio mix, chunked renders, and technical verification | Verified horizontal or vertical MP4 |
| 6 — Packaging | Platform-aware titles, descriptions, thumbnails, and approval | Approved platform metadata |
| 7 — Distribution | Scheduling, credentials, upload, and verification | Published post and result (TikTok implemented) |

## Key Features

- Automated source discovery with freshness, duplication, source-quality, feasibility, and rights gates.
- Telegram approval with timeout handling and manual-story fallback.
- Blueprint-first multilingual scripts with section continuity and structural validation.
- Long-form, child Short, and Solo Short workflows with format-specific pacing.
- ElevenLabs narration plus hosted Whisper timestamps and local `faster-whisper` fallback.
- Character-consistent storyboards, fact-aware image routing, Flux generation, and visual reuse.
- Music, ambience, and SFX planning with ducking, mixing, and loudness normalization.
- Landscape and portrait Remotion compositions, subtitles, watermarks, and Short labels.
- Platform metadata, YouTube thumbnails, TikTok OAuth, scheduling, publishing, and verification.

## Engineering Highlights

### Deterministic control around probabilistic generation

Structured LLM responses are treated as untrusted input. Python validates narrative shape, length, language, timing, prompt specificity, asset integrity, and transition eligibility. Major violations receive a bounded repair or regeneration attempt; minor findings remain visible as telemetry. Unknown model routes and unsupported capabilities fail loudly.

### Durable orchestration instead of call-chain coupling

PostgreSQL status is the coordination protocol. Celery tasks claim only eligible states, each agent owns defined transitions, and parent/child dependencies are persisted readiness conditions. This supports independent workers, restart recovery, partial reruns, and failure isolation without one fragile, long-running process.

### Quality gates before expensive work

Checks run at the cheapest useful point: stories before scripts, scripts before TTS, prompts before image generation, media before rendering, and artifacts after rendering. Final videos are checked with `ffprobe`, black-frame and silence detection, duration checks, and timeline sanity checks. Retries are explicit and capped, preventing hidden degradation and runaway spend.

### Timeline correctness as a first-class invariant

Narration is the timing authority. Silence compression occurs before boundaries and transcription are finalized, preventing drift. Storyboard beats anchor to transcript phrases, respect sentence boundaries and hold caps, then tile the timeline without gaps. Verification inspects the actual artifact rather than trusting a successful renderer exit code.

### Cost- and capability-aware model routing

Text tasks map centrally to specialist, flagship, workhorse, or budget tiers. Anthropic and OpenAI provider behavior stays behind adapters, and image generation uses a capability registry. Visual reuse, caching, bounded retries, and optional local transcription reduce repeated paid work.

### Cross-shot continuity and operational resilience

A visual bible, character references, prop and era rules, contradiction checks, duplicate-image detection, and monotony analysis keep generated shots coherent. Stage-specific stale-work thresholds recover interrupted jobs; credentials are Fernet-encrypted; OAuth state is validated; and chunked, concurrency-controlled rendering limits Chromium memory pressure.

## Tech Stack

| Layer | Technology | Role |
|---|---|---|
| Backend | Python 3.11+, FastAPI, Pydantic | API, schemas, validators, pipeline logic |
| Orchestration | Celery, Celery Beat, Redis | Tasks, scheduling, transport, recovery |
| Persistence | PostgreSQL, SQLAlchemy 2.0, Alembic | Workflow state, metadata, migrations |
| Text AI | Anthropic Claude, OpenAI | Research, scripts, storyboards, metadata |
| Speech | ElevenLabs | Multilingual TTS and audio assets |
| Transcription | OpenAI Whisper, `faster-whisper` | Word timestamps and local fallback |
| Images | fal.ai, Flux, Pillow | Visuals, thumbnails, image processing |
| Video | Remotion 4, React, TypeScript, FFmpeg | Composition, audio mix, render, verification |
| Setup UI | React 18, Vite | Channel onboarding and configuration |
| Approval / publishing | Telegram Bot API, TikTok API | Review, OAuth, upload, verification |
| Security | Fernet, PyJWT | Encrypted credentials and tokens |
| Testing | pytest | Unit, contract, regression, and pipeline tests |

## Project Structure

```text
content-factory/
├── app/
│   ├── agents/
│   │   ├── agent1_setup/        # channel configuration
│   │   ├── agent2_discovery/    # discovery, approval, and scripts
│   │   ├── agent3_audio/        # TTS and transcription
│   │   ├── agent4_visuals/      # storyboards and media generation
│   │   ├── agent5_render/       # composition and verification
│   │   ├── agent6_metadata/     # metadata and thumbnails
│   │   └── agent7_publish/      # publishing integrations
│   ├── models/                  # SQLAlchemy models
│   ├── schemas/                 # API and AI-output schemas
│   ├── scheduler/               # Celery tasks and Beat schedule
│   ├── services/                # shared AI, media, auth, platform clients
│   ├── ui/                      # React/Vite setup application
│   ├── config.py                # typed environment settings
│   └── main.py                  # FastAPI application
├── alembic/                     # database migrations
├── remotion/                    # video compositions
├── tests/                       # regression and pipeline suite
├── CLAUDE.md                    # detailed architecture and rules
└── requirements.txt             # Python dependencies
```

## Getting Started

Prerequisites: Python 3.11+, Node.js 18+, PostgreSQL, Redis, and FFmpeg/ffprobe.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cd remotion && npm install && cd ..
cd app/ui && npm install && cd ../..
```

Create `.env` in the repository root. Configure `DATABASE_URL`, `REDIS_URL`, `FERNET_KEY`, the selected LLM provider and model names/API key, and the services used by your workflow (`ELEVENLABS_API_KEY`, `OPENAI_API_KEY`, `FAL_KEY`, and Telegram credentials). See `app/config.py` for the full typed configuration.

```bash
alembic upgrade head
uvicorn app.main:app --reload
```

In separate terminals, start the worker, scheduler, and optional setup UI:

```bash
celery -A app.scheduler worker --loglevel=info
celery -A app.scheduler beat --loglevel=info
cd app/ui && npm run dev
```

The health endpoint is `http://localhost:8000/api/health`; Vite defaults to `http://localhost:5173`.

## Testing

```bash
python -m pip install pytest
python -m pytest -q
```

The suite covers state transitions, parent/Short separation, structured AI contracts, validators, audio/timestamp alignment, image reuse and repair, subtitles, rendering, OAuth, metadata, and TikTok publishing. Media integration tests may require Node.js and FFmpeg.

## Project Status

**Last open-source version: v1.0.0.**

This repository is the last public release. It contains the end-to-end pipeline through metadata generation and the implemented TikTok publishing slice. Later development continues privately.

## License

This project is licensed under the MIT License.
