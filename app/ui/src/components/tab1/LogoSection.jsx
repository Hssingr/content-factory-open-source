import { useEffect, useRef, useState } from 'react'
import { api } from '../../api/agent1'

const ACCEPTED_TYPES = ['image/png', 'image/jpeg', 'image/webp']
const MAX_UPLOAD_BYTES = 8 * 1024 * 1024
const DEFAULT_OPACITY_PCT = 55

// A logo is optional throughout — every action here persists immediately
// via its own API call (upload accepts on the spot; generate produces a
// candidate the operator must explicitly accept). There is nothing staged
// in App.jsx to "save" on Next, so this component is self-contained: it
// fetches its own current state on mount and re-fetches after each
// mutation, the same self-fetching convention ActivationStep.jsx already
// uses for its own readiness panel.
//
// The watermark itself (derived automatically the moment a logo is
// accepted/uploaded) can be further customized independently: replaced
// with a direct upload, reset back to the derived one, or have its
// render-time transparency adjusted — the slider updates the preview
// instantly (client-side opacity, no round trip) and persists on release.
export default function LogoSection({ channelId }) {
  const [channel, setChannel] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const [candidateReady, setCandidateReady] = useState(false)
  const [generating, setGenerating] = useState(false)
  const [accepting, setAccepting] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [clearing, setClearing] = useState(false)
  const [uploadingWatermark, setUploadingWatermark] = useState(false)
  const [resettingWatermark, setResettingWatermark] = useState(false)
  const [savingOpacity, setSavingOpacity] = useState(false)

  // Live preview state — decoupled from `channel.watermark_opacity` so
  // dragging the slider updates the preview instantly, before the save
  // round trip (fired on release) resolves.
  const [opacityPct, setOpacityPct] = useState(DEFAULT_OPACITY_PCT)

  // Cache-buster — logo files are re-derived at fixed filenames
  // (original.png / watermark.png / candidate.png), so the browser must be
  // told the URL changed after every mutation or it will keep showing a
  // stale cached image.
  const [imgVersion, setImgVersion] = useState(() => Date.now())
  const fileInputRef = useRef(null)
  const watermarkFileInputRef = useRef(null)

  const load = async () => {
    if (!channelId) return
    setLoading(true)
    setError('')
    try {
      const ch = await api.getChannel(channelId)
      setChannel(ch)
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { load() }, [channelId])

  // Keep the slider synced to the server's own value whenever it changes
  // (initial load, or after any mutation returns a fresh channel) — but
  // never while the operator is actively dragging it (a slider drag never
  // itself calls setChannel, so this can't fight the live preview).
  useEffect(() => {
    if (typeof channel?.watermark_opacity === 'number') {
      setOpacityPct(Math.round(channel.watermark_opacity * 100))
    }
  }, [channel?.watermark_opacity])

  const hasAcceptedLogo = Boolean(channel?.logo_path)

  const generate = async () => {
    setError('')
    setGenerating(true)
    try {
      await api.generateChannelLogo(channelId)
      setCandidateReady(true)
      setImgVersion(Date.now())
    } catch (e) {
      setError(e.message)
    } finally {
      setGenerating(false)
    }
  }

  const accept = async () => {
    setError('')
    setAccepting(true)
    try {
      const ch = await api.acceptChannelLogo(channelId)
      setChannel(ch)
      setCandidateReady(false)
      setImgVersion(Date.now())
    } catch (e) {
      setError(e.message)
    } finally {
      setAccepting(false)
    }
  }

  const onFileChosen = async (e) => {
    const file = e.target.files?.[0]
    e.target.value = '' // allow re-choosing the same file later
    if (!file) return
    setError('')
    if (!ACCEPTED_TYPES.includes(file.type)) {
      setError(`Unsupported image type: ${file.type || 'unknown'} — use PNG, JPEG, or WebP.`)
      return
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      setError(`Logo file too large (max ${MAX_UPLOAD_BYTES / (1024 * 1024)}MB).`)
      return
    }
    setUploading(true)
    try {
      const ch = await api.uploadChannelLogo(channelId, file)
      setChannel(ch)
      setCandidateReady(false)
      setImgVersion(Date.now())
    } catch (e) {
      setError(e.message)
    } finally {
      setUploading(false)
    }
  }

  const removeLogo = async () => {
    setError('')
    setClearing(true)
    try {
      const ch = await api.deleteChannelLogo(channelId)
      setChannel(ch)
      setCandidateReady(false)
      setImgVersion(Date.now())
    } catch (e) {
      setError(e.message)
    } finally {
      setClearing(false)
    }
  }

  const onWatermarkFileChosen = async (e) => {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file) return
    setError('')
    if (!ACCEPTED_TYPES.includes(file.type)) {
      setError(`Unsupported image type: ${file.type || 'unknown'} — use PNG, JPEG, or WebP.`)
      return
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      setError(`Watermark file too large (max ${MAX_UPLOAD_BYTES / (1024 * 1024)}MB).`)
      return
    }
    setUploadingWatermark(true)
    try {
      const ch = await api.uploadChannelWatermark(channelId, file)
      setChannel(ch)
      setImgVersion(Date.now())
    } catch (e) {
      setError(e.message)
    } finally {
      setUploadingWatermark(false)
    }
  }

  const resetWatermark = async () => {
    setError('')
    setResettingWatermark(true)
    try {
      const ch = await api.resetChannelWatermark(channelId)
      setChannel(ch)
      setImgVersion(Date.now())
    } catch (e) {
      setError(e.message)
    } finally {
      setResettingWatermark(false)
    }
  }

  // Instant, client-side-only preview update — no API call here.
  const onOpacityChange = (e) => setOpacityPct(Number(e.target.value))

  // Fired on release (mouse/touch/keyboard) — persists the value the
  // preview is already showing.
  const persistOpacity = async () => {
    setError('')
    setSavingOpacity(true)
    try {
      const ch = await api.setChannelWatermarkOpacity(channelId, opacityPct / 100)
      setChannel(ch)
    } catch (e) {
      setError(e.message)
    } finally {
      setSavingOpacity(false)
    }
  }

  const busy = generating || accepting || uploading || clearing
    || uploadingWatermark || resettingWatermark || savingOpacity

  return (
    <div className="logo-section">
      <p className="voice-description">
        Optional — a logo lets Content Factory burn a semi-transparent white watermark,
        at a transparency level you choose, onto every video this channel renders.
        Upload an image directly, or have Claude's image model generate one from your
        channel name, niche, and description.
      </p>

      {error && <div className="error-banner" style={{ marginTop: 10 }}>{error}</div>}

      {loading ? (
        <p className="voice-description" style={{ marginTop: 12 }}>Loading…</p>
      ) : (
        <>
          <div className="logo-action-row">
            <input
              ref={fileInputRef}
              type="file"
              accept={ACCEPTED_TYPES.join(',')}
              style={{ display: 'none' }}
              onChange={onFileChosen}
            />
            <button
              type="button"
              className="btn-secondary"
              disabled={busy}
              onClick={() => fileInputRef.current?.click()}
            >
              {uploading ? 'Uploading…' : '📁 Upload image'}
            </button>
            <button
              type="button"
              className="btn-suggest"
              disabled={busy}
              onClick={generate}
            >
              {generating ? 'Generating…' : '✨ Generate from channel info'}
            </button>
            {hasAcceptedLogo && (
              <button
                type="button"
                className="btn-secondary btn-danger btn-sm"
                disabled={busy}
                onClick={removeLogo}
              >
                {clearing ? 'Removing…' : 'Remove logo'}
              </button>
            )}
          </div>

          {candidateReady && (
            <div className="logo-candidate-card">
              <div className="logo-preview-tile">
                <img
                  src={`${api.channelLogoUrl(channelId, 'candidate')}?v=${imgVersion}`}
                  alt="Generated logo candidate"
                  className="logo-preview-img"
                />
              </div>
              <div className="logo-candidate-actions">
                <p className="voice-description">
                  A new candidate — accept it to use it as this channel's logo, or
                  generate another.
                </p>
                <div className="logo-action-row">
                  <button type="button" className="btn-primary btn-sm" disabled={busy} onClick={accept}>
                    {accepting ? 'Accepting…' : 'Use this logo'}
                  </button>
                  <button type="button" className="btn-secondary btn-sm" disabled={busy} onClick={generate}>
                    {generating ? 'Generating…' : 'Regenerate'}
                  </button>
                </div>
              </div>
            </div>
          )}

          {hasAcceptedLogo && (
            <div className="logo-preview-row">
              <div>
                <span className="field-label">Logo</span>
                <div className="logo-preview-tile">
                  <img
                    src={`${api.channelLogoUrl(channelId, 'original')}?v=${imgVersion}`}
                    alt="Channel logo"
                    className="logo-preview-img"
                  />
                </div>
                <span className="badge badge--success" style={{ marginTop: 6, display: 'inline-block' }}>
                  {channel.logo_source === 'generated' ? 'AI-generated' : 'Uploaded'}
                </span>
              </div>

              <div className="logo-watermark-panel">
                <span className="field-label">Watermark</span>
                <p className="voice-description" style={{ marginTop: 2, marginBottom: 6 }}>
                  Exactly how it will look burned into your videos, at the transparency below.
                </p>
                <div className="logo-preview-tile logo-preview-tile--dark">
                  <img
                    src={`${api.channelLogoUrl(channelId, 'watermark')}?v=${imgVersion}`}
                    alt="Watermark preview"
                    className="logo-preview-img logo-preview-img--watermark"
                    style={{ opacity: opacityPct / 100 }}
                  />
                </div>

                <div className="logo-opacity-row">
                  <span className="logo-opacity-label">Transparency</span>
                  <input
                    type="range"
                    min="0"
                    max="100"
                    step="5"
                    value={opacityPct}
                    onChange={onOpacityChange}
                    onMouseUp={persistOpacity}
                    onTouchEnd={persistOpacity}
                    onKeyUp={persistOpacity}
                    disabled={busy}
                    className="logo-opacity-slider"
                  />
                  <span className="logo-opacity-value">
                    {opacityPct}%{savingOpacity ? ' · saving…' : ''}
                  </span>
                </div>

                <div className="logo-action-row" style={{ marginTop: 10 }}>
                  <input
                    ref={watermarkFileInputRef}
                    type="file"
                    accept={ACCEPTED_TYPES.join(',')}
                    style={{ display: 'none' }}
                    onChange={onWatermarkFileChosen}
                  />
                  <button
                    type="button"
                    className="btn-secondary btn-sm"
                    disabled={busy}
                    onClick={() => watermarkFileInputRef.current?.click()}
                  >
                    {uploadingWatermark ? 'Uploading…' : 'Replace watermark'}
                  </button>
                  <button
                    type="button"
                    className="btn-secondary btn-sm"
                    disabled={busy}
                    onClick={resetWatermark}
                  >
                    {resettingWatermark ? 'Resetting…' : 'Reset to auto-generated'}
                  </button>
                </div>
              </div>
            </div>
          )}

          {!hasAcceptedLogo && !candidateReady && (
            <p className="voice-description" style={{ marginTop: 10 }}>
              No logo set — you can skip this step and add one later.
            </p>
          )}
        </>
      )}
    </div>
  )
}
