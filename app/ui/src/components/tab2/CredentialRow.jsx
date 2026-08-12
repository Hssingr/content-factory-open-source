import { useState, useCallback } from 'react'
import { api } from '../../api/agent1'
import { CREDENTIAL_FIELDS } from './platformFields'
import { PLATFORMS } from '../../constants'

// Platforms with no dashboard-generated permanent token — the operator must
// go through a live OAuth consent popup instead of pasting fields. See
// code_report/agent7_publisher_and_credential_verification_roadmap.md §7.7.
const OAUTH_CONNECT_PLATFORMS = new Set(['tiktok'])

export default function CredentialRow({
  channelId, platform, language, onVerified, onDisconnected,
  initialVerified = false, initialPlatformChannelId = '',
}) {
  const fields        = CREDENTIAL_FIELDS[platform] ?? []
  const platformInfo  = PLATFORMS.find(p => p.id === platform)
  const isOAuthConnect = OAUTH_CONNECT_PLATFORMS.has(platform)

  const [values,     setValues]     = useState(() => Object.fromEntries(fields.map(f => [f.key, ''])))
  const [verified,   setVerified]   = useState(initialVerified)
  const [saving,     setSaving]     = useState(false)
  const [connecting, setConnecting] = useState(false)
  const [disconnecting, setDisconnecting] = useState(false)
  const [expanded,   setExpanded]   = useState(!initialVerified) // pre-verified rows start collapsed
  const [error,      setError]      = useState('')
  // The connected account's human-readable identity (e.g. a TikTok
  // @handle) — PlatformResponse.platform_channel_id. Real production gap
  // this closes: previously a verified row showed only a "✓ Verified"
  // badge with no way to tell WHICH account it was connected to, or any
  // way to switch accounts short of editing the database by hand.
  const [platformChannelId, setPlatformChannelId] = useState(initialPlatformChannelId)

  const update    = (key, val) => setValues(prev => ({ ...prev, [key]: val }))
  const canVerify = fields.every(f => values[f.key]?.trim())

  const handleVerify = async () => {
    setSaving(true)
    setError('')
    try {
      // saveCredentials verifies before storing (verify-before-store pattern,
      // CLAUDE.md §8.3) — no separate verifyCredential call needed.
      const updated = await api.saveCredentials(channelId, { language, platform, credentials: values })
      const row = updated.platforms.find(p => p.platform === platform && p.language === language)
      setPlatformChannelId(row?.platform_channel_id || '')
      setVerified(true)
      setExpanded(false)
      onVerified()
    } catch (e) {
      setError(e.message)
    } finally {
      setSaving(false)
    }
  }

  const handleDisconnect = async () => {
    setDisconnecting(true)
    setError('')
    try {
      await api.disconnectCredential(channelId, { language, platform })
      setVerified(false)
      setPlatformChannelId('')
      setValues(Object.fromEntries(fields.map(f => [f.key, ''])))
      setExpanded(true)
      onDisconnected?.()
    } catch (e) {
      setError(e.message)
    } finally {
      setDisconnecting(false)
    }
  }

  // TikTok has no dashboard-generated permanent token — "connecting" means
  // opening a real OAuth consent popup and waiting for its result, which
  // arrives via window.postMessage from the popup's own confirmation page
  // (app/agents/agent1_setup/routers/oauth.py's _popup_response — that
  // route does the actual save+verify server-side; this only reflects the
  // outcome into the row's UI). No `event.origin` allowlist check here:
  // postMessage's own `targetOrigin` argument (set server-side to
  // settings.frontend_base_url) already restricts delivery to pages at our
  // frontend's origin before this listener ever runs, and the payload's
  // `source`/`platform`/`language` fields filter out anything unrelated.
  const handleConnect = useCallback(() => {
    setError('')
    setConnecting(true)
    const popup = window.open(
      api.tiktokConnectUrl(channelId, language),
      'content_factory_tiktok_oauth',
      'width=620,height=760',
    )

    const cleanup = () => {
      window.removeEventListener('message', onMessage)
      clearInterval(pollClosed)
      setConnecting(false)
    }

    const onMessage = (event) => {
      const data = event.data
      if (!data || data.source !== 'content-factory-oauth' || data.platform !== platform) return
      if (data.language && data.language !== language) return
      cleanup()
      if (data.status === 'success') {
        setPlatformChannelId(data.platform_channel_id || '')
        setVerified(true)
        setExpanded(false)
        onVerified()
      } else {
        setError(data.message || 'TikTok connection failed.')
      }
    }
    window.addEventListener('message', onMessage)

    // The operator may close the popup manually before it ever posts a
    // message (e.g. abandoning TikTok's consent screen) — without this,
    // `connecting` would spin forever.
    const pollClosed = setInterval(() => {
      if (popup && popup.closed) cleanup()
    }, 500)
  }, [channelId, language, platform, onVerified])

  return (
    <div className={`cred-row${verified ? ' cred-row--verified' : ''}`}>
      <div className="cred-row-header" onClick={() => setExpanded(e => !e)}>
        <span className="cred-platform-icon">{platformInfo?.icon}</span>
        <span className="cred-platform-label">{platformInfo?.label}</span>
        <span className="lang-code-pill">{language}</span>
        {verified
          ? <span className="badge badge--success">✓ Verified</span>
          : <span className="badge badge--pending">Pending</span>
        }
        {verified && platformChannelId && (
          <span className="lang-code-pill" title={`Connected account: ${platformChannelId}`}>
            {platformChannelId}
          </span>
        )}
        <span className="cred-chevron">{expanded ? '▲' : '▼'}</span>
      </div>

      {expanded && isOAuthConnect && (
        <div className="cred-row-body">
          <p className="cred-hint">
            TikTok tokens can only be issued through TikTok's own consent screen — click Connect to
            authorize this channel's TikTok account in a popup window.
          </p>
          {verified && platformChannelId && (
            <p className="cred-hint">Currently connected as <strong>{platformChannelId}</strong>.</p>
          )}
          {error && <p className="field-error" style={{ marginTop: 8 }}>{error}</p>}
          <div className="cred-row-footer">
            <button type="button" className="btn-primary" onClick={handleConnect} disabled={connecting || disconnecting}>
              {connecting ? 'Waiting for TikTok…' : verified ? 'Reconnect a different account' : 'Connect TikTok'}
            </button>
            {verified && (
              <button
                type="button"
                className="btn-secondary btn-danger"
                onClick={handleDisconnect}
                disabled={connecting || disconnecting}
              >
                {disconnecting ? 'Disconnecting…' : 'Disconnect'}
              </button>
            )}
          </div>
        </div>
      )}

      {expanded && !isOAuthConnect && (
        <div className="cred-row-body">
          <div className="cred-fields">
            {fields.map(f => (
              <div key={f.key} className="field">
                <label className="field-label">{f.label}</label>
                <input
                  className="field-input"
                  type={f.type}
                  value={values[f.key]}
                  onChange={e => update(f.key, e.target.value)}
                  placeholder={f.placeholder}
                  autoComplete="off"
                />
              </div>
            ))}
          </div>

          {error && <p className="field-error" style={{ marginTop: 8 }}>{error}</p>}

          <div className="cred-row-footer">
            <button
              type="button"
              className="btn-primary"
              onClick={handleVerify}
              disabled={saving || !canVerify || disconnecting}
            >
              {saving ? 'Verifying…' : verified ? 'Re-verify' : 'Save & Verify'}
            </button>
            {!canVerify && (
              <span className="cred-hint">Fill all fields to verify</span>
            )}
            {verified && (
              <button
                type="button"
                className="btn-secondary btn-danger"
                onClick={handleDisconnect}
                disabled={saving || disconnecting}
              >
                {disconnecting ? 'Disconnecting…' : 'Disconnect'}
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
