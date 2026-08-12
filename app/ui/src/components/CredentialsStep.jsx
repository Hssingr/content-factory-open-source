import { useState, useEffect } from 'react'
import { api } from '../api/agent1'
import CredentialRow from './tab2/CredentialRow'
import StepShell from './StepShell'

export default function CredentialsStep({ channelId, languages, platforms, onBack, onNext }) {
  // Tracked as a Set of "platform-language" keys, not a raw counter — a
  // re-verify of an already-verified row must not inflate the count past
  // the true number of distinct verified rows (see
  // code_report/agent1_frontend_backend_audit_2026_07_30.md, finding 4a).
  const [verifiedKeys, setVerifiedKeys] = useState(new Set())
  const [initialVerifiedMap, setInitialVerifiedMap] = useState({})
  // platform_channel_id per key (e.g. the connected TikTok @handle) — shown
  // in CredentialRow so the operator can see which account is actually
  // connected instead of just a "✓ Verified" badge with no identity.
  const [initialChannelIdMap, setInitialChannelIdMap] = useState({})
  const [loadingState, setLoadingState] = useState(true)

  const rows = platforms.flatMap(p => languages.map(l => ({ platform: p, language: l })))

  useEffect(() => {
    if (!channelId) { setLoadingState(false); return }
    api.getChannel(channelId)
      .then(ch => {
        const verifiedMap = {}
        const channelIdMap = {}
        const keys = new Set()
        ch.platforms.forEach(p => {
          const key = `${p.platform}-${p.language}`
          if (p.verified) { verifiedMap[key] = true; keys.add(key) }
          if (p.platform_channel_id) channelIdMap[key] = p.platform_channel_id
        })
        setInitialVerifiedMap(verifiedMap)
        setInitialChannelIdMap(channelIdMap)
        setVerifiedKeys(keys)
      })
      .catch(console.error)
      .finally(() => setLoadingState(false))
  }, [channelId])

  const markVerified = (platform, language) =>
    setVerifiedKeys(prev => new Set(prev).add(`${platform}-${language}`))

  const markDisconnected = (platform, language) =>
    setVerifiedKeys(prev => {
      const next = new Set(prev)
      next.delete(`${platform}-${language}`)
      return next
    })

  const allVerified = rows.length > 0 && verifiedKeys.size >= rows.length

  if (rows.length === 0) {
    return (
      <StepShell
        eyebrow="Step 8 — Platform Credentials"
        title="No platforms selected"
        subtitle="Go back to Target platforms and select at least one platform before connecting credentials."
        onBack={onBack}
      />
    )
  }

  return (
    <StepShell
      eyebrow="Step 8 — Platform Credentials"
      title="Securely connect target platforms"
      subtitle="Save and verify credentials for every platform × language combination. Credentials are Fernet-encrypted before they ever reach the database."
      onBack={onBack}
      onNext={onNext}
      nextLabel="Continue to Activation →"
      nextDisabled={!allVerified}
    >
      {!loadingState && (
        <div className="cred-grid">
          {rows.map(({ platform, language }) => (
            <CredentialRow
              key={`${platform}-${language}`}
              channelId={channelId}
              platform={platform}
              language={language}
              initialVerified={initialVerifiedMap[`${platform}-${language}`] ?? false}
              initialPlatformChannelId={initialChannelIdMap[`${platform}-${language}`] ?? ''}
              onVerified={() => markVerified(platform, language)}
              onDisconnected={() => markDisconnected(platform, language)}
            />
          ))}
        </div>
      )}
      {!allVerified && (
        <p className="cred-hint">All platforms must be verified to continue ({verifiedKeys.size} / {rows.length} verified).</p>
      )}
    </StepShell>
  )
}
