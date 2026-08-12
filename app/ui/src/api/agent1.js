const BASE = '/api/agent1'

function authHeaders() {
  return {
    'Content-Type': 'application/json',
    // TODO: add Authorization: Bearer <token> once real auth is implemented
  }
}

async function req(method, path, body) {
  const res = await fetch(`${BASE}${path}`, {
    method,
    headers: authHeaders(),
    ...(body !== undefined ? { body: JSON.stringify(body) } : {}),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }))
    throw new Error(err.detail ?? res.statusText)
  }
  if (res.status === 204) return null
  return res.json()
}

// Multipart upload — no Content-Type header (the browser sets the
// multipart boundary itself); shared by every image-upload endpoint.
async function uploadFile(path, file) {
  const formData = new FormData()
  formData.append('file', file)
  const res = await fetch(`${BASE}${path}`, { method: 'POST', body: formData })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }))
    throw new Error(err.detail ?? res.statusText)
  }
  return res.json()
}

export const api = {
  // Users
  getMe:               ()           => req('GET',    '/users/me'),

  // Channels
  createChannel:       (body)       => req('POST',   '/channels', body),
  listChannels:        ()           => req('GET',    '/channels'),
  getChannel:          (id)         => req('GET',    `/channels/${id}`),
  updateChannel:       (id, body)   => req('PUT',    `/channels/${id}`, body),
  deleteChannel:       (id)         => req('DELETE', `/channels/${id}`),
  upsertConfig:        (id, body)   => req('PUT',    `/channels/${id}/config`, body),
  replaceLanguages:    (id, body)   => req('PUT',    `/channels/${id}/languages`, body),
  replaceVoices:       (id, body)   => req('PUT',    `/channels/${id}/voices`, body),
  replaceSources:      (id, body)   => req('PUT',    `/channels/${id}/sources`, body),
  upsertTimings:       (id, body)   => req('PUT',    `/channels/${id}/timings`, body),
  saveCredentials:     (id, body)   => req('POST',   `/channels/${id}/credentials`, body),
  verifyCredential:    (id, body)   => req('POST',   `/channels/${id}/verify`, body),
  disconnectCredential: (id, body)  => req('POST',   `/channels/${id}/credentials/disconnect`, body),
  getReadiness:        (id)         => req('GET',    `/channels/${id}/readiness`),
  activateChannel:     (id)         => req('POST',   `/channels/${id}/activate`),
  deactivateChannel:   (id)         => req('POST',   `/channels/${id}/deactivate`),
  suggestTiming:       (id)         => req('POST',   `/channels/${id}/suggest-timing`),

  // Channel logo + derived watermark (CLAUDE.md §8.9) — optional, set during
  // the Logo wizard step. Upload accepts immediately; generate produces a
  // candidate the operator must explicitly accept (or regenerate). The
  // watermark itself can then be further customized independently of the
  // logo: replaced with a direct upload, reset back to the derived one, or
  // have its render-time transparency adjusted.
  generateChannelLogo: (id)         => req('POST',   `/channels/${id}/logo/generate`),
  acceptChannelLogo:   (id)         => req('POST',   `/channels/${id}/logo/accept`),
  deleteChannelLogo:   (id)         => req('DELETE', `/channels/${id}/logo`),
  uploadChannelLogo:      (id, file) => uploadFile(`/channels/${id}/logo/upload`, file),
  uploadChannelWatermark: (id, file) => uploadFile(`/channels/${id}/logo/watermark/upload`, file),
  resetChannelWatermark:  (id)       => req('POST', `/channels/${id}/logo/watermark/reset`),
  setChannelWatermarkOpacity: (id, opacity) =>
    req('PUT', `/channels/${id}/logo/watermark-opacity`, { opacity }),
  // Plain URL builder (not a fetch helper) — used directly as an <img src>.
  // variant: "original" | "watermark" | "candidate".
  channelLogoUrl: (id, variant) => `${BASE}/channels/${id}/logo/${variant}`,

  // TikTok OAuth "Connect" — plain URL builder (not a fetch helper), opened
  // in a popup window by CredentialRow.jsx. The backend redirects the popup
  // to TikTok's consent screen; the callback posts the result back via
  // window.postMessage and closes the popup itself, so nothing here needs
  // to await a response.
  tiktokConnectUrl: (id, language) =>
    `${BASE}/channels/${id}/tiktok/connect?language=${encodeURIComponent(language)}`,

  // Voices — browse ElevenLabs' real voice catalog (paginated, filtered the
  // same way ElevenLabs' own Voice Library lets an operator browse it).
  getVoices: (params) => {
    const query = new URLSearchParams(
      Object.fromEntries(Object.entries(params).filter(([, v]) => v !== undefined && v !== null && v !== ''))
    )
    return req('GET', `/voices?${query.toString()}`)
  },

  // AI suggestions
  suggest:             (field, ctx) => req('POST',   '/suggest', { field, context: ctx }),
  researchIdeas:       (body)       => req('POST',   '/research-ideas', body),
}
