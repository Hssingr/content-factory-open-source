// Credential field definitions per platform.
// When real verification is implemented, these map directly to the
// credentials dict stored encrypted in channel_platforms.credentials_encrypted.
//
// TikTok has no entry here — TikTok tokens can only come from a live OAuth
// consent redirect (there is no dashboard-generated permanent token like
// Meta's System User token), so CredentialRow.jsx renders a "Connect
// TikTok" button for it instead of reading a field list from this table.
// See code_report/agent7_publisher_and_credential_verification_roadmap.md §7.7.
export const CREDENTIAL_FIELDS = {
  youtube: [
    { key: 'client_id',     label: 'Client ID',      type: 'text',     placeholder: 'Google Cloud Console client ID' },
    { key: 'client_secret', label: 'Client Secret',  type: 'password', placeholder: '' },
    { key: 'access_token',  label: 'Access Token',   type: 'password', placeholder: '' },
    { key: 'refresh_token', label: 'Refresh Token',  type: 'password', placeholder: '' },
  ],
  instagram: [
    { key: 'access_token',                  label: 'Access Token',          type: 'password', placeholder: 'Long-lived page access token' },
    { key: 'instagram_business_account_id', label: 'Instagram Business ID', type: 'text',     placeholder: '' },
  ],
  facebook: [
    { key: 'access_token', label: 'Page Access Token', type: 'password', placeholder: '' },
    { key: 'page_id',      label: 'Page ID',           type: 'text',     placeholder: '' },
  ],
}
