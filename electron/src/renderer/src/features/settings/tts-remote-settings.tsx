import { CheckCircle2Icon, InfoIcon, LoaderCircleIcon, PlugIcon, Volume2Icon } from 'lucide-react';
import { useEffect, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useTranslation } from 'react-i18next';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { apiJson, describeError } from '@/lib/api/client';
import { queryKeys } from '@/lib/query';
import { SettingsActionError } from './settings-action-error';
import { SettingsRow, SettingsSection } from './settings-layout';

interface RemotePreset {
  id: string;
  label: string;
  protocol: string;
  base_url: string;
  model: string;
  voice: string;
  docs: string;
  note: string;
}

interface RemoteTtsConfig {
  provider: string;
  base_url: string;
  model: string;
  voice: string;
  has_key: boolean;
  protocol: string;
  supports_cloning: boolean;
  supports_voice_design: boolean;
}

interface RemoteTtsTestResult {
  ok: boolean;
  status: string;
  latency_ms?: number;
  http_status?: number;
  model_found?: boolean;
  detail?: string;
}

const EMPTY_CONFIG: RemoteTtsConfig = {
  provider: 'custom',
  base_url: '',
  model: '',
  voice: '',
  has_key: false,
  protocol: 'openai',
  supports_cloning: false,
  supports_voice_design: false,
};

/**
 * Settings → Remote TTS.
 *
 * The engine speaks through a provider the user names (base URL, key, model)
 * instead of a local model, so this panel is the only way to configure it. It
 * says plainly what the remote route cannot do (no reference-clip cloning, no
 * voice design) rather than letting a render fail later.
 */
export function TtsRemoteSettings() {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const config = useQuery({
    queryKey: ['tts-remote'],
    queryFn: ({ signal }) => apiJson<RemoteTtsConfig>('/api/settings/tts-remote', { signal }),
  });
  const presets = useQuery({
    queryKey: ['tts-remote-presets'],
    queryFn: ({ signal }) =>
      apiJson<{ presets: RemotePreset[] }>('/api/settings/tts-remote/presets', { signal }),
    staleTime: Infinity,
  });

  const [server, setServer] = useState(EMPTY_CONFIG);
  const [provider, setProvider] = useState('custom');
  const [baseUrl, setBaseUrl] = useState('');
  const [model, setModel] = useState('');
  const [voice, setVoice] = useState('');
  const [apiKey, setApiKey] = useState('');
  const [saving, setSaving] = useState(false);
  const [testing, setTesting] = useState(false);
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState('');
  const [testResult, setTestResult] = useState<RemoteTtsTestResult | null>(null);

  useEffect(() => {
    if (!config.data) return;
    setServer(config.data);
    setProvider(config.data.provider || 'custom');
    setBaseUrl(config.data.base_url || '');
    setModel(config.data.model || '');
    setVoice(config.data.voice || '');
    setApiKey('');
  }, [config.data]);

  const edit = (setter: (value: string) => void, value: string) => {
    setter(value);
    setSaved(false);
    setTestResult(null);
  };

  const dirty =
    provider !== server.provider ||
    baseUrl !== server.base_url ||
    model !== server.model ||
    voice !== server.voice ||
    apiKey !== '';

  const preset = presets.data?.presets.find((entry) => entry.id === provider);

  const pickProvider = (id: string) => {
    setProvider(id);
    setSaved(false);
    setTestResult(null);
    const next = presets.data?.presets.find((entry) => entry.id === id);
    // Fill the starting point for the chosen provider; anything the user typed
    // stays editable afterwards.
    if (next) {
      if (next.base_url) setBaseUrl(next.base_url);
      if (next.model) setModel(next.model);
      if (next.voice) setVoice(next.voice);
    }
  };

  const save = async () => {
    if (saving) return false;
    setSaving(true);
    setError('');
    try {
      const next = await apiJson<RemoteTtsConfig>('/api/settings/tts-remote', {
        method: 'PUT',
        body: JSON.stringify({
          provider,
          base_url: baseUrl,
          model,
          voice,
          ...(apiKey ? { api_key: apiKey } : {}),
        }),
      });
      setServer(next);
      setBaseUrl(next.base_url || '');
      setModel(next.model || '');
      setVoice(next.voice || '');
      setApiKey('');
      setSaved(true);
      queryClient.setQueryData(['tts-remote'], next);
      await queryClient.invalidateQueries({ queryKey: queryKeys.engines });
      return true;
    } catch (reason) {
      setError(describeError(reason));
      return false;
    } finally {
      setSaving(false);
    }
  };

  const testConnection = async () => {
    if (testing || saving) return;
    setTesting(true);
    setError('');
    setTestResult(null);
    try {
      if (dirty && !(await save())) return;
      setTestResult(
        await apiJson<RemoteTtsTestResult>('/api/settings/tts-remote/test', { method: 'POST' }),
      );
    } catch (reason) {
      setError(describeError(reason));
    } finally {
      setTesting(false);
    }
  };

  const testMessage = (result: RemoteTtsTestResult) => {
    const ms = Math.round(result.latency_ms || 0);
    if (result.ok && result.model_found === false)
      return t('settings.asr_compat_model_missing', { model: server.model, ms });
    if (result.ok) return t('settings.llmp_test_ok', { model: server.model, ms });
    if (result.status === 'auth_failed') return t('settings.llmp_err_auth');
    if (result.status === 'not_configured') return t('settings.llmp_err_config');
    if (result.status === 'unreachable' || result.status === 'timeout')
      return t('settings.llmp_err_network');
    if (result.http_status === 404) return t('settings.llmp_err_not_found');
    return result.detail || t('settings.llmp_err_error');
  };

  return (
    <SettingsSection collapsible icon={Volume2Icon} title={t('settings.tts_remote_title')}>
      <SettingsRow
        id="tts-remote-overview"
        title={t('settings.tts_remote_desc')}
        description={t('settings.tts_remote_url_hint')}
      >
        {config.isPending && (
          <LoaderCircleIcon className="size-4 animate-spin text-muted-foreground" />
        )}
      </SettingsRow>

      {(config.isError || error) && (
        <div className="p-4">
          <SettingsActionError
            title={t('modelSettings.failed')}
            detail={error || describeError(config.error)}
            onDismiss={error ? () => setError('') : undefined}
          />
        </div>
      )}

      <SettingsRow
        id="tts-remote-provider"
        title={t('settings.tts_remote_provider')}
        description={preset?.note}
      >
        <select
          aria-label={t('settings.tts_remote_provider')}
          className="w-full rounded-md border border-input bg-background px-3 py-2 text-sm @2xl:w-72"
          value={provider}
          disabled={config.isPending || saving || testing}
          onChange={(event) => pickProvider(event.target.value)}
        >
          {(presets.data?.presets || []).map((entry) => (
            <option key={entry.id} value={entry.id}>
              {entry.label}
            </option>
          ))}
        </select>
      </SettingsRow>

      <SettingsRow id="tts-remote-url" title={t('settings.llmp_base_url')}>
        <Input
          aria-label={t('settings.llmp_base_url')}
          value={baseUrl}
          className="w-full font-mono @2xl:w-96"
          placeholder="https://api.openai.com/v1"
          disabled={config.isPending || saving || testing}
          onChange={(event) => edit(setBaseUrl, event.target.value)}
        />
      </SettingsRow>

      <SettingsRow id="tts-remote-model" title={t('settings.llmp_model')}>
        <Input
          aria-label={t('settings.llmp_model')}
          value={model}
          className="w-full font-mono @2xl:w-96"
          placeholder="gpt-4o-mini-tts"
          disabled={config.isPending || saving || testing}
          onChange={(event) => edit(setModel, event.target.value)}
        />
      </SettingsRow>

      <SettingsRow
        id="tts-remote-voice"
        title={t('settings.tts_remote_voice')}
        description={t('settings.tts_remote_voice_hint')}
      >
        <Input
          aria-label={t('settings.tts_remote_voice')}
          value={voice}
          className="w-full font-mono @2xl:w-72"
          placeholder="alloy"
          disabled={config.isPending || saving || testing}
          onChange={(event) => edit(setVoice, event.target.value)}
        />
      </SettingsRow>

      <SettingsRow
        id="tts-remote-key"
        title={t('settings.llmp_api_key')}
        description={server.has_key ? t('settings.llmp_key_stored') : t('settings.llmp_key_paste')}
      >
        <Input
          aria-label={t('settings.llmp_api_key')}
          type="password"
          value={apiKey}
          className="w-full font-mono @2xl:w-72"
          placeholder={server.has_key ? '••••••••' : t('settings.llmp_key_paste')}
          autoComplete="off"
          disabled={config.isPending || saving || testing}
          onChange={(event) => edit(setApiKey, event.target.value)}
        />
        <Button disabled={!dirty || saving || testing} onClick={() => void save()}>
          {saving && <LoaderCircleIcon className="animate-spin" />}
          {saving ? t('common.saving') : t('common.save')}
        </Button>
        {saved && !dirty && (
          <span role="status" className="inline-flex items-center gap-1 text-xs text-emerald-500">
            <CheckCircle2Icon className="size-3.5" />
            {t('settings.tts_remote_saved')}
          </span>
        )}
      </SettingsRow>

      <SettingsRow
        id="tts-remote-caps"
        title={t('settings.tts_remote_caps_title')}
        description={t('settings.tts_remote_caps_desc')}
      >
        <span className="inline-flex items-center gap-1 text-xs text-muted-foreground">
          <InfoIcon className="size-3.5" />
          {t('settings.tts_remote_caps_hint')}
        </span>
      </SettingsRow>

      <SettingsRow
        id="tts-remote-test"
        title={t('settings.llmp_test')}
        descriptionOnDemand
        description={t('settings.tts_remote_test_hint')}
      >
        <Button
          variant="outline"
          disabled={testing || saving || !baseUrl.trim()}
          onClick={() => void testConnection()}
        >
          {testing ? <LoaderCircleIcon className="animate-spin" /> : <PlugIcon />}
          {testing ? t('common.loading') : t('settings.llmp_test')}
        </Button>
        {testResult && (
          <span
            role="status"
            title={testResult.detail}
            className={testResult.ok ? 'text-xs text-emerald-500' : 'text-xs text-destructive'}
          >
            {testMessage(testResult)}
          </span>
        )}
      </SettingsRow>
    </SettingsSection>
  );
}
