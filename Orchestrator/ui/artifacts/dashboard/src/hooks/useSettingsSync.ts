import { useEffect } from 'react';
import { useGetOrchestratorSettings } from '@workspace/api-client-react';
import { useSettings } from '@/context/SettingsContext';

/**
 * Keeps the client-side session/deployment-age limit (used for urgency
 * countdowns across the dashboard) in sync with the server-persisted
 * `general.max_deployment_age_hours` orchestrator setting — the value at which
 * the backend auto-expires a deployment.
 *
 * This lives at the dashboard shell level rather than inside SettingsTab so it
 * runs on first load regardless of which tab is active — SettingsTab is
 * code-split and may never mount.
 */
export function useSettingsSync() {
  const { data } = useGetOrchestratorSettings();
  const { setSessionLimitHours } = useSettings();

  useEffect(() => {
    const hours = Number((data as { general?: { max_deployment_age_hours?: unknown } })?.general?.max_deployment_age_hours);
    if (Number.isFinite(hours) && hours > 0) {
      setSessionLimitHours(hours);
    }
  }, [data, setSessionLimitHours]);
}