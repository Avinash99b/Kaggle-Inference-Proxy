import { useQueryClient } from '@tanstack/react-query';
import {
  getListAccountsQueryKey,
  getListDeploymentsQueryKey,
  getListOrchestratorSettingsAccountsQueryKey,
  getGetOrchestratorSettingsQueryKey,
  getGetProxySettingsQueryKey,
} from '@workspace/api-client-react';

export function useQueryInvalidation() {
  const queryClient = useQueryClient();

  const invalidateAccounts = () => {
    queryClient.invalidateQueries({ queryKey: getListAccountsQueryKey() });
    queryClient.invalidateQueries({ queryKey: getListOrchestratorSettingsAccountsQueryKey() });
  };

  const invalidateDeployments = () => {
    queryClient.invalidateQueries({ queryKey: getListDeploymentsQueryKey() });
  };

  const invalidateSettings = () => {
    queryClient.invalidateQueries({ queryKey: getGetOrchestratorSettingsQueryKey() });
    queryClient.invalidateQueries({ queryKey: getGetProxySettingsQueryKey() });
  };

  const invalidateAll = () => {
    invalidateAccounts();
    invalidateDeployments();
    invalidateSettings();
  };

  return {
    invalidateAccounts,
    invalidateDeployments,
    invalidateSettings,
    invalidateAll,
  };
}
