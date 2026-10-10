import { useQueryClient } from '@tanstack/react-query';
import type { Query } from '@tanstack/react-query';
import {
  getListAccountsQueryKey,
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
    // Invalidates both the parameterized (paginated) list queries and every
    // cached single-deployment detail query under `/api/deployments...`.
    queryClient.invalidateQueries({
      predicate: (query: Query) => {
        const first = query.queryKey[0];
        return typeof first === 'string' && first.startsWith('/api/deployments');
      },
    });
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
