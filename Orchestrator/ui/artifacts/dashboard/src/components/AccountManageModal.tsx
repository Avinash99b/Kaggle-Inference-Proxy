import { useState, useEffect } from 'react';
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
  DialogFooter,
} from '@/components/ui/dialog';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Switch } from '@/components/ui/switch';
import { useToast } from '@/hooks/use-toast';
import {
  useCreateOrchestratorSettingsAccount,
  useUpdateOrchestratorSettingsAccount,
} from '@workspace/api-client-react';
import { useQueryInvalidation } from '@/hooks/useQueryInvalidation';
import { Eye, EyeOff, User, Loader2, AlertCircle } from 'lucide-react';

export interface AccountManageModalProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  accountToEdit?: {
    account_id: string;
    username?: string;
    kaggle_username?: string;
    kaggle_token_configured?: boolean;
    masked_kaggle_api_token?: string;
    enabled?: boolean;
  } | null;
}

export function AccountManageModal({
  open,
  onOpenChange,
  accountToEdit,
}: AccountManageModalProps) {
  const isEditing = Boolean(accountToEdit);
  const { toast } = useToast();
  const { invalidateAccounts } = useQueryInvalidation();

  const [kaggleUsername, setKaggleUsername] = useState('');
  const [kaggleApiToken, setKaggleApiToken] = useState('');
  const [enabled, setEnabled] = useState(true);

  const [showToken, setShowToken] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const createAccountMutation = useCreateOrchestratorSettingsAccount();
  const updateAccountMutation = useUpdateOrchestratorSettingsAccount();

  const isSaving =
    createAccountMutation.isPending || updateAccountMutation.isPending;

  useEffect(() => {
    if (accountToEdit) {
      setKaggleUsername(accountToEdit.kaggle_username || accountToEdit.account_id || '');
      setKaggleApiToken('');
      setEnabled(accountToEdit.enabled ?? true);
      setErrorMessage(null);
      setShowToken(false);
    } else {
      setKaggleUsername('');
      setKaggleApiToken('');
      setEnabled(true);
      setErrorMessage(null);
      setShowToken(false);
    }
  }, [accountToEdit, open]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMessage(null);

    const userClean = kaggleUsername.trim();
    if (!userClean) {
      setErrorMessage('Kaggle username is required.');
      return;
    }

    if (!isEditing && !kaggleApiToken.trim()) {
      setErrorMessage('Kaggle API token is required.');
      return;
    }

    try {
      if (isEditing && accountToEdit) {
        const body: Record<string, any> = {
          username: userClean,
          enabled,
        };
        if (kaggleApiToken.trim()) {
          body.kaggle_api_token = kaggleApiToken.trim();
        }

        await updateAccountMutation.mutateAsync({
          accountId: accountToEdit.username || accountToEdit.account_id || '',
          data: body,
        });

        toast({
          title: 'Account Updated',
          description: `Account '${userClean}' updated successfully.`,
        });
      } else {
        await createAccountMutation.mutateAsync({
          data: {
            username: userClean,
            kaggle_api_token: kaggleApiToken.trim(),
            enabled,
          },
        });

        toast({
          title: 'Account Added',
          description: `Account '${userClean}' created and persisted to Redis.`,
        });
      }

      invalidateAccounts();
      onOpenChange(false);
    } catch (err: any) {
      console.error('Account save error:', err);
      const detail =
        err?.response?.data?.detail ||
        err?.message ||
        'Failed to save account credentials.';
      setErrorMessage(detail);
    }
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-[440px] bg-card border-border">
        <form onSubmit={handleSubmit}>
          <DialogHeader>
            <DialogTitle className="text-base font-semibold flex items-center gap-2 text-foreground">
              <User className="w-4 h-4 text-primary" />
              {isEditing ? `Edit Account: ${accountToEdit?.account_id}` : 'Add Kaggle Account'}
            </DialogTitle>
            <DialogDescription className="text-xs text-muted-foreground">
              {isEditing
                ? 'Update API token or activation status. Tokens are stored safely in Redis.'
                : 'Configure a new Kaggle account with your username and API token.'}
            </DialogDescription>
          </DialogHeader>

          {errorMessage && (
            <div
              role="alert"
              className="mt-4 p-3 rounded-md bg-destructive/10 border border-destructive-border/50 text-destructive-text text-xs flex items-start gap-2"
            >
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{errorMessage}</span>
            </div>
          )}

          <div className="space-y-4 py-4">
            {/* Kaggle Username */}
            <div className="space-y-1.5">
              <Label htmlFor="account-username" className="text-xs font-medium text-foreground">
                Kaggle Username <span className="text-destructive-text">*</span>
              </Label>
              <Input
                id="account-username"
                type="text"
                placeholder="e.g. your-kaggle-username"
                value={kaggleUsername}
                onChange={(e) => setKaggleUsername(e.target.value)}
                disabled={isEditing}
                className="bg-background text-sm font-mono"
                required
                data-testid="input-account-kaggle-username"
              />
              <p className="text-[11px] text-muted-foreground">
                Your Kaggle profile username (account ID).
              </p>
            </div>

            {/* Kaggle API Token */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between">
                <Label htmlFor="account-token" className="text-xs font-medium text-foreground">
                  Kaggle API Token {!isEditing && <span className="text-destructive-text">*</span>}
                </Label>
                {isEditing && accountToEdit?.kaggle_token_configured && (
                  <span className="text-[11px] text-green-400 font-mono">
                    Token configured ✓
                  </span>
                )}
              </div>
              <div className="relative">
                <Input
                  id="account-token"
                  type={showToken ? 'text' : 'password'}
                  placeholder={
                    isEditing && accountToEdit?.kaggle_token_configured
                      ? '•••••••• (Leave blank to keep unchanged)'
                      : 'KGAT_...'
                  }
                  value={kaggleApiToken}
                  onChange={(e) => setKaggleApiToken(e.target.value)}
                  className="bg-background text-sm font-mono pr-9"
                  required={!isEditing}
                  data-testid="input-account-token"
                />
                <button
                  type="button"
                  onClick={() => setShowToken(!showToken)}
                  className="absolute right-2.5 top-1/2 -translate-y-1/2 text-muted-foreground hover:text-foreground"
                  aria-label={showToken ? 'Hide API token' : 'Show API token'}
                  aria-pressed={showToken}
                >
                  {showToken ? (
                    <EyeOff className="w-3.5 h-3.5" />
                  ) : (
                    <Eye className="w-3.5 h-3.5" />
                  )}
                </button>
              </div>
              <p className="text-[11px] text-muted-foreground">
                Generate at <span className="text-primary font-mono">kaggle.com/settings</span> &rarr; "Create New Token".
              </p>
            </div>

            {/* Enabled Switch */}
            <div className="flex items-center justify-between pt-2 border-t border-border/50">
              <div className="space-y-0.5">
                <Label htmlFor="account-enabled" className="text-xs font-medium text-foreground">
                  Enable for Deployment
                </Label>
                <p className="text-[11px] text-muted-foreground">
                  Disabled accounts will be ignored by the scheduler and pool scaling.
                </p>
              </div>
              <Switch
                id="account-enabled"
                checked={enabled}
                onCheckedChange={setEnabled}
                data-testid="switch-account-enabled"
              />
            </div>
          </div>

          <DialogFooter className="gap-2 sm:gap-0">
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={() => onOpenChange(false)}
              disabled={isSaving}
            >
              Cancel
            </Button>
            <Button
              type="submit"
              size="sm"
              disabled={isSaving}
              data-testid="button-save-account"
            >
              {isSaving && <Loader2 className="w-3.5 h-3.5 mr-1.5 animate-spin" />}
              {isEditing ? 'Save Changes' : 'Add Account'}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
