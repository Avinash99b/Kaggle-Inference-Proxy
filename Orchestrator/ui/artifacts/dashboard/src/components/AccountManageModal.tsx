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
import { Eye, EyeOff, KeyRound, User, Lock, Loader2, AlertCircle } from 'lucide-react';

export interface AccountManageModalProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  accountToEdit?: {
    account_id: string;
    username?: string;
    kaggle_username?: string;
    password_configured?: boolean;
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

  const [username, setUsername] = useState('');
  const [kaggleUsername, setKaggleUsername] = useState('');
  const [password, setPassword] = useState('');
  const [kaggleApiToken, setKaggleApiToken] = useState('');
  const [enabled, setEnabled] = useState(true);

  const [showPassword, setShowPassword] = useState(false);
  const [showToken, setShowToken] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const createAccountMutation = useCreateOrchestratorSettingsAccount();
  const updateAccountMutation = useUpdateOrchestratorSettingsAccount();

  const isSaving =
    createAccountMutation.isPending || updateAccountMutation.isPending;

  useEffect(() => {
    if (accountToEdit) {
      setUsername(accountToEdit.username || '');
      setKaggleUsername(accountToEdit.kaggle_username || accountToEdit.account_id || '');
      setPassword('');
      setKaggleApiToken('');
      setEnabled(accountToEdit.enabled ?? true);
      setErrorMessage(null);
      setShowPassword(false);
      setShowToken(false);
    } else {
      setUsername('');
      setKaggleUsername('');
      setPassword('');
      setKaggleApiToken('');
      setEnabled(true);
      setErrorMessage(null);
      setShowPassword(false);
      setShowToken(false);
    }
  }, [accountToEdit, open]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMessage(null);

    if (!username.trim()) {
      setErrorMessage('Login username is required.');
      return;
    }

    if (!isEditing && !kaggleUsername.trim()) {
      setErrorMessage('Kaggle username is required.');
      return;
    }

    try {
      if (isEditing && accountToEdit) {
        const body: Record<string, any> = {
          username: username.trim(),
          kaggle_username: (kaggleUsername.trim() || accountToEdit.account_id),
          enabled,
        };
        // Only submit new credentials if entered
        if (password) {
          body.password = password;
        }
        if (kaggleApiToken) {
          body.kaggle_api_token = kaggleApiToken.trim();
        }

        await updateAccountMutation.mutateAsync({
          accountId: accountToEdit.account_id,
          data: body,
        });

        toast({
          title: 'Account Updated',
          description: `Account '${accountToEdit.account_id}' updated successfully.`,
        });
      } else {
        const targetKaggleUser = (kaggleUsername.trim() || username.trim());
        await createAccountMutation.mutateAsync({
          data: {
            username: username.trim(),
            account_id: targetKaggleUser,
            kaggle_username: targetKaggleUser,
            password: password,
            kaggle_api_token: kaggleApiToken.trim(),
            enabled,
          },
        });

        toast({
          title: 'Account Added',
          description: `Account '${targetKaggleUser}' created and persisted to Redis.`,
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
      <DialogContent className="sm:max-w-[480px] bg-card border-border">
        <form onSubmit={handleSubmit}>
          <DialogHeader>
            <DialogTitle className="text-base font-semibold flex items-center gap-2 text-foreground">
              <User className="w-4 h-4 text-primary" />
              {isEditing ? `Edit Account: ${accountToEdit?.account_id}` : 'Add Kaggle Account'}
            </DialogTitle>
            <DialogDescription className="text-xs text-muted-foreground">
              {isEditing
                ? 'Update credentials or activation status. Secrets are masked and stored safely in Redis.'
                : 'Configure a new Kaggle account for headless GPU orchestration and quota management.'}
            </DialogDescription>
          </DialogHeader>

          {errorMessage && (
            <div className="mt-4 p-3 rounded-md bg-destructive/10 border border-destructive/20 text-destructive text-xs flex items-start gap-2">
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{errorMessage}</span>
            </div>
          )}

          <div className="space-y-4 py-4">
            {/* Username / Email */}
            <div className="space-y-1.5">
              <Label className="text-xs font-medium text-foreground">
                Login Username / Email <span className="text-destructive">*</span>
              </Label>
              <div className="relative">
                <Input
                  type="text"
                  placeholder="e.g. user@example.com"
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                  className="bg-background text-sm font-mono"
                  required
                  data-testid="input-account-username"
                />
              </div>
              <p className="text-[11px] text-muted-foreground">
                The login email or account username used on kaggle.com.
              </p>
            </div>

            {/* Kaggle Username */}
            <div className="space-y-1.5">
              <Label className="text-xs font-medium text-foreground">
                Kaggle Username (Account ID) <span className="text-destructive">*</span>
              </Label>
              <Input
                type="text"
                placeholder="e.g. kaggleuser1"
                value={kaggleUsername}
                onChange={(e) => setKaggleUsername(e.target.value)}
                disabled={isEditing}
                className="bg-background text-sm font-mono"
                required
                data-testid="input-account-kaggle-username"
              />
              <p className="text-[11px] text-muted-foreground">
                Your Kaggle profile username (used for API push and notebook URLs).
              </p>
            </div>

            {/* Password */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between">
                <Label className="text-xs font-medium text-foreground">
                  Login Password
                </Label>
                {isEditing && accountToEdit?.password_configured && (
                  <span className="text-[11px] text-green-400 font-mono">
                    Password configured ✓
                  </span>
                )}
              </div>
              <div className="relative">
                <Input
                  type={showPassword ? 'text' : 'password'}
                  placeholder={
                    isEditing && accountToEdit?.password_configured
                      ? '•••••••• (Leave blank to keep unchanged)'
                      : 'Enter account password'
                  }
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  className="bg-background text-sm font-mono pr-9"
                  data-testid="input-account-password"
                />
                <button
                  type="button"
                  onClick={() => setShowPassword(!showPassword)}
                  className="absolute right-2.5 top-1/2 -translate-y-1/2 text-muted-foreground hover:text-foreground"
                  tabIndex={-1}
                >
                  {showPassword ? (
                    <EyeOff className="w-3.5 h-3.5" />
                  ) : (
                    <Eye className="w-3.5 h-3.5" />
                  )}
                </button>
              </div>
              <p className="text-[11px] text-muted-foreground">
                Used for automated headless Playwright login & quota synchronization.
              </p>
            </div>

            {/* Kaggle API Token */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between">
                <Label className="text-xs font-medium text-foreground">
                  Kaggle API Token (KGAT)
                </Label>
                {isEditing && accountToEdit?.kaggle_token_configured && (
                  <span className="text-[11px] text-green-400 font-mono">
                    Token configured ✓
                  </span>
                )}
              </div>
              <div className="relative">
                <Input
                  type={showToken ? 'text' : 'password'}
                  placeholder={
                    isEditing && accountToEdit?.kaggle_token_configured
                      ? `${accountToEdit.masked_kaggle_api_token || '••••••••'} (Leave blank to keep unchanged)`
                      : 'KGAT_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx'
                  }
                  value={kaggleApiToken}
                  onChange={(e) => setKaggleApiToken(e.target.value)}
                  className="bg-background text-sm font-mono pr-9"
                  data-testid="input-account-token"
                />
                <button
                  type="button"
                  onClick={() => setShowToken(!showToken)}
                  className="absolute right-2.5 top-1/2 -translate-y-1/2 text-muted-foreground hover:text-foreground"
                  tabIndex={-1}
                >
                  {showToken ? (
                    <EyeOff className="w-3.5 h-3.5" />
                  ) : (
                    <Eye className="w-3.5 h-3.5" />
                  )}
                </button>
              </div>
              <p className="text-[11px] text-muted-foreground">
                Required for kernel push & pull. Generated in Kaggle Account Settings.
              </p>
            </div>

            {/* Enabled Switch */}
            <div className="flex items-center justify-between pt-2 border-t border-border/50">
              <div className="space-y-0.5">
                <Label className="text-xs font-medium text-foreground">Account Active</Label>
                <p className="text-[11px] text-muted-foreground">
                  Enable or disable this account for deployment scheduling.
                </p>
              </div>
              <Switch
                checked={enabled}
                onCheckedChange={setEnabled}
                data-testid="switch-account-enabled"
              />
            </div>
          </div>

          <DialogFooter className="gap-2 sm:gap-0">
            <Button
              type="button"
              variant="ghost"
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
              {isSaving && <Loader2 className="w-3.5 h-3.5 animate-spin mr-1.5" />}
              {isEditing ? 'Save Changes' : 'Add Account'}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
