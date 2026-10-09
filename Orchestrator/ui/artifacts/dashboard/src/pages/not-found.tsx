import { Link } from 'wouter';
import { Button } from '@/components/ui/button';
import { Compass } from 'lucide-react';

export default function NotFound() {
  return (
    <div className="min-h-[100dvh] flex flex-col items-center justify-center bg-background text-foreground px-4">
      <div className="flex flex-col items-center text-center gap-4 max-w-sm">
        <div className="bg-primary/10 p-3 rounded-xl border border-primary/20">
          <Compass className="w-6 h-6 text-primary" />
        </div>
        <p className="font-mono text-4xl font-bold tracking-tight text-foreground">404</p>
        <div className="space-y-1">
          <h1 className="text-lg font-semibold text-foreground">Page not found</h1>
          <p className="text-sm text-muted-foreground">
            The page you are looking for doesn&apos;t exist or has been moved.
          </p>
        </div>
        <Button asChild className="mt-2">
          <Link href="/">Back to dashboard</Link>
        </Button>
      </div>
    </div>
  );
}