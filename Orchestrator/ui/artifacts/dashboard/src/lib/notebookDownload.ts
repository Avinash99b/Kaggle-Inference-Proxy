import { customFetch } from '@workspace/api-client-react';
import type { Deployment } from '@workspace/api-client-react';

/**
 * Minimal shape needed to download a deployment's generated notebook. Kept
 * structural so callers can pass either a full `Deployment` or a lightweight
 * list record.
 */
export type NotebookDownloadTarget = Pick<Deployment, 'deployment_id' | 'model_name'>;

/**
 * Build a safe, human-friendly filename for the downloaded notebook.
 *
 * Derived from `model_name` (falling back to `deployment_id`) and sanitized to
 * `[A-Za-z0-9._-]`, mirroring the backend's
 * `WorkerPool._sanitize_notebook_filename`: invalid runs collapse to `_`,
 * leading/trailing separators are stripped, and an empty result falls back to
 * `notebook.ipynb`.
 *
 * The client derives the filename rather than parsing `Content-Disposition`
 * because `customFetch` resolves to the parsed response *body* only — it does
 * not expose response headers. Keeping the derivation here also lets callers
 * build the name without issuing a request.
 *
 * An existing `.ipynb` suffix is preserved case-insensitively so callers that
 * already pass a notebook filename never produce `.ipynb.ipynb`.
 */
export function buildNotebookFileName(target: NotebookDownloadTarget): string {
  const raw = (target?.model_name || target?.deployment_id || 'notebook').trim();
  const sanitized = raw
    .replace(/[^A-Za-z0-9._-]+/g, '_')
    .replace(/^[-_.]+|[-_.]+$/g, '')
    .slice(0, 120);
  if (!sanitized) {
    return 'notebook.ipynb';
  }
  return /\.ipynb$/i.test(sanitized) ? sanitized : `${sanitized}.ipynb`;
}

/**
 * Download the generated Kaggle notebook (.ipynb) for a deployment as a Blob.
 *
 * The generated client models the normal `+json` response as a notebook object.
 * Downloads intentionally bypass that operation and request a Blob explicitly;
 * `customFetch` returns only the parsed body (not response headers), so the
 * browser filename is derived locally. Errors are re-thrown for callers.
 *
 * Browser-only: creates an object URL and triggers a hidden anchor click,
 * revoking the URL in a `finally` block.
 */
export async function downloadDeploymentNotebook(
  deployment: Pick<Deployment, 'deployment_id' | 'model_name'>,
): Promise<void> {
  const deploymentId = deployment?.deployment_id;
  if (!deploymentId) {
    throw new Error('Cannot download notebook: missing deployment id.');
  }

  const blob = await customFetch<Blob>(
    `/api/deployments/${encodeURIComponent(deploymentId)}/notebook`,
    { responseType: 'blob' },
  );

  if (!(blob instanceof Blob)) {
    throw new Error('Server did not return a notebook file.');
  }
  if (blob.size === 0) {
    throw new Error('The generated notebook file is empty.');
  }

  const fileName = buildNotebookFileName(deployment);
  const objectUrl = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  try {
    anchor.href = objectUrl;
    anchor.download = fileName;
    anchor.rel = 'noopener';
    anchor.style.display = 'none';
    document.body.appendChild(anchor);
    anchor.click();
  } finally {
    anchor.remove();
    URL.revokeObjectURL(objectUrl);
  }
}
