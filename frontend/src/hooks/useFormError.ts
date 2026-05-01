import { useState } from 'react';
import type { ApiError } from '../types/auth.types';

export function useFormError() {
  const [error, setError] = useState<string | null>(null);

  function parseError(err: unknown): string {
    if (!err || typeof err !== 'object') return 'An unexpected error occurred.';
    const e = err as ApiError;
    if (e.detail) return e.detail;
    if (e.non_field_errors?.length) return e.non_field_errors[0];
    for (const key of Object.keys(e)) {
      const val = e[key];
      if (Array.isArray(val) && val.length) return `${key}: ${val[0]}`;
      if (typeof val === 'string') return val;
    }
    return 'An unexpected error occurred.';
  }

  function handleError(err: unknown) { setError(parseError(err)); }
  function clearError() { setError(null); }

  return { error, handleError, clearError, setError };
}