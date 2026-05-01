import { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import AuthLayout from '../../../components/ui/AuthLayout';
import FormInput from '../../../components/ui/FormInput';
import { useAuth } from '../../../hooks/useAuth';
import { useFormError } from '../../../hooks/useFormError';
import styles from './Register.module.css';

interface Fields {
  first_name: string;
  last_name: string;
  email: string;
  password: string;
  password2: string;
}

export default function Register() {
  const { register, login } = useAuth();
  const { error, handleError, clearError } = useFormError();
  const navigate = useNavigate();

  const [fields, setFields] = useState<Fields>({
    first_name: '', last_name: '', email: '', password: '', password2: '',
  });
  const [loading, setLoading] = useState(false);
  const [socialLoading, setSocialLoading] = useState<'google' | 'linkedin' | null>(null);

  function handleChange(e: React.ChangeEvent<HTMLInputElement>) {
    clearError();
    setFields((prev) => ({ ...prev, [e.target.name]: e.target.value }));
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    clearError();
    if (fields.password !== fields.password2) {
      handleError({ detail: 'Passwords do not match.' });
      return;
    }
    setLoading(true);
    try {
      await register({
        first_name: fields.first_name,
        last_name: fields.last_name,
        email: fields.email,
        password: fields.password,
        password2: fields.password2,
      });
      await login({ email: fields.email, password: fields.password });
      navigate('/dashboard', { replace: true });
    } catch (err) {
      handleError(err);
    } finally {
      setLoading(false);
    }
  }

  async function handleGoogleLogin() {
    clearError();
    const clientId = import.meta.env.VITE_GOOGLE_CLIENT_ID;
    if (!clientId) { handleError({ detail: 'Google login is not configured yet.' }); return; }
    setSocialLoading('google');
    try {
      const accessToken = await getGoogleAccessToken(clientId);
      const { authService } = await import('../../../services/authService');
      const tokens = await authService.googleLogin(accessToken);
      localStorage.setItem('fynnances_access', tokens.access);
      localStorage.setItem('fynnances_refresh', tokens.refresh);
      navigate('/dashboard', { replace: true });
    } catch (err: any) {
      handleError({ detail: err?.error ?? err?.detail ?? 'Google sign-up failed.' });
    } finally {
      setSocialLoading(null);
    }
  }

  async function handleLinkedInLogin() {
    clearError();
    handleError({ detail: 'LinkedIn sign-up coming soon.' });
  }

  return (
    <AuthLayout
      title="Start your financial intelligence journey"
      subtitle="Join thousands building real clarity around their financial life."
    >
      <form className={styles.form} onSubmit={handleSubmit} noValidate>
        <div className={styles.socialRow}>
          <button type="button" className={styles.socialBtn} onClick={handleGoogleLogin} disabled={!!socialLoading || loading}>
            {socialLoading === 'google' ? <span className={styles.spinner} /> : <GoogleIcon />}
            <span>Google</span>
          </button>
          <button type="button" className={styles.socialBtn} onClick={handleLinkedInLogin} disabled={!!socialLoading || loading}>
            {socialLoading === 'linkedin' ? <span className={styles.spinner} /> : <LinkedInIcon />}
            <span>LinkedIn</span>
          </button>
        </div>

        <div className={styles.divider}><span>or register with email</span></div>

        <div className={styles.row}>
          <FormInput label="First name" name="first_name" placeholder="John"
            value={fields.first_name} onChange={handleChange} required />
          <FormInput label="Last name" name="last_name" placeholder="Doe"
            value={fields.last_name} onChange={handleChange} required />
        </div>

        <FormInput label="Email address" name="email" type="email" placeholder="john@example.com"
          value={fields.email} onChange={handleChange} required autoComplete="email" />

        <FormInput label="Password" name="password" type="password"
          placeholder="Min. 8 characters"
          value={fields.password} onChange={handleChange} required autoComplete="new-password" />

        <FormInput label="Confirm password" name="password2" type="password"
          placeholder="Repeat your password"
          value={fields.password2} onChange={handleChange} required autoComplete="new-password" />

        {error && <p className={styles.errorBanner}>{error}</p>}

        <button className={styles.btn} type="submit" disabled={loading || !!socialLoading}>
          {loading ? <><span className={styles.btnSpinner} /> Creating account…</> : 'Create free account'}
        </button>

        <p className={styles.terms}>
          By creating an account you agree to our{' '}
          <Link to="/terms" className={styles.link}>Terms</Link> and{' '}
          <Link to="/privacy" className={styles.link}>Privacy Policy</Link>.
        </p>

        <p className={styles.footer}>
          Already have an account?{' '}
          <Link to="/login" className={styles.link}>Sign in</Link>
        </p>
      </form>
    </AuthLayout>
  );
}

function getGoogleAccessToken(clientId: string): Promise<string> {
  return new Promise((resolve, reject) => {
    if ((window as any).google?.accounts?.oauth2) {
      const client = (window as any).google.accounts.oauth2.initTokenClient({
        client_id: clientId,
        scope: 'email profile',
        callback: (response: any) => {
          if (response.error) reject(new Error(response.error));
          else resolve(response.access_token);
        },
      });
      client.requestAccessToken();
    } else {
      reject(new Error('Google Identity Services not loaded.'));
    }
  });
}

function GoogleIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none">
      <path d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z" fill="#4285F4"/>
      <path d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z" fill="#34A853"/>
      <path d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l3.66-2.84z" fill="#FBBC05"/>
      <path d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z" fill="#EA4335"/>
    </svg>
  );
}

function LinkedInIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="#0A66C2">
      <path d="M20.447 20.452h-3.554v-5.569c0-1.328-.027-3.037-1.852-3.037-1.853 0-2.136 1.445-2.136 2.939v5.667H9.351V9h3.414v1.561h.046c.477-.9 1.637-1.85 3.37-1.85 3.601 0 4.267 2.37 4.267 5.455v6.286zM5.337 7.433a2.062 2.062 0 01-2.063-2.065 2.064 2.064 0 112.063 2.065zm1.782 13.019H3.555V9h3.564v11.452zM22.225 0H1.771C.792 0 0 .774 0 1.729v20.542C0 23.227.792 24 1.771 24h20.451C23.2 24 24 23.227 24 22.271V1.729C24 .774 23.2 0 22.222 0h.003z"/>
    </svg>
  );
}