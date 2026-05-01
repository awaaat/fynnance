import { useEffect, useState } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { authService } from '../services/authService';
import styles from './VerifyEmail.module.css';

type State = 'loading' | 'success' | 'error';

export default function VerifyEmail() {
  const { uid, token } = useParams<{ uid: string; token: string }>();
  const navigate = useNavigate();
  const [state, setState] = useState<State>('loading');
  const [message, setMessage] = useState('');

  useEffect(() => {
    if (!uid || !token) {
      setState('error');
      setMessage('Invalid verification link.');
      return;
    }

    authService.verifyEmail(uid, token)
      .then((res) => {
        setState('success');
        setMessage(res.message);
      })
      .catch((err) => {
        setState('error');
        setMessage(err?.detail ?? 'Verification failed. The link may have expired.');
      });
  }, [uid, token]);

  return (
    <div className={styles.page}>
      <div className={styles.card}>
        <div className={styles.brand}>Fynn<span className={styles.accent}>ances</span></div>

        {state === 'loading' && (
          <div className={styles.loadingBox}>
            <div className={styles.spinner} />
            <p className={styles.sub}>Verifying your email...</p>
          </div>
        )}

        {state === 'success' && (
          <div className={styles.box}>
            <div className={styles.iconSuccess}>✓</div>
            <h1 className={styles.title}>Email verified</h1>
            <p className={styles.sub}>{message}</p>
            <button className={styles.btn} onClick={() => navigate('/login')}>
              Sign in to Fynnances
            </button>
          </div>
        )}

        {state === 'error' && (
          <div className={styles.box}>
            <div className={styles.iconError}>✕</div>
            <h1 className={styles.title}>Verification failed</h1>
            <p className={styles.sub}>{message}</p>
            <button className={styles.btnOutline} onClick={() => navigate('/register')}>
              Register again
            </button>
          </div>
        )}
      </div>
    </div>
  );
}