import { Link } from 'react-router-dom';
import styles from './AuthLayout.module.css';
import type { ReactNode } from 'react';
import heroImage from '../../pages/Auth/Login/financials-login.jpg';

interface Props {
  children: ReactNode;
  variant?: 'login' | 'register';
}

export default function AuthLayout({ children, variant = 'login' }: Props) {
  return (
    <div className={styles.shell}>

      <div className={styles.formPanel}>
        <div className={styles.formWrap}>
          {children}
        </div>
      </div>

      <div className={styles.imagePanel}>
        <img src={heroImage} alt="" className={styles.coverImage} />
        <div className={styles.overlay} />

        <Link to="/" className={styles.brand}>
          <div className={styles.brandMark}>F</div>
          <span className={styles.brandName}>Fynnances</span>
        </Link>

        <div className={styles.panelBody}>
          <span className={styles.eyebrow}>
            {variant === 'register'
              ? '7-day free trial · no card required'
              : 'Financial intelligence platform'}
          </span>
          <h2 className={styles.panelTitle}>
            Your money deserves<br />honest intelligence.
          </h2>
          <div className={styles.chips}>
            <div className={styles.chip}>
              <strong>18</strong>
              <span>financial modules</span>
            </div>
            <div className={styles.chip}>
              <strong>7 days</strong>
              <span>free trial</span>
            </div>
            <div className={styles.chip}>
              <strong>$19/mo</strong>
              <span>after trial</span>
            </div>
          </div>
        </div>

        <div className={styles.quoteStrip}>
          <p className={styles.quoteText}>
            The same risk models Wall Street uses — finally in your hands.
          </p>
        </div>

      </div>
    </div>
  );
}