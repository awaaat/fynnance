import { useState, useRef, useEffect } from 'react';
import { useNavigate, useLocation } from 'react-router-dom';
import styles from './ScenariosMenu.module.css';

export const SCENARIOS = [
  {
    id: 'time-value',
    label: 'Horizon',
    path: '/scenarios/time-value',
    comingSoon: false,
  },
  {
    id: 'credit-risk',
    label: 'Credit Risk',
    path: '/scenarios/credit-risk',
    comingSoon: true,
  },
  {
    id: 'portfolio-allocation',
    label: 'Portfolio Mix',
    path: '/scenarios/portfolio-allocation',
    comingSoon: true,
  },
  {
    id: 'scenario-analysis',
    label: 'Stress Test',
    path: '/scenarios/scenario-analysis',
    comingSoon: true,
  },
];

export default function ScenariosMenu() {
  const [isOpen, setIsOpen] = useState(false);
  const navigate = useNavigate();
  const location = useLocation();
  const menuRef = useRef(null);
  const buttonRef = useRef(null);

  const activeScenario = SCENARIOS.find((s) =>
    location.pathname === s.path
  ) || SCENARIOS[0];

  useEffect(() => {
    function handleClickOutside(e) {
      if (
        menuRef.current &&
        !menuRef.current.contains(e.target) &&
        buttonRef.current &&
        !buttonRef.current.contains(e.target)
      ) {
        setIsOpen(false);
      }
    }

    if (isOpen) {
      document.addEventListener('mousedown', handleClickOutside);
      return () => document.removeEventListener('mousedown', handleClickOutside);
    }
  }, [isOpen]);

  useEffect(() => {
    function handleKeyDown(e) {
      if (e.key === 'Escape' && isOpen) {
        setIsOpen(false);
      }
    }

    if (isOpen) {
      document.addEventListener('keydown', handleKeyDown);
      return () => document.removeEventListener('keydown', handleKeyDown);
    }
  }, [isOpen]);

  const handleSelectScenario = (scenario) => {
    if (!scenario.comingSoon) {
      navigate(scenario.path);
      setIsOpen(false);
    }
  };

  return (
    <div className={styles.menuContainer}>
      <button
        ref={buttonRef}
        className={`${styles.menuTrigger} ${isOpen ? styles.menuTriggerActive : ''}`}
        onClick={() => setIsOpen(!isOpen)}
      >
        <span className={styles.triggerLabel}>{activeScenario.label}</span>
      </button>

      {isOpen && (
        <div ref={menuRef} className={styles.menuDropdown}>
          {SCENARIOS.map((scenario) => (
            <button
              key={scenario.id}
              className={`${styles.menuItem} ${
                activeScenario.id === scenario.id ? styles.menuItemActive : ''
              } ${scenario.comingSoon ? styles.menuItemLocked : ''}`}
              onClick={() => handleSelectScenario(scenario)}
              disabled={scenario.comingSoon}
            >
              <span className={styles.menuItemLabel}>{scenario.label}</span>
              {activeScenario.id === scenario.id && (
                <span className={styles.menuItemCheck}>✓</span>
              )}
              {scenario.comingSoon && (
                <span className={styles.menuItemBadge}>soon</span>
              )}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}