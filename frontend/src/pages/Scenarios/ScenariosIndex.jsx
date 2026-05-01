import { useLocation, useNavigate, useParams } from 'react-router-dom';
import { useEffect } from 'react';
import ScenariosMenu, { SCENARIOS } from './ScenariosMenu';
import styles from './ScenariosIndex.module.css';
import TimeValuePage from './time-value/TimeValuePage';

const SCENARIO_COMPONENTS = {
  'time-value': TimeValuePage,
};

export default function ScenariosIndex() {
  const { scenarioId } = useParams();
  const navigate = useNavigate();

  useEffect(() => {
    if (!scenarioId) {
      navigate(`/scenarios/${SCENARIOS[0].id}`, { replace: true });
    }
  }, [scenarioId, navigate]);

  if (!scenarioId) return null;

  const ScenarioComponent = SCENARIO_COMPONENTS[scenarioId];

  return (
    <div className={styles.page}>
      <header className={styles.header}>
        <div className={styles.headerContent}>
          <div className={styles.headerLeft}>
            <div className={styles.breadcrumb}>
              <span className={styles.breadcrumbParent}>Dashboard</span>
              <span className={styles.breadcrumbSep}>/</span>
              <span className={styles.breadcrumbCurrent}>Scenarios</span>
            </div>
          </div>
          <div className={styles.headerRight}>
            <ScenariosMenu />
          </div>
        </div>
      </header>

      <main className={styles.body}>
        {ScenarioComponent
          ? <ScenarioComponent />
          : <p style={{ color: '#8a93a8', fontSize: 13 }}>Scenario not found.</p>
        }
      </main>
    </div>
  );
}