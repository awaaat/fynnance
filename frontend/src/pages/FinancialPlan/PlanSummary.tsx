/**
 * PlanSummary.tsx  –  Financial Overview
 * ========================================
 * Boldin-inspired Financial Overview for the My Financial Plan section.
 *
 * Layout (mirrors Boldin My Plan Summary):
 *  1. Page header + "Scenario notes" / "+ Add event" actions
 *  2. MY FINANCIAL JOURNEY — projected net-worth area chart (today → longevity_age)
 *     • Vertical dashed line at retirement year
 *     • Life-event markers on the curve
 *     • Y-axis in $k / $M notation
 *  3. Two info cards: Retirement Age | Longevity Age
 *  4. Plan Completion card (dark) + 8 section progress cards (3-col grid)
 *  5. Key Stats strip: Net Worth | Monthly Surplus | Success % | Peak NW
 *
 * Mathematical context shown in tooltips:
 *   FV = PV × (1+r)^n   (compound growth, r = portfolio_return_rate)
 *   Annuity check: corpus ÷ [1-(1+r)^-n]/r ≥ annual_withdrawal
 */

import { useState, useEffect, useCallback } from 'react';
import {
  AreaChart, Area, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, ReferenceLine,
} from 'recharts';
import {
  planService,
  type PlanSummary,
  type ProjectionDataPoint,
  type SectionCompletion,
  type LifeEvent,
} from '../../services/planService';
import styles from './PlanSummary.module.css';

// ── Helpers ───────────────────────────────────────────────────────────────────

function fmt(n: number): string {
  if (n >= 1_000_000) return `$${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000)     return `$${(n / 1_000).toFixed(0)}k`;
  return `$${n.toLocaleString()}`;
}

function fmtFull(n: number): string {
  return `$${Math.round(n).toLocaleString()}`;
}

// ── Section card metadata ─────────────────────────────────────────────────────

const SECTION_META: Record<string, { icon: string; desc: string }> = {
  linked_accounts:    { icon: '🔗', desc: 'Connect your bank and investment accounts' },
  assets_liabilities: { icon: '🏦', desc: 'Add all your savings accounts and document your debts' },
  property:           { icon: '🏠', desc: 'Add your current residence, home purchases, sales and relocations' },
  income:             { icon: '💵', desc: 'Record all sources of income' },
  spending:           { icon: '💳', desc: 'List spending and healthcare needs for comprehensive planning' },
  cash_flows:         { icon: '↔️', desc: 'Track contributions for income, withdrawals and transfers' },
  wealth_transfer:    { icon: '📜', desc: 'Outline plans for asset distribution and legacy wishes' },
  return_assumptions: { icon: '📈', desc: 'Set assumptions for inflation and appreciation rates' },
};

// ── Progress Ring SVG ─────────────────────────────────────────────────────────

function ProgressRing({ pct, complete, size = 36 }: { pct: number; complete: boolean; size?: number }) {
  const r = (size / 2) - 4;
  const circ = 2 * Math.PI * r;
  const dash = (pct / 100) * circ;
  const color = complete ? '#10b981' : pct > 0 ? '#3b82f6' : '#334155';

  return (
    <svg width={size} height={size} style={{ flexShrink: 0 }}>
      <circle cx={size/2} cy={size/2} r={r} fill="none" stroke="#e2e8f0" strokeWidth="3" />
      <circle
        cx={size/2} cy={size/2} r={r}
        fill="none" stroke={color} strokeWidth="3"
        strokeDasharray={`${dash} ${circ - dash}`}
        strokeDashoffset={circ / 4}
        strokeLinecap="round"
        style={{ transition: 'stroke-dasharray 0.8s ease' }}
      />
      {complete && (
        <text x={size/2} y={size/2 + 4} textAnchor="middle" fontSize="11" fill="#10b981">✓</text>
      )}
    </svg>
  );
}

// ── Custom Tooltip ────────────────────────────────────────────────────────────

function JourneyTooltip({ active, payload, label }: any) {
  if (!active || !payload?.length) return null;
  const d: ProjectionDataPoint = payload[0]?.payload;
  if (!d) return null;
  return (
    <div className={styles.tooltip}>
      <p className={styles.ttYear}>{d.year}  ·  Age {d.age}</p>
      <p className={styles.ttRow}><span>Net Worth</span><strong>{fmtFull(d.net_worth)}</strong></p>
      <p className={styles.ttRow}><span>Assets</span><strong>{fmtFull(d.total_assets)}</strong></p>
      <p className={styles.ttRow}><span>Liabilities</span><strong className={styles.ttRed}>{fmtFull(d.total_liabilities)}</strong></p>
      <p className={styles.ttRow}><span>Surplus</span><strong className={d.annual_surplus >= 0 ? styles.ttGreen : styles.ttRed}>{fmtFull(d.annual_surplus)}</strong></p>
      {d.is_retirement_year && <p className={styles.ttTag}>🎯 Retirement Year</p>}
    </div>
  );
}

// ── Section Completion Card ───────────────────────────────────────────────────

function SectionCard({ section, onNavigate }: { section: SectionCompletion; onNavigate: (id: string) => void }) {
  const meta = SECTION_META[section.section_id] ?? { icon: '◈', desc: '' };
  return (
    <div className={styles.sectionCard} onClick={() => onNavigate(section.section_id)}>
      <div className={styles.scTop}>
        <span className={styles.scIcon}>{meta.icon}</span>
        <div className={styles.scProgress}>
          <ProgressRing pct={section.completion_pct} complete={section.is_complete} size={32} />
          <span className={styles.scPct}>
            {section.is_complete
              ? 'Complete'
              : `${section.completed_items} of ${section.total_items} complete`}
          </span>
        </div>
      </div>
      <h4 className={styles.scTitle}>{section.label}</h4>
      <p className={styles.scDesc}>{meta.desc}</p>
    </div>
  );
}

// ── Empty / Loading states ────────────────────────────────────────────────────

function Skeleton() {
  return (
    <div className={styles.skeleton}>
      <div className={styles.skBar} style={{ width: '40%', height: 28 }} />
      <div className={styles.skBar} style={{ width: '100%', height: 300, marginTop: 16 }} />
      <div className={styles.skRow}>
        {[1,2].map(i => <div key={i} className={styles.skBar} style={{ flex: 1, height: 90 }} />)}
      </div>
    </div>
  );
}

function EmptyProjection({ onSetup }: { onSetup: () => void }) {
  return (
    <div className={styles.emptyChart}>
      <div className={styles.emptyIcon}>📊</div>
      <h3>Your financial journey starts here</h3>
      <p>Complete your profile and add your assets to see your personalised net-worth projection.</p>
      <button className={styles.setupBtn} onClick={onSetup}>Set Up My Plan</button>
    </div>
  );
}

// ── Main Component ────────────────────────────────────────────────────────────

interface Props {
  onNavigateSection?: (sectionId: string) => void;
}

export default function PlanSummary({ onNavigateSection }: Props) {
  const [data, setData] = useState<PlanSummary | null>(null);
  const [loading, setLoading] = useState(true);
  const [recomputing, setRecomputing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showEventModal, setShowEventModal] = useState(false);

  const load = useCallback(async () => {
    try {
      setLoading(true);
      setError(null);
      const summary = await planService.getSummary();
      setData(summary);
    } catch (e: any) {
      setError(e.message ?? 'Failed to load plan data');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { load(); }, [load]);

  const handleRecompute = async () => {
    try {
      setRecomputing(true);
      await planService.recomputeProjection();
      await load();
    } catch (e: any) {
      setError(e.message);
    } finally {
      setRecomputing(false);
    }
  };

  const handleSectionNav = (sectionId: string) => {
    // Map section_id → plan sub-section id
    const map: Record<string, string> = {
      linked_accounts:    'plan_connections',
      assets_liabilities: 'plan_assets',
      property:           'plan_property',
      income:             'plan_income',
      spending:           'plan_expenses',
      cash_flows:         'plan_cashflow',
      wealth_transfer:    'plan_estate',
      return_assumptions: 'plan_rates',
    };
    onNavigateSection?.(map[sectionId] ?? sectionId);
  };

  // ── Derived ─────────────────────────────────────────────────────────────────

  const projData = data?.projection_data ?? [];
  const profile  = data?.profile;
  const proj     = data?.projection;

  // Find retirement year index for reference line
  const retirementPoint = projData.find(d => d.is_retirement_year);

  // Y-axis formatter
  const yFmt = (v: number) => {
    if (v >= 1_000_000) return `$${(v/1_000_000).toFixed(1)}M`;
    if (v >= 1_000)     return `$${(v/1_000).toFixed(0)}k`;
    return `$${v}`;
  };

  // X-axis: show every 4th year
  const xTicks = projData.filter((_, i) => i % 4 === 0).map(d => d.year);

  // Success probability color
  const successPct = proj?.retirement_success_probability ?? null;
  const successColor = successPct === null ? '#5a6a85'
    : successPct >= 80 ? '#10b981'
    : successPct >= 60 ? '#f59e0b'
    : '#ef4444';

  // ── Render ───────────────────────────────────────────────────────────────────

  if (loading) return <Skeleton />;

  if (error) return (
    <div className={styles.errorState}>
      <p>⚠ {error}</p>
      <button onClick={load}>Retry</button>
    </div>
  );

  const hasProjection = projData.length > 0;

  return (
    <div className={styles.page}>

      {/* ── Top action bar ── */}
      <div className={styles.topBar}>
        <div className={styles.planNameWrap}>
          <span className={styles.planName}>{profile?.plan_name ?? 'My Financial Plan'}</span>
          <span className={styles.planBadge}>BASELINE</span>
        </div>
        <div className={styles.topActions}>
          <button className={styles.ghostBtn} onClick={handleRecompute} disabled={recomputing}>
            {recomputing ? '⟳ Recomputing…' : '⟳ Recompute'}
          </button>
          <button className={styles.ghostBtn} onClick={() => setShowEventModal(true)}>
            + Add Event
          </button>
        </div>
      </div>

      {/* ── My Financial Journey Chart ── */}
      <section className={styles.chartCard}>
        <div className={styles.chartCardHead}>
          <span className={styles.chartLabel}>MY FINANCIAL JOURNEY</span>
        </div>

        {hasProjection ? (
          <>
            <ResponsiveContainer width="100%" height={300}>
              <AreaChart data={projData} margin={{ top: 20, right: 24, bottom: 0, left: 16 }}>
                <defs>
                  <linearGradient id="nwGradPlan" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%"  stopColor="#10b981" stopOpacity={0.25} />
                    <stop offset="95%" stopColor="#10b981" stopOpacity={0.02} />
                  </linearGradient>
                </defs>

                <CartesianGrid strokeDasharray="3 3" stroke="#e8edf2" vertical={false} />

                <XAxis
                  dataKey="year"
                  ticks={xTicks}
                  tick={{ fill: '#94a3b8', fontSize: 11 }}
                  axisLine={false} tickLine={false}
                />
                <YAxis
                  tickFormatter={yFmt}
                  tick={{ fill: '#94a3b8', fontSize: 11 }}
                  axisLine={false} tickLine={false}
                  width={60}
                  orientation="left"
                />

                <Tooltip content={<JourneyTooltip />} />

                {/* Retirement reference line */}
                {retirementPoint && (
                  <ReferenceLine
                    x={retirementPoint.year}
                    stroke="#94a3b8"
                    strokeDasharray="5 3"
                    label={{ value: 'Retirement', position: 'top', fill: '#64748b', fontSize: 11 }}
                  />
                )}

                {/* Life events as reference lines */}
                {(data?.life_events ?? []).map((ev: LifeEvent) => (
                  <ReferenceLine
                    key={ev.id}
                    x={ev.event_year}
                    stroke="#3b82f6"
                    strokeDasharray="3 3"
                    strokeOpacity={0.5}
                    label={{ value: ev.label, position: 'insideTopRight', fill: '#3b82f6', fontSize: 10 }}
                  />
                ))}

                <Area
                  type="monotone"
                  dataKey="net_worth"
                  stroke="#10b981"
                  strokeWidth={2.5}
                  fill="url(#nwGradPlan)"
                  dot={false}
                  activeDot={{ r: 5, fill: '#10b981', strokeWidth: 0 }}
                  name="Net Worth"
                />
              </AreaChart>
            </ResponsiveContainer>

            {/* Projection summary strip */}
            {proj && (
              <div className={styles.projStrip}>
                {proj.projected_retirement_net_worth && (
                  <div className={styles.projStat}>
                    <span>At Retirement</span>
                    <strong>{fmt(Number(proj.projected_retirement_net_worth))}</strong>
                  </div>
                )}
                {proj.projected_peak_net_worth && (
                  <div className={styles.projStat}>
                    <span>Peak Net Worth</span>
                    <strong>{fmt(Number(proj.projected_peak_net_worth))}</strong>
                    <em>{proj.projected_peak_year}</em>
                  </div>
                )}
                {successPct !== null && (
                  <div className={styles.projStat}>
                    <span>Plan Success</span>
                    <strong style={{ color: successColor }}>{successPct}%</strong>
                    <em>Monte Carlo</em>
                  </div>
                )}
                {proj.portfolio_depleted && proj.depletion_age && (
                  <div className={styles.projStat}>
                    <span>⚠ Portfolio depletes at age</span>
                    <strong className={styles.red}>{proj.depletion_age}</strong>
                  </div>
                )}
              </div>
            )}
          </>
        ) : (
          <EmptyProjection onSetup={() => onNavigateSection?.('plan_assets')} />
        )}
      </section>

      {/* ── Retirement & Longevity Age cards ── */}
      <div className={styles.ageCards}>
        <div className={styles.ageCard}>
          <div className={styles.ageIcon}>
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#64748b" strokeWidth="1.5">
              <path d="M20 21v-2a4 4 0 00-4-4H8a4 4 0 00-4 4v2" />
              <circle cx="12" cy="7" r="4" />
            </svg>
          </div>
          <div className={styles.ageInfo}>
            <span className={styles.ageLabel}>Retirement age</span>
            <strong className={styles.ageValue}>
              {profile
                ? `${Math.floor(Number(profile.planned_retirement_age))}y${Math.round((Number(profile.planned_retirement_age) % 1) * 12)}m`
                : '—'}
              {profile?.planned_retirement_year && (
                <em className={styles.ageYear}> in {profile.planned_retirement_year}</em>
              )}
            </strong>
          </div>
          <button className={styles.ageEdit} onClick={() => onNavigateSection?.('plan_summary')}>
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M11 4H4a2 2 0 00-2 2v14a2 2 0 002 2h14a2 2 0 002-2v-7" />
              <path d="M18.5 2.5a2.121 2.121 0 013 3L12 15l-4 1 1-4 9.5-9.5z" />
            </svg>
          </button>
        </div>

        <div className={styles.ageCard}>
          <div className={styles.ageIcon}>
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#64748b" strokeWidth="1.5">
              <path d="M18 8h1a4 4 0 010 8h-1" />
              <path d="M2 8h16v9a4 4 0 01-4 4H6a4 4 0 01-4-4V8z" />
              <line x1="6" y1="1" x2="6" y2="4" />
              <line x1="10" y1="1" x2="10" y2="4" />
              <line x1="14" y1="1" x2="14" y2="4" />
            </svg>
          </div>
          <div className={styles.ageInfo}>
            <span className={styles.ageLabel}>Longevity age</span>
            <strong className={styles.ageValue}>
              {profile?.longevity_age ?? '—'}
              {profile && (
                <em className={styles.ageYear}> in {new Date().getFullYear() + (profile.longevity_age - Math.floor(profile.current_age))}</em>
              )}
            </strong>
          </div>
          <button className={styles.ageEdit} onClick={() => onNavigateSection?.('plan_summary')}>
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M11 4H4a2 2 0 00-2 2v14a2 2 0 002 2h14a2 2 0 002-2v-7" />
              <path d="M18.5 2.5a2.121 2.121 0 013 3L12 15l-4 1 1-4 9.5-9.5z" />
            </svg>
          </button>
        </div>
      </div>

      {/* ── Current snapshot stats ── */}
      <div className={styles.statsStrip}>
        {[
          { label: 'Net Worth',       value: fmt(data?.net_worth ?? 0),        sub: 'Assets minus liabilities' },
          { label: 'Monthly Surplus', value: fmtFull(data?.monthly_surplus ?? 0), sub: 'Income minus expenses', up: (data?.monthly_surplus ?? 0) >= 0 },
          { label: 'Total Assets',    value: fmt(data?.total_assets ?? 0),      sub: 'All accounts + real estate' },
          { label: 'Total Debt',      value: fmt(data?.total_liabilities ?? 0), sub: 'All liabilities', up: false },
        ].map((s, i) => (
          <div key={i} className={styles.statChip}>
            <span className={styles.statChipLabel}>{s.label}</span>
            <strong className={`${styles.statChipValue} ${s.up === false ? styles.red : ''}`}>{s.value}</strong>
            <span className={styles.statChipSub}>{s.sub}</span>
          </div>
        ))}
      </div>

      {/* ── Plan Completion + Section Cards ── */}
      <div className={styles.completionGrid}>

        {/* Dark completion summary card */}
        <div className={styles.completionHero}>
          <div className={styles.completionRingWrap}>
            <svg width="56" height="56">
              {(() => {
                const pct = data?.plan_completion_pct ?? 0;
                const r = 24; const c = 2 * Math.PI * r;
                const dash = (pct / 100) * c;
                return <>
                  <circle cx="28" cy="28" r={r} fill="none" stroke="rgba(255,255,255,0.15)" strokeWidth="4" />
                  <circle cx="28" cy="28" r={r} fill="none" stroke="#10b981" strokeWidth="4"
                    strokeDasharray={`${dash} ${c - dash}`}
                    strokeDashoffset={c / 4} strokeLinecap="round" />
                </>;
              })()}
            </svg>
          </div>
          <span className={styles.completionEyebrow}>Plan Completion</span>
          <h3 className={styles.completionHeadline}>
            {data?.completed_sections ?? 0} of {data?.total_sections ?? 0} sections complete
          </h3>
          <p className={styles.completionSub}>
            Complete all sections for the most accurate projection
          </p>
        </div>

        {/* Section cards */}
        {(data?.section_completions ?? []).map(section => (
          <SectionCard
            key={section.section_id}
            section={section}
            onNavigate={handleSectionNav}
          />
        ))}
      </div>

      {/* ── Add Event Modal (stub) ── */}
      {showEventModal && (
        <div className={styles.modalOverlay} onClick={() => setShowEventModal(false)}>
          <div className={styles.modal} onClick={e => e.stopPropagation()}>
            <h3>Add Life Event</h3>
            <p className={styles.modalSub}>Life events (marriage, home purchase, inheritance, etc.) adjust your projection automatically.</p>
            <div className={styles.eventGrid}>
              {['Retirement','Marriage','Home Purchase','Job Change','Inheritance','Education','Medical','Custom'].map(evt => (
                <button key={evt} className={styles.eventChip}>
                  {evt}
                </button>
              ))}
            </div>
            <button className={styles.modalClose} onClick={() => setShowEventModal(false)}>Close</button>
          </div>
        </div>
      )}

    </div>
  );
}