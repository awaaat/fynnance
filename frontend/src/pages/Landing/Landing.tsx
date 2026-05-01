import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import styles from './Landing.module.css'

import imgMan from './Images/side-view-cropped-man-working-financial-report.jpg'
import imgPlan from './Images/financial-plan-retirement-investment-diagram-concept.jpg'
import imgBills from './Images/financial-obligations-check-money-payments-bills-due-words-as-payment-to-creditors-43410675.jpg'
import imgDebtFree from './Images/Mark the Date – Your Debt-Free Day is Here.jpg'
import imgMap from './Images/map-lying-wooden-table.jpg'
import imgAbs from './Images/eacabbb762f294e05823a296d185059b.jpg'

const insights = [
  {
    tag: 'Critical', tagClass: 'critical', title: 'Emergency Fund Gap',
    body: 'Your fund covers <strong>0.8 months</strong> of obligations. With a variable mortgage and two dependents, you need at least 6 months — a gap of <strong>$16,200</strong>.',
  },
  {
    tag: 'High Risk', tagClass: 'high', title: 'Mortgage Stress Threshold',
    body: 'A <strong>1.5% rate rise</strong> pushes your housing cost to 47% of net income — past the financial distress threshold. Probability of stress: <strong>61%</strong>.',
  },
  {
    tag: 'Watch', tagClass: 'watch', title: 'False Diversification',
    body: 'Your 5 assets move together at <strong>0.81 correlation</strong> under stress. In a 2008-style crash, your portfolio falls <strong>34%</strong>, not the 18% you expect.',
  },
]

const dimensions = [
  { n: '01', title: 'Income & Career Risk', body: 'Job loss, industry shifts, income volatility — modelled against your actual obligations.' },
  { n: '02', title: 'Debt & Mortgage', body: 'Rate stress tests, affordability thresholds, paydown impact on net worth.' },
  { n: '03', title: 'Investments', body: 'Real correlation analysis, not just allocation labels. Know what a crash does to you.' },
  { n: '04', title: 'Insurance Gaps', body: "Life, health, and disability coverage mapped against your family's actual exposure." },
  { n: '05', title: 'Life Events', body: 'Children, home purchase, career change — see the financial impact before you decide.' },
  { n: '06', title: 'Retirement Readiness', body: 'Monte Carlo probability of maintaining your lifestyle through retirement, updated monthly.' },
]

const testimonials = [
  { name: 'Sarah M.', role: 'Software Engineer, Austin TX', initials: 'SM', color: '#2c7a4b', quote: 'I thought I was doing everything right — maxing my 401k, no debt. Fynnances showed my portfolio was 83% correlated and would drop 31% in a downturn. I rebalanced immediately.' },
  { name: 'James R.', role: 'Freelance Consultant, London', initials: 'JR', color: '#1a5c8a', quote: 'As a contractor with variable income, no tool ever modelled my actual risk. Fynnances stress-tested my mortgage against three income scenarios. Finally felt in control.' },
  { name: 'Priya K.', role: 'Marketing Director, Toronto', initials: 'PK', color: '#7a2c6e', quote: 'The emergency fund gap alert was a wake-up call. I had 1.2 months covered and thought that was fine. Fixed it in 4 months.' },
  { name: 'David L.', role: 'Teacher, Melbourne', initials: 'DL', color: '#8a5a1a', quote: 'I used to pay $300/hr for a financial advisor who gave me generic advice. Fynnances gives me more specific, quantitative analysis for $19 a month. Not even close.' },
  { name: 'Rachel T.', role: 'Nurse Practitioner, Chicago', initials: 'RT', color: '#c0392b', quote: 'The retirement probability number hit different. 54% chance of running out by 81. I adjusted my contributions and got it to 87% in one session.' },
  { name: 'Marcus W.', role: 'Small Business Owner, New York', initials: 'MW', color: '#2c5a7a', quote: 'Running a business means my finances are complex. Fynnances is the only tool that connected my business income, personal debt, and retirement in one coherent risk picture.' },
]

const features = [
  'Monte Carlo simulations', 'Mortgage stress tests', 'Portfolio correlation analysis',
  'Emergency fund scoring', 'Retirement success probability', 'What-if scenario modelling',
  'Insurance gap detection', 'Debt paydown projections', 'Life event impact planning',
  'Tax-aware analysis', 'Income volatility modelling', 'Net worth tracking',
]

const socialProofStats = [
  { stat: '2.7×', label: 'People who actively plan their finances do better financially than those who don\'t.', source: 'Strategic Business Insights MacroMonitor' },
  { stat: '54%', label: 'People with a written financial plan are more likely to live comfortably in retirement.', source: 'CFP Board Survey' },
  { stat: '70%', label: 'Users who engage with their risk profile monthly are more likely to grow their net worth.', source: 'Fynnances Insights Poll' },
]

const row1 = testimonials.slice(0, 3)
const row2 = testimonials.slice(3, 6)

function TestimonialCard({ t }: { t: typeof testimonials[0] }) {
  return (
    <div className={styles.tCard}>
      <div className={styles.tStars}>★★★★★</div>
      <p className={styles.tQuote}>"{t.quote}"</p>
      <div className={styles.tAuthor}>
        <div className={styles.tAvatar} style={{ background: t.color }}>{t.initials}</div>
        <div>
          <div className={styles.tName}>{t.name}</div>
          <div className={styles.tRole}>{t.role}</div>
        </div>
      </div>
    </div>
  )
}

function useCountUp(target: number, duration: number, start: boolean) {
  const [count, setCount] = useState(0)
  useEffect(() => {
    if (!start) return
    let startTime: number | null = null
    const step = (ts: number) => {
      if (!startTime) startTime = ts
      const progress = Math.min((ts - startTime) / duration, 1)
      setCount(Math.floor(progress * target))
      if (progress < 1) requestAnimationFrame(step)
    }
    requestAnimationFrame(step)
  }, [start, target, duration])
  return count
}

function StatCard({ raw, label }: { raw: string; label: string }) {
  const ref = useRef<HTMLDivElement>(null)
  const [started, setStarted] = useState(false)
  const numeric = parseInt(raw.replace(/[^0-9]/g, ''))
  const prefix = raw.startsWith('$') ? '$' : ''
  const suffix = raw.endsWith('%') ? '%' : ''
  const count = useCountUp(numeric, 1600, started)

  useEffect(() => {
    const el = ref.current
    if (!el) return
    const obs = new IntersectionObserver(([e]) => {
      if (e.isIntersecting) setStarted(true)
    }, { threshold: 0.5 })
    obs.observe(el)
    return () => obs.disconnect()
  }, [])

  return (
    <div className={styles.stat} ref={ref}>
      <span className={styles.statNumber}>{prefix}{started ? count : 0}{suffix}</span>
      <span className={styles.statLabel}>{label}</span>
    </div>
  )
}

export default function Landing() {
  const revealRefs = useRef<HTMLElement[]>([])
  const [activeInsight, setActiveInsight] = useState(0)

  useEffect(() => {
    const observer = new IntersectionObserver(
      (entries) => entries.forEach((e) => {
        if (e.isIntersecting) e.target.classList.add(styles.visible)
      }),
      { threshold: 0.1 },
    )
    revealRefs.current.forEach((el) => el && observer.observe(el))
    return () => observer.disconnect()
  }, [])

  useEffect(() => {
    const t = setInterval(() => setActiveInsight(i => (i + 1) % insights.length), 3200)
    return () => clearInterval(t)
  }, [])

  const addRef = (el: HTMLElement | null) => {
    if (el && !revealRefs.current.includes(el)) revealRefs.current.push(el)
  }

  return (
    <div className={styles.page}>

      {/* NAV */}
      <nav className={styles.nav}>
        <div className={styles.logo}>Fynn<span className={styles.logoAccent}>ances</span></div>
        <ul className={styles.navLinks}>
          <li><a href="#how">How it works</a></li>
          <li><a href="#coverage">Coverage</a></li>
          <li><a href="#pricing">Pricing</a></li>
          <li><Link to="/login" style={{ color: '#5a6a7a', textDecoration: 'none', fontWeight: 500 }}>Sign in</Link></li>
        </ul>
        {/* ✅ FIXED: was <button> with no navigation */}
        <Link to="/register" className={styles.navCta}>Start Free Trial</Link>
      </nav>

      {/* HERO */}
      <section className={styles.hero}>
        <div className={styles.heroLeft}>
          <div className={styles.heroRating}>
            <span className={styles.heroStars}>★★★★★</span>
            <span className={styles.heroRatingText}>Rated 5/5 · Trusted by 40,000+ users</span>
          </div>
          <h1 className={styles.heroTitle}>
            Your bank knows<br />
            your <em>real</em> risk.<br />
            <strong>Now you do too.</strong>
          </h1>
          <p className={styles.heroSub}>
            Fynnances runs <strong>institutional-grade quantitative models</strong> on your
            complete financial life — delivering the truth in plain English.
            Not charts. Not generic advice. <em>Your numbers. Your risk.</em>
          </p>
          <div className={styles.heroActions}>
            {/* ✅ FIXED: was <button> with no navigation */}
            <Link to="/register" className={styles.btnPrimary}>Start 7-Day Free Trial</Link>
            <a href="#how" className={styles.btnGhost}>See how it works →</a>
          </div>
          <p className={styles.trialNote}>No credit card required · Cancel anytime · US · UK · CA · AU</p>
        </div>

        <div className={styles.heroRight}>
          <div className={styles.heroImgWrap}>
            <img src={imgMan} alt="Financial analysis" className={styles.heroImg} />
            <div className={styles.heroCard}>
              <div className={styles.heroCardHeader}>
                <span className={styles.heroCardDot} />
                <span className={styles.heroCardTitle}>Your Risk Summary</span>
                <span className={styles.heroCardScore}>34 / 100</span>
              </div>
              <div className={styles.heroCardBar}>
                <div className={styles.heroCardBarFill} />
              </div>
              <p className={styles.heroCardLabel}>Overall Resilience — <strong>Fragile</strong></p>
              <div className={styles.heroCardItems}>
                {[
                  { label: 'Emergency Fund', val: 'Critical', color: '#c0392b' },
                  { label: 'Mortgage Exposure', val: 'High', color: '#d4832a' },
                  { label: 'Portfolio Risk', val: 'Medium', color: '#2c7a4b' },
                ].map((item) => (
                  <div key={item.label} className={styles.heroCardItem}>
                    <span className={styles.dot} style={{ background: item.color }} />
                    <span>{item.label}</span>
                    <span className={styles.heroCardItemVal} style={{ color: item.color }}>{item.val}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* FEATURE TICKER */}
      <div className={styles.featureTicker}>
        <div className={styles.featureTickerInner}>
          {[...features, ...features].map((f, i) => (
            <span key={i} className={styles.featurePill}>
              <span className={styles.featureDot} />{f}
            </span>
          ))}
        </div>
      </div>

      {/* PRESS BAR */}
      <div className={styles.pressBar}>
        <span className={styles.pressLabel}>As seen in</span>
        <div className={styles.pressLogos}>
          {['Forbes', 'The Times', 'Financial Times', 'Bloomberg', 'The Guardian', 'Reuters'].map((p) => (
            <span key={p} className={styles.pressLogo}>{p}</span>
          ))}
        </div>
      </div>

      {/* STATS */}
      <div className={styles.statsBar}>
        <StatCard raw="73%" label="of adults make major financial decisions without professional guidance" />
        <StatCard raw="200" label="average hourly cost of a financial advisor (USD)" />
        <StatCard raw="61%" label="average retirement success probability — far lower than people assume" />
        <StatCard raw="34%" label="how far a falsely diversified portfolio can fall in a single crash" />
      </div>

      {/* PROBLEM */}
      <section className={styles.section} id="how" ref={addRef as any}>
        <div className={styles.splitLayout}>
          <div className={styles.splitImg}>
            <img src={imgBills} alt="Financial obligations" className={styles.splitImage} />
          </div>
          <div className={styles.splitContent}>
            <span className={styles.sectionLabel}>The Problem</span>
            <h2 className={styles.sectionTitle}>Financial intelligence has<br />always been a <em>privilege.</em></h2>
            <p className={styles.sectionBody}>
              The tools that could tell you the truth about your own financial risk exist.
              They live inside institutions charging <strong>$25,000 a year</strong>.
              Your bank runs these models before approving your mortgage.
              You never see the results.
            </p>
            <p className={styles.sectionBodySm}>Until now.</p>
          </div>
        </div>
      </section>

      {/* PROBLEM CARDS */}
      <section className={styles.problemSection} ref={addRef as any}>
        <div className={styles.problemGrid}>
          {[
            { icon: '🏦', title: 'Banks see your full risk', body: 'They model your exposure before approving a single loan. You never see that analysis.' },
            { icon: '📊', title: 'Advisors cost $200/hr', body: 'And most earn commissions. Unbiased, quantitative intelligence has always been a privilege.' },
            { icon: '🧮', title: 'Tools are one-dimensional', body: 'Budgeting apps track the past. Retirement calculators ignore the rest of your life.' },
            { icon: '🔗', title: 'Nothing connects the dots', body: 'Your mortgage, savings, insurance, and career all interact. No consumer tool models that.' },
          ].map((p) => (
            <div key={p.title} className={styles.problemCard}>
              <span className={styles.problemIcon}>{p.icon}</span>
              <h3>{p.title}</h3>
              <p>{p.body}</p>
            </div>
          ))}
        </div>
      </section>

      {/* INSIGHTS */}
      <section className={styles.insightSection} id="coverage" ref={addRef as any}>
        <div className={styles.insightLayout}>
          <div className={styles.insightLeft}>
            <span className={styles.sectionLabel}>Plain English Intelligence</span>
            <h2 className={styles.insightHeading}>Not charts.<br /><em>Answers.</em></h2>
            <p className={styles.sectionBody}>
              Every insight is generated from <strong>your specific numbers</strong> — not a template.
              We run Monte Carlo simulations, GARCH volatility models, and stress tests,
              then translate them into language that actually helps you decide.
            </p>
            <div className={styles.insightCards}>
              {insights.map((ins, i) => (
                <div
                  key={ins.title}
                  className={`${styles.insightCard} ${i === activeInsight ? styles.insightActive : ''}`}
                  onClick={() => setActiveInsight(i)}
                >
                  <span className={`${styles.insightTag} ${styles['tag_' + ins.tagClass]}`}>{ins.tag}</span>
                  <h4>{ins.title}</h4>
                  <p dangerouslySetInnerHTML={{ __html: ins.body }} />
                </div>
              ))}
              <div className={styles.insightDots}>
                {insights.map((_, i) => (
                  <button
                    key={i}
                    className={`${styles.insightDot} ${i === activeInsight ? styles.insightDotActive : ''}`}
                    onClick={() => setActiveInsight(i)}
                  />
                ))}
              </div>
            </div>
          </div>
          <div className={styles.insightRight}>
            <img src={imgPlan} alt="Financial planning diagram" className={styles.insightImg} />
          </div>
        </div>
      </section>

      {/* IMAGE BREAK */}
      <div className={styles.imgBreak} ref={addRef as any}>
        <img src={imgMap} alt="Planning" className={styles.imgBreakPhoto} />
        <div className={styles.imgBreakOverlay}>
          <blockquote className={styles.imgBreakQuote}>
            <em>"The same models Wall Street uses to assess risk —</em><br />
            <strong>now in your hands, for $19 a month."</strong>
          </blockquote>
        </div>
      </div>

      {/* DIMENSIONS */}
      <section className={styles.section} ref={addRef as any}>
        <div className={styles.dimensionsHeader}>
          <div>
            <span className={styles.sectionLabel}>Coverage</span>
            <h2 className={styles.sectionTitle}>Your <em>whole</em> financial life.<br /><strong>Modelled.</strong></h2>
          </div>
          <p className={styles.sectionBody}>Six interconnected dimensions, stress-tested together — not in isolation.</p>
        </div>
        <div className={styles.dimGrid}>
          {dimensions.map((d) => (
            <div key={d.n} className={styles.dimItem}>
              <div className={styles.dimNumber}>{d.n}</div>
              <h3>{d.title}</h3>
              <p>{d.body}</p>
            </div>
          ))}
        </div>
      </section>

      {/* SOCIAL PROOF */}
      <section className={styles.socialProofSection} ref={addRef as any}>
        <div className={styles.spHeader}>
          <span className={styles.sectionLabel}>The evidence</span>
          <h2 className={styles.sectionTitle}>Planning works.<br /><em>The data proves it.</em></h2>
        </div>
        <div className={styles.spGrid}>
          {socialProofStats.map((s) => (
            <div key={s.stat} className={styles.spCard}>
              <div className={styles.spStat}>{s.stat}</div>
              <p className={styles.spLabel}>{s.label}</p>
              <span className={styles.spSource}>{s.source}</span>
            </div>
          ))}
        </div>
      </section>

      {/* TESTIMONIALS */}
      <section className={styles.testimonialsSection} ref={addRef as any}>
        <div className={styles.testimonialsHeader}>
          <span className={styles.sectionLabel}>Real Results</span>
          <h2 className={styles.sectionTitle}>Trusted by people who<br />needed the <em>truth.</em></h2>
        </div>
        <div className={styles.marqueeWrapper}>
          <div className={styles.marqueeTrack}>
            <div className={styles.marqueeInner}>
              {[...row1, ...row1, ...row1].map((t, i) => <TestimonialCard key={i} t={t} />)}
            </div>
          </div>
          <div className={`${styles.marqueeTrack} ${styles.marqueeReverse}`}>
            <div className={styles.marqueeInner}>
              {[...row2, ...row2, ...row2].map((t, i) => <TestimonialCard key={i} t={t} />)}
            </div>
          </div>
        </div>
      </section>

      {/* DEBT FREE */}
      <section className={styles.sectionWhite} ref={addRef as any}>
        <div className={`${styles.splitLayout} ${styles.splitReverse}`}>
          <div className={styles.splitContent}>
            <span className={styles.sectionLabel}>Your Future</span>
            <h2 className={styles.sectionTitle}>Know <em>exactly</em> when you<br />can be <strong>debt-free.</strong></h2>
            <p className={styles.sectionBody}>
              Fynnances models your debt paydown trajectory against your income, expenses,
              and life events — giving you a <strong>real date</strong>, not a vague estimate.
            </p>
          </div>
          <div className={styles.splitImg}>
            <img src={imgDebtFree} alt="Debt free planning" className={styles.splitImage} />
          </div>
        </div>
      </section>

      {/* ABS IMAGE */}
      <div className={styles.absSection} ref={addRef as any}>
        <img src={imgAbs} alt="" className={styles.absImg} aria-hidden="true" />
        <div className={styles.absOverlay}>
          <h2 className={styles.absHeading}>
            <em>Clarity</em> is not a luxury.<br /><strong>It is your right.</strong>
          </h2>
          {/* ✅ FIXED: was <button> with no navigation */}
          <Link to="/register" className={styles.btnPrimaryLight}>Start Free Trial</Link>
        </div>
      </div>

      {/* PRICING */}
      <section className={styles.pricing} id="pricing" ref={addRef as any}>
        <span className={styles.sectionLabel}>Pricing</span>
        <h2 className={styles.sectionTitle}>Institutional-grade analysis.<br /><em>Without the institutional price.</em></h2>
        <div className={styles.pricingGrid}>
          <div className={styles.priceCard}>
            <p className={styles.priceTier}>Essential</p>
            <div className={styles.priceAmount}><sup>$</sup>19</div>
            <p className={styles.pricePeriod}>per month · billed monthly</p>
            <ul className={styles.priceFeatures}>
              <li>Complete risk profile across all 6 dimensions</li>
              <li>Plain English insight summaries</li>
              <li>Monthly risk monitoring &amp; alerts</li>
              <li>US, UK, CA &amp; AU tax awareness</li>
            </ul>
            {/* ✅ FIXED: was <button> with no navigation */}
            <Link to="/register" className={`${styles.priceBtn} ${styles.priceBtnOutline}`}>Start Free Trial</Link>
          </div>
          <div className={`${styles.priceCard} ${styles.featured}`}>
            <p className={styles.priceTier}>Pro</p>
            <div className={styles.priceAmount}><sup>$</sup>49</div>
            <p className={styles.pricePeriod}>per month · billed monthly</p>
            <ul className={styles.priceFeatures}>
              <li>Everything in Essential</li>
              <li>What-if scenario simulator</li>
              <li>Life event impact modeling</li>
              <li>Prioritised action recommendations</li>
              <li>Downloadable PDF reports</li>
            </ul>
            {/* ✅ FIXED: was <button> with no navigation */}
            <Link to="/register" className={`${styles.priceBtn} ${styles.priceBtnGreen}`}>Start Free Trial</Link>
          </div>
        </div>
      </section>

      {/* CTA */}
      <section className={styles.ctaSection} ref={addRef as any}>
        <span className={styles.sectionLabel} style={{ justifyContent: 'center', color: '#a8d5b8' }}>Get started today</span>
        <h2 className={styles.ctaHeading}>Know your real risk.<br /><em>Before it is too late.</em></h2>
        <p className={styles.ctaBody}>7 days free. No credit card. Cancel anytime.</p>
        {/* ✅ FIXED: was <button> with no navigation */}
        <Link to="/register" className={styles.btnPrimaryLight}>Start Free Trial</Link>
        <p className={styles.trialNoteDark}>Available for US, UK, Canadian and Australian residents</p>
      </section>

      {/* FOOTER */}
      <footer className={styles.footer}>
        <div className={styles.footerTop}>
          <div className={styles.footerBrand}>
            <div className={styles.logo}>Fynn<span className={styles.logoAccent}>ances</span></div>
            <p className={styles.footerTagline}>Institutional-grade financial intelligence for everyone.</p>
            <p className={styles.footerCopy}>© 2025 Fynnances Ltd. All rights reserved.</p>
          </div>
          <div className={styles.footerCols}>
            <div className={styles.footerCol}>
              <h4>Product</h4>
              <ul>
                <li><a href="#how">How it works</a></li>
                <li><a href="#coverage">Coverage</a></li>
                <li><a href="#pricing">Pricing</a></li>
              </ul>
            </div>
            <div className={styles.footerCol}>
              <h4>Resources</h4>
              <ul>
                <li><a href="#">Blog</a></li>
                <li><a href="#">Help Center</a></li>
                <li><a href="#">Financial glossary</a></li>
              </ul>
            </div>
            <div className={styles.footerCol}>
              <h4>Company</h4>
              <ul>
                <li><a href="#">About</a></li>
                <li><a href="#">Careers</a></li>
                <li><a href="#">Contact</a></li>
              </ul>
            </div>
            <div className={styles.footerCol}>
              <h4>Account</h4>
              <ul>
                <li><Link to="/login">Sign in</Link></li>
                <li><Link to="/register">Create account</Link></li>
                <li><a href="#">Privacy Policy</a></li>
                <li><a href="#">Terms of Use</a></li>
              </ul>
            </div>
          </div>
        </div>
        <div className={styles.footerDisclaimer}>
          <p>
            <strong>Disclaimer:</strong> The content, models, and tools on Fynnances.com are for informational and educational purposes only and do not constitute financial, investment, tax, or legal advice. All analysis applies financial concepts in a general manner and includes estimates based on information you provide. Results are hypothetical and should not be relied upon as a complete financial plan. Fynnances does not hold any financial advisory licence and is not a registered investment adviser.
          </p>
        </div>
      </footer>

    </div>
  )
}