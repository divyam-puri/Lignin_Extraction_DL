import FrameworkPipelineSection from "../components/FrameworkPipelineSection";
import React, { useRef, useEffect, useState } from 'react';
import { motion, useInView } from 'framer-motion';
import { Link } from 'react-router-dom';
import { 
  ArrowRight, ArrowDown, Activity, Layers, Zap, Database, Brain, Network, BarChart3, 
  Search, Lock, CheckCircle, Clock, ShieldCheck, Microscope, Cpu, FlaskConical, Target, Settings2, Sliders, TrendingUp, Sparkles, BrainCircuit, Terminal, Table, Grid, Filter, GitBranch, LineChart, Code, Boxes, GraduationCap, BookOpen, Atom, TestTubes, User, Share2, Workflow, Mail
} from 'lucide-react';
import { GithubLogo, LinkedinLogo } from '@phosphor-icons/react';
import './About.css';

// --- Helper: CountUp Animation ---
const CountUp = ({ end, decimals = 0, duration = 2, prefix = '', suffix = '' }) => {
  const [count, setCount] = useState(0);
  const nodeRef = useRef(null);
  const inView = useInView(nodeRef, { once: true, margin: "0px 0px -50px 0px" });

  useEffect(() => {
    if (!inView) return;
    let startTime;
    let animationFrame;
    const animate = (timestamp) => {
      if (!startTime) startTime = timestamp;
      const progress = Math.min((timestamp - startTime) / (duration * 1000), 1);
      const easeOut = 1 - Math.pow(1 - progress, 4);
      setCount(end * easeOut);
      if (progress < 1) animationFrame = requestAnimationFrame(animate);
      else setCount(end);
    };
    animationFrame = requestAnimationFrame(animate);
    return () => cancelAnimationFrame(animationFrame);
  }, [end, duration, inView]);

  return <span ref={nodeRef}>{prefix}{count.toFixed(decimals)}{suffix}</span>;
};

// --- Data Objects ---




const needAnalysisContent = (
  <ul className="matter-list">
    <li>Lignin is the tough part of plant biomass. It makes it hard to turn biomass into <strong>biofuels and chemicals</strong>.</li>
    <li><strong>Lignin removal</strong> depends on many linked factors: temperature, reaction time, <strong>liquid-to-solid ratio (LSR)</strong>, <strong>HBD:HBA ratio</strong>, biomass type, and solvent properties.</li>
    <li>Finding the best conditions by repeating lab experiments takes a lot of time and money.</li>
    <li>Earlier studies mostly used <strong>traditional machine learning</strong>. Newer deep learning models for tabular data were rarely tested on this problem.</li>
  </ul>
);

const innovationContent = (
  <ul className="matter-list">
    <li>Four deep learning models (<strong>DNN</strong>, <strong>TabNet</strong>, <strong>FT-Transformer</strong>, and <strong>NODE</strong>) are compared using the same data and the same rules.</li>
    <li><strong>NODE</strong> learns tree-like decision rules, which suits small tables of lab data.</li>
    <li><strong>Optuna</strong> tunes the model settings, and the five best models are averaged for steadier predictions.</li>
    <li>Blind-test data is kept apart from training, so the scores are not inflated.</li>
    <li><strong>SHAP</strong> shows how much each input contributes to a prediction.</li>
  </ul>
);

const findingsContent = (
  <ul className="matter-list">
    <li><strong>NODE</strong> gave the best blind-test result: R² of 0.8726 and MAE of 0.0504.</li>
    <li>This is higher than the published <strong>XGBoost</strong> result (R² of 0.8034) on the same dataset.</li>
    <li><strong>SHAP</strong> found <strong>HBD-pKa/pKb</strong> (acidity/basicity of the hydrogen bond donor) to be the most influential descriptor.</li>
    <li>The process severity term <strong>LSR × log R₀</strong> and the biomass composition also had a strong effect.</li>
    <li>DNN also did well, while TabNet and FT-Transformer scored lower, probably because the dataset is small.</li>
  </ul>
);


const workflow = [
  { id: '01', title: 'Experimental Data', desc: 'Biomass characteristics\nDES properties\nProcess parameters', icon: FlaskConical },
  { id: '02', title: 'Data Engineering', desc: 'Data cleaning\nMissing-value handling\nFeature transformation\nScaling / encoding', icon: Settings2 },
  { id: '03', title: 'Feature Engineering', desc: 'Raw + engineered variables\nMolecular descriptors\nProcess interactions', icon: Network },
  { id: '04', title: 'Deep Learning', desc: 'DNN\nTabNet\nNODE\nNODE Augmented', icon: BrainCircuit },
  { id: '05', title: 'Optimization', desc: 'Hyperparameter tuning\nModel selection', icon: Sliders },
  { id: '06', title: 'Prediction', desc: 'Lignin removal efficiency\nR² / MAE / RMSE', icon: TrendingUp },
  { id: '07', title: 'Explainability', desc: 'SHAP\nGlobal feature importance\nLocal prediction interpretation', icon: Sparkles },
  { id: '08', title: 'Validation', desc: 'Independent blind-test evaluation', icon: ShieldCheck },
];

const techStack = [
  { name: 'Python', desc: 'Core programming language.' },
  { name: 'Pandas', desc: 'Data manipulation and analysis.' },
  { name: 'NumPy', desc: 'Numerical computing.' },
  { name: 'Scikit-learn', desc: 'Machine learning utilities.' },
  { name: 'PyTorch', desc: 'Deep-learning implementation and training.' },
  { name: 'XGBoost', desc: 'Tree-based benchmark modeling.' },
  { name: 'DNN', desc: 'Deep Neural Network architecture.' },
  { name: 'TabNet', desc: 'Attentive tabular learning.' },
  { name: 'NODE Augmented', desc: 'Enhanced NODE with Synthetic Data.' },
  { name: 'NODE', desc: 'Neural Oblivious Decision Ensembles.' },
  { name: 'Optuna', desc: 'Hyperparameter optimization.' },
  { name: 'SHAP', desc: 'Model explainability.' },
  { name: 'Matplotlib', desc: 'Scientific plotting and visualization.' },
  { name: 'MongoDB Atlas', desc: 'Proposed cloud-based storage for heterogeneous chemical information.' }
];

const projectPhases = [
  {
    phase: "Phase I",
    months: "Months 0\u20132",
    name: "Identification & Formulation",
    status: "Completed",
    activities: [
      { name: "Literature Survey & Requirement Gathering", start: 0, end: 2 },
      { name: "Project Scope Definition", start: 0, end: 2 }
    ]
  },
  {
    phase: "Phase II",
    months: "Months 0\u20135",
    name: "Data Engineering",
    status: "Completed",
    activities: [
      { name: "Data Collection, Cleaning, and Migration", start: 0, end: 2 },
      { name: "MongoDB Atlas Integration & Normalization", start: 3, end: 5 }
    ]
  },
  {
    phase: "Phase III",
    months: "Months 5\u20137",
    name: "Deep Learning Development",
    status: "Completed",
    activities: [
      { name: "Architecture Design (Neural Network/TabNet)", start: 5, end: 7 },
      { name: "Model Implementation & Core Training", start: 5, end: 7 }
    ]
  },
  {
    phase: "Phase IV",
    months: "Months 7\u20139",
    name: "XAI & Refinement",
    status: "Completed",
    activities: [
      { name: "Hyperparameter Tuning & Optimization", start: 7, end: 9 },
      { name: "SHAP Implementation & Interpretability", start: 7, end: 9 }
    ]
  },
  {
    phase: "Phase V",
    months: "Months 8\u201311",
    name: "Evaluation",
    status: "Completed",
    activities: [
      { name: "Results Evaluation & Comparative Analysis", start: 8, end: 11 },
      { name: "Model Validation on Blind Test Set", start: 8, end: 11 }
    ]
  },
  {
    phase: "Phase VI",
    months: "Months 11\u201312",
    name: "Documentation",
    status: "Completed",
    activities: [
      { name: "Interim Report and Mid-term Evaluation", start: 11, end: 12 },
      { name: "Final Report Compilation & Final Presentation", start: 11, end: 12 }
    ]
  }
];

const completedPhases = projectPhases.filter(p => p.status === "Completed").length;
const phasesStatusText =
  completedPhases === projectPhases.length
    ? `All ${projectPhases.length} Phases Completed`
    : `${completedPhases} Complete, ${projectPhases.length - completedPhases} In Progress`;

const faculty = [
  { name: 'Dr. Sumit Bansal', role: 'Assistant Professor' },
  { name: 'Dr. Palika Chopra', role: 'Assistant Professor' }
];

const team = ['Daksh Sharma', 'Divyam Puri', 'Krish Gupta', 'Lavish Arora', 'Lavkush Vashistha'];

const researchTeam = [
  {
    name: 'Daksh Sharma',
    role: 'Research Team Member',
    email: 'dsharma60_be24@thapar.edu',
    github: 'https://github.com/GENKERFORT',
    linkedin: 'https://www.linkedin.com/in/daksh-sharma-1513a5372/',
    image: '/team/daksh-sharma.png'
  },
  {
    name: 'Divyam Puri',
    role: 'Research Team Member',
    email: 'dpuri60_be24@thapar.edu',
    github: 'https://github.com/divyam-puri',
    linkedin: 'https://www.linkedin.com/in/divyampuri/',
    image: '/team/divyam-puri.png',
    position: 'center 15%'
  },
  {
    name: 'Krish Gupta',
    role: 'Research Team Member',
    email: 'kgupta60_be24@thapar.edu',
    github: 'https://github.com/krishgupta-5/',
    linkedin: 'https://www.linkedin.com/in/krishgupta5/',
    image: '/team/krish-gupta.png'
  },
  {
    name: 'Lavkush Vashistha',
    role: 'Research Team Member',
    email: 'lvashistha60_be24@thapar.edu',
    github: 'https://github.com/lavkush2336',
    linkedin: 'https://www.linkedin.com/in/lavkushvashistha/',
    image: '/team/lavkush-vashistha.jpg'
  }
];

const influentialInputs = [
  { rank: 1, name: 'HBD-pKa/pKb',    group: 'Solvent',           note: 'How acidic or basic the hydrogen-bond donor chemical is.' },
  { rank: 2, name: 'LSR × log R₀',   group: 'Process',           note: 'How much solvent is used, combined with how harsh the treatment is.' },
  { rank: 3, name: 'Cellulose %',    group: 'Biomass',           note: 'How much cellulose the raw biomass contains.' },
  { rank: 4, name: 'log R₀',         group: 'Process',           note: 'One number that combines temperature and time into treatment harshness.' },
  { rank: 5, name: 'Ratio × log R₀', group: 'Solvent + Process', note: 'The HBD : HBA mixing ratio combined with treatment harshness.' },
];

const ExplainableAISection = () => {
  return (
    <section className="sec-light py-20 shap-section">
      <div className="about-container">
        <h2 className="section-title">Explainable AI Using SHAP</h2>
        <p className="section-subtitle">
          SHAP is a method that shows how much each input pushed the model's prediction up or down.
          This tells us what the model relies on, not just what it predicts.
        </p>

        <motion.div
          className="shap-panel"
          initial={{opacity:0, y:20}}
          whileInView={{opacity:1, y:0}}
          viewport={{once:true}}
        >
          <div className="sp-header">
            <h3>What Drives Lignin Removal?</h3>
            <p>The inputs the model relied on most, as found in our SHAP analysis.</p>
          </div>

          <ol className="inf-list">
            {influentialInputs.map((f, i) => (
              <motion.li
                key={f.name}
                className="inf-row"
                initial={{ opacity: 0, x: -30 }}
                whileInView={{ opacity: 1, x: 0 }}
                viewport={{ once: true }}
                transition={{ duration: 0.5, delay: i * 0.1 }}
                whileHover={{ x: 8, transition: { duration: 0.2 } }}
              >
                <span className="inf-rank">{f.rank}</span>
                <div className="inf-main">
                  <div className="inf-name">{f.name}</div>
                  <div className="inf-note">{f.note}</div>
                </div>
                <span className="inf-group">{f.group}</span>
              </motion.li>
            ))}
          </ol>
        </motion.div>

        <div className="learned-section">
          <h3 className="learned-title">What the Model Learned</h3>
          <div className="learned-grid">
            <motion.div className="learned-card" initial={{opacity:0, y:20}} whileInView={{opacity:1, y:0}} viewport={{once:true}}>
              <div className="lc-header">
                <h4>HBD-pKa/pKb</h4>
                <span className="lc-badge">Most Influential Input</span>
              </div>
              <p>
                The HBD (hydrogen bond donor) is one of the two chemicals that make up the solvent.
                pKa/pKb tells us how acidic or basic that chemical is. In simple words, it affects how
                well the solvent can loosen lignin and pull it out of the biomass. The model depended
                on this input more than any other, so choosing the right donor chemical matters a lot.
              </p>
            </motion.div>

            <motion.div className="learned-card" initial={{opacity:0, y:20}} whileInView={{opacity:1, y:0}} viewport={{once:true}} transition={{delay:0.2}}>
              <div className="lc-header">
                <h4>LSR × log R₀</h4>
                <span className="lc-badge">Key Combined Input</span>
              </div>
              <p>
                LSR is the liquid-to-solid ratio, meaning how much solvent is used for each unit of
                biomass. log R₀ is a "severity" score that combines temperature and time into a single
                number showing how harsh the treatment is. Multiplying them lets the model see how the
                amount of solvent and the strength of the treatment work together.
              </p>
            </motion.div>
          </div>
        </div>
      </div>
    </section>
  );
};

// --- Main Component ---
export default function About() {
  const heroRef = useRef(null);
  const handleMouseMove = (e) => {
    if (!heroRef.current) return;
    const { left, top } = heroRef.current.getBoundingClientRect();
    const x = e.clientX - left;
    const y = e.clientY - top;
    heroRef.current.style.setProperty("--mx", `${x}px`);
    heroRef.current.style.setProperty("--my", `${y}px`);
  };

  return (
    <div className="about-wrapper">
      
      {/* 1. HERO SECTION */}
      <section 
        className="sec-dark hero-sec-premium" 
        ref={heroRef}
        onMouseMove={handleMouseMove}
      >
        {/* Dynamic scientific grid (cursor reactive) */}
        <div className="hero-grid-premium"></div>
        
        {/* Cursor spotlight layer */}
        <div className="hero-spotlight-layer"></div>

        {/* Subtle Molecular Structures in the far background */}
        <div className="hero-molecular-bg">
          <svg viewBox="0 0 1000 600" preserveAspectRatio="xMidYMid slice" className="mol-svg">
            {/* Extremely subtle connected nodes */}
            <g className="mol-group g1">
               <circle cx="200" cy="150" r="3" />
               <circle cx="280" cy="220" r="2" />
               <line x1="200" y1="150" x2="280" y2="220" />
               <circle cx="240" cy="300" r="4" />
               <line x1="280" y1="220" x2="240" y2="300" />
            </g>
            <g className="mol-group g2">
               <circle cx="800" cy="100" r="4" />
               <circle cx="850" cy="180" r="2" />
               <line x1="800" y1="100" x2="850" y2="180" />
            </g>
          </svg>
        </div>

        {/* Neural ODE subtle curve with particles */}
        <div className="hero-ode-bg">
           <svg viewBox="0 0 1200 600" preserveAspectRatio="xMidYMid slice">
              <motion.path 
                className="ode-subtle-path"
                d="M -100,450 C 300,500 500,200 800,250 C 1000,300 1100,100 1300,150" 
                initial={{ pathLength: 0, opacity: 0 }}
                animate={{ pathLength: 1, opacity: 0.15 }}
                transition={{ duration: 3, ease: "easeOut", delay: 0.5 }}
              />
              <circle r="2" className="ode-subtle-particle">
                <animateMotion dur="25s" repeatCount="indefinite" path="M -100,450 C 300,500 500,200 800,250 C 1000,300 1100,100 1300,150" />
              </circle>
              <circle r="1.5" className="ode-subtle-particle">
                <animateMotion dur="35s" repeatCount="indefinite" begin="10s" path="M -100,450 C 300,500 500,200 800,250 C 1000,300 1100,100 1300,150" />
              </circle>
           </svg>
        </div>

        {/* Main Content Area */}
        <div className="about-container hero-content-premium">
          <motion.h1 
            className="hero-title-premium" 
            initial={{opacity:0, y:15}} 
            animate={{opacity:1, y:0}} 
            transition={{duration: 0.6, delay: 0.2}}
          >
           Predicting Lignin Removal <br/><span className="continuous-highlight">with Explainable Deep Learning</span>
          </motion.h1>
          
          <motion.p 
            className="hero-desc-premium" 
            initial={{opacity:0, y:15}} 
            animate={{opacity:1, y:0}} 
            transition={{duration: 0.6, delay: 0.3}}
          >
          A research platform that compares deep learning models, including NODE, to predict how much lignin is removed from biomass by deep eutectic solvents. SHAP analysis shows which inputs drive each result.
          </motion.p>
          
          <motion.div 
            className="hero-metrics-premium" 
            initial={{opacity:0, y:15}} 
            animate={{opacity:1, y:0}} 
            transition={{duration: 0.6, delay: 0.4}}
          >
            <div className="h-metric-premium">
              <span className="h-metric-val"><CountUp end={0.8726} decimals={4} /></span>
              <span className="h-metric-lbl">Blind-Test R²</span>
            </div>
            <div className="h-metric-premium">
              <span className="h-metric-val"><CountUp end={467} /></span>
              <span className="h-metric-lbl">Experimental Samples</span>
            </div>
            <div className="h-metric-premium">
              <span className="h-metric-val"><CountUp end={33} /></span>
              <span className="h-metric-lbl">Raw + Engineered Features</span>
            </div>
            <div className="h-metric-premium">
              <span className="h-metric-val"><CountUp end={0.0504} decimals={4} /></span>
              <span className="h-metric-lbl">Blind-Test MAE</span>
            </div>
          </motion.div>

          <motion.div 
            className="hero-btns-premium" 
            initial={{opacity:0, y:15}} 
            animate={{opacity:1, y:0}} 
            transition={{duration: 0.6, delay: 0.5}}
          >
            <Link to="/predict" className="btn-pri-premium">
              Prediction <ArrowRight className="btn-arrow" size={18}/>
            </Link>
            <a href="#methodology" className="btn-sec-premium">View Research Methodology</a>
          </motion.div>
        </div>
      </section>

     
  

      {/* 3. WHY THIS RESEARCH MATTERS */}
      <section className="sec-light py-20">
        <div className="about-container">
          <h2 className="section-title text-center" style={{textAlign: 'center', marginBottom: '4rem'}}>Why This Research Matters</h2>
          <div className="matters-grid">
            <motion.div className="matter-card" initial={{opacity:0, y:20}} whileInView={{opacity:1, y:0}} viewport={{once:true}}>
              <h3 className="matter-title">Need Analysis</h3>
              {needAnalysisContent}
            </motion.div>
            <motion.div className="matter-card" initial={{opacity:0, y:20}} whileInView={{opacity:1, y:0}} viewport={{once:true}} transition={{delay:0.1}}>
              <h3 className="matter-title">The Innovation</h3>
              {innovationContent}
            </motion.div>
            <motion.div className="matter-card" initial={{opacity:0, y:20}} whileInView={{opacity:1, y:0}} viewport={{once:true}} transition={{delay:0.2}}>
              <h3 className="matter-title">Key Findings</h3>
              {findingsContent}
            </motion.div>
          </div>
        </div>
      </section>

      
      {/* 5. ABOUT THE MODEL */}
      <section className="sec-light py-20 node-section">
        <div className="about-container">
          <span className="section-eyebrow">The Prediction Model</span>
          <h2 className="section-title">How Our NODE Model Predicts Lignin Removal?</h2>
          <p className="section-subtitle">
            NODE was the best of the four deep learning models we tested. It reads the experiment
            settings and predicts how much lignin the solvent will remove.
          </p>

          <div className="nm-steps">
            <motion.div className="nm-step" initial={{opacity:0, y:20}} whileInView={{opacity:1, y:0}} viewport={{once:true}} whileHover={{ y: -8, transition: { duration: 0.25 } }}>
              <span className="nm-step-num">1</span>
              <h3>Inputs</h3>
              <p>Biomass composition, solvent (HBD and HBA) properties, and process settings such as temperature, time and liquid-to-solid ratio.</p>
            </motion.div>

            <div className="nm-arrow" aria-hidden="true">→</div>

            <motion.div className="nm-step nm-step-main" initial={{opacity:0, y:20}} whileInView={{opacity:1, y:0}} viewport={{once:true}} transition={{delay:0.15}} whileHover={{ y: -8, transition: { duration: 0.25 } }}>
              <span className="nm-step-num">2</span>
              <h3>NODE Model</h3>
              <p>A neural network that refines the information step by step, learning how all the inputs work together.</p>
            </motion.div>

            <div className="nm-arrow" aria-hidden="true">→</div>

            <motion.div className="nm-step" initial={{opacity:0, y:20}} whileInView={{opacity:1, y:0}} viewport={{once:true}} transition={{delay:0.3}} whileHover={{ y: -8, transition: { duration: 0.25 } }}>
              <span className="nm-step-num">3</span>
              <h3>Prediction</h3>
              <p>The expected lignin removal efficiency for that experiment.</p>
            </motion.div>
          </div>

          <div className="nm-stats">
            <div className="nm-stat">
              <div className="nm-stat-value">0.8726</div>
              <div className="nm-stat-label">Blind-test R²<br/>(NODE)</div>
            </div>
            <div className="nm-stat">
              <div className="nm-stat-value">0.0504</div>
              <div className="nm-stat-label">Mean absolute error<br/>(about 5 percentage points)</div>
            </div>
            <div className="nm-stat">
              <div className="nm-stat-value">0.8034</div>
              <div className="nm-stat-label">Published XGBoost R²<br/>(literature benchmark)</div>
            </div>
          </div>

          {/* <motion.div className="ode-explanation" initial={{opacity:0, y:20}} whileInView={{opacity:1, y:0}} viewport={{once:true}}>
            Lignin removal depends on many things at the same time: the type of biomass, the solvent
            chemistry, the temperature and the reaction time. NODE is good at learning these combined,
            non-linear effects. It was tested on blind-test data that was never used during training.
          </motion.div> */}
        </div>
      </section>

      {/* 7. EXPLAINABLE AI */}
      <ExplainableAISection />

      

      {/* REDESIGNED FRAMEWORK PIPELINE */}
      <FrameworkPipelineSection />

      

      {/* 13. TIMELINE */}
        <section className="sec-light py-20" style={{background: "#F7F8F5", paddingBottom: "1rem"}}>
          <div className="about-container">
            <h2 className="section-title text-center" style={{textAlign:"center", marginBottom: "1.5rem"}}>Project Timeline</h2>
            
            {/* Timeline Summary Box */}
            <div style={{ display: "flex", justifyContent: "center", gap: "2rem", flexWrap: "wrap", marginBottom: "4rem", background: "#FFFFFF", padding: "1.5rem 2rem", borderRadius: "12px", border: "1px solid #E2E8F0", boxShadow: "0 4px 15px rgba(0,0,0,0.03)", maxWidth: "1000px", margin: "0 auto 4rem auto" }}>
              <div style={{ textAlign: "center", flex: 1 }}>
                <div style={{ fontSize: "0.8rem", color: "#64748B", textTransform: "uppercase", letterSpacing: "0.05em", marginBottom: "0.25rem" }}>Project Duration</div>
                <div style={{ fontSize: "1.2rem", fontWeight: 700, color: "#0F172A" }}>12 Months</div>
              </div>
              <div style={{ width: "1px", background: "#E2E8F0" }}></div>
              <div style={{ textAlign: "center", flex: 1 }}>
                <div style={{ fontSize: "0.8rem", color: "#64748B", textTransform: "uppercase", letterSpacing: "0.05em", marginBottom: "0.25rem" }}>Total Phases</div>
                <div style={{ fontSize: "1.2rem", fontWeight: 700, color: "#0F172A" }}>{projectPhases.length}</div>
              </div>
              <div style={{ width: "1px", background: "#E2E8F0" }}></div>
              <div style={{ textAlign: "center", flex: 1 }}>
                <div style={{ fontSize: "0.8rem", color: "#64748B", textTransform: "uppercase", letterSpacing: "0.05em", marginBottom: "0.25rem" }}>Timeline Range</div>
                <div style={{ fontSize: "1.2rem", fontWeight: 700, color: "#0F172A" }}>0–12 Months</div>
              </div>
              <div style={{ width: "1px", background: "#E2E8F0" }}></div>
              <div style={{ textAlign: "center", flex: 1 }}>
                <div style={{ fontSize: "0.8rem", color: "#64748B", textTransform: "uppercase", letterSpacing: "0.05em", marginBottom: "0.25rem" }}>Status Overview</div>
                <div style={{ fontSize: "1.2rem", fontWeight: 700, color: "#10B981" }}>{phasesStatusText}</div>
              </div>
            </div>
            
            <div className="timeline-track">
              {projectPhases.map((t, i) => (
                <motion.div key={i} className="tl-item" initial={{opacity:0, x:-20}} whileInView={{opacity:1, x:0}} viewport={{once:true, margin:"-50px"}}>
                  <div className={"tl-icon" + (t.status === "In Progress" ? " in-progress" : "")}>
                    {t.status === "Completed" ? <CheckCircle size={20}/> : <Clock size={20}/>}
                  </div>
                  <div className="tl-content" style={{ borderTop: t.status === "In Progress" ? "3px solid #EAB308" : "3px solid #10B981" }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: "1.5rem", flexWrap: "wrap", gap: "1rem" }}>
                      <div>
                        <div className="tl-phase" style={{ background: t.status === "In Progress" ? "#FEF9C3" : "#ECFDF5", color: t.status === "In Progress" ? "#CA8A04" : "#059669", marginBottom: "0.5rem" }}>{t.phase} &middot; {t.months}</div>
                        <h4 style={{fontSize:"1.4rem", fontWeight:700, color:"#0F172A", margin:0}}>{t.name}</h4>
                      </div>
                      <div style={{ padding: "4px 12px", borderRadius: "100px", fontSize: "0.75rem", fontWeight: 700, background: t.status === "Completed" ? "#ECFDF5" : "#FEF9C3", color: t.status === "Completed" ? "#059669" : "#CA8A04", border: t.status === "Completed" ? "1px solid #A7F3D0" : "1px solid #FEF08A" }}>
                        {t.status}
                      </div>
                    </div>
                    
                    <div style={{ background: "#F8FAFC", borderRadius: "8px", padding: "1.5rem", border: "1px solid #E2E8F0" }}>
                      <div style={{ display: "grid", gridTemplateColumns: "1fr 3fr", gap: "1rem", marginBottom: "1rem" }}>
                        <div style={{ fontSize: "0.75rem", fontWeight: 700, color: "#64748B", textTransform: "uppercase" }}>Activity</div>
                        <div style={{ display: "grid", gridTemplateColumns: "repeat(12, 1fr)", position: "relative" }}>
                          {[0,1,2,3,4,5,6,7,8,9,10,11,12].map(n => (
                            <div key={n} style={{ position: "absolute", left: (n/12)*100 + "%", transform: "translateX(-50%)", fontSize: "0.65rem", fontWeight: 700, color: "#94A3B8" }}>{n}</div>
                          ))}
                        </div>
                      </div>
                      
                      <div style={{ display: "flex", flexDirection: "column", gap: "0.75rem", marginTop: "1rem" }}>
                        {t.activities.map((act, actIdx) => (
                          <div key={actIdx} style={{ display: "grid", gridTemplateColumns: "1fr 3fr", gap: "1rem", alignItems: "center" }}>
                            <div style={{ fontSize: "0.85rem", color: "#334155", fontWeight: 500, lineHeight: 1.3 }}>{act.name}</div>
                            
                            <div style={{ display: "grid", gridTemplateColumns: "repeat(12, 1fr)", height: "16px", background: "#F1F5F9", borderRadius: "4px", position: "relative" }}>
                              {[1,2,3,4,5,6,7,8,9,10,11].map(n => (
                                <div key={n} style={{ position: "absolute", left: (n/12)*100 + "%", top: 0, bottom: 0, width: "1px", background: "#E2E8F0" }}></div>
                              ))}
                              <div style={{ 
                                gridColumn: (act.start + 1) + " / " + (act.end + 1), 
                                background: (act.status === "Completed" || (!act.status && t.status === "Completed")) ? "#10B981" : "#EF4444", 
                                borderRadius: "4px",
                                height: "100%",
                                zIndex: 2
                              }}></div>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                </motion.div>
              ))}
            </div>
          </div>
        </section>

      
    {/* 14. TEAM */}
      <section className="sec-dark team-dark py-20 relative overflow-hidden">
        <div className="fr-bg"></div>
        <div className="about-container relative z-10">
          <span className="section-eyebrow text-center" style={{display:'block', textAlign:'center'}}>THE PEOPLE</span>
          <h2 className="section-title text-center" style={{textAlign:'center', marginBottom:'1rem'}}>Our Team <span className="amp">&amp;</span> Faculties</h2>
          <p className="text-center team-subtitle" style={{textAlign:'center', marginBottom:'5rem', fontSize:'1.05rem', lineHeight:1.6}}>
            Computer Science and Engineering Department <br/>
            Thapar Institute of Engineering and Technology, Patiala
          </p>

          <div className="faculty-section">
             <h3 className="team-section-title">Faculty Mentors</h3>
             <div className="faculty-grid">
               
               <motion.div className="faculty-card" initial={{opacity:0, y:20}} whileInView={{opacity:1, y:0}} viewport={{once:true}}>
                 <div className="fc-icon-wrapper" style={{ overflow: "hidden", padding: 0 }}>
                     <img src="https://csed.thapar.edu/files/microfaculty/21/173648460217364846021740.jpg" alt="Dr. Sumit Bansal" style={{ width: "100%", height: "100%", objectFit: "cover" }} />
                   </div>
                   <div className="fc-badge">Faculty Mentor</div>
                   <h4 className="fc-name">Dr. Sumit Bansal</h4>
                   <p className="fc-role">Assistant Professor</p>
                   <a href="mailto:sumitbansal@pau.edu" className="email-link"><Mail size={14} /> sumitbansal@pau.edu</a>
               </motion.div>

               <motion.div className="faculty-card" initial={{opacity:0, y:20}} whileInView={{opacity:1, y:0}} viewport={{once:true}} transition={{delay:0.1}}>
                 <div className="fc-icon-wrapper" style={{ overflow: "hidden", padding: 0 }}>
                     <img src="https://csed.thapar.edu/files/microfaculty/21/17307850041001.jpg" alt="Dr. Palika Chopra" style={{ width: "100%", height: "100%", objectFit: "cover" }} />
                   </div>
                   <div className="fc-badge">Faculty Mentor</div>
                   <h4 className="fc-name">Dr. Palika Chopra</h4>
                   <p className="fc-role">Assistant Professor</p>
                   <a href="mailto:palika.chopra@thapar.edu" className="email-link"><Mail size={14} /> palika.chopra@thapar.edu</a>
               </motion.div>

             </div>
          </div>
          
          <div className="network-flow">
            <div className="nf-line"></div>
            <div className="nf-node"></div>
          </div>

          <div className="research-team-section">
             <div style={{textAlign:'center', marginBottom:'3rem'}}>
               <h3 className="team-section-title" style={{marginBottom:'0.5rem'}}>Research Team</h3>
               <p className="team-subtitle" style={{fontSize:'0.95rem'}}>Student researchers contributing to the AI-powered lignin extraction research platform.</p>
             </div>
             
             <div className="student-grid">
               {researchTeam.map((member, idx) => (
                 <motion.div 
                   key={member.name}
                   className="student-card" 
                   initial={{opacity:0, y:20}} 
                   whileInView={{opacity:1, y:0}} 
                   viewport={{once:true}} 
                   transition={{delay: 0.2 + idx * 0.1}}
                 >
                   <div className={"sc-icon-wrapper" + (member.image ? " has-photo" : "")} style={member.image ? { overflow: "hidden", padding: 0 } : {}}>
                     {member.image ? (
                       <img 
                         src={member.image} 
                         alt={member.name} 
                         style={{ 
                           width: "100%", 
                           height: "100%", 
                           objectFit: "cover", 
                           objectPosition: member.position || "center",
                           display: "block" 
                         }} 
                       />
                     ) : (
                       <User size={32} strokeWidth={1.5}/>
                     )}
                   </div>
                   <h4 className="sc-name">{member.name}</h4>
                   <div className="sc-line"></div>
                   <p className="sc-role">{member.role}</p>
                   <a href={`mailto:${member.email}`} className="email-link">
                     <Mail size={14} /> {member.email}
                   </a>
                   <div className="sc-social-links">
                     <a href={member.github} target="_blank" rel="noopener noreferrer" className="sc-social-link" aria-label={`${member.name} on GitHub`} title="GitHub">
                       <GithubLogo size={18} weight="fill" />
                     </a>
                     <a href={member.linkedin} target="_blank" rel="noopener noreferrer" className="sc-social-link" aria-label={`${member.name} on LinkedIn`} title="LinkedIn">
                       <LinkedinLogo size={18} weight="fill" />
                     </a>
                   </div>
                 </motion.div>
               ))}
             </div>
            </div>
          </div>
        </section>


    </div>
  );
}