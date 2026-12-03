import React, { useRef, useState, useEffect } from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight, FlaskConical, Sliders, Cpu, BarChart3 } from 'lucide-react';
import { motion, useScroll } from 'framer-motion';

// Components
import SeamlessVideoBackground from '../components/Home/SeamlessVideoBackground';
import ShapVisualization from '../components/Home/ShapVisualization';
import ExperimentalFidelity from '../components/Home/ExperimentalFidelity';
import MaterialsShowcase from '../components/Home/MaterialsShowcase';
import CapabilitiesBento from '../components/Home/CapabilitiesBento';
import WorkflowWave from '../components/Home/WorkflowWave';

import './Home.css';

const fadeUp = {
  hidden: { opacity: 0, y: 30 },
  show: { opacity: 1, y: 0, transition: { type: 'spring', stiffness: 100, damping: 20 } }
};

const PIPELINE_STEPS = [
    {
    num: '01', title: 'Experimental Inputs', Icon: Sliders,
    desc: 'Describe your plant material, your solvent and how you want to run the reaction.',
    points: [
      'Biomass: cellulose, hemicellulose and lignin content, and particle size',
      'Solvent: the HBA and HBD you choose, and their molar ratio',
      'Process: temperature, reaction time and liquid-to-solid ratio',
    ],
    tags: ['Biomass', 'DES (HBA + HBD)', 'Temperature', 'Reaction time', 'Liquid-to-solid ratio', 'HBD:HBA ratio'],
  },
  {
    num: '02', title: 'AI Prediction Engine', Icon: Cpu,
    desc: 'Deep learning models learn how these inputs affect lignin removal. In our study, NODE gave the best blind-test result.',
    points: [
      'DNN is a standard deep neural network; TabNet picks important features step by step',
      'NODE learns tree-like decision rules with a neural network (blind-test R² 0.8726)',
      'NODE Augmented is NODE trained with about 10% extra synthetic data (R² 0.8335)',
    ],
    tags: ['DNN', 'TabNet', 'NODE', 'NODE Augmented'],
  },
  {
    num: '03', title: 'Explainable Results', Icon: BarChart3,
    desc: 'You get the predicted lignin removal, the best reaction time and a yield-vs-time curve.',
    points: [
      'Predicted lignin removal efficiency (%)',
      'Best reaction time from the yield-vs-time curve',
      'SHAP analysis shows which inputs matter most: HBD-pKa/pKb, LSR × LogR₀ and cellulose %',
    ],
    tags: ['Lignin removal %', 'Best time', 'Yield curve', 'SHAP'],
  },
  {
    num: '04', title: 'Physical Validation', Icon: FlaskConical,
    desc: 'Take the most promising conditions to the lab. Fewer trial-and-error runs.',
    points: [
      'Tested on blind-test data never used for training or model selection',
      'NODE: R² 0.8726 and MAE 0.0504 (about 5 percentage points)',
      'Predictions guide which conditions to test first; they do not replace lab experiments',
    ],
    tags: ['Promising conditions', 'Blind test', 'Lab trials'],
  },
];


export default function Home() {
  return (
    <div className="home-page">
      {/* SECTION 01: HERO */}
      {/* SECTION 01: HERO */}
      <section className="hero-section" style={{ position: 'relative', minHeight: '80vh', display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', overflow: 'hidden', marginTop: '-64px', backgroundColor: '#050E09', paddingTop: '12vh', paddingBottom: '150px' }}>
        
        {/* The Mountain Landscape Background */}
        <motion.div initial={{ opacity: 0 }} animate={{ opacity: 0.6 }} transition={{ duration: 0.8 }} style={{ position: 'absolute', inset: 0 }}>
          <SeamlessVideoBackground />
        </motion.div>
        
        {/* Soft Dark Emerald Overlay in the center for readability */}
        <div className="hero-soft-gradient"></div>

        {/* Simplified Scientific Visual Overlay */}
        <div className="hero-scientific-overlay">
          <svg className="hero-ode-curve" viewBox="0 0 1200 600" preserveAspectRatio="xMidYMid slice">
            <motion.path
              d="M -100,400 C 300,400 500,200 700,250 C 900,300 1000,100 1300,150"
              stroke="rgba(121, 214, 177, 0.15)"
              strokeWidth="1.5"
              fill="none"
              initial={{ pathLength: 0, opacity: 0 }}
              animate={{ pathLength: 1, opacity: 1 }}
              transition={{ duration: 2.5, ease: "easeOut", delay: 0.8 }}
            />
            {/* 3-5 Small particles */}
            <motion.circle r="2.5" fill="#79D6B1" filter="blur(0.5px)">
              <animateMotion dur="12s" repeatCount="indefinite" path="M -100,400 C 300,400 500,200 700,250 C 900,300 1000,100 1300,150" />
            </motion.circle>
            <motion.circle r="2" fill="#fff" filter="blur(0.5px)">
              <animateMotion dur="18s" repeatCount="indefinite" begin="4s" path="M -100,400 C 300,400 500,200 700,250 C 900,300 1000,100 1300,150" />
            </motion.circle>
            <motion.circle r="1.5" fill="#79D6B1" filter="blur(0.5px)">
              <animateMotion dur="15s" repeatCount="indefinite" begin="8s" path="M -100,400 C 300,400 500,200 700,250 C 900,300 1000,100 1300,150" />
            </motion.circle>

            {/* Very faint molecular structures */}
            <motion.g initial={{ opacity: 0 }} animate={{ opacity: 0.15 }} transition={{ duration: 1.5, delay: 0.5 }}>
              <circle cx="250" cy="180" r="3" fill="#79D6B1" />
              <circle cx="300" cy="140" r="2" fill="#79D6B1" />
              <line x1="250" y1="180" x2="300" y2="140" stroke="#79D6B1" strokeWidth="0.5" strokeDasharray="2 2" />
            </motion.g>
          </svg>
        </div>

        <main className="hero-content-centered" style={{ position: 'relative', zIndex: 10, width: '100%', maxWidth: '1100px', padding: '0 24px', textAlign: 'center' }}>
          
      

          <motion.h1 
            className="hero-main-title"
            initial={{ opacity: 0, y: 15 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5, delay: 0.3, ease: "easeOut" }}
          >
            <span style={{ display: 'block', color: '#F7F8F2' }}>Predicting Lignin Removal</span>
            <span style={{ display: 'block', color: '#79D6B1', fontStyle: 'italic' }}>with Explainable Deep Learning</span>
          </motion.h1>

          <motion.p 
            className="hero-research-desc"
            initial={{ opacity: 0, y: 15 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5, delay: 0.4, ease: "easeOut" }}
          >
           This platform uses deep learning models trained on published experimental data to predict how much lignin a deep eutectic solvent (DES) removes from biomass. NODE, our best model, reaches a blind-test R² of 0.8726, and SHAP analysis shows which inputs drive the prediction.
          </motion.p>

          <motion.div
            className="hero-secondary-statements"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ duration: 0.5, delay: 0.5 }}
          >
            <div className="hero-tech-stack">Deep Tabular Learning &middot; NODE &middot; SHAP Explainability</div>
            <div className="hero-decision-support">Computational screening and decision support for subsequent experimental validation.</div>
          </motion.div>

          <motion.div 
            className="hero-actions-container"
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5, delay: 0.6, ease: "easeOut" }}
          >
            <Link to="/about" className="hero-primary-cta">
              Explore the Research <ArrowRight size={20} className="cta-icon" />
            </Link>
          </motion.div>

        </main>
        
        {/* Soft transition gradient to the light section */}
        <div className="hero-to-light-transition"></div>
      </section>

      {/* --- ALL SECTIONS BELOW HERO (LIGHT THEME) --- */}
      <div className="light-page-wrapper">

      {/* HOW IT WORKS SECTION (LIGHT THEME) */}
      <section className="hiw-light-section">
        <div className="container" style={{ maxWidth: '1400px' }}>
          <motion.div
            className="hiw-light-header"
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, margin: "-50px" }}
            transition={{ duration: 0.6 }}
          >

            <h2>From Experimental Data to AI-Assisted Screening</h2>
            <p className="hiw-light-subtitle">Transform biomass, DES, and process conditions into explainable lignin-removal predictions.</p>
          </motion.div>

          <div className="hiw-flow">
  {PIPELINE_STEPS.map((s, i) => (
    <React.Fragment key={s.num}>
      <motion.div
        className="hiw-step"
        initial={{ opacity: 0, y: 20 }}
        whileInView={{ opacity: 1, y: 0 }}
        viewport={{ once: true, margin: '-50px' }}
        transition={{ delay: i * 0.15 }}
      >
        <div className="hiw-step-top">
          <span className="hiw-step-icon"><s.Icon size={20} /></span>
          <span className="hiw-step-num">{s.num}</span>
        </div>
        <h3>{s.title}</h3>
        <p>{s.desc}</p>
{s.points && (
  <ul className="hiw-step-points">
    {s.points.map((p) => <li key={p}>{p}</li>)}
  </ul>
)}
<div className="hiw-step-tags">
          {s.tags.map((t) => (
            <span key={t} className={s.highlight === t ? 'is-highlight' : ''}>
              {t}{s.highlight === t && <em>Research focus</em>}
            </span>
          ))}
        </div>
      </motion.div>
      {i < PIPELINE_STEPS.length - 1 && (
        <div className="hiw-step-arrow" aria-hidden="true"><ArrowRight size={18} /></div>
      )}
    </React.Fragment>
  ))}
</div>
        </div>
      </section>

      {/* SECTION 08: SUPPORTED MATERIALS */}
      <section className="materials-section">
        <div className="container">
          <motion.div
            initial="hidden"
            whileInView="show"
            viewport={{ once: true }}
            variants={fadeUp}
          >
            <div className="section-heading">
              {/* <span className="section-tag font-mono">DATABASE</span> */}
              <h2>Supported Feedstocks & Solvents</h2>
              <p>Predict lignin yield across a wide range of biomass sources and green solvents</p>
            </div>
          </motion.div>

          <motion.div
            className="materials-grid"
            style={{ display: 'block' }}
            initial="hidden"
            whileInView="show"
            viewport={{ once: true }}
            variants={fadeUp}
          >
            <MaterialsShowcase />
          </motion.div>
        </div>
      </section>

      {/* SECTION 09: CAPABILITIES */}
      <section className="capabilities-section">
        <div className="container">
          <motion.div
            initial="hidden"
            whileInView="show"
            viewport={{ once: true }}
            variants={fadeUp}
          >
            <div className="section-heading">
              <span className="section-tag font-mono">CAPABILITIES</span>
              <h2>End-to-End Research Suite</h2>
              <p>From raw parameter input to publication-ready analysis reports</p>
            </div>
          </motion.div>

          <motion.div
            initial="hidden"
            whileInView="show"
            viewport={{ once: true, margin: "-50px" }}
            variants={fadeUp}
          >
            <CapabilitiesBento />
          </motion.div>
        </div>
      </section>

      {/* SECTION 10: WORKFLOW */}
      <section className="workflow-section">
        <div className="container" style={{ maxWidth: '1200px' }}>
          <motion.div
            initial="hidden"
            whileInView="show"
            viewport={{ once: true }}
            variants={fadeUp}
          >
            <div className="section-heading" style={{ marginBottom: '20px' }}>
              <span className="section-tag font-mono">WORKFLOW</span>
              <h2>How It Works</h2>
              <p>An end-to-end pipeline from parameter selection to final prediction</p>
            </div>
          </motion.div>

          <motion.div
            initial="hidden"
            whileInView="show"
            viewport={{ once: true, margin: "-50px" }}
            variants={fadeUp}
          >
            <WorkflowWave />
          </motion.div>
        </div>
      </section>

      {/* CINEMATIC RESEARCH CONCLUSION */}
      <section className="cinematic-section">
        <div className="cinematic-bg-glow"></div>
        
        {/* Aesthetic Animated Background Orbs */}
        <div className="cinematic-orbs-container">
          <div className="orb orb-1"></div>
          <div className="orb orb-2"></div>
          <div className="orb orb-3"></div>
        </div>

        {/* Animated Background Layer */}
        <div className="cinematic-animation-layer">
          
          {/* Faint molecular/biomass structure on the far left */}
          <svg className="cinematic-biomass" viewBox="0 0 400 400">
            <motion.path
              d="M100,200 L150,120 L250,120 L300,200 L250,280 L150,280 Z"
              stroke="rgba(255, 255, 255, 0.03)"
              strokeWidth="2"
              fill="none"
              initial={{ opacity: 0, rotate: -5 }}
              whileInView={{ opacity: 1, rotate: 0 }}
              viewport={{ once: true }}
              transition={{ duration: 4 }}
            />
            <motion.path
              d="M250,280 L300,350 L400,350"
              stroke="rgba(255, 255, 255, 0.02)"
              strokeWidth="1.5"
              fill="none"
              initial={{ opacity: 0 }}
              whileInView={{ opacity: 1 }}
              viewport={{ once: true }}
              transition={{ duration: 4, delay: 1 }}
            />
            <motion.path
              d="M250,120 L300,50 L400,50"
              stroke="rgba(255, 255, 255, 0.02)"
              strokeWidth="1.5"
              fill="none"
              initial={{ opacity: 0 }}
              whileInView={{ opacity: 1 }}
              viewport={{ once: true }}
              transition={{ duration: 4, delay: 1 }}
            />
          </svg>

          {/* Foreground layer: Neural ODE Continuous Curve */}
          <svg className="cinematic-curve" viewBox="0 0 1200 400" preserveAspectRatio="xMidYMid slice">
            <motion.path
              className="ode-line"
              d="M -100,350 C 300,350 400,100 700,150 C 900,180 1000,100 1300,120"
              initial={{ strokeDashoffset: 3000 }}
              whileInView={{ strokeDashoffset: 0 }}
              viewport={{ once: true, margin: "-100px" }}
              transition={{ duration: 5, ease: "easeInOut" }}
            />
          </svg>
        </div>

        <div className="cinematic-content">
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            transition={{ duration: 1, ease: "easeOut" }}
          >
            <span className="cinematic-label">The Idea</span>
          </motion.div>

          <motion.h2 
            className="cinematic-quote"
            initial={{ opacity: 0, filter: "blur(10px)", y: 20 }}
            whileInView={{ opacity: 1, filter: "blur(0px)", y: 0 }}
            viewport={{ once: true }}
            transition={{ duration: 1.5, delay: 0.3, ease: "easeOut" }}
          >
            "From <span className="highlight-emerald">experimental observations</span> to intelligent predictions, we use <span className="highlight-emerald">AI</span> to explore <span className="highlight-emerald">chemistry continuously</span> — not to replace the laboratory, but to make the <span className="highlight-emerald">next experiment</span> more informed."
          </motion.h2>

          <motion.p 
            className="cinematic-supporting"
            initial={{ opacity: 0, y: 15 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            transition={{ duration: 1, delay: 0.9, ease: "easeOut" }}
          >
            Lignin removal is shaped by interacting biomass, solvent, and process variables. Our framework connects those observations with Deep Tabular Learning (including NODE) and SHAP-based Explainable AI to support computational screening and experimental validation.
          </motion.p>

          <motion.div
            initial={{ opacity: 0, y: 15 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            transition={{ duration: 1, delay: 1.2, ease: "easeOut" }}
          >
            <Link to="/predict" className="cinematic-cta">
              Explore the Prediction Engine <ArrowRight size={20} className="cta-arrow-icon" />
            </Link>
            <span className="cinematic-cta-sub">From experimental inputs to AI-assisted lignin-removal prediction.</span>
          </motion.div>

          
        </div>
      </section>

      </div>
    </div>
  );
}