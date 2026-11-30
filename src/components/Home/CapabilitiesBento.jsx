import {
  BarChart3, Zap, Sliders, GitCompareArrows, FileDown, Layers, Code2,
} from 'lucide-react';
import './CapabilitiesBento.css';

export default function CapabilitiesBento() {
  return (
    <div className="bento-container">
      <div className="bento-grid">

        {/* 1. Yield-vs-time curves */}
        <div className="bento-card bento-wide has-visual card-kinetic">
          <div className="bento-bg-gradient color-rose" />
          <div className="bento-content">
            <div className="bento-header">
              <div className="bento-icon color-rose"><BarChart3 size={22} /></div>
              <h3>Yield-vs-Time Curves</h3>
            </div>
            <p>
              Every prediction comes with a curve showing how much lignin is removed as the
              reaction runs. You can see when the yield peaks, so you know the best time to
              stop instead of guessing.
            </p>
            <ul className="bento-list">
              <li>Yield estimated every 10 minutes</li>
              <li>Best reaction time highlighted</li>
              <li>Compare curves across models</li>
            </ul>
          </div>
          <div className="bento-visual">
            <svg viewBox="0 0 400 170" className="bento-chart" aria-hidden="true">
              <defs>
                <linearGradient id="roseGradient" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="rgba(244, 63, 94, 0.25)" />
                  <stop offset="100%" stopColor="rgba(244, 63, 94, 0)" />
                </linearGradient>
              </defs>
              <line x1="20" y1="150" x2="390" y2="150" stroke="#D6DDD9" strokeWidth="1.5" />
              <path d="M 20,150 C 110,150 160,50 250,30 C 320,16 365,22 390,24 L 390,150 L 20,150 Z" fill="url(#roseGradient)" />
              <path className="chart-line" d="M 20,150 C 110,150 160,50 250,30 C 320,16 365,22 390,24"
                    fill="none" stroke="#F43F5E" strokeWidth="4" strokeLinecap="round" />
              <circle cx="250" cy="30" r="6" fill="#fff" stroke="#F43F5E" strokeWidth="3" />
              <text x="262" y="22" fontSize="12" fill="#9F1239" fontWeight="600">Peak yield</text>
              <text x="20" y="168" fontSize="11" fill="#6B7F74">Reaction time →</text>
            </svg>
          </div>
        </div>

        {/* 2. Instant predictions */}
        <div className="bento-card bento-wide has-visual card-inference">
          <div className="bento-bg-gradient color-blue" />
          <div className="bento-content">
            <div className="bento-header">
              <div className="bento-icon color-blue"><Zap size={22} /></div>
              <h3>Instant Predictions</h3>
            </div>
            <p>
              Enter your conditions and get the predicted lignin removal in seconds, without
              waiting for a lab run. Use it to screen ideas before you go to the bench.
            </p>
          </div>
          <div className="bento-visual">
            <div className="fake-terminal">
              <div><span className="term-prompt">&gt;</span> <span className="term-cmd">model.predict(conditions)</span></div>
              <div className="term-output">Running the model...</div>
              <div className="term-result">Example: 72.4% lignin removal</div>
            </div>
          </div>
        </div>

        {/* 3. Inputs you control */}
        <div className="bento-card bento-wide card-params">
          <div className="bento-content">
            <div className="bento-header">
              <div className="bento-icon color-green"><Sliders size={22} /></div>
              <h3>Inputs You Control</h3>
            </div>
            <ul className="param-groups">
              <li>
                <i className="pg-dot biomass" />
                <div>
                  <strong>Biomass: what you are processing</strong>
                  <span>Pick the plant (feedstock) and set how much cellulose, hemicellulose and lignin it contains, and how finely it is ground (particle size).</span>
                </div>
              </li>
              <li>
                <i className="pg-dot solvent" />
                <div>
                  <strong>Solvent: what you dissolve it with</strong>
                  <span>Choose the two ingredients of the deep eutectic solvent (a hydrogen bond acceptor and a donor) and how much of each you mix.</span>
                </div>
              </li>
              <li>
                <i className="pg-dot process" />
                <div>
                  <strong>Process: how you run it</strong>
                  <span>Set the temperature, how much solvent you use per unit of biomass (liquid-to-solid ratio) and the reaction time range.</span>
                </div>
              </li>
            </ul>
          </div>
        </div>

        {/* 4. Experiment history */}
        <div className="bento-card bento-wide has-visual card-history">
          <div className="bento-bg-gradient color-cyan" />
          <div className="bento-content">
            <div className="bento-header">
              <div className="bento-icon color-cyan"><Layers size={22} /></div>
              <h3>Experiment History</h3>
            </div>
            <p>
              Every prediction you run while signed in is saved automatically. Come back later
              to look up an old run and pick up where you left off.
            </p>
            <ul className="bento-list">
              <li>Search by feedstock or solvent</li>
              <li>Filter by performance rating</li>
              <li>Re-open, export or compare any run</li>
            </ul>
          </div>
          <div className="bento-visual">
            <div className="stack-visual">
              <div className="stack-layer layer-1" />
              <div className="stack-layer layer-2" />
              <div className="stack-layer layer-3" />
            </div>
          </div>
        </div>

        {/* 5. Model comparison */}
        <div className="bento-card bento-small card-compare">
          <div className="bento-content">
            <div className="bento-icon color-amber"><GitCompareArrows size={22} /></div>
            <h3>Model Comparison</h3>
            <p>Run all four models (DNN, TabNet, NODE and NODE Augmented) on the same inputs and see the results side by side.</p>
          </div>
        </div>

        {/* 6. Exports */}
        <div className="bento-card bento-small card-export">
          <div className="bento-content">
            <div className="bento-icon color-purple"><FileDown size={22} /></div>
            <h3>PDF &amp; CSV Exports</h3>
            <p>Download a report with your inputs, predicted yield and charts, or the raw numbers as a CSV file.</p>
          </div>
        </div>

        {/* 7. API */}
        <div className="bento-card bento-small card-api">
          <div className="bento-content">
            <div className="bento-icon color-slate"><Code2 size={22} /></div>
            <h3>REST API Access</h3>
            <p>Call the prediction endpoint from your own Python scripts.</p>
          </div>
        </div>

      </div>
    </div>
  );
}