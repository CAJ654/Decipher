import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2';

env.allowLocalModels = false;
env.useBrowserCache  = true;
// When the library is imported from CDN the ONNX WASM runtime can't resolve
// its sibling .wasm files via relative paths. Point it at the CDN explicitly.
env.backends.onnx.wasm.wasmPaths =
  'https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2/dist/';

// ── CodeBERT loader ──────────────────────────────────────────────────────────
let extractor = null;
let modelLabel = 'CodeBERT';

async function loadWithProgress(modelId, label, dot, text) {
  return pipeline('feature-extraction', modelId, {
    quantized: true,
    progress_callback(p) {
      if (p.status === 'initiate') {
        text.textContent = `Fetching ${label}…`;
      } else if (p.status === 'downloading') {
        const pct = p.total ? Math.round((p.loaded / p.total) * 100) : '…';
        text.textContent = `Downloading ${label}: ${pct}%`;
      } else if (p.status === 'loading') {
        text.textContent = `Loading ${label} weights…`;
      }
    }
  });
}

async function initModel() {
  const dot  = document.getElementById('status-dot');
  const text = document.getElementById('status-text');

  // Xenova/codebert-base is gated on HuggingFace — unauthenticated browser
  // fetches get a 401. Use fully-public sentence-transformer models instead.
  const candidates = [
    { id: 'Xenova/all-MiniLM-L6-v2',         label: 'MiniLM-L6' },
    { id: 'Xenova/distilbert-base-uncased',   label: 'DistilBERT' },
  ];

  for (const { id, label } of candidates) {
    try {
      extractor  = await loadWithProgress(id, label, dot, text);
      modelLabel = label;
      text.textContent = `${label} ready`;
      dot.className = 'status-dot ready';
      const lbl = document.getElementById('bert-model-label');
      if (lbl) lbl.textContent = `· via ${label}`;
      return;
    } catch (err) {
      const msg = err?.message ?? String(err);
      console.error(`[Decipher] ${label} failed:`, err);
      // Show the real error briefly so it's visible in the UI
      text.textContent = `${label} failed — ${msg.slice(0, 80)}`;
      await new Promise(r => setTimeout(r, 2500));
    }
  }

  text.textContent = 'Heuristic mode (WASM unavailable in this browser)';
  dot.className = 'status-dot warn';
}

// ── Language detection ───────────────────────────────────────────────────────
const LANGS = {
  Python:     { w: 1.0, p: [/\bdef\s+\w+\s*\(/, /\bimport\s+\w+/, /\bprint\s*\(/, /if\s+__name__\s*==/, /\bself\b/, /\bNone\b/, /\bTrue\b|\bFalse\b/, /:\s*\n/m] },
  TypeScript: { w: 1.3, p: [/:\s*(string|number|boolean|void|any|never)\b/, /\binterface\s+\w+/, /\btype\s+\w+\s*=/, /\benum\s+\w+/, /<\w[\w,\s]*>/, /\bReadonly</, /\bPartial</, /\bas\s+\w+/] },
  JavaScript: { w: 1.0, p: [/\bfunction\s+\w+\s*\(/, /\bconst\s+\w+\s*=/, /\blet\s+\w+\s*=/, /\bvar\s+\w+\s*=/, /=>/, /console\.\w+/, /\bdocument\./, /require\s*\(/, /module\.exports/] },
  Java:       { w: 1.0, p: [/\bpublic\s+class\s+\w+/, /System\.out\.print/, /\bimport\s+java\./, /\bpublic\s+static\s+void\s+main/, /@Override/, /\bnew\s+\w+\s*\(/, /\bprivate\s+\w+\s+\w+;/] },
  'C++':      { w: 1.0, p: [/#include\s*</, /\bstd::/, /\bcout\s*<</, /\bcin\s*>>/, /\bnamespace\s+\w+/, /\btemplate\s*</, /->/, /\bint\s+main\s*\(/] },
  C:          { w: 0.85, p: [/#include\s*<\w+\.h>/, /\bprintf\s*\(/, /\bscanf\s*\(/, /\bmalloc\s*\(/, /\bfree\s*\(/, /\bstruct\s+\w+\s*\{/, /\bvoid\s*\*/, /\bint\s+main\s*\(/] },
  Rust:       { w: 1.2, p: [/\bfn\s+\w+\s*\(/, /\blet\s+mut\s+\w+/, /\bimpl\s+\w+/, /\buse\s+std::/, /\bpub\s+fn\s+/, /\bstruct\s+\w+\s*\{/, /\bmatch\s+\w+/, /\bResult</, /\bOption</] },
  Go:         { w: 1.2, p: [/\bpackage\s+\w+/, /\bfunc\s+\w+\s*\(/, /\bfmt\./, /:=/, /\bimport\s+\(/, /\bgo\s+func/, /\bchan\s+\w+/, /\bdefer\s+/] },
  PHP:        { w: 1.0, p: [/<\?php/, /\$\w+\s*=/, /\becho\s+/, /\barray\s*\(/, /\b->\w+/, /::\w+/, /\bnew\s+\w+\s*\(/, /\bfunction\s+\w+\s*\(/] },
  Ruby:       { w: 1.0, p: [/\bdef\s+\w+/, /\bend\s*$/, /\bputs\s+/, /\brequire\s+['"]/, /\bdo\s*\|/, /\bmodule\s+\w+/, /\battr_\w+/, /\bnil\b/] },
  Swift:      { w: 1.1, p: [/\bvar\s+\w+\s*:/, /\blet\s+\w+\s*:/, /\bfunc\s+\w+/, /\bimport\s+\w+/, /\boverride\s+func/, /\bguard\s+let/, /\boptional\b/, /\bprint\s*\(/] },
  Kotlin:     { w: 1.1, p: [/\bfun\s+\w+\s*\(/, /\bval\s+\w+\s*=/, /\bdata\s+class\s+\w+/, /\bobject\s+\w+/, /\?\.\w+/, /\b!!\b/, /\bprintln\s*\(/, /\bwhen\s*\(/] },
  HTML:       { w: 1.0, p: [/<!DOCTYPE\s+html/i, /<html[\s>]/, /<head[\s>]/, /<body[\s>]/, /<div[\s>]/, /<\/\w+>/, /<script[\s>]/, /<style[\s>]/] },
  CSS:        { w: 0.9, p: [/\.\w[\w-]*\s*\{/, /#\w[\w-]*\s*\{/, /@media\s+/, /@keyframes\s+/, /\bcolor\s*:/, /\bmargin\s*:/, /\bpadding\s*:/, /\bfont-\w+\s*:/] },
  SQL:        { w: 1.0, p: [/\bSELECT\b/i, /\bFROM\b/i, /\bWHERE\b/i, /\bINSERT\s+INTO\b/i, /\bUPDATE\b/i, /\bDELETE\s+FROM\b/i, /\bCREATE\s+TABLE\b/i, /\bJOIN\b/i] },
  Bash:       { w: 1.0, p: [/^#!\/bin\/(bash|sh)/m, /\becho\s+/, /\$\{?\w+\}?/, /\bif\s+\[/, /\bfi\s*$/m, /\|\s*\w+/, /\bsource\s+/, /\bchmod\s+/] },
  YAML:       { w: 0.8, p: [/^---\s*$/m, /^\s*\w[\w-]*:\s*$/m, /^\s*-\s+\w+/m, /^\s*\w+:\s+['"]/m, /^\s*\w+:\s+\d+/m] },
  JSON:       { w: 0.9, p: [/^\s*\{/, /"\w+":\s*"[^"]*"/, /"\w+":\s*\d+/, /"\w+":\s*(true|false|null)/, /^\s*\[/] },
};

function detectLanguage(code) {
  const scores = {};
  for (const [lang, { w, p }] of Object.entries(LANGS)) {
    const matched = p.filter(rx => rx.test(code)).length;
    scores[lang] = (matched / p.length) * w;
  }

  const sorted = Object.entries(scores)
    .filter(([, s]) => s > 0)
    .sort((a, b) => b[1] - a[1]);

  if (!sorted.length) return { language: 'Unknown', confidence: 0, alts: [] };

  let [topLang, topScore] = sorted[0];

  // TS > JS disambiguation
  if (topLang === 'JavaScript' && (scores['TypeScript'] ?? 0) > 0.25) {
    topLang = 'TypeScript';
    topScore = scores['TypeScript'];
  }
  // C++ > C disambiguation
  if (topLang === 'C' && (scores['C++'] ?? 0) > 0.25) {
    topLang = 'C++';
    topScore = scores['C++'];
  }

  const confidence = Math.min(Math.round(topScore * 100), 97);
  const alts = sorted.slice(1, 3).map(([l]) => l).filter(l => l !== topLang);

  return { language: topLang, confidence, alts };
}

// ── Pattern detection ────────────────────────────────────────────────────────
const PATTERNS = {
  'Loops':            /\bfor\b|\bwhile\b|\bforEach\b|\bmap\s*\(|\bfilter\s*\(|\breduce\s*\(/,
  'Conditionals':     /\bif\b|\belse\b|\bswitch\b|\bcase\b|\bternary\b/,
  'Ternary Operator': /[^?]\?[^?][^:]*:/,
  'Functions/Defs':   /\b(function|def|fn|func|fun)\s+\w+\s*\(/,
  'Arrow Functions':  /=>/,
  'Classes/OOP':      /\b(class|extends|implements|struct|trait|protocol)\b/,
  'Async/Await':      /\b(async|await|Promise|\.then|\.catch|coroutine|goroutine)\b/,
  'Error Handling':   /\b(try|catch|finally|throw|raise|except|panic|recover)\b/,
  'Imports/Modules':  /\b(import|require|include|use)\b/,
  'Recursion':        detectRecursion,
  'Type Annotations': /:\s*(string|number|boolean|int|float|void|any)\b|<\w[\w,\s]*>/,
  'Regex Usage':      /\/[^/\n]{2,}\/[gimsuy]*|re\.(match|search|compile|findall)\b/,
  'Data Structures':  /\b(Map|Set|List|Dict|HashMap|TreeMap|Queue|Stack|Vector)\b/,
  'Callbacks':        /\bcallback\b|\bhandler\b|\blistener\b|\bon[A-Z]\w+\s*=/,
  'Generics':         /<[A-Z]\w*(,\s*[A-Z]\w*)*>/,
  'Decorators':       /@\w+/,
  'Closures':         /\b(closure|let|var)\s+\w+\s*=\s*(function|\(.*?\)\s*=>)/,
};

function detectRecursion(code) {
  const fnRx = /\b(?:function|def|fn|func)\s+(\w+)/g;
  let m;
  while ((m = fnRx.exec(code)) !== null) {
    const name = m[1];
    const rest = code.slice(fnRx.lastIndex);
    if (new RegExp(`\\b${name}\\s*\\(`).test(rest)) return true;
  }
  return false;
}

function detectPatterns(code) {
  return Object.entries(PATTERNS)
    .filter(([, v]) => typeof v === 'function' ? v(code) : v.test(code))
    .map(([name]) => name);
}

// ── Complexity ───────────────────────────────────────────────────────────────
function analyzeComplexity(code) {
  const count = rx => (code.match(rx) || []).length;
  const cyclomatic = 1
    + count(/\bif\b/g)
    + count(/\bfor\b/g)
    + count(/\bwhile\b/g)
    + count(/\bcase\b/g)
    + count(/\bcatch\b/g)
    + count(/\?[^?]/g)      // ternary
    + count(/&&|\|\|/g);

  let maxDepth = 0, depth = 0;
  for (const ch of code) {
    if (ch === '{') { depth++; if (depth > maxDepth) maxDepth = depth; }
    else if (ch === '}') depth = Math.max(0, depth - 1);
  }

  let level, score, color;
  if      (cyclomatic <= 5)  { level = 'SIMPLE';      score = 18;  color = 'var(--green)'; }
  else if (cyclomatic <= 15) { level = 'MODERATE';    score = 48;  color = '#aaff00'; }
  else if (cyclomatic <= 30) { level = 'COMPLEX';     score = 74;  color = 'var(--amber)'; }
  else                       { level = 'VERY COMPLEX';score = 95;  color = 'var(--red)'; }

  return { level, score, color, cyclomatic, maxDepth };
}

// ── Breakdown stats ──────────────────────────────────────────────────────────
function getBreakdown(code) {
  const lines = code.split('\n');
  const total   = lines.length;
  const blank   = lines.filter(l => l.trim() === '').length;
  const comment = lines.filter(l => /^\s*(\/\/|#|\*|\/\*|--)/.test(l)).length;

  const fns     = (code.match(/\b(function|def|fn|func|fun)\s+\w+\s*\(/g) || []).length;
  const classes = (code.match(/\b(class|struct|interface|enum|trait|protocol)\s+\w+/g) || []).length;
  const imports = (code.match(/\b(import|require|include|use)\s+/g) || []).length;
  const todos   = (code.match(/\b(TODO|FIXME|HACK|XXX)\b/gi) || []).length;

  return {
    'TOTAL LINES':    total,
    'CODE LINES':     total - blank - comment,
    'COMMENT LINES':  comment,
    'BLANK LINES':    blank,
    'FUNCTIONS':      fns,
    'CLASSES/STRUCTS':classes,
    'IMPORTS':        imports,
    'TODOS/FIXMES':   todos,
  };
}

// ── Semantic metrics ─────────────────────────────────────────────────────────
// Distance-from-hardware baseline per language (0 = bare metal, 100 = fully abstract)
const ABSTRACTION_BASE = {
  Python: 90, TypeScript: 80, JavaScript: 78, Ruby: 88, Kotlin: 82,
  Swift: 80, Java: 75, Go: 65, PHP: 72, Rust: 60,
  SQL: 95, HTML: 90, CSS: 85, YAML: 92, JSON: 90,
  'C++': 45, C: 30, Bash: 55, 'x86 ASM': 1, 'x86-64 ASM': 1,
  Terraform: 97, HCL: 97, Unknown: 65,
};

async function runCodeBERT(code, langResult, patterns, cx) {
  const nonBlankLines = code.split('\n').filter(l => l.trim()).length || 1;
  const ops           = (code.match(/[+\-*/%&|^~<>!=?:]+/g) || []).length;
  const uniqueTokens  = new Set(code.match(/\w+/g) || []).size;

  // 1. Semantic Density — information packed per line
  const rawDensity = (ops * 2 + uniqueTokens) / nonBlankLines;
  const hDensity   = Math.min(95, Math.max(5, Math.round(rawDensity * 3)));

  // 2. Structural Complexity — cognitive load from branching and nesting
  const hStructural = Math.min(95, Math.max(2,
    Math.round((cx.cyclomatic - 1) * 8 + cx.maxDepth * 7)
  ));

  // 3. Abstraction Level — distance from hardware, language-driven + pattern adjustments
  const langName  = langResult?.language ?? 'Unknown';
  let   hAbstract = ABSTRACTION_BASE[langName] ?? 65;
  if (patterns.includes('Classes/OOP'))  hAbstract = Math.min(99, hAbstract + 3);
  if (patterns.includes('Generics'))     hAbstract = Math.min(99, hAbstract + 3);
  if (patterns.includes('Async/Await'))  hAbstract = Math.min(99, hAbstract + 2);
  if (/\*\w|\bsizeof\b|\bmalloc\b|\bfree\b|\bptr\b/i.test(code)) hAbstract = Math.max(1, hAbstract - 10);
  if (/\b(mov|push|pop|lea|call|ret|syscall|int\s+0x)\b/i.test(code)) hAbstract = Math.max(1, hAbstract - 20);
  if (/[&^|]{2}|<<|>>/.test(code))      hAbstract = Math.max(1, hAbstract - 5);

  // 4. Pattern Consistency — uniformity of style; fewer mixed paradigms = more consistent
  const FUNCTIONAL = ['Arrow Functions', 'Closures', 'Callbacks', 'Recursion'];
  const OOP_P      = ['Classes/OOP', 'Generics', 'Decorators'];
  const IMPERATIVE = ['Loops', 'Conditionals'];
  const hasParadigm = group => group.some(p => patterns.includes(p)) ? 1 : 0;
  const paradigms  = hasParadigm(FUNCTIONAL) + hasParadigm(OOP_P) + hasParadigm(IMPERATIVE);
  const hConsistency = Math.max(15, Math.min(97, 100 - patterns.length * 4 - paradigms * 8));

  // Optionally blend with the ML embedding as a minor correction signal (±15%)
  let embedding = null;
  if (extractor) {
    try {
      const snippet = code.slice(0, 500);
      const out     = await extractor(snippet, { pooling: 'mean', normalize: true });
      const vec     = Array.from(out.data);
      const abs     = vec.map(Math.abs);
      const quarter = Math.floor(vec.length / 4);
      const slices  = [0, 1, 2, 3].map(i => {
        const s = abs.slice(i * quarter, (i + 1) * quarter);
        return s.reduce((a, b) => a + b, 0) / s.length;
      });
      const mx = Math.max(...slices);
      embedding = slices.map(s => Math.round((s / mx) * 100));
    } catch (e) {
      console.warn('[Decipher] embedding inference error:', e);
    }
  }

  const blend = (heuristic, embIdx) =>
    embedding ? Math.round(heuristic * 0.85 + embedding[embIdx] * 0.15) : heuristic;

  return {
    'Semantic Density':      blend(hDensity,     0),
    'Structural Complexity': blend(hStructural,  1),
    'Abstraction Level':     blend(hAbstract,    2),
    'Pattern Consistency':   blend(hConsistency, 3),
  };
}

// ── Matrix rain ──────────────────────────────────────────────────────────────
function initMatrix() {
  const canvas = document.getElementById('matrix-rain');
  const ctx    = canvas.getContext('2d');
  const CHARS  = 'ｦｧｨｩｪｫｬｭｮｯｰABCDEF0123456789<>{}[]()=+-*/|;:,.?!@#$%^&';
  const SIZE   = 14;
  let drops    = [];

  function resize() {
    canvas.width  = window.innerWidth;
    canvas.height = window.innerHeight;
    const cols = Math.floor(canvas.width / SIZE);
    drops = Array.from({ length: cols }, () => Math.random() * -50);
  }

  resize();
  window.addEventListener('resize', resize);

  setInterval(() => {
    ctx.fillStyle = 'rgba(0,0,0,0.055)';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#00ff41';
    ctx.font      = `${SIZE}px monospace`;

    drops.forEach((y, i) => {
      const ch = CHARS[Math.floor(Math.random() * CHARS.length)];
      ctx.fillText(ch, i * SIZE, y * SIZE);
      if (y * SIZE > canvas.height && Math.random() > 0.975) drops[i] = 0;
      drops[i] += 1;
    });
  }, 48);
}

// ── UI helpers ───────────────────────────────────────────────────────────────
function showScanning() {
  document.getElementById('scanning').style.display = 'block';
  document.getElementById('results').style.display  = 'none';
}

function hideScanning() {
  document.getElementById('scanning').style.display = 'none';
}

function renderResults(lang, patterns, cx, breakdown, bert) {
  const results = document.getElementById('results');
  results.style.display = 'block';

  // Language
  document.getElementById('lang-value').textContent = lang.language;
  document.getElementById('lang-alts').textContent =
    lang.alts.length ? `// also considered: ${lang.alts.join(', ')}` : '';

  setTimeout(() => {
    document.getElementById('conf-fill').style.width = `${lang.confidence}%`;
  }, 80);
  document.getElementById('conf-text').textContent = `${lang.confidence}% confidence`;

  // Complexity
  document.getElementById('cx-value').textContent = cx.level;
  document.getElementById('cx-score').textContent = `cyclomatic: ${cx.cyclomatic} · max depth: ${cx.maxDepth}`;

  const cxFill = document.getElementById('cx-fill');
  cxFill.style.background  = cx.color;
  cxFill.style.boxShadow   = `0 0 6px ${cx.color}`;
  setTimeout(() => { cxFill.style.width = `${cx.score}%`; }, 80);

  // Patterns
  const cloud = document.getElementById('tag-cloud');
  cloud.innerHTML = '';
  if (patterns.length === 0) {
    cloud.innerHTML = '<span class="no-data">// no common patterns detected</span>';
  } else {
    patterns.forEach((p, i) => {
      const tag = document.createElement('span');
      tag.className = 'tag';
      tag.textContent = p;
      tag.style.animationDelay = `${i * 40}ms`;
      cloud.appendChild(tag);
    });
  }

  // Stats
  const statGrid = document.getElementById('stat-grid');
  statGrid.innerHTML = Object.entries(breakdown).map(([label, value]) => `
    <div class="stat-item">
      <div class="stat-label">${label}</div>
      <div class="stat-value">${value}</div>
    </div>
  `).join('');

  // CodeBERT
  const bertGrid = document.getElementById('bert-grid');
  if (bert) {
    bertGrid.innerHTML = Object.entries(bert).map(([label, pct]) => `
      <div class="bert-row">
        <span class="bert-label">${label}</span>
        <div class="bert-bar"><div class="bert-fill" data-w="${pct}"></div></div>
        <span class="bert-pct">${pct}%</span>
      </div>
    `).join('');
    setTimeout(() => {
      bertGrid.querySelectorAll('.bert-fill').forEach(el => {
        el.style.width = `${el.dataset.w}%`;
      });
    }, 200);
  } else {
    const isLoading = document.getElementById('status-dot').classList.contains('loading');
    bertGrid.innerHTML = `<p class="bert-note">${
      isLoading
        ? '// Model is still downloading — check the status indicator above.<br>// Re-run analysis once it turns green for full semantic metrics.'
        : '// Semantic model unavailable in this browser session.<br>// All other analysis above is from the heuristic engine.'
    }</p>`;
  }

  // Staggered card reveal
  document.querySelectorAll('.result-card').forEach((card, i) => {
    setTimeout(() => card.classList.add('visible'), i * 90);
  });
}

// ── Main analyze ─────────────────────────────────────────────────────────────
async function analyze() {
  const code = document.getElementById('code-input').value.trim();
  if (!code) return;

  const btn = document.getElementById('analyze-btn');
  btn.disabled = true;

  // Reset card visibility
  document.querySelectorAll('.result-card').forEach(c => c.classList.remove('visible'));

  showScanning();
  await new Promise(r => setTimeout(r, 700)); // dramatic pause

  const lang      = detectLanguage(code);
  const patterns  = detectPatterns(code);
  const cx        = analyzeComplexity(code);
  const breakdown = getBreakdown(code);
  const bert      = await runCodeBERT(code, lang, patterns, cx);

  hideScanning();
  renderResults(lang, patterns, cx, breakdown, bert);

  btn.disabled = false;
}

// ── Boot ─────────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  initMatrix();
  initModel(); // non-blocking background load

  document.getElementById('analyze-btn').addEventListener('click', analyze);

  document.getElementById('clear-btn').addEventListener('click', () => {
    document.getElementById('code-input').value = '';
    document.getElementById('results').style.display  = 'none';
    document.getElementById('scanning').style.display = 'none';
    document.querySelectorAll('.result-card').forEach(c => c.classList.remove('visible'));
  });

  document.getElementById('code-input').addEventListener('keydown', e => {
    if (e.ctrlKey && e.key === 'Enter') analyze();
  });
});
