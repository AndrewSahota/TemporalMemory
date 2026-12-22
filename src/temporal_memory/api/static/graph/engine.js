/* =============================================================================
 * Temporal Memory — graph engine  (window.TMGraph)
 * =============================================================================
 * A dependency-free, classic-script canvas renderer for the investigative data
 * terminal: force-directed network, ego-radial orbit, type-spiral clusters and
 * chronological timeline layouts with one shared camera, hit-testing, hover /
 * selection dimming, a minimap and idle-friendly rAF discipline.
 *
 * Public contract (DESIGN_SPEC §5):
 *
 *   const graph = window.TMGraph.create({
 *     canvas,            // required HTMLCanvasElement
 *     minimap,           // optional HTMLCanvasElement or null
 *     palette,           // optional {bg,fg,fg2,fg3,line,signal,sel,types:{…}}
 *     reducedMotion,     // optional boolean
 *     onSelect(sel),     // {kind:'node'|'edge', id} | null
 *     onHover(sel),      // same shape | null
 *     onView(view),      // {k,x,y} throttled to ~10Hz
 *     onDebug(debug)     // optional throttled getDebug()
 *   });
 *
 *   graph.setData({nodes, edges})   // nodes: {id,name,type,degree,firstAt,…}
 *                                   // edges: {id,source,target,fact,validAt,invalidAt,expired}
 *   graph.setMode(mode)             // network | orbit | clusters | timeline
 *   graph.setTypeFilter(set|null)
 *   graph.setFocus(id|null)
 *   graph.setSelection(sel|null)
 *   graph.fit(); graph.zoomBy(f); graph.centerOn(id); graph.resetView();
 *   graph.resize(); graph.getStats(); graph.getDebug(); graph.destroy();
 *
 * All public methods are no-throw: malformed data, unknown ids, a null minimap,
 * empty datasets and calls after destroy are handled as no-ops.
 *
 * Rendering runs in CSS pixels through a DPR transform; world→screen mapping is
 * screen = camera.origin + world * camera.k. Only the rAF loop is touched while
 * something is genuinely animating (settling, tweening, camera, intro fade);
 * otherwise a single frame is drawn per state change.
 * ========================================================================== */

(function () {
  "use strict";

  const VERSION = "1.0.0";

  /* ---------------------------------------------------------------------- *
   * Design tokens (DESIGN_SPEC §2) — mirrored so the canvas never depends on
   * computed CSS and stays correct if the stylesheet is still loading.
   * ---------------------------------------------------------------------- */
  const TYPE_TABLE = [
    { key: "Person", color: "#a7d8e0", short: "PERSON", long: "PEOPLE" },
    { key: "Event", color: "#e8ff00", short: "EVENT", long: "EVENTS" },
    { key: "Topic", color: "#4f9dff", short: "TOPIC", long: "TOPICS" },
    { key: "Commitment", color: "#ffc93c", short: "COMMIT", long: "COMMITMENTS" },
    { key: "EmotionalState", color: "#ff3b8d", short: "EMOTION", long: "EMOTIONS" },
    { key: "RelationshipDynamic", color: "#b48cff", short: "DYNAMIC", long: "DYNAMICS" },
    { key: "BehavioralPattern", color: "#6fd38a", short: "PATTERN", long: "PATTERNS" },
    { key: "Conflict", color: "#e5322d", short: "CONFLICT", long: "CONFLICTS" },
    { key: "Other", color: "#8b8b86", short: "OTHER", long: "UNCLASSIFIED" }
  ];
  const TYPE_BY_KEY = Object.create(null);
  TYPE_TABLE.forEach(function (t) { TYPE_BY_KEY[t.key] = t; });
  const TYPE_ORDER = TYPE_TABLE.map(function (t) { return t.key; });

  const MODES = ["network", "orbit", "clusters", "timeline"];
  const MODE_SET = new Set(MODES);

  const PALETTE_DEFAULTS = {
    bg: "#080808",
    fg: "#f1f1ed",
    fg2: "#949494",
    fg3: "#5c5c5a",
    line: "#343434",
    signal: "#e8ff00",
    sel: "#ffffff",
    types: {}
  };

  const MONO = '"IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace';
  const SANS = '"Hanken Grotesk", "Helvetica Neue", Helvetica, Arial, sans-serif';

  // Canvas paint constants (DESIGN_SPEC §5 visual spec)
  const EDGE_COLOR = "rgba(148,148,148,0.16)";
  const EDGE_SIGNAL = "rgba(232,255,0,0.42)";
  const EDGE_SIGNAL_HOT = "rgba(232,255,0,0.82)";
  const EDGE_WIDTH = 0.75;
  const EDGE_BEND_MAX = 22;
  const NODE_OUTLINE = "rgba(8,8,8,0.9)";
  const LABEL_HALO = "rgba(8,8,8,0.92)";
  const LABEL_MIN_K = 0.55;
  const HUB_DEGREE = 4;
  const LABEL_CAP = 160;
  const DIM_ALPHA = 0.26;
  const LABEL_FONT = "500 10px " + MONO;
  const LABEL_TRACKING = "0.4px"; // .04em at 10px
  const MICRO_FONT = "400 10px " + MONO;
  const TICK_FONT = "400 9px " + MONO;
  const FACT_FONT = "400 9.5px " + MONO;

  // Force simulation constants. The charge/spring numbers are the velocity-
  // Verlet force scale; "gravity" is the light centre pull at this scale
  // (a 0.015 pull expressed against the unit bond length). Damping and alpha
  // decay are exactly the spec values.
  const SIM = {
    ALPHA0: 0.8,
    DECAY: 0.985,
    DAMPING: 0.86,
    MAX_TICKS: 500,
    STOP_SPEED: 0.05,
    STEPS_PER_FRAME: 3,
    COLLISION_GAP: 6,
    CHARGE: 190,       // repulsive charge ~ 190 × node radius
    REPULSION: 0.018,  // force scale applied to charge product / d²
    SPRING: 0.02,
    IDEAL_MIN: 62,
    IDEAL_MAX: 90,
    GRAVITY: 0.015,      // spec's light centre pull
    GRAVITY_SCALE: 0.08, // normalised against the bond-length force scale
    MAX_PAIR_FORCE: 40   // clamp for near-coincident pairs (collision pass fixes gaps)
  };

  const CAMERA = {
    MIN_K: 0.18,
    MAX_K: 3.2,
    FIT_MAX_K: 2.2,
    PAD: 44
  };

  const ORBIT = {
    R1_MIN: 160,
    R1_MAX: 340,
    R1_BASE: 90,
    R1_STEP: 8,
    R2_GAP: 180,
    R3_GAP: 340,
    LABEL_OFFSET: 46,
    LABEL_SKIP_COS: 0.45
  };

  const CLUSTER = {
    MIN_R: 260,
    GROUP_STEP: 54,
    SPIRAL_STEP: 14,
    GOLDEN_ANGLE: 2.399963229728653,
    LABEL_PAD: 22
  };

  const TIMELINE = {
    WIDTH: 1400,
    LANES_HEIGHT: 680,
    PAD_FRAC: 0.04,
    JITTER: 16,
    UNDATED_OFFSET: 96
  };

  const MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
                  "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"];
  const EMPTY_SET = new Set();
  const INTRO_MS = 400;
  const TWEEN_MS = 600;
  const ZOOM_MS = 180;
  const FIT_MS = 260;

  /* ---------------------------------------------------------------------- *
   * Small helpers
   * ---------------------------------------------------------------------- */
  function clamp(value, lo, hi) {
    return value < lo ? lo : value > hi ? hi : value;
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function easeOutCubic(t) {
    const p = 1 - t;
    return 1 - p * p * p;
  }

  function easeInOutCubic(t) {
    return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  }

  function nowMs() {
    if (typeof performance !== "undefined" && performance && typeof performance.now === "function") {
      return performance.now();
    }
    return Date.now();
  }

  function warn(err) {
    if (typeof console === "undefined" || !console.warn) return;
    try {
      console.warn("[TMGraph]", err && err.message ? err.message : err);
    } catch (ignored) { /* console is best-effort only */ }
  }

  function cxHash(str) {
    let h = 2166136261 >>> 0;
    const text = String(str);
    for (let i = 0; i < text.length; i++) {
      h ^= text.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    h ^= h >>> 16;
    h = Math.imul(h, 2246822507);
    h ^= h >>> 13;
    h = Math.imul(h, 3266489909);
    h ^= h >>> 16;
    return h >>> 0;
  }

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function radiusForDegree(degree) {
    const d = clamp(Number(degree) || 0, 0, 60);
    return clamp(3 + Math.sqrt(d) * 0.85, 3, 11.5);
  }

  /** ISO-ish timestamp → epoch ms (null when absent / unparseable). */
  function parseTime(value) {
    if (value == null) return null;
    if (typeof value === "number") return isFinite(value) ? value : null;
    if (typeof value === "object" && value instanceof Date) {
      const t = value.getTime();
      return isFinite(t) ? t : null;
    }
    if (typeof value !== "string") return null;
    const text = value.trim();
    if (!text) return null;
    const direct = Date.parse(text);
    if (isFinite(direct)) return direct;
    // Some engines reject >3 fractional-second digits; accept 4–9 anyway.
    const match = /^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2}))?(?:\.(\d{1,9}))?)?(Z|[+-]\d{2}:?\d{2})?$/.exec(text);
    if (!match) return null;
    const year = Number(match[1]);
    const month = Number(match[2]) - 1;
    const day = Number(match[3]);
    const hours = Number(match[4] || 0);
    const minutes = Number(match[5] || 0);
    const seconds = Number(match[6] || 0);
    const millis = Number((match[7] || "0").padEnd(3, "0").slice(0, 3));
    let stamp = Date.UTC(year, month, day, hours, minutes, seconds, millis);
    if (match[8] && match[8] !== "Z") {
      const sign = match[8].charAt(0) === "-" ? -1 : 1;
      const digits = match[8].replace(":", "");
      const offsetMinutes = Number(digits.slice(1, 3)) * 60 + Number(digits.slice(3, 5));
      stamp -= sign * offsetMinutes * 60000;
    }
    return isFinite(stamp) ? stamp : null;
  }

  function monthLabel(stamp) {
    const date = new Date(stamp);
    const month = date.getUTCMonth();
    const year = String(date.getUTCFullYear()).slice(2);
    return month === 0 ? MONTHS[month] + " \u2019" + year : MONTHS[month];
  }

  function displayName(raw, fallback) {
    const base = raw && typeof raw.name === "string" && raw.name.trim()
      ? raw.name.trim()
      : String(fallback == null ? "" : fallback).trim();
    return base || "UNNAMED";
  }

  function labelFor(name) {
    const upper = String(name).toUpperCase();
    return upper.length > 44 ? upper.slice(0, 43) + "\u2026" : upper;
  }

  function shortFact(text) {
    const value = String(text == null ? "" : text).replace(/\s+/g, " ").trim();
    return value.length > 72 ? value.slice(0, 71) + "\u2026" : value;
  }

  function mergePalette(override) {
    const palette = {
      bg: PALETTE_DEFAULTS.bg,
      fg: PALETTE_DEFAULTS.fg,
      fg2: PALETTE_DEFAULTS.fg2,
      fg3: PALETTE_DEFAULTS.fg3,
      line: PALETTE_DEFAULTS.line,
      signal: PALETTE_DEFAULTS.signal,
      sel: PALETTE_DEFAULTS.sel,
      types: {}
    };
    TYPE_TABLE.forEach(function (t) { palette.types[t.key] = t.color; });
    if (override && typeof override === "object") {
      ["bg", "fg", "fg2", "fg3", "line", "signal", "sel"].forEach(function (key) {
        if (typeof override[key] === "string" && override[key]) palette[key] = override[key];
      });
      if (override.types && typeof override.types === "object") {
        for (const key in override.types) {
          if (Object.prototype.hasOwnProperty.call(override.types, key) &&
              typeof override.types[key] === "string") {
            palette.types[key] = override.types[key];
          }
        }
      }
    }
    return palette;
  }

  function resolveType(raw) {
    if (!raw || typeof raw !== "object") return "Other";
    if (typeof raw.type === "string" && TYPE_BY_KEY[raw.type]) return raw.type;
    if (Array.isArray(raw.labels)) {
      for (let i = 0; i < raw.labels.length; i++) {
        if (TYPE_BY_KEY[raw.labels[i]]) return raw.labels[i];
      }
    }
    return "Other";
  }

  function typeMeta(type) {
    return TYPE_BY_KEY[type] || TYPE_BY_KEY.Other;
  }

  /* ---------------------------------------------------------------------- *
   * Public factory
   * ---------------------------------------------------------------------- */
  function create(options) {
    const opts = options && typeof options === "object" ? options : {};
    const canvas = opts.canvas;
    if (!canvas || typeof canvas.getContext !== "function") return makeStub();
    let ctx = null;
    try { ctx = canvas.getContext("2d"); } catch (err) { ctx = null; }
    if (!ctx) return makeStub();
    try {
      return buildEngine(opts, canvas, ctx);
    } catch (err) {
      warn(err);
      return makeStub();
    }
  }

  function makeStub() {
    /* A total no-op instance so callers can wire the engine before the canvas
     * exists without guarding every call. */
    const stub = {
      setData: function () { return stub; },
      setMode: function () { return stub; },
      setTypeFilter: function () { return stub; },
      setFocus: function () { return stub; },
      setSelection: function () { return stub; },
      fit: function () { return stub; },
      zoomBy: function () { return stub; },
      centerOn: function () { return stub; },
      resetView: function () { return stub; },
      resize: function () { return stub; },
      getStats: function () {
        return { nodes: 0, edges: 0, visibleNodes: 0, visibleEdges: 0, mode: "network", k: 1 };
      },
      getDebug: function () {
        return {
          ready: false, mode: "network", dpr: 1, width: 0, height: 0, k: 1,
          nodeCount: 0, edgeCount: 0, positions: [], frameCount: 0,
          lastFrameMs: 0, drawCalls: 0
        };
      },
      destroy: function () { /* no-op */ }
    };
    return stub;
  }

  /* ====================================================================== *
   * Engine instance
   * ====================================================================== */
  function buildEngine(opts, canvas, ctx) {
    /* ---------------------------------------------------------------- state */
    let palette = mergePalette(opts.palette);
    let reducedMotion = typeof opts.reducedMotion === "boolean"
      ? opts.reducedMotion
      : (typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches);

    let cssW = 300;
    let cssH = 150;
    let dpr = 1;
    let lastDpr = 0;

    let minimapEl = null;
    let mctx = null;
    let mCssW = 0;
    let mCssH = 0;
    let mDpr = 1;
    let miniMap = null;

    let nodes = [];
    let edges = [];
    let nodeByKey = new Map();
    let edgeByKey = new Map();
    let adjacency = new Map();
    let incident = new Map();
    let springs = [];
    let typeCounts = new Map();

    let mode = "network";
    let typeFilter = null;          // Set<string> | null
    let selection = null;           // {kind, id, key} | null
    let focusKey = null;
    let hover = null;               // {kind, id, key} | null

    let camera = { k: 1, x: 0, y: 0 };
    let camAnim = null;
    let posTween = null;
    let sim = { active: false, alpha: 0, ticks: 0, maxSpeed: 0 };
    let netPos = null;              // settled network-layout snapshot (Map key → {x,y})
    let layoutMeta = null;          // labels / timeline chrome for non-network modes
    let worldBounds = null;

    let intro = { active: false, start: 0 };
    let dataLoadedOnce = false;
    let viewInitialized = false;
    let fitPending = false;
    let userInteracted = false;
    let viewSig = "";
    let lastViewAt = -1e9;
    let lastDebugAt = -1e9;

    let rafId = 0;
    let destroyed = false;
    let ready = false;
    let frameCount = 0;
    let drawCalls = 0;
    let lastFrameMs = 0;

    let vignette = null;
    let vignetteKey = "";
    let insets = { top: 0, right: 0, bottom: 0, left: 0 };
    let insetsAt = -1e9;

    let drag = null;                // {kind:'node'|'pan', …}
    let pinch = null;               // {d0, worldX, worldY, k0}
    let pointers = new Map();
    let suppressPan = false;
    let miniDrag = false;

    const listeners = [];
    let resizeObserver = null;
    let lastTs = 0;

    /* ------------------------------------------------------------- plumbing */
    function emit(name, payload) {
      const cb = opts[name];
      if (typeof cb !== "function") return;
      try { cb(payload); } catch (err) { warn(err); }
    }

    function listen(target, type, handler, options) {
      if (!target || typeof target.addEventListener !== "function") return;
      target.addEventListener(type, handler, options);
      listeners.push([target, type, handler, options]);
    }

    function unlistenAll() {
      for (let i = 0; i < listeners.length; i++) {
        const entry = listeners[i];
        try { entry[0].removeEventListener(entry[1], entry[2], entry[3]); } catch (err) { /* ignore */ }
      }
      listeners.length = 0;
    }

    function requestFrame(fn) {
      if (typeof requestAnimationFrame === "function") return requestAnimationFrame(fn);
      return setTimeout(function () { fn(nowMs()); }, 16);
    }

    function cancelFrame(id) {
      if (!id) return;
      if (typeof cancelAnimationFrame === "function") cancelAnimationFrame(id);
      else clearTimeout(id);
    }

    function guard(fn) {
      return function guarded() {
        if (destroyed) return api;
        try {
          return fn.apply(null, arguments);
        } catch (err) {
          warn(err);
          return api;
        }
      };
    }

    function safeValue(fn, fallback) {
      return function safe() {
        try {
          return fn.apply(null, arguments);
        } catch (err) {
          warn(err);
          return typeof fallback === "function" ? fallback() : fallback;
        }
      };
    }

    /* ------------------------------------------------------------- data model */
    function buildGraph(data) {
      const source = data && typeof data === "object" ? data : {};
      const rawNodes = Array.isArray(source.nodes) ? source.nodes : [];
      const rawEdges = Array.isArray(source.edges) ? source.edges : [];

      const nextNodes = [];
      const nextByKey = new Map();
      for (let i = 0; i < rawNodes.length; i++) {
        const raw = rawNodes[i];
        if (!raw || typeof raw !== "object" || raw.id == null) continue;
        const key = String(raw.id);
        if (nextByKey.has(key)) continue;
        const name = displayName(raw, raw.id);
        const type = resolveType(raw);
        const node = {
          id: raw.id,
          key: key,
          name: name,
          label: labelFor(name),
          type: type,
          degree: 0,
          radius: 2.6,
          charge: 0,
          summary: typeof raw.summary === "string" ? raw.summary : "",
          aliases: Array.isArray(raw.aliases) ? raw.aliases.slice(0, 16) : [],
          firstAt: parseTime(raw.firstAt != null ? raw.firstAt : raw.first_at),
          lastAt: parseTime(raw.lastAt != null ? raw.lastAt : raw.last_at),
          x: 0, y: 0, px: 0, py: 0, vx: 0, vy: 0, sx: 0, sy: 0,
          pinned: false
        };
        nextNodes.push(node);
        nextByKey.set(key, node);
      }

      const nextEdges = [];
      const nextEdgeByKey = new Map();
      const nextAdj = new Map();
      const nextInc = new Map();
      for (let i = 0; i < nextNodes.length; i++) {
        nextAdj.set(nextNodes[i].key, new Set());
        nextInc.set(nextNodes[i].key, []);
      }

      for (let i = 0; i < rawEdges.length; i++) {
        const raw = rawEdges[i];
        if (!raw || typeof raw !== "object" || raw.id == null) continue;
        const key = String(raw.id);
        if (nextEdgeByKey.has(key)) continue;
        const a = nextByKey.get(String(raw.source));
        const b = nextByKey.get(String(raw.target));
        if (!a || !b) continue; // edges pointing outside the loaded node set are dropped
        const validAt = parseTime(raw.validAt != null ? raw.validAt : raw.valid_at);
        const invalidAt = parseTime(raw.invalidAt != null ? raw.invalidAt : raw.invalid_at);
        const edge = {
          id: raw.id,
          key: key,
          a: a,
          b: b,
          fact: typeof raw.fact === "string" ? raw.fact : "",
          validAt: validAt,
          invalidAt: invalidAt,
          expired: invalidAt != null || raw.expired === true,
          weight: clamp(Number(raw.weight) || 1, 1, 100),
          hash: cxHash("edge:" + key)
        };
        nextEdges.push(edge);
        nextEdgeByKey.set(key, edge);
        a.degree += 1;
        if (a !== b) {
          b.degree += 1;
          nextAdj.get(a.key).add(b.key);
          nextAdj.get(b.key).add(a.key);
        }
        nextInc.get(a.key).push(edge);
        if (b !== a) nextInc.get(b.key).push(edge);
      }

      // One spring per unordered pair keeps multi-fact hub links from exploding.
      const pairMap = new Map();
      for (let i = 0; i < nextEdges.length; i++) {
        const edge = nextEdges[i];
        if (edge.a === edge.b) continue;
        const lo = edge.a.key < edge.b.key ? edge.a.key : edge.b.key;
        const hi = edge.a.key < edge.b.key ? edge.b.key : edge.a.key;
        const pairKey = lo + "\u0000" + hi;
        let pair = pairMap.get(pairKey);
        if (!pair) {
          pair = { a: edge.a, b: edge.b, ideal: SIM.IDEAL_MIN };
          pairMap.set(pairKey, pair);
        }
      }
      pairMap.forEach(function (pair) {
        const factor = clamp(
          (Math.sqrt(pair.a.degree) + Math.sqrt(pair.b.degree)) / 9, 0, 1
        );
        pair.ideal = SIM.IDEAL_MIN + (SIM.IDEAL_MAX - SIM.IDEAL_MIN) * factor;
      });
      const nextSprings = Array.from(pairMap.values());

      const nextTypeCounts = new Map();
      TYPE_ORDER.forEach(function (key) { nextTypeCounts.set(key, 0); });
      for (let i = 0; i < nextNodes.length; i++) {
        const node = nextNodes[i];
        node.radius = radiusForDegree(node.degree);
        node.charge = SIM.CHARGE * node.radius;
        if (node.firstAt == null || node.lastAt == null) {
          const edgesOfNode = nextInc.get(node.key) || [];
          let lo = node.firstAt;
          let hi = node.lastAt;
          for (let j = 0; j < edgesOfNode.length; j++) {
            const stamp = edgesOfNode[j].validAt;
            if (stamp == null) continue;
            if (lo == null || stamp < lo) lo = stamp;
            if (hi == null || stamp > hi) hi = stamp;
          }
          node.firstAt = lo;
          node.lastAt = hi;
        }
        nextTypeCounts.set(node.type, (nextTypeCounts.get(node.type) || 0) + 1);
      }

      return {
        nodes: nextNodes,
        byKey: nextByKey,
        edges: nextEdges,
        edgeByKey: nextEdgeByKey,
        adjacency: nextAdj,
        incident: nextInc,
        springs: nextSprings,
        typeCounts: nextTypeCounts
      };
    }

    function seedPositions() {
      const disc = Math.sqrt(Math.max(1, nodes.length)) * 52;
      for (let i = 0; i < nodes.length; i++) {
        const node = nodes[i];
        const rand = mulberry32(cxHash("tm-graph/seed/" + node.key));
        const angle = rand() * Math.PI * 2;
        const radius = Math.sqrt(rand()) * disc;
        node.x = Math.cos(angle) * radius;
        node.y = Math.sin(angle) * radius;
        node.px = node.x;
        node.py = node.y;
        node.vx = 0;
        node.vy = 0;
        node.pinned = false;
        node.sx = 0;
        node.sy = 0;
      }
    }

    function snapshotPositions() {
      const map = new Map();
      for (let i = 0; i < nodes.length; i++) {
        map.set(nodes[i].key, { x: nodes[i].x, y: nodes[i].y });
      }
      return map;
    }

    function snapParticles() {
      for (let i = 0; i < nodes.length; i++) {
        const node = nodes[i];
        node.px = node.x;
        node.py = node.y;
        node.vx = 0;
        node.vy = 0;
      }
    }

    function applyPositions(map) {
      if (!map) return;
      for (let i = 0; i < nodes.length; i++) {
        const node = nodes[i];
        const point = map.get(node.key);
        if (point && isFinite(point.x) && isFinite(point.y)) {
          node.x = point.x;
          node.y = point.y;
        }
      }
      snapParticles();
    }

    /* ------------------------------------------------------- visibility API */
    function isNodeVisible(node) {
      return !typeFilter || typeFilter.has(node.type);
    }

    function isEdgeVisible(edge) {
      return isNodeVisible(edge.a) && isNodeVisible(edge.b);
    }

    function highlightKey() {
      if (selection && selection.kind === "node") {
        const node = nodeByKey.get(selection.key);
        return node ? node.key : focusKey;
      }
      return focusKey;
    }

    function isEmphasised(node, hk) {
      if (!hk) return true;
      if (node.key === hk) return true;
      const neighbours = adjacency.get(hk);
      return !!(neighbours && neighbours.has(node.key));
    }

    function neighboursOf(key) {
      return adjacency.get(key) || EMPTY_SET;
    }

    function colorForNode(node) {
      return palette.types[node.type] || palette.types.Other || "#8b8b86";
    }

    function colorForType(type) {
      return palette.types[type] || palette.types.Other || "#8b8b86";
    }

    /* ---------------------------------------------------------------- focal */
    function resolveFocal() {
      if (selection && selection.kind === "node") {
        const picked = nodeByKey.get(selection.key);
        if (picked) return picked;
      }
      if (focusKey && nodeByKey.has(focusKey)) return nodeByKey.get(focusKey);
      let best = null;
      for (let i = 0; i < nodes.length; i++) {
        const node = nodes[i];
        if (!isNodeVisible(node)) continue;
        if (!best || node.degree > best.degree) best = node;
      }
      if (best) return best;
      for (let i = 0; i < nodes.length; i++) {
        if (!best || nodes[i].degree > best.degree) best = nodes[i];
      }
      return best;
    }

    /* ------------------------------------------------------------ simulation */
    function simStep() {
      if (!sim.active) return;
      const alpha = sim.alpha;
      const count = nodes.length;
      let i;
      let j;

      // Pairwise repulsion — O(n²) as specified; ~4.6k pairs at the live size,
      // 45k pairs at the 300-node ceiling, still cheap enough for 60fps.
      for (i = 0; i < count; i++) {
        const a = nodes[i];
        for (j = i + 1; j < count; j++) {
          const b = nodes[j];
          let dx = b.x - a.x;
          let dy = b.y - a.y;
          let d2 = dx * dx + dy * dy;
          if (d2 < 0.0001) {
            dx = 0.5 + ((i + j) % 3) * 0.25;
            dy = 0.5 + ((i * 7 + j) % 5) * 0.25;
            d2 = dx * dx + dy * dy;
          }
          const d = Math.sqrt(d2);
          let force = (alpha * SIM.REPULSION * a.charge * b.charge) / d2;
          if (force > SIM.MAX_PAIR_FORCE) force = SIM.MAX_PAIR_FORCE;
          const ux = (dx / d) * force;
          const uy = (dy / d) * force;
          if (a.pinned) {
            if (!b.pinned) { b.vx += ux; b.vy += uy; }
          } else if (b.pinned) {
            a.vx -= ux; a.vy -= uy;
          } else {
            a.vx -= ux;
            a.vy -= uy;
            b.vx += ux;
            b.vy += uy;
          }
        }
      }

      // Springs over unique pairs.
      for (i = 0; i < springs.length; i++) {
        const pair = springs[i];
        const a = pair.a;
        const b = pair.b;
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let d = Math.sqrt(dx * dx + dy * dy);
        if (d < 0.01) { d = 0.01; dx = 0.01; dy = 0; }
        const force = (alpha * SIM.SPRING * (d - pair.ideal)) / d;
        const fx = dx * force;
        const fy = dy * force;
        if (!a.pinned) { a.vx += fx; a.vy += fy; }
        if (!b.pinned) { b.vx -= fx; b.vy -= fy; }
      }

      // Velocity-Verlet style integration: previous position carries momentum,
      // damping bleeds it off, accumulated forces act as this tick's accel.
      let maxSpeed = 0;
      for (i = 0; i < count; i++) {
        const node = nodes[i];
        if (node.pinned) {
          node.px = node.x;
          node.py = node.y;
          node.vx = 0;
          node.vy = 0;
          continue;
        }
        node.vx += -node.x * SIM.GRAVITY * SIM.GRAVITY_SCALE * alpha;
        node.vy += -node.y * SIM.GRAVITY * SIM.GRAVITY_SCALE * alpha;
        const nextX = node.x + (node.x - node.px) * SIM.DAMPING + node.vx;
        const nextY = node.y + (node.y - node.py) * SIM.DAMPING + node.vy;
        node.px = node.x;
        node.py = node.y;
        const speed = Math.sqrt((nextX - node.x) * (nextX - node.x) +
                                (nextY - node.y) * (nextY - node.y));
        if (speed > maxSpeed) maxSpeed = speed;
        node.x = nextX;
        node.y = nextY;
        node.vx = 0;
        node.vy = 0;
      }

      // Minimum-gap collision relaxation (6px gap on top of node radii).
      for (i = 0; i < count; i++) {
        const a = nodes[i];
        for (j = i + 1; j < count; j++) {
          const b = nodes[j];
          if (a.pinned && b.pinned) continue;
          const dx = b.x - a.x;
          const dy = b.y - a.y;
          const d2 = dx * dx + dy * dy;
          const minD = a.radius + b.radius + SIM.COLLISION_GAP;
          if (d2 > minD * minD || d2 < 1e-9) continue;
          const d = Math.sqrt(d2);
          const push = (minD - d) / d;
          if (a.pinned) {
            b.x += dx * push;
            b.y += dy * push;
          } else if (b.pinned) {
            a.x -= dx * push;
            a.y -= dy * push;
          } else {
            const hx = dx * push * 0.5;
            const hy = dy * push * 0.5;
            a.x -= hx;
            a.y -= hy;
            b.x += hx;
            b.y += hy;
          }
        }
      }

      sim.maxSpeed = maxSpeed;
      sim.alpha = alpha * SIM.DECAY;
      sim.ticks += 1;
      if (sim.ticks >= SIM.MAX_TICKS || maxSpeed < SIM.STOP_SPEED) {
        sim.active = false;
      }
    }

    function finalizeSim() {
      if (!sim.active) {
        if (mode === "network" && nodes.length && !netPos) netPos = snapshotPositions();
        return;
      }
      sim.active = true;
      let guardTicks = 0;
      while (sim.active && guardTicks < SIM.MAX_TICKS + 60) {
        simStep();
        guardTicks += 1;
      }
      sim.active = false;
      if (mode === "network") netPos = snapshotPositions();
    }

    function reheatSim(strength) {
      if (mode !== "network") return;
      sim.active = true;
      sim.alpha = Math.max(sim.alpha, strength == null ? 0.3 : strength);
      if (sim.ticks >= SIM.MAX_TICKS - 10) sim.ticks = 0;
      netPos = null;
      fitPending = false;
    }

    function onSimSettled() {
      if (mode === "network") {
        netPos = snapshotPositions();
        if (fitPending && !userInteracted && !reducedMotion) {
          animateCameraTo(fitCameraForPositions(netPos), 420, easeInOutCubic);
        }
      }
      fitPending = false;
    }

    /* --------------------------------------------------------------- layouts */
    function groupByType(list) {
      const groups = new Map();
      for (let i = 0; i < list.length; i++) {
        const node = list[i];
        let bucket = groups.get(node.type);
        if (!bucket) { bucket = []; groups.set(node.type, bucket); }
        bucket.push(node);
      }
      return groups;
    }

    function orderedGroups(groups) {
      const result = [];
      for (let i = 0; i < TYPE_ORDER.length; i++) {
        const list = groups.get(TYPE_ORDER[i]);
        if (list && list.length) result.push({ type: TYPE_ORDER[i], list: list });
      }
      // Defensive: any unexpected type key still gets drawn in the centre band.
      groups.forEach(function (list, type) {
        if (TYPE_BY_KEY[type]) return;
        if (list && list.length) result.push({ type: type, list: list });
      });
      return result;
    }

    function sectorList(groups, total, startAngle, gap) {
      /* Assign contiguous angular sectors proportional to group size and return
       * per-node placements plus sector descriptors for ring labels. */
      const placements = [];
      const sectors = [];
      if (!groups.length || !total) return { placements: placements, sectors: sectors };
      let acc = startAngle;
      const usable = Math.PI * 2 - gap * groups.length;
      for (let g = 0; g < groups.length; g++) {
        const group = groups[g];
        const span = usable * (group.list.length / total);
        const start = acc;
        const end = acc + span;
        acc = end + gap;
        sectors.push({
          type: group.type,
          start: start,
          end: end,
          center: start + span / 2,
          count: group.list.length
        });
        for (let i = 0; i < group.list.length; i++) {
          const t = group.list.length === 1 ? 0.5 : (i + 0.5) / group.list.length;
          placements.push({
            node: group.list[i],
            angle: start + span * t,
            index: i,
            type: group.type
          });
        }
      }
      return { placements: placements, sectors: sectors };
    }

    function orbitLayout() {
      const pos = new Map();
      const labels = [];
      if (!nodes.length) return { pos: pos, meta: { labels: labels } };

      const focal = resolveFocal();
      if (!focal) {
        for (let i = 0; i < nodes.length; i++) pos.set(nodes[i].key, { x: 0, y: 0 });
        return { pos: pos, meta: { labels: labels } };
      }

      pos.set(focal.key, { x: 0, y: 0 });

      const ring1 = [];
      const seen1 = new Set([focal.key]);
      for (let i = 0; i < edges.length; i++) {
        const edge = edges[i];
        if (edge.a.key === focal.key && !seen1.has(edge.b.key)) {
          seen1.add(edge.b.key);
          ring1.push(edge.b);
        } else if (edge.b.key === focal.key && !seen1.has(edge.a.key)) {
          seen1.add(edge.a.key);
          ring1.push(edge.a);
        }
      }

      const ring2 = [];
      const seen2 = new Set(seen1);
      for (let i = 0; i < ring1.length; i++) {
        const neighbours = neighboursOf(ring1[i].key);
        neighbours.forEach(function (key) {
          if (!seen2.has(key)) {
            seen2.add(key);
            const node = nodeByKey.get(key);
            if (node) ring2.push(node);
          }
        });
      }

      const rest = [];
      for (let i = 0; i < nodes.length; i++) {
        if (!seen2.has(nodes[i].key)) rest.push(nodes[i]);
      }

      const n1 = ring1.length;
      const R1 = clamp(ORBIT.R1_BASE + n1 * ORBIT.R1_STEP, ORBIT.R1_MIN, ORBIT.R1_MAX);
      const R2 = R1 + ORBIT.R2_GAP;
      const R3 = R1 + ORBIT.R3_GAP;
      const START = -Math.PI / 2;

      // Ring 1 — neighbours grouped in type order, alternating radii.
      const groups1 = orderedGroups(groupByType(ring1));
      const rings1 = sectorList(groups1, n1, START, 0.05);
      for (let i = 0; i < rings1.placements.length; i++) {
        const placement = rings1.placements[i];
        const radius = R1 + (placement.index % 2 === 1 ? 30 : 0);
        pos.set(placement.node.key, {
          x: Math.cos(placement.angle) * radius,
          y: Math.sin(placement.angle) * radius
        });
      }
      for (let i = 0; i < rings1.sectors.length; i++) {
        const sector = rings1.sectors[i];
        const meta = typeMeta(sector.type);
        if (Math.abs(Math.cos(sector.center)) > ORBIT.LABEL_SKIP_COS) continue;
        labels.push({
          text: meta.long + " \u00b7 " + sector.count,
          x: Math.cos(sector.center) * (R1 + ORBIT.LABEL_OFFSET),
          y: Math.sin(sector.center) * (R1 + ORBIT.LABEL_OFFSET),
          color: colorForType(sector.type)
        });
      }

      // Ring 2 — second hop, interleaved half a sector off ring 1.
      const groups2 = orderedGroups(groupByType(ring2));
      const rings2 = sectorList(groups2, ring2.length, START + 0.05, 0.04);
      for (let i = 0; i < rings2.placements.length; i++) {
        const placement = rings2.placements[i];
        const radius = R2 + (placement.index % 2 === 1 ? 24 : 0);
        pos.set(placement.node.key, {
          x: Math.cos(placement.angle) * radius,
          y: Math.sin(placement.angle) * radius
        });
      }

      // Rest — outer band, type wedges continue outward.
      const groups3 = orderedGroups(groupByType(rest));
      const rings3 = sectorList(groups3, rest.length, START, 0.03);
      for (let i = 0; i < rings3.placements.length; i++) {
        const placement = rings3.placements[i];
        const radius = R3 + (placement.index % 3) * 26;
        pos.set(placement.node.key, {
          x: Math.cos(placement.angle) * radius,
          y: Math.sin(placement.angle) * radius
        });
      }

      for (let i = 0; i < nodes.length; i++) {
        if (!pos.has(nodes[i].key)) pos.set(nodes[i].key, { x: 0, y: 0 });
      }
      return { pos: pos, meta: { labels: labels } };
    }

    function clusterLayout() {
      const pos = new Map();
      const labels = [];
      if (!nodes.length) return { pos: pos, meta: { labels: labels } };

      const groups = orderedGroups(groupByType(nodes));
      const count = Math.max(1, groups.length);
      const orbitRadius = groups.length <= 1 ? 0 : Math.max(CLUSTER.MIN_R, groups.length * CLUSTER.GROUP_STEP);

      for (let g = 0; g < groups.length; g++) {
        const group = groups[g];
        const angle = -Math.PI / 2 + (g / count) * Math.PI * 2;
        const centerX = groups.length <= 1 ? 0 : Math.cos(angle) * orbitRadius;
        const centerY = groups.length <= 1 ? 0 : Math.sin(angle) * orbitRadius;
        const list = group.list.slice().sort(function (a, b) { return b.degree - a.degree; });
        let maxRadius = 0;
        for (let i = 0; i < list.length; i++) {
          const radius = Math.sqrt(i) * CLUSTER.SPIRAL_STEP;
          const theta = i * CLUSTER.GOLDEN_ANGLE;
          pos.set(list[i].key, {
            x: centerX + Math.cos(theta) * radius,
            y: centerY + Math.sin(theta) * radius
          });
          if (radius > maxRadius) maxRadius = radius;
        }
        const meta = typeMeta(group.type);
        labels.push({
          text: meta.long + " \u00b7 " + group.list.length,
          x: centerX,
          y: centerY - maxRadius - CLUSTER.LABEL_PAD,
          color: colorForType(group.type)
        });
      }

      for (let i = 0; i < nodes.length; i++) {
        if (!pos.has(nodes[i].key)) pos.set(nodes[i].key, { x: 0, y: 0 });
      }
      return { pos: pos, meta: { labels: labels } };
    }

    function timelineLayout() {
      const pos = new Map();
      if (!nodes.length) {
        return { pos: pos, meta: { labels: [], timeline: null } };
      }

      let minT = Infinity;
      let maxT = -Infinity;
      for (let i = 0; i < edges.length; i++) {
        const stamp = edges[i].validAt;
        if (stamp == null) continue;
        if (stamp < minT) minT = stamp;
        if (stamp > maxT) maxT = stamp;
      }
      let noDates = false;
      if (!isFinite(minT) || !isFinite(maxT)) {
        for (let i = 0; i < nodes.length; i++) {
          const node = nodes[i];
          const stamp = node.firstAt != null ? node.firstAt : node.lastAt;
          if (stamp == null) continue;
          if (stamp < minT) minT = stamp;
          if (stamp > maxT) maxT = stamp;
        }
        if (!isFinite(minT) || !isFinite(maxT)) {
          noDates = true;
          minT = 0;
          maxT = 0;
        }
      } else {
        for (let i = 0; i < nodes.length; i++) {
          const node = nodes[i];
          const stamp = node.firstAt != null ? node.firstAt : node.lastAt;
          if (stamp == null) continue;
          if (stamp < minT) minT = stamp;
          if (stamp > maxT) maxT = stamp;
        }
      }

      const present = [];
      for (let i = 0; i < TYPE_ORDER.length; i++) {
        if ((typeCounts.get(TYPE_ORDER[i]) || 0) > 0) present.push(TYPE_ORDER[i]);
      }
      const laneCount = Math.max(1, present.length);
      const laneH = TIMELINE.LANES_HEIGHT / laneCount;
      const yTop = -TIMELINE.LANES_HEIGHT / 2;
      const width = TIMELINE.WIDTH;
      const xPad = width * TIMELINE.PAD_FRAC;
      const x0 = -width / 2 + xPad;
      const x1 = width / 2 - xPad;
      const span = maxT - minT;
      const undatedX = x1 + TIMELINE.UNDATED_OFFSET;

      const lanes = [];
      const laneIndex = new Map();
      for (let i = 0; i < present.length; i++) {
        const type = present[i];
        const lane = {
          type: type,
          color: colorForType(type),
          short: typeMeta(type).short,
          count: typeCounts.get(type) || 0,
          y0: yTop + i * laneH,
          y1: yTop + (i + 1) * laneH,
          cy: yTop + (i + 0.5) * laneH
        };
        lanes.push(lane);
        laneIndex.set(type, lane);
      }

      let hasUndated = false;
      for (let i = 0; i < nodes.length; i++) {
        const node = nodes[i];
        const lane = laneIndex.get(node.type) || lanes[0];
        const rand = mulberry32(cxHash("timeline:" + node.key));
        const jitter = (rand() - 0.5) * TIMELINE.JITTER * 2;
        const stamp = node.firstAt != null ? node.firstAt : node.lastAt;
        let x;
        if (noDates || stamp == null) {
          hasUndated = true;
          x = undatedX + (rand() - 0.5) * 70;
        } else if (span <= 0) {
          x = (x0 + x1) / 2;
        } else {
          x = x0 + ((stamp - minT) / span) * (x1 - x0);
        }
        pos.set(node.key, { x: x, y: lane.cy + jitter });
      }

      const grid = [];
      if (!noDates) {
        const start = new Date(minT);
        let year = start.getUTCFullYear();
        let month = start.getUTCMonth();
        let stamp = Date.UTC(year, month, 1);
        let guardMonths = 0;
        while (guardMonths < 72) {
          guardMonths += 1;
          if (stamp > maxT) break;
          if (stamp >= minT - 1) {
            grid.push({
              x: span <= 0 ? (x0 + x1) / 2 : x0 + ((stamp - minT) / span) * (x1 - x0),
              label: monthLabel(stamp)
            });
          }
          month += 1;
          if (month > 11) { month = 0; year += 1; }
          stamp = Date.UTC(year, month, 1);
        }
      }

      return {
        pos: pos,
        meta: {
          labels: [],
          timeline: {
            lanes: lanes,
            grid: grid,
            x0: x0,
            x1: x1,
            yTop: yTop,
            yBottom: yTop + laneCount * laneH,
            laneH: laneH,
            noDates: noDates,
            hasUndated: hasUndated,
            undatedX: undatedX,
            minT: minT,
            maxT: maxT
          }
        }
      };
    }

    function layoutFor(which) {
      if (which === "orbit") return orbitLayout();
      if (which === "clusters") return clusterLayout();
      if (which === "timeline") return timelineLayout();
      // Network: the settled simulation snapshot (never called without data).
      const map = netPos || snapshotPositions();
      const pos = new Map();
      for (let i = 0; i < nodes.length; i++) {
        const node = nodes[i];
        const target = map.get(node.key);
        pos.set(node.key, target ? { x: target.x, y: target.y } : { x: node.x, y: node.y });
      }
      return { pos: pos, meta: null };
    }

    /* ---------------------------------------------------------- transitions */
    function startPosTween(target, duration, fromMap) {
      posTween = null;
      if (!target || !nodes.length) return;
      if (reducedMotion || !(duration > 0)) {
        applyPositions(target);
        return;
      }
      posTween = {
        t0: nowMs(),
        dur: duration,
        from: fromMap || snapshotPositions(),
        to: target
      };
    }

    function updatePosTween(now) {
      if (!posTween) return;
      const t = clamp((now - posTween.t0) / posTween.dur, 0, 1);
      const eased = easeInOutCubic(t);
      for (let i = 0; i < nodes.length; i++) {
        const node = nodes[i];
        const from = posTween.from.get(node.key);
        const to = posTween.to.get(node.key);
        if (!from || !to) continue;
        node.x = lerp(from.x, to.x, eased);
        node.y = lerp(from.y, to.y, eased);
      }
      if (t >= 1) {
        const target = posTween.to;
        posTween = null;
        applyPositions(target);
      }
    }

    function relayoutCurrentMode(duration) {
      if (mode === "network" || !nodes.length) return;
      const displayed = snapshotPositions();
      const layout = layoutFor(mode);
      layoutMeta = layout.meta || null;
      startPosTween(layout.pos, duration == null ? 400 : duration, displayed);
      animateCameraTo(fitCameraForPositions(layout.pos), duration == null ? 400 : duration, easeInOutCubic);
      invalidate();
    }

    /* --------------------------------------------------------------- camera */
    function measureInsets() {
      const time = nowMs();
      if (time - insetsAt < 400) return insets;
      insetsAt = time;
      const next = { top: 0, right: 0, bottom: 0, left: 0 };
      try {
        if (typeof document !== "undefined" && document) {
          const header = document.getElementById("graph-header");
          if (header) {
            const rect = header.getBoundingClientRect();
            if (rect.height > 0 && rect.height < 220 && rect.bottom <= cssH * 0.35) {
              next.top = Math.max(0, rect.bottom);
            }
          }
          const bottom = document.getElementById("graph-bottom");
          if (bottom) {
            const rect = bottom.getBoundingClientRect();
            if (rect.height > 0 && rect.height < 160 && rect.top >= cssH * 0.55) {
              next.bottom = Math.max(0, cssH - rect.top);
            }
          }
          const rail = document.getElementById("rail");
          if (rail) {
            const rect = rail.getBoundingClientRect();
            if (rect.width > 0 && rect.width < cssW * 0.5 && rect.right > 0) {
              next.left = Math.max(0, rect.right);
            }
          }
          const dossier = document.getElementById("dossier");
          if (dossier && dossier.classList && dossier.classList.contains("open")) {
            const rect = dossier.getBoundingClientRect();
            if (rect.width > 0 && rect.left > cssW * 0.55) {
              next.right = Math.max(0, cssW - rect.left);
            }
          }
        }
      } catch (err) { /* chrome measurement is advisory only */ }
      insets = next;
      return insets;
    }

    function availableRect() {
      measureInsets();
      let left = insets.left;
      let top = insets.top;
      let right = cssW - insets.right;
      let bottom = cssH - insets.bottom;
      if (!(right - left > cssW * 0.35)) { left = 0; right = cssW; }
      if (!(bottom - top > cssH * 0.35)) { top = 0; bottom = cssH; }
      return {
        x: left,
        y: top,
        w: Math.max(1, right - left),
        h: Math.max(1, bottom - top)
      };
    }

    function boundsOfPositions(map) {
      let minX = Infinity;
      let maxX = -Infinity;
      let minY = Infinity;
      let maxY = -Infinity;
      let seen = 0;
      for (let i = 0; i < nodes.length; i++) {
        const node = nodes[i];
        if (!map && !isNodeVisible(node)) continue;
        const point = map ? map.get(node.key) : node;
        if (!point || !isFinite(point.x) || !isFinite(point.y)) continue;
        if (point.x < minX) minX = point.x;
        if (point.x > maxX) maxX = point.x;
        if (point.y < minY) minY = point.y;
        if (point.y > maxY) maxY = point.y;
        seen += 1;
      }
      if (!seen) return null;
      return { minX: minX, maxX: maxX, minY: minY, maxY: maxY };
    }

    function fitCameraForBounds(bounds, pad) {
      if (!bounds) return { k: camera.k, x: camera.x, y: camera.y };
      const rect = availableRect();
      const padding = pad == null ? CAMERA.PAD : pad;
      const availW = Math.max(40, rect.w - padding * 2);
      const availH = Math.max(40, rect.h - padding * 2);
      const bw = bounds.maxX - bounds.minX;
      const bh = bounds.maxY - bounds.minY;
      let k;
      if (bw < 1 && bh < 1) {
        k = 1;
      } else {
        k = Math.min(availW / Math.max(bw, 1e-6), availH / Math.max(bh, 1e-6));
      }
      if (!isFinite(k) || k <= 0) k = 1;
      k = clamp(k, CAMERA.MIN_K, CAMERA.FIT_MAX_K);
      const worldX = (bounds.minX + bounds.maxX) / 2;
      const worldY = (bounds.minY + bounds.maxY) / 2;
      return {
        k: k,
        x: rect.x + rect.w / 2 - worldX * k,
        y: rect.y + rect.h / 2 - worldY * k
      };
    }

    function fitCameraForPositions(map) {
      return fitCameraForBounds(boundsOfPositions(map || null));
    }

    function animateCameraTo(target, duration, ease) {
      if (!target) return;
      if (reducedMotion || !(duration > 0)) {
        camera.k = clamp(target.k, CAMERA.MIN_K, CAMERA.MAX_K);
        camera.x = target.x;
        camera.y = target.y;
        camAnim = null;
        emitView(true);
        invalidate();
        return;
      }
      camAnim = {
        from: { k: camera.k, x: camera.x, y: camera.y },
        to: {
          k: clamp(target.k, CAMERA.MIN_K, CAMERA.MAX_K),
          x: target.x,
          y: target.y
        },
        t0: nowMs(),
        dur: duration,
        ease: ease || easeOutCubic
      };
      invalidate();
    }

    function updateCameraAnim(now) {
      if (!camAnim) return;
      const t = clamp((now - camAnim.t0) / camAnim.dur, 0, 1);
      const eased = camAnim.ease(t);
      camera.k = lerp(camAnim.from.k, camAnim.to.k, eased);
      camera.x = lerp(camAnim.from.x, camAnim.to.x, eased);
      camera.y = lerp(camAnim.from.y, camAnim.to.y, eased);
      if (t >= 1) {
        camera.k = camAnim.to.k;
        camera.x = camAnim.to.x;
        camera.y = camAnim.to.y;
        camAnim = null;
        emitView(true);
      } else {
        emitView(false);
      }
    }

    function jumpCameraToFit() {
      const target = fitCameraForPositions(null);
      camera.k = clamp(target.k, CAMERA.MIN_K, CAMERA.MAX_K);
      camera.x = target.x;
      camera.y = target.y;
      camAnim = null;
      viewInitialized = true;
      emitView(true);
    }

    function emitView(force) {
      const time = nowMs();
      const sig = camera.k.toFixed(4) + "/" + camera.x.toFixed(1) + "/" + camera.y.toFixed(1);
      if (sig === viewSig && !force) return;
      if (!force && time - lastViewAt < 100) return;
      viewSig = sig;
      lastViewAt = time;
      emit("onView", { k: camera.k, x: camera.x, y: camera.y });
    }

    function screenToWorld(x, y) {
      return { x: (x - camera.x) / camera.k, y: (y - camera.y) / camera.k };
    }

    function worldToScreen(x, y) {
      return { x: camera.x + x * camera.k, y: camera.y + y * camera.k };
    }

    /* ---------------------------------------------------------------- drawing */
    function startIntroFade(firstPayload) {
      intro.active = false;
      if (!canvas.style) return;
      if (firstPayload && canvas.parentElement && canvas.parentElement.classList) {
        canvas.parentElement.classList.add("g-ready");
      }
      try { canvas.style.transition = ""; } catch (err) { /* ignore */ }
      if (!firstPayload || reducedMotion) {
        try { canvas.style.opacity = "1"; } catch (err) { /* ignore */ }
        return;
      }
      try {
        canvas.style.transition = "none";
        canvas.style.opacity = "0";
        void canvas.offsetWidth; // flush the transparent start state pre-transition
        canvas.style.transition = "opacity " + INTRO_MS + "ms ease-out";
        canvas.style.opacity = "1";
        intro.active = true;
        intro.start = nowMs();
      } catch (err) {
        try { canvas.style.opacity = "1"; } catch (ignored) { /* ignore */ }
      }
    }

    function invalidate() {
      if (destroyed) return;
      if (rafId) return;
      rafId = requestFrame(frame);
    }

    function needsMoreFrames() {
      return sim.active || posTween != null || camAnim != null;
    }

    function frame() {
      rafId = 0;
      if (destroyed) return;
      const now = nowMs();
      update(now);
      draw();
      if (needsMoreFrames() && !rafId) rafId = requestFrame(frame);
    }

    function update(now) {
      if (sim.active) {
        let steps = SIM.STEPS_PER_FRAME;
        while (steps > 0 && sim.active) {
          simStep();
          steps -= 1;
        }
        if (!sim.active) onSimSettled();
      }
      if (posTween) updatePosTween(now);
      if (camAnim) updateCameraAnim(now);
      if (intro.active && now - intro.start >= INTRO_MS + 80) {
        intro.active = false;
        try { canvas.style.transition = ""; } catch (err) { /* ignore */ }
      }
      if (lastDpr && typeof window !== "undefined" && window.devicePixelRatio &&
          Math.abs(window.devicePixelRatio - lastDpr) > 0.01) {
        resizeNow();
      }
    }

    function setLetterSpacing(value) {
      try {
        if ("letterSpacing" in ctx) ctx.letterSpacing = value;
      } catch (err) { /* unsupported: labels still render */ }
    }

    function draw() {
      if (destroyed || !ctx) return;
      const started = nowMs();

      /* The intro fade is applied as a CSS opacity transition on the canvas
       * element rather than an alpha ramp in the draw pass: the compositor
       * fades the frame in, while the canvas bitmap stays fully opaque (so
       * pixel probes and getImageData see the real colours immediately). */
      const introAlpha = 1;

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.globalAlpha = 1;
      ctx.fillStyle = palette.bg;
      ctx.fillRect(0, 0, cssW, cssH);

      // Screen positions for every node (used by hit-testing + labels).
      worldBounds = null;
      let minX = Infinity;
      let maxX = -Infinity;
      let minY = Infinity;
      let maxY = -Infinity;
      for (let i = 0; i < nodes.length; i++) {
        const node = nodes[i];
        node.sx = camera.x + node.x * camera.k;
        node.sy = camera.y + node.y * camera.k;
        if (!isNodeVisible(node)) continue;
        if (node.x < minX) minX = node.x;
        if (node.x > maxX) maxX = node.x;
        if (node.y < minY) minY = node.y;
        if (node.y > maxY) maxY = node.y;
      }
      if (isFinite(minX)) {
        worldBounds = { minX: minX, maxX: maxX, minY: minY, maxY: maxY };
      }

      if (mode === "timeline" && layoutMeta && layoutMeta.timeline) {
        drawTimelineBack(introAlpha);
      }

      drawEdges(introAlpha);
      drawNodes(introAlpha);
      drawGroupLabels(introAlpha);
      drawNodeLabels(introAlpha);
      drawEdgeLabels(introAlpha);
      if (mode === "timeline" && layoutMeta && layoutMeta.timeline) {
        drawTimelineFront(introAlpha);
      }

      ctx.globalAlpha = 1;
      drawVignette();
      drawMinimap();

      frameCount += 1;
      drawCalls += 1;
      lastFrameMs = nowMs() - started;
      if (!ready) ready = true;
      if (nowMs() - lastDebugAt > 500) {
        lastDebugAt = nowMs();
        if (typeof opts.onDebug === "function") emit("onDebug", debugSnapshot());
      }
    }

    function drawVignette() {
      const key = cssW + "x" + cssH;
      if (!vignette || vignetteKey !== key) {
        try {
          const centerX = cssW / 2;
          const centerY = cssH / 2;
          const inner = Math.min(cssW, cssH) * 0.2;
          const outer = Math.max(cssW, cssH) * 0.72;
          const gradient = ctx.createRadialGradient(centerX, centerY, inner, centerX, centerY, outer);
          gradient.addColorStop(0, "rgba(0,0,0,0)");
          gradient.addColorStop(0.6, "rgba(0,0,0,0)");
          gradient.addColorStop(1, "rgba(0,0,0,0.34)");
          vignette = gradient;
          vignetteKey = key;
        } catch (err) {
          return;
        }
      }
      ctx.globalAlpha = 1;
      ctx.fillStyle = vignette;
      ctx.fillRect(0, 0, cssW, cssH);
    }

    function edgeScreenGeometry(edge) {
      const ax = edge.a.sx;
      const ay = edge.a.sy;
      const bx = edge.b.sx;
      const by = edge.b.sy;
      const dx = bx - ax;
      const dy = by - ay;
      const dist = Math.sqrt(dx * dx + dy * dy) || 1;
      const sign = (edge.hash & 1) === 1 ? 1 : -1;
      const bend = sign * Math.min(EDGE_BEND_MAX, dist * 0.1);
      return {
        ax: ax, ay: ay, bx: bx, by: by,
        cx: (ax + bx) / 2 - (dy / dist) * bend,
        cy: (ay + by) / 2 + (dx / dist) * bend
      };
    }

    function strokeEdge(edge, introAlpha, kind) {
      const geometry = edgeScreenGeometry(edge);
      const minX = Math.min(geometry.ax, geometry.bx, geometry.cx);
      const maxX = Math.max(geometry.ax, geometry.bx, geometry.cx);
      const minY = Math.min(geometry.ay, geometry.by, geometry.cy);
      const maxY = Math.max(geometry.ay, geometry.by, geometry.cy);
      if (maxX < -60 || minX > cssW + 60 || maxY < -60 || minY > cssH + 60) return;

      let color = EDGE_COLOR;
      let width = EDGE_WIDTH;
      let alpha = 1;
      // Repeated facts between the same two entities are one weighted
      // connection: log-scaled thickness keeps strong relationships legible
      // without turning the graph into a hairball. EDGE_COLOR already carries
      // the .16 base alpha, so weights only push strength above the floor.
      if (kind === "normal" || kind === "dim" || kind === "active") {
        width = EDGE_WIDTH * (1 + Math.log2(edge.weight || 1) * 0.55);
        alpha = 1 + Math.min(0.9, Math.log2(edge.weight || 1) * 0.18);
      }
      if (kind === "selected") {
        color = palette.signal;
        width = 1.6;
      } else if (kind === "hovered") {
        color = EDGE_SIGNAL_HOT;
        width = 1.4;
      } else if (kind === "active") {
        color = EDGE_SIGNAL;
        width = Math.max(1, width);
      } else if (kind === "dim") {
        alpha *= DIM_ALPHA;
      }
      if (edge.expired && kind !== "selected" && kind !== "hovered") alpha *= 0.5;

      ctx.globalAlpha = introAlpha * alpha;
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      const dashed = edge.expired;
      if (dashed) ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(geometry.ax, geometry.ay);
      ctx.quadraticCurveTo(geometry.cx, geometry.cy, geometry.bx, geometry.by);
      ctx.stroke();
      if (dashed) ctx.setLineDash([]);
    }

    function classifyEdge(edge, hk, hoverNodeKey) {
      const selEdge = selection && selection.kind === "edge" ? selection.key : null;
      const hovEdge = hover && hover.kind === "edge" ? hover.key : null;
      if (edge.key === selEdge) return "selected";
      if (edge.key === hovEdge) return "hovered";
      if (hoverNodeKey && (edge.a.key === hoverNodeKey || edge.b.key === hoverNodeKey)) return "active";
      if (hk && (edge.a.key === hk || edge.b.key === hk)) return "active";
      if (hk) return "dim";
      return "normal";
    }

    function drawEdges(introAlpha) {
      const hk = highlightKey();
      const hoverNodeKey = hover && hover.kind === "node" ? hover.key : null;
      const selEdgeKey = selection && selection.kind === "edge" ? selection.key : null;
      const hoverEdgeKey = hover && hover.kind === "edge" ? hover.key : null;
      let i;

      // Ordinary / dimmed / highlighted edges first…
      for (i = 0; i < edges.length; i++) {
        const edge = edges[i];
        if (!isEdgeVisible(edge)) continue;
        if (edge.key === selEdgeKey || edge.key === hoverEdgeKey) continue;
        strokeEdge(edge, introAlpha, classifyEdge(edge, hk, hoverNodeKey));
      }
      // …then the hovered and selected edges on top.
      if (hoverEdgeKey) {
        const hovered = edgeByKey.get(hoverEdgeKey);
        if (hovered && isEdgeVisible(hovered)) strokeEdge(hovered, introAlpha, "hovered");
      }
      if (selEdgeKey) {
        const selected = edgeByKey.get(selEdgeKey);
        if (selected && isEdgeVisible(selected)) strokeEdge(selected, introAlpha, "selected");
      }
    }

    function drawNodeBody(node, screenX, screenY, screenRadius, worldRadius) {
      const color = colorForNode(node);
      const r = screenRadius;
      ctx.lineWidth = 1;
      ctx.fillStyle = color;
      ctx.strokeStyle = NODE_OUTLINE;

      if (node.type === "Event") {
        const half = r * 1.13;
        ctx.beginPath();
        ctx.moveTo(screenX, screenY - half);
        ctx.lineTo(screenX + half, screenY);
        ctx.lineTo(screenX, screenY + half);
        ctx.lineTo(screenX - half, screenY);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      } else if (node.type === "Topic") {
        const half = Math.max(0.7, r * 0.8);
        const corner = Math.min(1.4, half * 0.4);
        ctx.beginPath();
        ctx.moveTo(screenX - half + corner, screenY - half);
        ctx.lineTo(screenX + half - corner, screenY - half);
        ctx.quadraticCurveTo(screenX + half, screenY - half, screenX + half, screenY - half + corner);
        ctx.lineTo(screenX + half, screenY + half - corner);
        ctx.quadraticCurveTo(screenX + half, screenY + half, screenX + half - corner, screenY + half);
        ctx.lineTo(screenX - half + corner, screenY + half);
        ctx.quadraticCurveTo(screenX - half, screenY + half, screenX - half, screenY + half - corner);
        ctx.lineTo(screenX - half, screenY - half + corner);
        ctx.quadraticCurveTo(screenX - half, screenY - half, screenX - half + corner, screenY - half);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      } else if (node.type === "Commitment") {
        // Dark underlay + 1.4px type-coloured ring keeps the hollow marker
        // separated from the hairline edges behind it.
        ctx.strokeStyle = NODE_OUTLINE;
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        ctx.arc(screenX, screenY, Math.max(1.2, r), 0, Math.PI * 2);
        ctx.stroke();
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(screenX, screenY, Math.max(1.2, r), 0, Math.PI * 2);
        ctx.stroke();
      } else {
        // Person / Other / everything else: filled circle.
        ctx.beginPath();
        ctx.arc(screenX, screenY, Math.max(1.3, r), 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        if (node.type === "Person" && worldRadius > 3.2) {
          ctx.fillStyle = palette.bg;
          ctx.beginPath();
          ctx.arc(screenX, screenY, Math.max(0.8, r * 0.42), 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    function drawSelectionRings(node, screenRadius, introAlpha) {
      if (!node) return;
      const r = Math.max(2, screenRadius);
      const fade = introAlpha == null ? 1 : introAlpha;
      ctx.strokeStyle = palette.sel;
      ctx.lineWidth = 1.2;
      ctx.globalAlpha = fade * 0.92;
      ctx.beginPath();
      ctx.arc(node.sx, node.sy, r + 5, 0, Math.PI * 2);
      ctx.stroke();
      ctx.lineWidth = 1;
      ctx.globalAlpha = fade * 0.45;
      ctx.beginPath();
      ctx.arc(node.sx, node.sy, r + 9, 0, Math.PI * 2);
      ctx.stroke();
    }

    function drawHoverRing(node, screenRadius, introAlpha) {
      const r = Math.max(2, screenRadius);
      ctx.strokeStyle = colorForNode(node);
      ctx.lineWidth = 1.2;
      ctx.globalAlpha = (introAlpha == null ? 1 : introAlpha) * 0.9;
      ctx.beginPath();
      ctx.arc(node.sx, node.sy, r + 3, 0, Math.PI * 2);
      ctx.stroke();
    }

    function drawNodes(introAlpha) {
      const hk = highlightKey();
      const hoverKey = hover && hover.kind === "node" ? hover.key : null;
      const selectionKey = selection && selection.kind === "node" ? selection.key : null;
      const hovNode = hoverKey ? nodeByKey.get(hoverKey) : null;

      const visible = [];
      for (let i = 0; i < nodes.length; i++) {
        if (isNodeVisible(nodes[i])) visible.push(nodes[i]);
      }
      visible.sort(function (a, b) { return a.radius - b.radius; });

      for (let i = 0; i < visible.length; i++) {
        const node = visible[i];
        if (selectionKey && node.key === selectionKey) continue;
        const dimmed = hk ? !isEmphasised(node, hk) : false;
        ctx.globalAlpha = introAlpha * (dimmed ? DIM_ALPHA : 1);
        drawNodeBody(node, node.sx, node.sy, node.radius * camera.k, node.radius);
        if (hoverKey === node.key) drawHoverRing(node, node.radius * camera.k, introAlpha);
      }

      if (selectionKey) {
        const selected = nodeByKey.get(selectionKey);
        if (selected && isNodeVisible(selected)) {
          ctx.globalAlpha = introAlpha;
          drawNodeBody(selected, selected.sx, selected.sy, selected.radius * camera.k, selected.radius);
          drawSelectionRings(selected, selected.radius * camera.k, introAlpha);
        }
      }
      if (hovNode && hoverKey !== selectionKey && isNodeVisible(hovNode)) {
        drawHoverRing(hovNode, hovNode.radius * camera.k, introAlpha);
      }
      ctx.globalAlpha = introAlpha;
    }

    function rectsCollide(rects, candidate) {
      for (let i = 0; i < rects.length; i++) {
        const rect = rects[i];
        if (candidate.x < rect.x + rect.w && candidate.x + candidate.w > rect.x &&
            candidate.y < rect.y + rect.h && candidate.y + candidate.h > rect.y) {
          return true;
        }
      }
      return false;
    }

    function drawNodeLabels(introAlpha) {
      const hk = highlightKey();
      const hoverKey = hover && hover.kind === "node" ? hover.key : null;
      const selectionKey = selection && selection.kind === "node" ? selection.key : null;
      const focusId = focusKey;

      const candidates = [];
      for (let i = 0; i < nodes.length; i++) {
        const node = nodes[i];
        if (!isNodeVisible(node)) continue;
        if (node.sx < -40 || node.sx > cssW + 40 || node.sy < -40 || node.sy > cssH + 40) continue;
        if (hk && !isEmphasised(node, hk)) continue; // dimmed nodes hide labels
        const pinned = node.key === selectionKey || node.key === hoverKey || node.key === focusId;
        const priority = pinned ? 3 : (node.degree >= HUB_DEGREE ? 2 : 0);
        if (priority === 0 && camera.k < LABEL_MIN_K) continue;
        candidates.push({ node: node, priority: priority });
      }
      candidates.sort(function (a, b) {
        if (b.priority !== a.priority) return b.priority - a.priority;
        return b.node.degree - a.node.degree;
      });

      ctx.font = LABEL_FONT;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.lineJoin = "round";
      setLetterSpacing(LABEL_TRACKING);
      const rects = [];
      const cap = Math.min(LABEL_CAP, candidates.length);
      for (let i = 0; i < cap; i++) {
        const node = candidates[i].node;
        const text = node.label;
        const width = ctx.measureText(text).width;
        const radius = Math.max(2, node.radius * camera.k);
        let labelX = node.sx + radius + 5;
        let labelY = node.sy + 3.5;
        if (labelX + width > cssW - 6) labelX = node.sx - radius - 5 - width;
        if (labelX < 4) labelX = 4;
        if (labelY < 8) labelY = 8;
        if (labelY > cssH - 8) labelY = cssH - 8;
        const rect = { x: labelX - 2, y: labelY - 6, w: width + 4, h: 12 };
        if (rectsCollide(rects, rect)) continue;
        rects.push(rect);

        const isHub = node.degree >= HUB_DEGREE;
        const isHot = node.key === selectionKey || node.key === hoverKey || node.key === focusId;
        ctx.globalAlpha = introAlpha * (isHot ? 1 : 0.85);
        ctx.lineWidth = 3;
        ctx.strokeStyle = LABEL_HALO;
        ctx.strokeText(text, labelX, labelY);
        ctx.fillStyle = isHot ? palette.fg : (isHub ? palette.fg : palette.fg2);
        ctx.fillText(text, labelX, labelY);
      }
      setLetterSpacing("0px");
      ctx.globalAlpha = introAlpha;
    }

    function drawGroupLabels(introAlpha) {
      if (!layoutMeta || !layoutMeta.labels || !layoutMeta.labels.length) return;
      ctx.font = MICRO_FONT;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.lineJoin = "round";
      setLetterSpacing("0.8px");
      for (let i = 0; i < layoutMeta.labels.length; i++) {
        const label = layoutMeta.labels[i];
        const point = worldToScreen(label.x, label.y);
        if (point.x < -120 || point.x > cssW + 120 || point.y < -30 || point.y > cssH + 30) continue;
        ctx.globalAlpha = introAlpha * 0.9;
        ctx.lineWidth = 3;
        ctx.strokeStyle = LABEL_HALO;
        ctx.strokeText(label.text, point.x, point.y);
        ctx.fillStyle = palette.fg3;
        ctx.fillText(label.text, point.x, point.y);
      }
      setLetterSpacing("0px");
      ctx.globalAlpha = introAlpha;
    }

    function quadraticPoint(ax, ay, cx, cy, bx, by, t) {
      const mt = 1 - t;
      return {
        x: mt * mt * ax + 2 * mt * t * cx + t * t * bx,
        y: mt * mt * ay + 2 * mt * t * cy + t * t * by
      };
    }

    function drawEdgeLabels(introAlpha) {
      const wanted = [];
      if (hover && hover.kind === "edge") wanted.push(hover.key);
      if (selection && selection.kind === "edge" && wanted.indexOf(selection.key) < 0) {
        wanted.push(selection.key);
      }
      if (!wanted.length) return;
      ctx.font = FACT_FONT;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.lineJoin = "round";
      setLetterSpacing("0.2px");
      for (let i = 0; i < wanted.length; i++) {
        const edge = edgeByKey.get(wanted[i]);
        if (!edge || !isEdgeVisible(edge)) continue;
        const geometry = edgeScreenGeometry(edge);
        const middle = quadraticPoint(
          geometry.ax, geometry.ay, geometry.cx, geometry.cy, geometry.bx, geometry.by, 0.5
        );
        if (middle.x < -200 || middle.x > cssW + 200 || middle.y < -40 || middle.y > cssH + 40) continue;
        const text = shortFact(edge.fact) || "(unlabelled fact)";
        const labelY = middle.y - 10;
        ctx.globalAlpha = introAlpha * 0.95;
        ctx.lineWidth = 3.5;
        ctx.strokeStyle = LABEL_HALO;
        ctx.strokeText(text, middle.x, labelY);
        ctx.fillStyle = palette.signal;
        ctx.fillText(text, middle.x, labelY);
      }
      setLetterSpacing("0px");
      ctx.globalAlpha = introAlpha;
    }

    /* --------------------------------------------------- timeline chrome */
    function drawTimelineBack(introAlpha) {
      const timeline = layoutMeta.timeline;
      const rect = availableRect();
      const topY = timeline.yTop;
      const bottomY = timeline.yBottom;
      let yTopScreen = camera.y + topY * camera.k;
      let yBottomScreen = camera.y + bottomY * camera.k;
      if (yBottomScreen - yTopScreen < 4) {
        const mid = (yTopScreen + yBottomScreen) / 2;
        yTopScreen = mid - 2;
        yBottomScreen = mid + 2;
      }
      const contentLeft = Math.max(rect.x, 0);
      const contentRight = Math.min(rect.x + rect.w, cssW);

      // Lane bands + separators.
      ctx.globalAlpha = introAlpha;
      for (let i = 0; i < timeline.lanes.length; i++) {
        const lane = timeline.lanes[i];
        const laneTop = camera.y + lane.y0 * camera.k;
        const laneBottom = camera.y + lane.y1 * camera.k;
        if (i % 2 === 1) {
          ctx.fillStyle = "rgba(255,255,255,0.012)";
          ctx.fillRect(contentLeft, laneTop, contentRight - contentLeft, laneBottom - laneTop);
        }
        if (i > 0) {
          ctx.strokeStyle = "rgba(31,31,30,0.85)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(contentLeft, laneTop + 0.5);
          ctx.lineTo(contentRight, laneTop + 0.5);
          ctx.stroke();
        }
      }

      // Month gridlines.
      ctx.strokeStyle = "rgba(52,52,52,0.35)";
      ctx.lineWidth = 1;
      for (let i = 0; i < timeline.grid.length; i++) {
        const screenX = camera.x + timeline.grid[i].x * camera.k;
        if (screenX < contentLeft - 2 || screenX > contentRight + 2) continue;
        ctx.beginPath();
        ctx.moveTo(screenX + 0.5, yTopScreen);
        ctx.lineTo(screenX + 0.5, yBottomScreen);
        ctx.stroke();
      }

      // Axis baseline.
      ctx.strokeStyle = "rgba(52,52,52,0.7)";
      ctx.beginPath();
      ctx.moveTo(contentLeft, yBottomScreen + 0.5);
      ctx.lineTo(contentRight, yBottomScreen + 0.5);
      ctx.stroke();
    }

    function drawTimelineFront(introAlpha) {
      const timeline = layoutMeta.timeline;
      const rect = availableRect();
      const insetsNow = measureInsets();
      const leftPad = Math.max(rect.x + 14, insetsNow.left > 0 ? insetsNow.left + 14 : 14);
      const bottomPad = Math.max(14, (insetsNow.bottom || 0) + 14);
      const tickY = Math.min(cssH - 16, cssH - bottomPad);

      ctx.font = TICK_FONT;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.lineJoin = "round";
      setLetterSpacing("0.8px");

      // Lane labels: colour dot + SHORT · count, pinned to the visible left.
      for (let i = 0; i < timeline.lanes.length; i++) {
        const lane = timeline.lanes[i];
        const screenY = camera.y + lane.cy * camera.k;
        if (screenY < rect.y - 8 || screenY > rect.y + rect.h + 8) continue;
        ctx.globalAlpha = introAlpha * 0.9;
        ctx.fillStyle = lane.color;
        ctx.beginPath();
        ctx.arc(leftPad + 2, screenY, 2.2, 0, Math.PI * 2);
        ctx.fill();
        const text = lane.short + " \u00b7 " + lane.count;
        ctx.lineWidth = 3;
        ctx.strokeStyle = LABEL_HALO;
        ctx.strokeText(text, leftPad + 11, screenY);
        ctx.fillStyle = palette.fg3;
        ctx.fillText(text, leftPad + 11, screenY);
      }

      // Month ticks at the bottom of the timeline frame.
      ctx.font = TICK_FONT;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      for (let i = 0; i < timeline.grid.length; i++) {
        const screenX = camera.x + timeline.grid[i].x * camera.k;
        if (screenX < rect.x - 20 || screenX > rect.x + rect.w + 20) continue;
        ctx.globalAlpha = introAlpha * 0.85;
        ctx.fillStyle = palette.fg3;
        ctx.fillText(timeline.grid[i].label, screenX, tickY);
      }

      if (timeline.hasUndated) {
        const screenX = camera.x + timeline.undatedX * camera.k;
        if (screenX > rect.x && screenX < rect.x + rect.w + 40) {
          ctx.globalAlpha = introAlpha * 0.7;
          ctx.fillStyle = palette.fg3;
          ctx.fillText("UNDATED", screenX, camera.y + timeline.yTop * camera.k - 12);
        }
      }

      setLetterSpacing("0px");
      ctx.globalAlpha = introAlpha;
    }

    /* --------------------------------------------------------------- minimap */
    function resizeMinimap() {
      if (!minimapEl) return;
      const width = Math.floor(minimapEl.clientWidth || 0);
      const height = Math.floor(minimapEl.clientHeight || 0);
      const ratio = Math.max(1, Math.min(2, dpr));
      if (width <= 0 || height <= 0) {
        mCssW = 0;
        mCssH = 0;
        miniMap = null;
        return;
      }
      if (width !== mCssW || height !== mCssH || ratio !== mDpr) {
        mCssW = width;
        mCssH = height;
        mDpr = ratio;
        minimapEl.width = Math.max(1, Math.round(width * ratio));
        minimapEl.height = Math.max(1, Math.round(height * ratio));
      }
    }

    function drawMinimap() {
      if (!mctx || mCssW <= 0 || mCssH <= 0) { miniMap = null; return; }
      mctx.setTransform(mDpr, 0, 0, mDpr, 0, 0);
      mctx.globalAlpha = 1;
      mctx.fillStyle = palette.bg;
      mctx.fillRect(0, 0, mCssW, mCssH);

      const bounds = worldBounds;
      if (!bounds) { miniMap = null; return; }
      const pad = 6;
      const bw = Math.max(1, bounds.maxX - bounds.minX);
      const bh = Math.max(1, bounds.maxY - bounds.minY);
      const scale = Math.min((mCssW - pad * 2) / bw, (mCssH - pad * 2) / bh);
      const originX = (mCssW - bw * scale) / 2 - bounds.minX * scale;
      const originY = (mCssH - bh * scale) / 2 - bounds.minY * scale;
      miniMap = { scale: scale, ox: originX, oy: originY };

      for (let i = 0; i < nodes.length; i++) {
        const node = nodes[i];
        if (!isNodeVisible(node)) continue;
        const x = originX + node.x * scale;
        const y = originY + node.y * scale;
        if (x < -2 || x > mCssW + 2 || y < -2 || y > mCssH + 2) continue;
        mctx.fillStyle = colorForNode(node);
        mctx.globalAlpha = 0.8;
        mctx.fillRect(x - 0.6, y - 0.6, 1.2, 1.2);
      }

      // Camera viewport rectangle.
      const topLeft = screenToWorld(0, 0);
      const bottomRight = screenToWorld(cssW, cssH);
      const viewX = originX + topLeft.x * scale;
      const viewY = originY + topLeft.y * scale;
      const viewW = (bottomRight.x - topLeft.x) * scale;
      const viewH = (bottomRight.y - topLeft.y) * scale;
      const clampedX = clamp(viewX, 0.5, Math.max(0.5, mCssW - 0.5));
      const clampedY = clamp(viewY, 0.5, Math.max(0.5, mCssH - 0.5));
      const clampedW = Math.max(0.5, Math.min(viewW, mCssW - clampedX - 0.5));
      const clampedH = Math.max(0.5, Math.min(viewH, mCssH - clampedY - 0.5));
      if (clampedW > 0.5 && clampedH > 0.5) {
        mctx.globalAlpha = 0.55;
        mctx.strokeStyle = palette.fg;
        mctx.lineWidth = 1;
        mctx.strokeRect(clampedX, clampedY, clampedW, clampedH);
      }
      mctx.globalAlpha = 1;
    }

    function minimapWorldPoint(clientX, clientY) {
      if (!miniMap || !minimapEl || mCssW <= 0) return null;
      const rect = minimapEl.getBoundingClientRect();
      // Canvas CSS pixel space is the content box; strip the element border.
      const x = clientX - rect.left - (minimapEl.clientLeft || 0);
      const y = clientY - rect.top - (minimapEl.clientTop || 0);
      return {
        x: (x - miniMap.ox) / miniMap.scale,
        y: (y - miniMap.oy) / miniMap.scale
      };
    }

    function minimapRecenter(clientX, clientY) {
      const point = minimapWorldPoint(clientX, clientY);
      if (!point) return;
      const rect = availableRect();
      camAnim = null;
      camera.x = rect.x + rect.w / 2 - point.x * camera.k;
      camera.y = rect.y + rect.h / 2 - point.y * camera.k;
      userInteracted = true;
      emitView(false);
      invalidate();
    }

    /* ---------------------------------------------------------- sizing */
    function resizeNow() {
      const rect = canvas.getBoundingClientRect ? canvas.getBoundingClientRect() : null;
      let width = rect && rect.width ? rect.width : canvas.clientWidth;
      let height = rect && rect.height ? rect.height : canvas.clientHeight;
      if (!(width > 0)) width = canvas.width || 300;
      if (!(height > 0)) height = canvas.height || 150;
      const ratio = Math.max(1, Math.min(3,
        (typeof window !== "undefined" && window.devicePixelRatio) || 1));
      const nextW = Math.max(1, Math.round(width));
      const nextH = Math.max(1, Math.round(height));
      const changed = nextW !== cssW || nextH !== cssH || ratio !== lastDpr;
      if (!changed) return;
      const oldW = cssW;
      const oldH = cssH;
      const first = lastDpr === 0;
      cssW = nextW;
      cssH = nextH;
      dpr = ratio;
      lastDpr = ratio;
      canvas.width = Math.max(1, Math.round(cssW * dpr));
      canvas.height = Math.max(1, Math.round(cssH * dpr));
      vignette = null;
      vignetteKey = "";
      if (viewInitialized && !first && oldW > 0 && oldH > 0) {
        camera.x += (cssW - oldW) / 2;
        camera.y += (cssH - oldH) / 2;
      }
      resizeMinimap();
      invalidate();
    }

    /* ------------------------------------------------------------- events */
    function canvasPoint(event) {
      const rect = canvas.getBoundingClientRect();
      return { x: event.clientX - rect.left, y: event.clientY - rect.top };
    }

    function distanceToSegment(px, py, ax, ay, bx, by) {
      const dx = bx - ax;
      const dy = by - ay;
      const lengthSquared = dx * dx + dy * dy;
      let t = 0;
      if (lengthSquared > 1e-9) {
        t = ((px - ax) * dx + (py - ay) * dy) / lengthSquared;
        t = clamp(t, 0, 1);
      }
      const x = ax + t * dx;
      const y = ay + t * dy;
      return Math.sqrt((px - x) * (px - x) + (py - y) * (py - y));
    }

    function distanceToQuad(px, py, geometry) {
      let best = Infinity;
      let prev = { x: geometry.ax, y: geometry.ay };
      const steps = 12;
      for (let i = 1; i <= steps; i++) {
        const point = quadraticPoint(
          geometry.ax, geometry.ay, geometry.cx, geometry.cy,
          geometry.bx, geometry.by, i / steps
        );
        const distance = distanceToSegment(px, py, prev.x, prev.y, point.x, point.y);
        if (distance < best) best = distance;
        prev = point;
      }
      return best;
    }

    function hitTest(x, y) {
      let bestNode = null;
      let bestDistance = Infinity;
      let i;
      for (i = 0; i < nodes.length; i++) {
        const node = nodes[i];
        if (!isNodeVisible(node)) continue;
        const screenX = camera.x + node.x * camera.k;
        const screenY = camera.y + node.y * camera.k;
        const radius = Math.max(5, node.radius * camera.k + 3);
        const dx = x - screenX;
        const dy = y - screenY;
        const distance = Math.sqrt(dx * dx + dy * dy);
        if (distance <= radius && distance < bestDistance) {
          bestDistance = distance;
          bestNode = node;
        }
      }
      if (bestNode) return { kind: "node", key: bestNode.key, id: bestNode.id };

      let bestEdge = null;
      bestDistance = Infinity;
      for (i = 0; i < edges.length; i++) {
        const edge = edges[i];
        if (!isEdgeVisible(edge)) continue;
        const geometry = edgeScreenGeometry(edge);
        const bboxPad = EDGE_BEND_MAX + 4;
        if (x < Math.min(geometry.ax, geometry.bx) - bboxPad ||
            x > Math.max(geometry.ax, geometry.bx) + bboxPad ||
            y < Math.min(geometry.ay, geometry.by) - bboxPad ||
            y > Math.max(geometry.ay, geometry.by) + bboxPad) continue;
        const distance = distanceToQuad(x, y, geometry);
        if (distance <= 6 && distance < bestDistance) {
          bestDistance = distance;
          bestEdge = edge;
        }
      }
      return bestEdge ? { kind: "edge", key: bestEdge.key, id: bestEdge.id } : null;
    }

    function normalizeSelection(value) {
      if (value == null) return null;
      if (typeof value !== "object") return undefined;
      if (value.kind === "node") {
        const node = nodeByKey.get(String(value.id));
        return node ? { kind: "node", id: node.id, key: node.key } : undefined;
      }
      if (value.kind === "edge") {
        const edge = edgeByKey.get(String(value.id));
        return edge ? { kind: "edge", id: edge.id, key: edge.key } : undefined;
      }
      return undefined;
    }

    function sameSelection(a, b) {
      if (!a && !b) return true;
      if (!a || !b) return false;
      return a.kind === b.kind && a.key === b.key;
    }

    function applySelection(next, silent, allowRelayout) {
      if (sameSelection(next, selection)) {
        invalidate();
        return;
      }
      selection = next;
      if (allowRelayout !== false && mode === "orbit") {
        relayoutCurrentMode(400);
      } else {
        invalidate();
      }
      if (!silent) {
        emit("onSelect", next ? { kind: next.kind, id: next.id } : null);
      }
    }

    function selectHit(hit) {
      if (!hit) {
        applySelection(null, false, true);
        return;
      }
      if (hit.kind === "node") {
        const node = nodeByKey.get(hit.key);
        if (node) applySelection({ kind: "node", id: node.id, key: node.key }, false, true);
      } else {
        const edge = edgeByKey.get(hit.key);
        if (edge) applySelection({ kind: "edge", id: edge.id, key: edge.key }, false, true);
      }
    }

    function updateHover(hit) {
      const next = hit ? { kind: hit.kind, key: hit.key, id: hit.id } : null;
      const same = (!hover && !next) ||
        (hover && next && hover.kind === next.kind && hover.key === next.key);
      if (same) return;
      hover = next;
      canvas.classList.toggle("hovering", !!next);
      emit("onHover", next ? { kind: next.kind, id: next.id } : null);
      invalidate();
    }

    function startPinch() {
      const values = Array.from(pointers.values());
      if (values.length < 2) return;
      if (drag && drag.kind === "node" && drag.node) drag.node.pinned = false;
      const first = values[0];
      const second = values[1];
      const dx = second.x - first.x;
      const dy = second.y - first.y;
      const distance = Math.sqrt(dx * dx + dy * dy) || 1;
      const midX = (first.x + second.x) / 2;
      const midY = (first.y + second.y) / 2;
      const world = screenToWorld(midX, midY);
      pinch = {
        d0: distance,
        worldX: world.x,
        worldY: world.y,
        k0: camera.k
      };
      drag = null;
      camAnim = null;
    }

    function updatePinch() {
      const values = Array.from(pointers.values());
      if (!pinch || values.length < 2) return;
      const first = values[0];
      const second = values[1];
      const dx = second.x - first.x;
      const dy = second.y - first.y;
      const distance = Math.sqrt(dx * dx + dy * dy) || 1;
      const midX = (first.x + second.x) / 2;
      const midY = (first.y + second.y) / 2;
      const nextK = clamp(pinch.k0 * (distance / pinch.d0), CAMERA.MIN_K, CAMERA.MAX_K);
      camera.k = nextK;
      camera.x = midX - pinch.worldX * nextK;
      camera.y = midY - pinch.worldY * nextK;
      userInteracted = true;
      emitView(false);
      invalidate();
    }

    function onPointerDown(event) {
      if (destroyed) return;
      if (event.pointerType === "mouse" && event.button !== 0) return;
      const point = canvasPoint(event);
      pointers.set(event.pointerId, { x: point.x, y: point.y });
      try { canvas.setPointerCapture(event.pointerId); } catch (err) { /* optional */ }
      camAnim = null;
      if (pointers.size === 2) {
        startPinch();
        return;
      }
      if (pointers.size > 2) return;
      const hit = hitTest(point.x, point.y);
      if (hit && hit.kind === "node") {
        drag = {
          kind: "node",
          node: nodeByKey.get(hit.key),
          startX: point.x,
          startY: point.y,
          moved: false,
          pointerId: event.pointerId
        };
        if (drag.node) drag.node.pinned = true;
      } else {
        drag = {
          kind: "pan",
          startX: point.x,
          startY: point.y,
          camX: camera.x,
          camY: camera.y,
          moved: false,
          pointerId: event.pointerId
        };
      }
      updateHover(hit);
      if (event.pointerType === "touch") event.preventDefault();
    }

    function onPointerMove(event) {
      if (destroyed) return;
      const point = canvasPoint(event);
      const tracked = pointers.get(event.pointerId);
      if (tracked) { tracked.x = point.x; tracked.y = point.y; }
      if (pinch) { updatePinch(); return; }
      if (suppressPan) return;

      if (drag && drag.kind === "node" && drag.node) {
        const dx = point.x - drag.startX;
        const dy = point.y - drag.startY;
        if (!drag.moved && Math.sqrt(dx * dx + dy * dy) > 3) drag.moved = true;
        const world = screenToWorld(point.x, point.y);
        drag.node.x = world.x;
        drag.node.y = world.y;
        drag.node.px = world.x;
        drag.node.py = world.y;
        drag.node.vx = 0;
        drag.node.vy = 0;
        if (mode === "network") {
          reheatSim(0.22);
        }
        userInteracted = true;
        invalidate();
        return;
      }
      if (drag && drag.kind === "pan") {
        const dx = point.x - drag.startX;
        const dy = point.y - drag.startY;
        if (!drag.moved && Math.sqrt(dx * dx + dy * dy) > 3) drag.moved = true;
        camera.x = drag.camX + dx;
        camera.y = drag.camY + dy;
        userInteracted = true;
        emitView(false);
        invalidate();
        return;
      }
      updateHover(hitTest(point.x, point.y));
    }

    function onPointerUp(event) {
      if (destroyed) return;
      pointers.delete(event.pointerId);
      try { canvas.releasePointerCapture(event.pointerId); } catch (err) { /* optional */ }

      if (pinch) {
        if (pointers.size < 2) {
          pinch = null;
          suppressPan = pointers.size > 0;
        }
        if (pointers.size === 0) suppressPan = false;
        return;
      }

      const point = canvasPoint(event);
      if (drag) {
        const wasDrag = drag;
        drag = null;
        if (wasDrag.kind === "node" && wasDrag.node) {
          wasDrag.node.pinned = false;
          if (wasDrag.moved) {
            if (mode === "network") reheatSim(0.28);
            netPos = null;
          } else {
            selectHit({ kind: "node", key: wasDrag.node.key, id: wasDrag.node.id });
          }
        } else if (wasDrag.kind === "pan") {
          if (!wasDrag.moved) selectHit(hitTest(point.x, point.y));
        }
      }
      if (pointers.size === 0) suppressPan = false;
    }

    function onPointerCancel(event) {
      pointers.delete(event.pointerId);
      if (drag) {
        if (drag.kind === "node" && drag.node) drag.node.pinned = false;
        drag = null;
      }
      if (pointers.size < 2) pinch = null;
      if (pointers.size === 0) suppressPan = false;
    }

    function onPointerLeave() {
      if (drag || pinch) return;
      updateHover(null);
    }

    function onWheel(event) {
      if (destroyed) return;
      event.preventDefault();
      const point = canvasPoint(event);
      const factor = Math.exp(-event.deltaY * 0.0015);
      const nextK = clamp(camera.k * factor, CAMERA.MIN_K, CAMERA.MAX_K);
      const world = screenToWorld(point.x, point.y);
      camAnim = null;
      camera.k = nextK;
      camera.x = point.x - world.x * nextK;
      camera.y = point.y - world.y * nextK;
      userInteracted = true;
      emitView(false);
      invalidate();
    }

    function onMinimapDown(event) {
      if (destroyed) return;
      miniDrag = true;
      try { minimapEl.setPointerCapture(event.pointerId); } catch (err) { /* optional */ }
      minimapRecenter(event.clientX, event.clientY);
      event.preventDefault();
    }

    function onMinimapMove(event) {
      if (!miniDrag || destroyed) return;
      minimapRecenter(event.clientX, event.clientY);
    }

    function onMinimapUp(event) {
      miniDrag = false;
      try { minimapEl.releasePointerCapture(event.pointerId); } catch (err) { /* optional */ }
    }

    function onWindowResize() {
      if (destroyed) return;
      resizeNow();
    }

    function attachListeners() {
      listen(canvas, "pointerdown", onPointerDown);
      listen(canvas, "pointermove", onPointerMove);
      listen(canvas, "pointerup", onPointerUp);
      listen(canvas, "pointercancel", onPointerCancel);
      listen(canvas, "pointerleave", onPointerLeave);
      listen(canvas, "wheel", onWheel, { passive: false });
      listen(window, "resize", onWindowResize);
      if (minimapEl) {
        listen(minimapEl, "pointerdown", onMinimapDown);
        listen(minimapEl, "pointermove", onMinimapMove);
        listen(minimapEl, "pointerup", onMinimapUp);
        listen(minimapEl, "pointercancel", onMinimapUp);
      }
      if (typeof ResizeObserver === "function") {
        try {
          resizeObserver = new ResizeObserver(function () {
            if (!destroyed) resizeNow();
          });
          resizeObserver.observe(canvas);
        } catch (err) {
          resizeObserver = null;
        }
      }
    }

    /* ------------------------------------------------------------- setters */
    function setDataInternal(data) {
      const graph = buildGraph(data);
      nodes = graph.nodes;
      nodeByKey = graph.byKey;
      edges = graph.edges;
      edgeByKey = graph.edgeByKey;
      adjacency = graph.adjacency;
      incident = graph.incident;
      springs = graph.springs;
      typeCounts = graph.typeCounts;

      // Drop references that no longer exist in the new dataset.
      if (selection) {
        const stillThere = selection.kind === "node"
          ? nodeByKey.has(selection.key)
          : edgeByKey.has(selection.key);
        if (!stillThere) selection = null;
      }
      if (focusKey && !nodeByKey.has(focusKey)) focusKey = null;
      hover = null;
      if (canvas.classList) canvas.classList.remove("hovering");

      posTween = null;
      camAnim = null;
      drag = null;
      pinch = null;
      pointers.clear();
      suppressPan = false;
      userInteracted = false;
      fitPending = false;
      netPos = null;
      layoutMeta = null;
      worldBounds = null;
      miniMap = null;

      seedPositions();
      sim = { active: false, alpha: 0, ticks: 0, maxSpeed: 0 };

      if (mode === "network") {
        if (reducedMotion) {
          sim = { active: true, alpha: SIM.ALPHA0, ticks: 0, maxSpeed: Infinity };
          finalizeSim();
        } else {
          sim = { active: true, alpha: SIM.ALPHA0, ticks: 0, maxSpeed: Infinity };
          fitPending = true;
        }
      } else {
        const layout = layoutFor(mode);
        layoutMeta = layout.meta || null;
        applyPositions(layout.pos);
      }

      const firstPayload = !dataLoadedOnce && nodes.length > 0;
      dataLoadedOnce = true;
      startIntroFade(firstPayload);

      jumpCameraToFit();
      // Seed/first-frame positions sometimes sit tight; re-fit once settled.
      if (mode === "network" && !reducedMotion) fitPending = true;
      viewInitialized = true;
      invalidate();
    }

    function setModeInternal(nextMode) {
      if (typeof nextMode !== "string" || !MODE_SET.has(nextMode)) return;
      if (nextMode === mode) {
        invalidate();
        return;
      }
      const displayed = snapshotPositions();
      if (mode === "network" && sim.active) finalizeSim();
      if (mode === "network" && !netPos) netPos = snapshotPositions();
      mode = nextMode;
      sim.active = false;

      if (nextMode === "network") {
        if (!netPos) {
          sim = { active: true, alpha: SIM.ALPHA0, ticks: 0, maxSpeed: Infinity };
          finalizeSim();
        }
        if (!netPos) netPos = snapshotPositions();
        layoutMeta = null;
        startPosTween(netPos, TWEEN_MS, displayed);
        animateCameraTo(fitCameraForPositions(netPos), TWEEN_MS, easeInOutCubic);
      } else {
        const layout = layoutFor(nextMode);
        layoutMeta = layout.meta || null;
        startPosTween(layout.pos, TWEEN_MS, displayed);
        animateCameraTo(fitCameraForPositions(layout.pos), TWEEN_MS, easeInOutCubic);
      }
      invalidate();
    }

    function setTypeFilterInternal(types) {
      if (types != null && !(types instanceof Set) && !Array.isArray(types)) return;
      if (types == null) {
        typeFilter = null;
      } else {
        const next = new Set();
        let values = [];
        if (types instanceof Set) values = Array.from(types);
        else if (Array.isArray(types)) values = types;
        for (let i = 0; i < values.length; i++) {
          const key = values[i];
          if (typeof key === "string" && (TYPE_BY_KEY[key] || key === "Other")) next.add(key);
        }
        typeFilter = next;
      }
      invalidate();
    }

    function setFocusInternal(id) {
      if (id == null) {
        if (focusKey != null) {
          focusKey = null;
          if (mode === "orbit") relayoutCurrentMode(400);
          else invalidate();
        }
        return;
      }
      const node = nodeByKey.get(String(id));
      if (!node) return;
      if (focusKey === node.key) return;
      focusKey = node.key;
      if (mode === "orbit") relayoutCurrentMode(400);
      else invalidate();
    }

    function setSelectionInternal(value) {
      const normalized = normalizeSelection(value);
      if (normalized === undefined) return; // unknown id → no-op
      applySelection(normalized, true, true);
    }

    function fitInternal() {
      // During a layout tween, frame the destination rather than a half-moved
      // intermediate frame (important when the app calls fit() right after
      // setData/setMode).
      const target = fitCameraForPositions(posTween ? posTween.to : null);
      animateCameraTo(target, FIT_MS, easeInOutCubic);
    }

    function zoomByInternal(factor) {
      const numeric = Number(factor);
      if (!isFinite(numeric) || numeric <= 0) return;
      const rect = availableRect();
      const centerX = rect.x + rect.w / 2;
      const centerY = rect.y + rect.h / 2;
      const world = screenToWorld(centerX, centerY);
      const nextK = clamp(camera.k * numeric, CAMERA.MIN_K, CAMERA.MAX_K);
      animateCameraTo({
        k: nextK,
        x: centerX - world.x * nextK,
        y: centerY - world.y * nextK
      }, ZOOM_MS, easeOutCubic);
    }

    function centerOnInternal(id) {
      const node = nodeByKey.get(String(id));
      if (!node) return;
      const rect = availableRect();
      const nextK = clamp(Math.max(camera.k, 1), CAMERA.MIN_K, CAMERA.MAX_K);
      const destination = (posTween && posTween.to.get(node.key)) || { x: node.x, y: node.y };
      animateCameraTo({
        k: nextK,
        x: rect.x + rect.w / 2 - destination.x * nextK,
        y: rect.y + rect.h / 2 - destination.y * nextK
      }, 320, easeInOutCubic);
    }

    function resizeInternal() {
      resizeNow();
    }

    /* -------------------------------------------------------------- getters */
    function statsSnapshot() {
      let visibleNodes = 0;
      let visibleEdges = 0;
      for (let i = 0; i < nodes.length; i++) {
        if (isNodeVisible(nodes[i])) visibleNodes += 1;
      }
      for (let i = 0; i < edges.length; i++) {
        if (isEdgeVisible(edges[i])) visibleEdges += 1;
      }
      return {
        nodes: nodes.length,
        edges: edges.length,
        visibleNodes: visibleNodes,
        visibleEdges: visibleEdges,
        mode: mode,
        k: camera.k
      };
    }

    function debugSnapshot() {
      const positions = [];
      for (let i = 0; i < nodes.length; i++) {
        const node = nodes[i];
        positions.push({
          id: node.id,
          x: node.x,
          y: node.y,
          sx: camera.x + node.x * camera.k,
          sy: camera.y + node.y * camera.k
        });
      }
      return {
        ready: ready,
        mode: mode,
        dpr: dpr,
        width: cssW,
        height: cssH,
        k: camera.k,
        nodeCount: nodes.length,
        edgeCount: edges.length,
        positions: positions,
        frameCount: frameCount,
        lastFrameMs: lastFrameMs,
        drawCalls: drawCalls
      };
    }

    /* ---------------------------------------------------------------- teardown */
    function destroyInternal() {
      if (destroyed) return;
      destroyed = true;
      if (rafId) { cancelFrame(rafId); rafId = 0; }
      unlistenAll();
      if (resizeObserver) {
        try { resizeObserver.disconnect(); } catch (err) { /* ignore */ }
        resizeObserver = null;
      }
      if (canvas.classList) canvas.classList.remove("hovering");
      if (canvas.style) {
        try {
          canvas.style.opacity = "";
          canvas.style.transition = "";
        } catch (err) { /* ignore */ }
      }
      nodes = [];
      edges = [];
      nodeByKey = new Map();
      edgeByKey = new Map();
      adjacency = new Map();
      incident = new Map();
      springs = [];
      netPos = null;
      layoutMeta = null;
      posTween = null;
      camAnim = null;
      sim = { active: false, alpha: 0, ticks: 0, maxSpeed: 0 };
      pointers.clear();
      drag = null;
      pinch = null;
      hover = null;
      selection = null;
      focusKey = null;
      opts.onSelect = null;
      opts.onHover = null;
      opts.onView = null;
      opts.onDebug = null;
    }

    /* ------------------------------------------------------------- public API */
    const api = {
      setData: guard(function (data) { setDataInternal(data); return api; }),
      setMode: guard(function (nextMode) { setModeInternal(nextMode); return api; }),
      setTypeFilter: guard(function (types) { setTypeFilterInternal(types); return api; }),
      setFocus: guard(function (id) { setFocusInternal(id); return api; }),
      setSelection: guard(function (value) { setSelectionInternal(value); return api; }),
      fit: guard(function () { fitInternal(); return api; }),
      zoomBy: guard(function (factor) { zoomByInternal(factor); return api; }),
      centerOn: guard(function (id) { centerOnInternal(id); return api; }),
      resetView: guard(function () { fitInternal(); return api; }),
      resize: guard(function () { resizeInternal(); return api; }),
      getStats: safeValue(statsSnapshot, function () {
        return { nodes: 0, edges: 0, visibleNodes: 0, visibleEdges: 0, mode: "network", k: 1 };
      }),
      getDebug: safeValue(debugSnapshot, function () {
        return {
          ready: false, mode: "network", dpr: 1, width: 0, height: 0, k: 1,
          nodeCount: 0, edgeCount: 0, positions: [], frameCount: 0,
          lastFrameMs: 0, drawCalls: 0
        };
      }),
      destroy: function () {
        try { destroyInternal(); } catch (err) { warn(err); }
      }
    };

    // getters stay usable after destroy (return empty arrays / counts)
    const statsAfterDestroy = function () {
      return { nodes: 0, edges: 0, visibleNodes: 0, visibleEdges: 0, mode: mode, k: camera.k };
    };
    const debugAfterDestroy = function () {
      return {
        ready: ready, mode: mode, dpr: dpr, width: cssW, height: cssH, k: camera.k,
        nodeCount: 0, edgeCount: 0, positions: [], frameCount: frameCount,
        lastFrameMs: lastFrameMs, drawCalls: drawCalls
      };
    };
    api.getStats = safeValue(function () {
      return destroyed ? statsAfterDestroy() : statsSnapshot();
    }, { nodes: 0, edges: 0, visibleNodes: 0, visibleEdges: 0, mode: "network", k: 1 });
    api.getDebug = safeValue(function () {
      return destroyed ? debugAfterDestroy() : debugSnapshot();
    }, function () {
      return {
        ready: false, mode: "network", dpr: 1, width: 0, height: 0, k: 1,
        nodeCount: 0, edgeCount: 0, positions: [], frameCount: 0,
        lastFrameMs: 0, drawCalls: 0
      };
    });

    /* ------------------------------------------------------------- boot */
    function boot() {
      palette = mergePalette(opts.palette);
      reducedMotion = typeof opts.reducedMotion === "boolean"
        ? opts.reducedMotion
        : (typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches);
      minimapEl = opts.minimap && typeof opts.minimap.getContext === "function" ? opts.minimap : null;
      if (minimapEl) {
        try { mctx = minimapEl.getContext("2d"); } catch (err) { mctx = null; }
        if (!mctx) minimapEl = null;
      }
      if (canvas.style) {
        canvas.style.touchAction = "none";
        canvas.style.userSelect = "none";
      }
      lastDpr = 0;
      resizeNow();
      attachListeners();
      invalidate(); // paint the empty terminal immediately
    }

    boot();
    return api;
  }

  /* ---------------------------------------------------------------------- *
   * Export
   * ---------------------------------------------------------------------- */
  if (typeof window !== "undefined") {
    window.TMGraph = { create: create, version: VERSION };
  }
})();
