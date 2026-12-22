/*
 * TEMPORAL MEMORY — graph explorer application controller.
 *
 * Classic script (no bundler, no ESM imports), ES2020+, strict mode.
 * Consumes window.TMGraph (engine.js) and the DOM contract from graph.html.
 * Exposes window.TMApp for UI wiring and for the headless acceptance probes.
 *
 * Contract (DESIGN_SPEC §6):
 *   window.TMApp = {
 *     state, reload(), setMode(name), selectNode(id), selectEdge(id),
 *     clearSelection(), setTypeFilter(keysArrayOrNull), focusEntity(name),
 *     getDebug(), getEngine(), getEngineDebug()
 *   };
 *
 * No network requests are made other than GET /api/graph. User/LLM text is
 * escaped through esc() before it is interpolated into HTML.
 */
(function () {
  "use strict";

  /* ------------------------------------------------------------------ *
   * Constants (single source of truth — DESIGN_SPEC §2)                 *
   * ------------------------------------------------------------------ */

  var TYPE_TABLE = [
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

  var TYPE_KEYS = TYPE_TABLE.map(function (t) { return t.key; });

  var TYPE_BY_KEY = (function () {
    var map = Object.create(null);
    TYPE_TABLE.forEach(function (t) { map[t.key] = t; });
    return map;
  })();

  var PALETTE = {
    bg: "#080808",
    fg: "#f1f1ed",
    fg2: "#949494",
    fg3: "#5c5c5a",
    line: "#343434",
    rule: "#1f1f1e",
    signal: "#e8ff00",
    sel: "#ffffff",
    types: (function () {
      var types = Object.create(null);
      TYPE_TABLE.forEach(function (t) { types[t.key] = t.color; });
      return types;
    })()
  };

  var MODES = [
    { name: "network", hint: "FORCE LAYOUT" },
    { name: "orbit", hint: "ORBIT" },
    { name: "clusters", hint: "GROUPED BY TYPE" },
    { name: "timeline", hint: "ORDERED BY VALID TIME" }
  ];

  var MODE_NAMES = MODES.map(function (m) { return m.name; });

  var MONTHS_SHORT = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
    "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"];

  var API_GRAPH = "/api/graph";
  var DEFAULT_DEPTH = 2;
  var DEFAULT_LIMIT = 300;
  var MAX_LIMIT = 500;
  var MAX_INDEX_ROWS = 0; /* 0 = no cap */
  var SEARCH_LIMIT = 8;
  var DOSSIER_FACT_LIMIT = 12;

  /* ------------------------------------------------------------------ *
   * Module state                                                        *
   * ------------------------------------------------------------------ */

  var state = {
    status: "loading",            /* loading | ready | empty | error */
    mode: "network",
    data: { nodes: [], edges: [] },
    connections: [],              /* aggregated entity pairs rendered as edges */
    visible: { nodes: [], edges: [], connections: [] },
    filters: {
      name: "",
      since: "",
      until: "",
      depth: DEFAULT_DEPTH,
      limit: DEFAULT_LIMIT,
      typesOff: []
    },
    selection: null,              /* {kind:'node'|'edge', id} | null */
    searchQuery: "",
    error: null,
    truncated: false,
    found: true,
    typeCounts: emptyTypeCounts(),
    dateDomain: { min: null, max: null },
    coverage: null,               /* corpus extraction coverage, if reported */
    scrubberRatio: 1.0            /* 0.0 .. 1.0 temporal playback slider */
  };

  var engine = null;
  var nodeById = new Map();
  var edgeById = new Map();
  var pairById = new Map();
  var offTypes = new Set();       /* type keys the user switched off */
  var el = {};                    /* cached DOM elements, filled on boot */
  var booted = false;
  var currentAbort = null;
  var requestSeq = 0;
  var searchResults = [];
  var searchIndex = -1;
  var resizeRaf = 0;
  var warned = Object.create(null);

  /* ------------------------------------------------------------------ *
   * Small helpers                                                       *
   * ------------------------------------------------------------------ */

  function emptyTypeCounts() {
    var counts = {};
    TYPE_KEYS.forEach(function (key) { counts[key] = 0; });
    return counts;
  }

  function str(value) {
    return value === null || value === undefined ? "" : String(value);
  }

  function esc(value) {
    return str(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function clamp(value, low, high) {
    return value < low ? low : value > high ? high : value;
  }

  function clampInt(value, low, high, fallback) {
    var n = parseInt(String(value), 10);
    if (!isFinite(n)) return fallback;
    return clamp(n, low, high);
  }

  function warnOnce(key, detail) {
    if (warned[key]) return;
    warned[key] = true;
    try {
      if (window.console && typeof window.console.warn === "function") {
        window.console.warn("[graph] " + key, detail || "");
      }
    } catch (err) { /* ignore */ }
  }

  function qsa(selector, root) {
    try {
      return Array.prototype.slice.call((root || document).querySelectorAll(selector));
    } catch (err) {
      return [];
    }
  }

  function on(node, event, handler, options) {
    if (node && typeof node.addEventListener === "function") {
      node.addEventListener(event, handler, options);
    }
  }

  function closest(target, selector) {
    if (!target || target.nodeType !== 1 || typeof target.closest !== "function") return null;
    return target.closest(selector);
  }

  function isTypingTarget(target) {
    if (!target || target.nodeType !== 1) return false;
    var tag = (target.tagName || "").toUpperCase();
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return true;
    return target.isContentEditable === true;
  }

  /* ------------------------------------------------------------------ *
   * Date / label formatting                                             *
   * ------------------------------------------------------------------ */

  /* YYYY-MM-DD portion of an ISO timestamp. TZ-safe and tolerant of the
   * nanosecond fractions returned by the graph API. */
  function dateOnly(value) {
    var s = str(value);
    var match = /^(\d{4}-\d{2}-\d{2})/.exec(s);
    return match ? match[1] : "";
  }

  function dateMs(value) {
    var day = dateOnly(value);
    if (!day) return null;
    var parsed = Date.parse(day + "T00:00:00Z");
    return isFinite(parsed) ? parsed : null;
  }

  /* Sort helper: newest first, undated last. */
  function byValidAtDesc(a, b) {
    var ta = dateMs(a.validAt);
    var tb = dateMs(b.validAt);
    if (ta === null && tb === null) return 0;
    if (ta === null) return 1;
    if (tb === null) return -1;
    return tb - ta;
  }

  function windowShort() {
    var domain = state.dateDomain || { min: null, max: null };
    if (!domain.min || !domain.max) return "ALL TIME";
    var minMonth = parseInt(domain.min.slice(5, 7), 10) - 1;
    var maxMonth = parseInt(domain.max.slice(5, 7), 10) - 1;
    var minYear = domain.min.slice(0, 4);
    var maxYear = domain.max.slice(0, 4);
    var minLabel = MONTHS_SHORT[minMonth];
    var maxLabel = MONTHS_SHORT[maxMonth];
    if (!minLabel || !maxLabel) return "ALL TIME";
    if (minYear === maxYear) {
      if (minMonth === maxMonth) return minLabel + " " + minYear;
      return minLabel + "\u2013" + maxLabel + " " + minYear;
    }
    return minLabel + " " + minYear + " \u2013 " + maxLabel + " " + maxYear;
  }

  function windowLong() {
    var domain = state.dateDomain || { min: null, max: null };
    if (!domain.min || !domain.max) return "ALL TIME";
    return domain.min + " \u2192 " + domain.max;
  }

  function typeOf(labels) {
    if (Array.isArray(labels)) {
      for (var i = 0; i < labels.length; i += 1) {
        if (TYPE_BY_KEY[labels[i]]) return labels[i];
      }
    }
    return "Other";
  }

  function typeShort(key) {
    return TYPE_BY_KEY[key] ? TYPE_BY_KEY[key].short : "OTHER";
  }

  function typeColor(key) {
    return TYPE_BY_KEY[key] ? TYPE_BY_KEY[key].color : "#8b8b86";
  }

  function shortMessageId(id) {
    var raw = str(id);
    var match = /^msg-(.*)$/.exec(raw);
    var core = match ? match[1] : raw;
    return core.slice(0, 6) || raw.slice(0, 6);
  }

  /* ------------------------------------------------------------------ *
   * URL / filter state                                                  *
   * ------------------------------------------------------------------ */

  function normalizeCoverage(value) {
    if (!value || typeof value !== "object") return null;
    var processed = Number(value.graph_chunks_processed);
    var total = Number(value.graph_chunks_total);
    if (!isFinite(processed) || !isFinite(total) || total <= 0) return null;
    return {
      processed: processed,
      total: total,
      percent: isFinite(Number(value.graph_coverage_percent))
        ? Number(value.graph_coverage_percent) : 0,
      firstAt: str(value.graph_first_at),
      lastAt: str(value.graph_last_at)
    };
  }

  function configDefaults() {
    var cfg = (typeof window.TM_CONFIG === "object" && window.TM_CONFIG) ? window.TM_CONFIG : {};
    return {
      name: str(cfg.name),
      since: str(cfg.since),
      until: str(cfg.until),
      depth: clampInt(cfg.depth, 1, 3, DEFAULT_DEPTH),
      limit: clampInt(cfg.limit, 1, MAX_LIMIT, DEFAULT_LIMIT),
      coverage: normalizeCoverage(cfg.coverage)
    };
  }

  function normalizeFilters(filters) {
    filters = filters || {};
    return {
      name: str(filters.name).trim().slice(0, 200),
      since: str(filters.since).trim().slice(0, 40),
      until: str(filters.until).trim().slice(0, 40),
      depth: clampInt(filters.depth, 1, 3, DEFAULT_DEPTH),
      limit: clampInt(filters.limit, 1, MAX_LIMIT, DEFAULT_LIMIT)
    };
  }

  /* URL params win over server-rendered TM_CONFIG. */
  function readFiltersFromUrl() {
    var defaults = configDefaults();
    var params;
    try {
      params = new URLSearchParams(window.location.search || "");
    } catch (err) {
      return normalizeFilters(defaults);
    }
    var filters = {
      name: defaults.name,
      since: defaults.since,
      until: defaults.until,
      depth: defaults.depth,
      limit: defaults.limit
    };
    ["name", "since", "until"].forEach(function (key) {
      if (params.has(key)) filters[key] = params.get(key) || "";
    });
    if (params.has("depth")) filters.depth = clampInt(params.get("depth"), 1, 3, defaults.depth);
    if (params.has("limit")) filters.limit = clampInt(params.get("limit"), 1, MAX_LIMIT, defaults.limit);
    return normalizeFilters(filters);
  }

  function buildParams(filters) {
    var params = new URLSearchParams();
    params.set("depth", String(filters.depth));
    params.set("limit", String(filters.limit));
    if (filters.name) params.set("name", filters.name);
    if (filters.since) params.set("since", filters.since);
    if (filters.until) params.set("until", filters.until);
    return params;
  }

  function syncUrl(filters, bare) {
    try {
      var path = window.location.pathname || "/ui/graph";
      if (bare) {
        window.history.replaceState(null, "", path);
      } else {
        window.history.replaceState(null, "", path + "?" + buildParams(filters).toString());
      }
    } catch (err) {
      warnOnce("could not sync the URL", err);
    }
  }

  function syncTypesOff() {
    state.filters.typesOff = TYPE_KEYS.filter(function (key) { return offTypes.has(key); });
  }

  function readFiltersFromForm() {
    var current = state.filters;
    var name = el.focusName && "value" in el.focusName ? el.focusName.value : current.name;
    var since = el.filterSince && "value" in el.filterSince ? el.filterSince.value : current.since;
    var until = el.filterUntil && "value" in el.filterUntil ? el.filterUntil.value : current.until;
    var depth = current.depth;
    if (el.filterDepth && "value" in el.filterDepth) {
      depth = clampInt(el.filterDepth.value, 1, 3, current.depth);
    }
    return normalizeFilters({
      name: name,
      since: since,
      until: until,
      depth: depth,
      limit: current.limit
    });
  }

  function populateForm(filters) {
    if (el.focusName && "value" in el.focusName) el.focusName.value = filters.name;
    if (el.filterSince && "value" in el.filterSince) el.filterSince.value = filters.since;
    if (el.filterUntil && "value" in el.filterUntil) el.filterUntil.value = filters.until;
    if (el.filterDepth && "value" in el.filterDepth) el.filterDepth.value = String(filters.depth);
  }

  /* ------------------------------------------------------------------ *
   * Engine plumbing                                                     *
   * ------------------------------------------------------------------ */

  function engineCall(method) {
    if (!engine) return undefined;
    var fn = engine[method];
    if (typeof fn !== "function") return undefined;
    try {
      return fn.apply(engine, Array.prototype.slice.call(arguments, 1));
    } catch (err) {
      warnOnce("engine." + method + " failed", err);
      return undefined;
    }
  }

  function createEngine() {
    if (!el.net) return;
    var factory = window.TMGraph;
    if (!factory || typeof factory.create !== "function") {
      warnOnce("window.TMGraph is unavailable; canvas rendering disabled");
      return;
    }
    try {
      engine = factory.create({
        canvas: el.net,
        minimap: el.minimap || null,
        palette: PALETTE,
        onSelect: handleEngineSelect,
        onHover: handleEngineHover,
        onView: function () { /* view changes are reflected by the engine itself */ }
      });
    } catch (err) {
      engine = null;
      warnOnce("engine create() failed", err);
    }
  }

  function handleEngineSelect(selection) {
    try {
      if (!selection) {
        clearSelection();
        return;
      }
      if (selection.kind === "node") selectNode(selection.id, { center: false });
      else if (selection.kind === "edge") selectEdge(selection.id);
    } catch (err) {
      warnOnce("selection handler failed", err);
    }
  }

  function handleEngineHover(selection) {
    if (!el.net || !el.net.classList) return;
    el.net.classList.toggle("hovering", !!selection);
  }

  function activeTypeSet() {
    if (offTypes.size === 0) return null;
    var active = TYPE_KEYS.filter(function (key) {
      return !offTypes.has(key) && (state.typeCounts[key] || 0) > 0;
    });
    return new Set(active);
  }

  function focusNodeId() {
    var wanted = str(state.filters.name).trim().toLowerCase();
    if (!wanted) return null;
    var nodes = state.data.nodes;
    for (var i = 0; i < nodes.length; i += 1) {
      if (nodes[i].name.toLowerCase() === wanted) return nodes[i].id;
    }
    for (var j = 0; j < nodes.length; j += 1) {
      if (nodes[j].name.toLowerCase().indexOf(wanted) !== -1) return nodes[j].id;
    }
    return null;
  }

  function syncEngine() {
    if (!engine) return;
    engineCall("setData", { nodes: state.data.nodes, edges: state.visible.connections });
    engineCall("setTypeFilter", activeTypeSet());
    engineCall("setFocus", focusNodeId());
    engineCall("setMode", state.mode);
    if (state.selection && selectionResolvable(state.selection)) {
      engineCall("setSelection", state.selection);
    } else {
      state.selection = null;
      engineCall("setSelection", null);
    }
    engineCall("fit");
  }

  function selectionResolvable(selection) {
    if (!selection) return false;
    if (selection.kind === "node") return nodeById.has(selection.id);
    if (selection.kind === "edge") return pairById.has(selection.id);
    return false;
  }

  /* ------------------------------------------------------------------ *
   * Data derivation                                                     *
   * ------------------------------------------------------------------ */

  function deriveGraph(nodesRaw, edgesRaw) {
    var degree = Object.create(null);
    var nodes = [];
    var edges = [];
    var nodeMap = new Map();
    var edgeMap = new Map();
    var firstDates = Object.create(null);
    var lastDates = Object.create(null);
    var firstAt = Object.create(null);
    var lastAt = Object.create(null);
    var counts = emptyTypeCounts();
    var min = null;
    var max = null;
    var i;

    for (i = 0; i < edgesRaw.length; i += 1) {
      var rawEdge = edgesRaw[i];
      if (!rawEdge || rawEdge.source === undefined || rawEdge.target === undefined) continue;
      var source = str(rawEdge.source);
      var target = str(rawEdge.target);
      degree[source] = (degree[source] || 0) + 1;
      degree[target] = (degree[target] || 0) + 1;
    }

    for (i = 0; i < nodesRaw.length; i += 1) {
      var rawNode = nodesRaw[i];
      if (!rawNode || rawNode.id === undefined) continue;
      var id = str(rawNode.id);
      if (nodeMap.has(id)) continue;
      var type = typeOf(rawNode.labels);
      var node = {
        id: id,
        name: str(rawNode.name) || id,
        labels: Array.isArray(rawNode.labels) ? rawNode.labels.slice() : [],
        type: type,
        degree: degree[id] || 0,
        firstAt: null,
        lastAt: null,
        summary: str(rawNode.summary),
        aliases: Array.isArray(rawNode.aliases)
          ? rawNode.aliases.filter(function (a) { return typeof a === "string" && a.length > 0; })
          : []
      };
      counts[type] = (counts[type] || 0) + 1;
      nodeMap.set(id, node);
      nodes.push(node);
    }

    for (i = 0; i < edgesRaw.length; i += 1) {
      var raw = edgesRaw[i];
      if (!raw || raw.id === undefined) continue;
      var edgeId = str(raw.id);
      if (edgeMap.has(edgeId)) continue;
      var edge = {
        id: edgeId,
        source: str(raw.source),
        target: str(raw.target),
        fact: str(raw.fact),
        validAt: raw.valid_at ? str(raw.valid_at) : null,
        invalidAt: raw.invalid_at ? str(raw.invalid_at) : null,
        expired: !!raw.invalid_at,
        evidence: Array.isArray(raw.evidence) ? raw.evidence : []
      };
      edgeMap.set(edgeId, edge);
      edges.push(edge);

      var day = dateOnly(edge.validAt);
      if (day) {
        if (min === null || day < min) min = day;
        if (max === null || day > max) max = day;
        var endpoints = [edge.source, edge.target];
        for (var e = 0; e < endpoints.length; e += 1) {
          var endpoint = endpoints[e];
          if (firstDates[endpoint] === undefined || day < firstDates[endpoint]) {
            firstDates[endpoint] = day;
            firstAt[endpoint] = edge.validAt;
          }
          if (lastDates[endpoint] === undefined || day > lastDates[endpoint]) {
            lastDates[endpoint] = day;
            lastAt[endpoint] = edge.validAt;
          }
        }
      }
    }

    // Repeated facts between the same two entities are aggregated into one
    // weighted connection for rendering: the raw fact list keeps every fact
    // (dossiers, evidence, citations), while the canvas draws one line per
    // entity pair with log-scaled weight. This is what keeps a hub-heavy
    // personal graph legible instead of a hairball star.
    var pairMap = new Map();
    var connDegree = Object.create(null);
    edges.forEach(function (edge) {
      var a = edge.source;
      var b = edge.target;
      if (!a || !b || a === b) return;
      if (!nodeMap.has(a) || !nodeMap.has(b)) return;
      var key = a < b ? a + "|" + b : b + "|" + a;
      var pair = pairMap.get(key);
      if (!pair) {
        pair = {
          id: "pair:" + key,
          key: key,
          source: a,
          target: b,
          fact: edge.fact || "",
          validAt: null,
          invalidAt: null,
          expired: true,
          evidence: [],
          weight: 0
        };
        pairMap.set(key, pair);
      }
      pair.weight += 1;
      if (!pair.validAt || (edge.validAt && edge.validAt > pair.validAt)) {
        pair.validAt = edge.validAt;
        pair.fact = edge.fact || "";
        pair.evidence = edge.evidence || [];
      }
      if (!edge.expired) pair.expired = false;
      if (edge.invalidAt && (!pair.invalidAt || edge.invalidAt > pair.invalidAt)) {
        pair.invalidAt = edge.invalidAt;
      }
      connDegree[a] = (connDegree[a] || 0) + 1;
      connDegree[b] = (connDegree[b] || 0) + 1;
    });
    var connections = [];
    pairMap.forEach(function (pair) { connections.push(pair); });
    connections.sort(function (a, b) {
      if (b.weight !== a.weight) return b.weight - a.weight;
      return a.key < b.key ? -1 : a.key > b.key ? 1 : 0;
    });
    /* Lookups by the id the engine emits on selection ("pair:<a>|<b>"). */
    var pairById = new Map();
    connections.forEach(function (pair) { pairById.set(pair.id, pair); });

    nodes.forEach(function (node) {
      node.degree = connDegree[node.id] || 0;
      node.firstAt = firstAt[node.id] || null;
      node.lastAt = lastAt[node.id] || null;
    });

    nodes.sort(function (a, b) {
      if (b.degree !== a.degree) return b.degree - a.degree;
      return a.name.localeCompare(b.name, undefined, { sensitivity: "base" });
    });

    return {
      nodes: nodes,
      edges: edges,
      connections: connections,
      nodeById: nodeMap,
      edgeById: edgeMap,
      pairById: pairById,
      typeCounts: counts,
      dateDomain: { min: min, max: max }
    };
  }

  function applyDerived(derived) {
    state.data = { nodes: derived.nodes, edges: derived.edges };
    state.connections = derived.connections;
    nodeById = derived.nodeById;
    edgeById = derived.edgeById;
    pairById = derived.pairById;
    state.typeCounts = derived.typeCounts;
    state.dateDomain = derived.dateDomain;
    computeVisible();
  }

  function resetData() {
    state.data = { nodes: [], edges: [] };
    state.connections = [];
    state.visible = { nodes: [], edges: [], connections: [] };
    state.typeCounts = emptyTypeCounts();
    state.dateDomain = { min: null, max: null };
    state.selection = null;
    state.scrubberRatio = 1.0;
    if (el.timeScrubber) el.timeScrubber.value = "100";
    if (el.scrubberReset) el.scrubberReset.hidden = true;
    updateScrubberLabel();
    nodeById = new Map();
    edgeById = new Map();
    pairById = new Map();
    if (engine) {
      engineCall("setData", { nodes: [], edges: [] });
      engineCall("setSelection", null);
    }
    closeDossier();
    if (el.railIndex) el.railIndex.innerHTML = "";
    highlightIndexRow();
  }

  function computeVisible() {
    var nodes = state.data.nodes.filter(function (node) {
      return !offTypes.has(node.type);
    });
    var ids = new Set();
    nodes.forEach(function (node) { ids.add(node.id); });
    var edges = state.data.edges.filter(function (edge) {
      return ids.has(edge.source) && ids.has(edge.target);
    });
    var connections = (state.connections || []).filter(function (pair) {
      if (!ids.has(pair.source) || !ids.has(pair.target)) return false;
      if (state.scrubberRatio !== undefined && state.scrubberRatio < 1.0 && state.dateDomain && state.dateDomain.min && state.dateDomain.max) {
        var minMs = dateMs(state.dateDomain.min);
        var maxMs = dateMs(state.dateDomain.max);
        if (minMs && maxMs && maxMs > minMs) {
          var targetMs = minMs + (maxMs - minMs) * state.scrubberRatio;
          var pairMs = dateMs(pair.validAt);
          if (pairMs && pairMs > targetMs) return false;
        }
      }
      return true;
    });

    if (state.scrubberRatio !== undefined && state.scrubberRatio < 1.0) {
      var activeIds = new Set();
      connections.forEach(function (c) {
        activeIds.add(c.source);
        activeIds.add(c.target);
      });
      var focalId = focusNodeId();
      nodes = nodes.filter(function (node) {
        return activeIds.has(node.id) || (focalId && node.id === focalId);
      });
    }

    state.visible = { nodes: nodes, edges: edges, connections: connections };
    return state.visible;
  }

  /* ------------------------------------------------------------------ *
   * Fetch / status transitions                                          *
   * ------------------------------------------------------------------ */

  function setBodyStatus(status) {
    try {
      document.body.dataset.status = status;
    } catch (err) { /* ignore */ }
  }

  function setStatus(text, title) {
    if (!el.status) return;
    el.status.textContent = text;
    el.status.title = title === undefined ? "" : title;
  }

  function setModeHint(text) {
    if (el.modeHint) el.modeHint.textContent = text;
  }

  function setHealth(text, cls) {
    if (el.healthText) el.healthText.textContent = text;
    if (!el.healthDot || !el.healthDot.classList) return;
    el.healthDot.classList.remove("ok", "warn", "down");
    if (cls) el.healthDot.classList.add(cls);
  }

  function baseStatus() {
    if (state.status === "loading") return "Loading graph\u2026";
    if (state.status === "error") return "GRAPH OFFLINE";
    if (state.status === "empty") {
      return state.found === false ? "NO MATCHING ENTITY" : "NO EXTRACTED DATA";
    }
    var text = state.data.nodes.length + " ENTITIES \u00b7 "
      + state.data.edges.length + " FACTS";
    var connectionCount = (state.visible.connections || []).length;
    if (connectionCount && connectionCount !== state.visible.edges.length) {
      text += " \u00b7 " + connectionCount + " CONNECTIONS";
    }
    if (state.truncated) text += " \u00b7 CAPPED, NARROW FILTERS";
    if (state.coverage && state.coverage.processed < state.coverage.total) {
      text += " \u00b7 EXTRACTED " + state.coverage.processed
        + "/" + state.coverage.total + " CHUNKS";
    }
    return text;
  }

  function coverageTitle() {
    var coverage = state.coverage;
    if (!coverage || coverage.processed >= coverage.total) return "";
    var text = "Graph views only include extracted chunks ("
      + coverage.processed + " of " + coverage.total + ", "
      + coverage.percent + "%); search and Ask use the whole archive.";
    if (coverage.firstAt && coverage.lastAt) {
      text += " Extracted " + str(coverage.firstAt).slice(0, 10)
        + " to " + str(coverage.lastAt).slice(0, 10) + ".";
    }
    return text;
  }

  function refreshStatus() {
    if (state.status !== "ready") {
      setStatus(baseStatus(), coverageTitle());
      return;
    }
    if (state.data.nodes.length > 0 && state.visible.nodes.length === 0) {
      setStatus("ALL TYPES HIDDEN", coverageTitle());
      return;
    }
    setStatus(baseStatus(), coverageTitle());
  }

  function showEmpty(title, body, options) {
    options = options || {};
    if (el.emptyTitle) el.emptyTitle.textContent = title;
    if (el.emptyBody) el.emptyBody.textContent = body;
    if (el.emptyRetry) setHidden(el.emptyRetry, !options.retry);
    if (el.emptyClear) setHidden(el.emptyClear, !options.clear);
    if (el.emptyActions) setHidden(el.emptyActions, !(options.retry || options.clear));
    if (el.empty) {
      el.empty.hidden = false;
      el.empty.style.display = "flex";
    }
  }

  function hideEmpty() {
    if (!el.empty) return;
    el.empty.hidden = true;
    el.empty.style.display = "none";
  }

  function setHidden(node, hidden) {
    node.hidden = !!hidden;
    /* Inline display keeps the state authoritative even if W2's CSS sets a
     * display value on the element. */
    if (hidden) node.style.display = "none";
    else node.style.display = "";
  }

  function unavailableBody(detail) {
    var text = str(detail).toLowerCase();
    if (text.indexOf("sqlite") !== -1) {
      return "SQLite is unavailable; check the database file.";
    }
    if (text.indexOf("graph") !== -1) {
      return "The temporal graph is not reachable. Start Neo4j and reload.";
    }
    if (str(detail).length > 0 && str(detail).length < 180) return str(detail);
    return "The temporal graph is not reachable. Start Neo4j and reload.";
  }

  function reload() {
    fetchGraph(state.filters);
  }

  function fetchGraph(filters) {
    if (currentAbort) {
      try { currentAbort.abort(); } catch (err) { /* ignore */ }
    }
    var seq = ++requestSeq;
    var controller = (typeof AbortController === "function") ? new AbortController() : null;
    currentAbort = controller;

    state.status = "loading";
    state.error = null;
    setBodyStatus("loading");
    setHealth("DEGRADED", "warn");
    setStatus("Loading graph\u2026");
    hideEmpty();
    closeSearchResults();

    var url = API_GRAPH + "?" + buildParams(filters).toString();

    fetch(url, {
      method: "GET",
      headers: { Accept: "application/json" },
      cache: "no-store",
      signal: controller ? controller.signal : undefined
    }).then(function (response) {
      return response.json().catch(function () { return null; }).then(function (payload) {
        return { response: response, payload: payload };
      });
    }).then(function (result) {
      if (seq !== requestSeq) return;
      currentAbort = null;
      var response = result.response;
      var payload = result.payload;
      if (!response.ok) {
        var detail = payload && payload.detail ? payload.detail : null;
        handleUnavailable(detail);
        return;
      }
      if (!payload || typeof payload !== "object") {
        handleUnavailable("Malformed graph response.");
        return;
      }
      handlePayload(payload);
    }).catch(function (error) {
      if (seq !== requestSeq) return;
      currentAbort = null;
      if (error && (error.name === "AbortError" || error.code === 20)) return;
      handleUnavailable(null);
    });
  }

  function handleUnavailable(detail) {
    var hasData = state.data.nodes.length > 0;
    state.status = "error";
    state.error = detail || "graph unavailable";
    state.found = false;
    setBodyStatus("error");
    setHealth("OFFLINE", "down");
    if (!hasData) {
      resetData();
      if (el.railTypeList) el.railTypeList.innerHTML = "";
      if (el.railCount) el.railCount.textContent = "0";
    }
    showEmpty(
      "GRAPH UNAVAILABLE",
      unavailableBody(detail),
      { retry: true, clear: false }
    );
    renderStats();
    setModeHint(modeHint(state.mode));
    refreshStatus();
  }

  function handlePayload(payload) {
    var nodesRaw = Array.isArray(payload.nodes) ? payload.nodes : [];
    var edgesRaw = Array.isArray(payload.edges) ? payload.edges : [];
    var found = payload.found !== false;
    var truncated = payload.truncated === true;
    var i;

    if (!found) {
      state.status = "empty";
      state.found = false;
      state.truncated = false;
      state.error = null;
      resetData();
      setBodyStatus("empty");
      setHealth("LIVE", "ok");
      renderRailTypes();
      renderRailIndex();
      renderStats();
      var name = str(state.filters.name).trim();
      showEmpty(
        name
          ? "NO ENTITY MATCHES \u201C" + name + "\u201D"
          : "NO ENTITY MATCHES",
        "Adjust the focal entity or clear the filters.",
        { retry: false, clear: !!name }
      );
      setModeHint(modeHint(state.mode));
      refreshStatus();
      return;
    }

    if (nodesRaw.length === 0) {
      state.status = "empty";
      state.found = true;
      state.truncated = truncated;
      state.error = null;
      resetData();
      setBodyStatus("empty");
      setHealth("LIVE", "ok");
      renderRailTypes();
      renderRailIndex();
      renderStats();
      showEmpty(
        "NO EXTRACTED DATA",
        "Ingest chats and run extraction first.",
        { retry: false, clear: false }
      );
      setModeHint(modeHint(state.mode));
      refreshStatus();
      return;
    }

    var derived;
    try {
      derived = deriveGraph(nodesRaw, edgesRaw);
    } catch (err) {
      warnOnce("could not derive graph data", err);
      handleUnavailable("Malformed graph response.");
      return;
    }

    applyDerived(derived);
    state.status = "ready";
    state.found = true;
    state.truncated = truncated;
    state.error = null;

    if (state.selection && !selectionResolvable(state.selection)) {
      state.selection = null;
      closeDossier();
    }
    syncTypesOff();
    if (el.focusName && "value" in el.focusName) {
      /* keep the form in sync with the committed filters */
      populateForm(state.filters);
    }

    renderRailTypes();
    renderRailIndex();
    renderStats();
    hideEmpty();
    setBodyStatus("ready");
    setHealth("LIVE", "ok");
    syncEngine();
    updateModeButtons();
    setModeHint(modeHint(state.mode));

    if (state.selection && state.selection.kind === "node" && nodeById.has(state.selection.id)) {
      renderNodeDossier(nodeById.get(state.selection.id));
      openDossier();
    } else if (state.selection && state.selection.kind === "edge" && edgeById.has(state.selection.id)) {
      renderEdgeDossier(edgeById.get(state.selection.id));
      openDossier();
    } else {
      closeDossier();
    }
    highlightIndexRow();
    refreshStatus();

    var query = el.search && "value" in el.search ? el.search.value : "";
    if (str(query).trim()) runSearch(query);
    else closeSearchResults();
  }

  /* ------------------------------------------------------------------ *
   * Rail / stats rendering                                              *
   * ------------------------------------------------------------------ */

  function renderRailTypes() {
    if (!el.railTypeList) return;
    var rows = [];
    for (var i = 0; i < TYPE_TABLE.length; i += 1) {
      var type = TYPE_TABLE[i];
      var count = state.typeCounts[type.key] || 0;
      var isOff = count === 0 || offTypes.has(type.key);
      rows.push(
        '<button type="button" class="g-type-row' + (isOff ? " off" : "") + '"'
        + ' data-type="' + esc(type.key) + '"'
        + ' aria-pressed="' + (isOff ? "false" : "true") + '"'
        + (count === 0 ? " disabled" : "") + ">"
        + '<span class="g-type-dot" style="color:' + type.color + '"></span>'
        + '<span class="g-type-label">' + esc(type.long) + "</span>"
        + '<span class="g-type-n">' + count + "</span>"
        + "</button>"
      );
    }
    el.railTypeList.innerHTML = rows.join("");
    updateTypeRows();
  }

  function updateTypeRows() {
    if (!el.railTypeList) return;
    var rows = qsa(".g-type-row", el.railTypeList);
    for (var i = 0; i < rows.length; i += 1) {
      var row = rows[i];
      var key = row.getAttribute("data-type");
      if (!key || !TYPE_BY_KEY[key]) continue;
      var count = state.typeCounts[key] || 0;
      var disabled = count === 0;
      var isOff = disabled || offTypes.has(key);
      row.disabled = disabled;
      row.setAttribute("aria-pressed", isOff ? "false" : "true");
      if (isOff) row.classList.add("off");
      else row.classList.remove("off");
      var number = row.querySelector(".g-type-n");
      if (number) number.textContent = String(count);
    }
  }

  function renderRailIndex() {
    if (!el.railIndex) return;
    var nodes = state.data.nodes.slice();
    nodes.sort(function (a, b) {
      return a.name.localeCompare(b.name, undefined, { sensitivity: "base" });
    });
    if (MAX_INDEX_ROWS > 0) nodes = nodes.slice(0, MAX_INDEX_ROWS);
    var rows = [];
    for (var i = 0; i < nodes.length; i += 1) {
      var node = nodes[i];
      rows.push(
        '<button type="button" class="g-index-row" data-id="' + esc(node.id) + '">'
        + '<span class="g-index-name">' + esc(node.name) + "</span>"
        + '<span class="g-index-type">' + esc(typeShort(node.type)) + "</span>"
        + "</button>"
      );
    }
    el.railIndex.innerHTML = rows.join("");
    if (el.railCount) el.railCount.textContent = String(state.data.nodes.length);
    highlightIndexRow();
  }

  function highlightIndexRow() {
    if (!el.railIndex) return;
    var rows = el.railIndex.children || [];
    var selectedId = state.selection && state.selection.kind === "node"
      ? state.selection.id : null;
    for (var i = 0; i < rows.length; i += 1) {
      var row = rows[i];
      if (!row || row.nodeType !== 1) continue;
      if (selectedId && row.getAttribute("data-id") === selectedId) {
        row.classList.add("sel");
        row.setAttribute("aria-current", "true");
      } else {
        row.classList.remove("sel");
        row.removeAttribute("aria-current");
      }
    }
  }

  function renderStats() {
    if (el.statEntities) {
      el.statEntities.textContent = state.visible.nodes.length + " ENTITIES";
    }
    if (el.statFacts) {
      el.statFacts.textContent = state.visible.edges.length + " FACTS";
    }
    if (el.statWindow) {
      el.statWindow.textContent = windowShort();
      el.statWindow.title = windowLong();
    }
    if (el.railCount && state.data.nodes.length === 0) {
      el.railCount.textContent = "0";
    }
  }

  /* ------------------------------------------------------------------ *
   * Dossier                                                             *
   * ------------------------------------------------------------------ */

  function openDossier() {
    if (el.dossier) el.dossier.classList.add("open");
  }

  function closeDossier() {
    if (el.dossier) el.dossier.classList.remove("open");
  }

  function setDossierKind(text) {
    if (el.dossierKind) el.dossierKind.textContent = text;
  }

  function connectedEdges(nodeId) {
    var list = state.data.edges.filter(function (edge) {
      return edge.source === nodeId || edge.target === nodeId;
    });
    list.sort(byValidAtDesc);
    return list;
  }

  function otherEndpoint(edge, nodeId) {
    var otherId = edge.source === nodeId ? edge.target : edge.source;
    return nodeById.get(otherId) || null;
  }

  function renderNodeDossier(node) {
    if (!el.dossierBody) return;
    setDossierKind("ENTITY / " + typeShort(node.type));
    var html = [];
    html.push('<h2 class="g-dossier-name">' + esc(node.name) + "</h2>");

    var meta = ["DEGREE " + node.degree];
    var first = dateOnly(node.firstAt);
    var last = dateOnly(node.lastAt);
    if (first || last) meta.push((first || "\u2014") + " \u2192 " + (last || "\u2014"));
    html.push('<p class="g-dossier-meta">' + esc(meta.join(" \u00b7 ")) + "</p>");

    if (node.aliases.length) {
      html.push('<p class="g-dossier-aliases">ALIASES \u00b7 '
        + node.aliases.map(esc).join(", ") + "</p>");
    }

    html.push('<p class="g-dossier-summary">'
      + esc(node.summary || "No summary recorded.") + "</p>");

    var connected = connectedEdges(node.id);
    html.push('<h3 class="g-dossier-h">CONNECTED FACTS <span>'
      + connected.length + "</span></h3>");
    if (!connected.length) {
      html.push('<p class="g-muted">No facts in the current view.</p>');
    } else {
      var shown = connected.slice(0, DOSSIER_FACT_LIMIT);
      for (var i = 0; i < shown.length; i += 1) {
        var edge = shown[i];
        var other = otherEndpoint(edge, node.id);
        var otherName = other ? other.name : "UNKNOWN";
        var when = dateOnly(edge.validAt) || "UNDATED";
        html.push(
          '<button type="button" class="g-fact-row" data-edge-id="' + esc(edge.id) + '">'
          + '<span class="g-fact-text">' + esc(edge.fact || "No fact text.") + "</span>"
          + '<span class="g-fact-meta">\u2192 ' + esc(otherName) + " \u00b7 " + esc(when) + "</span>"
          + "</button>"
        );
      }
    }

    html.push('<a class="g-profile-link" href="/ui/profile?name='
      + encodeURIComponent(node.name) + '">OPEN FULL PROFILE \u2192</a>');
    el.dossierBody.innerHTML = html.join("");
  }

  function entityChip(nodeId) {
    var node = nodeById.get(nodeId);
    if (!node) return '<span class="g-muted">UNKNOWN</span>';
    return '<button type="button" class="g-entity-chip" data-node-id="'
      + esc(node.id) + '">' + esc(node.name) + "</button>";
  }

  function renderEvidence(evidence) {
    if (!evidence || !evidence.length) {
      return '<p class="g-muted">No stored evidence for this fact.</p>';
    }
    var html = [];
    for (var i = 0; i < evidence.length; i += 1) {
      var item = evidence[i] || {};
      var quote = str(item.quote);
      var caption = [];
      caption.push(esc(str(item.file_name) || "EVIDENCE"));
      caption.push(esc(dateOnly(item.timestamp) || "UNDATED"));
      var links = [];
      var ids = Array.isArray(item.message_ids) ? item.message_ids : [];
      for (var m = 0; m < ids.length; m += 1) {
        var messageId = str(ids[m]);
        if (!messageId) continue;
        links.push('<a class="msg-link" href="/api/messages/' + encodeURIComponent(messageId)
          + '" target="_blank" rel="noopener">MSG ' + esc(shortMessageId(messageId)) + "</a>");
      }
      if (links.length) caption.push(links.join(" "));
      html.push(
        '<figure class="g-ev">'
        + "<blockquote>" + esc(quote || "(no quote recorded)") + "</blockquote>"
        + "<figcaption>" + caption.join(" \u00b7 ") + "</figcaption>"
        + "</figure>"
      );
    }
    return html.join("");
  }

  function pairKeyForEdge(edge) {
    var a = edge.source;
    var b = edge.target;
    return a < b ? a + "|" + b : b + "|" + a;
  }

  function factsForPair(pair) {
    if (!pair) return [];
    var list = state.data.edges.filter(function (edge) {
      return pairKeyForEdge(edge) === pair.key;
    });
    list.sort(byValidAtDesc);
    return list;
  }

  function renderPairDossier(pair) {
    if (!el.dossierBody) return;
    var facts = factsForPair(pair);
    var a = nodeById.get(pair.source);
    var b = nodeById.get(pair.target);
    setDossierKind("CONNECTION / " + pair.weight
      + (pair.weight === 1 ? " FACT" : " FACTS"));
    var html = [];
    html.push('<h2 class="g-dossier-fact">'
      + esc(pair.fact || "No fact text recorded.") + "</h2>");
    html.push('<p class="g-dossier-entities">'
      + entityChip(pair.source)
      + '<span class="g-arrow">\u2192</span>'
      + entityChip(pair.target) + "</p>");

    var first = null;
    var last = null;
    for (var i = 0; i < facts.length; i += 1) {
      var day = dateOnly(facts[i].validAt);
      if (!day) continue;
      if (!first || day < first) first = day;
      if (!last || day > last) last = day;
    }
    var windowText = (first || "UNKNOWN") + " \u2192 " + (last || "UNKNOWN");
    html.push('<p class="g-dossier-validity' + (pair.expired ? " expired" : "") + '">'
      + "VALID " + esc(windowText) + "</p>");

    html.push('<h3 class="g-dossier-h">FACTS <span>' + facts.length + "</span></h3>");
    var shown = facts.slice(0, DOSSIER_FACT_LIMIT);
    for (var j = 0; j < shown.length; j += 1) {
      var fact = shown[j];
      var evidenceCount = Array.isArray(fact.evidence) ? fact.evidence.length : 0;
      html.push(
        '<button type="button" class="g-fact-row" data-edge-id="' + esc(fact.id) + '">'
        + '<span class="g-fact-text">' + esc(fact.fact || "No fact text.") + "</span>"
        + '<span class="g-fact-meta">' + esc(dateOnly(fact.validAt) || "UNDATED")
        + (evidenceCount ? " \u00b7 " + evidenceCount + " EVIDENCE" : "")
        + "</span></button>"
      );
    }
    if (facts.length > shown.length) {
      html.push('<p class="g-muted">+' + (facts.length - shown.length)
        + " MORE FACTS \u00b7 NARROW THE TIME WINDOW TO SEE THEM</p>");
    }
    if (a && b) {
      html.push('<p class="g-dossier-meta">' + esc(str(a.name) + " \u2194 " + str(b.name)) + "</p>");
    }
    el.dossierBody.innerHTML = html.join("");
  }

  function renderEdgeDossier(edge) {
    if (!el.dossierBody) return;
    setDossierKind("FACT / " + (edge.expired ? "EXPIRED" : "ACTIVE"));
    var html = [];
    var pair = pairById.get("pair:" + pairKeyForEdge(edge));
    if (pair && pair.weight > 1) {
      html.push('<button type="button" class="g-pair-link" data-pair-id="'
        + esc(pair.id) + '">\u2190 CONNECTION \u00b7 ' + pair.weight + " FACTS</button>");
    }
    html.push('<h2 class="g-dossier-fact">'
      + esc(edge.fact || "No fact text recorded.") + "</h2>");
    html.push('<p class="g-dossier-entities">'
      + entityChip(edge.source)
      + '<span class="g-arrow">\u2192</span>'
      + entityChip(edge.target)
      + "</p>");

    var valid = dateOnly(edge.validAt) || "UNKNOWN";
    var end = edge.invalidAt ? dateOnly(edge.invalidAt) || "UNKNOWN" : "PRESENT";
    html.push('<p class="g-dossier-validity' + (edge.expired ? " expired" : "") + '">'
      + "VALID " + esc(valid) + " \u2192 " + esc(end) + "</p>");

    var evidence = Array.isArray(edge.evidence) ? edge.evidence : [];
    html.push('<h3 class="g-dossier-h">EVIDENCE <span>' + evidence.length + "</span></h3>");
    html.push(renderEvidence(evidence));
    el.dossierBody.innerHTML = html.join("");
  }

  /* ------------------------------------------------------------------ *
   * Selection                                                           *
   * ------------------------------------------------------------------ */

  function selectNode(id, options) {
    options = options || {};
    var node = nodeById.get(str(id));
    if (!node) return false;
    state.selection = { kind: "node", id: node.id };
    renderNodeDossier(node);
    openDossier();
    highlightIndexRow();
    if (engine) {
      engineCall("setSelection", state.selection);
      if (options.center) engineCall("centerOn", node.id);
    }
    setStatus("FOCUS " + node.name);
    if (isRailOpen()) closeRail();
    return true;
  }

  function selectEdge(id) {
    var wanted = str(id);
    var pair = pairById.get(wanted);
    if (pair) {
      state.selection = { kind: "edge", id: pair.id };
      renderPairDossier(pair);
      openDossier();
      highlightIndexRow();
      engineCall("setSelection", state.selection);
      var pairSource = nodeById.get(pair.source);
      var pairTarget = nodeById.get(pair.target);
      setStatus("CONNECTION \u00b7 "
        + (pairSource ? pairSource.name : "UNKNOWN") + " \u2192 "
        + (pairTarget ? pairTarget.name : "UNKNOWN")
        + " \u00b7 " + pair.weight + " FACTS");
      return true;
    }
    var edge = edgeById.get(wanted);
    if (!edge) return false;
    var containing = pairById.get("pair:" + pairKeyForEdge(edge));
    state.selection = containing
      ? { kind: "edge", id: containing.id }
      : { kind: "edge", id: edge.id };
    renderEdgeDossier(edge);
    openDossier();
    highlightIndexRow();
    engineCall("setSelection", state.selection);
    var source = nodeById.get(edge.source);
    var target = nodeById.get(edge.target);
    setStatus("FACT \u00b7 "
      + (source ? source.name : "UNKNOWN") + " \u2192 "
      + (target ? target.name : "UNKNOWN"));
    return true;
  }

  function clearSelection() {
    state.selection = null;
    engineCall("setSelection", null);
    closeDossier();
    highlightIndexRow();
    refreshStatus();
  }

  /* ------------------------------------------------------------------ *
   * Header search                                                       *
   * ------------------------------------------------------------------ */

  function resultsVisible() {
    return !!(el.results && !el.results.hidden);
  }

  function closeSearchResults() {
    searchResults = [];
    searchIndex = -1;
    if (el.results) {
      el.results.hidden = true;
      el.results.innerHTML = "";
    }
  }

  function matchRank(node, query) {
    var name = str(node.name).toLowerCase();
    if (name.indexOf(query) === 0) return 3;
    if (name.indexOf(query) !== -1) return 2;
    for (var i = 0; i < node.aliases.length; i += 1) {
      if (str(node.aliases[i]).toLowerCase().indexOf(query) !== -1) return 1;
    }
    if (str(node.summary).toLowerCase().indexOf(query) !== -1) return 0;
    return -1;
  }

  function runSearch(rawQuery) {
    if (!el.results) return;
    var query = str(rawQuery).trim().toLowerCase();
    state.searchQuery = query;
    if (!query) {
      closeSearchResults();
      return;
    }
    var matches = [];
    for (var i = 0; i < state.data.nodes.length; i += 1) {
      var node = state.data.nodes[i];
      var rank = matchRank(node, query);
      if (rank >= 0) matches.push({ node: node, rank: rank });
    }
    matches.sort(function (a, b) {
      if (b.rank !== a.rank) return b.rank - a.rank;
      return b.node.degree - a.node.degree;
    });
    searchResults = matches.slice(0, SEARCH_LIMIT).map(function (entry) {
      return entry.node;
    });
    searchIndex = -1;
    renderSearchResults(query);
  }

  function renderSearchResults(query) {
    if (!el.results) return;
    if (!searchResults.length) {
      el.results.innerHTML = '<div class="g-result-none" role="option" aria-disabled="true">'
        + "NO MATCH \u00b7 " + esc(query) + "</div>";
      el.results.hidden = false;
      return;
    }
    var html = [];
    for (var i = 0; i < searchResults.length; i += 1) {
      var node = searchResults[i];
      html.push(
        '<button type="button" role="option" class="g-result" data-id="' + esc(node.id) + '"'
        + ' aria-selected="false">'
        + '<span class="g-result-name">' + esc(node.name) + "</span>"
        + '<span class="g-result-type">' + esc(typeShort(node.type)) + "</span>"
        + "</button>"
      );
    }
    el.results.innerHTML = html.join("");
    el.results.hidden = false;
    updateSearchHighlight();
  }

  function updateSearchHighlight() {
    if (!el.results) return;
    var rows = qsa("button.g-result", el.results);
    for (var i = 0; i < rows.length; i += 1) {
      var selected = i === searchIndex;
      rows[i].classList.toggle("hl", selected);
      rows[i].setAttribute("aria-selected", selected ? "true" : "false");
    }
    if (searchIndex >= 0 && rows[searchIndex] && typeof rows[searchIndex].scrollIntoView === "function") {
      try { rows[searchIndex].scrollIntoView({ block: "nearest" }); } catch (err) { /* ignore */ }
    }
  }

  function moveSearchSelection(delta) {
    if (!searchResults.length) return;
    var next = searchIndex + delta;
    if (searchIndex === -1 && delta > 0) next = 0;
    searchIndex = clamp(next, 0, searchResults.length - 1);
    updateSearchHighlight();
  }

  function pickSearchResult(index) {
    var node = searchResults[index];
    if (!node) return;
    closeSearchResults();
    selectNode(node.id, { center: true });
    if (el.search && typeof el.search.blur === "function") el.search.blur();
  }

  function focusSearch() {
    if (!el.search || typeof el.search.focus !== "function") return;
    el.search.focus();
    if (typeof el.search.select === "function") {
      try { el.search.select(); } catch (err) { /* ignore */ }
    }
  }

  function onSearchKeyDown(event) {
    var key = event.key;
    if (key === "ArrowDown") {
      if (!resultsVisible()) {
        runSearch(el.search ? el.search.value : "");
        if (!searchResults.length) return;
      }
      event.preventDefault();
      moveSearchSelection(1);
      return;
    }
    if (key === "ArrowUp") {
      if (!resultsVisible()) return;
      event.preventDefault();
      moveSearchSelection(-1);
      return;
    }
    if (key === "Enter") {
      if (resultsVisible() && searchResults.length) {
        event.preventDefault();
        pickSearchResult(searchIndex >= 0 ? searchIndex : 0);
      }
      return;
    }
    if (key === "Escape") {
      if (resultsVisible()) {
        event.preventDefault();
        closeSearchResults();
      }
      if (el.search && typeof el.search.blur === "function") el.search.blur();
    }
  }

  /* ------------------------------------------------------------------ *
   * Modes                                                               *
   * ------------------------------------------------------------------ */

  function focalNode() {
    if (state.selection && state.selection.kind === "node") {
      var selected = nodeById.get(state.selection.id);
      if (selected) return selected;
    }
    var wanted = str(state.filters.name).trim().toLowerCase();
    if (wanted) {
      for (var i = 0; i < state.data.nodes.length; i += 1) {
        if (state.data.nodes[i].name.toLowerCase() === wanted) return state.data.nodes[i];
      }
      for (var j = 0; j < state.data.nodes.length; j += 1) {
        if (state.data.nodes[j].name.toLowerCase().indexOf(wanted) !== -1) {
          return state.data.nodes[j];
        }
      }
    }
    return state.data.nodes.length ? state.data.nodes[0] : null;
  }

  function modeHint(mode) {
    for (var i = 0; i < MODES.length; i += 1) {
      if (MODES[i].name === mode) {
        if (mode === "orbit") {
          var focal = focalNode();
          return "ORBIT AROUND " + (focal ? focal.name : "TOP HUB");
        }
        return MODES[i].hint;
      }
    }
    return "";
  }

  function updateModeButtons() {
    var buttons = el.modeButtons || [];
    for (var i = 0; i < buttons.length; i += 1) {
      var isOn = buttons[i].getAttribute("data-mode") === state.mode;
      buttons[i].setAttribute("aria-pressed", isOn ? "true" : "false");
      buttons[i].classList.toggle("on", isOn);
    }
  }

  function setMode(name) {
    var mode = null;
    for (var i = 0; i < MODES.length; i += 1) {
      if (MODES[i].name === name) mode = MODES[i];
    }
    if (!mode) return;
    state.mode = mode.name;
    updateModeButtons();
    engineCall("setMode", mode.name);
    var hint = modeHint(mode.name);
    setModeHint(hint);
    setStatus(hint);
  }

  /* ------------------------------------------------------------------ *
   * Type filters                                                        *
   * ------------------------------------------------------------------ */

  function toggleType(key) {
    if (!TYPE_BY_KEY[key]) return;
    if ((state.typeCounts[key] || 0) === 0) return;
    if (offTypes.has(key)) offTypes.delete(key);
    else offTypes.add(key);
    syncTypesOff();
    updateTypeRows();
    applyTypeFilter();
  }

  /* Public API: null/undefined clears the filter; an array is the set of
   * entity type keys to HIDE (mirrors filters.typesOff in getDebug()). */
  function setTypeFilter(keys) {
    offTypes.clear();
    if (Array.isArray(keys)) {
      for (var i = 0; i < keys.length; i += 1) {
        var key = str(keys[i]);
        if (!TYPE_BY_KEY[key]) continue;
        if ((state.typeCounts[key] || 0) === 0) continue;
        offTypes.add(key);
      }
    }
    syncTypesOff();
    updateTypeRows();
    applyTypeFilter();
  }

  function applyTypeFilter() {
    computeVisible();
    engineCall("setTypeFilter", activeTypeSet());
    renderStats();
    refreshStatus();
    if (state.selection && state.selection.kind === "node"
      && !nodeById.has(state.selection.id)) {
      clearSelection();
    }
  }

  /* ------------------------------------------------------------------ *
   * Filters form / URL history                                          *
   * ------------------------------------------------------------------ */

  function onFiltersSubmit(event) {
    if (event && typeof event.preventDefault === "function") event.preventDefault();
    try {
      var filters = readFiltersFromForm();
      if (filters.since && !/^\d{4}-\d{2}-\d{2}$/.test(filters.since)) {
        setStatus("USE YYYY-MM-DD");
        return;
      }
      if (filters.until && !/^\d{4}-\d{2}-\d{2}$/.test(filters.until)) {
        setStatus("USE YYYY-MM-DD");
        return;
      }
      if (filters.since && filters.until && filters.since > filters.until) {
        setStatus("SINCE IS AFTER UNTIL");
        return;
      }
      state.filters = filters;
      syncUrl(state.filters, false);
      if (isRailOpen()) closeRail();
      reload();
    } catch (err) {
      warnOnce("could not apply filters", err);
    }
  }

  function clearFocus() {
    state.filters = normalizeFilters({
      name: "",
      since: state.filters.since,
      until: state.filters.until,
      depth: state.filters.depth,
      limit: state.filters.limit
    });
    populateForm(state.filters);
    syncUrl(state.filters, false);
    reload();
  }

  function resetFilters() {
    var defaults = configDefaults();
    state.filters = normalizeFilters({
      name: "",
      since: "",
      until: "",
      depth: defaults.depth,
      limit: defaults.limit
    });
    offTypes.clear();
    syncTypesOff();
    populateForm(state.filters);
    syncUrl(state.filters, true);
    updateTypeRows();
    computeVisible();
    engineCall("setTypeFilter", null);
    renderStats();
    reload();
  }

  function focusEntity(name) {
    state.filters = normalizeFilters({
      name: str(name),
      since: state.filters.since,
      until: state.filters.until,
      depth: state.filters.depth,
      limit: state.filters.limit
    });
    populateForm(state.filters);
    syncUrl(state.filters, false);
    reload();
  }

  /* ------------------------------------------------------------------ *
   * Rail tabs / drawers                                                 *
   * ------------------------------------------------------------------ */

  function setRailTab(tab) {
    var names = tab !== "types";
    if (el.tabNames) {
      el.tabNames.setAttribute("aria-pressed", names ? "true" : "false");
      el.tabNames.classList.toggle("on", names);
    }
    if (el.tabTypes) {
      el.tabTypes.setAttribute("aria-pressed", names ? "false" : "true");
      el.tabTypes.classList.toggle("on", !names);
    }
    if (el.paneNames) el.paneNames.hidden = !names;
    if (el.paneTypes) el.paneTypes.hidden = names;
  }

  function isRailOpen() {
    return !!(el.rail && el.rail.classList && el.rail.classList.contains("open"));
  }

  function openRail() {
    if (!el.rail) return;
    el.rail.classList.add("open");
    if (el.railScrim) {
      el.railScrim.hidden = false;
      el.railScrim.style.display = "";
    }
    if (el.railToggle) el.railToggle.setAttribute("aria-expanded", "true");
  }

  function closeRail() {
    if (!el.rail) return;
    el.rail.classList.remove("open");
    if (el.railScrim) {
      el.railScrim.hidden = true;
      el.railScrim.style.display = "none";
    }
    if (el.railToggle) el.railToggle.setAttribute("aria-expanded", "false");
  }

  function toggleRail() {
    if (isRailOpen()) closeRail();
    else openRail();
  }

  function closeNav() {
    if (el.nav && el.nav.classList) el.nav.classList.remove("open");
    if (el.navToggle) el.navToggle.setAttribute("aria-expanded", "false");
  }

  function toggleNav() {
    if (!el.nav || !el.nav.classList) return;
    var isOpen = el.nav.classList.toggle("open");
    if (el.navToggle) el.navToggle.setAttribute("aria-expanded", isOpen ? "true" : "false");
  }

  /* ------------------------------------------------------------------ *
   * Keyboard shortcuts                                                  *
   * ------------------------------------------------------------------ */

  function handleEscape() {
    var transcriptDrawer = document.getElementById("transcript-drawer");
    if (transcriptDrawer && transcriptDrawer.classList.contains("open")) {
      // Transcript drawer handles its own Escape, do not clear graph selection
      return;
    }
    if (resultsVisible()) closeSearchResults();
    closeRail();
    closeNav();
    if (el.search && typeof el.search.blur === "function"
      && document.activeElement === el.search) {
      el.search.blur();
    }
    if (state.selection || (el.dossier && el.dossier.classList.contains("open"))) {
      clearSelection();
    }
  }

  function onKeyDown(event) {
    if (event.defaultPrevented) return;
    var key = event.key;

    if (key === "Escape") {
      handleEscape();
      return;
    }

    var typing = isTypingTarget(event.target);
    if (typing || event.ctrlKey || event.metaKey || event.altKey) return;

    if (key === "/") {
      event.preventDefault();
      focusSearch();
      return;
    }
    if (key === "f" || key === "F") {
      event.preventDefault();
      engineCall("fit");
      return;
    }
    if (key >= "1" && key <= "4" && key.length === 1) {
      event.preventDefault();
      setMode(MODE_NAMES[parseInt(key, 10) - 1]);
    }
  }

  /* ------------------------------------------------------------------ *
   * Temporal scrubber                                                   *
   * ------------------------------------------------------------------ */

  function onScrubberInput() {
    if (!el.timeScrubber) return;
    var val = parseInt(el.timeScrubber.value, 10);
    state.scrubberRatio = val / 100;
    if (el.scrubberReset) {
      el.scrubberReset.hidden = val >= 100;
    }
    updateScrubberLabel();
    computeVisible();
    if (engine) {
      engineCall("setData", { nodes: state.data.nodes, edges: state.visible.connections });
    }
    renderStats();
    refreshStatus();
  }

  function updateScrubberLabel() {
    if (!el.scrubberVal) return;
    if (state.scrubberRatio === undefined || state.scrubberRatio >= 1.0) {
      el.scrubberVal.textContent = "ALL TIME";
      return;
    }
    if (state.dateDomain && state.dateDomain.min && state.dateDomain.max) {
      var minMs = dateMs(state.dateDomain.min);
      var maxMs = dateMs(state.dateDomain.max);
      var targetMs = minMs + (maxMs - minMs) * state.scrubberRatio;
      var d = new Date(targetMs);
      el.scrubberVal.textContent = "\u2264 " + d.toISOString().slice(0, 10);
    } else {
      el.scrubberVal.textContent = Math.round(state.scrubberRatio * 100) + "%";
    }
  }

  function resetScrubber() {
    if (el.timeScrubber) el.timeScrubber.value = "100";
    state.scrubberRatio = 1.0;
    if (el.scrubberReset) el.scrubberReset.hidden = true;
    updateScrubberLabel();
    computeVisible();
    if (engine) {
      engineCall("setData", { nodes: state.data.nodes, edges: state.visible.connections });
    }
    renderStats();
    refreshStatus();
  }

  /* ------------------------------------------------------------------ *
   * Event binding                                                       *
   * ------------------------------------------------------------------ */

  function bindEvents() {
    on(el.dossierClose, "click", function (event) {
      if (event && typeof event.preventDefault === "function") event.preventDefault();
      clearSelection();
    });

    on(el.dossierBody, "click", function (event) {
      var chip = closest(event.target, ".g-entity-chip");
      if (chip) {
        selectNode(chip.getAttribute("data-node-id"), { center: true });
        return;
      }
      var factRow = closest(event.target, ".g-fact-row");
      if (factRow) { selectEdge(factRow.getAttribute("data-edge-id")); return; }
      var pairLink = closest(event.target, ".g-pair-link");
      if (pairLink) { selectEdge(pairLink.getAttribute("data-pair-id")); }
    });

    (el.modeButtons || []).forEach(function (button) {
      on(button, "click", function () {
        setMode(button.getAttribute("data-mode"));
      });
    });

    on(el.tabNames, "click", function () { setRailTab("names"); });
    on(el.tabTypes, "click", function () { setRailTab("types"); });

    on(el.railIndex, "click", function (event) {
      var row = closest(event.target, ".g-index-row");
      if (!row) return;
      selectNode(row.getAttribute("data-id"), { center: true });
    });

    on(el.railTypeList, "click", function (event) {
      var row = closest(event.target, ".g-type-row");
      if (!row || row.disabled) return;
      toggleType(row.getAttribute("data-type"));
    });

    on(el.filters, "submit", onFiltersSubmit);

    on(el.clearFocus, "click", function (event) {
      if (event && typeof event.preventDefault === "function") event.preventDefault();
      clearFocus();
    });

    on(el.resetFilters, "click", function (event) {
      if (event && typeof event.preventDefault === "function") event.preventDefault();
      resetFilters();
    });

    on(el.emptyRetry, "click", function (event) {
      if (event && typeof event.preventDefault === "function") event.preventDefault();
      reload();
    });

    on(el.emptyClear, "click", function (event) {
      if (event && typeof event.preventDefault === "function") event.preventDefault();
      clearFocus();
    });

    on(el.search, "input", function () {
      runSearch(el.search ? el.search.value : "");
    });
    on(el.search, "keydown", onSearchKeyDown);
    on(el.search, "focus", function () {
      if (el.search && str(el.search.value).trim()) runSearch(el.search.value);
    });

    on(el.results, "click", function (event) {
      var option = closest(event.target, "button[data-id]");
      if (!option) return;
      var id = option.getAttribute("data-id");
      for (var i = 0; i < searchResults.length; i += 1) {
        if (searchResults[i].id === id) {
          pickSearchResult(i);
          return;
        }
      }
    });

    on(document, "click", function (event) {
      if (!resultsVisible()) return;
      var searchWrap = el.search && el.search.parentElement ? el.search.parentElement : null;
      if (searchWrap && searchWrap.contains(event.target)) return;
      if (el.results && el.results.contains(event.target)) return;
      closeSearchResults();
    });

    on(el.railToggle, "click", function (event) {
      if (event && typeof event.preventDefault === "function") event.preventDefault();
      toggleRail();
    });
    on(el.railScrim, "click", function (event) {
      if (event && typeof event.preventDefault === "function") event.preventDefault();
      closeRail();
    });
    on(el.navToggle, "click", function (event) {
      if (event && typeof event.preventDefault === "function") event.preventDefault();
      toggleNav();
    });

    on(el.zoomIn, "click", function () { engineCall("zoomBy", 1.25); });
    on(el.zoomOut, "click", function () { engineCall("zoomBy", 0.8); });
    on(el.zoomFit, "click", function () { engineCall("fit"); });

    if (el.timeScrubber) {
      on(el.timeScrubber, "input", onScrubberInput);
    }
    if (el.scrubberReset) {
      on(el.scrubberReset, "click", resetScrubber);
    }

    on(document, "keydown", onKeyDown);
    on(window, "resize", scheduleResize);
    on(window, "popstate", function () {
      state.filters = readFiltersFromUrl();
      populateForm(state.filters);
      reload();
    });
  }

  function scheduleResize() {
    if (resizeRaf) return;
    if (typeof window.requestAnimationFrame === "function") {
      resizeRaf = window.requestAnimationFrame(function () {
        resizeRaf = 0;
        engineCall("resize");
        if (window.innerWidth >= 1100) closeRail();
      });
    } else {
      engineCall("resize");
      if (window.innerWidth >= 1100) closeRail();
    }
  }

  /* ------------------------------------------------------------------ *
   * Public debug surface                                                *
   * ------------------------------------------------------------------ */

  function debugNodes() {
    /* Strip the heavy evidence payload from the debug dump; identity,
     * endpoints and dates are enough for probes. */
    return state.data.nodes;
  }

  function debugEdges() {
    return state.data.edges.map(function (edge) {
      return {
        id: edge.id,
        source: edge.source,
        target: edge.target,
        fact: edge.fact,
        validAt: edge.validAt,
        invalidAt: edge.invalidAt,
        expired: edge.expired
      };
    });
  }

  function getDebug() {
    try {
      return {
        status: state.status,
        mode: state.mode,
        nodes: state.data.nodes.length,
        edges: state.data.edges.length,
        connections: (state.visible.connections || []).length,
        visibleNodes: state.visible.nodes.length,
        visibleEdges: state.visible.edges.length,
        selected: state.selection
          ? { kind: state.selection.kind, id: state.selection.id }
          : null,
        searchQuery: state.searchQuery,
        dossierOpen: !!(el.dossier && el.dossier.classList
          && el.dossier.classList.contains("open")),
        dossierKind: el.dossierKind ? str(el.dossierKind.textContent).trim() : "",
        error: state.error,
        typeCounts: (function () {
          var counts = {};
          TYPE_KEYS.forEach(function (key) {
            counts[key] = state.typeCounts[key] || 0;
          });
          return counts;
        })(),
        data: { nodes: debugNodes(), edges: debugEdges() },
        filters: {
          name: state.filters.name,
          since: state.filters.since,
          until: state.filters.until,
          depth: state.filters.depth,
          limit: state.filters.limit,
          typesOff: (state.filters.typesOff || []).slice()
        },
        truncated: state.truncated,
        found: state.found,
        coverage: state.coverage,
        hasEngine: !!engine,
        dateDomain: {
          min: state.dateDomain ? state.dateDomain.min : null,
          max: state.dateDomain ? state.dateDomain.max : null
        }
      };
    } catch (err) {
      return {
        status: state.status,
        mode: state.mode,
        nodes: 0,
        edges: 0,
        connections: 0,
        visibleNodes: 0,
        selected: null,
        searchQuery: "",
        dossierOpen: false,
        dossierKind: "",
        error: "debug error",
        typeCounts: emptyTypeCounts(),
        data: { nodes: [], edges: [] },
        filters: { name: "", since: "", until: "", depth: DEFAULT_DEPTH, limit: DEFAULT_LIMIT, typesOff: [] },
        truncated: false,
        found: true,
        hasEngine: false,
        dateDomain: { min: null, max: null }
      };
    }
  }

  function getEngine() {
    return engine;
  }

  function getEngineDebug() {
    if (!engine || typeof engine.getDebug !== "function") return null;
    try {
      return engine.getDebug();
    } catch (err) {
      return null;
    }
  }

  /* ------------------------------------------------------------------ *
   * Boot                                                                *
   * ------------------------------------------------------------------ */

  var ELEMENT_IDS = {
    net: "net",
    minimap: "minimap",
    dossier: "dossier",
    dossierKind: "dossier-kind",
    dossierClose: "dossier-close",
    dossierBody: "dossier-body",
    status: "status",
    empty: "empty",
    emptyTitle: "empty-title",
    emptyBody: "empty-body",
    emptyActions: "empty-actions",
    emptyRetry: "empty-retry",
    emptyClear: "empty-clear",
    search: "search",
    results: "results",
    healthDot: "health-dot",
    healthText: "health-text",
    rail: "rail",
    railToggle: "rail-toggle",
    railScrim: "rail-scrim",
    tabNames: "tab-names",
    tabTypes: "tab-types",
    paneNames: "pane-names",
    paneTypes: "pane-types",
    railCount: "rail-count",
    railIndex: "rail-index",
    railTypeList: "rail-type-list",
    filters: "filters",
    focusName: "focus-name",
    filterDepth: "filter-depth",
    filterSince: "filter-since",
    filterUntil: "filter-until",
    applyFilters: "apply-filters",
    clearFocus: "clear-focus",
    resetFilters: "reset-filters",
    navToggle: "nav-toggle",
    statEntities: "stat-entities",
    statFacts: "stat-facts",
    statWindow: "stat-window",
    zoomIn: "zoom-in",
    zoomOut: "zoom-out",
    zoomFit: "zoom-fit",
    modeHint: "mode-hint",
    timeScrubber: "time-scrubber",
    scrubberVal: "scrubber-val",
    scrubberReset: "scrubber-reset"
  };

  function cacheElements() {
    var key;
    for (key in ELEMENT_IDS) {
      if (Object.prototype.hasOwnProperty.call(ELEMENT_IDS, key)) {
        el[key] = document.getElementById(ELEMENT_IDS[key]);
      }
    }
    el.modeButtons = qsa("[data-mode]");
    el.nav = document.querySelector("nav.g-nav") || document.querySelector("nav[aria-label='Main']");
  }

  function checkDom() {
    if (!el.net) warnOnce("#net canvas is missing; the app will still populate its chrome");
    if (!el.rail) warnOnce("#rail is missing");
    if (!el.dossier) warnOnce("#dossier is missing");
    if (!el.search) warnOnce("#search is missing");
  }

  function init() {
    if (booted) return;
    booted = true;

    cacheElements();
    checkDom();

    var defaults = configDefaults();
    state.filters = readFiltersFromUrl();
    state.coverage = defaults.coverage;
    syncTypesOff();
    populateForm(state.filters);
    setRailTab("names");

    bindEvents();
    createEngine();

    setBodyStatus("loading");
    setHealth("DEGRADED", "warn");
    setStatus("Loading graph\u2026");
    hideEmpty();
    closeRail();

    fetchGraph(state.filters);
  }

  function boot() {
    try {
      init();
    } catch (err) {
      warnOnce("initialization failed", err);
    }
  }

  /* ------------------------------------------------------------------ *
   * Expose the public API (available before the fetch resolves)         *
   * ------------------------------------------------------------------ */

  window.TMApp = {
    state: state,
    reload: reload,
    setMode: setMode,
    selectNode: function (id) { return selectNode(id, { center: true }); },
    selectEdge: selectEdge,
    clearSelection: clearSelection,
    setTypeFilter: setTypeFilter,
    focusEntity: focusEntity,
    getDebug: getDebug,
    getEngine: getEngine,
    getEngineDebug: getEngineDebug
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
