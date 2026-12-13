"use strict";
const pages = {
  data: "数据探索",
  window: "滑动窗口",
  training: "模型训练",
  models: "模型管理",
  forecast: "预测回放",
  evaluation: "实验评估",
};
const names = {
  gru_plain: "GRU · 无时间特征",
  gru_time: "GRU · 时间特征",
  gru_robust: "GRU · 缺测增强",
  lstm_time: "LSTM",
  tcn_time: "TCN",
  transformer_time: "Transformer",
  gcn_tcn_self: "GCN–TCN · 仅本站",
  gcn_tcn: "GCN–TCN · 路网邻站",
  ridge: "岭回归",
  daily: "前日同时刻",
  persistence: "最近观测",
};
const phases = {
  training: "正在训练",
  saving: "正在保存权重",
  trained: "训练完成",
  predicting: "正在生成测试集预测",
  predicted: "测试集预测已保存",
  evaluating: "正在评估",
  evaluated: "评估完成",
  failed: "任务失败",
};
const $ = (id) => document.getElementById(id);
const esc = (s) =>
  String(s ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
const fmt = (n) => Number(n).toFixed(2);
const card = (h, c, kind = "", { icon, caption } = {}) =>
  `<section class="yl-card ${kind}"><h2 class="ws-heading">${icon ? navIcon(icon) : ""}<span>${h}</span>${caption ? `<small>${caption}</small>` : ""}</h2>${c}</section>`;
const empty = (s) => `<div class="empty"><span class="empty-mark" aria-hidden="true">∅</span><p>${s}</p></div>`;
const field = (label, id, options, value) =>
  `<label>${label}<select id="${id}">${options.map(([k, v]) => `<option value="${esc(k)}" ${String(k) === String(value) ? "selected" : ""}>${esc(v)}</option>`).join("")}</select></label>`;
const table = (headers, rows) =>
  `<div class="scroll"><table><thead><tr>${headers.map((t) => "<th>" + t + "</th>").join("")}</tr></thead><tbody>${rows.map((r) => "<tr>" + r.map((v) => "<td>" + v + "</td>").join("") + "</tr>").join("")}</tbody></table></div>`;
const facts = (items) =>
  '<div class="facts">' +
  items.map(([k, v]) => `<div><small>${k}</small><b>${v}</b></div>`).join("") +
  "</div>";
const btn = (id, label, disabled = false) =>
  `<button class="primary" id="${id}" ${disabled ? "disabled" : ""}>${label}</button>`;
const sys = {};
let mode = "live",
  eid = sessionStorage.liveExperiment || "",
  rid = sessionStorage.liveRun || "",
  page = "data",
  snap = null,
  profile = null,
  win = null,
  forecast = null;
let token = 0,
  contextError = false,
  listRevision = 0,
  pending = false,
  poll = null,
  play = null,
  step = 0,
  windowRevision = 0,
  replayRevision = 0,
  windowNotice = null,
  replaying = false;
const form = {
  model: "gru_time",
  device: "cpu",
  epochs: 5,
  station: 0,
  origin: 14500,
  gap: 0,
  day: "weekday",
  metric: "mae",
  scenario: "clean",
  horizon: 0,
};
function redactLocalPaths(text) {
  // Retain diagnostic context surrounding a quoted path; an unquoted path
  // may contain spaces, so suppress the rest of that line if necessary.
  return String(text).replace(/(["'])((?:[a-z]:[\\/]|\\{2}|\/(?:Users|home|mnt|tmp|var|opt|private|Volumes)\/)[^\r\n]*?)\1|(?:[a-z]:[\\/]|\\{2}|\/(?:Users|home|mnt|tmp|var|opt|private|Volumes)\/)[^\r\n]*/gi, (match, quote, path) => {
    const file = (path || match).split(/[\\/]/).pop();
    return /^[\p{L}\p{N}_ .()-]+\.[\p{L}\p{N}]{1,12}$/u.test(file)
      ? file + "〔目录已隐藏〕" : "〔本地路径已隐藏〕";
  });
}
function say(message, error = false) {
  $("message").textContent = error ? redactLocalPaths(message) : message;
  $("message").className = error ? "error" : "";
}
function when(id, event, fn) {
  const el = $(id);
  if (el) el.addEventListener(event, fn);
}
function current() {
  return snap?.runs.find((r) => r.id === rid);
}
function active() {
  return snap?.runs.some(inProgress);
}
function linkApi(path, params) {
  return "/api/" + path + "?" + new URLSearchParams(params);
}
async function api(path, params = {}, body) {
  const res = await fetch(
    linkApi(path, params),
    body === undefined
      ? { cache: "no-store" }
      : {
          method: "POST",
          headers: { "Content-Type": body instanceof File ? "application/octet-stream" : "application/json" },
          body: body instanceof File ? body : JSON.stringify(body),
        },
  );
  const value = await res.json();
  if (!res.ok) throw Error(value.error || res.statusText);
  return value;
}
function save() {
  sessionStorage.sourceMode = mode;
  if (mode === "live") {
    sessionStorage.liveExperiment = eid;
    sessionStorage.liveRun = rid;
    if (eid && rid) {
      try { localStorage.setItem("yuliu.run." + eid, rid); } catch { /* session-only browser */ }
    }
  } else {
    sessionStorage.archiveExperiment = eid;
    sessionStorage.archiveRun = rid;
  }
}
function clock(origin) {
  return new Date(Date.UTC(2016, 6, 1) + origin * 300000).toISOString().slice(5, 16).replace("T", " ");
}
function stop() {
  replayRevision++;
  if (replaying && windowNotice?.busy) {
    windowRevision++;
    windowNotice = null;
  }
  clearInterval(play);
  play = null;
  replaying = false;
}
function clearWindowResult() {
  stop();
  windowRevision++;
  windowNotice = forecast = null;
}
function reset() {
  token++;
  contextError = false;
  clearWindowResult();
  clearTimeout(poll);
  snap = profile = win = null;
  step = 0;
  pending = false;
  say("");
}
function plot(title, series, unit, start, end, options = {}) {
  const vals = series.flatMap((s) => s.v).filter(Number.isFinite);
  if (!vals.length) return empty("等待真实数据");
  const w = options.wide ? 880 : 580,
    h = options.height ?? (options.wide ? 230 : 145),
    left = 50,
    top = 16,
    bottom = h - 30,
    right = w - 17,
    hi = Math.max(...vals, 0.0001) * 1.06;
  const len = Math.max(...series.map((s) => s.v.length));
  const xs = series.flatMap((s) => s.x || s.v.map((_, i) => i)),
    lo = Math.min(...xs),
    lastX = Math.max(...xs);
  const x = (i) => left + ((i - lo) * (right - left)) / Math.max(lastX - lo, 1),
    y = (v) => bottom - (v / hi) * (bottom - top);
  let body = [0, 0.5, 1]
    .map(
      (a) =>
        `<line x1="${left}" x2="${right}" y1="${y(hi * a)}" y2="${y(hi * a)}" stroke="var(--ws-grid)"/><text x="44" y="${y(hi * a) + 4}" text-anchor="end">${hi < 2 ? (hi * a).toFixed(3) : Math.round(hi * a)}</text>`,
    )
    .join("");
  if (Number.isFinite(options.boundary)) {
    const edge = x(options.boundary);
    body =
      `<rect x="${edge}" y="${top}" width="${right - edge}" height="${bottom - top}" fill="var(--ws-future)"/>` +
      body +
      `<line x1="${edge}" x2="${edge}" y1="${top}" y2="${bottom}" stroke="#aa7951" stroke-dasharray="3 3"/>`;
    if (options.boundaryLabel)
      body += `<text x="${edge}" y="${h-6}" text-anchor="end" font-weight="600" fill="var(--yl-forecast)">${esc(options.boundaryLabel)}</text>`;
  }
  for (const s of series) {
    const coordinates = s.v.flatMap((v, i) =>
      Number.isFinite(v) ? [[x(s.x?.[i] ?? i), y(v)]] : [],
    );
    const points = coordinates.join(" ");
    if (s.area && coordinates.length > 1) {
      body += `<polygon points="${coordinates[0][0]},${bottom} ${points} ${coordinates.at(-1)[0]},${bottom}" fill="${s.color}" opacity=".10"/>`;
    }
    body += `<polyline points="${points}" stroke="${s.color}" stroke-width="2.5" stroke-dasharray="${s.dash || "none"}" fill="none"/>`;
    s.v.forEach((v, i) => {
      if (!Number.isFinite(v) || i === s.joinAt) return;
      const tip = esc(s.label + " · " + (options.pointLabel?.(i, s) || "") + " · " + fmt(v) + " " + unit);
      body += `<circle data-tip="${tip}" ${len <= 128 ? 'tabindex="0" aria-label="' + tip + '"' : ""} cx="${x(s.x?.[i] ?? i)}" cy="${y(v)}" r="${len <= 128 ? 4 : 3}" fill="${s.color}" fill-opacity="${len <= 128 ? 1 : 0}"/>`;
    });
  }
  const middle = options.middle
    ? `<text x="${(left + right) / 2}" y="${h - 6}" text-anchor="middle">${esc(options.middle)}</text>`
    : "";
  const ticks = (options.ticks || []).map(([position, label]) =>
    `<text x="${x(position)}" y="${h - 6}" text-anchor="middle">${esc(label)}</text>`,
  ).join("");
  const legend = series.map((s) =>
    `<span><i class="${s.dash ? "dashed" : ""}" style="color:${s.color}"></i>${s.label}</span>`,
  ).join("");
  return `<div class="plotbox"><div class="ws-plot-title"><b>${title}</b><div class="legend"><span>${unit}</span>${legend}</div></div><svg class="graph" viewBox="0 0 ${w} ${h}" role="img" aria-label="${title}"><g font-family="sans-serif" font-size="${options.wide ? 15 : 13}" fill="var(--yl-muted)">${body}<text x="${left}" y="${h - 6}">${start}</text><text x="${right}" y="${h - 6}" text-anchor="end">${end}</text>${middle}${ticks}</g></svg><output class="ws-tip" hidden></output></div>`;
}
const inProgress = (r) => ["training", "saving", "predicting", "evaluating"].includes(r.status);
function acceptState(state, opening = false) {
  if (mode === "history") state.runs = state.runs.filter((r) => r.weights || r.status === "evaluated");
  const running = mode === "live" && state.runs.find(inProgress);
  const chosen = (opening && running) || state.runs.find((r) => r.id === rid) || state.runs.at(-1);
  if (rid !== (chosen?.id || "")) clearWindowResult();
  rid = chosen?.id || "";
  snap = state;
  save();
  render();
  clearTimeout(poll);
  if (running) poll = setTimeout(refresh, 500);
}
async function refresh() {
  const t = token;
  if (!eid) {
    render();
    return;
  }
  try {
    const state = await api("state", { experiment: eid });
    if (t !== token) return;
    const wasActive = active();
    acceptState(state);
    if (mode === "live" && (wasActive !== active() || pending)) liveList();
  } catch (e) {
    if (t === token) {
      say("任务状态读取失败：" + e.message, true);
      clearTimeout(poll);
      poll = setTimeout(refresh, 2200);
    }
  }
}
async function loadContext() {
  reset();
  const t = token;
  render();
  if (!eid) return false;
  try {
    const [s, p] = await Promise.all([
      api("state", { experiment: eid }),
      api("profile", { experiment: eid }),
    ]);
    if (t !== token) return false;
    profile = p;
    acceptState(s, true);
    if (t === token && page === "window" && !win) await sample(false);
    return t === token;
  } catch (e) {
    if (t === token) {
      snap = profile = null;
      contextError = true;
      say("实验数据读取失败 · " + e.message, true);
      render();
    }
    return false;
  }
}
async function liveList() {
  const revision = ++listRevision;
  const picker = $("resume");
  try {
    const records = await api("experiments", {scope:"live"});
    if (revision !== listRevision) return;
    // Older servers ignore scope and also return legacy read-only archives.
    const items = records.filter(x => !x.id.startsWith("legacy-"));
    const legacy = records.some(x => x.count == null);
    picker.replaceChildren(new Option(legacy ? "重启本机服务后可找回未训练实验" :
      items.length ? "选择本机实验 · " + items.length : "尚无本机实验", ""),
      ...items.map((x) => new Option(
        new Date(x.created).toLocaleString("zh-CN", {hour12:false}) + " · " + x.id.slice(0,8) +
        " · " + (x.count == null ? "已保存权重" : x.count ? x.count + " 个 Run" +
          (inProgress(x) ? " · " + phases[x.status] : "") : "已加载，待训练"), x.id)));
    picker.value = items.some(x => x.id === eid) && mode === "live" ? eid : "";
  } catch {
    if (revision === listRevision) picker.replaceChildren(
      new Option("实验列表读取失败", ""), new Option("重新读取", "retry"));
  }
}
async function archives() {
  const list = await api("experiments");
  $("archive").replaceChildren(
    ...[
      ["benchmark", "随附基准 · 历史 11 个模型"],
      ...list.map((x) => [
        x.id,
        new Date(x.created).toLocaleString() + " · " + (x.label || x.id.slice(0, 8)),
      ]),
    ].map(([v, s]) => new Option(s, v)),
  );
}
const navPaths = {
  data: "M3 6c0-3 18-3 18 0s-18 3-18 0zm0 0v12c0 3 18 3 18 0V6M3 12c0 3 18 3 18 0",
  window: "M3 5h18v14H3zM8 5v14m7-14v14",
  training: "M2 13h5l3-8 4 15 3-9 2 2h3",
  models: "m3 8 9-5 9 5-9 5zM3 12l9 5 9-5M3 16l9 5 9-5",
  forecast: "M3 19V5m0 14h18M5 15l5-6 4 3 6-8",
  evaluation: "M4 20h16M6 17v-5m6 5V4m6 13V8",
};
function navIcon(route) {
  return '<svg aria-hidden="true" viewBox="0 0 24 24"><path d="' + navPaths[route] + '"/></svg>';
}
function controls() {
  $("nav").innerHTML = Object.entries(pages)
    .map(([k, v]) => `<a href="#${k}" ${page === k ? 'aria-current="page"' : ""}>${navIcon(k)}<span>${v}</span></a>`)
    .join("");
  $("title").textContent = pages[page];
  $("mode").value = mode;
  $("source").textContent = mode === "live" ? "现场实验" : "历史实验 · 只读";
  $("identity").textContent = snap
    ? (eid === "benchmark" ? "项目基准档案" : "实验 ID " + eid) + " · PeMS08"
    : contextError ? "读取失败"
    : eid
      ? "正在加载实验"
      : "未加载数据集";
  $("archive-wrap").hidden = mode !== "history";
  $("resume-wrap").hidden = mode !== "live";
  if (mode === "live" && $("resume").value !== eid)
    $("resume").value = [...$("resume").options].some(x => x.value === eid) ? eid : "";
  $("new").hidden = mode !== "live";
  $("runs").replaceChildren(
    ...(snap?.runs.length
      ? snap.runs.map(
          (r) =>
            new Option(names[r.model] + " · " + (r.id === r.model ? "历史基准" : r.id.slice(0, 8)), r.id),
        )
      : [new Option("暂无运行", "")]),
  );
  $("runs").value = rid;
  $("runs").disabled = !snap?.runs.length;
}
async function upload(file) {
  if (!file || pending) return;
  pending = true;
  const t = token;
  say("正在上传、校验 PeMS08 并建立数据集版本…");
  $("load").disabled = true;
  try {
    const info = await api("load", {}, file);
    if (t !== token) return;
    eid = info.id;
    rid = "";
    save();
    liveList();
    const loaded = await loadContext();
    if (loaded && mode === "live" && eid === info.id && snap?.info.id === eid && profile)
      say("数据加载完成 · 等待训练");
  } catch (e) {
    if (t === token) {
      say("加载失败：" + e.message, true);
      pending = false;
      render();
    }
  }
}
function keyValues(items) {
  return (
    '<dl class="ws-keyvalues">' +
    items.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join("") +
    "</dl>"
  );
}
function splitOverview() {
  const labels = ["训练", "验证", "测试"];
  const band =
    '<div aria-hidden="true" class="ws-band">' +
    profile.splits.map((s) => `<i style="flex:${s.steps}"></i>`).join("") +
    "</div>";
  return (
    band +
    table(
      ["区间", "起止日期", "窗口", "目标值"],
      profile.splits.map((s, i) => [
        labels[i],
        `<span class="ws-split-dates"><time>${s.firstDate}</time><span aria-hidden="true">–</span><time>${s.lastDate}</time></span>`,
        s.windows.toLocaleString(),
        s.targets.toLocaleString(),
      ]),
    )
  );
}
function stationOverview() {
  const entries = Object.entries(profile.profiles);
  const limit = Math.max(...entries.map(([, p]) => p.trainMean), 1);
  return (
    '<div class="ws-stations">' +
    entries
      .map(
        ([id, p]) =>
          `<button type="button" data-station="${esc(id)}" aria-pressed="${Number(id) === form.station}" aria-label="站点 ${esc(id)}，训练集平均流量 ${fmt(p.trainMean)}"><span>${esc(id)}</span><i style="--amount:${(100 * p.trainMean) / limit}%"></i><b>${fmt(p.trainMean)}</b></button>`,
      )
      .join("") +
    "</div>"
  );
}
function dataPage() {
  if (!profile || !snap) {
    if (mode === "live" && !eid)
      return (
        '<div class="ws-split ws-entry">' +
        card(
          "载入 PeMS08 数据",
          "<p>选择包含 <code>pems08.npz</code> 的本地文件夹。加载后可查看站点流量、数据质量和窗口样本。</p>" +
            '<label class="ws-file-field">训练数据目录<input id="load" type="file" webkitdirectory aria-label="选择 PeMS08 数据文件夹"></label>',
          "ws-loader",
        ) +
        card(
          "查看已有实验",
          "<p>打开已保存的模型、预测和评价指标，按 Run 回看实验过程。</p>" +
            '<button type="button" id="open-history">进入历史实验 →</button>',
          "ws-readonly",
        ) +
        "</div>"
      );
    return empty(
      $("message").classList.contains("error")
        ? "数据集概览暂不可用，请查看上方错误提示。"
        : "正在读取数据集概览…",
    );
  }
  const q = profile.quality,
    p = profile.profiles[form.station];
  const rate = (value) => q.selectedCells ? (100 * value / q.selectedCells).toFixed(2) + "%" : "—";
  const readings = [
    ["models", "选取的实验站", q.selectedStations.length + " 站", "原数据共 " + q.shape[1] + " 站"],
    ["window", "采样时间步", q.shape[0].toLocaleString(), "全时段采样"],
    ["training", "采样间隔", q.frequencyMinutes + " 分钟", "时间序列分辨率"],
    ["data", "实验站有限流量值", q.finiteCount.toLocaleString(), "有限值占比 " + rate(q.finiteCount) + " · 含零流量"],
  ];
  const dataHeader = '<div class="ws-kpis">' + readings.map(([icon, label, value, note]) =>
    `<section class="yl-card ws-kpi"><h2>${navIcon(icon)}${label}</h2><strong>${value}</strong><small>${note}</small></section>`,
  ).join("") + '</div>' +
    `<div class="ws-source ws-dataset-meta"><span>${profile.splits[0].firstDate} — ${profile.splits.at(-1).lastDate}</span><button id="jump-samples">站点均值与原始切片 ↓</button><details><summary>数据版本</summary><code class="id">SHA-256 · ${esc(snap.info.sha256)}</code></details></div>`;
  const daily = p[form.day];
  const profiles = Object.values(profile.profiles);
  const average = daily.map((_, i) => {
    const values = profiles.map((station) => station[form.day][i]).filter(Number.isFinite);
    return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
  });
  const dailyPoints = daily.flatMap((value, i) => Number.isFinite(value) ? [{ value, i }] : []);
  const peak = dailyPoints.reduce((max, point) => !max || point.value > max.value ? point : max, null);
  const low = dailyPoints.reduce((min, point) => !min || point.value < min.value ? point : min, null);
  const chart = card(
    "交通流量趋势总览",
    '<div class="tools">' + stationField() +
      field("日期类型", "day", [["weekday", "工作日"], ["weekend", "周末"]], form.day) +
    "</div>" +
    plot(
      "训练集日内均值",
      [
        { v: daily, color: "var(--yl-observed)", label: "站点 " + form.station, area: true },
        { v: average, color: "var(--ws-comparison)", label: "实验站点均值", dash: "5 4" },
      ],
      "辆 / 5 分钟",
      "00:00",
      "23:55",
      {
        wide: true,
        height: 266,
        ticks: [3, 6, 9, 12, 15, 18, 21].map((hour) => [hour * 12, String(hour).padStart(2, "0") + ":00"]),
        pointLabel: (i) => clock(i).slice(-5),
      },
    ) + (peak && low
      ? `<div class="ws-diurnal">${keyValues([
          ["日内最高 · " + clock(peak.i).slice(-5), fmt(peak.value)],
          ["日内最低 · " + clock(low.i).slice(-5), fmt(low.value)],
          ["当前站训练集均值", fmt(p.trainMean)],
        ])}</div>`
      : ""),
    "ws-data-chart",
    { icon: "forecast", caption: "TRAFFIC FLOW OVERVIEW" },
  );
  const quality = card(
    "实验站点数据质量",
    keyValues([
      ["流量值总数", q.selectedCells.toLocaleString()],
      ["非有限值", (q.selectedCells - q.finiteCount).toLocaleString() + " · " + rate(q.selectedCells - q.finiteCount)],
      ["零流量值", q.zeroCount.toLocaleString() + " · " + rate(q.zeroCount)],
      ["当前站最小 / 最大", p.min + " / " + p.max],
    ]) + '<p class="unit">单位为辆 / 5 分钟。零值保留，不能仅凭零流量或有限值占比判断设备故障。</p>',
    "ws-quality",
    { icon: "data", caption: "DATA QUALITY" },
  );
  return dataHeader +
    '<div class="ws-split ws-data-layout">' + chart + '<div class="ws-rail">' +
      quality + card("时间顺序划分", splitOverview(), "", { icon: "window" }) +
    "</div></div>" +
    '<div class="ws-split ws-data-bottom">' +
      card("各站训练集均值", '<p class="unit">辆 / 5 分钟 · 选择站点查看日内曲线</p>' + stationOverview(), "", { icon: "evaluation" }) +
      card("原始采样切片 · 站点 " + form.station, table(["时间步", "流量", "占有率", "速度"], p.samples), "", { icon: "data" }) +
    "</div>";
}
function stationField() {
  return field(
    "目标站",
    "station",
    snap.info.meta.stations.map((x) => [x, "站点 " + x]),
    form.station,
  );
}
const firstOrigin = 14111, lastOrigin = 17852;
const validOrigin = (value) => Number.isInteger(value) && value >= firstOrigin && value <= lastOrigin;
const originHint = "请输入 " + firstOrigin + "–" + lastOrigin + " 之间的整数";
function windowTools() {
  return (
    '<div class="tools">' +
    stationField() +
    `<label>测试集预测起点<input required id="origin" type="number" min="${firstOrigin}" max="${lastOrigin}" value="${form.origin}" aria-invalid="${!validOrigin(form.origin)}" aria-describedby="origin-hint"><small id="origin-hint" role="alert">${validOrigin(form.origin) ? "" : originHint}</small></label>` +
    field(
      "历史输入",
      "gap",
      [
        [0, "完整"],
        [3, "末尾缺测 15 分钟"],
      ],
      form.gap,
    ) +
    "</div>"
  );
}
async function sample(predict, keepControls = false) {
  const seq = ++windowRevision,
    t = token;
  const args = { experiment: eid, run: rid, station: form.station, origin: form.origin, gap: form.gap };
  const routeAtStart = page;
  const isCurrent = () => t === token && seq === windowRevision && page === routeAtStart &&
    eid === args.experiment && rid === args.run && form.station === args.station &&
    form.origin === args.origin && form.gap === args.gap;
  forecast = null;
  if (!validOrigin(form.origin)) {
    win = windowNotice = null;
    render();
    return;
  }
  windowNotice = predict ? { busy: true, text: "正在运行单窗预测…" } : null;
  if (!keepControls) render();
  try {
    const x = await api(predict ? "forecast" : "window", args);
    if (!isCurrent()) return;
    if (predict) {
      forecast = x;
      windowNotice = { text: "单窗预测完成 · " + names[x.model] + " · 站点 " + x.station +
        " · " + clock(x.origin) + " · " + (x.gap ? "末尾缺测 15 分钟" : "完整输入") +
        " · " + x.inference_device.toUpperCase() };
    }
    win = x;
    if (!keepControls) render();
  } catch (e) {
    if (isCurrent()) {
      win = forecast = null;
      windowNotice = { error: true, text: redactLocalPaths(e.message) };
      render();
    }
  }
}
function windowClock() {
  return clock(win.origin - win.used.length + 1 + step) + " · " +
    (step >= win.used.length - win.gap ? "缺测，沿用此前最近观测" : "可观测") + " · 辆 / 5 分钟";
}
function windowPage() {
  const controls = card("窗口设置", windowTools(), "ws-window-tools", { icon: "window" });
  if (!validOrigin(form.origin)) return controls + empty("等待有效预测起点。");
  if (!win) return controls + empty(windowNotice?.error ? esc(windowNotice.text) : "正在读取当前站点的窗口样本…");
  const n = win.used.length,
    targets = win.truth.length;
  const cells =
    win.used
      .map((value, i) => {
        const missing = i >= n - win.gap;
        return `<div class="ws-cell ${i <= step ? "read" : ""} ${missing ? "gap" : ""}" ${i === step ? 'aria-current="step"' : ""} title="${clock(win.origin - n + 1 + i)} · ${missing ? "填补输入" : "观测输入"}"><span>t${i === n - 1 ? "" : "−" + (n - 1 - i)}</span><strong>${fmt(value)}</strong></div>`;
      })
      .join("") +
    '<span aria-hidden="true"></span>' +
    win.truth
      .map(
        (value, i) =>
          `<div class="ws-cell target" title="预测目标 · ${clock(win.origin + i + 1)}"><span>t+${i + 1}</span><strong>${fmt(value)}</strong></div>`,
      )
      .join("");
  const reading = facts([
    ["已读历史值", step + 1 + " / " + n],
    ["当前输入（辆）", fmt(win.used[step])],
    ["目标步数", targets],
  ]);
  const timeline = card(
    "样本时间轴",
    '<div class="ws-source"><span>深蓝为当前输入 · 浅蓝为已读' + (win.gap ? ' · 虚框为缺测填补' : '') + '</span><span class="ws-pill">起点 ' +
      clock(win.origin) +
      "</span></div>" +
      '<div class="ws-matrix">' +
      `<div class="ws-segment history">历史输入（${n} 步）</div><div class="ws-segment target">未来目标（${targets} 步）</div>` +
      cells +
      "</div>" +
      '<div class="ws-window-readout">' + reading +
      '<div class="tools">' +
      btn("step", "下一步") +
      btn("play", play ? "暂停" : "播放窗口") +
      '</div></div><p class="unit ws-window-clock">' +
      windowClock() + "</p>",
    "ws-timeline",
    { icon: "models", caption: "WINDOW TIMELINE" },
  );
  const visible = n - win.gap;
  const chart = (win.gap ? '<p class="ws-mask-note">遮挡 ' + clock(win.origin - win.gap + 1) +
    ' – ' + clock(win.origin).slice(-5) + ' · 用 ' + clock(win.origin - win.gap).slice(-5) +
    ' 的观测值 ' + fmt(win.used[visible-1]) + ' 填补，图中不显示被遮挡的原值。</p>' : '') + plot(
    "输入窗口与实测目标",
    [
      { v: win.used.slice(0, visible), color: "var(--yl-observed)", label: "可观测输入", area: true },
      ...(win.gap ? [{ v:win.used.slice(visible-1), x:Array.from({length:win.gap+1}, (_,i)=>visible-1+i),
        color:"var(--ws-comparison)", label:"缺测填补", dash:"6 4", joinAt:0 }] : []),
      { v: win.truth, x: win.truth.map((_, i) => n + i), color: "var(--yl-forecast)", label: "实测目标" },
    ],
    "辆 / 5 分钟",
    clock(win.origin - n + 1),
    clock(win.origin + targets),
    { wide: true, boundary: n - 1, boundaryLabel: "起点 " + clock(win.origin).slice(-5),
      pointLabel: (i, series) => clock(win.origin - n + 1 + (series.x?.[i] ?? i)) },
  );
  const sampleTotal = profile.splits.reduce((total, split) => total + split.windows, 0);
  const splitBars = profile.splits.map((split, i) => {
    const pct = sampleTotal ? (100 * split.windows / sampleTotal).toFixed(1) : "0.0";
    return `<div class="ws-split-stat"><span>${["训练窗口", "验证窗口", "测试窗口"][i]}</span><strong>${split.windows.toLocaleString()} <small>(${pct}%)</small></strong><span class="ws-meter"><i style="width:${pct}%"></i></span></div>`;
  }).join("");
  return (
    controls +
    timeline +
    '<div class="ws-split">' +
    card("窗口流量", chart, "", { icon: "forecast", caption: "WINDOW FLOW" }) +
    card("样本划分", splitBars, "ws-sample-splits", { icon: "models", caption: "DATASET SPLIT" }) +
    "</div>"
  );
}
const hasWeight = (r) => r && (r.weights || ["persistence", "daily"].includes(r.model));
function artifact(r, file) {
  if (file === "run.json" && r.error) {
    const json = JSON.stringify(r, (_, value) => typeof value === "string" ? redactLocalPaths(value) : value, 2);
    return "data:application/json;charset=utf-8," + encodeURIComponent(json);
  }
  return linkApi("artifact", { experiment: eid, run: r.id, file });
}
function runBadge(run) {
  return `<span class="ws-pill" data-tone="${esc(run.status)}">${esc(phases[run.status] || run.status)}</span>`;
}
function runLabel(id) {
  const label = /^[a-f0-9]{32}$/i.test(id) ? id.slice(0, 10) + "…" : id;
  return `<div class="id" title="${esc(id)}">${esc(label)}</div>`;
}

function modelsPage() {
  const r = current();
  const list = snap.runs.length
    ? table(
        ["模型 / Run", "训练设备", "记录轮数", "最佳轮次", "创建时间", "状态"],
        snap.runs.map((x) => [
          `<button type="button" class="ws-asset" data-run="${esc(x.id)}" aria-pressed="${x.id === rid}">${esc(names[x.model] || x.model)}</button>${runLabel(x.id)}`,
          esc(x.device?.toUpperCase() || "—"),
          x.status === "failed" && !x.weights ? "计划 " + x.epochs : x.epochs || "—",
          esc(x.best_epoch ?? x.config?.best_epoch ?? "—"),
          x.created ? new Date(x.created).toLocaleString("zh-CN", {hour12:false}) : "归档未记录",
          runBadge(x),
        ]),
      )
    : empty("训练完成后可在这里查看模型文件。");
  const registry = card("模型记录 · " + snap.runs.length, list, "ws-registry", { icon: "models", caption: "MODEL REGISTRY" });
  if (!r) return registry;
  const score = r.metrics?.find((m) => m.scenario === "clean" && m.horizon_min === 0);
  const overview = card(
    names[r.model] || esc(r.model),
    '<div class="ws-source">' +
      runBadge(r) +
      '<span class="id">Run · ' +
      esc(r.id) +
      "</span></div>" +
      keyValues([
        ["数据集", "PeMS08"],
        ["架构", r.parameters?.architecture || r.config?.architecture || "归档未记录"],
        [r.status === "failed" && !r.weights ? "计划轮数" : "训练轮数", r.epochs ?? "—"],
        ["权重", r.weights || "无权重文件"],
        [
          "创建时间",
          r.created ? new Date(r.created).toLocaleString("zh-CN", { hour12: false }) : "归档未记录",
        ],
      ]) +
      (score
        ? facts([
            ["完整输入 MAE", fmt(score.mae)],
            ["完整输入 RMSE", fmt(score.rmse)],
          ]) + '<p class="unit">三步合并 · 辆 / 5 分钟</p>'
        : '<p class="unit ws-context-note">尚无已归档的测试集评分。</p>'),
    "ws-model-detail",
    { caption: "MODEL DETAILS" },
  );
  const files = r.artifacts || [
    "run.json",
    ...(r.weights ? [r.weights, "history.csv", "batch_loss.csv"] : []),
    ...(r.predictions ? [r.predictions] : []),
    ...(r.metrics.length ? ["metrics.csv"] : []),
  ];
  const assets =
    (eid === "benchmark"
      ? '<p class="unit">随附基准 · 只读</p><p>' +
        (r.weights ? '本机推理权重 <code>' + esc(r.weights) + '</code>' : '此基线直接使用历史观测，无需训练权重。') +
        '</p><a class="ws-open-data" href="#forecast">使用当前模型进行单窗预测 →</a>'
      : '<div class="links ws-links">' +
        files.map((file) => {
          const format = file.split(".").at(-1).toUpperCase();
          return `<a href="${artifact(r, file)}" download="${esc(file)}">${navIcon(format === "CSV" ? "window" : "models")}<span><strong>${esc(file)}</strong><small>${esc(format)}</small></span></a>`;
        }).join("") +
        "</div>") +
    (r.finished
      ? '<p class="unit">本阶段完成于 ' +
        esc(new Date(r.finished).toLocaleString("zh-CN", { hour12: false })) +
        "</p>"
      : "");
  return (
    registry +
    '<div class="ws-split ws-model-assets">' +
    overview +
    card("Run 产物", assets, "ws-artifact-panel", { caption: "RUN ARTIFACTS" }) +
    "</div>"
  );
}
// Navigation is read-only. Only the two explicit action buttons submit work.
function runGuide() {
  if (mode !== "live" || !snap || !["training", "forecast", "evaluation"].includes(page)) return "";
  const r = current();
  const status = r?.status, failed = status === "failed" ? r.failed_action : null;
  const busy = pending || active();
  const link = (to, label) => '<a href="#' + to + '">' + label + ' →</a>';
  let heading = phases[status] || "等待训练", text = "", action = "";
  if (status === "trained" || failed === "predict") {
    heading = failed ? "测试集预测失败" : "训练完成";
    text = "用最佳权重生成完整和缺测两组预测，才能评分。单窗回放仅用于演示。";
    action = page === "forecast"
      ? btn("predict", failed ? "重试测试集预测" : "生成测试集预测", busy || replaying || !!windowNotice?.busy)
      : link("forecast", "前往全测试集预测");
  } else if (status === "predicted" || failed === "evaluate") {
    heading = failed ? "评估失败" : "测试集预测已保存";
    text = "根据 " + r.predictions + " 计算 MAE 和 RMSE，三步合并时汇总全部预测点。";
    action = page === "evaluation"
      ? btn("evaluate", failed ? "重新计算测试指标" : "计算测试指标", busy)
      : link("evaluation", "前往实验评估");
  } else if (status === "evaluated") {
    const included = page !== "evaluation" || $("panel").querySelector(".ws-current-run");
    text = included ? "全测试集预测和评分已保存。" : "当前筛选未包含此 Run，请核对输入情形、时距和训练条件。";
    action = page !== "evaluation" ? link("evaluation", "查看评估结果") :
      included ? '<button id="locate-score">定位当前 Run ↓</button>' : "";
  } else if (status === "predicting" || status === "evaluating") {
    text = "任务结束后将自动更新，请保持本机服务运行。";
  } else {
    if (page === "training") return "";
    text = status === "failed" ? "请检查训练日志，当前 Run 尚未生成可用权重。" :
      r ? "等待训练结束并保存权重。" : "请先选择模型、设备和训练轮数。";
    action = link("training", r ? "查看训练任务" : "前往模型训练");
  }
  const reason = failed && r.error && page !== "training" ? '<small class="error">' +
    esc(redactLocalPaths(r.error)) + '</small>' : "";
  return '<section class="ws-guide" aria-label="当前 Run 进度"><div><b>' + heading +
    '</b><span>' + esc(text) + '</span>' + reason + '</div>' + action + '</section>';
}
function forecastContext(originLabel) {
  const r = current();
  const device = r?.device?.toUpperCase();
  return keyValues([
    ["模型", names[r?.model] || "尚未选择"],
    ["Run 创建", r?.created ? new Date(r.created).toLocaleString("zh-CN", {hour12:false}) : "—"],
    ["训练设备", device || "—"],
    ["目标站", form.station],
    ["预测起点", originLabel],
    ["输入情形", form.gap ? "末尾缺测 15 分钟" : "完整输入"],
    ["单窗推理", forecast?.inference_device?.toUpperCase() || "等待预测"],
    ["全测试集推理", r?.predictions ? device : r?.status === "predicting" ? "运行中 · " + device :
      r?.status === "evaluated" ? "归档未记录设备" : "尚未生成"],
  ]);
}
function forecastPage() {
  const r = current();
  const unavailable = !validOrigin(form.origin) || !hasWeight(r) || active() || pending || !!windowNotice?.busy;
  const buttons =
    '<div class="tools">' +
    btn("one", "运行单窗预测", unavailable || replaying) +
    btn("nextForecast", "下一窗口", unavailable || replaying || form.origin >= lastOrigin) +
    btn("replay", replaying ? "暂停回放" : "连续回放", !replaying && unavailable) +
    "</div>";
  let result = empty(!validOrigin(form.origin) ? "等待有效预测起点。" : windowNotice?.busy ? "正在读取当前窗口的预测结果…" :
    hasWeight(r) ? "选择窗口后点击预测。" : "等待本次训练保存可用权重。");
  if (forecast) {
    const observed = forecast.history.map((v, i) => (i < 12 - forecast.gap ? v : null));
    const series = [{ v: observed, color: "var(--yl-observed)", label: "可观测历史", area: true }];
    if (forecast.gap)
      series.push({
        v: forecast.used.map((v, i) => (i >= 11 - forecast.gap ? v : null)),
        color: "var(--ws-comparison)",
        label: "末尾缺测填补", dash: "5 3", joinAt: 11 - forecast.gap,
      });
    for (const [key, color, label] of [
      ["prediction", "var(--yl-forecast)", "模型预测"],
      ["truth", "var(--ws-comparison)", "未来实测"],
    ]) {
      series.push({ v: [...Array(12).fill(null), ...forecast[key]], color, label, dash: key === "truth" ? "5 3" : "" });
    }
    const errors = forecast.prediction.map((v, i) => v - forecast.truth[i]);
    const mae = errors.reduce((sum, v) => sum + Math.abs(v), 0) / errors.length;
    const rmse = Math.sqrt(errors.reduce((sum, v) => sum + v * v, 0) / errors.length);
    result =
      plot(
        "历史与未来 15 分钟",
        series,
        "辆 / 5 分钟",
        clock(forecast.origin - 11),
        clock(forecast.origin + 3),
        {wide:true,boundary:11,boundaryLabel:"起点 " + clock(forecast.origin).slice(-5),pointLabel:i=>clock(forecast.origin-11+i)},
      ) +
      '<div class="ws-local-score">' + facts([["窗口 MAE",fmt(mae)],["窗口 RMSE",fmt(rmse)]]) +
      '<span>仅本窗口三步 · 辆 / 5 分钟</span></div>' +
      table(
        ["时距", "模型预测", "实际观测", "绝对误差"],
        forecast.prediction.map((v, i) => [
          (i + 1) * 5 + " 分钟",
          fmt(v),
          fmt(forecast.truth[i]),
          fmt(Math.abs(v - forecast.truth[i])),
        ]),
      );
  }
  return (
    '<div class="ws-split ws-forecast">' +
      card("单窗预测回放", '<div id="window-notice" role="status" class="' +
        (windowNotice?.error ? 'error' : '') + '">' + esc(windowNotice?.text) + '</div><div id="window-result">' + result + '</div>',
        "ws-forecast-chart", { icon: "forecast", caption: "SINGLE-WINDOW REPLAY" }) +
      '<div class="ws-rail">' +
      card("回放控制", windowTools() + buttons, "ws-replay-controls", { icon: "training", caption: "REPLAY CONTROL" }) +
      card("预测上下文", '<div id="forecast-context">' +
        forecastContext(validOrigin(form.origin) ? clock(form.origin) : "等待有效起点") + '</div>',
        "", { icon: "models", caption: "PREDICTION CONTEXT" }) + "</div></div>"
  );
}
function evaluationPage() {
  const r = current(),
    metric = form.metric,
    h = Number(form.horizon),
    s = form.scenario;
  const conditions = (x) =>
    JSON.stringify([
      x.history_steps,
      x.horizon_minutes,
      x.split,
      x.stations,
      x.seed,
      x.epochs,
      x.params?.hidden,
      x.params?.batch,
      x.params?.lr,
      x.params?.samples,
      x.params?.patience,
      x.params?.weight_decay,
      x.params?.beta,
    ]);
  const completed = snap.runs.filter(
    (x) =>
      x.status === "evaluated" &&
      x.protocol === snap.info.protocol &&
      (eid === "benchmark" ||
        (r &&
          x.dataset_sha256 === snap.info.sha256 &&
          x.graph_sha256 === snap.info.graph_sha256 &&
          conditions(x) === conditions(r))),
  );
  const representatives = new Map();
  completed.forEach((x) => representatives.set(x.model, x));
  if (completed.includes(r)) representatives.set(r.model, r);
  const rows = [...representatives.values()]
    .map((run) => ({ run, score: run.metrics.find((m) => m.scenario === s && m.horizon_min === h) }))
    .filter((x) => x.score)
    .sort((a, b) => a.score[metric] - b.score[metric]);
  const both = (model, scenario, horizon) =>
    representatives.get(model)?.metrics.find((m) => m.scenario === scenario && m.horizon_min === horizon);
  const a = both("gcn_tcn_self", "gap15", 0),
    b = both("gcn_tcn", "gap15", 0);
  const gru = ["gru_plain", "gru_time", "gru_robust"].map((k) => [k, both(k, s, h)]);
  const first = rows[0],
    max = rows.at(-1)?.score[metric] || 1;
  const rangeName = s === "clean" ? "完整输入" : "末尾缺测 15 分钟";
  const horizonName = h ? h + " 分钟" : "三步合并";
  const filter =
    '<div class="tools">' +
    field(
      "输入情形",
      "scenario",
      [
        ["clean", "完整输入"],
        ["gap15", "末尾缺测 15 分钟"],
      ],
      s,
    ) +
    field(
      "预测时距",
      "horizon",
      [
        [0, "三步合并"],
        [5, "5 分钟"],
        [10, "10 分钟"],
        [15, "15 分钟"],
      ],
      h,
    ) +
    field(
      "排序",
      "metric",
      [
        ["mae", "MAE"],
        ["rmse", "RMSE"],
      ],
      metric,
    ) +
    "</div>";
  const summary = first
    ? card(
        rows.length > 1 ? "本组最低 " + metric.toUpperCase() : "本组已评估模型",
        '<div class="ws-best-name">' +
          esc(names[first.run.model] || first.run.model) +
          "</div>" +
          facts([
            ["MAE", fmt(first.score.mae)],
            ["RMSE", fmt(first.score.rmse)],
          ]) +
          '<p class="unit">' +
          rangeName +
          " · " +
          horizonName +
          " · 辆 / 5 分钟</p>",
        "ws-lead",
        { caption: "BEST MODEL PERFORMANCE" },
      )
    : card("评估结果", empty("暂无已评估的可比模型。"));
  const compare = card(
    (mode === "live" ? "现场" : "历史") + "实验 · 评估范围",
    filter +
      '<p class="unit">' +
      (eid === "benchmark"
        ? "仅展示项目基准档案。"
        : "限定本实验、同训练条件；同模型优先采用当前选中的已评估 Run。") +
      "</p>",
    "ws-scope",
    { caption: "EVALUATION SCOPE" },
  );
  if (mode === "live" && !completed.length) {
    const readiness = card("当前 Run · 评估准备", keyValues([
      ["模型", names[r?.model] || "等待训练"],
      ["最佳权重", r?.weights || "尚未保存"],
      ["全测试集预测", r?.predictions || (r?.status === "predicting" ? "正在生成" : "尚未生成")],
      ["测试指标", r?.status === "evaluating" ? "正在计算" : "暂无可比结果"],
    ]), "", { caption: "EVALUATION CHECKLIST" });
    return '<div class="ws-columns ws-eval-head">' + readiness + compare + "</div>";
  }
  const ranking = card(
    "模型误差排名 · " + rows.length,
    rows.length
      ? table(
          ["名次", "模型 / Run", "设备", "预测数", "MAE", "RMSE", "距首名 · " + metric.toUpperCase()],
          rows.map(({ run, score }, i) => [
            rows.length > 1 ? String(i + 1).padStart(2, "0") : "—",
            `<div class="ws-rank-name"><div><strong>${esc(names[run.model] || run.model)}</strong>${runLabel(run.id)}</div>${run.id === rid ? '<span class="ws-pill ws-current-run">当前 Run</span>' : ""}</div>`,
            esc(run.device),
            score.n.toLocaleString(),
            ...["mae", "rmse"].map((m) =>
              m === metric
                ? "<strong>" +
                  fmt(score[m]) +
                  '</strong><span class="ws-rank"><i style="width:' +
                  (100 * score[m]) / max +
                  '%"></i></span>'
                : fmt(score[m]),
            ),
            i === 0 ? "—" : '<span class="ws-delta" title="原始差值 +' + (score[metric] - first.score[metric]).toFixed(6) + '">' +
              (score[metric] === first.score[metric] ? "持平" : score[metric] - first.score[metric] < 0.005 ?
                "&lt; 0.005" : "+" + fmt(score[metric] - first.score[metric])) + "</span>",
          ]),
        ) + (rows.length > 1 ? '<p class="unit">距首名按未取整的指标计算，差值越小越接近首名。悬停可查看六位小数。</p>' : '')
      : empty(
          eid.startsWith("legacy-") ? "该旧版记录仅保存三步合并的指标。" : "当前条件下尚无可比的模型成绩。",
        ),
    "ws-ranking",
    { caption: "MODEL PERFORMANCE RANKING" },
  );
  const ablations =
    '<div class="ws-rail">' +
    card(
      "GRU 消融 · " + metric.toUpperCase(),
      gru.every((x) => x[1])
        ? '<div class="ws-ablation">' +
            gru
              .map(
                ([k, m]) =>
                  "<div><span>" +
                  esc(names[k]) +
                  "</span><strong>" +
                  fmt(m[metric]) +
                  '</strong><i style="width:' +
                  (100 * m[metric]) / Math.max(...gru.map((x) => x[1][metric]), Number.EPSILON) +
                  '%"></i></div>',
              )
              .join("") +
            '</div><p class="unit">' +
            rangeName +
            " · " +
            horizonName +
            "</p>"
        : empty("等待无时间特征、时间特征、缺测增强三项可比结果。"),
      "ws-ablation-panel",
      { caption: "GRU ABLATION STUDY" },
    ) +
    card(
      (mode === "history" ? "历史实验" : "现场实验") + " · 邻站对照",
      a && b && a.mae > 0
        ? '<p class="unit ws-fixed-scope">固定对照 · 末尾缺测 15 分钟 · 三步合并</p><div class="ws-change">' +
            (((b.mae - a.mae) / a.mae) * 100).toFixed(1) +
            '% <span>MAE 相对变化</span></div>' +
            '<div class="ws-neighbor-bars">' +
            [["仅本站 MAE", a.mae], ["加入邻站 MAE", b.mae]].map(([label, mae]) =>
              `<div class="ws-split-stat"><span>${label}</span><strong>${fmt(mae)}</strong><span class="ws-meter"><i style="width:${100 * mae / Math.max(a.mae, b.mae)}%"></i></span></div>`,
            ).join("") + "</div>" +
            '<p class="unit">单位为辆 / 5 分钟 · 此对照不随上方筛选变化。</p>'
        : empty("等待仅本站与路网邻站完成可比评估。"),
      "ws-neighbors",
      { caption: "NEIGHBOR STATION COMPARISON" },
    ) +
    "</div>";
  return (
    '<div class="ws-columns ws-eval-head">' +
    summary +
    compare +
    '</div><div class="ws-split">' +
    ranking +
    ablations +
    "</div>"
  );
}
function showGraphTip(event) {
  const point = event.target.closest?.("circle[data-tip]");
  const box = event.target.closest?.(".plotbox");
  if (!box) return;
  const tip = box.querySelector(".ws-tip");
  if (!tip) return;
  tip.hidden = !point || event.type === "focusout" || event.type === "pointerout";
  if (tip.hidden) return;
  tip.textContent = point.dataset.tip;
  const dot = point.getBoundingClientRect(),
    frame = box.getBoundingClientRect();
  tip.style.left =
    Math.max(4, Math.min(frame.width - tip.offsetWidth - 4, dot.left - frame.left - tip.offsetWidth / 2)) +
    "px";
  tip.style.top = Math.max(2, dot.top - frame.top - tip.offsetHeight - 5) + "px";
}
for (const event of ["pointerover", "pointerout", "focusin", "focusout"])
  $("panel").addEventListener(event, showGraphTip);
let trainingHeaderKey = "";
function render() {
  document.body.dataset.route = page;
  const training = page === "training";
  document.body.classList.toggle("training-route", training);
  const headerKey = training ? JSON.stringify([mode,eid,rid,!!snap,snap?.runs.map(r=>r.id)]) : "";
  if (!training || trainingHeaderKey !== headerKey) controls();
  trainingHeaderKey = headerKey;
  const panel = $("panel");
  if (contextError) {
    panel.innerHTML = card("无法读取当前实验",
      '<p>可重新读取本机记录，无需再次上传数据。</p>' + btn("retry-context", "重新读取"));
    $("retry-context").onclick = loadContext;
    return;
  }
  if (training) {
    TrainingMonitor.render(panel);
    panel.querySelector(".ws-guide")?.remove();
    panel.insertAdjacentHTML("afterbegin", runGuide());
    return;
  }
  if (page !== "data" && !snap) {
    panel.innerHTML = card(pages[page], eid ? empty("正在读取实验上下文…") :
      empty("尚未加载实验数据。")+'<a class="ws-open-data" href="#data">前往数据探索 →</a>');
    return;
  }
  panel.innerHTML = {
    data: dataPage,
    window: windowPage,
    models: modelsPage,
    forecast: forecastPage,
    evaluation: evaluationPage,
  }[page]();
  panel.insertAdjacentHTML("afterbegin", runGuide());
  if (page === "window" && win) advanceWindow();
  when("jump-samples", "click", () => {
    const samples = panel.querySelector(".ws-data-bottom");
    samples.scrollIntoView({block:"start"});
    samples.querySelector('[aria-pressed="true"]')?.focus({preventScroll:true});
  });
  when("locate-score", "click", () => {
    const row = panel.querySelector(".ws-current-run")?.closest("tr");
    if (row) {
      row.tabIndex = -1;
      row.focus({ preventScroll: true });
      row.scrollIntoView({ block: "center" });
    }
  });
  for (const asset of panel.querySelectorAll("button[data-run]")) {
    asset.addEventListener("click", () => {
      $("runs").value = asset.dataset.run;
      $("runs").dispatchEvent(new Event("change"));
      panel.querySelector('button[data-run][aria-pressed="true"]')?.focus();
    });
  }
  for (const station of panel.querySelectorAll("button[data-station]")) {
    station.onclick = () => {
      $("station").value = station.dataset.station;
      $("station").dispatchEvent(new Event("change"));
      panel.querySelector('button[data-station][aria-pressed="true"]')?.focus({preventScroll:true});
    };
  }
  when("open-history", "click", () => {
    $("mode").value = "history";
    $("mode").dispatchEvent(new Event("change"));
  });
  when("load", "change", (e) => {
    const files = [...e.target.files].filter((f) => f.name.toLowerCase() === "pems08.npz");
    if (files.length === 1) upload(files[0]);
    else say("文件夹中应包含一份 pems08.npz", true);
  });
  // A numeric field fires change on blur. Retire the old result on the
  // first edit, without replacing the input or stealing the caret.
  when("origin", "input", (e) => {
    clearWindowResult();
    const origin = e.target.valueAsNumber;
    const valid = validOrigin(origin);
    e.target.setAttribute("aria-invalid", String(!valid));
    $("origin-hint").textContent = valid ? "" : originHint;
    if (page === "window") {
      if ($("play")) $("play").textContent = "播放窗口";
      for (const el of panel.querySelectorAll(".ws-timeline,.ws-timeline + .ws-split")) el.hidden = true;
      e.target.onblur = () => {
        if (e.target.isConnected && String(form.origin) === e.target.value) render();
      };
      return;
    }
    win = null;
    $("window-notice").replaceChildren();
    $("window-result").innerHTML = empty(valid ? "确认起点后重新预测。" : "等待有效预测起点。");
    $("forecast-context").innerHTML = forecastContext(valid ? clock(origin) : "等待有效起点");
    $("replay").textContent = "连续回放";
    const locked = pending || active();
    if ($("predict")) $("predict").disabled = locked;
    $("one").disabled = $("replay").disabled = locked || !valid || !hasWeight(current());
    $("nextForecast").disabled = $("one").disabled || origin >= Number(e.target.max);
  });
  for (const k of [
    "model",
    "device",
    "epochs",
    "day",
    "metric",
    "scenario",
    "horizon",
    "station",
    "origin",
    "gap",
  ]) {
    when(k, "change", (e) => {
      form[k] = k === "origin" && !e.target.value ? "" :
        ["epochs", "station", "origin", "gap"].includes(k) ? Number(e.target.value) : e.target.value;
      if (["origin", "gap", "station"].includes(k)) {
        clearWindowResult();
        step = 0;
        win = null;
        if (page !== "data") {
          sample(false, page === "forecast" && k === "origin");
          return;
        }
      }
      render();
    });
  }
  function advanceWindow() {
    const n = win.used.length;
    panel.querySelectorAll(".ws-cell:not(.target)").forEach((cell,i) => {
      cell.classList.toggle("read", i <= step);
      if (i === step) cell.setAttribute("aria-current", "step");
      else cell.removeAttribute("aria-current");
    });
    const readout = panel.querySelectorAll(".ws-window-readout b");
    readout[0].textContent = (step + 1) + " / " + n;
    readout[1].textContent = fmt(win.used[step]);
    panel.querySelector(".ws-window-clock").textContent = windowClock();
    $("play").textContent = play ? "暂停" : "播放窗口";
    panel.querySelectorAll(".graph circle").forEach((p,i) => p.classList.toggle("ws-pointer", i === step));
  }
  when("step", "click", () => {
    stop();
    step = (step + 1) % win.used.length;
    advanceWindow();
  });
  when("play", "click", () => {
    if (play) stop();
    else {
      if (step === win.used.length - 1) step = 0;
      play = setInterval(() => {
        step++;
        if (step === win.used.length - 1) stop();
        advanceWindow();
      }, 450);
    }
    advanceWindow();
  });
  when("one", "click", () => sample(true));
  when("nextForecast", "click", () => {
    form.origin++;
    win = forecast = null;
    sample(true);
  });
  when("replay", "click", async () => {
    if (replaying) {
      stop();
      render();
      return;
    }
    replaying = true;
    const session = ++replayRevision;
    while (session === replayRevision) {
      await sample(true);
      if (session !== replayRevision || !forecast || form.origin >= lastOrigin) break;
      await new Promise((resolve) => setTimeout(resolve, 650));
      if (session === replayRevision) form.origin++;
    }
    if (session === replayRevision) {
      stop();
      render();
    }
  });
  for (const action of ["train", "predict", "evaluate"]) when(action, "click", () => submit(action));
}
async function submit(action) {
  if (mode !== "live" || pending) return;
  pending = true;
  const t = token;
  render();
  try {
    const result = await api(
      action,
      {},
      { experiment: eid, run: rid, model: form.model, device: form.device, epochs: form.epochs },
    );
    if (t !== token) return;
    rid = result.id;
    save();
    clearWindowResult();
    say("");
    await refresh();
  } catch (e) {
    if (t === token) say(e.message, true);
  } finally {
    if (t === token) {
      pending = false;
      render();
    }
  }
}
async function route() {
  stop();
  windowRevision++;
  windowNotice = null;
  page = pages[location.hash.slice(1)] ? location.hash.slice(1) : "data";
  render();
  if (eid && snap && page === "window" && !win) await sample(false);
}
$("runs").onchange = (e) => {
  clearWindowResult();
  rid = e.target.value;
  save();
  say("");
  render();
  if (page === "window" && !win) sample(false);
};
$("new").onclick = () => {
  eid = rid = "";
  save();
  reset();
  liveList();
  location.hash = "data";
  render();
};
$("resume").onchange = (e) => {
  const selected = e.target.value;
  if (selected === "retry") return liveList();
  if (!selected || mode !== "live") {
    e.target.value = eid;
    return;
  }
  eid = selected;
  rid = "";
  try { rid = localStorage.getItem("yuliu.run." + eid) || ""; } catch { /* fall back to latest */ }
  loadContext();
};
$("archive").onchange = (e) => {
  eid = e.target.value;
  rid = "";
  loadContext();
};
$("mode").onchange = async (e) => {
  mode = e.target.value;
  reset();
  rid = "";
  eid = "";
  render();
  const t = token;
  try {
    if (mode === "history") {
      await archives();
      if (t !== token) return;
      eid = $("archive").value;
    } else {
      eid = sessionStorage.liveExperiment || "";
      rid = sessionStorage.liveRun || "";
      liveList();
    }
    await loadContext();
  } catch (err) {
    say(err.message, true);
  }
};
window.addEventListener("hashchange", route);
(async () => {
  try {
    Object.assign(sys, await api("system"));
    $("ws-device").textContent = sys.cuda_available ? (sys.gpus?.[0]?.name || "CUDA") : (sys.cpu || "CPU");
    form.device = sys.cuda_available ? "cuda" : "cpu";
    $("machine").textContent = [
      sys.cpu,
      ...sys.gpus.map((g) => g.name + " · " + g.vramGiB + " GiB"),
      "内存 " + sys.memoryGiB + " GiB",
      "Python " + sys.python,
      "PyTorch " + sys.torch,
      "CUDA " + (sys.cuda_runtime || "不可用"),
    ].join(" ／ ");
    if (sessionStorage.sourceMode === "history") {
      mode = "history";
      await archives();
      eid = sessionStorage.archiveExperiment || "benchmark";
      rid = sessionStorage.archiveRun || "";
      $("archive").value = eid;
    }
    if (mode === "live") liveList();
    await route();
    await loadContext();
  } catch (e) {
    say(e.message, true);
  }
})();
