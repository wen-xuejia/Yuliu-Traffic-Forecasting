"use strict";

// Mounted only on the training route. The run snapshot is the source of every observation.
const TrainingMonitor = (() => {
  const time = (stamp) => (stamp ? new Date(stamp).toLocaleTimeString("zh-CN", { hour12: false }) : "");
  const paths = {
    wave: "M2 13h4l3-8 4 15 3-10 2 3h4",
    chart: "M3 17l5-5 4 2 7-9m-5 0h5v5",
    chip: "M7 7h10v10H7z M10 3v3m4-3v3m-4 12v3m4-3v3M3 10h3m-3 4h3m12-4h3m-3 4h3",
    tune: "M3 7h6m4 0h8M3 17h10m4 0h4 M9 4v6m5 4v6",
    list: "M4 6h2m3 0h12M4 12h2m3 0h12M4 18h2m3 0h12",
    play: "M7 4l12 8-12 8z",
    route: "M5 6h14v12H5 M5 4v4m14 8v4",
    check: "m5 12 4 4 10-10",
  };
  function icon(key) {
    return '<svg aria-hidden="true" viewBox="0 0 24 24" class="tm-icon"><path d="' + paths[key] + '"/></svg>';
  }
  const label = (id, html) => {
    const el = $(id);
    if (el._value !== html) {
      el.innerHTML = html;
      el._value = html;
    }
  };
  const textValue = (id, v) => {
    const el = $(id);
    if (el.textContent !== String(v)) {
      el.textContent = v;
      if (
        ["loss-value", "mae-value", "tm-status"].includes(id) &&
        !matchMedia("(prefers-reduced-motion: reduce)").matches
      ) {
        el.animate([{ opacity: 0.6 }, { opacity: 1 }], { duration: 170 });
      }
    }
  };
  const num = (n, d = 4) => (Number.isFinite(n) ? n.toFixed(d) : "—");
  const stepNames = ["准备环境", "加载数据", "前向传播", "反向传播", "参数更新", "验证", "保存权重", "训练完成"];
  const seen = ["environment_ready", "data_ready", "forward_done", "backward_done", "update_done"];
  let key = "",
    lastRun = "",
    sending = false,
    requestError = "";
  const charts = new Map();

  function chartCard(id, title, metric) {
    return `<section class="tm-chart tm-card" data-chart="${id}">
      <header class="tm-cardhead"><div class="tm-chart-title"><span class="tm-metric-name">${metric}</span><h2>${title}</h2></div><div class="tm-chart-controls"><span class="tm-series-key">实测</span>${id === "loss" ? '<button id="tm-smooth" aria-pressed="false" type="button" hidden>8 批均线</button>' : ""}</div></header>
      <div class="tm-reading"><strong id="${id}-value">—</strong><span id="${id}-secondary"></span></div>
      <div id="${id}-chart" class="tm-chartbox" tabindex="0" role="group" aria-label="${title}，方向键查看数据点"></div>
      <div class="tm-chartfoot" id="${id}-foot"></div></section>`;
  }
  function trainingError(raw) {
    const denied = /permission denied|access is denied|拒绝访问|权限不足/i.test(raw);
    const missing = /no such file|cannot find the file|找不到指定的文件/i.test(raw);
    const summary = denied ? "文件访问权限不足，请检查训练文件的读取权限。" :
      missing ? "未找到训练所需的文件，请检查数据目录。" : "训练任务未能完成，请查看技术错误详情。";
    const detail = redactLocalPaths(raw);
    return '<div class="tm-failure"><strong role="alert">' + summary + '</strong>' +
      '<details><summary>技术错误详情</summary><pre>' + esc(detail) + '</pre>' +
      '<button type="button" class="tm-copy-error">复制脱敏错误详情</button>' +
      '<span role="status" class="tm-copy-status"></span></details></div>';
  }
  function formCard() {
    if (mode === "history")
      return `<section class="tm-config tm-card"><header class="tm-cardhead"><h2>${icon("tune")}当前 Run 配置</h2><span class="tm-pill">归档</span></header><dl id="tm-arch-config"></dl></section>`;
    return `<form class="tm-config tm-card" id="tm-config"><header class="tm-cardhead"><h2>${icon("tune")}下一次训练配置</h2><span class="tm-unit">PeMS08</span></header>
       <p class="tm-config-note" id="tm-note">以下参数仅用于下一次新训练，不代表当前 Run 的实验参数。</p>
       <div class="tm-fields">${field("预测模型", "model", Object.entries(names).slice(0, 8), form.model)}
       ${field(
         "训练设备",
         "device",
         (sys.devices || ["cpu"]).map((d) => [d, d === "cuda" ? "GPU · CUDA" : "CPU"]),
         form.device,
       )}
       <label>训练轮数<input required id="epochs" type="number" min="1" max="50" step="1" value="${form.epochs}"></label></div>
       <div class="tm-actions"><span id="tm-runtime"></span><button id="train" type="submit"></button></div></form>`;
  }
  function mount(panel) {
    charts.clear();
    lastRun = "";
    requestError = "";
    panel.innerHTML = `<div class="tm-workbench">
      <div class="tm-top"><section class="tm-hero"><div class="tm-herohead"><span class="tm-hero-label">${icon("wave")}当前训练任务</span><span id="tm-run"></span><span id="tm-status"></span></div>
       <div class="tm-heromain"><div><h2 id="tm-model"></h2><p id="tm-hardware"></p></div><div class="tm-progress-reading"><span>样本进度</span><strong id="tm-percent"></strong></div></div>
       <div class="tm-track" role="progressbar" aria-label="已处理训练样本百分比" aria-valuemin="0" aria-valuemax="100"><i></i></div>
       <div class="tm-herobottom"><span id="tm-epoch"></span><span id="tm-shortcuts"></span></div></section>${formCard()}</div>
      <div id="tm-alert" role="status"></div>
      <div class="tm-charts">${chartCard("loss", "训练损失", "Training Loss")}${chartCard("mae", "验证误差", "Validation MAE")}</div>
      <section class="tm-card tm-process"><header class="tm-cardhead"><h2>${icon("route")}训练流程</h2><span class="tm-unit" id="tm-stage-note"></span></header><ol id="tm-stages"></ol></section>
      <div class="tm-bottom"><section class="tm-card"><header class="tm-cardhead"><h2>${icon("chip")}优化器与设备证据</h2><span class="tm-unit">AdamW</span></header><div id="tm-proof"></div>
       <details id="tm-details"><summary>查看技术详情</summary><pre id="tm-json"></pre></details></section>
       <section class="tm-card"><header class="tm-cardhead"><h2>${icon("list")}训练日志</h2><span class="tm-unit" id="tm-log-count"></span></header><div id="tm-log"></div></section></div></div>`;
    $("tm-shortcuts").onclick = (e) => {
      if (!e.target.closest("#tm-evidence-link")) return;
      $("tm-details").open = true;
      $("tm-details").querySelector("summary").focus({preventScroll:true});
      $("tm-details").scrollIntoView({block:"center"});
    };
    if (mode === "live") {
      for (const k of ["model", "device", "epochs"]) {
        $(k).addEventListener("input", () => {
          form[k] = k === "epochs" ? Number($(k).value) : $(k).value;
          update();
        });
      }
      $("tm-config").onsubmit = async (e) => {
        e.preventDefault();
        if (!snap || pending || sending || active()) return;
        const context = key;
        sending = true;
        requestError = "";
        say("");
        update();
        try {
          await submit("train");
          if (context === key && $("message").classList.contains("error")) {
            requestError = $("message").textContent;
            say(""); // The training alert presents this error, including its full diagnostic.
          }
        } finally {
          sending = false;
          if (page === "training" && $("tm-config")) update();
        }
      };
    }
    $("tm-alert").addEventListener("click", async (event) => {
      const button = event.target.closest(".tm-copy-error");
      if (!button) return;
      const status = button.nextElementSibling;
      try {
        await navigator.clipboard.writeText(button.parentElement.querySelector("pre").textContent);
        status.textContent = "已复制";
      } catch {
        status.textContent = "未能访问剪贴板，可选中上方脱敏文本复制。";
      }
    });
    for (const id of ["loss", "mae"]) bindChart(id);
    $("tm-smooth").onclick = () => {
      const el = $("tm-smooth");
      el.setAttribute("aria-pressed", el.getAttribute("aria-pressed") !== "true");
      update();
    };
  }

  function bindChart(id) {
    const el = $(id + "-chart");
    const c = { el, pts: [], index: null, signature: "", run: null };
    charts.set(id, c);
    el.onpointermove = (e) => {
      if (!c.pts.length) return;
      const box = c.svg.getBoundingClientRect();
      const val =
        c.xmin +
        ((((e.clientX - box.left) / box.width) * c.width - c.left) / (c.right - c.left)) * (c.xmax - c.xmin);
      let lo = 0,
        hi = c.pts.length - 1;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (c.pts[mid].x < val) lo = mid + 1;
        else hi = mid;
      }
      c.index = lo > 0 && Math.abs(c.pts[lo - 1].x - val) < Math.abs(c.pts[lo].x - val) ? lo - 1 : lo;
      showPoint(c);
    };
    el.onpointerleave = el.onblur = () => {
      c.index = null;
      showPoint(c);
    };
    el.onfocus = () => {
      if (c.pts.length) {
        c.index = c.pts.length - 1;
        showPoint(c);
      }
    };
    el.onkeydown = (e) => {
      if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key) || !c.pts.length) return;
      e.preventDefault();
      c.index =
        e.key === "Home"
          ? 0
          : e.key === "End"
            ? c.pts.length - 1
            : Math.max(0, Math.min(c.pts.length - 1, (c.index ?? 0) + (e.key === "ArrowRight" ? 1 : -1)));
      showPoint(c);
    };
  }
  function showPoint(c) {
    const tag = c.el.querySelector(".tm-tooltip"),
      mark = c.el.querySelector(".tm-cross");
    if (!tag || !mark) return;
    const p = c.pts[c.index];
    tag.hidden = !p;
    mark.style.visibility = p ? "visible" : "hidden";
    if (!p) return;
    const xx = c.x(p.x),
      yy = c.y(p.y);
    mark.querySelector("line").setAttribute("x1", xx);
    mark.querySelector("line").setAttribute("x2", xx);
    const dot = mark.querySelector("circle");
    dot.setAttribute("cx", xx);
    dot.setAttribute("cy", yy);
    tag.textContent = c.axis + " " + p.x + " · " + c.metric + " " + num(p.y, c.decimals);
    tag.style.left = Math.min(73, Math.max(4, (xx / c.width) * 100 - 10)) + "%";
  }
  function draw(id, pts, axis, run, waiting) {
    const c = charts.get(id);
    const width = Math.max(280, Math.round(c.el.clientWidth || 450));
    const smooth =
      id === "loss" && !$("tm-smooth").hidden && $("tm-smooth").getAttribute("aria-pressed") === "true";
    const sig = [run, pts.length, pts.at(-1)?.y, width, waiting, smooth].join("/");
    if (c.signature === sig) return;
    const previous = c.run === run ? c.pts.length : 0;
    c.signature = sig;
    c.run = run;
    c.pts = pts;
    c.axis = axis;
    c.metric = id === "loss" ? "Loss" : "MAE";
    c.decimals = id === "loss" ? 4 : 3;
    if (!pts.length) {
      c.index = null;
      c.el.innerHTML =
        '<div class="tm-empty-plot">' +
        icon(id === "loss" ? "wave" : "chart") +
        "<span>" +
        waiting +
        "</span></div>";
      return;
    }
    const H = 134,
      left = 48,
      right = width - 17,
      top = 12,
      bottom = 106;
    const xmin = pts[0].x,
      xmax = Math.max(xmin + 1, pts.at(-1).x);
    const peak = Math.max(...pts.map((p) => p.y)),
      unit = Math.pow(10, Math.floor(Math.log10(peak || 1)) - 1);
    const ymax = Math.ceil(((peak || 1) * 1.06) / unit) * unit;
    const x = (v) => left + ((v - xmin) / (xmax - xmin)) * (right - left),
      y = (v) => bottom - (v / ymax) * (bottom - top);
    Object.assign(c, { width, left, right, xmin, xmax, x, y });
    // Keep the existing path visible; animate only the newly arrived segment.
    const path = (points) =>
      points.map((p, i) => (i ? "L" : "M") + x(p.x).toFixed(2) + " " + y(p.y).toFixed(2)).join(" ");
    const extend = previous > 0 && previous < pts.length,
      body = extend ? pts.slice(0, previous) : pts;
    const last = pts.at(-1),
      all = path(pts);
    const grid = [0, 0.5, 1]
      .map(
        (t) =>
          `<line class="tm-grid" x1="${left}" x2="${right}" y1="${y(ymax * t)}" y2="${y(ymax * t)}"/><text x="${left - 8}" y="${y(ymax * t) + 4}" text-anchor="end">${Number((t * ymax).toPrecision(3))}</text>`,
      )
      .join("");
    const ticks = [...new Set([xmin, Math.round((xmin + last.x) / 2), last.x])]
      .map((v) => `<text x="${x(v)}" y="127" text-anchor="middle">${v}</text>`)
      .join("");
    let trend = "",
      markBest = "";
    if (smooth) {
      let sum = 0;
      const means = pts.map((p, i) => {
        sum += p.y;
        if (i >= 8) sum -= pts[i - 8].y;
        return { x: p.x, y: sum / Math.min(i + 1, 8) };
      });
      trend = '<path class="tm-trend" d="' + path(means) + '"/>';
    }
    if (id === "mae" && pts.length > 1) {
      const best = pts.reduce((a, b) => (a.y <= b.y ? a : b));
      const anchor = x(best.x) > width * 0.72 ? "end" : "start",
        bx = x(best.x) + (anchor === "end" ? -8 : 8);
      markBest = `<circle class="tm-best-ring" cx="${x(best.x)}" cy="${y(best.y)}" r="5.5"/><text class="tm-best" x="${bx}" y="${Math.min(bottom - 2, y(best.y) + 19)}" text-anchor="${anchor}">最佳 E${best.x}</text>`;
    }
    c.el.innerHTML = `<svg class="tm-svg ${smooth ? "with-trend" : ""}" role="img" aria-label="${c.metric}，${pts.length} 个实测点" viewBox="0 0 ${width} ${H}">${grid}${ticks}
       <path class="tm-area" d="${all} L${x(last.x)} ${bottom} L${left} ${bottom} Z"/>
       <path class="tm-line" d="${path(body)}"/>${extend ? '<path class="tm-line tm-extension" pathLength="1" d="' + path(pts.slice(previous - 1)) + '"/>' : ""}
       ${id === "mae" && pts.length <= 50 ? pts.map((p) => `<circle class="tm-sample" cx="${x(p.x)}" cy="${y(p.y)}" r="2.8"/>`).join("") : ""}
       ${trend}${markBest}<circle class="tm-endpoint" cx="${x(last.x)}" cy="${y(last.y)}" r="3.8"/>
       <g class="tm-cross" visibility="hidden"><line y1="${top}" y2="${bottom}"/><circle r="4"/></g></svg><output class="tm-tooltip" hidden></output>`;
    c.svg = c.el.querySelector("svg");
    showPoint(c);
  }
  function rows(pairs) {
    return pairs.map(([k, v]) => "<div><dt>" + k + "</dt><dd>" + esc(v) + "</dd></div>").join("");
  }
  function update() {
    const selected = current(),
      r = sending && pending ? null : selected;
    const batches = r?.batches || [],
      history = r?.history || [],
      last = batches.at(-1),
      ev = r?.device_evidence;
    const trace = r?.training_trace || [],
      stage = trace.at(-1)?.step,
      trained = Boolean(r?.weights || r?.status === "evaluated");
    const failure = r?.status === "failed" && !r.weights,
      started = !!r;
    if (lastRun !== r?.id) {
      $("tm-details").open = false;
      lastRun = r?.id;
    }
    const init = sending && pending,
      loading = !!eid && !snap,
      baseline = r && eid === "benchmark" && !history.length;
    const state = init
      ? "正在创建 Run"
      : failure
        ? "训练失败"
        : baseline
          ? "历史基线"
          : trained
            ? "训练完成"
            : r?.status === "saving"
              ? "保存权重中"
              : r && stage === "validating"
                ? "正在验证"
                : r && (last || stage === "optimizing" || seen.slice(2).includes(stage))
                  ? "训练中"
                  : r
                    ? "正在初始化"
                    : loading
                      ? "正在加载实验"
                      : snap
                        ? "等待训练"
                        : "等待数据集";
    const stateEl = $("tm-status");
    stateEl.dataset.kind = failure ? "error" : trained ? "success" : init || started ? "busy" : "idle";
    textValue("tm-status", state);
    textValue("tm-model", names[r?.model || form.model] || "模型训练");
    const device = r?.device || form.device;
    const hw =
      ev?.hardware || (device === "cuda" ? sys.gpus?.[0]?.name || "CUDA" : device === "cpu" ? "CPU" : device);
    textValue(
      "tm-hardware",
      (mode === "history" ? "历史实验" : "现场实验") +
        "  /  " +
        (hw || "等待设备") +
        "  /  " +
        (r?.epochs ?? form.epochs) +
        " 轮",
    );
    const pct = last
      ? (100 * (last.epoch - 1 + last.done / last.total)) / r.epochs
      : trained && !baseline
        ? 100
        : 0;
    textValue("tm-percent", baseline ? "—" : Math.floor(pct) + "%");
    const track = document.querySelector(".tm-track");
    track.setAttribute("aria-valuenow", Math.floor(pct));
    track.firstElementChild.style.width = pct + "%";
    textValue(
      "tm-epoch",
      baseline
        ? "无训练轮次"
        : last
          ? `Epoch ${last.epoch} / ${r.epochs} · 本轮样本 ${last.done.toLocaleString()} / ${last.total.toLocaleString()}`
          : history.length
            ? "已记录 " + history.length + " 轮验证"
            : "样本进度",
    );
    label("tm-run", r ? '<span title="' + esc(r.id) + '">Run · ' + esc(r.id) + "</span>" : "尚未分配 Run ID");
    if (mode === "live") {
      const blocked = active() || init || !snap;
      for (const id of ["model", "device", "epochs", "train"]) $(id).disabled = blocked;
      label("train", icon("play") + (init ? "正在启动" : active() ? "任务运行中" : "开始训练"));
      $("train").classList.toggle("tm-loading", init);
      textValue("tm-runtime", "PyTorch " + (sys.torch || "…"));
      textValue("tm-note", form.epochs === 1
        ? "下次仅训练 1 轮，适合流程演示。比较成绩时请选择相同训练轮数。"
        : "以下参数仅用于下一次新训练，不代表当前 Run 的实验参数。");
    } else
      label(
        "tm-arch-config",
        rows([
          ["模型", names[r?.model] || "—"],
          ["记录轮数", r?.epochs ?? "—"],
          ["训练设备", r?.device || "—"],
        ]),
      );
    label(
      "tm-alert",
      requestError || failure
        ? trainingError(requestError || r.error || "训练任务失败")
        : !eid && mode === "live"
          ? '<a href="#data">选择 PeMS08 数据文件夹 →</a>'
          : "",
    );
    const exact = r?.batch_losses;
    const loss = exact
      ? exact.map((y, i) => ({ x: i + 1, y }))
      : last
        ? batches.map((b) => ({
            x: (b.epoch - 1) * Math.ceil(b.total / r.params.batch) + Math.ceil(b.done / r.params.batch),
            y: b.loss,
          }))
        : history.map((h) => ({ x: h.epoch, y: h.train_loss }));
    const axis = exact || last ? "Batch" : "Epoch",
      v = loss.at(-1)?.y,
      mae = history.map((h) => ({ x: h.epoch, y: h.val_mae })),
      m = mae.at(-1);
    textValue("loss-value", num(v));
    textValue(
      "loss-secondary",
      exact ? "当前 Batch Loss" : last ? "回调区间平均 Loss" : history.length ? "逐轮训练均值" : "当前 Loss",
    );
    textValue("mae-value", num(m?.y, 3));
    textValue("mae-secondary", "辆 / 5 分钟");
    $("tm-smooth").hidden = !exact?.length;
    draw("loss", loss, axis, r?.id, loading ? "正在读取训练记录" : "等待训练损失");
    draw("mae", mae, "Epoch", r?.id, stage === "validating" ? "正在计算本轮验证误差" : "等待验证数据");
    const avg = exact?.length ? exact.slice(-8).reduce((a, b) => a + b, 0) / Math.min(8, exact.length) : null;
    label(
      "loss-foot",
      "<span>" +
        (loss.length ? axis + " " + loss.at(-1).x : "Batch") +
        "</span><b>" +
        (avg !== null
          ? "最近 " + Math.min(8, exact.length) + " 批均值 " + num(avg)
          : last
            ? "历史回调均值 " + num(last.loss)
            : history.length
              ? "按 Epoch 归档"
              : "标准化 Smooth L1") +
        "</b>",
    );
    const best = mae.length ? mae.reduce((a, b) => (a.y <= b.y ? a : b)) : null;
    label(
      "mae-foot",
      "<span>" +
        (m ? "Epoch " + m.x : "Epoch") +
        (mae.length > 1 ? " · 较上轮 " + (m.y >= mae.at(-2).y ? "+" : "") + (m.y - mae.at(-2).y).toFixed(3) : "") +
        "</span><b>" +
        (best ? "最佳 " + num(best.y, 3) + " · E" + best.x : "完整输入验证集") +
        "</b>",
    );
    const known = seen
      .map((k) => trace.some((t) => t.step === k))
      .concat([history.length > 0, !!r?.weights, trained && !baseline]);
    const activeStage = init
      ? 0
      : r?.status === "saving"
        ? 6
        : stage === "environment_ready"
          ? 1
          : stage === "optimizing"
            ? 2
            : stage === "forward_done"
              ? 3
              : stage === "backward_done"
                ? 4
                : stage === "validating"
                  ? 5
                  : -1;
    const stamps = seen
      .map((k) => trace.find((t) => t.step === k)?.at)
      .concat([trace.find((t) => t.step === "validated")?.at, r?.trained_at, r?.trained_at]);
    label(
      "tm-stages",
      stepNames
        .map(
          (n, i) =>
            `<li title="${n} · ${known[i] ? "已确认 " + time(stamps[i]) : i === activeStage && !failure && !trained ? "进行中" : "尚无完成记录"}" class="${known[i] ? "done" : !failure && !trained && i === activeStage ? "current" : ""}"><i>${known[i] ? icon("check") : i + 1}</i><span>${n}</span><small>${known[i] ? time(stamps[i]) : i === activeStage && !failure && !trained ? "进行中" : ""}</small></li>`,
        )
        .join(""),
    );
    textValue(
      "tm-stage-note",
      failure ? "训练中断，仅显示已确认步骤" :
        baseline ? "归档中可核实的步骤" :
        trained ? "按首次完成记录" :
        started ? "历史训练时点快照" : "等待 Run",
    );
    label(
      "tm-proof",
      ev
        ? '<dl class="tm-proofgrid">' +
            rows([
              ["实际设备", ev.hardware + " · " + ev.inputs],
              [
                "可训练参数",
                ev.trainable_parameters != null
                  ? ev.trainable_parameters.toLocaleString() + " 个"
                  : ev.trainable_tensors + " 个张量",
              ],
              ["输出层最大更新", ev.update_max.toExponential(3)],
            ]) +
            "</dl>"
        : '<p class="tm-quiet">' + (trained ? "此归档未保存首步设备证据" : "首个 AdamW 更新完成后显示") + "</p>",
    );
    $("tm-details").hidden = !ev;
    label("tm-shortcuts",
      (ev ? '<button type="button" id="tm-evidence-link">设备证据 ↓</button>' : "") +
      (r?.weights && eid !== "benchmark"
        ? '<a download="' + esc(r.weights) + '" href="' + esc(artifact(r, r.weights)) + '">下载权重</a>' : ""));
    if (ev) textValue("tm-json", JSON.stringify(ev, null, 2));
    textValue("tm-log-count", history.length + " 轮验证");
    const events = (r?.events || [])
      .filter((e) => ["training", "saving", "trained", "failed"].includes(e.status))
      .map((e) => ({ at: e.at, line: phases[e.status] || e.status }));
    for (const h of history) {
      const t = trace.find((t) => t.step === "validated" && t.epoch === h.epoch);
      events.push({
        at: t?.at || "",
        line: `Epoch ${h.epoch} · Loss ${num(h.train_loss)} · 验证 MAE ${num(h.val_mae, 3)}`,
      });
    }
    events.sort((a, b) => b.at.localeCompare(a.at));
    const saved = r?.weights
      ? '<a class="tm-saved" href="#models">' + icon("check") + "权重已保存 · " + esc(r.weights) + "</a>"
      : "";
    label(
      "tm-log",
      saved +
        (events.length
          ? "<ul>" +
            events.map((e) => `<li class="${e.line.startsWith("Epoch ") ? "tm-validation-entry" : "tm-event-entry"}"><time>${time(e.at)}</time><span>${esc(e.line)}</span></li>`).join("") +
            "</ul>"
          : '<p class="tm-quiet">暂无训练日志</p>'),
    );
    document.querySelector(".tm-workbench").classList.toggle("is-loading", init || loading);
  }
  const resize = new ResizeObserver(() => {
    if (page === "training" && $("tm-model")) update();
  });
  function render(panel) {
    const context = mode + "/" + eid;
    if (context !== key || !panel.querySelector(".tm-workbench")) {
      resize.disconnect();
      key = context;
      mount(panel);
      resize.observe($("loss-chart"));
      resize.observe($("mae-chart"));
    }
    update();
  }
  return { render };
})();
