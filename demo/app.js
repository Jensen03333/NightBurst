(function initNightBurst() {
  "use strict";

  const $ = (selector, parent = document) => parent.querySelector(selector);
  const all = (selector, parent = document) => Array.from(parent.querySelectorAll(selector));
  const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
  const fixed = (value, places) => Number.isFinite(value) ? value.toFixed(places) : "—";
  const frameNumber = frame => `#${String(frame).padStart(2, "0")}`;
  const methods = {
    E0: "单张参考帧", E1: "单帧空间降噪", E2: "直接平均", E3: "全局配准平均",
    E4: "局部配准平均", IV: "仅逆方差加权", E5: "固定阈值融合",
    E6: "噪声归一化融合", E7: "双向一致性融合"
  };
  let defaultTau = 1;
  const requestedScene = new URLSearchParams(location.search).get("scene");
  const state = { method: "E7", tau: defaultTau, count: 8, previousCount: 8, zoom: 1, x: 0, y: 0, frame: 0 };
  const pictures = new Map();
  const shots = [];
  let meta, inspection, replayImage, activeRequest, updateTimer, playTimer;
  let requestVersion = 0, replayVersion = 0, currentPhotoKey = "";
  const query = options => new URLSearchParams(
    meta?.scene_id ? { ...options, scene: meta.scene_id } : options
  ).toString();

  function announce(message, kind) {
    $("#status").textContent = message;
    $("#status").dataset.state = kind;
  }

  function showError(error) {
    $("#error").hidden = false;
    $("#error span").textContent = `${error.message}。请检查本地服务并重试。`;
    announce("读取失败", "error");
  }

  async function readJson(path, signal) {
    const response = await fetch(path, { signal, cache: "no-store" });
    if (!response.ok) throw new Error(`无法读取 ${path.split("?")[0]}（${response.status}）`);
    return response.json();
  }

  function image(options) {
    const path = `/api/image?${query(options)}`;
    if (pictures.has(path)) return pictures.get(path);
    const promise = new Promise((resolve, reject) => {
      const img = new Image();
      img.decoding = "async";
      img.onload = () => {
        if (img.naturalWidth === meta.width && img.naturalHeight === meta.height) {
          resolve(img);
        } else {
          reject(new Error("图像与元数据尺寸不一致"));
        }
      };
      img.onerror = () => reject(new Error(`无法读取 ${options.method} 图像`));
      img.src = path;
    });
    pictures.set(path, promise);
    promise.catch(() => pictures.delete(path));
    // Limit the number of decoded images for large private RAW crops.
    const limit = clamp(Math.floor(80 * 1024 * 1024 / (meta.width * meta.height * 4)), 3, 16);
    if (pictures.size > limit) pictures.delete(pictures.keys().next().value);
    return promise;
  }

  function setRangeProgress(element) {
    const fraction = (Number(element.value) - Number(element.min)) / Math.max(1, Number(element.max) - Number(element.min));
    element.style.setProperty("--fill", `${100 * fraction}%`);
  }

  function selectValue(group, value) {
    for (const button of all("button", $(group))) {
      button.setAttribute("aria-pressed", String(Number(button.dataset.value) === value));
    }
  }

  function syncToolbar() {
    $("#method").value = state.method;
    selectValue("#counts", state.count);
    selectValue("#zoom", state.zoom);
    const activeTau = state.method === "E1" ? defaultTau : state.tau;
    $("#tau").value = activeTau;
    $("#tau").disabled = !["E5", "E6", "E7"].includes(state.method) || state.count === 1;
    $("#tauVal").textContent = activeTau.toFixed(2);
    setRangeProgress($("#tau"));
    $("#single").setAttribute("aria-pressed", String(state.count === 1));
    $("#single").title = state.count === 1 ? "恢复原来的帧数" : "关闭全部辅助帧";
    $("#single").disabled = meta.frames === 1;
    $("#coords").textContent = `X ${state.x} · Y ${state.y}`;
    for (const button of all("[data-point]")) {
      const point = meta.points[button.dataset.point];
      button.disabled = !point;
      button.setAttribute("aria-pressed", String(!!point && point[0] === state.x && point[1] === state.y));
    }
  }

  // Render directly in CSS pixels at the chosen magnification. No mirrored or clamped border.
  function drawCrop(canvas, img) {
    if (!img || !canvas.clientWidth || !canvas.clientHeight) return;
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    const ctx = canvas.getContext("2d");
    const z = state.zoom;
    const left = Math.round(width / 2 - (state.x + 0.5) * z);
    const top = Math.round(height / 2 - (state.y + 0.5) * z);
    ctx.clearRect(0, 0, width, height);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(img, left, top, meta.width * z, meta.height * z);
    canvas.dataset.left = left;
    canvas.dataset.top = top;
    $(".scale", canvas.parentElement).textContent = z === 1 ? "1:1" : `${z}×`;
  }

  function paintCrops() {
    if (!meta) return;
    for (const shot of shots) {
      shot.marker.style.left = `${100 * (state.x + 0.5) / meta.width}%`;
      shot.marker.style.top = `${100 * (state.y + 0.5) / meta.height}%`;
      drawCrop(shot.crop, shot.img);
    }
    drawCrop($("#aligned"), replayImage);
  }

  function showPhotos(images) {
    const labels = [
      ["单张参考帧", "E0", frameNumber(meta.ref)],
      ["普通平均", "E2", `${state.count} 帧 · 无配准`],
      [methods[state.method] || state.method, state.method,
        ["E0", "E1"].includes(state.method) ? "单帧" : `${state.count} 帧`]
    ];
    shots.forEach((shot, i) => {
      const [name, code, detail] = labels[i];
      $("strong", shot.el).textContent = name;
      $(".tag", shot.el).textContent = code;
      $(".caption-info", shot.el).textContent = detail;
      shot.full.setAttribute("aria-label", `${name}全图，点击或使用方向键取样`);
      shot.crop.setAttribute("aria-label", `${name}局部裁剪，点击或使用方向键取样`);
      if (shot.img !== images[i]) {
        shot.img = images[i];
        shot.full.width = meta.width;
        shot.full.height = meta.height;
        shot.full.getContext("2d").drawImage(shot.img, 0, 0);
      }
    });
    paintCrops();
  }

  function pixelFromPointer(event) {
    const surface = event.currentTarget;
    const box = surface.getBoundingClientRect();
    let x = (event.clientX - box.left) * surface.width / box.width;
    let y = (event.clientY - box.top) * surface.height / box.height;
    if (surface.classList.contains("crop")) {
      x = (x - Number(surface.dataset.left)) / state.zoom;
      y = (y - Number(surface.dataset.top)) / state.zoom;
    }
    if (x >= 0 && y >= 0 && x < meta.width && y < meta.height) {
      selectPixel(Math.floor(x), Math.floor(y));
    }
  }

  function movePixel(event) {
    const steps = { ArrowUp: [0, -1], ArrowDown: [0, 1], ArrowLeft: [-1, 0], ArrowRight: [1, 0] };
    const step = steps[event.key];
    if (!step || !meta) return;
    event.preventDefault();
    selectPixel(state.x + step[0], state.y + step[1], 60);
  }

  function selectPixel(x, y, delay = 0) {
    state.x = clamp(Math.round(x), 0, meta.width - 1);
    state.y = clamp(Math.round(y), 0, meta.height - 1);
    update(delay);
  }

  function addPhotos() {
    const template = $("#shot-template");
    for (let i = 0; i < 3; i++) {
      const el = template.content.firstElementChild.cloneNode(true);
      const full = $(".overview", el), crop = $(".crop", el);
      for (const surface of [full, crop]) {
        surface.addEventListener("click", pixelFromPointer);
        surface.addEventListener("keydown", movePixel);
      }
      shots.push({ el, full, crop, marker: $(".marker", el) });
      $("#shots").append(el);
    }
    const resize = new ResizeObserver(paintCrops);
    for (const shot of shots) resize.observe(shot.crop);
    resize.observe($("#aligned"));
  }

  function showWeights() {
    const sample = inspection;
    $("#channel").textContent = sample.channel;
    $("#neff").textContent = fixed(sample.neff, 2);
    const supported = sample.rows.some(row => row.weight > 0);
    const singleExposure = state.count === 1 || ["E0", "E1"].includes(state.method);
    $("#output").textContent = supported ? fixed(sample.output, 5) : "无效";
    $("#pixel-state").textContent = sample.invalid ? "参考无效"
      : singleExposure ? "单帧" : sample.fallback ? "参考回退" : "";
    $("#frame-hint").textContent = state.method === "E1" ? "E1 仅列时间维贡献，空间邻域未展开" : "帧号从 0 起 · 点选任一行回放";
    const body = $("#rows");
    body.replaceChildren();
    for (const row of sample.rows) {
      const tr = body.insertRow();
      tr.dataset.frame = row.frame;
      tr.classList.toggle("skipped", !row.selected || !row.valid);
      const id = tr.insertCell();
      const button = document.createElement("button");
      button.textContent = frameNumber(row.frame);
      button.setAttribute("aria-label", `查看第 ${row.frame} 帧`);
      id.append(button);
      const reason = row.frame === meta.ref ? "参考" : !row.selected ? "未选" : !row.valid ? "无效" : "";
      if (reason) {
        const mark = document.createElement("span");
        mark.className = row.frame === meta.ref ? "ref" : "excluded";
        mark.textContent = reason;
        id.append(mark);
      }
      tr.insertCell().textContent = fixed(row.value, 4);
      tr.insertCell().textContent = Number.isFinite(row.variance) ? row.variance.toExponential(2) : "—";
      tr.insertCell().textContent = row.valid && !sample.invalid ? fixed(row.z, 2) : "—";
      const usesLocal = !["E0", "E1", "E2", "E3"].includes(state.method);
      tr.insertCell().textContent = usesLocal && row.valid ? fixed(row.fb, 2) : "—";
      const wrapper = document.createElement("div");
      wrapper.className = "weight";
      const bar = document.createElement("i");
      const pct = 100 * row.weight;
      bar.style.setProperty("--w", `${clamp(pct, 0, 100)}%`);
      const percentage = document.createElement("span");
      percentage.textContent = pct > 0 && pct < 0.1 ? "<0.1%" : `${fixed(pct, 1)}%`;
      percentage.title = `${fixed(pct, 5)}%`;
      wrapper.append(bar, percentage);
      tr.insertCell().append(wrapper);
      tr.addEventListener("click", () => goToFrame(row.frame));
    }
    highlightFrame();
  }

  const traces = [
    ["single", "单张", "--single"], ["average", "平均", "--average"],
    ["result", "对照", "--result"], ["truth", "真值", "--truth"]
  ];
  const graph = { x0: 34, x1: 386, y0: 10, y1: 174 };
  function plotX(x, profile) {
    const min = profile.x[0], max = profile.x.at(-1);
    return graph.x0 + (x - min) * (graph.x1 - graph.x0) / Math.max(1, max - min);
  }
  const plotY = value => graph.y1 - clamp(value, 0, 255) / 255 * (graph.y1 - graph.y0);

  function drawProfile() {
    const p = inspection.profile;
    const svg = $("#profile");
    $("#tip").hidden = true;
    $("#profile-y").textContent = `Y ${inspection.y}`;
    $("#truth-legend").hidden = !p.truth;
    svg.replaceChildren();
    if (!p.x?.length) return;
    function add(tag, attrs, label) {
      const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
      for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
      if (label !== undefined) el.textContent = label;
      svg.append(el);
    }
    for (const value of [0, 64, 128, 192, 255]) {
      const y = plotY(value);
      add("line", { class: "grid", x1: graph.x0, x2: graph.x1, y1: y, y2: y });
      add("text", { x: 26, y: y + 4, "text-anchor": "end" }, value);
    }
    for (let i = 0; i <= 4; i++) {
      const value = p.x[Math.round(i * (p.x.length - 1) / 4)];
      const x = plotX(value, p);
      add("line", { class: "grid", x1: x, x2: x, y1: graph.y0, y2: graph.y1 });
      add("text", { x, y: 194, "text-anchor": "middle" }, value);
    }
    for (const [key, , color] of traces) {
      if (!p[key]) continue;
      const d = p.x.map((x, i) => `${i ? "L" : "M"}${plotX(x, p).toFixed(2)},${plotY(p[key][i]).toFixed(2)}`).join(" ");
      add("path", { d, class: "trace", stroke: `var(${color})`, "stroke-dasharray": key === "truth" ? "5 4" : "none" });
    }
    const x = plotX(inspection.x, p);
    add("line", { class: "cursor", x1: x, x2: x, y1: graph.y0, y2: graph.y1 });
    const index = p.x.indexOf(inspection.x);
    if (index >= 0) add("circle", { cx: x, cy: plotY(p.result[index]), r: 3, fill: "var(--result)", stroke: "#151a1d" });
  }

  function profileHover(event) {
    if (!inspection?.profile.x.length) return;
    const p = inspection.profile, tip = $("#tip");
    const box = $("#profile").getBoundingClientRect();
    const x = (event.clientX - box.left) * 400 / box.width;
    let index = 0;
    for (let i = 1; i < p.x.length; i++) {
      if (Math.abs(plotX(p.x[i], p) - x) < Math.abs(plotX(p.x[index], p) - x)) index = i;
    }
    const values = traces.filter(([key]) => p[key]).map(([key, title]) => `${title}  ${fixed(p[key][index], 1)}`);
    tip.textContent = [`X ${p.x[index]}`, ...values].join("\n");
    tip.hidden = false;
    tip.style.left = x > 200 ? "5%" : "auto";
    tip.style.right = x > 200 ? "auto" : "5%";
  }

  function highlightFrame() {
    const row = inspection?.rows.find(r => r.frame === state.frame);
    for (const tr of all("#rows tr")) tr.classList.toggle("current", Number(tr.dataset.frame) === state.frame);
    $("#frame-label").textContent = `${frameNumber(state.frame)}${state.frame === meta.ref ? " · 参考" : ""}`;
    $("#frame-weight").textContent = row ? `权重 ${fixed(100 * row.weight, 1)}%` : "";
    $("#playback-note").textContent = row && !row.selected ? "未参与当前融合"
      : row && !row.valid ? "该采样无效" : "局部配准 · 同坐标";
    $("#seek").value = state.frame;
    setRangeProgress($("#seek"));
  }

  async function goToFrame(frame, auto = false) {
    if (!meta) return;
    if (!auto) stopPlay();
    const version = ++replayVersion;
    frame = (frame + meta.frames) % meta.frames;
    try {
      const img = await image({ method: "aligned", frame });
      if (version !== replayVersion) return;
      state.frame = frame;
      replayImage = img;
      drawCrop($("#aligned"), img);
      highlightFrame();
      if (auto && playTimer != null) {
        playTimer = setTimeout(() => goToFrame(state.frame + 1, true), 500);
      }
    } catch (error) {
      if (version !== replayVersion) return;
      stopPlay();
      showError(error);
    }
  }

  function stopPlay() {
    clearTimeout(playTimer);
    playTimer = null;
    replayVersion++;
    $("#play use").setAttribute("href", "#play-icon");
    $("#play").setAttribute("aria-label", "播放连拍");
  }

  function togglePlay() {
    if (playTimer != null) return stopPlay();
    $("#play use").setAttribute("href", "#pause-icon");
    $("#play").setAttribute("aria-label", "暂停连拍");
    playTimer = setTimeout(() => goToFrame(state.frame + 1, true), 0);
  }

  function update(delay = 0) {
    const version = ++requestVersion;
    clearTimeout(updateTimer);
    activeRequest?.abort();
    syncToolbar();
    paintCrops();
    $("#error").hidden = true;
    announce("计算中", "busy");
    $("#workbench").setAttribute("aria-busy", "true");
    updateTimer = setTimeout(async () => {
      const params = { method: state.method, count: state.count, tau: state.method === "E1" ? defaultTau : state.tau };
      const key = query(params);
      const request = activeRequest = new AbortController();
      try {
        const [sample, images] = await Promise.all([
          readJson(`/api/pixel?${query({ ...params, x: state.x, y: state.y })}`, request.signal),
          key === currentPhotoKey ? null : Promise.all([
            image({ method: "E0", count: 1, tau: defaultTau }),
            image({ method: "E2", count: state.count, tau: defaultTau }),
            image(params)
          ])
        ]);
        if (version !== requestVersion) return;
        if (images) {
          showPhotos(images);
          currentPhotoKey = key;
        }
        inspection = sample;
        showWeights();
        drawProfile();
        announce("本地就绪", "ready");
      } catch (error) {
        if (version === requestVersion && !request.signal.aborted) showError(error);
      } finally {
        if (version === requestVersion) $("#workbench").setAttribute("aria-busy", "false");
      }
    }, delay);
  }

  function changeCount(value) {
    if (value > 1) state.previousCount = value;
    state.count = value;
    update();
  }

  function reset() {
    state.method = meta.methods.includes("E7") ? "E7" : meta.methods.at(-1);
    state.count = state.previousCount = Number($("#counts").lastElementChild.dataset.value);
    state.tau = defaultTau;
    state.zoom = 1;
    const point = meta.points.detail || meta.points.motion || meta.points.wall || [meta.width / 2, meta.height / 2];
    selectPixel(point[0], point[1]);
    goToFrame(meta.ref);
  }

  function bindControls() {
    $("#method").addEventListener("change", e => {
      state.method = e.target.value;
      update();
    });
    $("#tau").addEventListener("input", e => {
      state.tau = Number(e.target.value);
      update(140);
    });
    $("#single").addEventListener("click", () => changeCount(state.count === 1 ? state.previousCount : 1));
    $("#reset").addEventListener("click", reset);
    for (const button of all("[data-point]")) {
      button.addEventListener("click", () => selectPixel(...meta.points[button.dataset.point]));
    }
    for (const button of all("#zoom button")) {
      button.addEventListener("click", () => {
        state.zoom = Number(button.dataset.value);
        selectValue("#zoom", state.zoom);
        paintCrops();
      });
    }
    $("#profile").addEventListener("pointermove", profileHover);
    $("#profile").addEventListener("pointerleave", () => $("#tip").hidden = true);
    $("#play").addEventListener("click", togglePlay);
    $("#prev").addEventListener("click", () => goToFrame(state.frame - 1));
    $("#next").addEventListener("click", () => goToFrame(state.frame + 1));
    $("#seek").addEventListener("input", e => goToFrame(Number(e.target.value)));
    document.addEventListener("visibilitychange", () => { if (document.hidden) stopPlay(); });
    $("#retry").addEventListener("click", () => {
      if (!meta) return connect();
      update();
      goToFrame(state.frame);
    });
  }

  function configureScenes() {
    if (!meta.scenes?.length) return;
    document.body.classList.add("real-burst");
    document.title = `NightBurst · ${meta.scene}`;
    defaultTau = meta.tau ?? defaultTau;
    $("#scene").hidden = true;
    $("#source").textContent = `Google HDR+ · 显示 ×${meta.display_gain}`;
    $("#scene-control").hidden = false;
    $("#real-link").hidden = $("#phase-link").hidden = $("#credit").hidden = false;
    $("#burst-id").textContent = meta.scene_id;
    const menu = $("#scene-list");
    menu.replaceChildren();
    meta.scenes.forEach(({ id, title }, i) => {
      const label = `${String(i + 1).padStart(2, "0")}　${title}`;
      menu.add(new Option(label, id));
    });
    menu.value = meta.scene_id;
    menu.title = [meta.category, meta.scene_id].filter(Boolean).join(" · ");
    // Navigate as one document so a late image, pixel or playback response
    // from the previous scene cannot be painted over the next scene.
    menu.onchange = () => {
      if (menu.value === meta.scene_id) return;
      stopPlay();
      menu.disabled = true;
      announce("切换场景", "busy");
      location.assign("/?" + new URLSearchParams({ scene: menu.value }));
    };
    window.addEventListener("pageshow", () => {
      menu.disabled = false;
      menu.value = meta.scene_id;
      if (inspection) announce("本地就绪", "ready");
    });
    const presets = [["detail", "细节"], ["shadow", "对照区"],
                     meta.probe_name ? ["posthoc", meta.probe_name] : ["center", "中心"]];
    all("[data-point]").forEach((button, i) => {
      [button.dataset.point, button.textContent] = presets[i];
    });
  }

  async function connect() {
    try {
      announce("正在连接", "busy");
      const suffix = requestedScene ? "?" + new URLSearchParams({ scene: requestedScene }) : "";
      meta = await readJson("/api/meta" + suffix);
      $("#scene").textContent = meta.scene;
      $("#source").textContent = meta.source === "synthetic" ? "合成连拍" : "本地 DNG";
      configureScenes();
      $("#size").textContent = `${meta.width} × ${meta.height} · ${meta.frames} 帧`;
      $("#reference").textContent = `参考 ${frameNumber(meta.ref)}`;
      $("#seek").max = meta.frames - 1;
      $("#shots").style.setProperty("--aspect", `${meta.width} / ${meta.height}`);
      $("#method").replaceChildren();
      $("#counts").replaceChildren();
      for (const code of meta.methods) {
        $("#method").add(new Option(`${code}　${methods[code] || code}`, code));
      }
      const counts = [1, 2, 4, 8].filter(n => n <= meta.frames);
      if (!counts.includes(meta.frames)) counts.push(meta.frames);
      for (const value of counts) {
        const button = document.createElement("button");
        button.dataset.value = value;
        button.textContent = value;
        button.addEventListener("click", () => changeCount(value));
        $("#counts").append(button);
      }
      $("#workbench").disabled = false;
      reset();
    } catch (error) {
      $("#workbench").disabled = true;
      meta = null;
      showError(error);
    }
  }

  addPhotos();
  bindControls();
  connect();
})();
