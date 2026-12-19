const text = (id, value) => { document.getElementById(id).textContent = value; };
const tr = (en, ko) => document.documentElement.lang === "ko" ? ko : en;
const seconds = value => value == null ? "—" : value.toFixed(2) + tr(" s", "초");
const labels = {
    intro: ["One real Coreutils-12 request at a time. Follow the blinded input, watch the visible response arrive, then see how that decision enters the ranking.",
        "Coreutils-12 실험에서 모델에 실제로 보낸 요청을 살펴봅니다. 익명 ID로 제시한 입력을 읽고, 모델의 응답이 테스트 실행 순서나 mutant 순위에 어떻게 반영되는지 확인해 보세요."],
    request: ["Input summary", "입력 요약"],
    fullInput: ["Read the full blinded input", "익명 처리한 입력 전문 보기"],
    provenance: ["Trace provenance", "기록 출처"],
    checksum: ["Verified input checksum (SHA-256)", "검증한 입력 체크섬(SHA-256)"],
    response: ["Model response", "모델 응답"],
    speed: ["1× recorded speed", "기록 속도 · 1배속"],
    visible: ["Visible model output", "화면에 표시된 모델 출력"],
    progress: ["Response playback", "응답 재생 진행률"],
    final: ["Show final output", "최종 출력 보기"],
    firstText: ["First visible text", "첫 텍스트 수신까지"],
    duration: ["Measured duration", "전체 응답 시간"],
    elapsed: ["Elapsed time", "경과 시간"],
    tokens: ["Output tokens", "출력 토큰 수"],
    archived: ["Compare with the original study response", "원래 실험의 응답과 비교"],
    modes: ["Response source", "응답 출처"],
    live: ["Live inference", "라이브 추론"],
    replay: ["Recorded replay", "기록 재생"],
    transcript: ["Response JSON", "응답 JSON"],
};
const states = {
    ready: ["Ready", "재생 준비"],
    waiting: ["Waiting", "첫 응답 대기 중"],
    receiving: ["Receiving text", "응답 수신 중"],
    paused: ["Paused", "일시 정지"],
    complete: ["Complete", "재생 완료"],
    liveReady: ["Ready to run", "실행 준비"],
    connecting: ["Connecting", "연결 중"],
    loading: ["Loading model", "모델 로딩 중"],
    generating: ["Generating", "응답 생성 중"],
    liveComplete: ["Run complete", "실행 완료"],
    cancelled: ["Run cancelled", "실행 취소"],
    failed: ["Run failed", "실행 실패"],
};
const providerNames = {api: "OpenAI API", gpu: "Local GPU"};
const outputLimit = 32768;
const escapeHtml = value => String(value).replace(/[&<>"']/g, char => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
})[char]);
let animation = 0;
let activeRun;
let liveClock;

export function stopStream() {
    cancelAnimationFrame(animation);
    animation = 0;
    clearInterval(liveClock);
    activeRun?.abort();
    activeRun = undefined;
}

export function renderModel(root, traces, initial = "qwen", options = {}) {
    stopStream();
    root.innerHTML = `<header class="study-head model-head"><h1></h1>
        <p class="study-intro" data-label="intro"></p></header>
        <div class="model-toolbar">
          <div class="study-controls model-modes" role="group" data-aria="modes">
            <button type="button" id="model-replay" class="seg" data-label="replay"></button>
            <button type="button" id="model-live" class="seg" data-label="live"></button>
          </div>
        </div>
        <section id="model-visual" class="model-visual" aria-labelledby="model-visual-title" hidden></section>
        <section class="model-bench model-bench-compact">
          <section class="model-input"><h2 data-label="request"></h2>
            <pre id="input-excerpt"></pre>
            <p id="decision-lead"></p>
            <details id="packet-details"><summary data-label="fullInput"></summary><pre id="input-full" lang="en"></pre></details>
            <details><summary data-label="provenance"></summary><p id="trace-provenance"></p><p><span data-label="checksum"></span><br><code id="trace-sha"></code></p></details>
            <details id="model-archived"><summary data-label="archived"></summary><p id="archived-description"></p><pre id="archived-response" lang="en"></pre></details>
          </section>
          <section id="model-output" class="model-output"><div class="schedule-title"><h2 data-label="response"></h2><span aria-live="polite" id="stream-state"></span></div>
            <p id="trace-type"></p>
            <p id="live-guidance" class="hint" hidden><span></span> <a id="open-api-server"></a></p>
            <div class="stream-buttons model-live-buttons"><button type="button" id="live-start" class="primary" hidden></button>
            <button type="button" id="live-cancel" class="secondary" hidden></button></div>
            <div class="stream-transport" id="stream-transport"><progress id="stream-progress" max="1" value="0" data-aria="progress"></progress>
            <span id="stream-clock"></span></div>
            <div class="stream-buttons"><button type="button" id="stream-play" class="primary"></button>
            <button type="button" id="stream-final" class="secondary" data-label="final"></button></div>
            <p id="live-error" role="alert" hidden></p>
            <dl class="stream-stats"><div><dt data-label="firstText"></dt><dd id="first-text"></dd></div><div><dt id="duration-label"></dt><dd id="duration"></dd></div><div><dt data-label="tokens"></dt><dd id="tokens"></dd></div></dl>
            <details id="model-transcript" class="model-transcript">
              <summary data-label="transcript"></summary>
              <div class="stream-screen"><div class="stream-head"><b id="output-model"></b><span class="rate" data-label="speed"></span></div>
              <pre id="stream-output" tabindex="0" data-aria="visible"></pre></div>
              <p class="hint" id="stream-accounting"></p>
              <p class="hint" id="live-truncated" hidden></p>
            </details>
          </section>
        </section>`;

    const get = id => document.getElementById(id);
    let chosen = traces.find(record => record.id === initial) || traces.find(record => record.id === "sol");
    let elapsed = 0, index = 0, origin = 0, playing = false;
    let state = "ready";
    let mode = "replay";
    let live = {};
    const raw = get("stream-output");
    const progress = get("stream-progress");
    const providerFor = () => {
        const provider = options.live && options.providers?.[chosen.id];
        return provider === "api" || provider === "gpu" ? provider : undefined;
    };

    const clock = () => {
        progress.value = elapsed / chosen.duration;
        text("stream-clock", seconds(elapsed) + " / " + seconds(chosen.duration));
    };

    function syncButtons() {
        const showingLive = mode === "live";
        const running = Boolean(activeRun);
        get("model-live").setAttribute("aria-pressed", String(showingLive));
        get("model-replay").setAttribute("aria-pressed", String(!showingLive));
        get("stream-transport").hidden = showingLive;
        get("stream-play").hidden = showingLive;
        get("stream-final").hidden = showingLive;
        root.querySelector(".model-live-buttons").hidden = !showingLive || !providerFor();
        get("live-start").hidden = !showingLive || running || !providerFor();
        get("live-cancel").hidden = !showingLive || !running;
        text("duration-label", tr(...labels[showingLive && running ? "elapsed" : "duration"]));
        text("live-start", state === "liveReady"
            ? providerFor() === "api" ? tr("Send API request", "API 요청 보내기") : tr("Run live inference", "라이브 추론 실행")
            : tr("Run again", "다시 실행"));
        if (showingLive && chosen.id === "qwen" && state === "liveReady") {
            text("live-start", tr("Run Qwen", "Qwen 실행"));
        }
        text("live-cancel", tr("Cancel run", "실행 취소"));
        text("stream-play", playing ? tr("Pause", "일시 정지") : elapsed >= chosen.duration ? tr("Replay at 1×", "1배속 다시 재생")
            : elapsed > 0 ? tr("Resume at 1×", "1배속 이어 재생") : tr("Play at 1×", "1배속 재생"));
        get("stream-final").disabled = elapsed >= chosen.duration;
    }

    function setState(next) {
        state = next;
        const label = tr(...states[state]);
        if (get("stream-state").textContent !== label) text("stream-state", label);
    }

    function syncPlaceholder() {
        if (mode === "live") {
            if (live.length > 0) return;
            raw.textContent = state === "liveReady"
                ? tr("Send the saved input to see a new response.", "저장된 입력으로 새 응답을 받아보세요.")
                : state === "cancelled" || state === "failed"
                    ? tr("No text was received.", "수신한 텍스트가 없습니다.")
                    : tr("Waiting for first text…", "첫 텍스트를 기다리는 중…");
            return;
        }
        if (raw.dataset.waiting === "ready") {
            raw.textContent = tr("Press Play to watch the captured response.", "재생 버튼을 누르면 기록된 응답이 나타납니다.");
        } else if (raw.dataset.waiting === "waiting") {
            raw.textContent = tr("Waiting for first text…", "첫 텍스트를 기다리는 중…");
        }
    }

    function paintOutput(value) {
        // Highlight the blinded ID and, for Qwen, the featured group's grade.
        // Text nodes preserve every character of the actual recorded delta stream.
        const start = value.indexOf(chosen.alias);
        raw.textContent = "";
        if (start < 0) { raw.textContent = value; return; }
        const marker = txt => {
            const mark = document.createElement("mark");
            mark.textContent = txt; raw.append(mark);
        };
        raw.append(value.slice(0, start)); marker(chosen.alias);
        const rest = value.slice(start + chosen.alias.length);
        const grades = chosen.digit == null ? null : rest.match(/^"\s*:\s*"(\d+)/);
        if (!grades || grades[1].length <= chosen.digit) { raw.append(rest); return; }
        const digit = grades[0].length - grades[1].length + chosen.digit;
        raw.append(rest.slice(0,digit)); marker(rest[digit]); raw.append(rest.slice(digit+1));
    }

    function tick(now) {
        if (!playing || !raw.isConnected) return;
        elapsed = Math.min(chosen.duration, (now - origin) / 1000);
        let delta = "";
        while (index < chosen.events.length && chosen.events[index].t <= elapsed + 0.000001) {
            delta += chosen.events[index++].text;
        }
        if (delta) {
            if (raw.dataset.waiting) { raw.textContent = ""; delete raw.dataset.waiting; }
            const nearEnd = raw.scrollHeight - raw.scrollTop - raw.clientHeight < 30;
            paintOutput(raw.textContent + delta);
            if (nearEnd) raw.scrollTop = raw.scrollHeight;
            setState("receiving");
        }
        clock();
        if (elapsed >= chosen.duration) {
            playing = false;
            setState("complete");
            syncButtons();
        } else animation = requestAnimationFrame(tick);
    }

    function resetOutput(nextMode) {
        stopStream();
        mode = nextMode;
        live = {length: 0, pending: "", truncated: false};
        get("model-transcript").open = false;
        playing = false; elapsed = 0; index = 0;
        raw.dataset.waiting = "ready";
        setState(mode === "live" ? "liveReady" : "ready");
        syncPlaceholder();
        raw.scrollTop = 0;
        refreshRecord();
        renderResult();
        clock(); syncButtons();
    }

    function renderResult() {
        const region = get("model-visual");
        const isReplay = mode === "replay";
        const result = isReplay ? chosen.result : live.result;
        region.hidden = !result;
        if (!result) {
            region.replaceChildren();
            return;
        }
        const isSol = chosen.id === "sol";
        const duration = isReplay ? chosen.duration : live.duration;
        const first = isReplay ? chosen.first : live.first;
        const tier = isReplay ? result.tier : live.tier;
        const speed = tier === "fast" || tier === "priority" ? "Fast"
            : tier === "default" ? tr("Standard", "표준 처리") : tier;
        const title = isSol ? tr("Mutant priority", "Mutant 우선순위") : tr("Test group scores", "테스트 그룹 점수");
        const config = isSol ? [isReplay ? "GPT-6.2 Sol" : live.modelName, tr("Low reasoning", "Low 추론"), speed]
            : ["Qwen3-8B", "Local GPU"];
        const timingNote = isSol ? ""
            : isReplay ? tr("Model loading excluded.", "모델 로딩 시간은 제외했습니다.")
            : tr("Includes model loading.", "모델 로딩 시간이 포함됩니다.");
        region.innerHTML = `<div class="model-visual-header">
            <div><h2 id="model-visual-title">${title}</h2>
                <p>${config.filter(Boolean).map(escapeHtml).join(" · ")}</p></div>
          </div>
          <div class="model-visual-body">
            ${isSol ? rankVisual(result.ranking) : qwenVisual(result)}
            <div class="model-run-time">
              <h3>${isReplay ? tr("Recorded response", "저장된 응답") : tr("This run", "이번 실행")}</h3>
              <div class="model-timeline" aria-hidden="true" style="--first:${100 * first / duration}%"></div>
              <dl><div><dt>${tr("First text", "첫 텍스트")}</dt><dd>${seconds(first)}</dd></div>
                  <div><dt>${tr("Complete", "응답 완료")}</dt><dd>${seconds(duration)}</dd></div></dl>
              ${timingNote ? `<p class="hint">${timingNote}</p>` : ""}
            </div>
          </div>`;
    }

    function rankVisual(rows) {
        return `<div class="mutant-priorities">
          <div class="mutant-priority-heading"><span>${tr("Rank · Candidate", "순위 · 후보")}</span><span>${tr("Grade (0–4)", "등급 (0~4)")}</span></div>
          <ol>${rows.map((row, index) => `<li ${row.id === chosen.alias ? "data-featured" : ""}>
            <span class="mutant-position">${index + 1}</span><code>${escapeHtml(row.id)}</code>
            <span class="mutant-grade"><span class="grade-scale" aria-hidden="true" style="--grade:${25 * row.tier}%"></span><strong>${row.tier}</strong></span>
          </li>`).join("")}</ol>
          <p class="hint">${tr("The highlighted ID is the mutant shown in the request.", "요청에 나온 mutant를 강조했습니다.")}</p>
        </div>`;
    }

    function qwenVisual({group, grade, group_grades: grades, test, rank, total_tests: total, budget_5: five, budget_10: ten}) {
        const preview = Math.min(total, ten + 1);
        const coverage = (percent, budget) => `<div class="qwen-budget-result">
            <b>${percent}% · ${budget}${tr(" tests", "개")}</b>
            <span>${rank <= budget ? tr("Included", "실행") : tr("Skipped", "생략")}</span></div>`;
        return `<div class="qwen-visual">
          <p class="qwen-caption"><strong>${tr("Group", "그룹")} ${group} · ${grade}/4</strong> <code>--complement</code></p>
          <ol class="qwen-grades" aria-label="${tr("Scores by test group", "테스트 그룹별 점수")}">
            ${grades.map((value, i) => `<li ${i + 1 === group ? 'data-featured' : ''} aria-label="${tr("Group", "그룹")} ${i + 1}: ${value}/4">
              <span class="qwen-grade-bar" aria-hidden="true" style="--grade:${value * 25}%"></span><b>${value}</b><small>${i + 1}</small>
            </li>`).join("")}
          </ol>
          <p class="qwen-caption"><code>${escapeHtml(test)}</code> <strong>#${rank} / ${total}</strong></p>
          <ol class="qwen-ranks" aria-label="${tr("First test ranks with 5% and 10% cutoffs", "5%, 10% 컷오프까지의 테스트 순위")}">
            ${Array.from({length:preview}, (_, i) => `<li ${i + 1 === rank ? "data-featured" : ""}
              ${i + 1 === five || i + 1 === ten ? "data-cutoff" : ""}>${i + 1}</li>`).join("")}
          </ol>
          <div class="qwen-budgets">${coverage(5, five)}${coverage(10, ten)}</div>
        </div>`;
    }

    function refreshRecord() {
        const field = key => tr(chosen[key], chosen.ko?.[key] ?? chosen[key]);
        text("decision-lead", field("lead"));
        text("input-excerpt", field("excerpt"));
        text("trace-provenance", field("provenance"));
        const provider = providerFor();
        get("model-archived").hidden = !chosen.archived_output;
        text("model-replay", tr("Replay", "다시보기"));
        text("model-live", chosen.id === "sol" ? tr("Run API", "API 실행") : tr("Run live", "실시간 실행"));
        get("live-guidance").hidden = mode !== "live" || Boolean(provider);
        get("live-guidance").querySelector("span").textContent = options.live
            ? tr("Configure a live provider on the local server for this model.", "이 모델을 직접 실행하려면 로컬 서버에서 실행 환경을 설정하세요.")
            : tr("Open the running demo server to send a new request.", "새 요청을 보내려면 실행 중인 데모 서버를 여세요.");
        const serverLink = get("open-api-server");
        serverLink.hidden = options.live;
        serverLink.href = `http://127.0.0.1:8765/${document.documentElement.lang}#model?model=${chosen.id}&mode=live`;
        serverLink.textContent = tr("Open live demo", "라이브 데모 열기");
        if (mode === "live") {
            const name = live.provider || provider;
            text("trace-type", tr("Send the blinded input shown here to the model.", "이 화면의 익명 처리 입력을 모델에 보냅니다."));
            root.querySelector(".rate").textContent = name === "gpu" ? tr("Local GPU", "로컬 GPU") : providerNames[name] || name || "";
            text("output-model", name === "api" ? (live.modelName || options.apiModel || chosen.model) : chosen.model);
            const accounting = chosen.id === "qwen"
                ? tr("The clock starts before model loading. The local inference engine reports the token count.",
                    "응답 시간은 모델 로딩 전에 측정을 시작합니다. 토큰 수는 로컬 추론 엔진이 보고합니다.")
                : tr("Only final-answer text is displayed. Reported output tokens include reasoning tokens.",
                    "화면에는 최종 답변만 표시합니다. 보고된 출력 토큰 수에는 추론 토큰도 포함됩니다.");
            text("stream-accounting", accounting);
            refreshLive();
        } else {
            text("trace-type", field("timing_note"));
            text("output-model", chosen.id === "sol" ? "GPT-6.2 Sol · API" : chosen.model);
            root.querySelector(".rate").textContent = tr(...labels.speed);
            text("first-text", seconds(chosen.first));
            text("duration", seconds(chosen.duration));
            displayTokens(chosen.tokens, true);
            text("stream-accounting", field("accounting"));
            get("live-error").hidden = true;
            get("live-truncated").hidden = true;
        }
    }

    function displayTokens(value, finished) {
        text("tokens", value == null ? (finished ? tr("Unreported", "미보고") : "—")
            : value.toLocaleString(tr("en-US", "ko-KR")));
    }

    function liveElapsed() {
        return activeRun ? (performance.now() - activeRun.startedAt) / 1000 : null;
    }

    function refreshDuration() {
        text("duration", seconds(live.duration ?? liveElapsed()));
    }

    function refreshLive() {
        text("first-text", seconds(live.first));
        refreshDuration();
        displayTokens(live.tokens, state === "liveComplete");
        get("live-error").hidden = !live.error;
        if (live.error) text("live-error", tr("Live inference failed. ", "라이브 추론에 실패했습니다. ") + live.error);
        get("live-truncated").hidden = !live.truncated;
        if (live.truncated) text("live-truncated", tr("Showing the first 32,768 characters of output.", "출력의 처음 32,768자만 표시합니다."));
    }

    function flushLive() {
        animation = 0;
        if (live.pending) {
            const nearEnd = raw.scrollHeight - raw.scrollTop - raw.clientHeight < 30;
            if (raw.dataset.waiting) { raw.textContent = ""; delete raw.dataset.waiting; }
            if (raw.lastChild) raw.lastChild.appendData(live.pending);
            else raw.append(live.pending);
            live.pending = "";
            if (nearEnd) raw.scrollTop = raw.scrollHeight;
        }
        refreshLive();
    }

    function cancelLive(controller) {
        if (controller.runId) {
            fetch(`/api/live/cancel/${encodeURIComponent(controller.runId)}`, {
                method: "POST", headers: {"X-Mutation-Replay": "model"},
            }).catch(() => {});
            controller.abort();
        }
    }

    async function runLive(runId) {
        if (!providerFor() || mode !== "live" || activeRun) return;
        resetOutput("live");
        get("model-transcript").open = true;
        get("model-output").scrollIntoView({block: "nearest"});
        const controller = new AbortController();
        controller.runId = runId;
        controller.startedAt = performance.now();
        activeRun = controller;
        setState("connecting"); syncPlaceholder(); syncButtons();
        refreshDuration();
        liveClock = setInterval(refreshDuration, 200);
        if (!runId) get("live-cancel").focus({preventScroll: true});
        let finished = false;
        function accept(line) {
            const event = JSON.parse(line);
            if (event.type === "start") {
                if (event.model !== chosen.id) throw new Error(tr("The response is for a different model.", "다른 모델의 응답을 받았습니다."));
                live.provider = event.provider;
                live.modelName = event.model_name;
                refreshRecord();
            } else if (event.type === "phase") {
                if (["connecting", "loading", "generating"].includes(event.phase)) setState(event.phase);
            } else if (event.type === "delta") {
                const remaining = outputLimit - live.length;
                const chunk = event.text.slice(0, remaining);
                live.pending += chunk;
                live.length += chunk.length;
                live.truncated ||= event.text.length > remaining;
                live.first ??= event.seconds;
                setState("receiving");
                if (!animation) animation = requestAnimationFrame(flushLive);
            } else if (event.type === "usage") {
                live.tokens = event.output_tokens;
                live.tier = event.service_tier;
                live.modelName = event.model_name || live.modelName;
                refreshLive();
            } else if (event.type === "done") {
                live.first = event.first_seconds;
                live.duration = event.seconds;
                live.tokens = event.output_tokens ?? live.tokens;
                live.summary = event.summary;
                finished = true;
            } else if (event.type === "error") {
                live.duration = event.seconds;
                if (event.code === "cancelled") {
                    setState("cancelled");
                    finished = true;
                } else throw new Error(event.message);
            }
        }
        try {
            const response = await (runId ? fetch(`/api/live/run/${encodeURIComponent(runId)}`, {
                cache: "no-store", signal: controller.signal,
            }) : fetch(`/api/live/model/${encodeURIComponent(chosen.id)}`, {
                method: "POST", headers: {"X-Mutation-Replay": "model"}, signal: controller.signal,
            }));
            controller.runId ||= response.headers.get("X-Run-Id");
            if (controller.cancelRequested) { cancelLive(controller); return; }
            if (activeRun !== controller) return;
            const elapsedHeader = response.headers.get("X-Elapsed-Seconds");
            const serverElapsed = elapsedHeader === null ? NaN : Number(elapsedHeader);
            if (Number.isFinite(serverElapsed) && serverElapsed >= 0) {
                controller.startedAt = performance.now() - serverElapsed * 1000;
                refreshDuration();
            }
            if (!response.ok && !response.headers.get("Content-Type")?.includes("ndjson")) {
                const detail = await response.json().catch(() => ({}));
                throw new Error(detail.error || detail.message || `HTTP ${response.status}`);
            }
            const reader = response.body.getReader();
            const decoder = new TextDecoder();
            let buffer = "";
            while (!finished) {
                const {done, value} = await reader.read();
                if (activeRun !== controller) return;
                buffer += decoder.decode(value, {stream: !done});
                const lines = buffer.split("\n");
                buffer = lines.pop();
                for (const line of lines) {
                    if (line.trim()) accept(line);
                    if (finished) break;
                }
                if (done) {
                    if (!finished && buffer.trim()) accept(buffer);
                    break;
                }
                if (buffer.length > 131072) throw new Error(tr("The response exceeded the stream limit.", "응답이 스트림 제한을 초과했습니다."));
            }
            if (!finished) throw new Error(tr("The stream ended before the result arrived.", "결과가 도착하기 전에 응답 연결이 종료됐습니다."));
            if (state !== "cancelled") setState("liveComplete");
        } catch (error) {
            if (activeRun !== controller) return;
            live.duration ??= liveElapsed();
            live.error = error.message.slice(0, 1200);
            setState("failed");
        } finally {
            if (activeRun === controller) {
                const restoreFocus = document.activeElement === get("live-cancel");
                let focus = get("live-start");
                stopStream(); flushLive(); syncButtons(); syncPlaceholder();
                if (chosen.result && state === "liveComplete" && !live.truncated) {
                    live.result = chosen.id === "sol" ? JSON.parse(raw.textContent) : live.summary;
                    renderResult();
                    focus = get("model-visual-title");
                    focus.tabIndex = -1;
                }
                if (restoreFocus) focus.focus();
            }
        }
    }

    function refreshLanguage() {
        root.querySelector("h1").textContent = chosen.id === "sol" ? "Sol API" : "Qwen";
        for (const el of root.querySelectorAll("[data-label]")) el.textContent = tr(...labels[el.dataset.label]);
        root.querySelector(".study-intro").textContent = chosen.id === "sol"
            ? tr("Rank eight Coreutils-12 mutants using the changed code.", "변경된 코드로 Coreutils-12 mutant 8개의 순위를 정합니다.")
            : tr("Score test groups and see which tests fit the rerun budget.", "테스트 그룹을 채점하고 어떤 테스트가 실행 예산에 들어오는지 봅니다.");
        for (const el of root.querySelectorAll("[data-aria]")) el.setAttribute("aria-label", tr(...labels[el.dataset.aria]));
        refreshRecord();
        renderResult();
        syncPlaceholder();
        setState(state);
        clock(); syncButtons();
    }

    function select(record, nextMode) {
        chosen = record;
        root.querySelectorAll("details[open]").forEach(d => { d.open = false; });
        get("packet-details").hidden = !record.packet;
        text("input-full", record.packet || "");
        text("trace-sha", record.sha);
        text("archived-response", record.archived_output || "");
        text("archived-description", tr(record.archived_note || "", record.ko?.archived_note || ""));
        refreshRecord();
        resetOutput(nextMode === "live"
            ? "live" : "replay");
        refreshLanguage();
    }
    get("stream-play").addEventListener("click", () => {
        if (playing) {
            elapsed = Math.min(chosen.duration, (performance.now()-origin)/1000);
            stopStream(); playing = false;
            setState("paused"); clock(); syncButtons(); return;
        }
        if (elapsed >= chosen.duration) resetOutput("replay");
        get("model-transcript").open = true;
        playing = true; origin = performance.now() - elapsed * 1000;
        if (!index) { raw.dataset.waiting = "waiting"; syncPlaceholder(); }
        setState(index ? "receiving" : "waiting");
        syncButtons(); animation = requestAnimationFrame(tick);
    });
    function switchMode(next) {
        if (mode === next) return;
        if (activeRun) cancelLive(activeRun);
        resetOutput(next);
        options.reflect?.(chosen.id, mode);
    }
    get("model-live").addEventListener("click", () => switchMode("live"));
    get("model-replay").addEventListener("click", () => switchMode("replay"));
    get("live-start").addEventListener("click", () => runLive());
    get("live-cancel").addEventListener("click", () => {
        if (!activeRun) return;
        activeRun.cancelRequested = true;
        cancelLive(activeRun);
        live.duration = liveElapsed();
        clearInterval(liveClock);
        activeRun = undefined;
        cancelAnimationFrame(animation);
        setState("cancelled"); flushLive(); syncButtons(); syncPlaceholder();
        get("live-start").focus({preventScroll: true});
    });
    get("stream-final").addEventListener("click", () => {
        stopStream(); playing = false; elapsed = chosen.duration; index = chosen.events.length;
        get("model-transcript").open = true;
        delete raw.dataset.waiting;
        paintOutput(chosen.output); raw.scrollTop = 0;
        setState("complete"); clock(); syncButtons();
    });
    select(chosen, options.mode ?? "replay");
    return {
        refreshLanguage,
        follow(run) {
            const record = traces.find(entry => entry.id === run.model);
            if (!record || (record === chosen && activeRun?.runId === run.id)) return;
            select(record, "live");
            runLive(run.id);
        },
    };
}
