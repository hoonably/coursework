import {renderPipeline} from "./pipeline.js";
import {renderPresentation} from "./presentation.js";
import {renderStudy} from "./study.js";
import {renderModel, stopStream} from "./model.js";

const data = JSON.parse(document.querySelector("#archive").textContent);
const root = document.querySelector("#content");
// Preview hosts can replace the outer HTML element or supply a regional locale.
const entryLanguage = /(?:^|\/)(?:ko\/?|[^/]+-ko\.html)$/i.test(location.pathname)
    ? "ko" : "__DEMO_LANGUAGE__";
let currentLanguage = entryLanguage;
const tr = (en, ko) => currentLanguage === "ko" ? ko : en;
const methodNames = {
    qwen8_code: "Qwen3-8B",
    get hash_only() { return tr("Fixed test-ID hash", "테스트 ID 고정 해시"); },
    get lexical() { return tr("Option / identifier overlap", "옵션·식별자 일치"); },
    get kill_reach() { return tr("Parent kill / reach", "부모 mutant 검출·도달 이력"); },
};
const explanations = {
    get qwen8_code() { return tr("Grades groups of up to eight tests from their names, example inputs and nearby source.", "테스트를 최대 8개씩 묶어 이름, 입력 예시, 변경 지점 주변 코드를 바탕으로 점수를 매깁니다."); },
    get hash_only() { return tr("Orders test IDs by a fixed hash. Each mutant sees the same tie-breaking rule.", "테스트 ID의 고정 해시값 순으로 실행합니다. 모든 mutant에 같은 동점 처리 규칙을 적용합니다."); },
    get lexical() { return tr("Prioritizes test groups whose option names or identifiers overlap the edited lines.", "변경된 코드와 옵션 이름이나 식별자가 겹치는 테스트 그룹을 먼저 실행합니다."); },
    get kill_reach() { return tr("Runs tests that killed the parent mutant first, then tests that reached it.", "부모 커밋에서 mutant를 검출한 테스트를 먼저 실행하고, 그다음에는 변이 지점에 도달했던 테스트를 실행합니다."); },
};
const methods = Object.keys(methodNames);
const caseNotes = {
    "coreutils-12": {
        get subject() { return tr("A new option in cut", "cut에 추가된 옵션"); },
        get words() { return tr("The commit adds --complement to cut. The paired mutant flips the loop that reads command-line options.", "이 커밋은 cut에 --complement 옵션을 추가합니다. 두 커밋에 만든 mutant는 명령줄 옵션을 읽는 반복문의 조건을 뒤집습니다."); },
        get short() { return tr("New option", "새 옵션"); },
    },
    "commons-cli-37": {
        get subject() { return tr("An inherited parser test", "상속받은 파서 테스트"); },
        get words() { return tr("The commit changes how the parser recognizes short options. The paired mutant changes the condition for consuming an option argument.", "이 커밋은 파서가 짧은 옵션을 인식하는 방식을 바꿉니다. 두 커밋에 만든 mutant는 파서가 옵션 인수를 읽어 들이는 조건을 바꿉니다."); },
        get short() { return tr("Inherited test", "상속받은 테스트"); },
    },
};
const budgets = [5, 10, 25];
const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({
    "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;",
})[c]);
const opt = (value, text, active) =>
    `<option value="${esc(value)}" ${active ? "selected" : ""}>${esc(text)}</option>`;
const state = {entry: data.cases[0], budget: 5, policy:"qwen8_code", test:"", step:null};
let timer;
let guideStep = -1;
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
let nativeRun = null;
let nativePending = false;
let nativeError = null;
const $ = id => document.getElementById(id);
const cap = () => state.entry.methods[state.policy].budgets[state.budget].scheduled;

function stopReplay() {
    clearInterval(timer);
    state.step = null;
}

function reflect() {
    const query = new URLSearchParams({
        case: state.entry.id, budget: state.budget, policy: state.policy, test: state.test,
    });
    persistLanguage(query);
    history.replaceState(null, "", "#trace?" + query);
}

function setupCase(entry, params = new URLSearchParams()) {
    stopReplay();
    state.entry = entry;
    const java = entry.id === "commons-cli-37";
    const requested = Number(params.get("budget"));
    state.budget = budgets.includes(requested) ? requested : (java ? 25 : 5);
    state.policy = methods.includes(params.get("policy")) ? params.get("policy") : (java ? "lexical" : "qwen8_code");
    state.test = entry.tests.some(t => t.id === params.get("test") && t.eligible)
        ? params.get("test") : entry.default_test;
}

function compactTest(id) {
    return id.replace(/^org\.apache\.commons\.cli\./, "");
}

function showTrace() {
    const c = state.entry;
    const modelParams = new URLSearchParams({model: "qwen", mode: "replay"});
    persistLanguage(modelParams);
    const m = c.mutation;
    const info = caseNotes[c.id];
    const sourceLine = m.context.split("\n").find(line => line.slice(m.column, m.column + m.original.length) === m.original);
    if (!sourceLine) throw new Error(tr("The archived operator does not match its recorded column.", "기록된 열 위치에서 해당 연산자를 찾을 수 없습니다."));
    const mark = `${esc(sourceLine.slice(0,m.column).trimStart())}<mark>${esc(m.original)} → ${esc(m.replacement)}</mark>${esc(sourceLine.slice(m.column + m.original.length))}`;
    root.innerHTML = `<section class="hero">
        <div><h1>${tr("Follow the first witness", "첫 witness를 찾아보세요")}<span>.</span></h1>
        <p>${tr("A mutant is a small edit injected into code. Which test first reveals that its behavior changed across a commit?", "코드에 작은 변이를 넣은 프로그램을 mutant라고 합니다. 새 커밋의 mutant가 원본과도, 부모 커밋의 mutant와도 다르게 동작한다는 걸 가장 먼저 보여주는 테스트는 무엇일까요?")}</p></div>
        <div class="hero-actions"><label class="case-label">${tr("Study case", "연구 사례")}<select id="case-pick">${data.cases.map(item =>
            opt(item.id, item.title + " · " + caseNotes[item.id].short, item.id === c.id)).join("")}</select></label><button id="guide-start" type="button" class="walk-start" aria-expanded="false">${tr("Start guided walkthrough", "단계별 안내 시작")}</button></div>
        </section>
        <div class="bench">
          <aside class="case-file">
            <h2>${info.subject}</h2>
            <p>${esc(info.words)}</p>
            <div class="code-block"><div class="file-label">${esc(m.file.split("/").at(-1))} <span>L${m.line}</span></div>
            <code>${mark}</code></div>
            <dl class="identity"><div><dt>${tr("Function", "함수")}</dt><dd><code>${esc(m.function)}</code></dd></div>
            <div><dt>${tr("Parent kill count", "부모 mutant를 검출한 테스트")}</dt><dd>${tr(`${c.parent_kills} tests`, `${c.parent_kills}개`)}</dd></div>
            <div><dt>${tr("Mutant rank", "mutant 순위")}</dt><dd>${tr(`#${c.parent_rank} of ${c.parent_selected_count} selected`, `선정된 ${c.parent_selected_count}개 중 ${c.parent_rank}위`)}</dd></div>
            <div><dt>${tr("Eligible tests", "실행 후보 테스트")}</dt><dd>${c.tests.filter(t => t.eligible).length}</dd></div></dl>
            <details class="patch"><summary>${tr("Inspect commit &amp; patch", "커밋과 패치 보기")}</summary><p>${tr("Parent", "부모 커밋")} <code>${esc(c.parent_commit)}</code><br>${tr("Child", "새 커밋")} <code>${esc(c.child_commit)}</code><br>Mutant <code>${esc(c.mutant_id)}</code></p><pre>${esc(c.change.production_diff)}</pre>${c.change.diff_truncated ? `<p>${tr("Saved patch excerpt.", "저장된 패치의 일부입니다.")}</p>` : ""}</details>
          </aside>
          <section class="schedule"><div class="schedule-title"><h2>${tr("Test order", "테스트 실행 순서")}</h2><div id="budget-controls" class="study-controls" role="group" aria-label="${tr("Test budget", "테스트 실행 예산")}"></div></div>
          <p id="schedule-intro"></p><div id="follow-test" class="follow-test"></div>
          <div id="lanes" aria-label="${tr("Compare the recorded test orders", "기록된 테스트 실행 순서 비교")}"></div>
          <div class="legend"><span><i class="key-dot"></i> ${tr("Witness test", "witness 테스트")}</span><span><i class="key-focus"></i> ${tr("Inspected test", "선택한 테스트")}</span><span><i class="key-cut"></i> ${tr("Budget cutoff", "실행 예산 한도")}</span><span>${tr("First = earliest witness in the saved order", "최초 = 기록된 순서에서 첫 witness가 나온 순위")}</span></div>
          <div class="player"><button type="button" class="primary" id="play"></button><span id="play-note" aria-live="polite"></span></div>
          <div id="case-clock" class="case-clock"></div>
          ${c.id === "coreutils-12" ? `<a class="model-link" href="${esc(hashFor("model", modelParams))}">${tr("Watch the recorded Qwen response →", "저장된 Qwen 응답 보기 →")}</a>` : ""}</section>
        </div>
        <section class="evidence" id="evidence"><div class="evidence-header"><div><h2>${tr("Inspect the evidence", "테스트 결과 비교")}</h2>
        <p>${tr("Pick a test to compare the unmodified and mutated program on each revision.", "테스트를 고르면 각 커밋에서 원본과 mutant의 실행 결과를 비교할 수 있습니다.")}</p></div>
        <div class="test-control"><label for="test-pick">${tr("Test to inspect", "비교할 테스트")}</label><select id="test-pick"></select></div></div>
        <div id="test-details"></div></section>
        <section id="native"></section>`;
    $("guide-start").addEventListener("click", () => {
        if (guideStep >= 0) endGuide(true); else guideTo(0);
    });
    $("case-pick").addEventListener("change", event => {
        endGuide(); setupCase(data.cases.find(item => item.id === event.target.value));
        reflect(); showTrace(); $("case-pick").focus();
    });
    $("budget-controls").innerHTML = budgets.map(percent => `<button type="button" class="seg" data-budget="${percent}" aria-pressed="${state.budget === percent}">${percent}%</button>`).join("");
    $("budget-controls").addEventListener("click", event => {
        const b = event.target.closest("[data-budget]");
        if (!b) return;
        endGuide(); const previous = cap();
        stopReplay(); state.budget = Number(b.dataset.budget);
        for (const btn of $("budget-controls").children) btn.setAttribute("aria-pressed", btn === b);
        reflect(); drawLanes(previous); drawTest();
    });
    $("lanes").addEventListener("click", event => {
        const b = event.target.closest("[data-policy]");
        if (!b) return;
        endGuide(); stopReplay(); state.policy = b.dataset.policy;
        reflect(); drawLanes(); drawTest();
        $("lanes").querySelector(`[data-policy="${state.policy}"]`).focus({preventScroll:true});
    });
    $("test-pick").addEventListener("change", event => {
        endGuide(); state.test = event.target.value; reflect(); drawTest(); drawLanes();
    });
    $("play").addEventListener("click", () => {
        if (state.step !== null) { stopReplay(); drawLanes(); return; }
        state.step = 0;
        drawLanes();
        timer = setInterval(() => {
            state.step++;
            if (state.step >= cap()) stopReplay();
            drawLanes();
        }, Math.max(40, Math.min(380, 4000 / cap())));
    });
    drawLanes(); drawTest(); drawNative();
}

function formatSeconds(seconds) {
    if (seconds < 0.001) return (seconds * 1000000).toFixed(1) + " µs";
    if (seconds < 1) return (seconds * 1000).toFixed(1) + " ms";
    return seconds.toFixed(2) + " s";
}

function drawClock() {
    const c = state.entry;
    const timing = c.timing_25;
    const row = timing.methods[state.policy];
    if (state.budget !== 25) {
        $("case-clock").innerHTML = `<strong>${tr(`Runtime at ${state.budget}%`, `예산 ${state.budget}%의 실행 시간`)}</strong> · ${tr("No separate timing. The animation replays saved tests in rank order. Choose 25% for measured times.", "이 예산에서는 시간을 따로 측정하지 않았습니다. 애니메이션은 기록된 테스트 순서를 재생합니다. 실측 시간은 예산 25%에서 볼 수 있습니다.")}`;
        return;
    }
    const total = formatSeconds(row.total_wall_seconds);
    const filter = formatSeconds(row.filter_wall_seconds);
    const native = formatSeconds(row.native_wall_seconds);
    const ranking = formatSeconds(row.ranking_seconds);
    const pairs = row.scheduled_pairs.toLocaleString("en-US");
    $("case-clock").innerHTML = `<b>${methodNames[state.policy]} · ${tr(`${total} total`, `총 ${total}`)}</b>
        <span>${tr(`${filter} choosing tests · ${native} native build &amp; execution · ${ranking} mutant ranking.`, `테스트 선택 ${filter} · 네이티브 빌드 및 실행 ${native} · mutant 순위 산정 ${ranking}`)}</span>
        <span>${tr(`Recorded at 25% across all ${timing.selected_mutants} selected mutants in this commit (${pairs} scheduled pairs).`, `이 커밋에서 선정된 mutant ${timing.selected_mutants}개 전체를 예산 25%로 실행한 시간입니다. 실행 대상으로 정한 mutant와 테스트의 조합은 ${pairs}쌍입니다.`)}</span>`;
}

function drawLanes(previous = null) {
    const c = state.entry, limit = cap();
    const slots = c.methods[state.policy].schedule.length;
    const count = c.tests.filter(t => t.eligible).length;
    const active = state.step !== null, cursor = active ? state.step : limit;
    const x = rank => (rank - 0.5) * 100 / slots;
    $("schedule-intro").innerHTML = tr(`Each policy can run <strong>${limit} of ${count} tests</strong> on this mutant. Read each row from left to right.`,
        `각 정책은 이 mutant에 대해 <strong>테스트 ${count}개 중 ${limit}개</strong>를 실행할 수 있습니다. 각 행은 왼쪽부터 실행 순서대로 읽습니다.`);
    const compare = state.entry.id === "coreutils-12" ? ["hash_only","qwen8_code"] : ["kill_reach","lexical"];
    const shortLabel = {hash_only:tr("Fixed hash", "고정 해시"), qwen8_code:"Qwen", kill_reach:tr("Parent history", "부모 커밋 이력"), lexical:tr("Overlap", "옵션·식별자 일치")};
    const tracked = state.test.includes("#") ? state.test.split("#").at(-1) : state.test.split(" ")[0];
    $("follow-test").innerHTML = `<span>${tr("Following", "선택한 테스트")} <code>${esc(tracked)}</code></span>` +
        compare.map(id => {
            const pos = c.methods[id].schedule.indexOf(state.test) + 1;
            return `<span>${shortLabel[id]} <b>${pos ? "#" + pos : tr("outside 25%", "상위 25% 밖")}</b></span>`;
        }).join("");
    $("lanes").classList.toggle("shift", previous !== null && previous !== limit);
    if (previous !== null) $("lanes").style.setProperty("--old-boundary", (100 * previous / slots) + "%");
    $("lanes").innerHTML = `<div class="lane-labels"><span>${tr("Rerun policy", "재실행 정책")}</span><span>${tr("Earlier", "먼저")} <i></i> ${tr("Later", "나중")}</span><span>${tr("First", "최초")}</span></div>` +
        methods.map(id => {
            const policy = c.methods[id];
            const ranks = policy.schedule.map((test, i) => policy.outcomes[test].reproduced_witness ? i+1 : 0).filter(Boolean);
            const first = ranks[0];
            const inspected = policy.schedule.indexOf(state.test) + 1;
            const hits = ranks.filter(rank => rank <= cursor).length;
            const tally = `테스트 ${cursor}개 중 witness ${hits}개`;
            const firstLabel = first ? tr("First witness at rank "+first, `첫 witness는 ${first}위`) : tr("No witness in the saved order", "기록된 순서에 witness 없음");
            return `<button type="button" class="lane" data-policy="${id}" aria-pressed="${state.policy === id}" aria-label="${esc(methodNames[id])}, ${tr(`${hits} witnesses in ${cursor} tests.`, tally + ".")} ${firstLabel}">
                <span class="lane-method"><b>${methodNames[id]}</b><small>${tr(`${hits ? (hits + (hits === 1 ? " witness" : " witnesses")) : "No witness"} in ${cursor} tests`, tally)}</small></span>
                <span class="track" aria-hidden="true"><i class="track-line"></i><i class="allowance" style="width:${100*cursor/slots}%"></i>
                ${ranks.map(rank => `<i class="dot ${rank <= cursor ? ((previous !== null && rank > previous) ? "hit new-hit" : "hit") : ""}" style="left:${x(rank)}%"></i>`).join("")}
                ${inspected ? `<i class="focus-dot" title="${tr(`Inspected test at rank ${inspected}`, `선택한 테스트는 ${inspected}위`)}" style="left:${x(inspected)}%"></i>` : ""}
                <i class="cutoff" style="left:${100*limit/slots}%"></i>
                ${active ? `<i class="playhead" style="left:${x(Math.max(1,cursor))}%"></i>` : ""}</span>
                <span class="first ${first && first <= cursor ? "inside" : ""}">${first ? "#"+first : "—"}</span>
            </button>`;
        }).join("") +
        `<div class="lane-axis"><span></span><div><b>1</b><b>${tr("Rank in saved order", "기록된 실행 순위")}</b><b>${slots}</b></div><span></span></div>`;
    $("play").innerHTML = active
        ? `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 3h3v10H4zm5 0h3v10H9z"/></svg>${tr("Finish replay", "재생 끝내기")}`
        : `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="m4 2 10 6-10 6z"/></svg>${tr(`Replay ${limit} tests`, `테스트 ${limit}개 재생`)}`;
    const included = c.methods[state.policy].budgets[state.budget].reproduced_witnesses.length;
    const message = active ? tr("Stepping through the recorded orders…", "기록된 순서대로 재생 중…") :
        tr(`${methodNames[state.policy]}: ${included ? "mutant found" : "mutant missed"} at ${state.budget}%.`,
            `${methodNames[state.policy]} · 실행 예산 ${state.budget}%에서 mutant ${included ? "검출" : "미검출"}`);
    if ($("play-note").textContent !== message) $("play-note").textContent = message;
    if (!active || !$("case-clock").hasChildNodes()) drawClock();
}

function outcomeLabels() {
    return [
        [tr("Parent original", "부모 커밋 원본"), "parent_original"],
        [tr("Parent mutant", "부모 커밋 mutant"), "parent_mutant"],
        [tr("New original", "새 커밋 원본"), "child_original"],
        [tr("New mutant", "새 커밋 mutant"), "child_mutant"],
    ];
}

function drawTest() {
    const c = state.entry, method = c.methods[state.policy];
    const row = c.tests.find(t => t.id === state.test);
    const rank = method.schedule.indexOf(row.id) + 1;
    const list = $("test-pick");
    const inArchive = new Set(method.schedule);
    list.innerHTML = opt(c.default_test, tr("Featured · ", "대표 테스트 · ") + compactTest(c.default_test), row.id === c.default_test) +
        `<optgroup label="${tr("Saved policy order", "이 정책에 기록된 실행 순서")}">` + method.schedule.filter(t => t !== c.default_test).map(t =>
            opt(t, "#" + (method.schedule.indexOf(t)+1) + " · " + compactTest(t), t === row.id)).join("") + '</optgroup>' +
        `<optgroup label="${tr("Other eligible reference tests", "그 외 기준 실행의 후보 테스트")}">` + c.tests.filter(t =>
            t.eligible && !inArchive.has(t.id) && t.id !== c.default_test).map(t => opt(t.id, compactTest(t.id), t.id === row.id)).join("") + '</optgroup>';
    const rr = row.reference;
    const values = [...new Set(Object.values(rr).filter(v => v !== null))];
    const unobserved = tr("Unobserved", "관측 기록 없음");
    const cell = key => {
        const value = rr[key];
        if (value == null) return `<span class="missing">${unobserved}</span>`;
        if (c.outcome_type === "fingerprint") return `<span class="out-token">${tr("Output", "출력")} ${String.fromCharCode(65 + values.indexOf(value))}</span><code class="digest">${esc(value.slice(0,10))}</code>`;
        return `<span class="verdict ${value === "FAIL" ? "failed" : ""}">${esc(value)}</span>`;
    };
    const observed = method.outcomes[row.id];
    const proof = (a,b) => a === null || b === null ? unobserved : a !== b ? tr("Different", "다름") : tr("Same", "같음");
    const where = !rank ? tr("Outside the saved 25% order. Its exact rank is unknown.", "기록된 상위 25%에 들지 않아 정확한 순위는 알 수 없습니다.")
        : rank > cap() ? tr(`Rank #${rank} is beyond the ${cap()}-test cutoff.`, `실행 순위는 ${rank}위로, 예산 안에 드는 ${cap()}개 테스트에서 빠집니다.`)
        : tr(`Rank #${rank} is within the ${cap()}-test cutoff.`, `실행 순위는 ${rank}위로, 예산 안에 드는 ${cap()}개 테스트에 포함됩니다.`);
    const rawTable = `<div class="raw-rows">${outcomeLabels().map(([label,key]) =>
        `<div><strong>${label}</strong><code>${esc(rr[key] ?? unobserved)}</code><code>${esc(row.repeat[key] ?? unobserved)}</code></div>`).join("")}</div>`;
    const nativeMatch = observed && observed.child_original != null && observed.child_mutant != null &&
        observed.child_original === rr.child_original && observed.child_mutant === rr.child_mutant;
    $("test-details").innerHTML = `
       <div class="observation-grid">
         <div class="observation">
           <div class="table-top"><h3>${tr("Four recorded outcomes", "네 가지 실행 결과")}</h3><span>${tr("Replicated reference", "반복 측정한 기준 결과")}</span></div>
           <table class="matrix"><thead><tr><th scope="col">${tr("Revision", "커밋")}</th><th scope="col">${tr("Original", "원본")}</th><th scope="col">Mutant</th></tr></thead>
           <tbody><tr><th scope="row">${tr("Parent", "부모 커밋")}</th><td>${cell("parent_original")}</td><td class="compare-parent">${cell("parent_mutant")}</td></tr>
           <tr><th scope="row">${tr("New commit", "새 커밋")}</th><td class="compare-original">${cell("child_original")}</td><td class="compare-mutant">${cell("child_mutant")}</td></tr></tbody></table>
           <p class="hint">${c.outcome_type === "fingerprint" ? tr("Matching output labels denote identical fingerprints for this test. The archive stores digests of exit status, stdout, stderr and filesystem observations.", "출력에 같은 문자가 붙으면 이 테스트의 결과 지문이 같다는 뜻입니다. 기록에는 종료 상태, 표준 출력, 표준 오류, 파일 시스템에서 관찰한 내용을 담은 해시값이 저장됩니다.") : tr("PASS and FAIL are observed JUnit outcomes for the selected test method.", "PASS와 FAIL은 선택한 테스트 메서드를 JUnit에서 실행한 실제 결과입니다.")}</p>
         </div>
         <div class="inference"><div class="table-top"><h3>${row.witness ? tr("This test is a witness", "이 테스트는 witness입니다") : tr("No confirmed witness", "witness로 확인되지 않았습니다")}</h3></div>
          <dl><div><dt>${tr("New mutant vs. new original", "새 커밋의 mutant와 원본")}</dt><dd>${proof(rr.child_mutant,rr.child_original)}</dd></div><div><dt>${tr("New mutant vs. parent mutant", "새 커밋의 mutant와 부모 커밋의 mutant")}</dt><dd>${proof(rr.child_mutant,rr.parent_mutant)}</dd></div></dl>
          <strong>${esc(methodNames[state.policy])}</strong><p>${where}</p><p class="hint">${esc(explanations[state.policy])}</p>
         </div></div>
       ${row.input?.argv ? `<p class="test-invocation"><b>${tr("Command", "명령어")}</b> <code>${esc(row.input.argv.join(" "))}</code> · <b>stdin</b> <code>${esc(JSON.stringify(row.input.stdin))}</code></p>` : ""}
       ${row.input?.parser_token ? `<p class="test-invocation"><b>${tr("Parser input", "파서 입력")}</b> <code>${esc(row.input.parser_token)}</code></p>` : ""}
       <details class="raw"><summary>${tr("Execution receipts", "실행 기록 상세")}</summary>
        <p><b>${tr("Test ID", "테스트 ID")}</b> <code>${esc(row.id)}</code></p>
        <p><b>${tr("Reference, initial and repeated run", "기준 결과 · 첫 실행과 반복 실행")}</b></p>${rawTable}
        <p><b>${tr("Saved policy rerun at 25%", "예산 25%에서 이 정책으로 재실행한 결과")}</b> ${!observed ? tr("This policy did not schedule this test.", "이 정책은 이 테스트를 실행 대상으로 고르지 않았습니다.") : nativeMatch ? tr("The new original and mutant both match their reference observations.", "새 커밋의 원본과 mutant 모두 기준 결과와 일치합니다.") : tr("The stored pair is missing or differs from the reference.", "두 실행의 결과가 모두 기록되지 않았거나 기준 결과와 다릅니다.")}</p>
        <p><b>${tr("Source", "출처")}</b> <code>${esc(c.sources.archive)}</code> ${tr("and", "및")} <code>${esc(c.sources.receipts)}</code></p>
       </details>`;
}

async function runNative() {
    if (nativePending) return;
    nativePending = true; nativeError = null; nativeRun = null; drawNative();
    try {
        const res = await fetch("/api/live/cli-37", {method:"POST", headers:{"X-Mutation-Replay":"cli-37"}});
        if (res.status === 409) {
            nativeError = ["Another native run is in progress. Try again in a few seconds.", "다른 테스트가 실행 중입니다. 잠시 후 다시 시도하세요."];
            return;
        }
        const result = await res.json();
        if (!res.ok) {
            nativeError = [result.error || "The native run failed. Check the local terminal.",
                "테스트 실행에 실패했습니다. 로컬 터미널을 확인하세요." + (result.error ? " " + result.error : "")];
            return;
        }
        nativeRun = result;
    } catch (error) { nativeError = [error.message, "테스트 실행 결과를 불러오지 못했습니다. " + error.message]; }
    finally { nativePending = false; drawNative(); }
}

function drawNative() {
    const region = $("native");
    if (!region || state.entry.id !== "commons-cli-37") return;
    const ready = data.live && location.protocol === "http:";
    const observed = nativeRun?.observed;
    region.innerHTML = `<div class="native-block"><div><h2>${tr("Run the Java test live", "Java 테스트 직접 실행")}</h2>
        <p>${tr("Compile the two pinned Commons CLI revisions, apply the same operator edit on both, and run <code>testStopBursting</code> four ways.", "지정된 두 Commons CLI 커밋에 같은 연산자 변이를 적용합니다. 각 커밋의 원본과 mutant를 컴파일해 네 버전 모두에서 <code>testStopBursting</code>을 실행합니다.")}</p></div>
        ${ready ? `<button id="run-native" class="primary" ${nativePending ? "disabled" : ""}>${nativePending ? tr("Compiling & testing…", "컴파일 및 테스트 중…") : tr("Run native test", "테스트 직접 실행")}</button>` : `<p class="hint">${tr("Start the local server with <code>--live</code> and JDK 17 to run this test.", "이 테스트를 실행하려면 JDK 17을 준비한 뒤 <code>--live</code> 옵션으로 로컬 서버를 시작하세요.")}</p>`}
        <div class="native-result" role="status">${nativePending ? tr("Checking out and compiling the archived Java sources…", "기록된 커밋에서 Java 소스를 가져와 컴파일하는 중…") : nativeError ? esc(tr(...nativeError)) : observed ?
            `<strong>${nativeRun.matches_reference ? tr("All four outcomes match the archive.", "네 가지 결과가 모두 기존 기록과 일치합니다.") : tr("The new run differs from the archive.", "이번 결과는 기존 기록과 다릅니다.")}</strong>
            <span class="native-time">${tr(`Fresh local run · ${formatSeconds(nativeRun.timing.wall_seconds)} elapsed`, `이번 로컬 실행 · 총 ${formatSeconds(nativeRun.timing.wall_seconds)}`)}</span>
            <div class="live-cells">${outcomeLabels().map(([label,key],i) =>
                `<div style="--delay:${i*70}ms"><span>${label}</span><b class="verdict ${observed[key] === "FAIL" ? "failed" : ""}">${esc(observed[key])}</b><small>JVM · ${formatSeconds(nativeRun.timing.jvm_seconds[key])}</small></div>`).join("")}</div><p class="hint">${tr(`JVM durations include startup and JUnit execution. Setup, compilation and cleanup took ${formatSeconds(nativeRun.timing.other_seconds)}.`, `JVM 시간에는 시작 및 JUnit 실행 시간이 포함됩니다. 준비, 컴파일, 정리에는 ${formatSeconds(nativeRun.timing.other_seconds)}가 걸렸습니다.`)}</p>` : ""}</div></div>`;
    if ($("run-native")) $("run-native").addEventListener("click", runNative);
}

function endGuide(restoreFocus = false) {
    guideStep = -1;
    document.querySelector(".spotlit")?.classList.remove("spotlit");
    $("walk-panel")?.remove();
    document.body.classList.remove("walk-active");
    $("guide-start")?.setAttribute("aria-expanded", "false");
    if (restoreFocus) $("guide-start")?.focus();
}

function guideTo(index, refresh = false) {
    const c = state.entry;
    const java = c.id === "commons-cli-37";
    const steps = [
        [".code-block", tr("Find the injected edit", "변이를 넣은 코드 찾기"), java
            ? tr("Look at the second && in handleToken. The experiment replaces it with || in both revisions, then runs the same test on each.", "handleToken의 두 번째 &&를 보세요. 두 커밋 모두에서 이 연산자를 ||로 바꾸고 같은 테스트를 실행합니다.")
            : tr("Look at the loop condition in cut.c. Flipping != to == changes how cut reads its options. The commit itself introduced --complement.", "cut.c의 반복문 조건을 보세요. !=를 ==로 바꾸면 cut이 옵션을 읽는 방식이 달라집니다. 원래 커밋의 변경 사항은 --complement 옵션 추가입니다.")],
        [".schedule", tr("Trace the inspected test", "선택한 테스트의 순위 찾기"), java
            ? tr("The diamond marks testStopBursting. Its group shares no patch terms. Overlap leaves this test outside all 79 recorded slots.", "마름모 표시는 testStopBursting의 위치입니다. 이 테스트가 속한 그룹에는 패치와 겹치는 용어가 없어 옵션·식별자 일치 정책으로 고른 79개 테스트에 들지 못합니다.")
            : tr("The diamond follows cut/049 through each order. Six tests fit at 5%. Fixed hash puts it first; Qwen's first witness is ninth.", "각 행의 마름모는 cut/049의 위치입니다. 예산 5%로는 테스트를 6개 실행할 수 있습니다. 고정 해시는 이 테스트를 첫 번째로 실행하고, Qwen은 아홉 번째에야 첫 witness를 찾습니다.")],
        [".schedule", java ? tr("Switch the rerun policy", "재실행 정책 바꾸기") : tr("Move the budget cutoff", "실행 예산 늘리기"), java
            ? tr("Parent kill / reach puts the same test at #17. Within the same 79 slots, it can expose this mutant.", "부모 mutant 검출·도달 이력으로 정렬하면 같은 테스트가 17위에 옵니다. 예산은 똑같이 79개지만, 이제 이 테스트로 mutant를 검출할 수 있습니다.")
            : tr("At 10%, eleven tests fit. Watch the boundary cross #9. The same mutant now has a witness inside Qwen's budget.", "예산 10%로는 테스트를 11개 실행할 수 있습니다. 한도선이 9위를 지나면서 Qwen도 예산 안에서 이 mutant의 witness를 찾습니다.")],
        [".observation-grid", tr("Compare the new mutant twice", "새 커밋의 mutant를 두 결과와 비교하기"), java
            ? tr("The new mutant fails. Both the new original and the parent mutant pass this same test. The repeated run agrees.", "새 커밋의 mutant는 이 테스트에 실패하고, 같은 커밋의 원본과 부모 커밋의 mutant는 모두 통과합니다. 반복 실행에서도 결과가 같습니다.")
            : tr("Compare the new mutant with the new original, then with the parent mutant. Both fingerprints differ on cut/049. One stable witness is enough.", "cut/049에서 새 커밋의 mutant가 낸 결과 지문을 보세요. 같은 커밋의 원본과도 다르고 부모 커밋의 mutant와도 다릅니다. 이 차이가 반복해서 관측되는 테스트 하나면 witness로 충분합니다.")],
    ];
    if (java) steps.push([".native-block", tr("Reproduce the four outcomes", "네 가지 결과 재현하기"), tr("With the local live server, run testStopBursting on the pinned Java sources. Compare the fresh JUnit results with these archived outcomes.", "로컬 서버에서 기록에 지정된 Java 소스로 testStopBursting을 실행해 보세요. 새로 얻은 JUnit 결과를 여기에 기록된 결과와 비교할 수 있습니다.")]);
    if (index < 0 || index >= steps.length) { endGuide(true); return; }
    if (!refresh) {
        stopReplay();
        const previous = cap();
        state.test = c.default_test;
        state.budget = java ? 25 : (index < 2 ? 5 : 10);
        state.policy = java ? (index < 2 ? "lexical" : "kill_reach") : "qwen8_code";
        for (const btn of $("budget-controls").children) btn.setAttribute("aria-pressed", Number(btn.dataset.budget) === state.budget);
        reflect(); drawLanes(previous); drawTest();
    }
    guideStep = index;
    document.querySelector(".spotlit")?.classList.remove("spotlit");
    const [selector,title,copy] = steps[index];
    const target = root.querySelector(selector);
    target.classList.add("spotlit");
    document.body.classList.add("walk-active");
    $("guide-start").setAttribute("aria-expanded", "true");
    let panel = $("walk-panel");
    if (!panel) {
        panel = document.createElement("aside");
        panel.id = "walk-panel"; panel.className = "walk-panel";
        document.body.append(panel);
    }
    panel.setAttribute("aria-label", tr("Guided walkthrough", "단계별 안내"));
    const last = index === steps.length - 1;
    panel.innerHTML = `<div aria-live="polite"><small>${tr("Walkthrough", "단계별 안내")} · ${index+1} / ${steps.length}</small><strong>${title}</strong><p>${copy}</p></div>
        <div class="walk-ctrl">${index ? `<button type="button" id="guide-back" class="plain">${tr("Back", "이전")}</button>` : ""}
        <button type="button" id="guide-next">${last ? tr("50-commit results", "50개 커밋 결과") : tr("Next step", "다음 단계")}</button>
        <button type="button" class="plain end" id="guide-end">${tr("Close", "닫기")}</button></div>`;
    $("guide-back")?.addEventListener("click", () => guideTo(index-1));
    $("guide-end").addEventListener("click", () => endGuide(true));
    $("guide-next").addEventListener("click", () => {
        if (last) { endGuide(); location.hash = "results"; }
        else guideTo(index+1);
    });
    if (refresh) return;
    $("guide-next").focus({preventScroll:true});
    const rect = target.getBoundingClientRect();
    const bottom = panel.getBoundingClientRect().top;
    if (rect.top < 12 || rect.bottom > bottom - 12) {
        const available = Math.max(0, bottom - 36 - rect.height);
        window.scrollBy({top:rect.top - 18 - Math.min(available/2, 80),
            behavior:reducedMotion.matches ? "instant" : "smooth"});
    }
}
document.addEventListener("keydown", event => {
    if (event.key === "Escape" && guideStep >= 0) endGuide(true);
});

function refreshTraceLanguage() {
    const patchOpen = root.querySelector(".patch")?.open;
    const rawOpen = root.querySelector(".raw")?.open;
    showTrace();
    root.querySelector(".patch").open = patchOpen;
    root.querySelector(".raw").open = rawOpen;
    if (guideStep >= 0) guideTo(guideStep, true);
}


const navLabels = {
    pipeline: ["Overview", "Overview"],
    presentation: ["CLI-37", "CLI-37"],
    trace: ["Witness replay", "Witness 재생"],
    model: ["Sol API", "Sol API"],
    qwen: ["Qwen", "Qwen"],
    results: ["50-commit results", "50커밋 결과"],
    feedback: ["History & feedback", "실행 이력과 피드백"],
};
const shellLabels = {
    skip: ["Skip to experiment", "실험으로 건너뛰기"],
};
let refreshViewLanguage;
let modelView;
let activeView;
let presentationView, pipelineView;

function persistLanguage(params) {
    const language = currentLanguage;
    if (language === entryLanguage) params.delete("lang");
    else params.set("lang", language);
}

function hashFor(view, params) {
    return "#" + view + (params.size ? "?" + params : "");
}

function setShellLanguage(language) {
    currentLanguage = language;
    document.documentElement.lang = language;
    root.lang = language;
    const i = language === "ko" ? 1 : 0;
    document.title = ["DeltaAgents · Mutation testing demo", "DeltaAgents · Mutation testing 데모"][i];
    for (const el of document.querySelectorAll("[data-shell-label]")) el.textContent = shellLabels[el.dataset.shellLabel][i];
    for (const a of document.querySelectorAll("[data-view]")) {
        a.textContent = navLabels[a.dataset.modelLink === "qwen" ? "qwen" : a.dataset.view][i];
        const params = new URLSearchParams();
        persistLanguage(params);
        if (a.dataset.modelLink) {
            params.set("model", a.dataset.modelLink);
            params.set("mode", "replay");
        }
        a.hash = hashFor(a.dataset.view, params);
    }
    const homeParams = new URLSearchParams();
    persistLanguage(homeParams);
    document.querySelector(".brand").hash = hashFor("pipeline", homeParams);
    document.querySelector(".brand").setAttribute("aria-label", ["DeltaAgents home", "DeltaAgents 홈"][i]);
    document.querySelector(".views").setAttribute("aria-label", ["Study views", "데모 화면"][i]);
    document.querySelector(".language-switch").setAttribute("aria-label", ["Language", "화면 언어"][i]);
    for (const button of document.querySelectorAll("[data-lang]")) {
        button.classList.toggle("selected-language", button.dataset.lang === language);
        button.setAttribute("aria-pressed", String(button.dataset.lang === language));
    }
}

function markActiveView(view, model) {
    for (const a of document.querySelectorAll("[data-view]")) {
        const active = a.dataset.view === view && (!a.dataset.modelLink || a.dataset.modelLink === model);
        if (active) a.setAttribute("aria-current", "page");
        else a.removeAttribute("aria-current");
    }
}

function navigate() {
    endGuide(); stopReplay(); stopStream();
    modelView = undefined;
    const [requested, query] = location.hash.slice(1).split("?");
    const params = new URLSearchParams(query);
    // A fresh Korean entry always wins over a previously saved English hash.
    const lang = entryLanguage === "ko" && (!activeView || currentLanguage === "ko") ? "ko" : params.get("lang");
    if (lang === "ko" || lang === "en") setShellLanguage(lang);
    const view = ["trace", "results", "feedback", "model", "presentation"].includes(requested) ? requested : "pipeline";
    activeView = view;
    document.body.dataset.activeView = view;
    document.querySelector(".views").hidden = view === "presentation" || view === "pipeline";
    markActiveView(view, params.get("model") === "qwen" ? "qwen" : "sol");
    if (view === "pipeline") {
        if (pipelineView) pipelineView();
        else pipelineView = renderPipeline(root, data.presentation, {tr, esc});
        refreshViewLanguage = pipelineView;
    } else if (view === "presentation") {
        if (presentationView) presentationView();
        else presentationView = renderPresentation(root, data.presentation, {
            live: data.live && location.protocol === "http:", tr, esc,
        });
        refreshViewLanguage = presentationView;
    } else if (view === "trace") {
        setupCase(data.cases.find(c => c.id === params.get("case")) || data.cases[0], params);
        showTrace();
        refreshViewLanguage = refreshTraceLanguage;
    } else if (view === "model") {
        modelView = renderModel(root, data.traces, params.get("model"), {
            live: data.live && location.protocol === "http:", providers: data.providers, apiModel: data.apiModel,
            mode: params.get("mode"),
            reflect(model, mode) {
                const next = new URLSearchParams({model, mode});
                persistLanguage(next);
                history.replaceState(null, "", hashFor("model", next));
                markActiveView("model", model);
            },
        });
        refreshViewLanguage = modelView.refreshLanguage;
    } else {
        refreshViewLanguage = renderStudy(root, data.cohort, view);
    }
    if (!lang && currentLanguage !== entryLanguage) {
        persistLanguage(params);
        history.replaceState(null, "", hashFor(view, params));
    }
}

let currentRunSeen;
let lastPolledModelView;
async function pollLiveRun() {
    try {
        const response = await fetch("/api/live/current", {cache: "no-store"});
        if (!response.ok) return;
        const {run} = await response.json();
        const firstPoll = currentRunSeen === undefined;
        const fresh = run && run.id !== currentRunSeen;
        currentRunSeen = run?.id ?? null;
        const enteredModel = modelView && modelView !== lastPolledModelView;
        lastPolledModelView = modelView;
        const shouldFollow = run && (firstPoll ? run.active
            : (fresh && run.source === "chat") || (enteredModel && run.active));
        const provider = data.providers?.[run?.model];
        if (activeView === "presentation" || activeView === "pipeline" || !shouldFollow || !provider) return;
        const params = new URLSearchParams({model: run.model, mode: "live"});
        persistLanguage(params);
        history.replaceState(null, "", hashFor("model", params));
        if (!modelView) { navigate(); window.scrollTo(0, 0); }
        else markActiveView("model", run.model);
        lastPolledModelView = modelView;
        modelView.follow(run);
    } catch {
        // A transient disconnect can recover on the next poll.
    } finally {
        window.setTimeout(pollLiveRun, 1000);
    }
}

for (const button of document.querySelectorAll("[data-lang]")) {
    button.addEventListener("click", () => {
        const lang = button.dataset.lang;

        setShellLanguage(lang);
        const [requested, query] = location.hash.slice(1).split("?");
        const params = new URLSearchParams(query);
        persistLanguage(params);
        const view = document.querySelector("[data-view][aria-current]").dataset.view;
        history.replaceState(null, "", hashFor(requested === view ? requested : view, params));
        refreshViewLanguage();
        button.focus({preventScroll:true});
    });
}
setShellLanguage(entryLanguage);
window.addEventListener("hashchange", () => {
    if (location.hash === "#content") { root.focus(); return; }
    navigate(); window.scrollTo(0,0);
});
navigate();
if (data.live && data.providers && location.protocol === "http:") pollLiveRun();
