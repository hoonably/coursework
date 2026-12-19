"use strict";

const $ = (id) => document.getElementById(id);
const escapeHtml = (value) => String(value)
  .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
  .replaceAll('"', "&quot;").replaceAll("'", "&#39;");

const scenarios = [
  {
    project: "Coreutils",
    summary: "cut에 --complement 옵션 추가",
    code: [
      ["plain", "int main (int argc, char **argv) {"],
      ["plain", "  /* … */"],
      ["mutant", '  while ((optc = getopt_long (argc, argv, "b:c:d:f:ns", longopts, NULL)) != -1)'],
      ["plain", "    switch (optc) {"],
      ["diff", "      case COMPLEMENT_OPTION:"],
      ["diff", "        complement = true;"],
      ["diff", "        break;"],
      ["plain", "      /* … */"],
      ["plain", "    }"],
      ["plain", "}"],
    ],
    input: "cut --complement -c 1  ‹ stdin: abc\\ndef\\n",
    feature: "새 옵션을 처리하려면 기존 옵션 루프에 진입해야 합니다.",
    tests: [
      ["cut/001 -c 1", "a\\nd\\n"],
      ["cut/017 -b 1", "a\\nd\\n"],
      ["cut/033 -f 1", "abc\\ndef\\n"],
      ["cut/005 -c 2-", "bc\\nef\\n"],
      ["cut/009 -c 1,3", "ac\\ndf\\n"],
      ["cut/021 -b 2-", "bc\\nef\\n"],
    ],
    featured: "bc\\nef\\n",
    feedback: {
      diagnosis: "일반 cut 입력은 변이에서 이미 이전 커밋부터 같은 차이를 냅니다. 새 커밋에서는 getopt_long 루프가 COMPLEMENT_OPTION 분기까지 도달해야 하므로, 루프 조건의 변이가 새 옵션 동작도 가릴 수 있습니다.",
      mutant: "새 옵션 분기까지 도달하는 데 필요한 루프 조건과 옵션 디스패치를 우선하세요. 이전 커밋에서 많이 검출된 변이에도 변경 경로에 닿는지 확인하세요.",
      test: "같은 입력으로 cut -c 1과 cut --complement -c 1을 짝지으세요. 첫 명령의 기대 출력은 a, d이고 두 번째는 bc, ef입니다. 새 옵션이 있는 쪽을 먼저 실행하고, 기본 명령을 대조군으로 쓰세요.",
    },
  },
  {
    project: "Commons CLI",
    summary: "짧은 옵션 이름과 =value 분리",
    code: [
      ["plain", "private void handleToken(String token) throws ParseException {"],
      ["plain", "    /* … */"],
      ["mutant", "    else if (currentOption != null && currentOption.acceptsArg() && isArgument(token))"],
      ["plain", "        currentOption.addValueForProcessing(/* … */);"],
      ["plain", "}"],
      ["plain", "private boolean isShortOption(String token) {"],
      ["removed", '    return token.startsWith("-") && /* … */;'],
      ["diff", '    if (!token.startsWith("-") || token.length() == 1) return false;'],
      ["diff", '    int pos = token.indexOf("=");'],
      ["diff", "    String optName = pos == -1 ? token.substring(1) : token.substring(1, pos);"],
      ["diff", "    return options.hasShortOption(optName);"],
      ["plain", "}"],
    ],
    input: "testStopBursting  ‹ token: -azc",
    feature: "옵션 이름을 해석하는 변경이 토큰 처리 분기에 영향을 줍니다.",
    testClass: "org.apache.commons.cli.DefaultParserTest",
    tests: [
      ["testSimpleShort", "단일 단축 옵션을 파싱합니다."],
      ["testSimpleLong", "긴 옵션 이름을 파싱합니다."],
      ["testMissingArg", "값이 필요한 옵션에 인자가 빠졌을 때 오류를 확인합니다."],
      ["testDoubleDash1", "이중 대시 뒤의 토큰을 처리하는 방식을 확인합니다."],
      ["testNegativeArgument", "음수 인자를 옵션과 구분합니다."],
      ["testOptionGroup", "옵션 그룹을 파싱합니다."],
    ],
    featured: "묶인 옵션에서 파싱을 중단해야 하는 지점을 확인합니다.",
    feedback: {
      diagnosis: "짧은 옵션 판별에 쓰는 키가 첫 글자에서 '=' 앞의 전체 이름으로 바뀌었습니다. 단일 옵션은 두 방식에서 같은 키가 나오지만, 묶음 토큰의 판별 결과는 달라질 수 있습니다. 이 결과가 handleToken에서 토큰을 인자로 소비할지 결정하는 데 쓰입니다.",
      mutant: "옵션 판별 결과를 사용하는 토큰 소비 분기를 우선하세요. 특히 현재 옵션의 인자 수용 여부와 토큰 분류를 결합하는 조건은 판별 결과가 바뀌면 함께 영향을 받습니다.",
      test: "같은 옵션 설정에서 -a와 -azc를 비교하고, 값이 있는 -a=value도 따로 확인하세요. 묶음의 처리 중단 위치와 남은 토큰이 인자로 전달되는지 확인하는 testStopBursting을 먼저 실행하세요.",
    },
  },
  {
    project: "Commons CSV",
    summary: "CSVPrinter 생성 시 선택적 헤더 출력",
    code: [
      ["plain", "public String[] getHeader() {"],
      ["mutant", "    return header != null ? header.clone() : null;"],
      ["plain", "}"],
      ["plain", "// CSVPrinter 생성자"],
      ["plain", "public CSVPrinter(final Appendable out, final CSVFormat format)"],
      ["diff", "    throws IOException {"],
      ["plain", "    /* … */"],
      ["diff", "    if (format.getHeader() != null) {"],
      ["diff", "        this.printRecord((Object[]) format.getHeader());"],
      ["diff", "    }"],
      ["plain", "}"],
    ],
    input: "CSVFormatTest#testFormat",
    feature: "새로 추가된 CSVPrinter 경로가 기존 getHeader()를 호출합니다.",
    testClass: "org.apache.commons.csv.CSVFormatTest",
    tests: [
      ["testEquals", "포맷 객체의 동등성을 확인합니다."],
      ["testWithDelimiter", "구분자를 설정한 포맷을 확인합니다."],
      ["testEqualsHeader", "헤더가 포맷 동등성 비교에 반영되는지 확인합니다."],
      ["testWithQuoteChar", "인용 문자를 설정한 포맷을 확인합니다."],
      ["testWithIgnoreEmptyLines", "빈 줄 무시 설정을 확인합니다."],
      ["testRFC4180", "RFC 4180 포맷의 기본 설정을 확인합니다."],
    ],
    featured: "CSVFormat이 프린터를 만들어 레코드를 포맷할 수 있는지 확인합니다.",
    feedback: {
      diagnosis: "CSVPrinter를 만드는 것만으로 이제 getHeader()가 호출됩니다. null 검사를 뒤집으면 헤더가 없을 때 null.clone() 경로에 들어가고, 헤더가 있을 때는 헤더가 빠질 수 있습니다. 같은 변이가 헤더 상태에 따라 다른 증상을 냅니다.",
      mutant: "새 호출을 따라가 getHeader()의 null 검사와 반환값을 사용하는 출력 분기를 우선하세요. 호출이 추가된 줄 밖에서도 반환 계약을 바꾸는 변이가 새 동작에 영향을 줄 수 있습니다.",
      test: "포맷 객체를 비교하는 테스트보다 프린터를 실제로 생성하는 testFormat을 먼저 실행하세요. 이어서 헤더가 없을 때 생성이 성공하는지, 헤더가 있을 때 첫 줄에 정확히 한 번 출력되는지 각각 확인하세요.",
    },
  },
].map((scenario, index) => ({ ...window.benchmarkCases[index], ...scenario }));

const stages = [
  ["◇", "Mutant Filtering", "Top K 변이 선별"],
  ["▤", "Test Filtering", "실행 · 예측 · 생략"],
  ["⟲", "Feedback", "실행 기록에서 피드백 생성"],
];

const state = {
  scenario: 0, stage: 0, adapted: false, candidate: "M1", test: null,
  completed: -1, running: false, timer: null,
};
const scenario = () => scenarios[state.scenario];
const topK = () => Number($("top-k").value);
const budget = () => Number($("budget").value);
const testLabel = (id) => id.split("#").at(-1);
const discoveryLabel = "commit-relevant mutant 발견";

function testIdentity(test) {
  const s = scenario();
  if (s.testClass) {
    const [className, method] = test.id.split("#");
    return { runner: "JUnit", label: className.split(".").at(-1) + "." + method + "()" };
  }
  const [number, ...args] = test.id.split(" ");
  return { runner: number, label: `cut ${args.join(" ")}` };
}

function rankMutants(adapted) {
  return [
    { id: "M1", label: `${scenario().mutant.original} → ${scenario().mutant.replacement}`, score: 74, aware: true, changesReachablePath: true },
    { id: "M2", label: "변경 파일의 다른 분기", score: 86, aware: true },
    { id: "M3", label: "기존 경계값 조건", score: 53, aware: false },
    { id: "M4", label: "별도 출력 경로", score: 28, aware: false },
  ].map((candidate) => ({
    ...candidate,
    score: candidate.score + (adapted && candidate.changesReachablePath ? 22 : 0),
  })).sort((a, b) => b.score - a.score);
}

function schedule(candidate, adapted) {
  const s = scenario();
  const changedPathTest = { id: s.test, expectation: s.featured, witness: true, exercisesChangedPath: true };
  const tests = s.tests.map(([name, expectation]) => ({
    id: s.testClass ? `${s.testClass}#${name}` : name,
    expectation,
    witness: false,
    existingDifference: candidate === "M1" && !s.testClass,
  }));
  if (candidate === "M1") tests.splice(2, 0, changedPathTest);
  if (adapted) {
    tests.sort((a, b) => Number(Boolean(b.exercisesChangedPath)) - Number(Boolean(a.exercisesChangedPath)));
  }
  return tests.slice(0, 6).map((test, index) => ({
    ...test,
    action: index < budget() ? "run" : index < 4 ? "predict" : "skip",
    rank: index + 1,
  }));
}

function summary(adapted) {
  const selected = rankMutants(adapted).slice(0, topK());
  const tests = selected.flatMap((candidate) => schedule(candidate.id, adapted));
  return {
    ran: tests.filter((test) => test.action === "run").length,
    predicted: tests.filter((test) => test.action === "predict").length,
    skipped: tests.filter((test) => test.action === "skip").length,
    found: Number(tests.some((test) => test.witness && test.action === "run")),
    rank: schedule("M1", adapted).find((test) => test.witness).rank,
    selected: selected.some((candidate) => candidate.id === "M1"),
  };
}

function renderControls() {
  const firstRender = !$("scenarios").children.length;
  if (firstRender) {
    $("scenarios").innerHTML = scenarios.map((s, i) =>
      `<button type="button" data-scenario="${i}">${s.project}</button>`).join("");
    $("pipeline").innerHTML = stages.map(([icon, title, description], i) =>
      `<button type="button" data-stage="${i}"><span class="agent-icon" aria-hidden="true">${icon}</span><span><strong>${title}</strong><small>${description}</small></span><span class="stage-status"></span></button>`).join("");
  }
  for (const button of $("scenarios").children) {
    button.setAttribute("aria-pressed", Number(button.dataset.scenario) === state.scenario);
    button.disabled = state.running;
  }
  for (const button of $("pipeline").children) {
    const index = Number(button.dataset.stage);
    const active = index === state.stage;
    button.setAttribute("aria-current", active ? "step" : "false");
    button.disabled = state.running || index > state.completed;
    button.classList.toggle("processing", state.running && active && index > state.completed);
    button.classList.toggle("complete", index <= state.completed);
    button.querySelector(".stage-status").textContent = index <= state.completed ? "완료"
      : active && state.running ? "처리 중" : "대기";
  }
  $("round-label").textContent = state.running ? `${stages[state.stage][1]} 실행 중`
    : state.adapted ? "피드백 적용 완료" : state.completed < 0 ? "실행 대기" : "첫 실행 완료";
  $("round-indicator").classList.toggle("adapted", state.adapted);
  $("advance").disabled = state.running;
  $("top-k").disabled = state.running;
  $("budget").disabled = state.running;
  $("reset").textContent = state.running ? "중지" : "초기화";
  $("advance").textContent = state.running ? "실행 중"
    : state.completed < 0 ? "파이프라인 실행"
    : state.adapted ? "다음 커밋에 적용" : "피드백 적용 후 재실행";
}

function renderInput() {
  const s = scenario();
  const [file] = s.mutant.file.split("/").slice(-1);
  const lines = s.code.map(([kind, line]) => {
    const marker = { plain: " ", diff: "+", removed: "−", mutant: "◆" }[kind];
    return `<span class="line ${kind}"><span aria-hidden="true">${marker}</span><code>${escapeHtml(line)}</code></span>`;
  }).join("");
  $("input").innerHTML = `
    <div class="panel-head"><span class="eyebrow">INPUT</span><h2 id="code-title">${s.summary}</h2>
      <div class="commit"><code>${s.parent.slice(0, 7)}</code> <span aria-label="에서">→</span> <code>${s.commit.slice(0, 7)}</code> <span>·</span> ${s.title}</div>
    </div>
    <div class="editor">
      <div class="file"><span>${file}${s.project === "Commons CSV" ? " · CSVPrinter.java" : ""}</span><span>코드 발췌</span></div>
      <div class="source" tabindex="0" aria-label="원본 코드에 표시한 커밋 diff와 변이">${lines}</div>
    </div>
    <div class="legend"><span><i class="commit-mark"></i> 커밋 변경</span><span><i class="mutant-mark"></i> 변이 지점 (M1)</span></div>
    <p class="input-note">${s.feature}</p>
    ${state.stage > 0 ? `<div class="test-input"><span>${state.stage === 1 ? "대표 테스트 입력" : "검토할 테스트 입력"}</span><code>${escapeHtml(s.input)}</code></div>` : ""}`;
}

function mutantOutput() {
  return `
    <p class="description">원본 코드와 커밋 diff를 바탕으로 후보를 정렬하고 상위 ${topK()}개를 전달합니다.</p>
    <ol class="ranking">${rankMutants(state.adapted).map((candidate, i) => `
      <li class="${i < topK() ? "chosen" : ""}">
        <span class="rank">${i + 1}</span>
        <div class="rank-body"><strong>${candidate.id} <span>${escapeHtml(candidate.label)}</span></strong>
          <span class="bar" aria-hidden="true"><i style="width:${candidate.score}%"></i></span></div>
        <span class="score" aria-label="점수 ${candidate.score}">${candidate.score}</span>
        <span class="tag">${i < topK() ? "선택" : "제외"}</span>
      </li>`).join("")}</ol>
    ${state.adapted ? '<p class="annotation">피드백으로 변경 경로와 연결된 M1의 우선순위를 높였습니다.</p>' : ""}`;
}

const actionLabels = { run: "실행", predict: "예측", skip: "생략" };

function testOutput() {
  const selected = rankMutants(state.adapted).slice(0, topK());
  if (!selected.some((candidate) => candidate.id === state.candidate)) state.candidate = selected[0].id;
  const tests = schedule(state.candidate, state.adapted);
  const inspected = tests.find((test) => test.id === state.test);
  const result = summary(state.adapted);
  return `
    <p class="description">상위 변이마다 테스트 ${budget()}개를 실행합니다. 상세 결과를 보려면 행을 선택하세요.</p>
    <div class="test-metrics" aria-label="선별된 변이 전체의 테스트 분류">
      <span><b>${result.ran}</b> 실행</span><span><b>${result.predicted}</b> 예측</span><span><b>${result.skipped}</b> 생략</span>
    </div>
    <div class="test-controls"><span>선택된 변이</span><div role="group" aria-label="선택된 변이">
      ${selected.map(({ id }) => `<button type="button" data-candidate="${id}" aria-pressed="${id === state.candidate}">${id}</button>`).join("")}
    </div></div>
    <div class="test-list">${tests.map((test, i) => {
      const identity = testIdentity(test);
      return `
      ${i === budget() ? '<div class="cutoff">여기까지 실행</div>' : ""}
      <button type="button" class="test-row" data-test="${escapeHtml(test.id)}" aria-expanded="${test.id === state.test}" aria-controls="case-${test.rank}">
        <span class="rank">${test.rank}</span><span class="test-identity"><small>${escapeHtml(identity.runner)}</small><code>${escapeHtml(identity.label)}</code></span>
        <span class="action ${test.action}">${actionLabels[test.action]}</span>
        <span class="test-result ${test.witness && test.action === "run" ? "discovery" : ""}">${testResult(test)}</span>
      </button>
      <div id="case-${test.rank}"${test === inspected ? "" : " hidden"}>${test === inspected ? testDetail(test) : ""}</div>`;
    }).join("")}</div>`;
}

function testResult(test) {
  if (test.action === "skip") return "미실행";
  if (test.action === "predict") return "신규 차이 없음 예상";
  if (test.witness) return discoveryLabel;
  return test.existingDifference ? "이전과 같은 차이" : "차이 미관측";
}

function testDetail(test) {
  const s = scenario();
  const invocation = s.testClass
    ? `<code>${escapeHtml(test.id)}</code>`
    : `<code>$ ${escapeHtml(testIdentity(test).label)}</code>`;
  const spec = `<dl class="test-spec">
      <dt>${s.testClass ? "테스트 메서드" : "명령"}</dt><dd>${invocation}</dd>
      ${s.testClass ? "" : '<dt>표준 입력</dt><dd><code>abc\\ndef\\n</code></dd>'}
      ${s.project === "Commons CLI" && test.witness ? '<dt>입력 토큰</dt><dd><code>-azc</code></dd>' : ""}
      <dt>${s.testClass ? "확인 항목" : "기대 표준 출력"}</dt><dd>${s.testClass ? escapeHtml(test.expectation) : `<code>${escapeHtml(test.expectation)}</code>`}</dd>
    </dl>`;
  if (test.witness && test.action === "run") {
    return `<div class="inspect">${spec}<strong>${discoveryLabel}</strong>${outcomeGrid(s)}<p>현재 변이의 결과가 현재 원본과 이전 변이 양쪽과 다릅니다.</p></div>`;
  }
  const explanations = {
    run: test.existingDifference ? "현재 변이의 결과가 이전 변이와 같습니다." : "이번 실행에서 원본과 변이 사이에 차이가 없었습니다.",
    predict: "이전과 같은 결과를 낼 것으로 예측했습니다.",
    skip: "실행과 결과 예측을 모두 생략했습니다.",
  };
  return `<div class="inspect">${spec}<p>${explanations[test.action]}</p></div>`;
}

function comparison(before, after) {
  return `
    <table class="comparison">
      <thead><tr><th scope="col">같은 커밋 · 같은 실행 횟수</th><th scope="col">적용 전</th><th scope="col">적용 후</th></tr></thead>
      <tbody>
        <tr><th scope="row">M1 변이 순위</th><td>#2</td><td>#1</td></tr>
        <tr><th scope="row">변이를 검출한 테스트 순위</th><td>${before.selected ? "#" + before.rank : "M1 제외"}</td><td>#${after.rank}</td></tr>
        <tr><th scope="row">실행한 변이–테스트 쌍</th><td>${before.ran}</td><td>${after.ran}</td></tr>
        <tr class="comparison-result"><th scope="row">${discoveryLabel}</th><td>${before.found} / 1</td><td>${after.found} / 1</td></tr>
      </tbody>
    </table>`;
}

function feedbackOutput() {
  const s = scenario();
  const before = summary(false);
  const after = summary(true);
  const reviewed = rankMutants(state.adapted).filter((c) => c.aware).map((c) => c.id).join(", ");
  const verdict = state.adapted && after.found > before.found
    ? "같은 수의 테스트를 실행해 commit-relevant mutant를 발견했습니다."
    : state.adapted ? "피드백 적용 전후 모두 commit-relevant mutant를 발견했습니다."
    : "피드백을 적용해 같은 커밋을 다시 실행할 수 있습니다.";
  return `
    <p class="description">Commit-aware 변이(${reviewed})의 코드와 테스트 모음, 실행 기록을 검토합니다.</p>
    <div class="feedback-note">
      <span class="feedback-icon" aria-hidden="true">⟲</span>
      <div><h3>이 변이가 커밋과 관련 있는 이유</h3><p>${s.feedback.diagnosis}</p></div>
    </div>
    <div class="feedback-rules">
      <article class="feedback-rule">
        <h3>다음 변이 선별 기준</h3>
        <p>${s.feedback.mutant}</p>
      </article>
      <article class="feedback-rule">
        <h3>다음 테스트 선별 기준</h3>
        <p>${s.feedback.test}</p>
      </article>
    </div>
    ${state.adapted ? comparison(before, after) : `<div class="test-metrics">
      <span><b>${before.ran}</b> 실행</span><span><b>${before.found} / 1</b> ${discoveryLabel}</span>
    </div>`}
    <p class="annotation">${verdict}</p>`;
}

function outcomeGrid(s) {
  const values = Object.values(s.outcomes);
  const fingerprints = [...new Set(values)];
  const labels = ["이전 원본", "이전 변이", "현재 원본", "현재 변이"];
  return `<div class="outcomes">${values.map((value, i) => {
    const display = value === "PASS" || value === "FAIL" ? value : "지문 " + "ABCD"[fingerprints.indexOf(value)];
    return `<div class="${i === 3 ? "witness" : ""}"><span>${labels[i]}</span><strong>${display}</strong></div>`;
  }).join("")}</div>`;
}

function pendingOutput() {
  if (!state.running) {
    return `<div class="pending"><strong>실행 대기</strong><p>선택한 커밋에서 상위 ${topK()}개 변이를 선별하고, 변이마다 테스트 ${budget()}개를 실행합니다.</p></div>`;
  }
  const tasks = [
    "커밋 diff와 변이 지점을 비교해 실행할 변이를 고르는 중",
    "테스트를 실행·예측·생략으로 분류하고 결과를 확인하는 중",
    "실행 결과를 검토해 다음 판단에 적용할 규칙을 만드는 중",
  ];
  return `<div class="pending"><strong>${tasks[state.stage]}</strong><div class="loading-bar" aria-hidden="true"></div></div>`;
}

function render(keepFocus) {
  renderControls();
  renderInput();
  const output = state.stage <= state.completed
    ? [mutantOutput, testOutput, feedbackOutput][state.stage]()
    : pendingOutput();
  $("output").innerHTML = `<div class="panel-head"><span class="eyebrow">OUTPUT</span><h2 id="output-title">${stages[state.stage][1]}</h2></div><div class="output-body">${output}</div>`;
  if (keepFocus) {
    const matching = Array.from($("output").querySelectorAll("button")).find((button) =>
      button.dataset[keepFocus.key] === keepFocus.value);
    matching?.focus({ preventScroll: true });
  }
  $("announcement").textContent = `${scenario().title}, ${stages[state.stage][1]}, ${$("round-label").textContent}`;
}

function resetStage() {
  clearTimeout(state.timer);
  Object.assign(state, { stage: 0, candidate: "M1", test: null, completed: -1, running: false, timer: null });
}

function startPipeline() {
  resetStage();
  state.running = true;
  runStage(0);
}

function runStage(index) {
  state.stage = index;
  render();
  state.timer = setTimeout(() => {
    state.completed = index;
    if (index === stages.length - 1) state.running = false;
    render();
    if (state.running) state.timer = setTimeout(() => runStage(index + 1), 700);
  }, [500, 800, 650][index]);
}

$("scenarios").addEventListener("click", (event) => {
  const button = event.target.closest("[data-scenario]");
  if (!button || state.running || Number(button.dataset.scenario) === state.scenario) return;
  Object.assign(state, { scenario: Number(button.dataset.scenario), adapted: false });
  resetStage();
  render();
});
$("pipeline").addEventListener("click", (event) => {
  const button = event.target.closest("[data-stage]");
  if (!button || state.running || Number(button.dataset.stage) > state.completed) return;
  state.stage = Number(button.dataset.stage);
  render();
});
for (const selector of ["top-k", "budget"]) {
  $(selector).addEventListener("change", () => {
    const rerun = state.completed >= 0;
    if (rerun) startPipeline();
    else render();
  });
}
$("output").addEventListener("click", (event) => {
  const button = event.target.closest("button");
  if (!button) return;
  if (button.dataset.candidate) {
    state.candidate = button.dataset.candidate;
    state.test = null;
    render({ key: "candidate", value: state.candidate });
  } else if (button.dataset.test) {
    const id = button.dataset.test;
    state.test = state.test === id ? null : id;
    render({ key: "test", value: id });
  }
});
$("advance").addEventListener("click", () => {
  if (state.running) return;
  if (state.completed >= 0) {
    if (state.adapted) state.scenario = (state.scenario + 1) % scenarios.length;
    else state.adapted = true;
  }
  startPipeline();
});
$("reset").addEventListener("click", () => {
  if (state.running) {
    state.adapted = false;
    resetStage();
    render();
    return;
  }
  state.adapted = false;
  $("top-k").value = "2";
  $("budget").value = "2";
  resetStage();
  render();
});

const themeRoot = document.documentElement;

function updateThemeButton() {
  const light = themeRoot.dataset.theme === "light";
  $("theme-label").textContent = light ? "다크 모드" : "라이트 모드";
}

$("theme-toggle").addEventListener("click", () => {
  const theme = themeRoot.dataset.theme === "light" ? "dark" : "light";
  themeRoot.dataset.theme = theme;
  updateThemeButton();
  try {
    localStorage.setItem("deltaagents-theme", theme);
  } catch {}
});

updateThemeButton();
render();
