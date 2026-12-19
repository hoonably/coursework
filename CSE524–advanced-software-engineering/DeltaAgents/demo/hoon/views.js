"use strict";
const exhibits = [
  [
    "메인 결과", "table2", "Table 2",
    "같은 실행 예산으로 얼마나 찾았을까?",
    "DeltaAgents와 GPT-6.2 Sol은 관련 mutant를 59개 중 40개 찾았습니다. ReMT는 8개를 찾았습니다.",
    "쌍 기준 발견율은 63.97%와 28.85%였습니다. 전체 20개 commit의 실행 시간은 각각 99.1초와 75.7초였습니다.",
  ],
  [
    "피드백", "table3", "Table 3",
    "피드백에 모든 실행 기록이 필요할까?",
    "첫 실행 2,578쌍 중 90개 witness만 보내도, 모든 기록을 보낸 경우와 같은 36개 관련 mutant를 찾았습니다.",
    "결과 기록의 토큰을 91.7% 줄였습니다. 이 비교에서는 모든 조건에 같은 첫 실행 결과를 사용했습니다.",
  ],
  [
    "커밋별 차이", "figure2", "Figure 2",
    "어떤 commit에서 관련 테스트를 더 많이 찾았을까?",
    "알려진 관련 쌍이 있는 13개 commit에서 DeltaAgents와 Sol은 ReMT보다 8개에서 앞서고 3개에서 동률, 2개에서 뒤졌습니다.",
    "두 점 사이의 간격이 각 commit의 쌍 기준 발견율 차이입니다.",
  ],
  [
    "기여 분석", "figure3", "Figure 3",
    "모델 간 차이는 어느 단계에서 컸을까?",
    "Sol과 Qwen이 실행한 관련 mutant 수는 52개와 49개였습니다. 둘 다 실행한 48개 중 다른 동작을 드러낸 테스트를 찾은 수는 37개와 15개였습니다.",
    "이 사례에서는 mutant를 고르는 단계보다 각 mutant의 테스트를 고르는 단계에서 차이가 더 컸습니다.",
  ],
  [
    "실험 범위", "table1", "Table 1",
    "세 프로젝트의 20개 commit을 비교했습니다.",
    "모든 방법에 같은 14,038쌍 실행 예산을 배정했습니다. 관련 mutant는 59개, 관련 mutant–test 쌍은 1,153개입니다.",
    "쌍 기준 발견율은 알려진 관련 쌍이 있는 13개 commit을 같은 비중으로 평균합니다.",
  ],
  [
    "전체 흐름", "figure1", "Figure 1",
    "Commit에서 관련 mutant와 테스트를 어떻게 찾을까?",
    "Mutant Filtering은 실행할 mutant를 고르고, Test Filtering은 관련 테스트의 실행 여부를 정합니다.",
    "Feedback Agent는 이전 실행에서 관측된 차이를 이용해 두 순위를 갱신하는 데 필요한 정보를 추립니다.",
  ],
];
let exhibit = 0;
function results() {
  const [_, key, label, title, desc, note] = exhibits[exhibit];
  $("results").innerHTML =
    tabs(
      exhibits.map((x) => x[0]),
      exhibit,
      "result",
    ) +
    headline(title, desc) +
    '<figure class="paper ' +
    key +
    '"><button data-zoom aria-label="' +
    label +
    ' 확대"><img src="' +
    (window.paperImages?.[key] || "results/" + key + ".png") +
    '" alt="' +
    esc(label + " · " + title + " " + desc) +
    '">' +
    icon("expand") +
    "</button><figcaption><strong>" +
    label +
    "</strong> " +
    note +
    "</figcaption></figure>";
}
const names = {
  "live-mutants0": "Mutant Agent",
  "live-tests0": "Test Agent",
  probe: "Round 1 · 빌드와 실행",
  review: "Feedback Agent",
  mutants1: "Mutant Agent · 재정렬",
  tests1: "Test Agent · 재정렬",
  run: "Round 2 · 추가 실행",
};
function api() {
  if ($("runlog")) return;
  const c = cases[2];
  $("api").innerHTML =
    headline("Coreutils-21의 저장된 API 응답", "두 라운드에 사용한 모델 응답과 실제 테스트 실행 기록입니다.") +
    '<div class="runner"><div><h2>cut.c · 520쌍</h2><p>첫 93쌍에서 witness 4개, 다음 427쌍에서 90개를 찾았습니다.</p></div>' +
    '<button id="launch" type="button" disabled>' +
    icon("play") +
    "실제 API 실행</button></div>" +
    '<div id="status" role="status">API 호출이 비활성화되어 있습니다. 아래에서 저장된 기록을 볼 수 있습니다.</div>' +
    '<div id="runlog">' +
    Object.entries(names)
      .map(
        ([id, label], i) =>
          '<article id="' +
          id +
          '"><div><b>' +
          (i + 1) +
          "</b><h3>" +
          label +
          "</h3><span></span></div><pre hidden></pre></article>",
      )
      .join("") +
    '</div><div id="liveEnd"></div>';
  c.calls.forEach((r) => {
    const el = $(r.name);
    el.querySelector("span").textContent = n(r.tokens) + " tokens · " + seconds(r.seconds);
    const pre = el.querySelector("pre");
    pre.hidden = false;
    pre.textContent = JSON.stringify(r.answer);
  });
  c.stages.forEach((s, i) => {
    $(i ? "run" : "probe").querySelector("span").textContent =
      s.rows.length + "쌍 · witness " + hits(s.rows).length + "개 · " + seconds(s.seconds);
  });
  $("liveEnd").innerHTML =
    headline("두 라운드의 결과", "저장된 순위와 실행 기록을 기준으로 계산했습니다.") + outcome(c);
}
function render() {
  const active = view === "overview" ? oi : ri,
    labels = view === "overview" ? overviewSteps : replaySteps;
  document.querySelectorAll("[data-view]").forEach((el) => {
    if (el.dataset.view === view) el.setAttribute("aria-current", "page");
    else el.removeAttribute("aria-current");
    $(el.dataset.view).hidden = el.dataset.view !== view;
  });
  const pager = $("pager");
  pager.parentElement.hidden = !["overview", "replay"].includes(view);
  document.body.classList.toggle("guided", !pager.parentElement.hidden);
  const last = active === labels.length - 1;
  pager.innerHTML =
    '<button data-move="-1" ' +
    (active === 0 ? "disabled" : "") +
    ">" +
    icon("prev") +
    "이전</button>" +
    tabs(
      labels.map((s, i) => "<span>" + (i + 1) + "</span>" + s),
      active,
      "step",
    ) +
    '<button data-move="1" class="primary" ' +
    (last ? "disabled" : "") +
    ">" +
    (last ? "완료" + icon("check") : "다음" + icon("next")) +
    "</button>";
  ({ overview, replay, api, results })[view]();
  window.scrollTo(0, 0);
}
function move(to) {
  if (view === "overview") oi = Math.min(overviewSteps.length - 1, Math.max(0, to));
  if (view === "replay") {
    ri = Math.min(replaySteps.length - 1, Math.max(0, to));
    selected = ri === 2 ? cases[ci].stages[0].rows.findIndex((r) => r[3]) : 0;
  }
  render();
}
document.addEventListener("click", (e) => {
  const button = e.target.closest("button");
  if (!button) return;
  const d = button.dataset;
  if (d.view) {
    view = d.view;
    render();
  }
  if (d.step != null) move(+d.step);
  if (d.move) move((view === "overview" ? oi : ri) + Number(d.move));
  if (d.case != null) {
    ci = +d.case;
    move(0);
  }
  if (d.result != null) {
    exhibit = +d.result;
    render();
  }
  if (d.pair != null) {
    selected = +d.pair;
    const old = scrollY;
    replay({ pairOnly: true });
    $("replay").querySelector(`.grid button[data-pair="${selected}"]`)?.focus({ preventScroll: true });
    window.scrollTo(0, old);
  }
  if (d.zoom != null) {
    $("zoom-image").replaceChildren(button.querySelector("img").cloneNode());
    $("zoom").showModal();
  }
});
document.addEventListener("keydown", (e) => {
  if (e.altKey || e.metaKey || e.ctrlKey || $("zoom").open || !["ArrowLeft", "ArrowRight"].includes(e.key))
    return;
  const dir = e.key === "ArrowLeft" ? -1 : 1;
  if (view === "results") {
    exhibit = Math.max(0, Math.min(exhibits.length - 1, exhibit + dir));
    render();
  }
  if (view === "overview" || view === "replay") move((view === "overview" ? oi : ri) + dir);
});
render();
