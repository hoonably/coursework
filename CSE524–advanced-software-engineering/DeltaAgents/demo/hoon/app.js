"use strict";
const $ = (id) => document.getElementById(id);
const esc = (s) =>
  String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
const n = (value) => value.toLocaleString("en-US");
const seconds = (value) => value.toFixed(2) + "초";
const sum = (xs) => xs.reduce((a, b) => a + b, 0);
const hits = (rows) => rows.filter((r) => r[3]);
const valid = (code) => !code.includes("?");
const kill = (code) => valid(code) && code[2] !== code[3];
const glyphs = {
  next: "M4 12h16m-6-6 6 6-6 6",
  prev: "M20 12H4m6-6-6 6 6 6",
  rank: "M4 5h16M4 12h12M4 19h8",
  feedback: "M20 12a8 8 0 1 1-2-5M18 2v5h-5M8 12l3 3 5-6",
  play: "M6 4l13 8L6 20Z",
  pause: "M8 4v16m8-16v16",
  loop: "M5 7h12a4 4 0 0 1 0 8H5m5 5-5-5 5-5",
  terminal: "m4 6 6 6-6 6m9 0h7",
  check: "m4 12 5 5L20 6",
  expand: "M14 4h6v6M4 14v6h6M20 4l-6 6M4 20l6-6",
  grid: "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
};
const icon = (k) => '<svg aria-hidden="true" viewBox="0 0 24 24"><path d="' + glyphs[k] + '"/></svg>';
const notes = {
  "Cli-37": {
    name: "Commons CLI",
    id: "37",
    file: "DefaultParser.java",
    title: "옵션 이름을 어디까지 읽을까?",
    desc: "기존 코드는 하이픈 다음 한 글자만 확인했습니다. 수정 후에는 등호 앞의 이름 전체를 확인합니다.",
    minus: "token.substring(1, 2)",
    plus: "pos == -1 ? token.substring(1) : token.substring(1, pos)",
    effect: "인자를 현재 옵션에 붙일지 판단하는 마지막 AND를 OR로 바꿉니다.",
    story:
      "M16은 9위에서 1위로 올랐습니다. 첫 라운드에서 4개 mutant의 witness를 찾았고, 두 번째 라운드에서 추가 발견은 없었습니다.",
  },
  "Csv-16": {
    name: "Commons CSV",
    id: "16",
    file: "CSVParser.java",
    title: "iterator를 다시 요청하면 어디서 읽을까?",
    desc: "호출할 때마다 iterator를 새로 만들던 코드가 같은 객체를 돌려주도록 바뀌었습니다.",
    minus: "return new Iterator<CSVRecord>() {",
    plus: "return csvRecordIterator;",
    effect: "마지막 빈 필드를 건너뛰는 조건에서 첫 AND를 OR로 바꿉니다.",
    story:
      "부모에서는 183개 테스트 중 하나도 M7을 죽이지 못했습니다. 이번에는 첫 13개 witness를 바탕으로 M7의 남은 테스트 169개를 실행해 34개를 더 찾았습니다.",
  },
  21: {
    name: "Coreutils",
    id: "21",
    file: "cut.c",
    title: "범위의 끝을 생략한 것과 0은 같을까?",
    desc: "cut은 숫자 값이 0인지 확인하던 자리에, 오른쪽 끝을 직접 입력했는지 기록하는 변수를 사용합니다.",
    minus: "if (value == 0)",
    plus: "if (!rhs_specified)",
    effect: "범위를 읽는 조건에서 문자열 끝을 확인하는 연산자를 뒤집습니다.",
    story:
      "M25는 모델의 두 번째 상위 40개 목록에서 빠졌습니다. 하지만 스케줄러가 첫 라운드의 성공 기록을 유지해 M25에 102개 테스트를 더 배정했습니다.",
  },
};
const overviewSteps = ["순위 결정", "첫 실행", "선택적 피드백", "재배정"];
const replaySteps = ["코드 변경", "초기 순위", "첫 실행", "피드백", "재배정", "결과"];
let view = "overview",
  oi = 0,
  ri = 0,
  ci = 0,
  selected = 0;
const headline = (title, desc, extra = "") =>
  '<div class="headline"><div><h1>' + title + "</h1><p>" + desc + "</p></div>" + extra + "</div>";
const panelHead = (ic, title) => "<h2>" + icon(ic) + title + "</h2>";
function overview() {
  const data = [
    [
      "어떤 mutant에 어떤 테스트를 실행할까?",
      "같은 commit을 두 Agent가 따로 읽습니다. 한쪽은 변경의 영향을 받을 mutant를, 다른 쪽은 그 영향을 드러낼 테스트를 고릅니다.",
    ],
    [
      "먼저 조금씩 실행해 봅니다.",
      "스케줄러가 두 순위와 부모 실행 기록을 결합해 여러 mutant에 기회를 줍니다. 아래 점은 Coreutils-21에서 실제로 실행한 첫 93쌍입니다.",
    ],
    [
      "모델에는 무엇을 다시 보여줄까?",
      "현재 mutant를 죽이면서, 같은 mutant의 부모 실행과 결과가 달라진 쌍을 witness라고 합니다. 이 쌍만 Feedback Agent에 보냅니다.",
    ],
    [
      "모델은 성공 사례를, 스케줄러는 모든 시도를 봅니다.",
      "두 Agent가 조언을 받아 순위를 다시 매깁니다. 스케줄러는 첫 순위와 새 순위, 모든 시도 기록으로 아직 실행하지 않은 쌍에 남은 예산을 배정합니다.",
    ],
  ][oi];
  const c = cases[2],
    p = c.stages[0].rows;
  const top = (name, i, prefix) =>
    '<div class="order"><strong>' +
    name +
    " Agent</strong><div>" +
    c.calls[i + (oi === 3 ? 3 : 0)].answer.top
      .slice(0, 4)
      .map((v, k) => '<code style="--i:' + k + '">' + prefix + v + "</code>")
      .join("") +
    "</div></div>";
  $("overview").innerHTML =
    headline(...data) +
    '<div class="flow step' +
    oi +
    '"><div class="return">' +
    icon("loop") +
    "<span>Feedback으로 두 순위 갱신</span></div>" +
    "<article>" +
    panelHead("rank", oi === 3 ? "수정된 순위" : "두 개의 순위") +
    "<p>Coreutils-21 · cut.c</p>" +
    top("Mutant", 0, "M") +
    top("Test", 1, "T") +
    "</article>" +
    '<div class="arrow">' +
    icon("next") +
    "</div><article>" +
    panelHead("grid", "Round 1") +
    '<p>한 칸은 mutant와 테스트 한 쌍</p><div class="mosaic">' +
    p.map((r, i) => '<i class="' + (r[3] ? "gold" : "") + '" style="--i:' + i + '"></i>').join("") +
    "</div><strong>" +
    (oi === 0 ? "93쌍 실행 예정" : "93쌍 중 <em>4개 witness</em>") +
    "</strong></article>" +
    '<div class="arrow">' +
    icon("next") +
    "</div><article>" +
    panelHead("feedback", "Feedback Agent") +
    "<p>같은 테스트 T75로 비교</p>" +
    ["ABAB", "ABAD"]
      .map(
        (code, i) =>
          '<div class="example"><code>M' +
          (i ? 25 : 23) +
          "</code>" +
          letters(code) +
          "<b>" +
          (i ? "전달" : "제외") +
          "</b></div>",
      )
      .join("") +
    "<small>부모 원본·mutant → 현재 원본·mutant</small></article>" +
    '<div class="branch"><span>부모 기록 + 두 순위</span><span>전체 93쌍</span><span>4쌍만 전달</span></div>' +
    '<div class="scheduler">' +
    panelHead("terminal", "Scheduler") +
    "<span>성공과 실패를 모두 반영</span>" +
    icon("next") +
    "<b>Round 2</b><strong>새로운 427쌍" +
    (oi === 3 ? "에서 witness 90개 추가" : "") +
    "</strong></div></div>" +
    '<p class="aside">' +
    [
      "M과 T 뒤 숫자는 후보 ID입니다. 각 Agent의 상위 네 후보를 순위대로 표시했습니다.",
      "이 중 4쌍에서 달라진 동작이 확인됩니다. 다음 단계에서 두 결과를 비교합니다.",
      "같은 문자는 같은 출력입니다. M23은 두 버전 모두 B로 같지만, M25는 B에서 D로 바뀌었습니다.",
      "20개 commit 전체에서는 첫 2,578쌍 중 90개만 모델에 전달했습니다. 나머지 11,460쌍에서 witness 513개를 추가로 찾았습니다.",
    ][oi] +
    "</p>";
}
function letters(code) {
  return (
    '<span class="letters">' +
    Array.from(
      code,
      (ch, i) =>
        (i === 2 ? icon("next") : "") +
        '<b class="letter ' +
        (i % 2 ? "mut " : "") +
        (ch === "D" ? "diff" : "") +
        '">' +
        ch +
        "</b>",
    ).join("") +
    "</span>"
  );
}
function tabs(labels, active, key) {
  return (
    '<div class="tabs">' +
    labels
      .map(
        (t, i) =>
          "<button data-" + key + '="' + i + '" aria-pressed="' + (active === i) + '">' + t + "</button>",
      )
      .join("") +
    "</div>"
  );
}
function mutation(c, m) {
  const v = c.mutants[m];
  return (
    '<div class="code"><div>' +
    esc(v.file) +
    " · " +
    esc(v.function) +
    "() · L" +
    v.line +
    " · M" +
    m +
    "</div><pre>" +
    esc(v.before) +
    "<del>" +
    esc(v.old) +
    "</del> <ins>" +
    esc(v.new) +
    "</ins>" +
    esc(v.after) +
    "</pre></div>"
  );
}
function titleBar(c) {
  const a = notes[c.key];
  return (
    '<div class="toolbar">' +
    tabs(
      cases.map((d) => notes[d.key].name),
      ci,
      "case",
    ) +
    "<span>" +
    a.name +
    "-" +
    a.id +
    " · 저장된 실행 · " +
    n(sum(c.stages.map((s) => s.rows.length))) +
    "쌍</span></div>"
  );
}
function visibleRanks(list, focus) {
  const short = list.slice(0, 5);
  if (!short.includes(focus)) short.push(focus);
  return short;
}
function topRanks(c, j, focus) {
  const list = c.calls[j].answer.top,
    mutants = j === 0 || j === 3;

  return (
    '<article class="ranking">' +
    panelHead("rank", mutants ? "Mutant Agent" : "Test Agent") +
    "<p>" +
    (mutants
      ? c.eligible + "개 후보 · 부모 kill 수와 주변 코드"
      : c.tests.length + "개 테스트 · 코드와 실행 인자") +
    "</p>" +
    '<div class="rank-list">' +
    visibleRanks(list, focus)
      .map((i) => {
        const m = c.mutants[i],
          idx = list.indexOf(i);
        return (
          '<div class="rank ' +
          (i === focus ? "focus" : "") +
          '" data-rank-id="' + i + '"><span>' +
          (idx < 0 ? "—" : idx + 1) +
          "</span><code>" +
          (mutants ? "M" : "T") +
          i +
          "</code><span>" +
          esc(mutants ? m.function + "() · L" + m.line + "　" + m.old + " → " + m.new : c.tests[i]) +
          "</span></div>"
        );
      })
      .join("") +
    "</div></article>"
  );
}
function probeView(c, s, index) {
  const rows = c.stages[s].rows,
    r = rows[index],
    [m, t, code] = r,
    matched = hits(rows).length;
  let start = Math.floor(index / 100) * 100;
  return (
    '<div class="split"><article>' +
    panelHead("grid", "Round " + (s + 1) + " · " + n(rows.length) + "쌍") +
    '<p>실행 순서대로 표시한 결과입니다. 칸을 선택해 비교하세요.</p><div class="grid">' +
    rows
      .slice(start, start + 100)
      .map(
        ([a, b, k, h], i) =>
          '<button data-pair="' +
          (i + start) +
          '" class="' +
          (h ? "hit" : !valid(k) ? "miss" : kill(k) ? "kill" : "") +
          '" aria-label="M' +
          a +
          " T" +
          b +
          " " +
          k +
          '" aria-pressed="' +
          (i + start === index) +
          '"></button>',
      )
      .join("") +
    "</div>" +
    '<div class="legend"><span>생존</span><span class="kill">kill만</span><span class="hit">witness ' +
    matched +
    '개</span><span class="miss">미관측</span></div>' +
    '<div class="paging"><button data-pair="' +
    (start - 100) +
    '" ' +
    (start === 0 ? "disabled" : "") +
    ">" +
    icon("prev") +
    "</button><span>" +
    (start + 1) +
    "–" +
    Math.min(rows.length, start + 100) +
    " / " +
    n(rows.length) +
    '</span><button data-pair="' +
    (start + 100) +
    '" ' +
    (start + 100 >= rows.length ? "disabled" : "") +
    ">" +
    icon("next") +
    "</button></div></article>" +
    "<article>" +
    panelHead("terminal", "M" + m + " × T" + t) +
    '<p class="test">' +
    esc(c.tests[t]) +
    "</p>" +
    mutation(c, m) +
    '<div class="compare"><div><small>부모</small><small>현재</small></div>' +
    letters(code) +
    '</div><p class="verdict">' +
    (!valid(code)
      ? "결과가 불완전해 witness로 세지 않습니다."
      : r[3]
        ? "Witness입니다. 현재 원본과 다르고, 부모 mutant와도 다릅니다."
        : kill(code)
          ? "현재 원본과 다르지만 부모 mutant와 출력이 같습니다."
          : "현재 원본과 출력이 같아 mutant가 살아남았습니다.") +
    '</p><div class="jump">' +
    (s ? "" : tabsForPair(rows, t)) +
    "</div></article></div>"
  );
}
function tabsForPair(rows, t) {
  const link = (fn, label) => {
    let i = rows.findIndex((r) => r[1] === t && fn(r));
    if (i < 0) i = rows.findIndex(fn);
    return i < 0 ? "" : '<button data-pair="' + i + '">' + label + "</button>";
  };
  return link((r) => r[2] === "ABAB", "kill만 된 쌍") + link((r) => r[3], "witness 보기");
}
function outcome(c) {
  const [a, b] = c.stages.map((s) => s.rows),
    all = a.concat(b),
    h = hits(all),
    base = hits(a).length;
  return (
    '<div class="outcome"><div><h2>찾은 witness</h2><div class="equation">' +
    base +
    " <span>+</span> " +
    hits(b).length +
    " <span>=</span> <em>" +
    h.length +
    "</em> <small>/ " +
    c.known +
    '</small></div><div class="bar"><i style="width:' +
    (base / c.known) * 100 +
    '%"></i><i style="width:' +
    (hits(b).length / c.known) * 100 +
    '%"></i></div><div class="legend"><span class="kill">Round 1</span><span class="hit">Round 2</span></div></div><dl>' +
    [
      ["관련 mutant", new Set(h.map((r) => r[0])).size + "개"],
      ["Witness recall", ((h.length / c.known) * 100).toFixed(1) + "%"],
      ["실행 예산", n(all.length) + "쌍"],
      ["유효한 관측", n(all.filter((r) => valid(r[2])).length) + "쌍"],
      ["모델 5회 합계", seconds(sum(c.calls.map((a) => a.seconds)))],
      ["빌드·테스트 합계", seconds(sum(c.stages.map((a) => a.seconds)))],
    ]
      .map(([k, v]) => "<div><dt>" + k + "</dt><dd>" + v + "</dd></div>")
      .join("") +
    "</dl></div>"
  );
}
// Motion follows the recorded order. Navigation stays under the presenter's control.
function animateReplay(root, c, focus, pairOnly) {
  if (!Element.prototype.animate || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const enter = [{ opacity: 0.25, transform: "translateY(6px)" }, { opacity: 1, transform: "none" }];
  const wipe = [{ clipPath: "inset(0 100% 0 0)" }, { clipPath: "inset(0 0 0 0)" }];
  const highlight = [
    { boxShadow: "inset 0 0 0 1px transparent" },
    { boxShadow: "inset 0 0 0 2px var(--accent)", offset: 0.42 },
    { boxShadow: "inset 0 0 0 1px transparent" },
  ];
  const play = (node, frames, duration, delay = 0) =>
    node?.animate(frames, { duration, delay, easing: "cubic-bezier(.16,1,.3,1)", fill: "backwards" });
  const sequence = (selector, frames, duration, delay = 0, gap = 0, limit = Infinity) =>
    Array.from(root.querySelectorAll(selector)).slice(0, limit).forEach(
      (node, i) => play(node, frames, duration, delay + i * gap),
    );

  if (pairOnly || ri === 2) {
    const scope = ri === 5 ? "#second " : "";
    const delay = pairOnly ? 0 : 250;
    if (!pairOnly) {
      // Sweep through the real execution order. Witness cells resolve after the sweep.
      root.querySelectorAll(".grid [data-pair]").forEach((cell, i) => {
        play(cell, [{ opacity: 0.16, transform: "scale(.76)" }, { opacity: 1, transform: "none" }],
          240, i * 3 + (cell.classList.contains("hit") ? 95 : 0));
      });
    }
    sequence(scope + ".compare .letter", enter, 220, delay, 65);
    sequence(scope + ".verdict", enter, 230, delay + 260);
    return;
  }

  switch (ri) {
    case 0:
      sequence(".patch code", wipe, 380, 0, 135);
      sequence(".code del, .code ins", highlight, 550, 360, 110);
      break;
    case 1:
      sequence(".rank", enter, 285, 0, 32);
      sequence(".rank.focus", highlight, 480, 360);
      break;
    case 3:
      sequence(".evidence > div", enter, 250, 0, 36, 9);
      sequence(".advice h3, .advice p", enter, 240, 270, 44);
      break;
    case 4: {
      const before = visibleRanks(c.calls[0].answer.top, focus);
      const rows = [...root.querySelectorAll(".rank-list .rank")];
      const positions = rows.map((row) => row.offsetTop);
      rows.forEach((row, i) => {
        const old = before.indexOf(Number(row.dataset.rankId));
        if (old === -1) play(row, enter, 260, 130);
        else if (old !== i) {
          play(row, [{ transform: `translateY(${positions[old] - positions[i]}px)` },
            { transform: "none" }], 490);
          play(row.firstElementChild, [{ opacity: 0 }, { opacity: 1 }], 150, 325);
        }
      });
      sequence(".split dl > div", enter, 230, 250, 43);
      sequence(".split dl > div:last-child", highlight, 440, 440);
      break;
    }
    case 5: {
      const bars = root.querySelectorAll(".outcome .bar i");
      const grow = [{ transform: "scaleX(0)" }, { transform: "scaleX(1)" }];
      play(bars[0], grow, 320);
      play(bars[1], grow, 435, 270);
      sequence(".equation em", highlight, 410, 430);
      break;
    }
  }
}
function replay({ pairOnly = false } = {}) {
  const c = cases[ci],
    a = notes[c.key],
    rows = c.stages[0].rows,
    w = hits(rows),
    [m, t] = w[0],
    mRows = rows.filter((r) => r[0] === m),
    count = hits(mRows).length;
  const trials = mRows.filter((r) => valid(r[2])).length;
  const first = c.calls[0].answer.top.indexOf(m) + 1,
    second = c.calls[3].answer.top.indexOf(m) + 1;
  const feedback = c.calls[2].answer;
  let html = titleBar(c);
  if (ri === 0)
    html +=
      headline(a.title, a.desc) +
      '<div class="split"><article>' +
      panelHead("terminal", "개발자의 변경") +
      "<p>" +
      a.file +
      '</p><div class="patch"><code>− ' +
      esc(a.minus) +
      "</code><code>+ " +
      esc(a.plus) +
      "</code></div><details><summary>실제 diff 보기</summary><pre>" +
      esc(c.patch) +
      "</pre></details></article><article>" +
      panelHead("rank", "테스트용 mutant M" + m) +
      "<p>" +
      a.effect +
      "</p>" +
      mutation(c, m) +
      "<p>부모와 현재 버전의 같은 위치에 이 변경을 각각 적용합니다.</p></article></div>";
  if (ri === 1)
    html +=
      headline(
        "두 Agent가 독립적으로 순위를 매깁니다.",
        "강조한 M" +
          m +
          "와 T" +
          t +
          "를 따라갑니다. 스케줄러가 부모 기록을 반영해 첫 " +
          rows.length +
          "쌍을 정하므로 모델 순위와 실행 순서는 다를 수 있습니다.",
      ) +
      '<div class="split">' +
      topRanks(c, 0, m) +
      topRanks(c, 1, t) +
      "</div>";
  if (ri === 2)
    html +=
      headline(
        "두 버전의 출력을 나란히 비교합니다.",
        "부모와 현재 버전에서 각각 원본과 mutant를 실행합니다. 같은 문자는 같은 출력, ?는 관측하지 못한 값입니다.",
      ) + probeView(c, 0, selected);
  if (ri === 3)
    html +=
      headline(
        "첫 " + rows.length + "쌍 중 " + w.length + "쌍만 모델에 전달합니다.",
        [
          "옵션 이름의 첫 글자와 전체 이름을 구분하는 테스트에 집중하라는 조언입니다. 아래는 모델에 보낸 증거와 실제 답변입니다.",
          "기존 테스트에서 한 번도 죽지 않은 M7이 첫 실행에서 13번 드러났습니다. 모델은 iterator를 다시 요청하는 테스트에 주목합니다.",
          "모델은 겹치는 범위 2-4,3-5에서 성공한 두 테스트를 짚었습니다. 다른 경계와 구분자를 가진 입력도 살펴보라고 제안합니다.",
        ][ci],
      ) +
      '<div class="split"><article>' +
      panelHead("grid", "전달한 witness") +
      '<div class="evidence">' +
      w
        .map(
          ([u, v, k]) =>
            "<div><code>M" +
            u +
            " × T" +
            v +
            "</code>" +
            letters(k) +
            "<small>" +
            esc(c.tests[v]) +
            "</small></div>",
        )
        .join("") +
      "</div></article><article>" +
      panelHead("feedback", "Feedback Agent의 실제 응답") +
      '<div class="advice">' +
      ["mutants", "tests"]
        .map(
          (key) =>
            "<h3>" +
            (key === "mutants" ? "Mutant" : "Test") +
            ' Agent</h3><p lang="en">' +
            esc(feedback[key]) +
            "</p>",
        )
        .join("") +
      "</div></article></div>";
  if (ri === 4)
    html +=
      headline(
        "모델 순위와 실행 기록을 함께 봅니다.",
        ci === 2
          ? "모델이 M25의 순위를 낮췄어도, 처음 실행한 두 테스트가 모두 witness였습니다. 스케줄러는 이 기록을 별도로 반영합니다."
          : "모델이 다시 매긴 순위에 실제 성공 횟수와 시도 횟수를 반영합니다. 이미 실행한 쌍은 다시 고르지 않습니다.",
      ) +
      '<div class="split">' +
      topRanks(c, 3, m) +
      "<article>" +
      panelHead("terminal", "Scheduler · M" + m) +
      "<dl>" +
      [
        ["모델 순위", first + "위 → " + (second ? second + "위" : "상위 40개 밖")],
        ["첫 시도 중 witness", count + " / " + trials],
        [
          "관측 점수",
          "11 + 6 × " +
            count +
            " / " +
            (trials + 1) +
            " = " +
            Number((11 + (6 * count) / (1 + trials)).toFixed(2)),
        ],
        [
          "테스트 T" + t + " 순위",
          c.calls[1].answer.top.indexOf(t) +
            1 +
            "위 → " +
            (c.calls[4].answer.top.includes(t)
              ? c.calls[4].answer.top.indexOf(t) + 1 + "위"
              : "상위 40개 밖"),
        ],
        ["M" + m + "에 추가 배정", c.stages[1].rows.filter((r) => r[0] === m).length + "쌍"],
      ]
        .map(([k, v]) => "<div><dt>" + k + "</dt><dd>" + v + "</dd></div>")
        .join("") +
      "</dl><p>첫 순위 점수 45%와 새 점수 55%를 합친 뒤, 부모 kill 비율과 관측 점수를 더합니다.</p></article></div>";
  if (ri === 5)
    html +=
      headline("두 라운드에서 무엇을 찾았을까?", a.story) +
      outcome(c) +
      '<details id="second"><summary>Round 2의 실제 실행 목록</summary>' +
      probeView(c, 1, selected) +
      "</details>";
  if ([1, 4, 5].includes(ri))
    html +=
      "<details><summary>모델 응답과 호출별 시간</summary>" +
      c.calls
        .slice(0, ri === 1 ? 2 : 5)
        .map(
          (r) =>
            "<h3>" +
            r.name +
            " · " +
            seconds(r.seconds) +
            " · " +
            n(r.tokens) +
            " tokens</h3><pre>" +
            esc(JSON.stringify(r.answer)) +
            "</pre>",
        )
        .join("") +
      "</details>";
  const root = $("replay");
  root.innerHTML = html;
  if (pairOnly && ri === 5) $("second").open = true;
  animateReplay(root, c, m, pairOnly);
}
