export function renderPresentation(root, study, {live, tr, esc}) {
    // Each move changes a piece of code, a scheduling decision, or an observed execution.
    const chapters = [
        [0, "Commit", "코드 변경"],
        [2, "Mutation", "mutant 만들기"],
        [4, "Test selection", "테스트 고르기"],
        [6, "Java execution", "Java 실행"],
        [10, "Evidence", "결과 해석"],
    ];
    const builds = ["parent_original", "child_original", "parent_mutant", "child_mutant"];
    const steps = [
        ["Which part of -azc is the option name?", "-azc에서 어디까지가 옵션 이름일까?", "Apply the commit", "commit 후 코드 보기"],
        ["The parser now checks the whole name", "새 코드는 옵션 이름 전체를 확인합니다", "Find the mutation site", "mutant를 만들 위치 보기"],
        ["What if a safety check stopped working?", "조건 하나를 바꾸면 테스트가 알아챌까?", "Replace && with ||", "&&를 ||로 바꾸기"],
        ["The last condition can now trigger line 235", "마지막 조건만 true여도 235번째 줄을 실행합니다", "Score the tests", "테스트 점수 보기"],
        ["Which tests should run again?", "어떤 테스트를 다시 실행할까?", "Sort the 314 tests", "314개 테스트 정렬하기"],
        ["One file, one list of 79 tests", "한 번 고른 테스트 79개를 모든 mutant에 실행합니다", "Trace the first build", "첫 실행 따라가기"],
        ["Before the commit, the original skips this branch", "commit 전 원본은 이 분기를 건너뜁니다", "Check the new original", "commit 후 원본 보기"],
        ["Changing the lookup alone still passes the test", "commit 후에도 원본은 테스트를 통과합니다", "Check the old mutant", "commit 전 mutant 보기"],
        ["The old mutant checks -azc and gets false", "commit 전 mutant는 -azc를 옵션으로 인식합니다", "Check the new mutant", "commit 후 mutant 보기"],
        ["Only the new mutant reaches line 235", "commit 후 mutant만 235번째 줄에 도달합니다", "Compare test choices", "선택한 테스트 비교하기"],
        ["What would we miss by skipping this test?", "이 테스트를 생략했다면 무엇을 놓쳤을까?"],
    ];
    const {code, fixture, test, token, file, rank, budget, total, grade, fileMutants} = study;
    const literal = s => `<code>${esc(s)}</code>`;
    const testName = literal(test);
    const arg = literal(token);
    const arrow = left => `<svg aria-hidden="true" width="18" height="18" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${left ? "M17 10H3m6-6-6 6 6 6" : "M3 10h14m-6-6 6 6-6 6"}"/></svg>`;
    let step = 0;
    let running = false;
    let fresh = null;
    let failure = false;

    // Source excerpts retain the real line numbers. Ellipses stand for omitted Java.
    function syntax(text) {
        return text.split(/("[^"]*"|\b(?:public|private|boolean|void|String|return|int|else|if|true|false|null|new|throws)\b|\.\.\.)/g)
            .map((s, i) => i % 2 === 0 ? esc(s) :
                `<span class="${s === "..." ? "omitted" : s[0] === '"' ? "string" : "keyword"}">${esc(s)}</span>`).join("");
    }
    function highlight(text, part, delay = 0) {
        if (!part) return syntax(text);
        const i = text.indexOf(part);
        if (i < 0) throw new Error("CLI-37 source no longer contains " + part);
        return syntax(text.slice(0, i)) + `<mark style="--delay:${delay}ms">${esc(part)}</mark>` + syntax(text.slice(i + part.length));
    }
    function line(number, html, state = "", sign = "") {
        return `<div class="java-line ${state}"><span class="line-no" aria-hidden="true">${number}</span><span class="diff-sign" aria-hidden="true">${sign}</span><code>${html}</code></div>`;
    }
    const gap = () => line("", syntax("..."), "fold");
    function source(name, method, body) {
        return `<div class="java-source"><div class="source-head"><strong>${esc(name)}</strong><span>${esc(method)}</span></div><div class="source-lines">${body}</div></div>`;
    }
    const lead = html => `<p class="presentation-lead">${html}</p>`;
    function switcher(first, a, b) {
        return `<div class="source-switch">${[a, b].map((label, i) =>
            `<button type="button" data-move="${first+i}" aria-pressed="${step === first+i}">${label}</button>`).join("")}</div>`;
    }
    function bench(left, right) {
        return `<div class="code-bench">${left}<div class="code-notes">${right}</div></div>`;
    }
    function patch(after) {
        const old = study.old[302].replace('token.startsWith("-") && token.length() >= 2', "...");
        const [lookup, fallback] = code[309].split(" ? ");
        const [yes, no] = fallback.split(" : ");
        return source(file, "isShortOption()", [
            line(299, syntax(code[299])),
            gap(),
            line(302, highlight(old.replace("&& ", "&&\n    "), after ? "" : "token.substring(1, 2)"), after ? "removed" : "removed current", "−"),
            gap(),
            line(308, highlight(code[308], after ? 'token.indexOf("=")' : ""), after ? "added current" : "added", "+"),
            line(309, syntax(lookup) + "\n    ? " + highlight(yes, after ? yes : "", 220) + "\n    : " + syntax(no), after ? "added current" : "added", "+"),
            line(310, highlight(code[310], after ? "optName" : "", 440), after ? "added current" : "added", "+"),
        ].join(""));
    }
    function change() {
        const after = step === 1;
        const option = after ? token.slice(1) : token.slice(1, 2);
        return lead(tr(
            `A developer changed how the parser reads command-line options. DeltaAgents must pick 79 of 314 tests to check the change. One of them passes in ${arg}.`,
            `개발자가 명령줄 옵션을 읽는 코드를 바꿨습니다. DeltaAgents는 테스트 314개 중 다시 실행할 79개를 고릅니다. 먼저 ${arg}를 입력하는 테스트를 살펴봅시다.`
        )) + bench(patch(after),
            switcher(0, tr("Before commit", "commit 전"), tr("After commit", "commit 후")) +
            `<div class="token-strip ${after ? "whole-token" : ""}" aria-label="${esc(token)}">${[...token].map((letter, i) =>
                `<div><small>${i}</small><code>${esc(letter)}</code></div>`).join("")}</div>
            <div class="lookup-line">${literal(`hasShortOption("${option}")`)}<strong>${!after}</strong></div>
            <p>${after ? tr(
                `There is no ${literal("=")} in ${arg}, so ${literal("pos")} is −1. The new check looks up ${literal("azc")}. This test defines no such option.`,
                `${arg}에는 ${literal("=")}가 없어 ${literal("pos")}는 −1입니다. 이제 ${literal("azc")} 전체를 찾는데, 테스트에 그런 옵션은 없습니다.`)
            : tr(
                `Index 1 is ${literal("a")}. The old check stops before index 2, so it finds the registered option ${literal("-a")}.`,
                `예전 코드는 하이픈 뒤의 첫 글자만 읽습니다. 이 테스트에는 ${literal("-a")} 옵션이 있어 검사 결과는 true입니다.`)}</p>`);
    }
    function guard(mutant, run) {
        const expression = code[233];
        const op = mutant ? study.mutantOperator : study.originalOperator;
        const [first, second] = expression.slice(0, study.guardColumn).trimEnd().split(" && ");
        const last = expression.slice(study.guardColumn + study.originalOperator.length).trimStart();
        const taken = run?.branch === "addValue";
        const active = run ? "current" : "";
        const checked = run && "isArgument" in run;
        const part = (value, ms) => `<span class="eval-val" style="--delay:${ms}ms">${value}</span>`;
        const guardLines = [
            highlight(first, !mutant || run ? "currentOption != null" : "") + (run ? part(run.optionPresent, 130) : ""),
            `    <span class="${run ? "skipped" : ""}">${syntax("&& " + second)}</span>`,
            `    <span class="${run && !checked ? "skipped" : ""}">${highlight(op, !run ? op : "")} ${highlight(last, checked ? "isArgument(token)" : "", 320)}</span>` +
                (checked ? part(run.isArgument, 470) : ""),
        ].join("\n");
        const call = code[235].replace("Util.stripLeadingAndTrailingQuotes(token)", "...");
        return source(file, "handleToken()", [
            line(221, syntax(code[221].replace(" throws ParseException", ""))),
            gap(),
            line(233, guardLines, active),
            line(234, code[234]),
            line(235, "  " + highlight(call, taken ? "currentOption" : "", 650), taken ? "crash" : run ? "skipped" : ""),
            line(236, code[236]),
            gap(),
            line(243, "    " + highlight(code[243], run && !taken ? "handleShortAndLongOption" : "", checked ? 650 : 340), run ? (taken ? "skipped" : "current") : ""),
        ].join(""));
    }
    function mutation() {
        const mutant = step === 3;
        return lead(tr(
            `The developer left ${literal("handleToken")} unchanged. To test it, we make a temporary copy of each revision with the same deliberate edit. Each copy is a <strong>mutant</strong>.`,
            `이번에는 개발자가 건드리지 않은 ${literal("handleToken")}을 봅시다. commit 전후 코드를 각각 복사해 같은 줄에 일부러 오류를 넣습니다. 이렇게 만든 복사본을 <strong>mutant</strong>라고 합니다.`
        )) + bench(guard(mutant),
            switcher(2, tr("Original", "원본"), "Mutant") +
            `<h3>${mutant ? tr("One operator changes", "연산자 하나만 교체") : tr("Before reading -azc", "-azc를 읽기 직전")}</h3>
            <div class="logic-example">${mutant ? `<code>&amp;&amp;</code>${arrow(false)}<mark>||</mark>` : literal("currentOption == null")}</div>
            <p>${mutant ? tr(
                `With ${literal("||")}, ${literal("isArgument(token)")} alone can take us to line 235, even when there is no current option.`,
                `${literal("||")}로 바꾸면 선택된 옵션이 없어도 ${literal("isArgument(token)")}이 true일 때 235번째 줄로 들어갑니다.`)
            : tr(
                `No option has been selected yet. With ${literal("&&")}, the first false condition stops the check. Java skips the rest and never tries to attach a value to a missing option.`,
                `아직 선택된 옵션이 없습니다. ${literal("&&")}로 연결한 조건은 첫 조건이 false이면 뒤를 검사하지 않습니다. 그래서 235번째 줄을 건너뜁니다.`)}</p>
            <p class="source-caption">${tr(
                `On the parent revision, ${study.kills} tests caught this mutant. It ranked #${study.mutantRank} of ${study.candidates} candidates and made the top ${fileMutants}.`,
                `이전 commit에서 테스트 ${study.kills}개가 이 mutant를 잡았습니다. 이 기록으로 순위를 매기니 후보 ${study.candidates}개 중 ${study.mutantRank}위여서 상위 ${fileMutants}개에 들었습니다.`)}</p>`);
    }
    function score() {
        const {digits, index} = study.packet;
        const output = `${esc(digits.slice(0,index))}<mark style="--delay:300ms">${digits[index]}</mark>${esc(digits.slice(index+1))}`;
        return lead(tr(
            `DeltaAgents sends Sol the file diff and up to 24 test descriptions at a time. Each digit in the reply scores one test from 0 to 4. No new test results are available yet.`,
            `DeltaAgents는 파일의 diff와 테스트 설명을 한 번에 최대 24개씩 Sol에 보냅니다. Sol은 새 commit의 실행 결과를 보지 않고 각 테스트에 0~4점을 줍니다.`
        )) + bench(source(file, tr("Sol input · excerpt", "Sol 입력 발췌"), [
            line(302, syntax("... " + study.old[302].slice(study.old[302].indexOf("options.hasShortOption"))), "removed", "−"),
            gap(),
            line(308, syntax(code[308]), "added", "+"),
            line(309, syntax(code[309].replace(" : token.substring(1, pos);", " : ...;").replace(" ? ", "\n    ? ")), "added", "+"),
            line(310, syntax(code[310]), "added", "+"),
            `<div class="source-divider">${tr(`Test ${index+1} of ${digits.length} in this request`, `이 요청의 테스트 ${digits.length}개 중 ${index+1}번째`)}</div>`,
            line("", syntax(`"test_class": "${study.testClass}",`)),
            line("", highlight(`"method": "${test}",`, test)),
            line("", syntax('"excerpt": ""')),
        ].join("")),
        `<h3>${tr("Recorded Sol reply", "저장된 Sol 응답")}</h3>
        <div class="grade-reply"><code>${output}</code></div>
        <div class="lookup-line">${testName}<strong>${grade} / 4</strong></div>
        <p>${tr(`Digit ${index+1} is the score for this test. It inherits this method, so its description shows the class and method names with an empty source excerpt.`,
            `${index+1}번째 숫자가 이 테스트의 점수입니다. 다른 class에서 상속받은 테스트라 Sol은 class와 method 이름만 봤습니다. 다음 단계에서 실제 코드를 확인할 수 있습니다.`)}</p>
        <p class="source-caption">${tr("These are priority scores. Java determines whether a test passes.", "이 점수는 실행 우선순위입니다. 테스트의 성공과 실패는 Java 실행으로 확인합니다.")}</p>`);
    }
    function testSource() {
        return source("ParserTestCase.java", tr("Inherited test", "상속받은 테스트 코드"), [
            line(882, syntax(fixture[882].replace(" throws Exception", " ..."))),
            line(884, highlight(fixture[884], `"${token}"`), "current"),
            line(886, syntax(fixture[886].replace("parser.parse", "\n    parser.parse"))),
            line(887, highlight(fixture[887].replace(/"Confirm [^"]+"/, "..."), 'cl.hasOption("a")', 210)),
            line(888, highlight(fixture[888].replace(/"Confirm [^"]+"/, "..."), 'cl.hasOption("c")', 340)),
            gap(),
            line(891, highlight(fixture[891], '"zc"', 480)),
        ].join(""));
    }
    function order() {
        return lead(tr(
            `We sort the ${total} tests once for the file. ${testName} ranks #${rank}. Each of the ${fileMutants} mutants runs the top quarter of the list, rounded up to ${budget} tests.`,
            `${testName}은 ${total}개 중 ${rank}위입니다. 파일마다 순위를 한 번만 정하고, 상위 25%에 해당하는 ${budget}개를 mutant ${fileMutants}개에 각각 실행합니다.`
        )) + bench(testSource() + `<p class="source-caption">${tr(`The test expects option ${literal("-a")}, no ${literal("-c")}, and ${literal("zc")} as a plain argument.`,
            `테스트는 ${literal("-a")}만 옵션으로 설정되고 ${literal("-c")}는 설정되지 않으며 ${literal("zc")}가 일반 argument로 남는지 확인합니다.`)}</p>`,
        `<h3>${tr("Test order for DefaultParser.java", "DefaultParser.java의 테스트 순위")}</h3>
        <ol class="rank-window">${study.ranking.map(({rank: n, name}) =>
            `${n === budget ? '<li class="rank-omitted">...</li>' : ""}<li class="${n === rank ? "featured" : n > budget ? "outside" : ""}">
            <span>#${n}</span><code>${n === rank ? `<mark>${esc(name)}</mark>` : esc(name)}</code></li>
            ${n === budget ? `<li class="cutoff-label"><span>${tr("Run through #79", "79위까지 실행")}</span></li>` : ""}`).join("")}</ol>
        <p class="source-caption">${tr("A fixed hash of the test ID breaks ties. Test #80 falls just outside the budget.", "점수가 같으면 테스트 ID의 hash로 순서를 정합니다. 80위부터는 실행하지 않습니다.")}</p>`);
    }
    function javaControls() {
        if (!live) return "";
        return `<div class="java-actions"><button id="presentation-live" type="button" ${running ? "disabled" : ""}>${tr("Rerun in Java", "Java로 다시 실행")}</button>
            ${fresh ? `<button id="presentation-recorded" type="button">${tr("Show recording", "저장 결과 보기")}</button>` : ""}
            <span id="presentation-status" tabindex="-1" role="status">${running ? tr("Compiling and running JUnit…", "컴파일 후 JUnit 실행 중…") :
                failure ? tr("Rerun failed. Showing the recording. Check the server JDK.", "재실행 실패로 저장 결과를 표시합니다. 서버의 JDK를 확인하세요.") :
                fresh ? (fresh.matches_reference ? tr("Matches recording", "저장 결과와 일치") : tr("Results differ", "저장 결과와 다름")) +
                    ` · ${fresh.timing.wall_seconds.toFixed(1)} s` : ""}</span></div>`;
    }
    function execution() {
        const selected = builds[step-6];
        const run = study.runs[selected];
        const mutant = selected.endsWith("mutant");
        const outcomes = fresh?.observed ?? study.outcomes;
        const cell = key => `<td><button data-move="${6+builds.indexOf(key)}" type="button" aria-pressed="${key === selected}"
            class="${outcomes[key] === "FAIL" ? "failed" : ""}">${esc(outcomes[key])}</button></td>`;
        const row = (key, label) => `<tr><th scope="row">${label}</th>${cell(key+"_original")}${cell(key+"_mutant")}</tr>`;
        const failed = !!run.exception;
        const explanation = !mutant ? tr(
            `The first check is false. Java skips the rest of the condition and handles the option on line 243. The changed lookup cannot affect this branch in the original.`,
            `첫 조건이 false라서 나머지 두 조건은 검사하지 않습니다. 원본은 commit 전후 모두 243번째 줄로 가서 옵션을 처리합니다.`)
            : failed ? tr(`The new lookup finds no option named ${literal("azc")}. The argument check returns true. Line 235 tries to attach a value to a missing option.`,
                `${literal("azc")}라는 옵션이 없어 ${literal("isArgument")}가 true를 반환합니다. 235번째 줄에서 null인 ${literal("currentOption")}에 값을 넣으려다 예외가 납니다.`)
            : tr(`The old lookup finds ${literal("a")}. The input is an option, so ${literal("isArgument")} returns false. Java still takes line 243.`,
                `이전 코드는 옵션 ${literal("a")}를 찾습니다. 그래서 ${literal("isArgument")}가 false를 반환하고 243번째 줄로 갑니다.`);
        return lead(tr(`${testName} passes ${arg} to the parser. Pick a result to trace that build. Crossed-out code was never executed.`,
                       `${testName}이 parser에 ${arg}를 넘깁니다. PASS나 FAIL을 눌러 어떤 줄을 실행했는지 비교해 보세요. 취소선은 Java가 건너뛴 코드입니다.`)) +
            bench(guard(mutant, run),
                `<table class="build-picker"><caption>${fresh ? tr("Fresh JUnit results", "방금 실행한 JUnit 결과") : tr("Recorded JUnit results", "저장된 JUnit 결과")}</caption>
                <thead><tr><th></th><th scope="col">${tr("Original", "원본")}</th><th scope="col">Mutant</th></tr></thead>
                <tbody>${row("parent", tr("Before", "commit 전"))}${row("child", tr("After", "commit 후"))}</tbody></table>
                ${fresh && !fresh.matches_reference ? `<p>${tr("The new results differ. The code trace shows the recorded run.", "재실행 결과가 달라서 코드는 저장된 실행 경로를 표시합니다.")}</p>` : ""}
                <p>${explanation}</p>
                ${failed ? `<div class="exception">${literal(run.exception)}<small>${esc(run.location)}</small></div>` : ""}
                ${javaControls()}`);
    }
    function evidence() {
        const observed = study.runs.child_mutant;
        function returned(n, text, focus, value, ms) {
            return line(n, highlight(text, focus, ms) +
                `<span class="eval-val" style="--delay:${ms + 150}ms">${value}</span>`);
        }
        const labels = {
            lexical: tr("Word overlap", "단어 겹침"),
            kill_reach: "ReMT",
            sol_only: "DeltaAgents",
        };
        return lead(tr(`Both originals passed. Only the new mutant failed. Reusing the previous ${literal("PASS")} would have hidden this change. We call this test and mutant together a <strong>witness</strong>.`,
            `원본은 둘 다 통과했고 commit 후 mutant만 실패했습니다. 이전 결과인 ${literal("PASS")}를 그대로 썼다면 놓쳤을 차이입니다. 이렇게 변화를 드러낸 테스트와 mutant 한 쌍을 <strong>witness</strong>라고 합니다.`)) +
            bench(source(file, tr("New mutant", "commit 후 mutant"), [
                line(309, highlight(code[309].replace(" : token.substring(1, pos);"," : ...;").replace(" ? ", "\n    ? "), "token.substring(1)")),
                returned(310, code[310], "optName", observed.isShortOption, 210),
                returned(291, code[291].replace("isLongOption(token)", "..."), "isShortOption(token)", observed.isOption, 470),
                returned(263, code[263].replace("isNegativeNumber(token)", "..."), "!isOption(token)", observed.isArgument, 740),
                `<div class="source-divider">${tr("Back in handleToken()", "다시 handleToken()으로")}</div>`,
                line(233, highlight("else if (... || isArgument(token))", "|| isArgument(token)", 990)),
                line(235, highlight("  " + code[235].replace("Util.stripLeadingAndTrailingQuotes(token)", "..."), "currentOption", 1240), "crash"),
                `<div class="exception concise">${literal(study.runs.child_mutant.exception)}</div>`,
            ].join("")),
            `<h3>${tr("Did this test make the cut?", "어떤 방법이 이 테스트를 골랐을까?")}</h3>
            <table class="approaches"><thead><tr><th>${tr("Method", "방법")}</th><th>${testName}</th><th>${tr("Witnesses", "Witness 수")}</th></tr></thead>
            <tbody>${study.comparison.map(item =>
                `<tr><th scope="row">${labels[item.approach]}</th><td>${item.rank ? "#" + item.rank : tr("Skipped", "생략")}</td><td>${item.witnesses} / ${study.totalWitnesses}</td></tr>`).join("")}</tbody></table>
            <p class="source-caption">${tr(`Each method ran ${budget} tests per mutant. ReMT and DeltaAgents both found all eight known pairs on CLI-37.`,
                `각 방법은 mutant마다 테스트 ${budget}개를 실행했습니다. CLI-37에서 ReMT와 DeltaAgents는 witness 8쌍을 모두 찾았습니다.`)}</p>`);
    }
    const inside = () => !!root.querySelector(".presentation");
    function draw(moving = false) {
        const [en, ko, nextEn, nextKo] = steps[step];
        const chapter = chapters.filter(([start]) => start <= step).length - 1;
        const scene = [change, mutation, step === 4 ? score : order, execution, evidence][chapter];
        root.innerHTML = `<div class="presentation" data-step="${step}">
        <header class="presentation-head"><h1>Commons CLI-37</h1>
        <nav class="presentation-steps" aria-label="${tr("Walkthrough", "시연 순서")}">
            ${chapters.map(([start, en, ko], i) =>
                `<button type="button" data-move="${start}" data-stage="${i}" ${i === chapter ? 'aria-current="step"' : ""}>${i+1}. ${tr(en,ko)}</button>`).join("")}
        </nav></header>
        <section class="presentation-panel" ${moving ? "data-moving" : ""} aria-labelledby="presentation-stage-title">
            <h2 id="presentation-stage-title" tabindex="-1">${tr(en,ko)}</h2>${scene()}
        </section>
        <div class="presentation-controls">
            <button id="presentation-back" data-move="${step-1}" type="button" ${step === 0 ? "disabled" : ""}>${arrow(true)} ${tr("Back", "이전")}</button>
            <span class="slide-counter">${step+1} / ${steps.length}</span>
            ${step < steps.length - 1 ? `<button id="presentation-next" data-move="${step+1}" class="primary" type="button">${esc(tr(nextEn,nextKo))} ${arrow(false)}</button>` : ""}
        </div></div>`;
        for (const button of root.querySelectorAll("[data-move]")) {
            button.onclick = () => go(Number(button.dataset.move));
        }
        const rerun = root.querySelector("#presentation-live");
        if (rerun) rerun.onclick = runJava;
        const recording = root.querySelector("#presentation-recorded");
        if (recording) recording.onclick = () => {
            fresh = null;
            draw();
            root.querySelector("#presentation-live").focus({preventScroll:true});
        };
    }
    function go(index) {
        if (index < 0 || index >= steps.length || index === step) return;
        const sort = step === 4 && index === 5 && matchMedia("(min-width: 921px) and (prefers-reduced-motion: no-preference)").matches;
        const origin = sort && root.querySelector(".lookup-line code").getBoundingClientRect();
        step = index;
        draw(true);
        if (origin) {
            const name = root.querySelector(".featured code");
            const to = name.getBoundingClientRect();
            name.animate([
                {transform: `translate(${origin.left-to.left}px, ${origin.top-to.top}px) scale(${origin.width/to.width})`},
                {transform: "none"},
            ], {duration: 550, easing: "cubic-bezier(.2,.8,.2,1)"});
        }
        const heading = root.querySelector("#presentation-stage-title");
        heading.focus({preventScroll:true});
        if (root.getBoundingClientRect().top < -5) root.scrollIntoView({block:"start"});
    }
    async function runJava() {
        if (running) return;
        running = true;
        failure = false;
        fresh = null;
        draw();
        const status = root.querySelector("#presentation-status");
        status.focus({preventScroll:true});
        try {
            const response = await fetch("/api/live/cli-37", {method:"POST", headers:{"X-Mutation-Replay":"cli-37"}});
            if (!response.ok) throw new Error("Java runner failed");
            const result = await response.json();
            if (result.test !== study.nativeTestId || result.mutant !== study.nativeMutantId) throw new Error("Unexpected Java run");
            fresh = result;
        } catch {
            failure = true;
        } finally {
            running = false;
            if (inside() && builds[step-6]) {
                const focused = document.activeElement === status;
                draw();
                if (focused) root.querySelector("#presentation-status").focus({preventScroll:true});
            }
        }
    }
    document.addEventListener("keydown", event => {
        if (!inside() || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
        const offset = {ArrowRight:1, PageDown:1, ArrowLeft:-1, PageUp:-1}[event.key];
        if (!offset) return;
        event.preventDefault();
        go(step + offset);
    });
    draw();
    return () => draw();
}
