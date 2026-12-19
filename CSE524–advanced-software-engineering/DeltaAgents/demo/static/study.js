const number = new Intl.NumberFormat("en-US");
const decimal = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });

function tr(en, ko) {
    return document.documentElement.lang.split("-")[0] === "ko" ? ko : en;
}

const koreanLabels = {
    "Parent kill count": "부모 mutant를 검출한 테스트 수",
    "GPT-6.2 Sol (Low), direct": "GPT-6.2 Sol (Low) 직접 평가",
    "MuDelta-inspired static ensemble": "MuDelta 방식의 정적 앙상블",
    "Qwen3-8B, direct": "Qwen3-8B 직접 평가",
    "Parent kill/reach": "부모 mutant 검출·도달 이력",
    "Lexical overlap": "옵션·식별자 일치",
    "Qwen3-8B, source only": "Qwen3-8B (소스 코드만 사용)",
    "Fixed test-ID hash": "테스트 ID 해시",
    "Uniform random (expected)": "균등 무작위 추출 (기댓값)",
    "Code only": "소스 코드만 사용",
    "Raw parent observations": "부모 버전의 관측값",
    "Grouped parent observations": "부모 버전의 관측값으로 그룹화",
    "Grouped observations + rolling feedback": "관측값 그룹화 + 최근 커밋의 피드백",
    "History + feedback": "이력 + 피드백",
};

function itemLabel(item) {
    return tr(item.label, koreanLabels[item.label] ?? item.label);
}

function segments(items, active, label) {
    return `<div class="study-controls" role="group" aria-label="${label}">
        ${items.map(([id, text]) => `<button type="button" class="seg" data-value="${id}"
            aria-pressed="${String(id === active)}">${text}</button>`).join("")}
    </div>`;
}

function choose(controls, callback) {
    controls.addEventListener("click", event => {
        const button = event.target.closest("button[data-value]");
        if (!button || button.getAttribute("aria-pressed") === "true") return;
        controls.querySelector('[aria-pressed="true"]').setAttribute("aria-pressed", "false");
        button.setAttribute("aria-pressed", "true");
        callback(button.dataset.value);
    });
}

const rankReading = {
    5: [
        "At five slots per commit, GPT direct finds 15 confirmed mutants and parent kill count finds 8.",
        "커밋마다 상위 5개를 검토하면 GPT 직접 평가는 확인된 mutant 15개를 찾고, 부모 mutant를 검출한 테스트 수로 순위를 매기면 8개를 찾습니다.",
    ],
    10: [
        "At ten slots per commit, GPT direct and the static ensemble tie at 20.",
        "커밋마다 상위 10개를 검토하면 GPT 직접 평가와 정적 앙상블이 각각 20개를 찾습니다.",
    ],
    20: [
        "GPT direct and parent kill count tie at 31. The static ensemble leads when each positive-bearing commit gets equal weight.",
        "GPT로 직접 순위를 매겨도, 부모 mutant를 검출한 테스트 수로 순위를 매겨도 찾은 mutant는 31개입니다. 확인된 mutant가 있는 커밋끼리 재현율을 평균 내면 정적 앙상블이 가장 높습니다.",
    ],
    50: [
        "At fifty slots per commit, parent kill count has the highest pooled recall with 67 of 76 confirmed mutants.",
        "커밋마다 상위 50개까지 검토할 때는 부모 mutant를 검출한 테스트 수로 순위를 매기는 방법의 전체 재현율이 가장 높습니다. 확인된 mutant 76개 중 67개를 찾았습니다.",
    ],
};

const filterReading = {
    5: [
        "Fixed hash finds 25 and Qwen finds 20. The entire five-mutant gap comes from the Coreutils change that introduced cut --complement.",
        "테스트 ID 해시는 25개, Qwen은 20개를 찾았습니다. 차이가 난 5개는 모두 cut --complement를 도입한 Coreutils 커밋에 있습니다.",
    ],
    10: [
        "Fixed hash and Qwen both find 25. Lexical overlap finds 24 and leads on witness pairs with 198.",
        "테스트 ID 해시와 Qwen은 각각 25개를 찾았습니다. 옵션·식별자 일치 방식은 24개를 찾았고, mutant–witness 쌍은 198개로 가장 많습니다.",
    ],
    25: [
        "Fixed hash and Qwen each find 28 and share 27 of those mutants. Lexical overlap leads on witness pairs with 450.",
        "테스트 ID 해시와 Qwen은 각각 28개를 찾았고, 그중 27개를 공통으로 찾았습니다. 옵션·식별자 일치 방식은 mutant–witness 쌍이 450개로 가장 많습니다.",
    ],
};

function winner(value, best) {
    return value === best ? ' class="winner"' : "";
}

function formatSeconds(seconds) {
    if (seconds === undefined) return "—";
    if (seconds < 1) return `${decimal.format(seconds * 1000)} ms`;
    return tr(`${decimal.format(seconds)} s`, `${decimal.format(seconds)}초`);
}

function rankingPanel(container, cohort, state) {
    const { ranking, confirmed } = cohort;
    const times = ranking.timing;
    const parent = formatSeconds(times.parent_prepared_seconds);
    const solOriginal = formatSeconds(times.sol_original_active_seconds);
    const solAdditional = formatSeconds(times.sol_additional_wall_seconds);
    const qwenPaired = formatSeconds(times.qwen_original_paired_batch_seconds);
    const qwenMixed = formatSeconds(times.qwen_original_mixed_batch_seconds);
    const qwenAdditional = formatSeconds(times.qwen_additional_batch_seconds);
    container.innerHTML = `
        <h2 class="section-title">${tr("Mutants found at a fixed review budget", "검토 예산별 mutant 발견 수")}</h2>
        <p>${tr(
            `Each policy ranks the candidates independently. Review up to K mutants per commit, then count confirmed positives across the ${cohort.commits} commits.`,
            `각 방법으로 후보의 순위를 매긴 뒤 커밋마다 상위 K개까지 검토합니다. 전체 ${cohort.commits}개 커밋에서 확인된 mutant 중 몇 개가 이 순위에 들었는지 비교합니다.`,
        )}</p>
        ${segments(ranking.budgets.map(k => [k, `K = ${k}`]), state.rankBudget, tr("Mutants per commit", "커밋당 검토할 mutant 수"))}
        <div class="study-ranking" aria-live="polite"></div>
        <details class="method-note" ${state.showRankingTimes ? "open" : ""}>
            <summary>${tr("Recorded ranking times", "순위 산정에 걸린 시간")}</summary>
            <p>${tr(
                "These timing records cover different stages and campaigns. The evaluation has no common end-to-end timing measurement for the four selectors.",
                "실험마다 시간을 측정한 구간이 다릅니다. 네 방법의 전체 소요 시간을 동일한 조건에서 측정한 기록은 없습니다.",
            )}</p>
            <ul>
                <li>${tr(
                    `Parent kill count took ${parent} to rank all ${cohort.commits} commits from prepared parent observations. Collecting the old mutation-test results is outside this timing.`,
                    `부모 mutant를 검출한 테스트 수를 미리 집계해 놓은 상태에서 ${cohort.commits}개 커밋의 후보 순위를 매기는 데 ${parent}가 걸렸습니다. 이 값은 이전 버전의 mutation test 결과를 수집하는 시간을 제외합니다.`,
                )}</li>
                <li>${tr(
                    `GPT-6.2 Sol (Low) records ${solOriginal} of active model-call windows in the original cohort and ${solAdditional} of wall time in the Commons CLI expansion.`,
                    `GPT-6.2 Sol (Low)의 초기 평가에서는 모델 호출이 진행된 시간이 ${solOriginal}였습니다. Commons CLI를 추가한 평가에서는 실제 경과 시간이 ${solAdditional}였습니다.`,
                )}</li>
                <li>${tr(
                    `Qwen3-8B records ${qwenPaired} of paired-only GPU batch time in the original cohort, plus ${qwenMixed} for batches shared with other prompt variants. The Commons CLI expansion records ${qwenAdditional} of GPU batch time.`,
                    `Qwen3-8B의 초기 평가에서 변경 전후 소스 코드를 함께 제시한 프롬프트만 처리한 GPU 배치는 ${qwenPaired}, 다른 프롬프트도 함께 처리한 배치는 ${qwenMixed}가 걸렸습니다. Commons CLI 추가 평가의 GPU 배치 시간은 ${qwenAdditional}였습니다.`,
                )}</li>
            </ul>
            <p>${tr(
                "The static ensemble's verification reports recall without comparable timing.",
                "정적 앙상블의 검증 기록에는 재현율만 있어 소요 시간을 비교할 수 없습니다.",
            )}</p>
        </details>`;
    const details = container.querySelector("details");
    details.addEventListener("toggle", () => { state.showRankingTimes = details.open; });

    const results = container.querySelector(".study-ranking");
    const update = value => {
        const budget = Number(value);
        state.rankBudget = budget;
        const index = ranking.budgets.indexOf(budget);
        const best = Math.max(...ranking.methods.map(method => method.hits[index]));
        const macro = ranking.methods.map(method => {
            const percent = (100 * method.macro_at20).toFixed(1);
            return tr(`${percent}% for ${method.label}`, `${itemLabel(method)} ${percent}%`);
        }).join(", ");
        results.innerHTML = `<p class="result-reading">${tr(...rankReading[budget])}</p>
        <div class="table-wrap"><table class="study-table">
            <caption>${tr(`Confirmed mutants found at K = ${budget}`, `K = ${budget}일 때 찾은 mutant 수와 재현율`)}</caption>
            <thead><tr><th scope="col">${tr("Mutant selector", "mutant 순위 산정 방법")}</th><th scope="col">${tr("Found", "발견 수")}</th><th scope="col">${tr("Recall", "Recall@K (재현율)")}</th></tr></thead>
            <tbody>${ranking.methods.map(method => {
                const found = method.hits[index];
                const recall = 100 * found / confirmed;
                return `<tr><th scope="row">${itemLabel(method)}</th>
                    <td${winner(found, best)}>${found} / ${confirmed}</td>
                    <td${winner(found, best)}><div class="bar-track" aria-hidden="true"><i style="width:${recall}%"></i></div>
                        ${recall.toFixed(1)}%</td></tr>`;
            }).join("")}</tbody></table></div>
            ${budget === 20 ? `<p class="method-note">${tr(
                `Giving each of the ${ranking.positive_commits} positive-bearing commits equal weight changes the comparison. Macro recall is ${macro}.`,
                `확인된 mutant가 있는 ${ranking.positive_commits}개 커밋에 같은 가중치를 주면 순위가 달라집니다. 커밋별 재현율의 평균(Macro Recall)은 ${macro}입니다.`,
            )}</p>` : ""}`;
    };
    choose(container.querySelector(".study-controls"), update);
    update(state.rankBudget);
}

function filterPanel(container, cohort, state) {
    const filter = cohort.filtering;
    const selected = number.format(filter.selected_mutants);
    container.innerHTML = `
        <h2 class="section-title">${tr("Tests chosen for the same mutants", "같은 mutant에 어떤 테스트를 고를까?")}</h2>
        <p>${tr(
            `Each filter starts with the same ${selected} mutants selected by parent kill count at K = 20. Those mutants contain ${filter.selected_positives} of the cohort's ${cohort.confirmed} confirmed positives.`,
            `부모 mutant를 검출한 테스트 수를 기준으로 커밋당 최대 20개씩, 총 ${selected}개의 mutant를 골랐습니다. 모든 방법이 이 동일한 후보를 사용하며, 여기에는 전체 평가에서 확인된 mutant ${cohort.confirmed}개 중 ${filter.selected_positives}개가 포함됩니다.`,
        )}</p>
        ${segments(filter.budgets.map(row => [row.percent, `${row.percent}%`]), state.testPercent, tr("Eligible tests per mutant", "mutant마다 선택할 수 있는 테스트의 비율"))}
        <div class="study-filtering" aria-live="polite"></div>`;
    const results = container.querySelector(".study-filtering");
    const update = value => {
        const percent = Number(value);
        state.testPercent = percent;
        const row = filter.budgets.find(budget => budget.percent === percent);
        const native = row.mode === "native";
        const observed = filter.methods.filter(method => !method.expected).map(method => row.methods[method.id]);
        const bestFound = Math.max(...observed.map(score => score.found));
        const bestPairs = Math.max(...observed.map(score => score.witness_pairs));
        const bestDecision = native ? Math.min(...observed.map(score => score.decision_seconds)) : null;
        const bestTotal = native ? Math.min(...observed.map(score => score.total_seconds)) : null;
        const scheduled = number.format(row.scheduled_pairs);
        const eligible = number.format(filter.eligible_pairs);
        results.innerHTML = `
            <p class="result-reading">${tr(...filterReading[percent])}</p>
            <p class="receipt-status">${tr(`${scheduled} of ${eligible} eligible mutant–test pairs`, `실행 가능한 mutant–테스트 쌍 ${eligible}개 중 ${scheduled}개 선택`)} ·
                ${native ? tr("Native reruns", "실제 재실행") : tr("Replay of recorded schedule prefixes", "기록된 실행 순서에서 예산 안에 든 결과만 재생")}</p>
            <div class="table-wrap"><table class="study-table">
                <caption>${tr(`Coverage at a ${percent}% test budget`, `테스트 예산 ${percent}%에서 찾은 mutant와 witness 쌍`)}</caption>
                <thead><tr><th scope="col">${tr("Test filter", "테스트 선택 방법")}</th>
                    <th scope="col">${tr("Mutants found", "찾은 mutant")} / ${filter.selected_positives}</th>
                    <th scope="col">${tr("Witness pairs", "mutant–witness 쌍")} / ${filter.witness_pairs}</th>
                    ${native ? `<th scope="col">${tr("Decision time", "선택 시간")}</th><th scope="col">${tr("Total stage time", "전체 소요 시간")}</th>` : ""}
                </tr></thead>
                <tbody>${filter.methods.map(method => {
                    const score = row.methods[method.id];
                    const best = (value, maximum) => method.expected ? "" : winner(value, maximum);
                    return `<tr${method.expected ? ' class="expected-row"' : ""}><th scope="row">${itemLabel(method)}</th>
                        <td${best(score.found, bestFound)}>${decimal.format(score.found)}</td>
                        <td${best(score.witness_pairs, bestPairs)}>${decimal.format(score.witness_pairs)}</td>
                        ${native ? `<td${best(score.decision_seconds, bestDecision)}>${formatSeconds(score.decision_seconds)}</td>
                            <td${best(score.total_seconds, bestTotal)}>${formatSeconds(score.total_seconds)}</td>` : ""}</tr>`;
                }).join("")}</tbody></table></div>
            <p class="study-note">${tr(
                "A test is a witness when the new mutant's outcome differs from both the new original's outcome and the old mutant's outcome. One stable witness is enough to count a mutant. Each additional witness adds to the pair count.",
                "새 버전의 mutant에서 나온 결과가 새 버전의 원본 코드 결과와도, 부모 버전의 mutant 결과와도 다르면 해당 테스트가 witness입니다. 이 차이를 안정적으로 재현하는 witness가 하나만 있어도 mutant 하나를 찾은 것으로 셉니다. 같은 mutant에서 witness를 더 찾으면 쌍의 수만 늘어납니다.",
            )}</p>
            <p class="method-note">${tr(
                "Uniform random gives the analytical mean for sampling without replacement.",
                "균등 무작위 추출 행에는 테스트를 중복 없이 무작위로 고를 때의 기댓값을 표시합니다.",
            )}
                ${native ? tr(
                    "Decision time covers test selection. Total stage time adds prepared parent ranking, native builds, and test execution. Both sum measured times across commits.",
                    "선택 시간은 테스트를 고르는 데 걸린 시간입니다. 전체 소요 시간에는 미리 수집한 부모 버전의 기록으로 순위를 매긴 시간, 네이티브 빌드 시간, 테스트 실행 시간도 포함합니다. 두 값 모두 커밋별 실측 시간을 합산했습니다.",
                ) : tr(
                    "This schedule prefix reuses recorded outcomes from the 25% run and has no independent timing measurement.",
                    "25% 예산으로 실행해 기록한 결과 중 현재 예산 안에 드는 테스트만 집계했습니다. 이 예산에서 걸리는 시간은 따로 측정하지 않았습니다.",
                )}</p>`;
    };
    choose(container.querySelector(".study-controls"), update);
    update(state.testPercent);
}

function resultsView(container, cohort, state) {
    container.innerHTML = `
        <header class="study-head">
            <h1>${tr(`Results across ${cohort.commits} commits`, `${cohort.commits}개 커밋의 평가 결과`)}</h1>
            <p class="study-intro">${tr(
                "Does a ranking find the right mutants? Once those mutants are fixed, which tests reveal them?",
                "각 방법은 확인된 mutant를 얼마나 상위에 올렸을까요? 같은 mutant를 대상으로 하면 어떤 테스트가 차이를 드러낼까요?",
            )}</p>
        </header>
        ${segments([["rank", tr("Rank mutants", "mutant 순위")], ["filter", tr("Choose tests", "테스트 선택")]], state.stage, tr("Evaluation question", "평가 항목"))}
        <section class="study-body"></section>`;
    const panel = container.querySelector(".study-body");
    const update = id => {
        state.stage = id;
        if (id === "rank") rankingPanel(panel, cohort, state);
        else filterPanel(panel, cohort, state);
    };
    choose(container.querySelector(".study-controls"), update);
    update(state.stage);
}

function feedbackView(container, cohort, state) {
    const { proposal } = cohort;
    container.innerHTML = `
        <header class="study-head">
            <h1>${tr("Using feedback from earlier executions", "이전 실행 결과를 다음 커밋에 활용하기")}</h1>
            <p class="study-intro">${tr(
                "The proposed pipeline uses parent-revision observations and the outcomes of previous runs to rank mutants and choose tests for a new commit.",
                "제안한 파이프라인은 부모 버전에서 관측한 내용과 이전 커밋의 실행 결과를 활용해 새 커밋의 mutant 순위를 매기고 테스트를 고릅니다.",
            )}</p>
        </header>
        <ol class="study-flow" aria-label="${tr("Rolling feedback mechanism", "최근 커밋의 피드백을 반영하는 과정")}">
            <li class="flow-step"><strong>${tr("Earlier commits", "이전 커밋")}</strong>
                <p>${tr(
                    `Keep summaries of the pipeline's own executions from up to ${proposal.feedback_memory} earlier commits in the same project.`,
                    `같은 프로젝트에서 파이프라인이 직접 실행한 결과를 최근 ${proposal.feedback_memory}개 커밋까지 요약해 보관합니다.`,
                )}</p></li>
            <li class="flow-step"><strong>${tr("Current commit", "현재 커밋")}</strong>
                <p>${tr(
                    "Group candidates by parent test observations. Use earlier summaries when ranking mutants and selecting tests.",
                    "부모 버전의 테스트 결과가 같은 후보를 한 그룹으로 묶습니다. mutant 순위를 매기고 테스트를 고를 때는 앞선 커밋의 요약을 참고합니다.",
                )}</p></li>
            <li class="flow-step"><strong>${tr("After execution", "실행 후")}</strong>
                <p>${tr(
                    "Summarize this commit's observed results for future commits in the project.",
                    "같은 프로젝트의 다음 커밋에서 참고할 수 있도록 이번 커밋의 실행 결과를 요약합니다.",
                )}</p></li>
        </ol>
        <p class="method-note">${tr(
            `${proposal.feedback_order} If no earlier summary is available, mutant ranking uses grouped parent observations.`,
            "프로젝트마다 커밋 날짜순으로 처리하며, 현재 커밋보다 날짜가 앞선 커밋 중 가장 최근 것부터 피드백에 사용합니다. 이전 요약이 없으면 부모 버전의 관측값으로 그룹을 나눠 mutant 순위를 매깁니다.",
        )}</p>
        <section class="study-body">
            ${segments(proposal.models.map(model => [model.id, itemLabel(model)]), state.feedbackModel, tr("Model", "모델"))}
            <div class="study-feedback" aria-live="polite"></div>
        </section>`;
    const results = container.querySelector(".study-feedback");
    const update = id => {
        state.feedbackModel = id;
        const model = proposal.models.find(candidate => candidate.id === id);
        const bestRank = Math.max(...model.rank_hits);
        const bestFound = Math.max(...model.paths.map(path => path.found));
        const bestTime = Math.min(...model.paths.map(path => path.total_seconds));
        const bestMedian = Math.min(...model.paths.map(path => path.median_seconds));
        const name = itemLabel(model);
        results.innerHTML = `
            <h2 class="section-title">${tr(`Mutant ranking at K = ${proposal.mutant_budget}`, `K = ${proposal.mutant_budget}에서의 mutant 순위 평가`)}</h2>
            <div class="table-wrap"><table class="study-table">
                <caption>${tr(`${name} ranking with the same source window`, `동일한 소스 코드 범위에서 비교한 ${name} 순위 결과`)}</caption>
                <thead><tr><th scope="col">${tr("Inputs", "입력 정보")}</th><th scope="col">${tr("Found", "발견 수")} / ${cohort.confirmed}</th></tr></thead>
                <tbody>${proposal.rank_variants.map((variant, index) =>
                    `<tr><th scope="row">${itemLabel(variant)}</th><td${winner(model.rank_hits[index], bestRank)}>${model.rank_hits[index]}</td></tr>`
                ).join("")}</tbody>
            </table></div>
            <h2 class="section-title">${tr("End-to-end execution", "전체 파이프라인 실행 결과")}</h2>
            <p>${tr(
                `Each path can select different mutants and tests. Both review up to ${proposal.mutant_budget} mutants per commit and schedule ${proposal.test_percent}% of eligible tests per mutant, rounded up.`,
                `두 방법이 고르는 mutant와 테스트는 서로 다를 수 있습니다. 두 방법 모두 커밋당 최대 ${proposal.mutant_budget}개의 mutant를 검토하고, 각 mutant에서 실행할 수 있는 테스트의 ${proposal.test_percent}%를 선택합니다. 테스트 수는 올림합니다.`,
            )}</p>
            <div class="table-wrap"><table class="study-table">
                <caption>${tr(`${name} native end-to-end results`, `${name}으로 전체 파이프라인을 실제 실행한 결과`)}</caption>
                <thead><tr><th scope="col">${tr("Path", "실행 방법")}</th><th scope="col">${tr("Mutants found", "찾은 mutant")} / ${cohort.confirmed}</th>
                    <th scope="col">${tr("Pairs scheduled", "선택한 mutant–테스트 쌍")}</th><th scope="col">${tr("Median per commit", "커밋당 시간 중앙값")}</th>
                    <th scope="col">${tr("Stage time, summed", "전체 소요 시간 합계")}</th></tr></thead>
                <tbody>${model.paths.map(path => `<tr><th scope="row">${itemLabel(path)}</th>
                    <td${winner(path.found, bestFound)}>${path.found}<div class="bar-track" aria-hidden="true">
                        <i style="width:${100 * path.found / cohort.confirmed}%"></i></div></td>
                    <td>${number.format(path.scheduled_pairs)}</td>
                    <td${winner(path.median_seconds, bestMedian)}>${formatSeconds(path.median_seconds)}</td>
                    <td${winner(path.total_seconds, bestTime)}>${formatSeconds(path.total_seconds)}</td></tr>`).join("")}</tbody>
            </table></div>
            <p class="method-note">${tr(
                "Time sums context preparation, mutant and test selection, native build and execution, and feedback where applicable.",
                "소요 시간은 입력 자료 준비, mutant와 테스트 선택, 네이티브 빌드와 실행에 걸린 시간을 합한 값입니다. 피드백을 사용하는 방법에는 피드백 처리 시간도 포함합니다.",
            )}</p>`;
    };
    choose(container.querySelector(".study-controls"), update);
    update(state.feedbackModel);
}

export function renderStudy(container, cohort, view) {
    const state = {
        stage: "rank",
        rankBudget: cohort.ranking.budgets[0],
        testPercent: cohort.filtering.budgets[0].percent,
        feedbackModel: cohort.proposal.models[0].id,
        showRankingTimes: false,
    };
    const render = () => {
        if (view === "results") resultsView(container, cohort, state);
        if (view === "feedback") feedbackView(container, cohort, state);
    };
    render();
    return render;
}
