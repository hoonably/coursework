export function renderPipeline(root, data, {tr, esc}) {
    const {matrix, testNames, budget, total, fileMutants, rank} = data;
    const pairs = matrix.flatMap((columns, i) => columns.map(j => [i+1,j+1]));
    let step = 0;
    const stages = [
        ["Select mutants", "mutant 선택", "Which copies should we test?", "어떤 mutant를 검사할까요?",
            "A mutant is a copy with one deliberate edit. We use earlier test results to keep 20 of 53 candidates. The LLM sees the file diff and test descriptions separately.",
            "mutant는 코드 한 곳에 일부러 오류를 넣은 복사본입니다. 이전 commit에서 테스트가 많이 잡아낸 mutant부터 53개 중 20개를 고릅니다."],
        ["Rank tests", "테스트 정렬", "One ranking for the entire file", "파일 하나에 테스트 순위 하나",
            "Sol scores each test from 0 to 4 using the diff and test descriptions. We combine scores across batches and break ties by test ID hash. All 20 mutants share this order.",
            "Sol은 diff와 테스트 설명을 보고 테스트마다 0~4점을 줍니다. 여러 요청의 점수를 모아 정렬하고 동점은 ID의 hash로 가릅니다. mutant마다 다시 채점할 필요가 없습니다."],
        ["Apply cutoff", "상위 25% 선택", "Where do we stop?", "어디까지 실행할까요?",
            "We round 314 ÷ 4 up to 79. Test #79 runs, #80 does not. We freeze this list before seeing any results from the new commit.",
            "314개를 4로 나누고 올림하면 79개입니다. 79위는 실행하고 80위부터는 생략합니다. 새 commit의 실행 결과를 보기 전에 이 목록을 확정합니다."],
        ["Run tests", "각각 실행", "Share the order, run each pair", "순위는 공유하고 실행은 따로 합니다",
            "Each row gets the same 79 tests. That makes 1,580 mutant–test runs instead of 6,280 for the full grid. The same test can behave differently on each mutant.",
            "한 줄이 mutant 하나입니다. 같은 테스트라도 mutant에 따라 결과가 달라져 각각 실행합니다. 전체 조합은 6,280쌍이고 이 중 1,580쌍을 실행했습니다."],
        ["Find witnesses", "witness 확인", "Which tests exposed a change?", "어떤 테스트가 차이를 드러냈을까요?",
            "The highlighted pairs caught a mutant after the commit and behaved differently on the previous mutant. Follow test #3 on M11 in the code walkthrough.",
            "강조한 칸은 새 mutant의 결과가 새 원본과도, 이전 mutant와도 달랐던 쌍입니다. 이런 쌍을 witness라고 합니다. 다음 화면에서 M11의 3위 테스트를 코드로 따라가 봅시다."],
    ];
    function draw() {
        const t = (i, n) => tr(stages[i][n], stages[i][n+1]);
        const bars = Array.from({length:total},(_,i)=>`<i class="${i<budget?'kept':''}"></i>`).join("");
        const sample = step === 0 ? [...data.ranking].sort((a,b)=>a.name.localeCompare(b.name)) : data.ranking;
        const rows = matrix.map((hits,i)=>`<div class="pipe-row" style="--row:${i}">
            <span>M${i+1}</span><div class="pipe-run">${hits.map(j=>`<i style="left:${100*j/budget}%" title="M${i+1} · #${j+1} ${esc(testNames[j])}"></i>`).join("")}</div>
            <b>${hits.length||"–"}</b></div>`).join("");
        root.innerHTML=`<section class="pipeline" data-phase="${step}">
            <h1>${tr("How DeltaAgents chooses tests","DeltaAgents는 어떤 테스트를 고를까?")}</h1>
            <p>${tr("Commons CLI-37 · One changed file, 20 selected mutants and 314 available tests.","Commons CLI-37에서 파일 하나가 바뀌었습니다. 선택한 mutant 20개마다 테스트 314개를 모두 실행해야 할까요?")}</p>
            <div class="pipe-map">
              <section class="pipe-input"><h2>${tr("Read the commit","변경 내용과 이전 기록")}</h2>
              <strong>${esc(data.file)}</strong>
              <div class="pipe-diff"><code>− token.substring(1, 2)</code><code>+ token.substring(1)</code></div>
              <p>${tr("File diff + test descriptions","파일 diff와 테스트 설명")}</p>
              <div class="pipe-history"><strong>${tr("Parent test results","이전 commit의 실행 기록")}</strong>
              <div class="pipe-dots">${Array.from({length:data.candidates},(_,i)=>`<i class="${i<fileMutants?'chosen':''}"></i>`).join("")}</div>
              <b>${tr("20 of 53 mutants selected","mutant 53개 중 20개 선택")}</b></div></section>
              <section class="pipe-order"><h2>${tr("Rank once per file","파일별로 한 번 정렬")}</h2>
              <strong>${step===0 ? tr("Candidate tests · sample", "테스트 후보 일부") : tr("Sol · Priority scores","Sol이 매긴 우선순위")}</strong>
              <div class="pipe-ranks">${sample.map(({rank:n,name,grade},i)=>`${i===3?'<div class="pipe-gap">···</div>':""}<div data-order="${n}" class="pipe-test ${n===rank?"tracked":""} ${n>budget?"omitted-test":""}"><b>#${n}</b><code title="${esc(name)}">${esc(name)}</code><span>${grade}/4</span></div>`).join("")}</div>
              <div class="pipe-bars" aria-hidden="true">${bars}</div>
              <div class="pipe-legend"><b>${tr("Run 79","79개 실행")}</b><span>${tr("Skip 235","235개 생략")}</span></div></section>
              <section class="pipe-output"><h2>${tr("Run on each mutant","mutant마다 따로 실행")}</h2>
              <div class="pipe-scale"><span>Mutant</span><span>${tr("Test rank 1 → 79","테스트 순위 1 → 79")}</span><span>Witness</span></div>
              <div class="pipe-grid" role="img" aria-label="${tr("79 tests on 20 mutants","mutant 20개에 테스트 79개씩")}">${rows}</div>
              <div class="pipe-result">${step===4?tr(`${pairs.length} witnesses across 2 mutants`,`mutant 2개에서 witness ${pairs.length}쌍`):tr("20 × 79 test runs","20 × 79회 실행")}</div></section>
            </div>
            <nav class="pipe-stages">${stages.map((_,i)=>`<button data-phase-id="${i}" ${step===i?'aria-current="step"':""}>${i+1}. ${t(i,0)}</button>`).join("")}</nav>
            <div class="pipe-narration"><div aria-live="polite"><h2>${t(step,2)}</h2><p>${t(step,4)}</p></div>
            <div class="pipe-controls"><button id="pipe-prev" ${step===0?'disabled':''}>${tr("Back","이전")}</button>
            ${step < stages.length - 1 ? `<button class="primary" id="pipe-next">${t(step+1,0)} →</button>` : ""}</div></div>
            </section>`;
        root.querySelectorAll("[data-phase-id]").forEach(el=>el.onclick=()=>move(+el.dataset.phaseId));
        root.querySelector("#pipe-prev").onclick=()=>move(step-1);
        root.querySelector("#pipe-next")?.addEventListener("click", () => move(step+1));
    }
    function move(next) {
        if(next===stages.length) return document.querySelector('[data-view="presentation"]').click();
        if(next<0||next===step)return;
        const oldStep=step;
        const positions = new Map([...root.querySelectorAll(".pipe-test")].map(el=>[el.dataset.order, el.getBoundingClientRect().top]));
        step=next;
        draw();
        if(matchMedia("(prefers-reduced-motion: reduce)").matches)return;
        const animate=(sel,frames,delay,duration)=>root.querySelectorAll(sel).forEach((el,i)=>el.animate(frames,{delay:i*delay,duration,fill:"backwards",easing:"ease-out"}));
        if (step===1 && oldStep===0 && matchMedia("(min-width:961px)").matches) {
            for (const el of root.querySelectorAll(".pipe-test")) {
                const offset = positions.get(el.dataset.order) - el.getBoundingClientRect().top;
                el.animate([{transform:"translateY("+offset+"px)"},{transform:"none"}], {duration:650,easing:"cubic-bezier(.2,.7,.22,1)"});
            }
        }
        if(step===2)animate(".pipe-bars .kept",[{transform:"scaleY(.1)"},{transform:"scaleY(1)"}],5,230);
        if(step===3 && oldStep<3 && matchMedia("(min-width:961px)").matches){
            const start=root.querySelector(".pipe-bars").getBoundingClientRect();
            root.querySelectorAll(".pipe-run").forEach((el,i)=>{
                const end=el.getBoundingClientRect();
                el.animate([{transform:`translate(${start.left-end.left}px,${start.top-end.top}px) scaleX(${start.width*budget/total/end.width})`,opacity:0},{opacity:1,offset:.2},{transform:"none",opacity:1}],{duration:580,delay:i*45,fill:"backwards",easing:"cubic-bezier(.2,.7,.22,1)"});
            });
        }
        if(step===3 && matchMedia("(max-width:960px)").matches)animate(".pipe-run",[{transform:"scaleX(0)"},{transform:"none"}],30,360);
        if(step===4)animate(".pipe-run i",[{transform:"scale(0)"},{transform:"scale(1)"}],95,260);
    }
    document.addEventListener("keydown",e=>{
        if(!root.querySelector(".pipeline")||e.altKey||e.ctrlKey||e.metaKey||e.shiftKey)return;
        const delta={ArrowLeft:-1,ArrowRight:1,PageDown:1,PageUp:-1}[e.key];
        if(delta){e.preventDefault();move(step+delta)}
    });
    draw();
    return draw;
}
