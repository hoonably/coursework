"""Convert recorded model sessions into a portable, timed text replay."""

import json
import math
from pathlib import Path
from inference import interpret, sol_request

TRACES = Path(__file__).resolve().parent / "traces"


def _read(name):
    return json.loads((TRACES / name).read_bytes())


def _qwen():
    row = _read("qwen.json")
    cap = row["capture"]
    original = row["archived"]["answer"]
    packet = json.loads(row["prompt"])
    index = row["test_group_index"]
    group = packet["test_groups"][index]
    alias = row["alias"]
    grade = int(cap["answer"][alias][index])
    same_answer = cap["answer"] == original
    archive_grade = int(original[alias][index])
    if (row["test"] not in group["tests"] or same_answer != row["matches_archived_answer"]
            or grade != row["test_group_grade"] or archive_grade != row["archived_test_group_grade"]):
        raise ValueError("The observed Qwen example and its archived group grade differ.")
    return {
        "id": "qwen", "model": "Qwen3-8B", "task": "Choose which tests to rerun",
        "result": interpret("qwen", cap["output"]),
        "lead": f"Qwen saw {cap['input_tokens']:,} input tokens. The featured mutation had the blind ID "
                f"{alias}. Each output digit grades one test group from 0 to 4.",
        "excerpt": (f"Mutant ID    {alias}\nTest group   {index+1} of {len(packet['test_groups'])}\n"
                    f"Family       {group['family']}\nFeatured ID  {row['test']}\n"
                    f"Task         Return one priority digit per group."),
        "packet": row["system"] + "\n\n" + row["prompt"],
        "sha": row["prompt_signature"],
        "provenance": (f"The four original signed test-filter requests were rebuilt and submitted together "
                       f"with the original sampling settings using {row['engine']}. "
                       "The checksum covers the model key, instruction, packet and output schema."),
        "timing_note": "A fresh capture of the original request. Play delivers the recorded chunks at their measured times.",
        "effect": (f"Follow ID {alias}. Its highlighted digit, group {index+1}, gives the --complement tests "
                   f"grade {grade} in this capture. In the original run this group received {archive_grade} and the first eight plain -c tests received 4. With fixed hash breaking ties, "
                   "cut/049 was ninth for this mutant. The 5% budget stopped at six."),
        "archived_note": "The study retained this parsed response and batch timing. " + (
            "The fresh capture reproduced all grades." if same_answer else "Some grades differ in the fresh capture."
        ),
        "archived_output": json.dumps(original, indent=2),
        "duration": cap["elapsed_seconds"], "first": cap["first_text_seconds"],
        "events": [{"t": e["seconds"], "text": e["text"]} for e in cap["events"] if e["text"]],
        "output": cap["output"], "tokens": cap["output_tokens"],
        "accounting": ("Time starts before batch submission and excludes model loading. The reported output "
                       "count includes generated token IDs with no visible text. Playback makes no model call."),
        "ko": {
            "task": "어떤 테스트를 먼저 다시 실행할까?",
            "lead": (f"Qwen에 입력한 토큰은 {cap['input_tokens']:,}개입니다. 모델에는 이 mutant를 익명 ID "
                     f"{alias}로 제시했습니다. 응답에서 숫자 한 자리는 테스트 그룹 하나의 우선순위(0~4점)를 나타냅니다."),
            "excerpt": (f"mutant ID      {alias}\n테스트 그룹    전체 {len(packet['test_groups'])}개 중 {index+1}번째\n"
                        f"테스트 유형    {group['family']}\n예시 테스트    {row['test']}\n"
                        "요청 사항      그룹별 우선순위를 숫자 한 자리로 반환"),
            "provenance": (f"원래 실험의 테스트 선별 요청 4건을 복원했습니다. 원래 샘플링 설정을 적용해 "
                           f"{row['engine']}로 요청 4건을 함께 실행했습니다. "
                           "검증에 사용한 체크섬에는 모델 키, 지시문, 입력 데이터, 출력 스키마가 모두 반영됩니다."),
            "timing_note": "원래 요청을 다시 실행해 기록한 응답입니다. 재생하면 각 텍스트 조각이 기록된 시점에 나타납니다.",
            "effect": (f"ID {alias}의 응답에서 강조한 {index+1}번째 숫자는 --complement 테스트 그룹의 "
                       f"점수입니다. 이번 실행에서는 {grade}점, 원래 실험에서는 {archive_grade}점을 받았습니다. "
                       "원래 실험에서 --complement 없이 -c를 쓰는 첫 8개 테스트는 4점을 받았습니다. "
                       "동점은 고정된 테스트 ID 해시로 정렬해 cut/049가 9번째였습니다. "
                       "예산 5%로는 앞의 6개만 실행했습니다."),
            "archived_note": "원래 실험에서는 응답을 파싱한 결과와 배치 실행 시간을 보관했습니다. " + (
                "이번에도 모든 그룹의 점수가 같았습니다." if same_answer else "이번에는 일부 그룹의 점수가 달랐습니다."
            ),
            "accounting": ("배치 제출 직전부터 시간을 쟀으며 모델 로딩 시간은 제외했습니다. "
                           "출력 토큰 수에는 화면에 문자가 표시되지 않은 토큰도 포함됩니다. "
                           "이 화면은 저장된 응답을 재생합니다."),
        },
        "alias": alias, "digit": index,
    }


def _sol():
    api, packet, _ = sol_request()
    events = [{"t": at, "text": chunk} for at, chunk in api["events"]]
    output = "".join(event["text"] for event in events)
    alias = interpret("sol", output)["alias"]
    current = json.loads(output)["ranking"]
    candidate = packet["candidates"][alias]
    return {
        "id": "sol", "model": "GPT-6.2 Sol (Low)", "task": "Rank eight candidate mutants",
        "result": {"ranking": current, "tier": api["service_tier"]},
        "lead": "Sol saw the commit intent and paired source windows. It returned the eight anonymous mutants "
                "in priority order and gave each a tier from 0 to 4.",
        "excerpt": (f"Commit   {packet['intent']['intent']}\nFile     {candidate['file']}\n"
                    f"Example  {alias} · {candidate['function']}\n"
                    f"Edit     {candidate['original']} → {candidate['replacement']}\n"
                    f"Source   {api['featured_line']}"),
        "packet": api["prompt"], "sha": api["prompt_sha256"],
        "provenance": "Verified blinded prompt and output schema. The API reported Fast.",
        "timing_note": "Replay the saved API response at its recorded pace.",
        "effect": ("The ordered list determines which mutants would be selected first. "
                   "The tier is a separate assessment on a scale from 0 to 4."),
        "first": api["first_visible_seconds"],
        "duration": api["elapsed_seconds"], "events": events, "output": output,
        "tokens": api["output_tokens"],
        "accounting": "Output tokens include reasoning tokens. Replay sends no API request.",
        "ko": {
            "task": "후보 mutant 8개의 우선순위 정하기",
            "lead": ("Sol에는 커밋의 목적과 변경 전후의 소스 코드 일부를 함께 제시했습니다. "
                     "Sol은 익명 ID로 표시한 mutant 8개를 우선순위대로 나열하고 각각에 0~4의 등급을 매겼습니다. "
                     "변경 전후에 다른 결과가 나타날 근거가 구체적일수록 등급이 높습니다."),
            "excerpt": (f"커밋 목적    {packet['intent']['intent']}\n파일         {candidate['file']}\n"
                        f"후보 예시    {alias} · {candidate['function']}\n"
                        f"변이 연산    {candidate['original']} → {candidate['replacement']}\n"
                        f"소스 코드    {api['featured_line']}"),
            "provenance": "블라인드 프롬프트와 출력 스키마를 검증했습니다. API는 Fast로 처리했습니다.",
            "timing_note": "저장된 API 응답을 당시 수신 속도로 재생합니다.",
            "effect": "순위는 어떤 mutant를 먼저 고를지 결정합니다. 등급은 순위와 별개로 매긴 0~4점입니다.",
            "accounting": "출력 토큰 수에는 추론 토큰이 포함됩니다. 기록 재생은 API를 호출하지 않습니다.",
        },
        "alias": alias, "digit": None,
    }


def traces():
    records = [_qwen(), _sol()]
    for r in records:
        events = r["events"]
        times = [e["t"] for e in events]
        if (not times or any(not math.isfinite(t) for t in times) or times != sorted(times)
                or times[0] < 0 or not math.isclose(times[0], r["first"], abs_tol=1e-5)
                or times[-1] > r["duration"] or "".join(e["text"] for e in events) != r["output"]):
            raise ValueError(f"Invalid timed response for {r['model']}")
    return records
