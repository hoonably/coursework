from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
import json

from pipeline.agents import ContextAgent
from dataset.commons_io import Deadline, Execution, Mutant
from pipeline.engine import run_revision
from pipeline.history import History
from pipeline.local_model import QwenLocal
from pipeline.logit_policy import contexts, predictions, prioritizations
from pipeline.policy import decide, rank
from pipeline.reasoning import Reasoning
from pipeline.run_log import RunLog


class PredictionTests(TestCase):
    def test_fixed_threshold_routes_only_pairs_strictly_above_it(self):
        mutant = Mutant(0, "return", "NEGATE", "true", "false", "method")
        revision = SimpleNamespace(
            commit="new", diff="", mutants=(mutant,), methods={"method": "boolean method() {}"},
            tests={"slow": "slow", "at_threshold": "at_threshold"},
            coverage={"slow": Execution("N", 0.201, [1], [1]),
                      "at_threshold": Execution("N", 0.2, [1], [1])},
        )
        settings = SimpleNamespace(no_prediction=False, no_reuse=False, full=True, confidence=0.9,
                                   audit_every=5, prediction_threshold=0.2)
        llm = Mock(spec=Reasoning, can_call=True, estimate=0.8, calls=[])
        llm.predict.return_value = {"0": {"result": "N", "confidence": 0.99, "rationale": "assertion passes"}}
        student = Mock()
        student.predict_many.return_value = []
        with ThreadPoolExecutor(max_workers=1) as pool, patch("pipeline.engine.execute", return_value=Execution(
            "N", 0.2, [1], [1], 0,
        )) as runner:
            _, rows = run_revision("ai", revision, None, History(), llm, settings, pool, Deadline(5),
                                   decision_student=student)

        self.assertEqual([row.decision for row in rows], ["PREDICT", "EXECUTE"])
        self.assertEqual(rows[0].inferred, "N")
        student.predict_many.assert_called_once_with([])
        llm.predict.assert_called_once()
        runner.assert_called_once()

    def run_with_predictions(self, predictions):
        mutant = Mutant(0, "return", "NEGATE", "true", "false", "method")
        revision = SimpleNamespace(
            commit="new", diff="", mutants=(mutant,), methods={"method": "boolean method() {}"},
            tests={name: name for name in ("first", "second")},
            coverage={name: Execution("N", 5, [1], [1]) for name in ("first", "second")},
        )
        settings = SimpleNamespace(no_prediction=False, no_reuse=False, full=False, confidence=0.9, audit_every=5)
        llm = Mock(spec=Reasoning, can_call=True, estimate=0.5, calls=[])
        llm.predict.side_effect = predictions
        with ThreadPoolExecutor(max_workers=1) as pool, patch("pipeline.engine.execute", return_value=Execution(
            "N", 0.5, [1], [1], 0,
        )) as runner:
            report, rows = run_revision("ai", revision, None, History(), llm, settings, pool, Deadline(5))
        return report, rows, runner

    def test_tentative_kill_does_not_stop_partial_run_or_create_origin(self):
        report, rows, runner = self.run_with_predictions([
            {"0": {"result": "K", "confidence": 0.97, "rationale": "plausible failure"}},
            {"0": {"result": "N", "confidence": 0.51, "rationale": "uncertain"}},
        ])
        self.assertEqual(report["accepted_predictions"], 1)
        self.assertEqual(rows[0].inferred, "K")
        self.assertIsNone(rows[0].origin)
        self.assertFalse(rows[0].confirmed_kill)
        self.assertEqual(rows[1].actual, "N")
        runner.assert_called_once()

    def test_bad_model_output_executes_pairs(self):
        report, rows, runner = self.run_with_predictions([
            {"0": {"result": "K", "confidence": True, "rationale": "invalid confidence"}},
            {},
        ])
        self.assertEqual(report["accepted_predictions"], 0)
        self.assertEqual([row.actual for row in rows], ["N", "N"])
        self.assertEqual(runner.call_count, 2)


class ApiLogTests(TestCase):
    def test_api_events_record_response_without_credentials(self):
        body = {"output": [{"content": [{"type": "output_text", "text": '{"case": {"infection": "observed"}}'}]}],
                "usage": {"input_tokens": 30, "output_tokens": 10}}
        with TemporaryDirectory() as folder:
            log = RunLog(Path(folder))
            client = Reasoning({"OPENAI_API_KEY": "private-test-key"}, "gpt-6.1-terra", Deadline(5), True, 1, 1, log=log)
            with patch("pipeline.reasoning.urlopen", return_value=BytesIO(json.dumps(body).encode())):
                client.reflect({"case": {}}, "raw", "parent")
            log.flush()
            contents = (log.path / "events.jsonl").read_text(encoding="utf-8")
            self.assertNotIn("private-test-key", contents)
            request, response = map(json.loads, contents.splitlines())
            self.assertEqual(request["event"], "api_request")
            self.assertEqual(response["response"]["case"]["infection"], "observed")
            self.assertEqual(log.counts(["raw"])["raw"]["api_requests"]["reflection"], 1)


class LlmPolicyTests(TestCase):
    def test_model_plans_every_pair_and_only_allowed_actions_apply(self):
        mutant = Mutant(0, "return", "NEGATE", "true", "false", "method")
        revision = SimpleNamespace(
            commit="new", diff="", target="    private int field;", mutants=(mutant,),
            methods={"method": "boolean method() {}", "helper": "int helper() {}"},
            tests={"first": "void first() {}", "second": "void second() {}"},
            coverage={"first": Execution("N", 2, [1], [1]), "second": Execution("N", 2, [0], [0])},
        )
        prediction = Mock(can_call=True, estimate=1)
        settings = SimpleNamespace(no_prediction=False, no_reuse=False)
        model = Mock(can_call=True)
        model.decide.side_effect = [
            {"0/0": {"context_request": "helper"}, "0/1": "REUSE"},
            {"0/0": "EXECUTE"},
        ]
        model.select_context.return_value = {"0/0": ["helper"]}
        model.prioritize.return_value = {"0": [1, 0]}

        actions = decide(revision, None, History(), prediction, settings, model, ContextAgent(model))

        self.assertEqual(actions[0, "first"], ("EXECUTE", "LLM selected an allowed action", "llm"))
        self.assertEqual(actions[0, "second"], ("SKIP", "uncovered", "local_fallback"))
        self.assertEqual(set(model.decide.call_args_list[0].args[0]["pairs"]), {"0/0", "0/1"})
        self.assertEqual(list(model.decide.call_args_list[1].args[0]["context"]["0/0"]["related_methods"]), ["helper"])
        self.assertEqual(rank(revision, {0: {"first": 2, "second": 1}}, actions, model),
                         {"0": {"second": 2, "first": 1}})

    def test_qwen_decision_uses_returned_token_scores(self):
        native_response = [{"tokens_evaluated": 60, "tokens_predicted": 1, "completion_probabilities": [{
            "token": "A", "prob": 0.2,
            "top_probs": [{"token": "A", "prob": 0.2}, {"token": "B", "prob": 0.8}],
        }]}]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            binary, gguf = root / "server", root / "weights"
            binary.touch()
            gguf.touch()
            local = QwenLocal(binary, gguf, root)
            local.url = "http://127.0.0.1:12345"
            local.opener = Mock()
            local.opener.open.return_value = BytesIO(json.dumps(native_response).encode())
            client = Reasoning({}, "qwen3-8b", Deadline(5), True, 1, 1, transport=local)
            decision = client.decide({"pairs": {"0/0": [["REUSE", "EXECUTE"], 1, 1, "K", 2],
                                                 "0/1": [["SKIP"], 0, 0, None, 2]}}, "commit")
            self.assertEqual(decision, {"0/0": "REUSE"})
            request = local.opener.open.call_args.args[0]
            payload = json.loads(request.data)
            self.assertEqual((payload["n_predict"], len(payload["prompt"])), (1, 1))
            self.assertEqual(client.calls[0]["response_mode"], "logprobs")

    def test_qwen_discrete_agents_use_scores_instead_of_prose(self):
        client = Mock()
        client.classify.return_value = {"case": {"A": 0.2, "B": 0.7, "C": 0.1}}
        result = predictions(client, {"case": {"mutation": "x"}}, "commit")
        self.assertEqual(result["case"]["result"], "N")
        self.assertAlmostEqual(result["case"]["confidence"], 0.7 / 0.9)
        self.assertEqual(contexts(client, {"case": {"request": "reader",
                         "related_methods": {"unrelated": "void f()", "read": "int read()"}}}, "commit"),
                         {"case": ["read"]})
        self.assertEqual(prioritizations(client, {"test_names": ["first", "second"], "mutants": {"case": {
            "mutation": "x", "tests": [[1, 1, 1, 1, "EXECUTE"], [1, 2, 1, 1, "EXECUTE"]]
        }}}, "commit"), {"case": [1, 0]})

    def test_distilbert_scores_only_ambiguous_pairs_and_cannot_choose_invalid_reuse(self):
        mutant = Mutant(0, "return", "NEGATE", "true", "false", "method")
        revision = SimpleNamespace(commit="new", mutants=(mutant,), tests={"covered": "", "uncovered": ""},
                                   coverage={"covered": Execution("N", 2, [1], [1]),
                                             "uncovered": Execution("N", 2, [0], [0])})
        student = Mock()
        student.predict_many.return_value = ["REUSE"]
        result = decide(revision, None, History(), Mock(can_call=True, estimate=1),
                        SimpleNamespace(no_prediction=False, no_reuse=False), None, ContextAgent(), student)
        self.assertEqual([row["test"] for row in student.predict_many.call_args.args[0]], ["covered"])
        self.assertEqual(result[0, "covered"][0::2], ("PREDICT", "local_fallback"))
        self.assertEqual(result[0, "uncovered"][0::2], ("SKIP", "constraint"))
