import os
import importlib.util
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_LAUNCHER = REPO_ROOT / "scripts" / "train_anchor_auto_wr.sh"
VQA_EVAL_LAUNCHER = REPO_ROOT / "scripts" / "eval_vqa.sh"
TRAIN_PREPROCESS_LAUNCHER = REPO_ROOT / "scripts" / "preprocess_train.sh"
sys.path.insert(0, str(REPO_ROOT))


class ReleaseTrainingContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        temp_path = Path(cls.temp_dir.name)
        fake_torchrun = temp_path / "torchrun"
        fake_torchrun.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n', encoding="utf-8")
        fake_torchrun.chmod(fake_torchrun.stat().st_mode | stat.S_IXUSR)

        env = os.environ.copy()
        env["PATH"] = f"{temp_path}{os.pathsep}{env['PATH']}"
        env["OUTDIR"] = str(temp_path / "output")
        result = subprocess.run(
            ["bash", str(TRAIN_LAUNCHER)],
            cwd=REPO_ROOT,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        cls.args = result.stdout.splitlines()

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def argument_value(self, name):
        self.assertIn(name, self.args)
        index = self.args.index(name)
        return self.args[index + 1]

    def test_public_launcher_has_no_visible_range_penalty(self):
        self.assertNotIn("--out_of_window_penalty_lambda", self.args)

    def test_public_launcher_uses_split_association_and_grounding_prompts(self):
        self.assertEqual(self.argument_value("--prompt_split"), "True")
        self.assertEqual(self.argument_value("--video_first"), "False")

    def test_public_launcher_uses_sumground_identity(self):
        self.assertEqual(self.argument_value("--run_name"), "sumground-qwen25vl-7b")

    def test_public_launcher_pins_paper_seeds(self):
        self.assertEqual(self.argument_value("--seed"), "42")
        self.assertEqual(self.argument_value("--data_seed"), "42")


class PaperObjectiveContractTest(unittest.TestCase):
    def test_combines_grounding_and_association_rewards_without_auxiliary_penalty(self):
        spec = importlib.util.find_spec("src.open_r1.objectives")
        self.assertIsNotNone(spec, "src.open_r1.objectives must implement the published objective")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        total_reward = module.combine_task_rewards(
            grounding_rewards=0.50,
            association_rewards=0.40,
            association_weight=0.10,
        )

        self.assertAlmostEqual(total_reward, 0.54)

    def test_visual_cache_stage_counts_toward_grounding_coverage(self):
        spec = importlib.util.find_spec("src.open_r1.objectives")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        self.assertTrue(
            module.context_covers_positive_stage(
                stage_values=[0.0, 0.0, 1.0, 0.0],
                summary_stage_indices=[0, 1],
                cached_visual_stage_indices=[2],
            )
        )


class RolloutTraceContractTest(unittest.TestCase):
    def test_rollout_trace_exports_cached_visual_stage_indices(self):
        source = (
            REPO_ROOT
            / "sumground"
            / "modeling"
            / "my_qwen_function_v6_stage_gate_suffix_yesno_anchor_rl.py"
        ).read_text(encoding="utf-8")

        self.assertIn('"cached_visual_stage_indices"', source)
        self.assertIn("cached_visual_stage_indices=cached_visual_stage_indices", source)


class PublicPathContractTest(unittest.TestCase):
    def test_training_entrypoint_has_no_author_local_default_paths(self):
        source = (
            REPO_ROOT
            / "src"
            / "open_r1"
            / "grpo_video_selective_grad_two_task_stage_gate_suffix_yesno_anchor_rl_auto_wr.py"
        ).read_text(encoding="utf-8")

        self.assertNotIn("/share/wy/", source)


class PublicPackageLayoutTest(unittest.TestCase):
    def test_sumground_modeling_and_vqa_packages_are_importable(self):
        from sumground.evaluation.vqa.summarize_results import get_main_score
        from sumground.modeling.stage_time_utils import build_gt_stage_indices

        gt_stage_indices, _ = build_gt_stage_indices(
            num_segments=4,
            summary_num=2,
            second_per_grid_t=1.0,
            solution=[2.5, 3.5],
        )

        self.assertEqual(gt_stage_indices, [1])
        self.assertEqual(get_main_score("egoschema", {"acc": 87.5}), 87.5)

    def test_temporal_grounding_prompt_has_a_public_domain_name(self):
        from sumground.prompts import TemporalGroundingPrompts

        rendered_prompt = TemporalGroundingPrompts.TEMPLATE_STAGE1.replace(
            "[EVENT]", "the person opens the door"
        )

        self.assertIn("the person opens the door", rendered_prompt)
        self.assertIn("<answer>", rendered_prompt)
        self.assertNotIn("[EVENT]", rendered_prompt)

    def test_preprocess_launcher_uses_the_public_data_module(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            fake_python = temp_path / "python"
            call_log = temp_path / "python-calls.txt"
            fake_python.write_text(
                '#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "$FAKE_PYTHON_LOG"\n',
                encoding="utf-8",
            )
            fake_python.chmod(fake_python.stat().st_mode | stat.S_IXUSR)
            env = os.environ.copy()
            env.update(
                {
                    "PATH": f"{temp_path}{os.pathsep}{env['PATH']}",
                    "FAKE_PYTHON_LOG": str(call_log),
                    "MODEL_NAME_OR_PATH": "Qwen/test-model",
                    "NUM_WORKERS": "2",
                    "DATASETS": "ego4d_naq",
                }
            )

            subprocess.run(
                ["bash", str(TRAIN_PREPROCESS_LAUNCHER)],
                cwd=REPO_ROOT,
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )

            self.assertEqual(
                call_log.read_text(encoding="utf-8").splitlines(),
                [
                    "-m sumground.data.preprocess --dataset ego4d_naq "
                    "--model_name Qwen/test-model --num_workers 2"
                ],
            )

    def test_vqa_launcher_uses_importable_module_entrypoints(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            fake_python = temp_path / "python"
            call_log = temp_path / "python-calls.txt"
            fake_python.write_text(
                '#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "$FAKE_PYTHON_LOG"\n',
                encoding="utf-8",
            )
            fake_python.chmod(fake_python.stat().st_mode | stat.S_IXUSR)
            env = os.environ.copy()
            env.update(
                {
                    "PATH": f"{temp_path}{os.pathsep}{env['PATH']}",
                    "FAKE_PYTHON_LOG": str(call_log),
                    "MODEL_PATH": str(temp_path / "checkpoint"),
                    "GPU_LIST": "0",
                    "BENCHMARKS": "egoschema",
                    "OUTPUT_ROOT": str(temp_path / "results"),
                }
            )

            subprocess.run(
                ["bash", str(VQA_EVAL_LAUNCHER)],
                cwd=REPO_ROOT,
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )

            calls = call_log.read_text(encoding="utf-8").splitlines()
            self.assertIn(
                "-m sumground.evaluation.vqa.eval_qwen25vl_allbench "
                "--benchmark egoschema "
                f"--model_path {temp_path / 'checkpoint'} "
                f"--output_dir {temp_path / 'results' / 'egoschema'} "
                "--curr_idx 0 --total_idx 1",
                calls,
            )
            self.assertIn("-m sumground.evaluation.vqa.summarize_results", calls)


if __name__ == "__main__":
    unittest.main()
