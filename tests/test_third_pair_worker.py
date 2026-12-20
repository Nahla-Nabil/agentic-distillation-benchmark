"""evaluation/third_pair_worker.py's own bits (result_path, describe, constants) - no GPU, no
network. Job parsing/running is tested once in tests/test_worker_utils.py and reused here."""

from adbench.evaluation.third_pair_worker import (
    STUDENT_KEY,
    TASK_SET,
    describe_pair3_result,
    loss_log_repo_path,
    parse_jobs,
    result_path,
    run_jobs,
    split_jobs,
)
from adbench.training.train import load_experiment_config, resolve_training_config


def test_result_path_matches_the_tag_layout_used_by_the_pipeline():
    assert result_path(2, "sft_only") == "runs/v2-seed2/results/stages/pair3_sft_only.json"
    assert result_path(0, "base") == "runs/v2-seed0/results/stages/pair3_base.json"
    assert result_path(1, "distilled_olmo") == "runs/v2-seed1/results/stages/pair3_distilled_olmo.json"


def test_result_path_never_collides_with_the_other_two_pairs():
    from adbench.evaluation.second_pair_worker import result_path as pair2_result_path

    for seed, cond in ((0, "sft_only"), (0, "base")):
        assert result_path(seed, cond) != pair2_result_path(seed, cond)


def test_loss_log_repo_path_is_namespaced_away_from_the_other_pairs_logs():
    assert loss_log_repo_path(1, "distilled_olmo") == "runs/v2-seed1/results/training_logs/pair3_distilled_olmo.jsonl"


def test_describe_pair3_result():
    rows = [{"success": True, "train_steps": 24}, {"success": False, "train_steps": 24}]
    assert describe_pair3_result(rows) == "24 train steps, 2 eval tasks, success 0.500"
    assert describe_pair3_result([]) == "? train steps, 0 eval tasks, success 0.000"


def test_uses_the_olmo_student_and_the_shared_unseen_tools_task_set():
    assert STUDENT_KEY == "student_olmo"
    assert TASK_SET == "unseen_tools"


def test_reexported_job_helpers_are_the_shared_ones():
    from adbench.evaluation import worker_utils

    assert parse_jobs is worker_utils.parse_jobs
    assert split_jobs is worker_utils.split_jobs
    assert run_jobs is worker_utils.run_jobs


def test_the_conditions_this_worker_relies_on_exist_and_point_at_this_pairs_own_teachers():
    cfg = load_experiment_config("configs/experiment.yaml")
    assert resolve_training_config(cfg, "sft_only").kd.kd_weight == 0.0
    distilled = resolve_training_config(cfg, "distilled_olmo")
    assert (distilled.kd.kd_weight, distilled.teacher_key) == (0.5, "teacher_olmo")
    self_distill = resolve_training_config(cfg, "self_distill_olmo")
    assert (self_distill.kd.kd_weight, self_distill.teacher_key) == (0.5, "teacher_self_olmo")


def test_models_config_has_this_pairs_three_entries_with_matching_lora_setup():
    models = load_experiment_config("configs/models.yaml")
    for key in ("teacher_olmo", "teacher_self_olmo", "student_olmo"):
        assert key in models, key
    student = models["student_olmo"]
    assert student["hf_id"] == "allenai/OLMo-2-0425-1B-Instruct"
    assert models["teacher_self_olmo"]["hf_id"] == student["hf_id"]  # self-teacher = the student's own base
    assert models["teacher_olmo"]["hf_id"] != student["hf_id"]
    assert student["lora"]["r"] == 16


def test_olmo7b_pair_uses_its_own_prefix_and_never_collides_with_the_1b_pair():
    from adbench.evaluation.third_pair_worker import PAIRS

    assert PAIRS["olmo7b"] == ("student_olmo7", "pair4")
    assert result_path(1, "sft_only", "olmo7b") == "runs/v2-seed1/results/stages/pair4_sft_only.json"
    assert result_path(1, "sft_only", "olmo7b") != result_path(1, "sft_only")
    assert loss_log_repo_path(2, "distilled_olmo7", "olmo7b") == (
        "runs/v2-seed2/results/training_logs/pair4_distilled_olmo7.jsonl"
    )


def test_default_pair_is_unchanged_so_existing_pair3_results_still_resolve():
    from adbench.evaluation.third_pair_worker import DEFAULT_PAIR

    assert DEFAULT_PAIR == "olmo1b"
    assert result_path(0, "base") == "runs/v2-seed0/results/stages/pair3_base.json"


def test_olmo7b_conditions_and_models_point_at_their_own_teachers():
    cfg = load_experiment_config("configs/experiment.yaml")
    d = resolve_training_config(cfg, "distilled_olmo7")
    s = resolve_training_config(cfg, "self_distill_olmo7")
    assert (d.kd.kd_weight, d.teacher_key) == (0.5, "teacher_olmo13")
    assert (s.kd.kd_weight, s.teacher_key) == (0.5, "teacher_self_olmo7")
    models = load_experiment_config("configs/models.yaml")
    assert models["student_olmo7"]["hf_id"] == "allenai/OLMo-2-1124-7B-Instruct"
    assert models["teacher_self_olmo7"]["hf_id"] == models["student_olmo7"]["hf_id"]
    assert models["teacher_olmo13"]["hf_id"] == "allenai/OLMo-2-1124-13B-Instruct"
    assert models["student_olmo7"]["lora"]["r"] == 16


def test_anchor_sft_condition_is_a_kd_condition_with_its_own_teacher_entry():
    from adbench.evaluation.third_pair_worker import ANCHOR_SFT_CONDITION, ANCHOR_SFT_TEACHER_KEY
    from adbench.training.train import ALL_CONDITIONS, load_experiment_config, resolve_training_config

    exp = load_experiment_config("configs/experiment.yaml")
    models = load_experiment_config("configs/models.yaml")
    assert ANCHOR_SFT_CONDITION in ALL_CONDITIONS
    cfg = resolve_training_config(exp, ANCHOR_SFT_CONDITION)
    assert cfg.kd.kd_weight > 0 and cfg.teacher_key == ANCHOR_SFT_TEACHER_KEY
    # same KD recipe as the base-anchored self-distillation it is compared with
    ref = resolve_training_config(exp, "self_distill_olmo7")
    assert (cfg.kd.kd_weight, cfg.kd.temperature) == (ref.kd.kd_weight, ref.kd.temperature)
    assert models[ANCHOR_SFT_TEACHER_KEY]["role"] == "teacher"


def test_anchor_teacher_models_config_points_at_the_checkpoint_without_mutating():
    from adbench.evaluation.third_pair_worker import ANCHOR_SFT_TEACHER_KEY, anchor_teacher_models_config
    from adbench.training.train import load_experiment_config

    models = load_experiment_config("configs/models.yaml")
    out = anchor_teacher_models_config(models, "/tmp/ckpt")
    assert out[ANCHOR_SFT_TEACHER_KEY]["hf_id"] == "/tmp/ckpt"
    assert out[ANCHOR_SFT_TEACHER_KEY]["load_in_4bit"] is True
    assert models[ANCHOR_SFT_TEACHER_KEY]["hf_id"] == "RUNTIME_SFT_CHECKPOINT"
    assert result_path(0, "anchor_sft_olmo7", "olmo7b").endswith("pair4_anchor_sft_olmo7.json")


def test_round8_fp32_conditions_turn_on_kd_fp32_and_keep_the_recipe():
    from adbench.evaluation.third_pair_worker import ANCHOR_SFT_CONDITIONS
    from adbench.training.train import load_experiment_config, resolve_training_config

    exp = load_experiment_config("configs/experiment.yaml")
    for new, old in (("self_distill_olmo7_fp32", "self_distill_olmo7"), ("anchor_sft_olmo7_fp32", "anchor_sft_olmo7")):
        a, b = resolve_training_config(exp, new), resolve_training_config(exp, old)
        assert a.kd.fp32 is True and b.kd.fp32 is False
        assert (a.kd.kd_weight, a.kd.temperature, a.teacher_key) == (b.kd.kd_weight, b.kd.temperature, b.teacher_key)
    assert "anchor_sft_olmo7_fp32" in ANCHOR_SFT_CONDITIONS


def test_granite_pair_is_registered_with_its_own_prefix_and_configs():
    from adbench.evaluation.third_pair_worker import PAIRS
    from adbench.training.train import ALL_CONDITIONS, load_experiment_config, resolve_training_config

    assert PAIRS["granite"] == ("student_granite", "pair5")
    assert result_path(0, "sft_only", "granite") == "runs/v2-seed0/results/stages/pair5_sft_only.json"
    models = load_experiment_config("configs/models.yaml")
    exp = load_experiment_config("configs/experiment.yaml")
    assert models["student_granite"]["hf_id"] == models["teacher_self_granite"]["hf_id"]
    assert models["teacher_granite8b"]["role"] == "teacher"
    for cond, teacher in (("distilled_granite", "teacher_granite8b"), ("self_distill_granite", "teacher_self_granite")):
        assert cond in ALL_CONDITIONS
        cfg = resolve_training_config(exp, cond)
        assert cfg.teacher_key == teacher and cfg.kd.fp32 is False
    assert resolve_training_config(exp, "self_distill", sweep_name="kd_fp32").kd.fp32 is True
    for cond, teacher in (("distilled_granite_fp32", "teacher_granite8b"),
                          ("self_distill_granite_fp32", "teacher_self_granite")):
        cfg = resolve_training_config(exp, cond)
        assert cond in ALL_CONDITIONS and cfg.teacher_key == teacher and cfg.kd.fp32 is True
    assert resolve_training_config(exp, "distilled", sweep_name="kd_fp32").kd.fp32 is True


def test_round9_granite_anchor_uses_its_own_teacher_entry_and_the_granite_recipe():
    from adbench.evaluation.third_pair_worker import ANCHOR_SFT_TEACHERS, anchor_teacher_models_config
    from adbench.training.train import ALL_CONDITIONS, load_experiment_config, resolve_training_config

    exp = load_experiment_config("configs/experiment.yaml")
    models = load_experiment_config("configs/models.yaml")
    cond = "anchor_sft_granite_fp32"
    assert cond in ALL_CONDITIONS and ANCHOR_SFT_TEACHERS[cond] == "teacher_anchor_sft_granite"
    cfg, ref = resolve_training_config(exp, cond), resolve_training_config(exp, "self_distill_granite_fp32")
    assert cfg.teacher_key == "teacher_anchor_sft_granite" and cfg.kd.fp32 is True
    assert (cfg.kd.kd_weight, cfg.kd.temperature) == (ref.kd.kd_weight, ref.kd.temperature)
    out = anchor_teacher_models_config(models, "/tmp/g", ANCHOR_SFT_TEACHERS[cond])
    assert out["teacher_anchor_sft_granite"]["hf_id"] == "/tmp/g"
    assert out["teacher_anchor_sft_olmo7"]["hf_id"] == "RUNTIME_SFT_CHECKPOINT"
    assert result_path(1, cond, "granite").endswith("v2-seed1/results/stages/pair5_anchor_sft_granite_fp32.json")


def test_round10_sft_6ep_is_plain_sft_with_six_epochs():
    from adbench.training.train import ALL_CONDITIONS, load_experiment_config, resolve_training_config

    exp = load_experiment_config("configs/experiment.yaml")
    cfg = resolve_training_config(exp, "sft_6ep")
    assert "sft_6ep" in ALL_CONDITIONS
    assert cfg.kd.kd_weight == 0
    assert result_path(2, "sft_6ep", "granite").endswith("v2-seed2/results/stages/pair5_sft_6ep.json")
