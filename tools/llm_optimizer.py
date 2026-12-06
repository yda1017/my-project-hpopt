import os
import argparse
import json
import math
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import yaml
import shutil


WORKSPACE_DIR = Path("/workspace")
TOOLS_DIR = WORKSPACE_DIR / "tools"
CONFIG_PATH = WORKSPACE_DIR / "configs" / "hpo_config.yaml"


# ============================================================
# Configuration
# ============================================================

def load_config(config_path):
    """YAML設定を読み込む。"""
    config_path = Path(config_path)

    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError("Invalid HPO configuration.")

    validate_config(config)
    return config


def reset_experiments(config):
    """既存の実験結果と分析結果をアーカイブし、探索環境を初期化する。"""

    experiments_dir = Path(config["experiment"]["experiments_dir"])
    analysis_dir = Path(config["experiment"]["output_dir"])

    archive_root = WORKSPACE_DIR / "archive"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    archive_dir = archive_root / timestamp

    targets = {
        "experiments": experiments_dir,
        "analysis": analysis_dir,
    }

    existing_targets = {
        name: path
        for name, path in targets.items()
        if path.exists()
    }

    if existing_targets:
        archive_dir.mkdir(parents=True, exist_ok=False)

        for name, source in existing_targets.items():
            destination = archive_dir / name

            print(f"[RESET] Archiving: {source}")
            shutil.move(str(source), str(destination))

        print(f"[RESET] Archive created: {archive_dir}")
    else:
        print("[RESET] No existing experiment data to archive.")

    # 新しい探索用ディレクトリを作成
    experiments_dir.mkdir(parents=True, exist_ok=True)
    analysis_dir.mkdir(parents=True, exist_ok=True)

    print("[RESET] Experiment environment initialized.")



def validate_config(config):
    """YAML設定の構造と探索条件を検証する。"""

    required_sections = [
        "llm",
        "optimization",
        "search_space",
        "fixed_parameters",
        "experiment",
    ]

    for section in required_sections:
        if section not in config:
            raise ValueError(
                f"Missing configuration section: {section}"
            )

    search_space = config["search_space"]

    for name, spec in search_space.items():
        if not isinstance(spec, dict):
            raise ValueError(
                f"{name}: specification must be a dictionary"
            )

        if not isinstance(spec.get("enabled"), bool):
            raise ValueError(
                f"{name}: enabled must be boolean"
            )

        if not spec["enabled"]:
            if "default" not in spec:
                raise ValueError(
                    f"{name}: disabled parameter requires default"
                )
            continue

        parameter_type = spec.get("type")

        if parameter_type not in ("float", "int", "categorical"):
            raise ValueError(
                f"{name}: unsupported type {parameter_type}"
            )

        if parameter_type == "categorical":
            values = spec.get("values")

            if not isinstance(values, list) or not values:
                raise ValueError(
                    f"{name}: categorical requires non-empty values"
                )

        elif parameter_type in ("float", "int"):
            strategy = spec.get("strategy")

            if strategy not in ("uniform", "log_uniform"):
                raise ValueError(
                    f"{name}: unsupported strategy {strategy}"
                )

            minimum = spec.get("min")
            maximum = spec.get("max")

            if not isinstance(minimum, (int, float)):
                raise ValueError(f"{name}: invalid min")

            if not isinstance(maximum, (int, float)):
                raise ValueError(f"{name}: invalid max")

            if minimum >= maximum:
                raise ValueError(f"{name}: min must be < max")

            if parameter_type == "int":
                if not isinstance(minimum, int) or not isinstance(maximum, int):
                    raise ValueError(
                        f"{name}: int requires integer min and max"
                    )

                if strategy == "log_uniform":
                    raise ValueError(
                        f"{name}: log_uniform is not supported for int"
                    )

            if strategy == "log_uniform" and minimum <= 0:
                raise ValueError(
                    f"{name}: log_uniform requires min > 0"
                )

        condition = spec.get("condition", {})

        if not isinstance(condition, dict):
            raise ValueError(
                f"{name}: condition must be a dictionary"
            )

        for selector, expected_value in condition.items():
            if selector not in search_space:
                raise ValueError(
                    f"{name}: unknown condition selector {selector}"
                )

            selector_spec = search_space[selector]

            if not selector_spec.get("enabled"):
                raise ValueError(
                    f"{name}: condition selector {selector} "
                    "must be enabled"
                )

            if selector_spec.get("type") != "categorical":
                raise ValueError(
                    f"{name}: condition selector {selector} "
                    "must be categorical"
                )

            if expected_value not in selector_spec["values"]:
                raise ValueError(
                    f"{name}: invalid condition value "
                    f"{expected_value} for {selector}"
                )

    if config["optimization"]["iterations"] < 1:
        raise ValueError(
            "optimization.iterations must be >= 1"
        )

    if config["optimization"]["max_proposal_retries"] < 1:
        raise ValueError(
            "optimization.max_proposal_retries must be >= 1"
        )


# ============================================================
# Experiment history
# ============================================================

def load_experiment_history(config):
    """過去のresult.jsonから実験履歴を読み込む。"""

    experiments_dir = Path(
        config["experiment"].get(
            "experiments_dir",
            "/workspace/experiments"
        )
    )

    experiments = []

    for result_path in sorted(
        experiments_dir.glob("experiment_*/result.json")
    ):
        try:
            with result_path.open("r", encoding="utf-8") as f:
                result = json.load(f)

            if result.get("status") != "completed":
                continue

            hp = result.get("hyperparameters", {})
            optimizer = hp.get("optimizer", {})
            loss = hp.get("loss", {})
            metrics = result.get("metrics", {})

            parameters = {}

            # Optimizer
            if optimizer.get("type") is not None:
                parameters["optimizer_type"] = optimizer["type"]

            if optimizer.get("lr") is not None:
                parameters["learning_rate"] = optimizer["lr"]

            if optimizer.get("weight_decay") is not None:
                parameters["weight_decay"] = optimizer["weight_decay"]

            if optimizer.get("momentum") is not None:
                parameters["momentum"] = optimizer["momentum"]

            # Loss
            if loss.get("type") is not None:
                parameters["loss_type"] = loss["type"]

            for key in (
                "loss_weight",
                "label_smooth_val",
                "gamma",
                "alpha",
                "gamma_pos",
                "gamma_neg",
                "clip",
            ):
                if key in loss:
                    parameters[key] = loss[key]

            # Loss parameter names used by the search space
            if "gamma" in loss:
                if loss.get("type") == "FocalLoss":
                    parameters["focal_gamma"] = loss["gamma"]

            if "alpha" in loss:
                if loss.get("type") == "FocalLoss":
                    parameters["focal_alpha"] = loss["alpha"]

            if "gamma_pos" in loss:
                parameters["asymmetric_gamma_pos"] = loss["gamma_pos"]

            if "gamma_neg" in loss:
                parameters["asymmetric_gamma_neg"] = loss["gamma_neg"]

            if "clip" in loss:
                parameters["asymmetric_clip"] = loss["clip"]

            if hp.get("batch_size") is not None:
                parameters["batch_size"] = hp["batch_size"]

            if hp.get("max_epochs") is not None:
                parameters["max_epochs"] = hp["max_epochs"]

            if hp.get("seed") is not None:
                parameters["seed"] = hp["seed"]

            # Data Augmentation
            augmentation = hp.get("augmentation")

            if augmentation is None:
                # Legacy experiments used the original base pipeline.
                parameters["crop_ratio_min"] = 0.08
                parameters["flip_prob"] = 0.5
                parameters["color_jitter_prob"] = 0.0
                parameters["color_jitter_strength"] = 0.0

            else:
                crop = augmentation.get(
                    "random_resized_crop", {}
                )
                flip = augmentation.get(
                    "random_flip", {}
                )
                color = augmentation.get(
                    "color_jitter", {}
                )

                crop_ratio_range = crop.get(
                    "crop_ratio_range"
                )

                if crop_ratio_range is not None:
                    parameters["crop_ratio_min"] = (
                        crop_ratio_range[0]
                    )

                if flip.get("prob") is not None:
                    parameters["flip_prob"] = flip["prob"]

                if color.get("prob") is not None:
                    parameters["color_jitter_prob"] = (
                        color["prob"]
                    )

                if color.get("brightness") is not None:
                    parameters["color_jitter_strength"] = (
                        color["brightness"]
                    )
                else:
                    parameters["color_jitter_strength"] = 0.0
            
            # Scheduler
            scheduler = hp.get("scheduler", [])

            if isinstance(scheduler, dict):
                scheduler = [scheduler]

            if scheduler:
                scheduler_cfg = scheduler[0]
                scheduler_type = scheduler_cfg.get("type")

                if scheduler_type is not None:
                    parameters["scheduler_type"] = scheduler_type

                if scheduler_type == "MultiStepLR":
                    parameters["scheduler_milestones"] = (
                        scheduler_cfg.get("milestones")
                    )
                    parameters["scheduler_multistep_gamma"] = (
                        scheduler_cfg.get("gamma")
                    )

                elif scheduler_type == "StepLR":
                    parameters["scheduler_step_size"] = (
                        scheduler_cfg.get("step_size")
                    )
                    parameters["scheduler_step_gamma"] = (
                        scheduler_cfg.get("gamma")
                    )

                elif scheduler_type == "CosineAnnealingLR":
                    parameters["scheduler_t_max"] = (
                        scheduler_cfg.get("T_max")
                    )
                    parameters["scheduler_eta_min"] = (
                        scheduler_cfg.get("eta_min")
                    )

                elif scheduler_type == "ExponentialLR":
                    parameters["scheduler_exponential_gamma"] = (
                        scheduler_cfg.get("gamma")
                    )
            
            experiments.append({
                "experiment_id": result.get("experiment_id"),
                "parameters": parameters,
                "best_val_mAP": metrics.get("best_val_mAP"),
                "best_val_loss": metrics.get("best_val_loss"),
                "duration_seconds": result.get("duration_seconds"),
            })

        except (OSError, json.JSONDecodeError) as e:
            print(f"[WARNING] Cannot load {result_path}: {e}")

    return experiments


# ============================================================
# Search space / conditional parameters
# ============================================================

def is_parameter_active(name, spec, values):
    """条件を満たしている探索パラメータか判定する。"""

    if not spec.get("enabled", False):
        return False

    condition = spec.get("condition", {})

    for selector, expected_value in condition.items():
        if values.get(selector) != expected_value:
            return False

    return True


def get_active_parameter_names(search_space, values):
    """現在の選択値に対して有効なパラメータ名を返す。"""

    return [
        name
        for name, spec in search_space.items()
        if is_parameter_active(name, spec, values)
    ]


# ============================================================
# Prompt generation
# ============================================================

def build_prompt(history, config):
    """YAML設定に基づいてLLMへの指示を生成する。"""

    search_space = config["search_space"]

    history_json = json.dumps(
        history,
        ensure_ascii=False,
        indent=2
    )

    objectives = config["optimization"]["objectives"]

    objective_text = "\n".join(
        f"- {item['metric']}: {item['direction']}, "
        f"priority={item['priority']}"
        for item in objectives
    )

    search_space_for_prompt = {}

    for name, spec in search_space.items():
        if not spec["enabled"]:
            continue

        search_space_for_prompt[name] = {
            key: value
            for key, value in spec.items()
            if key not in ("enabled", "description")
        }

    search_space_json = json.dumps(
        search_space_for_prompt,
        ensure_ascii=False,
        indent=2
    )

    fixed_json = json.dumps(
        config["fixed_parameters"],
        ensure_ascii=False,
        indent=2
    )

    # 例示用の値を設定
    example_values = {}

    for name, spec in search_space.items():
        if not spec["enabled"]:
            continue

        if spec.get("condition"):
            continue

        if spec["type"] == "categorical":
            example_values[name] = spec["values"][0]
        elif spec["type"] == "float":
            example_values[name] = float(spec["min"])
        else:
            example_values[name] = spec["min"]

    # 条件を満たすパラメータのみ例に含める
    output_example = {}

    for name in get_active_parameter_names(
        search_space,
        example_values
    ):
        spec = search_space[name]

        if spec["type"] == "categorical":
            output_example[name] = spec["values"][0]
        elif spec["type"] == "float":
            output_example[name] = float(spec["min"])
        else:
            output_example[name] = spec["min"]

    output_example["reason"] = "提案理由"

    output_example_json = json.dumps(
        output_example,
        ensure_ascii=False,
        indent=2
    )

    # YAMLのconditionから条件付きパラメータの説明を生成
    condition_rules = []

    for name, spec in search_space.items():
        if not spec["enabled"]:
            continue

        condition = spec.get("condition", {})

        if not condition:
            continue

        condition_text = " and ".join(
            f"{selector} == {json.dumps(expected, ensure_ascii=False)}"
            for selector, expected in condition.items()
        )

        condition_rules.append(
            f"- {name}: {condition_text} の場合だけ出力してください。"
        )

    if condition_rules:
        conditional_parameter_text = "\n".join(condition_rules)
    else:
        conditional_parameter_text = "条件付きパラメータはありません。"

    output_example["reason"] = "提案理由"

    output_example_json = json.dumps(
        output_example,
        ensure_ascii=False,
        indent=2
    )

    # 履歴の有無によってLLMへの指示を切り替える
    if history:
        mode_text = """
【実行モード：Optimization】

過去の実験履歴があります。

以下の観点で履歴を分析してください。

1. 評価指標の良かった実験と悪かった実験を比較する。
2. ハイパーパラメータと評価指標の関係を考察する。
3. 最適化目標の優先順位を守る。
4. 過去の結果を踏まえて、次に検証する価値のある組み合わせを提案する。
5. 過去に実行した組み合わせは提案しない。
"""
        duplicate_rule = "過去に実行した組み合わせを提案しないでください。"

    else:
        mode_text = """
【実行モード：Cold Start】

過去の実験履歴はありません。
今回が最初の実験です。

以下の観点で初期ハイパーパラメータを考えてください。

1. 各パラメータの役割と一般的な機械学習の知見を考慮する。
2. OptimizerとLossの組み合わせの妥当性を考慮する。
3. 学習が不安定になりにくい、初期実験として妥当な値を選ぶ。
4. 対数スケールのパラメータは、数値範囲だけでなくスケールの性質も考慮する。
5. すべての値を探索範囲内から選択する。
6. 初期実験として検証する価値のある、一組のパラメータを提案する。
7. なぜその値を選んだのか、reasonに説明する。

過去の実験結果を推測したり、存在しない履歴を前提にしたりしないでください。
"""
        duplicate_rule = (
            "実験履歴がないため、重複する実験の制約はありません。"
        )

    return f"""
あなたは機械学習のハイパーパラメータ最適化を担当する
機械学習エンジニアです。

{mode_text}

【実験履歴】
{history_json}

【最適化目標】
{objective_text}

【探索対象パラメータと条件】
{search_space_json}

【固定パラメータ】
{fixed_json}

【提案ルール】

1. 探索範囲に含まれる値だけを提案してください。
2. 固定パラメータは変更しないでください。
3. {duplicate_rule}
4. 条件付きパラメータのルールを厳守してください。
5. 提案理由を簡潔に説明してください。

【条件付きパラメータのルール】

- conditionが設定されていないパラメータは常に出力してください。
- conditionが設定されているパラメータは、指定条件を満たす場合だけ出力してください。
- 条件を満たさないパラメータは出力してはいけません。

{conditional_parameter_text}

【出力形式】

JSONオブジェクトのみを返してください。
出力には、有効な探索対象パラメータとreasonだけを含めてください。
固定パラメータは出力しないでください。

出力例:
{output_example_json}
"""


# ============================================================
# Open Web UI
# ============================================================
def call_openwebui(base_url, model, prompt, temperature=0.2):
    """Open WebUI OpenAI互換Chat Completions APIを呼び出す。"""

    api_key = os.environ.get("OPENWEBUI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "OPENWEBUI_API_KEY environment variable is not set."
        )

    url = base_url.rstrip("/") + "/api/chat/completions"

    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "あなたは機械学習の実験最適化エージェントです。"
                    "指定されたJSON形式だけを出力してください。"
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": temperature,
        "stream": False
    }

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            response_data = json.loads(
                response.read().decode("utf-8")
            )

        content = response_data["choices"][0]["message"]["content"]

        return json.loads(content)

    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Open WebUI API returned HTTP {e.code}: {error_body}"
        ) from e

    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Open WebUI API connection failed: {e}"
        ) from e

    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as e:
        raise RuntimeError(
            f"Invalid Open WebUI response: {e}"
        ) from e

# ============================================================
# Proposal validation
# ============================================================

def validate_value(name, value, spec):
    """個別パラメータの型と値の範囲を検証する。"""

    if spec["type"] == "categorical":
        allowed_values = spec["values"]

        # Boolean型を含むカテゴリの場合
        if any(isinstance(v, bool) for v in allowed_values):
            if not isinstance(value, bool):
                raise ValueError(
                    f"{name}: must be boolean (true or false)"
                )

        elif isinstance(value, bool):
            raise ValueError(
                f"{name}: boolean is not allowed"
            )

        if value not in allowed_values:
            raise ValueError(
                f"{name}: {value} is not in allowed values"
            )

        return value

    # 数値パラメータではBooleanを許可しない
    if isinstance(value, bool):
        raise ValueError(f"{name}: boolean is not allowed")

    if spec["type"] == "float":
        if not isinstance(value, (int, float)):
            raise ValueError(f"{name}: must be numeric")

        value = float(value)

        if not math.isfinite(value):
            raise ValueError(f"{name}: must be finite")

        if not spec["min"] <= value <= spec["max"]:
            raise ValueError(f"{name}: value out of range")

        return value

    if spec["type"] == "int":
        if not isinstance(value, int):
            raise ValueError(f"{name}: must be integer")

        if not spec["min"] <= value <= spec["max"]:
            raise ValueError(f"{name}: value out of range")

        return value

    raise ValueError(f"{name}: unsupported parameter type")


def validate_proposal(proposal, config):
    """提案内容と条件付きパラメータを検証する。"""

    if not isinstance(proposal, dict):
        raise ValueError("Proposal must be a JSON object")

    search_space = config["search_space"]

    if "reason" not in proposal:
        raise ValueError("Proposal must contain reason")

    reason = proposal["reason"]

    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("reason must be a non-empty string")

    # 条件判定に必要な無条件パラメータを先に検証
    values = {}

    unconditional_names = [
        name
        for name, spec in search_space.items()
        if spec["enabled"] and not spec.get("condition")
    ]

    for name in unconditional_names:
        if name not in proposal:
            raise ValueError(f"Missing parameter: {name}")

        values[name] = validate_value(
            name,
            proposal[name],
            search_space[name]
        )

    # 条件付きパラメータを含め、期待されるキーを確定
    active_names = get_active_parameter_names(
        search_space,
        values
    )

    expected_keys = set(active_names) | {"reason"}
    actual_keys = set(proposal.keys())

    if actual_keys != expected_keys:
        missing = expected_keys - actual_keys
        unexpected = actual_keys - expected_keys

        raise ValueError(
            f"Invalid proposal keys. "
            f"Missing: {sorted(missing)}, "
            f"Unexpected: {sorted(unexpected)}"
        )

    # 条件付きパラメータを検証
    for name in active_names:
        if name in values:
            continue

        values[name] = validate_value(
            name,
            proposal[name],
            search_space[name]
        )

    # # 無効化されたパラメータにはdefaultを使用
    # for name, spec in search_space.items():
    #     if not spec["enabled"]:
    #         values[name] = spec["default"]


    # 固定パラメータを追加
    values.update(config["fixed_parameters"])
    values["reason"] = reason

    # Scheduler parameter consistency validation
    scheduler_type = values.get("scheduler_type")
    max_epochs = values.get("max_epochs")

    if scheduler_type == "MultiStepLR":
        milestones = values["scheduler_milestones"]

        if not isinstance(milestones, list) or not milestones:
            raise ValueError(
                "scheduler_milestones must be a non-empty list"
            )

        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in milestones
        ):
            raise ValueError(
                "scheduler_milestones must contain integers"
            )

        if any(
            value < 1 or value >= max_epochs
            for value in milestones
        ):
            raise ValueError(
                "All scheduler_milestones must be "
                ">= 1 and < max_epochs"
            )

        if len(set(milestones)) != len(milestones):
            raise ValueError(
                "scheduler_milestones must not contain duplicates"
            )

    elif scheduler_type == "StepLR":
        step_size = values["scheduler_step_size"]

        if not 1 <= step_size < max_epochs:
            raise ValueError(
                "scheduler_step_size must be "
                ">= 1 and < max_epochs"
            )

    elif scheduler_type == "CosineAnnealingLR":
        t_max = values["scheduler_t_max"]

        if not 1 <= t_max <= max_epochs:
            raise ValueError(
                "scheduler_t_max must be "
                ">= 1 and <= max_epochs"
            )

        eta_min = values["scheduler_eta_min"]
        learning_rate = values["learning_rate"]

        if eta_min > learning_rate:
            raise ValueError(
                "scheduler_eta_min must be <= learning_rate"
            )
        
    return values


# ============================================================
# Duplicate detection
# ============================================================

def values_equal(a, b):
    """数値は許容誤差を使って比較する。"""

    if isinstance(a, bool) or isinstance(b, bool):
        return a == b

    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(
            float(a),
            float(b),
            rel_tol=1e-9,
            abs_tol=1e-12
        )

    return a == b


def is_duplicate_proposal(proposal, history, config):
    """過去の実験とパラメータの組み合わせが重複するか判定する。"""

    parameter_names = {
        name
        for name, spec in config["search_space"].items()
        if spec["enabled"]
    }

    proposed_parameters = {
        name: proposal[name]
        for name in parameter_names
        if name in proposal
    }

    for experiment in history:
        previous = experiment.get("parameters", {})

        # 過去の実験に存在するパラメータだけを比較する
        comparable_names = (
            set(proposed_parameters.keys())
            & set(previous.keys())
        )

        if not comparable_names:
            continue

        same = all(
            values_equal(
                proposed_parameters[name],
                previous[name]
            )
            for name in comparable_names
        )

        # 過去の記録に存在する比較可能な値がすべて一致した場合
        if same and comparable_names == set(proposed_parameters.keys()):
            return True

    return False


# ============================================================
# Experiment execution
# ============================================================

def get_next_experiment_id(config):
    """次に作成する実験IDを取得する。"""

    experiments_dir = Path(
        config["experiment"].get(
            "experiments_dir",
            "/workspace/experiments"
        )
    )

    existing = []

    for path in experiments_dir.glob("experiment_*"):
        if path.is_dir():
            try:
                existing.append(int(path.name.split("_")[-1]))
            except ValueError:
                pass

    next_number = max(existing, default=0) + 1
    return f"experiment_{next_number:04d}"


def run_experiment(proposal, config):
    """提案されたパラメータで学習を実行する。"""

    command = [
        sys.executable,
        config["experiment"]["runner"],
    ]

    env = os.environ.copy()

    device_id = config["experiment"].get("device_id")

    if device_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(device_id)

    argument_map = {
        "max_epochs": "--max-epochs",
        "optimizer_type": "--optimizer-type",
        "learning_rate": "--learning-rate",
        "weight_decay": "--weight-decay",
        "momentum": "--momentum",
        "batch_size": "--batch-size",
        "seed": "--seed",
        "loss_type": "--loss-type",
        "loss_weight": "--loss-weight",
        "label_smooth_val": "--label-smooth-val",
        "focal_gamma": "--focal-gamma",
        "focal_alpha": "--focal-alpha",
        "asymmetric_gamma_pos": "--asymmetric-gamma-pos",
        "asymmetric_gamma_neg": "--asymmetric-gamma-neg",
        "asymmetric_clip": "--asymmetric-clip",
        "crop_ratio_min": "--crop-ratio-min",
        "flip_prob": "--flip-prob",
        "color_jitter_prob": "--color-jitter-prob",
        "color_jitter_strength": "--color-jitter-strength",
        "augmentation_random_resized_crop": "--augmentation-random-resized-crop",
        "augmentation_random_flip": "--augmentation-random-flip",
        "augmentation_color_jitter": "--augmentation-color-jitter",
        "augmentation_random_erasing": "--augmentation-random-erasing",
        "augmentation_rand_augment": "--augmentation-rand-augment",
        "erase_prob": "--erase-prob",
        "erase_ratio": "--erase-ratio",
        "rand_augment_num_ops": "--rand-augment-num-ops",
        "rand_augment_magnitude": "--rand-augment-magnitude",
    }

    search_space = config["search_space"]
    
    # 通常パラメータ
    for name, argument in argument_map.items():
        spec = search_space.get(name)

        if name not in proposal:
            continue

        if spec is not None and not spec["enabled"]:
            continue

        command.extend([
            argument,
            str(proposal[name])
        ])

    # Scheduler
    scheduler_type = proposal.get("scheduler_type")

    if scheduler_type is not None:
        command.extend([
            "--scheduler-type",
            scheduler_type
        ])

        if scheduler_type == "MultiStepLR":
            command.extend([
                "--scheduler-milestones",
                *map(str, proposal["scheduler_milestones"])
            ])
            command.extend([
                "--scheduler-gamma",
                str(proposal["scheduler_multistep_gamma"])
            ])

        elif scheduler_type == "StepLR":
            command.extend([
                "--scheduler-step-size",
                str(proposal["scheduler_step_size"])
            ])
            command.extend([
                "--scheduler-gamma",
                str(proposal["scheduler_step_gamma"])
            ])

        elif scheduler_type == "CosineAnnealingLR":
            command.extend([
                "--scheduler-t-max",
                str(proposal["scheduler_t_max"])
            ])
            command.extend([
                "--scheduler-eta-min",
                str(proposal["scheduler_eta_min"])
            ])

        elif scheduler_type == "ExponentialLR":
            command.extend([
                "--scheduler-gamma",
                str(proposal["scheduler_exponential_gamma"])
            ])

    print("\n[RUN] Starting experiment")
    print(" ".join(command))

    result = subprocess.run(
        command,
        env=env,
        cwd=str(TOOLS_DIR),
        check=False
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Experiment failed: {result.returncode}"
        )


# ============================================================
# Save proposal
# ============================================================

def save_proposal(proposal, experiment_id, model, config):
    """LLMの提案内容をJSONL形式で保存する。"""

    analysis_dir = Path(
        config["experiment"].get(
            "output_dir",
            "/workspace/analysis"
        )
    )
    analysis_dir.mkdir(parents=True, exist_ok=True)

    record = {
        "created_at": datetime.now().astimezone().isoformat(),
        "experiment_id": experiment_id,
        "model": model,
        "proposal": proposal
    }

    output_path = analysis_dir / "llm_proposals.jsonl"

    with output_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"[SAVE] Proposal: {output_path}")


# ============================================================
# Analyzer
# ============================================================

def run_analyzer(config):
    """実験後に分析ツールを実行する。"""

    analyzer_script = TOOLS_DIR / "experiment_analyzer.py"

    subprocess.run(
        [
            sys.executable,
            str(analyzer_script),
        ],
        cwd=str(TOOLS_DIR),
        check=True
    )


# ============================================================
# Proposal generation with retries
# ============================================================


def generate_unique_proposal(
    base_url,
    model,
    history,
    config,
    max_retries
):
    """重複せず、検証に成功した提案を生成する。"""

    prompt = build_prompt(history, config)
    temperature = config["llm"].get("temperature", 0.2)

    for attempt in range(max_retries):
        print(
            f"\n[LLM] Proposal attempt: "
            f"{attempt + 1}/{max_retries}"
        )

        raw_proposal = call_openwebui(
            base_url,
            model,
            prompt,
            temperature
        )

        # 提案内容を検証
        try:
            proposal = validate_proposal(
                raw_proposal,
                config
            )

        except ValueError as e:
            print(f"[WARNING] Invalid proposal: {e}")

            prompt += f"""

【再提案の要求】

直前の提案は検証に失敗しました。

エラー内容:
{str(e)}

直前のLLM出力:
{json.dumps(raw_proposal, ensure_ascii=False, indent=2, default=str)}

探索範囲、パラメータの型、条件付きパラメータのルールを確認し、
正しいJSON形式で再提案してください。
"""
            continue

        # 履歴との重複を確認
        if not is_duplicate_proposal(
            proposal,
            history,
            config
        ):
            return proposal

        print("[WARNING] Duplicate proposal detected.")

        prompt += f"""

【再提案の要求】

今回の提案は過去の実験と重複しています。
別のパラメータ組み合わせを提案してください。

過去の実験履歴:
{json.dumps(history, ensure_ascii=False, indent=2)}
"""

    raise RuntimeError(
        "Failed to generate a valid unique proposal after retries."
    )


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="LLM-based hyperparameter optimization"
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_PATH
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=None
    )

    args = parser.parse_args()

    config = load_config(args.config)

    llm_config = config["llm"]
    base_url = llm_config["base_url"]
    model = llm_config["model"]

    iterations = (
        args.iterations
        if args.iterations is not None
        else config["optimization"]["iterations"]
    )

    if iterations < 1:
        parser.error("--iterations must be >= 1")

    max_retries = config["optimization"].get(
        "max_proposal_retries",
        5
    )

    for iteration in range(iterations):
        print("\n" + "=" * 70)
        print(f"LLM OPTIMIZATION: {iteration + 1}/{iterations}")
        print("=" * 70)

        history = load_experiment_history(config)

        if not history:
            print("[MODE] Cold Start")
            print("[INFO] No completed experiments found.")
            print("[INFO] Generating initial hyperparameters with LLM.")

        else:
            print("[MODE] Optimization")
            print(f"[INFO] Loaded {len(history)} experiments")

        proposal = generate_unique_proposal(
            base_url,
            model,
            history,
            config,
            max_retries
        )

        experiment_id = get_next_experiment_id(config)

        print("\n[LLM PROPOSAL]")
        print(json.dumps(
            proposal,
            indent=4,
            ensure_ascii=False
        ))

        save_proposal(
            proposal,
            experiment_id,
            model,
            config
        )

        run_experiment(proposal, config)
        run_analyzer(config)

    print("\nOptimization finished.")


if __name__ == "__main__":
    main()
