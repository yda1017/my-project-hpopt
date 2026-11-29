# HPOシステム 改造手順書
## 新しいハイパーパラメータ・探索対象を追加する場合

本書は、MMPretrain + LLM（Ollama）によるVOC2007画像分類HPOシステムに、新しいハイパーパラメータを追加するときの標準手順をまとめたものです。

対象ワークスペース：

- Workspace: `/workspace`
- 設定ファイル: `/workspace/configs/hpo_config.yaml`
- 実験実行: `/workspace/tools/experiment_runner.py`
- LLM最適化: `/workspace/tools/llm_optimizer.py`
- 実験分析: `/workspace/tools/experiment_analyzer.py`
- ベースConfig: `/workspace/myconfigs/resnet18_voc2007_multilabel.py`

---

## 1. 変更時の基本方針

新しいパラメータを追加するときは、YAMLに探索範囲を書くだけでは不十分です。次の各レイヤーに、値を受け渡す経路が存在するか確認します。

1. **探索定義**: YAMLに型・範囲・条件を定義する
2. **LLM提案**: `llm_optimizer.py` がYAMLを読み、LLMに提案させる
3. **提案検証**: 型・範囲・条件・必須キーを検証する
4. **実験起動**: 提案値を `experiment_runner.py` のCLI引数に変換する
5. **Config反映**: RunnerがMMPretrain Configの該当箇所へ値を反映する
6. **履歴保存**: 実際に適用した値を実験結果へ保存する
7. **履歴読込**: 次回のLLMプロンプトに過去の値を含める
8. **分析・確認**: 結果を集計し、設定値と実行内容が一致することを確認する

どこか一つでも欠けると、LLMが提案した値が学習に反映されない、履歴に残らない、次回の最適化に使われない、といった問題が発生します。

### パラメータ追加時のデータフロー

```mermaid
flowchart TD
    A["hpo_config.yaml<br/>探索範囲・条件"] --> B["llm_optimizer.py<br/>LLMへ探索条件を提示"]
    B --> C["LLMのJSON提案"]
    C --> D["validate_proposal()<br/>型・範囲・条件を検証"]
    D --> E["run_experiment()<br/>CLI引数へ変換"]
    E --> F["experiment_runner.py<br/>引数を解析・検証"]
    F --> G["generate_config()<br/>MMPretrain Configへ反映"]
    G --> H["学習・検証"]
    H --> I["実験結果JSON"]
    I --> J["load_experiment_history()<br/>履歴へ取り込み"]
    J --> B
```

---

## 2. 変更前に確認すること

最初に、追加したいパラメータがどの種類に該当するかを整理します。

| 種類 | 例 | 主な変更先 |
|---|---|---|
| 学習ハイパーパラメータ | learning rate、weight decay | YAML、Runner、Optimizer |
| Loss設定 | focal gamma、loss weight | YAML、Runner、Optimizer |
| Scheduler設定 | step size、gamma、T_max | YAML、Runner、Optimizer |
| Data Augmentation | crop比率、flip確率、ColorJitter | YAML、Runner、Optimizer |
| モデル構造 | backbone depth、head dropout | YAML、Runner、ベースConfigとの整合 |
| 固定値 | seed、クラス数など | fixed_parameters、Config |

次に、MMPretrain側で実際に使われるConfig項目と型を調べます。存在しないキーを推測で追加せず、対象モジュールの実装または既存Configを確認してください。

例：

```bash
grep -n -A20 -B5 "RandomResizedCrop" \
    /workspace/myconfigs/resnet18_voc2007_multilabel.py

grep -n -A20 -B5 "RandomFlip" \
    /workspace/myconfigs/resnet18_voc2007_multilabel.py
```

データ拡張の場合は、学習Pipelineだけを変更するのか、Validation/Test Pipelineにも影響するのかを明確にします。通常、学習時のランダム拡張はTrain Pipelineだけに適用します。

---

## 3. 標準的な追加手順

以下では例として、新しいパラメータ `new_param` を追加するものとします。実際の名前・型・範囲・反映先は対象機能に合わせて読み替えてください。

### Step 1. YAMLに探索空間を追加する

`/workspace/configs/hpo_config.yaml` の `search_space` に定義を追加します。

数値を連続的に探索する場合：

```yaml
  new_param:
    enabled: true
    type: float
    strategy: uniform
    min: 0.0
    max: 1.0
    description: "説明"
```

候補値から選ぶ場合：

```yaml
  new_param:
    enabled: true
    type: categorical
    values: [0.1, 0.2, 0.3]
    description: "説明"
```

整数を探索する場合：

```yaml
  new_param:
    enabled: true
    type: int
    min: 1
    max: 10
    description: "説明"
```

他のパラメータに依存する場合は `condition` を付けます。

```yaml
  new_param:
    enabled: true
    type: float
    strategy: uniform
    min: 0.0
    max: 1.0
    condition:
      optimizer_type: SGD
```

注意事項：

- `enabled: false` は探索対象外にする場合に使います。
- `description` はLLMが意味を理解するための説明です。
- `condition` のキーと値は、既存の `is_parameter_active()` が解釈できる形式に合わせます。
- 現行の条件判定は値の一致を基本としています。大小比較などの条件を追加したい場合は、YAMLだけでなく条件判定関数の拡張も必要です。
- `min` / `max` は実際のMMPretrain実装で有効な範囲にしてください。
- `log_uniform` は学習率など、桁の違いを含めて探索したい正の数値に向いています。

### Step 2. RunnerにCLI引数を追加する

`/workspace/tools/experiment_runner.py` を変更します。

#### 2-1. argparseへ追加

`main()` 内の `parse_args()` より前に追加します。

```python
parser.add_argument(
    '--new-param',
    type=float,
    default=None
)
```

CLI引数名は通常ハイフン区切り、Python側の属性名はアンダースコア区切りになります。

例：

- CLI: `--new-param`
- Python: `args.new_param`

#### 2-2. 引数の値を検証する

`validate_args(args)` に範囲・型に応じた検証を追加します。

```python
if args.new_param is not None:
    if not 0.0 <= args.new_param <= 1.0:
        raise ValueError(
            'new_param must be in [0, 1].'
        )
```

YAML側の探索範囲だけに依存せず、Runner側でも不正値を拒否します。RunnerはLLM以外から直接実行される可能性もあるためです。

#### 2-3. Config反映処理を追加する

該当するConfig項目へ値を反映します。関連処理が既に関数化されている場合は、その関数へ追加します。

例：

```python
def generate_new_param_config(cfg, args):
    if args.new_param is not None:
        cfg.some_config.some_value = args.new_param
```

その関数を `generate_config()` から呼び出します。

```python
generate_new_param_config(cfg, args)
```

実際には `cfg.some_config.some_value` をそのまま使わず、事前に調べた正しいConfigパスへ置き換えてください。

データ拡張のようにPipelineを操作する場合は、既存の `generate_augmentation_config(cfg, args)` の実装パターンを参考にします。

### Step 3. OptimizerからRunnerへの引き渡しを追加する

`/workspace/tools/llm_optimizer.py` の `run_experiment(proposal, config)` にある `argument_map` へ追加します。

```python
argument_map = {
    # 既存のマッピング...
    "new_param": "--new-param",
}
```

このマッピングがないと、LLMが値を提案してもRunnerのコマンドラインへ渡りません。

`run_experiment()` が生成するコマンドに、新しい引数と値が含まれることを確認します。

### Step 4. 履歴への保存・読込を追加する

HPOでは、実験時の値が結果ファイルに保存され、次回のプロンプトに戻る必要があります。

#### 4-1. 実験結果への保存

Runnerの `save_result()` など、実験結果JSONを作る箇所を確認します。保存するハイパーパラメータに新しい値を追加してください。

```python
hyperparameters = {
    # 既存項目...
    "new_param": args.new_param,
}
```

ただし、実際にConfigへ反映された値を保存する設計の場合は、Configから値を取得してください。**提案値ではなく、実際に適用した値を履歴に残す**ことが重要です。

#### 4-2. 履歴の読込

`llm_optimizer.py` の `load_experiment_history()` に、新しいパラメータを履歴JSONから取得する処理を追加します。

```python
params["new_param"] = (
    experiment["hyperparameters"].get("new_param")
)
```

実際のJSON構造は既存の `load_experiment_history()` に合わせてください。古い実験結果にはキーが存在しないため、`.get()` などで後方互換性を保ちます。

#### 4-3. 履歴の表示

`build_prompt()` に履歴を渡す構造が既にある場合、履歴データに新しいパラメータが含まれていれば、通常はプロンプト内の履歴JSONにも反映されます。追加の整形処理や要約処理がある場合は、その箇所も確認します。

---

## 4. 追加したパラメータのテスト手順

いきなり複数回の学習を開始せず、段階ごとに確認します。

### Test 1. YAMLの読み込み

```bash
python - <<'PY'
import sys
sys.path.insert(0, "/workspace/tools")

from llm_optimizer import load_config

config = load_config("/workspace/configs/hpo_config.yaml")
print(config["search_space"]["new_param"])
PY
```

期待する探索範囲・型・条件が読み込まれることを確認します。

### Test 2. LLM提案の検証

既存の `validate_proposal()` を使い、次を確認します。

- 有効な値が受け入れられる
- 最小値未満・最大値超過が拒否される
- 型が違う値が拒否される
- 条件を満たさないパラメータが要求されない
- 条件を満たす場合は必要なパラメータが要求される

可能であれば、LLMを呼び出さずに固定のテスト提案を渡して確認します。

### Test 3. CLI引数への変換

学習を起動せず、`run_experiment()` のコマンド生成部分をモックまたはテスト用に実行します。

確認例：

```text
--new-param 0.5
```

が生成コマンドに含まれることを確認します。

### Test 4. RunnerのConfig反映

実際の学習を開始せず、Config生成関数を呼び出して対象の値を表示します。

```python
print(cfg.some_config.some_value)
```

次の点を確認します。

- 指定した値がConfigに反映されている
- 指定しない場合はベースConfigの値が維持される
- Train以外のPipelineや設定を意図せず変更していない
- 既存パラメータの設定が壊れていない

### Test 5. 実験結果JSON

短い試験学習を1回実施し、結果JSONに新しいパラメータが保存されることを確認します。

### Test 6. 履歴読込・プロンプト

```python
history = load_experiment_history(config)
print(history[-1])
```

新しい値が履歴に含まれることを確認します。その後、`build_prompt()` の出力にパラメータ名・探索範囲・過去の値が含まれることを確認します。

### Test 7. 小規模HPO

全体の流れが確認できたら、まず1〜2回だけHPOを実行します。

- LLMが新しいパラメータを提案する
- バリデーションを通過する
- Runnerに値が渡る
- 学習Configに値が反映される
- 結果JSONに値が保存される
- 次の反復で履歴として参照される

これらを確認してから、予定している反復回数で本実行します。

---

## 5. 既存実装を参考にする場所

新しいパラメータの種類に近い既存実装を参考にすると、変更漏れを減らせます。

| 追加するもの | 参考にする既存実装 |
|---|---|
| 通常の数値パラメータ | learning_rate、weight_decay |
| 条件付きパラメータ | momentum、focal_gamma、scheduler系 |
| Lossパラメータ | loss_type、focal_gamma、focal_alpha |
| Schedulerパラメータ | `update_scheduler()` |
| Data Augmentation | `generate_augmentation_config()` |
| 実験結果への保存 | `save_result()` |
| 履歴への取り込み | `load_experiment_history()` |
| LLMへの指示 | `build_prompt()` |
| 提案値の検証 | `validate_proposal()` |

Data Augmentationを追加する場合の既存パラメータ例：

- `crop_ratio_min`
- `flip_prob`
- `color_jitter_prob`
- `color_jitter_strength`

これらは、YAML、RunnerのCLI引数、Config反映、Optimizerの引数マッピング、履歴保存・読込まで一連の実装例として参照できます。

---

## 6. 変更対象チェックリスト

新しい探索パラメータを追加したら、次の項目を確認します。

- [ ] MMPretrain側の正しいConfig項目・型・有効範囲を確認した
- [ ] `hpo_config.yaml` に探索定義を追加した
- [ ] 必要なら `condition` を追加した
- [ ] `experiment_runner.py` のargparseにCLI引数を追加した
- [ ] `validate_args()` に値の検証を追加した
- [ ] Config反映関数を追加・更新した
- [ ] `generate_config()` から反映関数を呼び出した
- [ ] `llm_optimizer.py` の `argument_map` に追加した
- [ ] 実験結果JSONに実際の適用値を保存した
- [ ] `load_experiment_history()` で値を読み込める
- [ ] `validate_proposal()` で有効・無効な提案を検証した
- [ ] `build_prompt()` に探索条件と履歴が反映される
- [ ] YAML読み込み・提案検証・コマンド生成テストに成功した
- [ ] Config反映テストに成功した
- [ ] 試験学習で結果JSONと履歴を確認した
- [ ] 小規模HPOで一連のデータフローを確認した

---

## 7. よくある実装漏れと症状

| 実装漏れ | 発生する症状 |
|---|---|
| YAMLだけ追加 | LLMが提案してもRunnerに値が届かない |
| `argument_map` を追加し忘れる | コマンドにCLI引数が含まれない |
| argparseを追加し忘れる | `unrecognized arguments` エラー |
| Config反映を追加し忘れる | コマンドには値があるが学習設定は変わらない |
| `validate_args()` を追加し忘れる | 不正な値がRunnerへ直接渡された場合に検出できない |
| 結果JSONへの保存を忘れる | 実験後に設定値を追跡できない |
| 履歴読込を追加し忘れる | 次回のLLMが新パラメータの過去値を参照できない |
| 条件定義を誤る | 必要なパラメータが欠落、または不要なパラメータが要求される |
| Train/Test両方を誤って変更 | 評価条件まで変わり、実験比較が不公平になる |

---

## 8. 推奨する変更・検証の進め方

一度に複数のパラメータや複数の仕組みを変更すると、問題発生時に原因を特定しにくくなります。

推奨手順は次のとおりです。

1. 追加するパラメータを1つ決め、MMPretrainのConfig反映先を確認する
2. YAMLとRunnerのCLI・Config反映を実装する
3. 固定値を使ってRunner単体で反映を確認する
4. Optimizerの引数マッピングを追加する
5. 結果保存と履歴読込を追加する
6. LLM提案・検証・プロンプトへの反映を確認する
7. 最後に小規模HPOを実行する

特に重要なのは、**「LLMが提案した値」「Runnerが受け取った値」「MMPretrain Configに反映された値」「結果JSONに保存された値」が一致していること**です。

この一致を確認できれば、新しいパラメータがHPOの一連の処理に正しく組み込まれたと判断できます。
