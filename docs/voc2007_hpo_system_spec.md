# VOC2007 マルチラベル分類 HPO システム仕様書

-   文書種別: システム仕様・運用手順
-   対象: MMPretrain 1.2.0 / ResNet-18 / PASCAL VOC 2007
-   実行環境: Windows + Docker Desktop
-   作成日: 2026-11-29
-   ステータス: 会話内で確認できた実装に基づく初版

> **実装との整合性について**
>
> 本書は、会話内で提示・実行確認された設定、関数、ログに基づいて作成した。
> リポジトリ全体を直接読み取って生成したものではないため、YAMLの未提示部分、
> CLIオプションの全一覧、終了コードや失敗時の再試行など、会話で確認できていない
> 詳細は「要確認」と記載する。実際のファイルと異なる場合はソースコードを正とする。

------------------------------------------------------------------------

## 1. 目的

本システムは、PASCAL VOC
2007データセットを用いた画像マルチラベル分類モデルの
学習に対し、LLMを利用してハイパーパラメータを提案・評価・更新する仕組みである。

LLMは設定ファイルで定義された探索空間と過去の実験履歴を参照し、次の実験条件を提案する。
提案された条件はPython側で検証され、MMPretrain用Configへ反映された後に学習される。
学習結果は実験単位で保存され、次回以降のLLM入力として再利用される。

### 1.1 主な目的

-   Optimizer、Learning Rate、Weight Decay、Loss、Scheduler等の探索
-   データ拡張条件の探索
-   過去の実験結果を利用した逐次的なパラメータ調整
-   実験条件・評価結果の保存と比較
-   Cold Start（履歴なし）からの探索開始
-   実験結果と分析データのアーカイブ

### 1.2 対象範囲

  ---------------------------------------------------------------------
  項目                               内容
  ---------------------------------- ----------------------------------
  データセット                       PASCAL VOC 2007

  タスク                             20クラスのマルチラベル画像分類

  モデル                             ResNet-18

  フレームワーク                     MMPretrain 1.2.0

  学習環境                           Python 3.10 / CUDA 12.8 / RTX 5070
                                     Ti

  LLM連携                            Ollama API

  LLMモデル                          `qwen3:latest`

  設定                               YAML

  実験管理                           `experiment_runner.py` /
                                     `llm_optimizer.py` /
                                     `experiment_analyzer.py`
  ---------------------------------------------------------------------

------------------------------------------------------------------------

## 2. システム構成

### 2.1 ディレクトリ構成

会話内で確認できた主なパスを示す。その他のファイル・サブディレクトリは省略している。

``` text
/workspace/
├── configs/
│   └── hpo_config.yaml
├── myconfigs/
│   └── resnet18_voc2007_multilabel.py
├── tools/
│   ├── llm_optimizer.py
│   ├── experiment_runner.py
│   ├── experiment_analyzer.py
│   └── archive_experiments.py
├── dataset/
│   └── VOCdevkit/
│       └── VOC2007/
├── experiments/
│   └── experiment_XXXX/
│       ├── config.py
│       ├── result.json
│       ├── train.log
│       └── work_dir/
├── analysis/
│   ├── experiment_history.csv
│   └── experiment_summary.json
└── archive/
    └── YYYYMMDD_HHMMSS_microseconds/
        ├── experiments/
        └── analysis/
```

`experiments`
配下の実験ディレクトリ名や保存ファイルの全構成は、実際の実装に合わせて読み替えること。

### 2.2 各スクリプトの役割

  --------------------------------------------------------------------------------------------------
  スクリプト                 役割
  -------------------------- -----------------------------------------------------------------------
  `llm_optimizer.py`         YAML読込、実験履歴読込、LLMへの提案要求、提案検証、重複確認、実験起動

  `experiment_runner.py`     CLI引数検証、MMPretrain Config生成、学習実行、ログ解析、結果保存

  `experiment_analyzer.py`   実験結果を集約し、CSVおよびJSONの分析データを生成

  `archive_experiments.py`   `experiments` と `analysis` を日時付きディレクトリへ退避
  --------------------------------------------------------------------------------------------------

### 2.3 データの流れ

``` mermaid
flowchart TD
    A["hpo_config.yaml"] --> B["llm_optimizer.py"]
    C["過去の result.json"] --> B
    B --> D["探索空間・履歴を含むプロンプト"]
    D --> E["Ollama / qwen3"]
    E --> F["パラメータ提案 JSON"]
    F --> G["validate_proposal"]
    G --> H["重複提案チェック"]
    H --> I["experiment_runner.py"]
    I --> J["MMPretrain Config生成"]
    J --> K["MMPretrain 学習"]
    K --> L["ログ・評価結果"]
    L --> M["result.json"]
    M --> C
    M --> N["experiment_analyzer.py"]
    N --> O["experiment_history.csv"]
    N --> P["experiment_summary.json"]
```

------------------------------------------------------------------------

## 3. 実験処理フロー

### 3.1 HPO 1サイクル

1.  YAML設定を読み込む。
2.  `experiments/experiment_*/result.json` から完了済み実験を読み込む。
3.  履歴がない場合はCold
    Start、存在する場合はOptimizationとしてプロンプトを構築する。
4.  Ollamaへ提案を要求する。
5.  提案JSONを探索空間・条件付きパラメータのルールで検証する。
6.  過去の実験と重複していないか確認する。
7.  `experiment_runner.py` をサブプロセスとして起動する。
8.  Configを生成してMMPretrainで学習する。
9.  ログから評価指標を収集し、実験結果を保存する。
10. 次のサイクルでは更新された履歴をLLMへ渡す。

### 3.2 シーケンス図

``` mermaid
sequenceDiagram
    autonumber
    participant User as ユーザー
    participant Optimizer as llm_optimizer.py
    participant Hist as 実験履歴
    participant LLM as Ollama
    participant Runner as experiment_runner.py
    participant MM as MMPretrain
    participant Result as result.json

    User->>Optimizer: HPO開始（反復回数）
    Optimizer->>Hist: 完了済み実験を読み込む
    Hist-->>Optimizer: 実験履歴

    loop 最大反復回数まで
        Optimizer->>Optimizer: プロンプト構築
        Optimizer->>LLM: パラメータ提案要求
        LLM-->>Optimizer: 提案JSON
        Optimizer->>Optimizer: 提案値の検証
        Optimizer->>Hist: 重複条件を確認
        Hist-->>Optimizer: 重複有無

        alt 不正な提案または重複
            Optimizer->>LLM: 修正・再提案要求
            LLM-->>Optimizer: 再提案JSON
            Optimizer->>Optimizer: 再検証
        else 有効な新規提案
            Optimizer->>Runner: CLI引数付きで起動
            Runner->>Runner: Config生成・保存
            Runner->>MM: 学習スクリプト起動
            MM-->>Runner: 学習ログ・評価結果
            Runner->>Result: 実験結果を保存
            Runner-->>Optimizer: 実行結果
            Optimizer->>Hist: 次回用の履歴を更新
        end
    end
    Optimizer-->>User: HPO終了
```

> 図は実装の概念的な処理順を示す。再提案のループ回数、実験失敗時の扱い、
> `llm_optimizer.py`
> が結果を同期的に待つかどうかの細部は、該当関数の現行実装で確認すること。

### 3.3 Cold Start と Optimization

  ----------------------------------------------------------------------------------------
  状態              条件                    LLMに渡す情報
  ----------------- ----------------------- ----------------------------------------------
  Cold Start        完了済み履歴が0件       YAML探索空間、目的、制約。初期値を提案させる

  Optimization      完了済み履歴が1件以上   YAML探索空間、過去のパラメータ、評価指標
  ----------------------------------------------------------------------------------------

履歴がない場合でも、YAMLの探索範囲と固定パラメータは適用される。
履歴がある場合、過去の実験条件・評価値を次の提案の参考情報として利用する。

------------------------------------------------------------------------

## 4. YAML設定仕様

設定ファイル:

``` text
/workspace/configs/hpo_config.yaml
```

### 4.1 基本構造

``` yaml
llm:
  base_url: "http://host.docker.internal:11434"
  model: "qwen3:latest"
  temperature: 0.2

optimization:
  max_proposal_retries: 5
  # objectives等の追加設定は実ファイルを参照

search_space:
  # 探索対象のパラメータを定義

fixed_parameters:
  seed: 42

experiment:
  runner: "/workspace/tools/experiment_runner.py"
  experiments_dir: "/workspace/experiments"
  # その他の保存先設定は実ファイルを参照
```

上記は会話内で確認されたキーを用いた構造例であり、YAML全体の完全な転記ではない。
実際の必須キーは `validate_config()` と現行YAMLを正とする。

### 4.2 探索パラメータの記述形式

  キー            意味
  --------------- ---------------------------------
  `enabled`       探索対象に含めるか
  `type`          `categorical` / `float` / `int`
  `values`        候補値（categorical）
  `min` / `max`   数値探索の下限・上限
  `strategy`      数値探索方式
  `condition`     条件付きパラメータの有効条件
  `description`   LLM向けの説明

例:

``` yaml
search_space:
  batch_size:
    enabled: true
    type: categorical
    values: [16, 32, 64]
    description: "Training batch size"

  learning_rate:
    enabled: true
    type: float
    strategy: log_uniform
    min: 0.00001
    max: 0.01
    description: "Optimizer learning rate"
```

### 4.3 探索方式

  type                 設定                       説明
  -------------------- -------------------------- ------------------------
  `categorical`        `values`                   指定された候補から選択
  `float`              `min`, `max`, `strategy`   浮動小数点数を探索
  `int`                `min`, `max`, `strategy`   整数を探索
  数値 `uniform`       `strategy: uniform`        範囲内を一様に探索
  数値 `log_uniform`   `strategy: log_uniform`    対数スケールで探索

数値探索方式の具体的なサンプリング実装は `validate_value()`
および提案生成処理を参照すること。
LLMが候補を提案する方式と、Python側でサンプリングする方式を混同しないこと。

### 4.4 条件付きパラメータ

特定の親パラメータの値に応じて有効化する。

``` yaml
momentum:
  enabled: true
  type: float
  strategy: uniform
  min: 0.85
  max: 0.99
  condition:
    optimizer_type: SGD
```

この例では、`optimizer_type` が `SGD` の場合だけ `momentum`
を提案対象にする。

現在確認されている条件付きパラメータの例:

  ---------------------------------------------------------------------
  パラメータ                         有効条件
  ---------------------------------- ----------------------------------
  `momentum`                         `optimizer_type: SGD`

  `label_smooth_val`                 LabelSmoothLossを選択した場合

  `focal_gamma`, `focal_alpha`       FocalLossを選択した場合

  `asymmetric_gamma_pos`,            Asymmetric系Lossを選択した場合
  `asymmetric_gamma_neg`,            
  `asymmetric_clip`                  

  `scheduler_milestones`,            MultiStepLR
  `scheduler_multistep_gamma`        

  `scheduler_step_size`,             StepLR
  `scheduler_step_gamma`             

  `scheduler_t_max`,                 CosineAnnealingLR
  `scheduler_eta_min`                

  `scheduler_exponential_gamma`      ExponentialLR
  ---------------------------------------------------------------------

条件判定は `is_parameter_active()`
が行う。現在確認されている実装は、条件に指定された各セレクタの値が一致するかを判定する方式である。

### 4.5 Schedulerの探索設定

会話内で確認された設定:

``` yaml
scheduler_type:
  enabled: true
  type: categorical
  values: [MultiStepLR, StepLR, CosineAnnealingLR, ExponentialLR]

scheduler_milestones:
  enabled: true
  type: categorical
  values: [[20, 30], [30, 45], [40, 60], [50, 75]]
  condition:
    scheduler_type: MultiStepLR

scheduler_multistep_gamma:
  enabled: true
  type: float
  strategy: uniform
  min: 0.1
  max: 0.5
  condition:
    scheduler_type: MultiStepLR

scheduler_step_size:
  enabled: true
  type: categorical
  values: [10, 20, 30, 40]
  condition:
    scheduler_type: StepLR

scheduler_step_gamma:
  enabled: true
  type: float
  strategy: uniform
  min: 0.1
  max: 0.5
  condition:
    scheduler_type: StepLR

scheduler_t_max:
  enabled: true
  type: categorical
  values: [40, 60, 80, 100]
  condition:
    scheduler_type: CosineAnnealingLR

scheduler_eta_min:
  enabled: true
  type: float
  strategy: log_uniform
  min: 1e-7
  max: 1e-4
  condition:
    scheduler_type: CosineAnnealingLR

scheduler_exponential_gamma:
  enabled: true
  type: float
  strategy: uniform
  min: 0.90
  max: 0.99
  condition:
    scheduler_type: ExponentialLR
```

### 4.6 Data Augmentationの探索設定

現在の探索対象は次の4パラメータである。

``` yaml
crop_ratio_min:
  enabled: true
  type: categorical
  values: [0.5, 0.7, 0.8]
  description: "Minimum crop area ratio for RandomResizedCrop"

flip_prob:
  enabled: true
  type: float
  strategy: uniform
  min: 0.0
  max: 0.5
  description: "Horizontal flip probability"

color_jitter_prob:
  enabled: true
  type: float
  strategy: uniform
  min: 0.0
  max: 0.8
  description: "ColorJitter application probability"

color_jitter_strength:
  enabled: true
  type: float
  strategy: uniform
  min: 0.0
  max: 0.3
  description: "ColorJitter brightness, contrast and saturation strength"
```

対応関係:

  ------------------------------------------------------------------------------------------
  HPOパラメータ             MMPretrain Transform  設定内容
  ------------------------- --------------------- ------------------------------------------
  `crop_ratio_min`          `RandomResizedCrop`   `crop_ratio_range=(crop_ratio_min, 1.0)`

  `flip_prob`               `RandomFlip`          `prob`

  `color_jitter_prob`       `RandomApply`         `prob`

  `color_jitter_strength`   `ColorJitter`         brightness / contrast / saturation
  ------------------------------------------------------------------------------------------

`RandomResizedCrop.scale=224`
は出力サイズであり、切り出す領域の面積比とは別の値である。
面積比の下限は `crop_ratio_range` で制御する。

ColorJitterはRandomApplyでラップし、確率的に適用する。
現在の実装ではbrightness、contrast、saturationに同一strengthを使用し、hueは0.0固定である。

学習時のTransformだけを変更し、Validation/Test
Pipelineは原則変更しない。

### 4.7 固定パラメータ

``` yaml
fixed_parameters:
  seed: 42
```

固定パラメータは探索対象ではなく、実験間で固定する値である。
固定パラメータの追加・変更はYAMLと `validate_proposal()`
の扱いを合わせて確認すること。

------------------------------------------------------------------------

## 5. 提案パラメータの検証

`llm_optimizer.py` はLLMの出力をそのまま実行せず、`validate_proposal()`
で検証する。

検証時の主な観点:

-   有効な探索パラメータが揃っているか
-   無効・条件不成立のパラメータが混入していないか
-   型が一致しているか
-   categoricalの候補に含まれるか
-   数値がmin/maxの範囲内か
-   条件付きパラメータの整合性
-   過去の実験と重複していないか

不正な提案の場合はエラー内容をプロンプトに追加して再提案を要求する。
重複の場合も過去の履歴を示して別の組み合わせを要求する。

提案生成関数のシグネチャ（確認済み）:

``` python
generate_unique_proposal(
    base_url,
    model,
    history,
    config,
    max_retries
)
```

同関数内で `build_prompt(history, config)`
を呼び出すため、呼び出し側でprompt引数を渡さない。

------------------------------------------------------------------------

### 5.1 LLMに送信するプロンプトの構成

`llm_optimizer.py` の `generate_unique_proposal()`
は、各提案の生成前に次の関数を呼び出す。

``` python
prompt = build_prompt(history, config)
```

`build_prompt()`
は固定の短い質問文ではなく、YAML設定と実験履歴からプロンプト本文を組み立てる。
そのため、探索対象や最適化目標をYAMLで変更すると、LLMに送信する内容も連動して変わる。

プロンプトに含まれる主な情報は次のとおり。

  ---------------------------------------------------------------------------------------------------------------
  セクション               内容                                                     データの取得元
  ------------------------ -------------------------------------------------------- -----------------------------
  実行モード               Cold Start または Optimization                           `history` の件数

  実験履歴                 過去の実験ID、パラメータ、mAP、Loss、実行時間            `load_experiment_history()`

  最適化目標               指標名、最大化/最小化、優先順位                          `optimization.objectives`

  探索対象                 有効なパラメータ、型、候補値または範囲、探索方式、説明   `search_space`

  固定パラメータ           LLMが変更してはいけない値                                `fixed_parameters`

  条件付きパラメータ規則   どの親パラメータの値で有効になるか                       `search_space.*.condition`

  提案ルール               探索範囲の遵守、履歴との重複回避、理由の説明など         `build_prompt()` 内の指示文

  出力形式                 有効な探索パラメータと `reason` を含むJSON               有効パラメータから動的生成
  ---------------------------------------------------------------------------------------------------------------

**重要:** 以下は会話内で確認した `build_prompt()`
の構成を説明するためのテンプレートであり、
実際に送信される文字列を一字一句そのまま転記したものではない。
数値・候補値・履歴・パラメータ名は実行時のYAMLと履歴に応じて変化する。

### 5.2 Cold Start時のプロンプト

完了済み実験の履歴が0件の場合、プロンプトはCold Startモードになる。
冒頭では、過去の実験履歴がないことと、今回が初回のパラメータ選定であることをLLMに伝える。

概念的な本文例:

``` text
【実行モード：Cold Start】

過去の実験履歴はありません。
今回が最初の実験です。
探索空間と最適化目標を確認し、初期ハイパーパラメータを提案してください。

【実験履歴】
[]

【最適化目標】
- best_val_mAP: maximize (priority: 1)
- best_val_loss: minimize (priority: 2)

【探索対象パラメータ】
（YAMLのsearch_spaceからenabled=trueの項目を動的に挿入）
- パラメータ名
- type
- values または min / max / strategy
- condition（設定されている場合）
- description（設定されている場合）

【固定パラメータ】
（YAMLのfixed_parametersを挿入）
例:
- seed: 42

【提案ルール】
- 指定された探索範囲・候補値・型を守る
- 条件付きパラメータは条件が成立する場合だけ出力する
- 固定パラメータを変更しない
- 探索対象外のパラメータを出力しない
- 初期実験として妥当な組み合わせを選ぶ
- 提案理由をreasonとして説明する

【出力形式】
有効な探索パラメータとreasonを含むJSONを出力する。
```

Cold
Startでは履歴を根拠にした改善分析はできないため、LLMはYAMLに定義された探索範囲、目的、固定値、条件を使って初期値を選ぶ。

### 5.3 Optimization時のプロンプト

完了済み実験が1件以上ある場合、Optimizationモードになる。 Cold
Startと同じ設定情報に加えて、過去の実験履歴をJSON形式で渡し、結果を比較した上で次の提案を行うよう指示する。

概念的な本文例:

``` text
【実行モード：Optimization】

過去の実験履歴があります。
以下の観点で履歴を分析してください。

【実験履歴】
（load_experiment_history() が返した履歴をJSON形式で挿入）

【最適化目標】
- best_val_mAP: maximize (priority: 1)
- best_val_loss: minimize (priority: 2)

【探索対象パラメータ】
（YAMLの有効なsearch_space項目を動的に挿入）

【固定パラメータ】
（YAMLのfixed_parametersを挿入）

【分析・提案ルール】
- 過去の実験結果とパラメータの関係を確認する
- 最優先の評価指標を重視する
- 過去に試したパラメータ組み合わせを再提案しない
- 探索範囲、候補値、型、条件付きパラメータの規則を守る
- 有効な探索対象パラメータだけを出力する
- 固定パラメータは変更しない
- 次の実験で変更する理由をreasonとして説明する

【出力形式】
有効な探索パラメータとreasonを含むJSONを出力する。
```

実際に確認された最適化目標は、`best_val_mAP` の最大化を優先順位1、
`best_val_loss` の最小化を優先順位2とする設定である。
ただし、目的の内容や優先順位はYAMLの `optimization.objectives`
に依存する。

### 5.4 JSON出力の形式

LLMには、YAML上で有効かつ条件が成立している探索パラメータだけを出力させる。
出力例は、実行時に有効パラメータから組み立てられるため、常に同じキーになるわけではない。

今回のData Augmentation探索を含む提案例:

``` json
{
  "max_epochs": 80,
  "batch_size": 32,
  "optimizer_type": "AdamW",
  "learning_rate": 0.001,
  "weight_decay": 0.0001,
  "loss_type": "FocalLoss",
  "loss_weight": 1.0,
  "crop_ratio_min": 0.7,
  "flip_prob": 0.3,
  "color_jitter_prob": 0.5,
  "color_jitter_strength": 0.2,
  "scheduler_type": "CosineAnnealingLR",
  "focal_gamma": 2.0,
  "focal_alpha": 0.2,
  "scheduler_t_max": 80,
  "scheduler_eta_min": 0.000001,
  "seed": 42,
  "reason": "高mAPの実験結果を参考に、Optimizer、Loss、Schedulerとデータ拡張を調整する"
}
```

これは実際の提案生成テストで得られた値をベースにした例である。
実際の出力では、条件付きパラメータは選択されたLossやSchedulerに応じて変わる。
例えばFocalLossを選択した場合は `focal_gamma` と `focal_alpha`
が必要になり、 CosineAnnealingLRを選択した場合は `scheduler_t_max` と
`scheduler_eta_min` が必要になる。

### 5.5 不正提案・重複提案時に追加送信するプロンプト

最初の提案が不正、または過去の実験と重複していた場合、
`generate_unique_proposal()`
は元のプロンプトに再提案要求を追加し、LLMへ再度送信する。 再試行回数は
`optimization.max_proposal_retries` に従う。

**バリデーション失敗時**

``` text
【再提案の要求】

直前の提案は検証に失敗しました。

エラー内容:
（validate_proposal() が返したValueErrorの内容）

直前のLLM出力:
（直前の提案JSON）

探索範囲、パラメータの型、条件付きパラメータのルールを確認し、
正しいJSON形式で再提案してください。
```

**過去の実験との重複時**

``` text
【再提案の要求】

今回の提案は過去の実験と重複しています。
別のパラメータ組み合わせを提案してください。

過去の実験履歴:
（履歴JSON）
```

これにより、単に同じ質問を繰り返すのではなく、失敗理由や重複情報を次の要求に含める。

### 5.6 プロンプトとPython側の責務分担

LLMのプロンプトは提案のための指示であり、パラメータの正当性を保証するものではない。
最終的な実行可否はPython側で判定する。

``` mermaid
flowchart TD
    A["YAML + 実験履歴"] --> B["build_prompt()"]
    B --> C["Ollamaへプロンプト送信"]
    C --> D["LLMがJSON提案を返す"]
    D --> E["validate_proposal()"]
    E --> F{"検証OK?"}
    F -- "No" --> G["エラー内容をプロンプトに追加"]
    G --> C
    F -- "Yes" --> H["is_duplicate_proposal()"]
    H --> I{"重複?"}
    I -- "Yes" --> J["重複情報をプロンプトに追加"]
    J --> C
    I -- "No" --> K["run_experiment()"]
```

  --------------------------------------------------------------------------------------------------------------
  処理                         担当                           責務
  ---------------------------- ------------------------------ --------------------------------------------------
  探索範囲・目的・履歴の提示   `build_prompt()`               LLMが判断するための文脈を作る

  パラメータ候補の選択         Ollama / LLM                   次の実験条件を提案する

  型・範囲・条件の検証         `validate_proposal()`          不正な値を実行前に拒否する

  重複確認                     `is_duplicate_proposal()`      同じ実験条件の再実行を避ける

  再提案の制御                 `generate_unique_proposal()`   エラー・重複情報を追加し、上限回数まで再試行する

  実験実行                     `run_experiment()`             検証済みパラメータをRunnerへ渡す
  --------------------------------------------------------------------------------------------------------------

この分担により、LLMが探索範囲外の値や不要なキーを出力しても、
Python側で検出して学習実行前に止められる。

## 6. experiment_runner.py の処理

### 6.1 処理概要

`experiment_runner.py`
はCLI引数を受け取り、ベースConfigを読み込んで実験専用Configを生成する。

確認済みのConfig生成順:

1.  `Config.fromfile(BASE_CONFIG)`
2.  Optimizer設定
3.  Loss設定
4.  学習Epoch数
5.  Scheduler設定
6.  Data Augmentation設定
7.  Training DataLoaderのBatch Size
8.  Random Seed
9.  `experiment_dir/config.py` へ保存

### 6.2 ベースConfig

``` text
/workspace/myconfigs/resnet18_voc2007_multilabel.py
```

会話内で確認された主な設定:

  項目            ベース値
  --------------- ---------------------------------------
  モデル          VOCImageClassifier
  Backbone        ResNet-18
  Head            MultiLabelLinearClsHead
  クラス数        20
  入力サイズ      224×224
  Batch Size      32
  Optimizer       SGD
  Learning Rate   0.01
  Momentum        0.9
  Weight Decay    0.0001
  Loss            CrossEntropyLoss (`use_sigmoid=True`)
  Epochs          5（Runner側から上書き可能）
  Scheduler       MultiStepLR

### 6.3 学習用Pipeline

ベースのTraining Pipeline:

``` python
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='RandomResizedCrop', scale=224),
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='PackInputs', meta_keys=(
        'sample_idx', 'img_path', 'ori_shape', 'img_shape',
        'scale_factor', 'flip', 'flip_direction', 'gt_label_difficult'
    ))
]
```

HPOでColorJitterを追加した場合は、PackInputsの直前にRandomApplyを挿入する。

### 6.4 Validation/Test Pipeline

``` python
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='ResizeEdge', scale=256, edge='short'),
    dict(type='CenterCrop', crop_size=224),
    dict(type='PackInputs', meta_keys=(
        'sample_idx', 'img_path', 'ori_shape', 'img_shape',
        'scale_factor', 'flip', 'flip_direction', 'gt_label_difficult'
    ))
]
```

Validation/Testにはランダムな学習用拡張を追加しない。

### 6.5 実験結果に保存するデータ

確認済みの結果保存処理では、少なくとも次のカテゴリが保存対象となる。

-   Optimizer
-   Loss
-   Scheduler
-   Batch Size
-   Epoch数
-   Seed
-   Augmentation
-   評価指標
-   実行時間
-   実験ID・ステータス

Augmentationは `hyperparameters.augmentation`
に、Transformの実設定値として保存する。

------------------------------------------------------------------------

## 7. 実験履歴とアーカイブ

### 7.1 履歴の読込

`load_experiment_history(config)`
は次のパターンで結果ファイルを検索する。

``` text
/workspace/experiments/experiment_*/result.json
```

`status == "completed"` の実験を履歴に含める。

履歴に含める主な項目:

-   実験ID
-   Optimizer / Learning Rate / Weight Decay / Momentum
-   LossとLoss固有パラメータ
-   Batch Size / Epoch数 / Seed
-   Scheduler
-   Data Augmentation
-   best_val_mAP
-   best_val_loss
-   duration_seconds

### 7.2 旧実験との互換性

Augmentation保存機能を追加する前の実験には
`hyperparameters.augmentation` が存在しない。
現行の履歴読込処理では、旧実験を次のベースPipeline相当として扱う。

  パラメータ               旧実験の補完値
  ----------------------- ----------------
  crop_ratio_min                0.08
  flip_prob                     0.5
  color_jitter_prob             0.0
  color_jitter_strength         0.0

これは当時のベースPipelineを表現する履歴値であり、現在の探索候補に含まれる必要はない。

### 7.3 アーカイブ

`archive_experiments.py`
は実験結果と分析結果を日時付きフォルダへ退避する。

対象:

``` text
/workspace/experiments
/workspace/analysis
```

ドライラン:

``` bash
python /workspace/tools/archive_experiments.py --dry-run
```

実行:

``` bash
python /workspace/tools/archive_experiments.py
```

アーカイブ後、次の実験を行う前に空の作業ディレクトリを作成する。

``` bash
mkdir -p /workspace/experiments
mkdir -p /workspace/analysis
```

アーカイブは削除ではなく退避である。実行前にドライランの対象を確認すること。

------------------------------------------------------------------------

## 8. 実行手順

以下のコマンドはDockerコンテナ内で実行する。

### 8.1 前提確認

``` bash
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

GPUが認識され、CUDAが利用可能であることを確認する。

Ollama接続先とモデルはYAMLで確認する。

``` yaml
llm:
  base_url: "http://host.docker.internal:11434"
  model: "qwen3:latest"
```

### 8.2 YAMLの読込確認

``` bash
python - <<'PY'
import sys
sys.path.insert(0, "/workspace/tools")

from llm_optimizer import load_config

config = load_config("/workspace/configs/hpo_config.yaml")
print(config["llm"])
print(config["optimization"])
print(config["experiment"])
PY
```

### 8.3 Cold Startで開始する場合

過去の実験履歴を新しいHPOに引き継がない場合は、アーカイブを行う。

``` bash
python /workspace/tools/archive_experiments.py --dry-run
python /workspace/tools/archive_experiments.py

mkdir -p /workspace/experiments
mkdir -p /workspace/analysis
```

その後、実験履歴が0件であることを確認する。

``` bash
find /workspace/experiments -mindepth 2 -maxdepth 2 -name result.json -print
```

何も表示されなければ、少なくとも上記パターンで検出される実験結果はない。

### 8.4 提案生成だけをテストする

学習を開始せず、LLMの提案とバリデーションを確認する。

``` bash
python - <<'PY'
import sys
sys.path.insert(0, "/workspace/tools")

from llm_optimizer import (
    load_config,
    load_experiment_history,
    generate_unique_proposal,
)

config = load_config("/workspace/configs/hpo_config.yaml")
history = load_experiment_history(config)

proposal = generate_unique_proposal(
    config["llm"]["base_url"],
    config["llm"]["model"],
    history,
    config,
    config["optimization"]["max_proposal_retries"]
)

for key, value in proposal.items():
    print(f"{key}: {value}")
PY
```

提案に含まれる値がYAMLの探索空間と条件に合っていることを確認する。

### 8.5 Config生成だけをテストする

`experiment_runner.py` の `generate_config(args, experiment_dir)`
を利用すると、 学習を起動せずに実験用Configを生成できる。

テストでは `TemporaryDirectory()`
を利用し、既存の実験フォルダを汚さないこと。

生成後、少なくとも次を確認する。

-   Optimizer
-   Loss
-   Scheduler
-   Epoch数
-   Batch Size
-   Train Pipeline
-   Validation Pipeline

### 8.6 HPO実行

会話内で実行例として使用したコマンド:

``` bash
python /workspace/tools/llm_optimizer.py --iterations 10
```

> `--iterations`
> が現行CLIでサポートされていること、および指定回数の意味（最大実験回数か成功実験回数か）は、実行前に
> `python /workspace/tools/llm_optimizer.py --help` と `main()`
> の実装で確認すること。

### 8.7 実験結果の分析

実験後、Analyzerを実行する。正確なCLI引数は現行スクリプトで確認する。

``` bash
python /workspace/tools/experiment_analyzer.py --help
```

分析結果として会話内で確認されたファイル:

``` text
/workspace/analysis/experiment_history.csv
/workspace/analysis/experiment_summary.json
```

------------------------------------------------------------------------

## 9. 運用上の注意

### 9.1 GPUメモリ

RTX 5070 Tiは16GB。実行前と学習中にGPUメモリを確認する。

``` bash
nvidia-smi
watch -n 1 nvidia-smi
```

空きメモリは他プロセスの利用状況により変化する。Batch Size
32でもOOMが発生しないことを保証しない。 OOM時はBatch
Sizeを小さくして再実行し、変更した条件を実験結果に残す。

### 9.2 実験結果の比較

異なるLoss関数を使用した実験では、Validation
Lossの値を単純に横並び比較しない。
モデル選択の主指標と補助指標をYAMLのoptimization
objectivesで明確に定義する。

### 9.3 再現性

各実験のConfig、Seed、ログ、結果JSONを保管する。
実験中にYAMLやベースConfigを変更する場合は、変更前の条件を記録する。
同じ実験番号や保存先を上書きしないこと。

### 9.4 失敗実験

`load_experiment_history()` は `status == "completed"`
の結果だけを履歴に含める。
失敗実験の保存形式、再実行、途中再開の挙動は、実際のRunnerとOptimizerの実装を確認する。

------------------------------------------------------------------------

## 10. トラブルシューティング

  -------------------------------------------------------------------------------------
  症状                         確認箇所
  ---------------------------- --------------------------------------------------------
  LLMに接続できない            Ollama起動状態、`base_url`、Dockerからの名前解決・接続

  提案がバリデーションに失敗   YAMLの型・範囲・condition、LLMのJSON出力

  同じ提案が続く               履歴読込、重複判定、探索空間の広さ

  CLI引数が反映されない        `llm_optimizer.py` の `argument_map` とRunnerの
                               `argparse`

  Augmentationが反映されない   `generate_augmentation_config()` とTrain Pipeline

  Validationに拡張が混入       ベースConfigのval/test pipelineと生成Config

  GPU OOM                      `nvidia-smi`、Batch Size、他プロセスのGPU使用量

  履歴が0件                    実験ディレクトリ、`result.json` の位置、status

  旧実験のAugmentationが欠落   旧形式へのデフォルト補完処理
  -------------------------------------------------------------------------------------

------------------------------------------------------------------------

## 11. 現行実装で確認済みの関数

### `llm_optimizer.py`

  ---------------------------------------------------------------------------------
  関数                             役割
  -------------------------------- ------------------------------------------------
  `load_config()`                  YAML読込

  `validate_config()`              YAML設定検証

  `load_experiment_history()`      result.jsonから履歴読込

  `is_parameter_active()`          条件付きパラメータ判定

  `get_active_parameter_names()`   有効パラメータ一覧

  `build_prompt()`                 LLMプロンプト構築

  `validate_value()`               個別値検証

  `validate_proposal()`            提案全体の検証

  `run_experiment()`               Runnerをサブプロセス起動

  `is_duplicate_proposal()`        重複提案判定

  `generate_unique_proposal()`     LLM提案・再試行・重複回避

  `reset_experiments()`            実験データのリセット関連処理（詳細は実装確認）
  ---------------------------------------------------------------------------------

### `experiment_runner.py`

  関数                               役割
  ---------------------------------- ------------------------------
  `validate_args()`                  CLI値検証
  `generate_optimizer_config()`      Optimizer設定反映
  `generate_loss_config()`           Loss設定反映
  `update_scheduler()`               Scheduler設定反映
  `generate_augmentation_config()`   Train Pipelineの拡張設定反映
  `generate_config()`                実験Config生成・保存
  `run_training()`                   MMPretrain学習起動
  `collect_metrics()`                ログから指標抽出
  `get_augmentation_config()`        実際の拡張設定抽出

------------------------------------------------------------------------

## 12. 今後の拡張候補

現段階では次の拡張は探索対象に含めていない。

-   RandomErasing
-   RandAugment
-   ColorJitterのbrightness / contrast / saturation個別探索
-   BackboneやClassifier Headの構造探索
-   複数seedによる統計的評価
-   途中再開・チェックポイント復旧
-   実験の並列実行
-   Optuna等の探索アルゴリズムとの比較

探索対象を追加する際は、YAMLだけでなく次の全経路を更新する。

1.  YAMLのsearch_space
2.  `validate_proposal()` での条件・値検証
3.  `run_experiment()` のCLI引数マッピング
4.  `experiment_runner.py` のargparseと検証
5.  Config反映処理
6.  `result.json` への保存
7.  `load_experiment_history()` での復元
8.  プロンプトおよび重複判定への影響確認

------------------------------------------------------------------------

## 13. 実行前チェックリスト

### 初回・Cold Start

-   [ ] Ollamaが起動し、指定モデルが利用可能
-   [ ] GPUが認識されている
-   [ ] YAMLの必須設定を確認
-   [ ] 探索範囲・条件付きパラメータを確認
-   [ ] アーカイブのドライランを確認
-   [ ] 必要な実験結果と分析結果をアーカイブ
-   [ ] 空の `experiments` / `analysis` を作成
-   [ ] 実験履歴が0件であることを確認
-   [ ] LLM提案だけのテストを実施
-   [ ] Config生成テストを実施
-   [ ] HPOの反復回数を確認して実行

### 実験終了後

-   [ ] 完了・失敗した実験数を確認
-   [ ] 各 `result.json` を確認
-   [ ] `experiment_history.csv` を生成
-   [ ] `experiment_summary.json` を確認
-   [ ] best mAPとValidation Lossを確認
-   [ ] 上位実験のConfigとログを保存
-   [ ] 次の探索で利用する履歴を確認

------------------------------------------------------------------------

## 付録 A. 重要なパス

  用途                パス
  ------------------- -------------------------------------------------------
  Workspace           `/workspace`
  HPO YAML            `/workspace/configs/hpo_config.yaml`
  Base Config         `/workspace/myconfigs/resnet18_voc2007_multilabel.py`
  LLM Optimizer       `/workspace/tools/llm_optimizer.py`
  Experiment Runner   `/workspace/tools/experiment_runner.py`
  Analyzer            `/workspace/tools/experiment_analyzer.py`
  Archive Script      `/workspace/tools/archive_experiments.py`
  Dataset             `/workspace/dataset/VOCdevkit/VOC2007`
  Experiments         `/workspace/experiments`
  Analysis            `/workspace/analysis`
  Archive             `/workspace/archive`

## 付録 B. 主要コマンド早見表

``` bash
# GPU確認
nvidia-smi

# LLM OptimizerのCLI確認
python /workspace/tools/llm_optimizer.py --help

# AnalyzerのCLI確認
python /workspace/tools/experiment_analyzer.py --help

# アーカイブ対象確認
python /workspace/tools/archive_experiments.py --dry-run

# 実験結果をアーカイブ
python /workspace/tools/archive_experiments.py

# Cold Start用ディレクトリ作成
mkdir -p /workspace/experiments /workspace/analysis

# HPOを10反復で実行（CLI仕様を確認してから実行）
python /workspace/tools/llm_optimizer.py --iterations 10

# GPU監視
watch -n 1 nvidia-smi
```
