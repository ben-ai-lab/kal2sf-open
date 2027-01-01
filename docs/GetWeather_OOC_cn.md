# GetWeather 实验三：补充训练集未覆盖的知识（OOC）

实验三在 [2,000 句去噪训练数据](../datasets/snips_experiment/Getweather_denoised/train_GetWeather_full.json)中追加 [6 条标注样本](../datasets/snips_experiment/GetWeather_supplemental_data/train_GetWeather_supplemental.json)：2 条补充空间关系的用法，4 条补充完整地名。实验二和实验三使用同一份[去噪验证集](../datasets/snips_experiment/Getweather_denoised/validate_GetWeather.json)。

## 空间关系的用法

**1. `near the state of + 州名`**

> What is the forecast **near** the state of Ohio?

训练集中已有 23 处 `near → spatial_relation`，但没有 `near the state of + 州名` 的用法。补充这句后，系统能在验证集 #014 的 `near the state of Wisconsin` 中识别出 `near`。

**2. `locations within the same area`**

> What is the forecast for Eifel National Park and other locations **within the same area**?

训练集中已有 11 处 `within the same area → spatial_relation`，其中有 `spots within the same area`，但没有 `locations within the same area`。补充这句后，系统能在验证集 #028 中识别出 `within the same area`。

## 完整地名

以下 4 个完整地名在去噪训练集中均未出现。重新 Learning 后，两个城市名进入了 `city` 的 MAX Concept，两个 POI 全名进入了 `geographic_poi` 的 MAX Concept。

| 新增训练句 | 完整地名的 Label | 验证集：补充前的预测 |
| --- | --- | --- |
| What is the weather in **Colorado City**? | `city` | #011：`Colorado → state` |
| What is the weather forecast for **Fox Chapel**? | `city` | #089：`Fox Chapel → geographic_poi` |
| What is the weather for **Virgin Islands National Park**? | `geographic_poi` | #031：`Virgin Islands → state` |
| What is the forecast for **Delaware and Lehigh National Heritage Corridor**? | `geographic_poi` | #069：`Delaware → state` |

补充后，系统在这 4 句中均按表中的完整地名和 Label 输出。
