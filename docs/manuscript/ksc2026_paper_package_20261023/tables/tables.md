# 논문 삽입용 표

**Video-MME accuracy (%).**

|Method|3K|6K|
|---|---|---|
|FP16|60.52|62.19|
|INT4|62.52|63.19|
|INT2|53.81|58.78|
|INT2+OSCAR|61.30|62.37|


**MLVU task-mean accuracy (%), matched questions.**

|Budget|n|FP16|INT4|Δ (pp)|
|---|---|---|---|---|
|3K|2174|63.59|65.01|+1.42|
|6K|2172|63.89|65.10|+1.20|


**Precision and retention controls.**

|Budget|Storage|Tokens/head (K)|Acc. (%)|
|---|---|---|---|
|3K|FP16|4.27|60.52|
|3K|INT4 base count|4.27|60.59|
|3K|INT4 expanded|10.54|62.52|
|6K|FP16|8.25|62.19|
|6K|INT4 base count|8.25|62.00|
|6K|INT4 expanded|17.08|63.19|


**Video-MME cache storage and execution cost.**

|Budget|Method|KV (MiB)|GPU (GiB)|Prefill (s)|Decode (s)|
|---|---|---|---|---|---|
|3K|FP16|234.2|18.88|15.49|0.074|
|3K|INT4|219.5|18.67|18.98|0.171|
|3K|INT2+O|205.7|18.67|20.79|0.214|
|6K|FP16|452.2|20.36|14.51|0.078|
|6K|INT4|401.1|20.15|18.07|0.218|
|6K|INT2+O|375.3|20.15|20.27|0.275|


**Additional 6K controls.**

|Configuration|Tokens/head (K)|KV (MiB)|Acc. (%)|
|---|---|---|---|
|FP16 baseline|8.25|452.2|62.19|
|INT4 ranked|17.08|401.1|63.19|
|INT4 random extras|17.08|401.1|63.04|
|FP16 enlarged|16.83|921.0|63.11|


**Video-MME duration breakdown (%).**

|Budget|Method|Short|Medium|Long|All|
|---|---|---|---|---|---|
|3K|FP16|72.67|57.78|51.11|60.52|
|3K|INT4|74.22|60.33|53.00|62.52|
|3K|INT2|67.78|50.22|43.44|53.81|
|3K|INT2+O|74.44|58.56|50.89|61.30|
|6K|FP16|74.44|60.67|51.44|62.19|
|6K|INT4|74.44|62.44|52.67|63.19|
|6K|INT2|72.78|55.89|47.67|58.78|
|6K|INT2+O|73.56|60.56|53.00|62.37|


