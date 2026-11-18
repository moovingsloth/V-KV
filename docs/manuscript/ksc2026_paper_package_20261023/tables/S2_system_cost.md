**Video-MME cache storage and execution cost.**

|Budget|Method|KV (MiB)|GPU (GiB)|Prefill (s)|Decode (s)|
|---|---|---|---|---|---|
|3K|FP16|234.2|18.88|15.49|0.074|
|3K|INT4|219.5|18.67|18.98|0.171|
|3K|INT2+O|205.7|18.67|20.79|0.214|
|6K|FP16|452.2|20.36|14.51|0.078|
|6K|INT4|401.1|20.15|18.07|0.218|
|6K|INT2+O|375.3|20.15|20.27|0.275|
