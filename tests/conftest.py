"""测试的公共设置。

默认把第二路检索固定成哈希向量：这样跑测试不会去下载 embedding 模型，
整套测试离线、几秒内跑完。需要测 dense 的用例自己注入一个假的编码函数。
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("SCICHECK_RETRIEVER", "hash")
# 测试不许碰真实的大模型 key
for _name in ("SCICHECK_API_KEY", "OPENAI_API_KEY"):
    os.environ.pop(_name, None)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# 本机的 config.local.json 里可能存着真 key：测试一律当它不存在
import scicheck.config  # noqa: E402

scicheck.config.CONFIG_FILE = Path(__file__).with_name("no-such-config.json")
