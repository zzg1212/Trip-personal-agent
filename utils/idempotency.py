"""
幂等键守卫（M1：requestId 防重）

pi-durable 的 submission 防重思想：同一 requestId 的重复提交返回已存在的那个结果，
绝不重跑流水线。落到本项目：/chat 入口按 (user_id + request_id) 或
(user_id + session_id + message 哈希) 生成幂等键——

  - 首次请求：占键（inflight），执行完写入完整响应（done，带 TTL）
  - 重复请求（双击/前端重试/断线重发）：
      · done   → 直接回放缓存响应，不重跑
      · inflight → 等待在途请求完成，回放同一结果
  - 原请求失败：释放键，让重试真正重跑

存储：Redis 优先（跨重启/跨进程），不可用降级进程内存。
"""
import asyncio
import hashlib
import json
import logging
import time
from typing import Optional

logger = logging.getLogger(__name__)

_REDIS_UNAVAILABLE = object()  # 哨兵：区分「键不存在」和「Redis 坏了」

_STATUS_INFLIGHT = "0"
_STATUS_DONE = "1"  # done 值 = "1\n<json>"


def make_key(user_id: str, session_id: str, message: str,
             request_id: Optional[str] = None) -> str:
    """幂等键：优先显式 request_id（前端去重友好），缺省用 内容哈希（同会话同消息重发去重）"""
    if request_id:
        raw = f"{user_id}:rid:{request_id}"
    else:
        h = hashlib.md5(f"{user_id}|{session_id}|{message}".encode("utf-8")).hexdigest()
        raw = f"{user_id}:hash:{h}"
    return f"shanglv:idem:{raw}"


class IdempotencyGuard:
    """/chat 幂等守卫：Redis 优先，降级进程内存。任何内部异常不阻断主流程。"""

    def __init__(self, redis_config: Optional[dict] = None, ttl_sec: int = 300):
        self._ttl = ttl_sec
        self._redis = None
        self._redis_ok = False
        # 内存降级：key -> ("inflight", asyncio.Event) | ("done", json_str)
        self._mem: dict = {}
        self._mem_ttl: dict = {}  # key -> 过期时间戳
        try:
            import redis as redis_lib
            if redis_config is None:
                from config import REDIS_CONFIG
                redis_config = REDIS_CONFIG
            self._redis = redis_lib.Redis(
                host=redis_config.get("host", "127.0.0.1"),
                port=redis_config.get("port", 6380),
                db=redis_config.get("db", 0),
                password=redis_config.get("password"),
                socket_connect_timeout=2, socket_timeout=2,
                decode_responses=True,
            )
            self._redis.ping()
            self._redis_ok = True
            logger.info("Idempotency guard using Redis")
        except Exception as e:
            logger.warning(f"Idempotency guard Redis unavailable, memory mode: {e}")
            self._redis_ok = False

    # ---------- 对外三入口 ----------

    async def begin(self, key: str) -> tuple:
        """尝试占键。返回：
        ("fresh", None)        → 首次，调用方执行业务
        ("done", response_json) → 已有完成结果，直接回放
        ("inflight", None)     → 在途，等待后应再查（或超时放弃）"""
        try:
            if self._redis_ok:
                got = self._redis.set(key, _STATUS_INFLIGHT, nx=True, ex=self._ttl)
                if got:
                    return "fresh", None
                val = self._redis.get(key)
                if val is None:
                    # TTL 刚好过期 / 被删：重试占一次
                    if self._redis.set(key, _STATUS_INFLIGHT, nx=True, ex=self._ttl):
                        return "fresh", None
                    val = self._redis.get(key) or ""
                if val.startswith(_STATUS_DONE):
                    return "done", val[2:]
                return "inflight", None
            # 内存模式
            self._mem_sweep()
            entry = self._mem.get(key)
            if entry is None:
                self._mem[key] = ("inflight", asyncio.Event())
                self._mem_ttl[key] = time.time() + self._ttl
                return "fresh", None
            status, payload = entry
            if status == "done":
                return "done", payload
            return "inflight", None
        except Exception as e:
            # 守卫故障绝不拦截业务：放行（放弃幂等保证好过拒绝服务）
            logger.warning(f"Idempotency begin failed (pass-through): {e}")
            return "fresh", None

    async def wait_done(self, key: str, timeout_sec: float = 300.0) -> Optional[str]:
        """在途请求等待完成。返回响应 JSON；超时/异常返回 None（调用方自行决定 409 或放行）。"""
        try:
            if self._redis_ok:
                deadline = time.time() + timeout_sec
                while time.time() < deadline:
                    val = self._redis.get(key)
                    if val is None:
                        return None  # 原请求失败释放了键
                    if val.startswith(_STATUS_DONE):
                        return val[2:]
                    await asyncio.sleep(0.4)
                return None
            entry = self._mem.get(key)
            if not entry or entry[0] != "inflight":
                return None
            event: asyncio.Event = entry[1]
            try:
                await asyncio.wait_for(event.wait(), timeout=timeout_sec)
            except asyncio.TimeoutError:
                return None
            entry2 = self._mem.get(key)
            return entry2[1] if entry2 and entry2[0] == "done" else None
        except Exception as e:
            logger.warning(f"Idempotency wait failed: {e}")
            return None

    def complete(self, key: str, response_json: str):
        """请求成功完成：写回完整响应（done），带 TTL"""
        try:
            if self._redis_ok:
                self._redis.set(key, _STATUS_DONE + "\n" + response_json, ex=self._ttl)
                return
            entry = self._mem.get(key)
            self._mem[key] = ("done", response_json)
            self._mem_ttl[key] = time.time() + self._ttl
            if entry and entry[0] == "inflight":
                entry[1].set()
        except Exception as e:
            logger.warning(f"Idempotency complete failed: {e}")

    def release(self, key: str):
        """请求失败：释放键，让后续重试真正重跑"""
        try:
            if self._redis_ok:
                self._redis.delete(key)
                return
            entry = self._mem.pop(key, None)
            self._mem_ttl.pop(key, None)
            if entry and entry[0] == "inflight":
                entry[1].set()
        except Exception as e:
            logger.warning(f"Idempotency release failed: {e}")

    def _mem_sweep(self):
        """内存模式过期清理（懒清理，每次 begin 顺带）"""
        now = time.time()
        expired = [k for k, t in self._mem_ttl.items() if t < now]
        for k in expired:
            self._mem.pop(k, None)
            self._mem_ttl.pop(k, None)
