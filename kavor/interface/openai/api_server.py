import argparse
import asyncio
import json
import time
import uuid
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from kavor.engine.async_engine import AsyncEngine
from kavor.engine.multimodal import PromptInputs
from kavor.interface.cli import add_server_args
from kavor.interface.parser.factory import *
from kavor.sampling_params import SamplingParams
from kavor.utils.banner import print_banner, runtime_info

from .request import *
from .response import *
from .streaming import STREAM_HEADERS, stream_chat_completion, stream_generate


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="api_server")
    add_server_args(parser)  # 参数定义统一放在 cli.py,kavor serve 子命令复用
    return parser.parse_args(argv)


class APIError(Exception):
    """OpenAI 风格的错误信封:{"error": {"message", "type", "param", "code"}}"""

    def __init__(self, message: str, status_code: int = 400,
                 type: str = "invalid_request_error",
                 param: str | None = None, code: str | None = None):
        self.message = message
        self.status_code = status_code
        self.type = type
        self.param = param
        self.code = code


def model_not_found(requested: str, served: str) -> APIError:
    return APIError(
        f"The model `{requested}` does not exist. This server serves `{served}`.",
        status_code=404, param="model", code="model_not_found")


def normalize_tool_calls(tool_calls: list[dict]) -> list[dict]:
    """OpenAI 客户端把 function.arguments 作为 JSON 字符串回传,而 Qwen 的
    chat template 需要遍历 arguments 的键值对(mapping);这里统一转成 dict。"""
    normalized = []
    for raw in tool_calls:
        call = dict(raw)
        function = call.get("function")
        if isinstance(function, dict):
            function = dict(function)
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments) if arguments.strip() else {}
                except json.JSONDecodeError as exc:
                    raise APIError(
                        f"tool_calls function.arguments is not valid JSON: {exc}",
                        param="messages",
                    ) from exc
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                raise APIError(
                    "tool_calls function.arguments must be a JSON object",
                    param="messages",
                )
            function["arguments"] = arguments
            call["function"] = function
        normalized.append(call)
    return normalized


def to_template_message(item: ChatMessage) -> dict:
    """消息转成 chat template 的输入形态,保留工具调用/思考等历史字段。"""
    msg = {"role": item.role, "content": item.content}
    if item.name is not None:
        msg["name"] = item.name
    if item.tool_call_id is not None:
        msg["tool_call_id"] = item.tool_call_id
    if item.tool_calls:
        msg["tool_calls"] = normalize_tool_calls(item.tool_calls)
    if item.reasoning_content is not None:
        msg["reasoning_content"] = item.reasoning_content
    return msg


def to_sampling_params(req: ChatCompletionRequest | GenerateRequest, args: argparse.Namespace) -> SamplingParams:
    max_tokens = req.max_tokens or getattr(req, "max_completion_tokens", None) or args.max_model_len
    temperature = args.temperature if req.temperature is None else req.temperature
    # temperature=0 表示 greedy(argmax 取最小下标),由采样 kernel 直接处理
    return SamplingParams(
        temperature=temperature,
        max_tokens=min(max_tokens, args.max_model_len),
        ignore_eos=getattr(req, "ignore_eos", False),
    )

async def consume_all(queue: asyncio.Queue) -> tuple[list[int], str, int | None]:
    """消费到流结束,返回 (token_ids, finish_reason, cached_tokens)。

    cached_tokens 来自引擎的 ("stats", ...) 消息(prefix cache 命中数);
    未开缓存或旧版引擎不推送时为 None。"""
    token_ids: list[int] = []
    finish_reason = "stop"
    error: str | None = None
    cached_tokens: int | None = None
    while True:
        item = await queue.get()
        if item is None:
            break
        kind, payload = item
        if kind == "delta":
            token_ids.extend(payload)
        elif kind == "stats":
            cached_tokens = payload.get("cached_tokens")
        elif kind == "finish":
            finish_reason = payload
        elif kind == "error":
            error = payload
    # Failures inside the engine thread (e.g. an oversized prompt) happen after
    # the HTTP layer has started responding; turn them into a real error
    # response instead of an empty result with finish_reason=error.
    if finish_reason == "error":
        raise APIError(error or "failed to submit the request",
                       status_code=400, code="invalid_request")
    if finish_reason == "abort":
        raise APIError(error or "engine aborted the request",
                       status_code=500, type="server_error",
                       code="internal_error")
    return token_ids, finish_reason, cached_tokens


def build_app(args: argparse.Namespace, engine: AsyncEngine) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine.loop = asyncio.get_running_loop()
        app.state.engine = engine
        app.state.args = args
        app.state.paser = get_paser(args.model, engine.tokenizer)
        yield
        engine.exit()

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(APIError)
    async def api_error_handler(request: Request, exc: APIError):
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"message": exc.message, "type": exc.type,
                               "param": exc.param, "code": exc.code}},
        )

    def check_model(requested: str) -> None:
        """请求里的 model 必须和本服务实际提供的名字一致(/v1/models 里的 id)。"""
        served = app.state.engine.model_name
        if requested != served:
            raise model_not_found(requested, served)

    @app.get("/health")
    async def health():
        if app.state.engine.is_alive():
            return {"status": "ok"}
        return JSONResponse(status_code=503, content={"status": "engine thread dead"})

    @app.get("/v1/models")
    async def list_models():
        return {
            "object": "list",
            "data": [{
                "id": app.state.engine.model_name,
                "object": "model",
                "owned_by": "kavor",
            }],
        }

    @app.post("/generate")
    async def generate(req: GenerateRequest):
        if req.model is not None:
            check_model(req.model)
        if not req.prompt:
            raise HTTPException(status_code=400, detail="prompt 不能为空")
        request_id = req.request_id or uuid.uuid4().hex
        queue = await app.state.engine.add_request(
            request_id, req.prompt, to_sampling_params(req, app.state.args))

        if req.stream:
            return StreamingResponse(
                stream_generate(queue, app.state.engine.tokenizer),
                media_type="text/event-stream",
                headers=STREAM_HEADERS,
            )

        token_ids, finish_reason, _ = await consume_all(queue)
        return {
            "request_id": request_id,
            "text": app.state.engine.tokenizer.decode(token_ids, skip_special_tokens=True),
            "token_ids": token_ids,
            "num_completion_tokens": len(token_ids),
            "finish_reason": finish_reason,
        }
        
    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest):
        check_model(req.model)

        request_id = uuid.uuid4().hex
        enable_prompt_tokens_details = getattr(
            app.state.args, "enable_prompt_tokens_details", False)

        messages = [to_template_message(item) for item in req.messages]

        template_kwargs = {
            **(getattr(app.state.args, "default_chat_template_kwargs", None) or {}),
            **(req.chat_template_kwargs or {}),
        }
        
        inputs = PromptInputs.build_inputs(
            app.state.engine.tokenizer,
            app.state.engine.processor,
            messages,
            max_pixels=getattr(app.state.args, "mm_max_pixels", None),
            tools=req.tools,
            **template_kwargs,
        )
        parsed_prompt = inputs.prompt

        queue = await app.state.engine.add_request(
            request_id, inputs, to_sampling_params(req, app.state.args))

        if req.stream:
            include_usage = bool((req.stream_options or {}).get("include_usage"))
            return StreamingResponse(
                stream_chat_completion(
                    queue,
                    app.state.engine.tokenizer,
                    app.state.paser,
                    parsed_prompt,
                    request_id=f"chatcmpl-{uuid.uuid4().hex}",
                    model=req.model,
                    prompt_tokens=len(inputs.token_ids),
                    include_usage=include_usage,
                    enable_prompt_tokens_details=enable_prompt_tokens_details,
                ),
                media_type="text/event-stream",
                headers=STREAM_HEADERS,
            )

        token_ids, finish_reason, cached_tokens = await consume_all(queue)
        parsed = app.state.paser.parse(
            app.state.engine.tokenizer.decode(token_ids), parsed_prompt)
        if parsed.tool_calls:
            # OpenAI 约定:本轮以工具调用结束时 finish_reason=tool_calls
            finish_reason = "tool_calls"

        prompt_tokens = len(inputs.token_ids)
        response = ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex}",
            created=int(time.time()),
            model=req.model,
            choices=[
                Choice(
                    index=0,
                    message=ChatCompletionMessage(
                        content=parsed.content,
                        tool_calls=parsed.tool_calls,
                        reasoning=parsed.reasoning,
                    ),
                    finish_reason=finish_reason,
                )
            ],
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=len(token_ids),
                total_tokens=prompt_tokens + len(token_ids),
                prompt_tokens_details=make_prompt_tokens_details(
                    enable_prompt_tokens_details, cached_tokens),
            ),
        )
        
        return response

    return app

def banner_info(args: argparse.Namespace) -> dict[str, str]:
    """横幅里展示的启动信息:模型、运行环境、并行配置、监听地址。"""
    info = {"model": args.model}
    served = getattr(args, "served_model_name", None)
    if served and served != args.model:
        info["served"] = served
    info["runtime"] = " · ".join(f"{k} {v}" for k, v in runtime_info().items())
    info["engine"] = (
        f"TP={args.tensor_parallel_size} · max_model_len={args.max_model_len}"
        f" · eager={'on' if args.enforce_eager else 'off'}"
        f" · cache={'off' if getattr(args, 'disable_cache', False) else 'on'}")
    info["api"] = f"http://{args.host}:{args.port}"
    return info


def run(args: argparse.Namespace):
    # 先亮 logo 再加载模型:权重加载可能要几十秒,横幅能立刻说明进程已经起来了
    print_banner(banner_info(args))
    engine = AsyncEngine(
        args.model,
        model_name=args.served_model_name,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        disable_cache=getattr(args, "disable_cache", False),
        enable_mm_cache=args.enable_mm_cache,
        mm_cache_size_gb=args.mm_cache_size_gb,
        enforce_eager=args.enforce_eager,
        trust_remote_code=args.trust_remote_code,
        snapshot_decode_states=getattr(args, "snapshot_decode_states", False),
        ngram_disk_offload=getattr(args, "ngram_disk_offload", False),
    )
    app = build_app(args, engine)
    uvicorn.run(app, host=args.host, port=args.port)

def main(argv: list[str] | None = None):
    run(parse_args(argv))

if __name__ == "__main__":
    main()
