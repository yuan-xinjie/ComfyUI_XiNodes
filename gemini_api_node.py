import os
import io
import re
import json
import base64
import numpy as np
import torch
from PIL import Image

from comfy_api.latest import io as comfy_io

# google-genai is imported lazily: a missing optional dependency must only
# fail this node at call time, not the whole pack at ComfyUI load time.
genai = None
types = None

_CAMEL_SHIM_INSTALLED = False
_CAMEL_SHIM_CHECKED = False


def _snake_to_camel(name):
    return re.sub(r"_([a-zA-Z])", lambda match: match.group(1).upper(), name)


def _camelize_request_dict(obj):
    """把请求体里的 snake_case 键递归改成 camelCase。

    google-genai 2.x/3.x 在序列化 inlineData（图片）时只把最外层键转成驼峰，
    内层 Blob 的 mime_type 仍是 snake_case；Google 官方端点两种都接受，但不少
    中转网关（如 haochang 这类）只认 camelCase，于是图片被当成无效附件丢掉，
    模型只按文字瞎编，表现为「输出图与输入图完全无关」，甚至把 base64 当文本
    计 token 而报 65536 超限。
    """
    if isinstance(obj, dict):
        return {
            (key if key.startswith("_") else _snake_to_camel(key)): _camelize_request_dict(value)
            for key, value in obj.items()
        }
    if isinstance(obj, list):
        return [_camelize_request_dict(item) for item in obj]
    return obj


def _genai_version():
    try:
        from importlib.metadata import version

        return version("google-genai")
    except Exception:
        return "unknown"


def _install_camel_shim():
    """在 SDK 真正发请求前把 body 转成 camelCase（只做一次，1.x 上等于空操作）。"""
    global _CAMEL_SHIM_INSTALLED, _CAMEL_SHIM_CHECKED
    if _CAMEL_SHIM_INSTALLED:
        return
    try:
        import google.genai._api_client as api_client
    except Exception:
        _CAMEL_SHIM_INSTALLED = True
        return
    try:
        original = api_client.BaseApiClient.request
        if getattr(original, "_xinodes_camelcase", False):
            _CAMEL_SHIM_INSTALLED = True
            return

        def request(self, http_method, path, request_dict, *args, **kwargs):
            global _CAMEL_SHIM_CHECKED
            body = _camelize_request_dict(request_dict)
            if not _CAMEL_SHIM_CHECKED:
                _CAMEL_SHIM_CHECKED = True
                # 只验一次：转完之后若还残留 snake_case 图片字段，说明网关会丢图。
                try:
                    text = json.dumps(body, ensure_ascii=False, default=str)
                    snake = '"mime_type":' in text
                    print(
                        "[XiNodes Gemini] google-genai %s，请求体已转 camelCase（%s）"
                        % (_genai_version(), "仍存在 mime_type，图片可能被丢弃！" if snake else "mimeType ✓")
                    )
                except Exception:
                    pass
            return original(self, http_method, path, body, *args, **kwargs)

        request._xinodes_camelcase = True
        api_client.BaseApiClient.request = request
        _CAMEL_SHIM_INSTALLED = True
        print(f"[XiNodes Gemini] google-genai {_genai_version()}，已启用请求体 camelCase 兼容层。")
    except Exception as error:
        _CAMEL_SHIM_INSTALLED = True
        print(f"[XiNodes Gemini] camelCase 兼容层安装失败：{error}")


def _ensure_genai():
    """Import google.genai on first use (execute paths bind both globals)."""
    global genai, types
    if genai is None:
        try:
            from google import genai as _genai
            from google.genai import types as _types
        except ImportError as error:
            raise RuntimeError(
                "[XiNodes Gemini] the 'google-genai' package is required. "
                "Install it into ComfyUI's Python environment with: "
                "pip install google-genai"
            ) from error
        genai, types = _genai, _types
        _install_camel_shim()
    return genai, types


def tensor_to_pil(tensor_img, max_dim=1536):
    if len(tensor_img.shape) == 4:
        tensor_img = tensor_img[0]
    array = (tensor_img.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    img = Image.fromarray(array)

    w, h = img.size
    max_side = max(w, h)
    if max_side > max_dim:
        scale = max_dim / float(max_side)
        new_w = int(w * scale)
        new_h = int(h * scale)
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85, optimize=True)
    buf.seek(0)
    return Image.open(buf)

def pil_to_part(pil_img):
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=85)
    return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")

def detect_closest_aspect_ratio(pil_img):
    w, h = pil_img.size
    ratio = w / float(h)
    known_ratios = {
        "1:1": 1.0, "3:4": 3/4, "4:3": 4/3, "9:16": 9/16, "16:9": 16/9,
        "2:3": 2/3, "3:2": 3/2, "4:5": 4/5, "5:4": 5/4, "21:9": 21/9
    }
    return min(known_ratios.keys(), key=lambda k: abs(known_ratios[k] - ratio))

def clean_text_media_references(text):
    if not text:
        return ""
    text = re.sub(r'data:image/[a-zA-Z]+;base64,[A-Za-z0-9+/=]+', '', text)
    text = re.sub(r'data:video/[a-zA-Z]+;base64,[A-Za-z0-9+/=]+', '', text)
    text = re.sub(r'!\[.*?\]\([^\)]*\)', '', text)
    text = re.sub(r'\[.*?\]\([^\)]*\.(?:mp4|webm|mov|avi|mkv|png|jpg|jpeg|webp)\)', '', text, flags=re.IGNORECASE)
    text = re.sub(r'<img[^>]*>', '', text, flags=re.IGNORECASE)
    text = re.sub(r'<video[^>]*>.*?</video>', '', text, flags=re.IGNORECASE)
    text = re.sub(r'<video[^>]*>', '', text, flags=re.IGNORECASE)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


GLOBAL_CONTEXT_MEMORY = {}
MAX_CONTEXT_BYTES = 512 * 1024  # 512 KB：只做内存兜底，真正的请求裁剪按 token 算

# 服务端单请求的输入上限（错误信息里明确给出 65536）。注意这是"输入"，
# 不是输出；历史、system prompt、当前 prompt 和参考图全都算在里面。
MAX_INPUT_TOKENS = 65536
# 历史最多占用的 token：给当前 prompt / system prompt / 图片留出余量。
HISTORY_TOKEN_BUDGET = 24000
# 1536px JPEG 单张图的粗略 token 上限（Gemini 按 tile 计费，实际通常更低）。
IMAGE_TOKEN_ESTIMATE = 1500
# 估算误差与协议开销的缓冲，避免卡在 65536 边界上。
TOKEN_SAFETY_MARGIN = 2048


def estimate_tokens(text):
    """粗估 token 数：CJK 字符约 1 token/字，其它字符约 4 字符/token。

    只要一个量级正确的数字即可——用于决定"要不要裁历史"，不需要精确。
    """
    if not text:
        return 0
    text = str(text)
    cjk = sum(1 for ch in text if ord(ch) >= 0x2E80)
    other = len(text) - cjk
    return int(cjk + other * 0.25) + 1


def get_context_history(session_id):
    if session_id not in GLOBAL_CONTEXT_MEMORY:
        GLOBAL_CONTEXT_MEMORY[session_id] = []
    return GLOBAL_CONTEXT_MEMORY[session_id]

def clear_context_history(session_id=None):
    global GLOBAL_CONTEXT_MEMORY
    if session_id:
        GLOBAL_CONTEXT_MEMORY.pop(session_id, None)
    else:
        GLOBAL_CONTEXT_MEMORY.clear()

def _history_tokens(clean_history):
    total = 0
    for c in clean_history:
        for p in c.parts or []:
            if getattr(p, "text", None):
                total += estimate_tokens(p.text)
    return total

def sanitize_and_trim_history(history_list, max_tokens=HISTORY_TOKEN_BUDGET):
    clean_history = []
    for item in history_list:
        if not isinstance(item, types.Content):
            continue
        
        clean_parts = []
        if item.parts:
            for p in item.parts:
                if hasattr(p, 'text') and p.text and str(p.text).strip():
                    clean_parts.append(types.Part.from_text(text=str(p.text).strip()))
        
        if not clean_parts:
            if item.role == "model":
                clean_parts.append(types.Part.from_text(text="[Generated image successfully]"))
            else:
                clean_parts.append(types.Part.from_text(text="[Provided reference image]"))

        clean_history.append(types.Content(role=item.role, parts=clean_parts))

    def calc_bytes(cnts):
        total = 0
        for c in cnts:
            for p in c.parts:
                if p.text:
                    total += len(p.text.encode('utf-8'))
        return total

    # 先按 token 预算从最旧的一轮开始丢（一轮 = user + model 两条）
    while clean_history and _history_tokens(clean_history) > max_tokens:
        if len(clean_history) >= 2:
            clean_history = clean_history[2:]
        else:
            clean_history.pop(0)

    # 极端情况（单条就超字节上限）再按字节兜底
    while clean_history and calc_bytes(clean_history) > MAX_CONTEXT_BYTES:
        if len(clean_history) >= 2:
            clean_history = clean_history[2:]
        else:
            clean_history.pop(0)

    return clean_history


# ==========================================
# Google GenAI 官方 SDK 驱动节点 (Gemini API Node)
# ==========================================
class XiGeminiAPI(comfy_io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return comfy_io.Schema(
            node_id="XiGeminiAPI",
            display_name="Gemini API",
            category="XiNodes",
            is_output_node=True,
            description="google-genai 协议的 API 节点，可用于 chat 和 image，自定义 url、key、model、生图比例与分辨率，最多输入三张图，输出图像或文本。",
            inputs=[
                comfy_io.String.Input("base_url", default="https://generativelanguage.googleapis.com",
                                tooltip="API 基地址；留空使用 Google 官方端点。非 /v1、/v1beta 结尾时自动按 v1beta 处理。"),
                comfy_io.String.Input("api_key", default="", tooltip="API Key，留空则走默认凭据。"),
                comfy_io.String.Input("model", default="gemini-3.1-flash-image", tooltip="模型名称。"),
                comfy_io.Combo.Input("mode", options=["image", "chat", "auto"], default="image",
                               tooltip="image 强制出图，chat 只要文本，auto 由模型决定。"),
                comfy_io.String.Input("system_prompt", default="", multiline=True, tooltip="系统提示词。"),
                comfy_io.String.Input("user_prompt", default="", multiline=True, tooltip="用户提示词。"),
                comfy_io.Combo.Input("aspect_ratio",
                               options=["Auto", "1:1", "3:4", "4:3", "9:16", "16:9", "2:3", "3:2", "4:5", "5:4", "21:9"],
                               default="Auto", tooltip="Auto 时按首张输入图自动选取最接近的比例。"),
                comfy_io.Combo.Input("resolution", options=["Auto", "512", "1K", "2K", "4K"], default="1K",
                               tooltip="目标输出分辨率。2K/4K 使用原生高分辨率模式。"),
                comfy_io.Combo.Input("context_memory", options=["enable", "disable"], default="enable",
                               tooltip="enable 时按 model+url 维护会话上下文；按 token 预算自动裁剪旧轮次，超限时还会丢弃历史重试一次。"),
                comfy_io.Boolean.Input("clear_history", default=False, tooltip="勾选后本次调用前清空该会话的上下文。"),
                comfy_io.Combo.Input("multi_image_mode", options=["process_separately", "combine_in_one_prompt"],
                               default="process_separately", tooltip="多张输入图是分别请求，还是合并进同一个 prompt。"),
                comfy_io.Float.Input("temperature", default=1.0, min=0.0, max=2.0, step=0.01, tooltip="采样温度。"),
                comfy_io.Int.Input("seed", default=-1, min=-1, max=2147483647, tooltip="-1 表示随机。"),
                comfy_io.Int.Input("timeout", default=180, min=1, max=3600, step=1, tooltip="请求超时（秒）。"),
                comfy_io.Image.Input("image_1", optional=True, tooltip="参考图 1（批次会逐张展开）。"),
                comfy_io.Image.Input("image_2", optional=True, tooltip="参考图 2。"),
                comfy_io.Image.Input("image_3", optional=True, tooltip="参考图 3。"),
            ],
            outputs=[
                comfy_io.Image.Output(display_name="image"),
                comfy_io.String.Output(display_name="text"),
            ],
        )

    @classmethod
    def execute(cls, base_url, api_key, model, mode, system_prompt, user_prompt, aspect_ratio, resolution, context_memory, clear_history, multi_image_mode, temperature, seed, timeout, **kwargs):
        # 首次执行时才导入 google-genai：缺依赖只让这个节点报错，不影响整包加载
        _ensure_genai()

        # 1. 历史记忆控制
        session_id = f"{model.strip()}_{base_url.strip()}"
        if clear_history:
            clear_context_history(session_id)
            print(f"[XiNodes Gemini Memory] Context history cleared for session '{session_id}'.")

        # 2. 配置 client
        client_options = {}
        clean_base_url = base_url.strip().rstrip("/") if base_url else ""
        if clean_base_url:
            if not clean_base_url.endswith("/v1beta") and not clean_base_url.endswith("/v1"):
                http_options = types.HttpOptions(api_version="v1beta", base_url=clean_base_url)
            else:
                http_options = types.HttpOptions(base_url=clean_base_url)
            client_options["http_options"] = http_options

        if api_key and api_key.strip():
            client_options["api_key"] = api_key.strip()

        client = genai.Client(**client_options)
        model_name = model.strip() if model and model.strip() else "gemini-3.1-flash-image"

        # 3. 收集输入图片
        input_pil_images = []
        for i in range(1, 4):
            img_input = kwargs.get(f"image_{i}")
            if img_input is not None and isinstance(img_input, torch.Tensor):
                if len(img_input.shape) == 4:
                    num_batch = img_input.shape[0]
                    for b in range(num_batch):
                        pil_img = tensor_to_pil(img_input[b:b+1])
                        input_pil_images.append(pil_img)
                else:
                    pil_img = tensor_to_pil(img_input)
                    input_pil_images.append(pil_img)

        # 4. 单请求执行核心帮助函数
        def _call_single_generate(input_images_group, effective_aspect_ratio):
            current_user_parts = []
            for pil_img in input_images_group:
                current_user_parts.append(pil_to_part(pil_img))

            full_prompt_text = user_prompt.strip() if user_prompt else ""
            
            # 根据 mode 定向注入生图/Chat 指导说明
            if mode == "image":
                if input_images_group and full_prompt_text:
                    guidance = " [System Directive: You MUST generate and output a newly modified image based on the input image and instructions. Do not answer with text alone.]"
                    full_prompt_text = f"{full_prompt_text}{guidance}".strip()
                elif full_prompt_text:
                    guidance = " [System Directive: You MUST generate and output an image corresponding to the prompt. Do not answer with text alone.]"
                    full_prompt_text = f"{full_prompt_text}{guidance}".strip()
            elif mode == "chat":
                if full_prompt_text:
                    guidance = " [System Directive: Answer with text response only. Do not generate an image.]"
                    full_prompt_text = f"{full_prompt_text}{guidance}".strip()

            if full_prompt_text:
                current_user_parts.append(types.Part.from_text(text=full_prompt_text))

            contents = []
            history_contents = []
            if context_memory == "enable":
                # 按"这次请求还剩多少 token"来裁历史：prompt、system、图片先扣掉，
                # 剩下的才是历史可用预算（再与 HISTORY_TOKEN_BUDGET 取小）。
                prompt_tokens = estimate_tokens(full_prompt_text) + estimate_tokens(system_prompt)
                image_tokens = IMAGE_TOKEN_ESTIMATE * len(input_images_group)
                spare = MAX_INPUT_TOKENS - prompt_tokens - image_tokens - TOKEN_SAFETY_MARGIN
                if spare <= 0:
                    raise RuntimeError(
                        "[XiNodes Gemini SDK Error] 本次请求本身就超过模型的输入上限："
                        f"prompt/system 约 {prompt_tokens} token、参考图约 {image_tokens} token，"
                        f"上限 {MAX_INPUT_TOKENS}。请缩短提示词、减少参考图，或换上下文更大的模型。"
                    )
                history_budget = max(0, min(HISTORY_TOKEN_BUDGET, spare))
                raw_history = get_context_history(session_id)
                history_contents = sanitize_and_trim_history(raw_history, history_budget)
                dropped = len(raw_history) - len(history_contents)
                if dropped > 0:
                    print(
                        f"[XiNodes Gemini Memory] 历史超出预算（{history_budget} token），"
                        f"已丢弃最旧的 {dropped} 条记录。"
                    )
                contents.extend(history_contents)

            user_content_obj = types.Content(role="user", parts=current_user_parts)
            contents.append(user_content_obj)

            config_kwargs = {
                "temperature": float(temperature),
            }

            # 配置 response_modalities 强制模式控制
            if mode == "image":
                config_kwargs["response_modalities"] = ["IMAGE"]
            elif mode == "chat":
                config_kwargs["response_modalities"] = ["TEXT"]

            if system_prompt and system_prompt.strip():
                config_kwargs["system_instruction"] = system_prompt.strip()

            if seed != -1 and seed is not None:
                config_kwargs["seed"] = int(seed) % 2147483647

            image_config_kwargs = {}
            if effective_aspect_ratio and effective_aspect_ratio != "Auto":
                image_config_kwargs["aspect_ratio"] = effective_aspect_ratio
            if resolution != "Auto":
                image_config_kwargs["image_size"] = resolution

            if image_config_kwargs:
                config_kwargs["image_config"] = types.ImageConfig(**image_config_kwargs)

            config = types.GenerateContentConfig(**config_kwargs)

            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
            except Exception as e:
                err_msg = str(e)
                if "maximum number of tokens" in err_msg or "token count exceeds" in err_msg:
                    # 历史是按预算裁过的，走到这里说明估算仍偏大或服务端口径不同：
                    # 先丢掉全部历史重试一次，让当前这一轮至少能出结果。
                    if history_contents:
                        print(
                            f"[XiNodes Gemini SDK Warning] 输入超过 {MAX_INPUT_TOKENS} token，"
                            f"丢弃 {len(history_contents)} 条会话历史后重试一次..."
                        )
                        response = client.models.generate_content(
                            model=model_name,
                            contents=[user_content_obj],
                            config=config,
                        )
                    else:
                        raise RuntimeError(
                            f"[XiNodes Gemini SDK Error] 输入超过模型的 token 上限（{MAX_INPUT_TOKENS}），"
                            "且已经没有可裁的历史。请缩短 user_prompt / system_prompt、减少参考图，"
                            f"或把 context_memory 设为 disable。原始错误：{e}"
                        )
                elif ("response_modalities" in err_msg or "responseModalities" in err_msg) and "response_modalities" in config_kwargs:
                    print(f"[XiNodes Gemini SDK Warning] Gateway does not support response_modalities ({err_msg}). Retrying without it...")
                    config_kwargs.pop("response_modalities", None)
                    config_retry = types.GenerateContentConfig(**config_kwargs)
                    response = client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=config_retry,
                    )
                elif ("Image size" in err_msg or "not supported" in err_msg) and "image_config" in config_kwargs:
                    print(f"[XiNodes Gemini SDK Warning] Resolution limit error ({err_msg}). Retrying without image_size...")
                    image_config_kwargs.pop("image_size", None)
                    if image_config_kwargs:
                        config_kwargs["image_config"] = types.ImageConfig(**image_config_kwargs)
                    else:
                        config_kwargs.pop("image_config", None)
                    config_retry = types.GenerateContentConfig(**config_kwargs)
                    response = client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=config_retry,
                    )
                else:
                    raise RuntimeError(f"[XiNodes Gemini SDK Error] Request failed: {e}")

            sub_parsed_imgs = []
            sub_raw_texts = []
            response_model_parts = []

            if response and response.candidates:
                for candidate in response.candidates:
                    if candidate.content and candidate.content.parts:
                        for part in candidate.content.parts:
                            response_model_parts.append(part)
                            if part.inline_data and part.inline_data.data:
                                try:
                                    img_bytes = part.inline_data.data
                                    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                                    sub_parsed_imgs.append(img)
                                except Exception as ex:
                                    print(f"[XiNodes Gemini SDK] Error loading inline_data: {ex}")
                            elif part.text:
                                sub_raw_texts.append(part.text)

            # 更新会话历史记忆
            if context_memory == "enable":
                history = get_context_history(session_id)
                txt_user_parts = [p for p in current_user_parts if hasattr(p, 'text') and p.text]
                if not txt_user_parts:
                    txt_user_parts = [types.Part.from_text(text="[Provided reference image]")]
                history.append(types.Content(role="user", parts=txt_user_parts))

                txt_model_parts = [p for p in response_model_parts if hasattr(p, 'text') and p.text]
                if not txt_model_parts:
                    txt_model_parts = [types.Part.from_text(text="[Generated image successfully]")]
                history.append(types.Content(role="model", parts=txt_model_parts))

                GLOBAL_CONTEXT_MEMORY[session_id] = sanitize_and_trim_history(history)
                print(f"[XiNodes Gemini Memory] Updated session '{session_id}' history (Lightweight text-only messages: {len(GLOBAL_CONTEXT_MEMORY[session_id])}).")

            return sub_parsed_imgs, sub_raw_texts

        # 5. 执行模式分支
        all_output_imgs = []
        all_output_texts = []

        if multi_image_mode == "process_separately" and len(input_pil_images) > 1:
            print(f"[XiNodes Gemini SDK] Multi-image mode: 'process_separately'. Loop processing {len(input_pil_images)} images independently...")
            for idx, single_pil in enumerate(input_pil_images):
                eff_ar = aspect_ratio
                if eff_ar == "Auto":
                    eff_ar = detect_closest_aspect_ratio(single_pil)

                imgs_res, txts_res = _call_single_generate([single_pil], eff_ar)
                all_output_imgs.extend(imgs_res)
                all_output_texts.extend(txts_res)
        else:
            eff_ar = aspect_ratio
            if eff_ar == "Auto" and len(input_pil_images) > 0:
                eff_ar = detect_closest_aspect_ratio(input_pil_images[0])

            imgs_res, txts_res = _call_single_generate(input_pil_images, eff_ar)
            all_output_imgs.extend(imgs_res)
            all_output_texts.extend(txts_res)

        # 6. 输出解析与纯粹 None 导出
        if all_output_imgs:
            tensors = []
            target_size = all_output_imgs[0].size
            for img in all_output_imgs:
                if img.size != target_size:
                    img = img.resize(target_size, Image.Resampling.BILINEAR)
                np_img = np.array(img).astype(np.float32) / 255.0
                tensors.append(torch.from_numpy(np_img))
            
            out_image_tensor = torch.stack(tensors, dim=0)
            out_text = None
        else:
            out_image_tensor = None
            raw_text_str = "\n".join(all_output_texts) if all_output_texts else ""
            out_text = clean_text_media_references(raw_text_str)

        return comfy_io.NodeOutput(out_image_tensor, out_text, ui={"text": [out_text if out_text else ""]})

NODES = [XiGeminiAPI]
