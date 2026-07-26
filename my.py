#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# my.py — AI-генератор (МАКСИМАЛЬНОЕ КАЧЕСТВО ЛИЦА + 18+)

import os
import sys
import logging
import asyncio
import time
import random
import hashlib
import io
from pathlib import Path
from typing import Optional
from PIL import Image, ImageDraw, ImageFont

import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup, InputFile
from telegram.ext import (
    Application, CommandHandler, MessageHandler, CallbackQueryHandler,
    ContextTypes, filters
)
from telegram.constants import ParseMode

# ============================================================
# 0. АВТОМАТИЧЕСКОЕ ОПРЕДЕЛЕНИЕ GPU/CPU
# ============================================================
def get_device():
    if torch.cuda.is_available():
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        print(f"✅ GPU найден: {gpu_name}")
    else:
        device = "cpu"
        print("⚠️ GPU не найден, работаем на CPU (будет медленно)")
    return device

DEVICE = get_device()

if DEVICE == "cuda":
    try:
        torch.cuda.set_device(0)
    except:
        pass

# ============================================================
# 1. КОНФИГУРАЦИЯ
# ============================================================
TOKEN = "8923503895:AAH9v1SyQiLZ9M6OUWRunsS-wiJjij5g3-8"

MODEL_DIR = r"C:\python project\model"

if DEVICE == "cuda":
    CONFIG = {
        "device": "cuda",
        "dtype": torch.float16,
        "steps": 32,                    # больше шагов для лица и деталей
        "guidance_scale": 8.0,          # выше CFG для чёткости
        "width": 576,                   # выше разрешение для деталей лица
        "height": 832,                  # выше разрешение
        "model_path": MODEL_DIR,
    }
else:  # CPU
    CONFIG = {
        "device": "cpu",
        "dtype": torch.float32,
        "steps": 25,
        "guidance_scale": 7.5,
        "width": 448,
        "height": 640,
        "model_path": MODEL_DIR,
    }

IMAGE_CACHE_DIR = "./tg_cache"
os.makedirs(IMAGE_CACHE_DIR, exist_ok=True)

logging.basicConfig(
    format='[BOT] %(asctime)s - %(levelname)s - %(message)s',
    level=logging.INFO,
    handlers=[
        logging.FileHandler("bot.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ============================================================
# 2. ПРОМПТЫ (СПЕЦИАЛЬНЫЕ ТЕГИ ДЛЯ ЛИЦА И 18+)
# ============================================================
# УСИЛЕННЫЙ НЕГАТИВ ДЛЯ ЛИЦА И ИНТИМНЫХ ДЕТАЛЕЙ
NEGATIVE = (
    "lowres, bad anatomy, bad hands, extra fingers, missing fingers, "
    "cropped, worst quality, low quality, normal quality, jpeg artifacts, "
    "signature, watermark, username, blurry, ugly, deformed, mutated, gross, "
    "text, error, censored, bad proportions, disfigured, malformed, cloned face, "
    "fat, extra limbs, monochrome, black and white, 3d, realistic, photorealistic, "
    "poorly drawn, bad art, amateur, lowres, bad composition, bad lighting, "
    "oversaturated, undersaturated, overexposed, underexposed, bad perspective, "
    "distorted, contorted, misshapen, ugly face, bad eyes, bad nose, bad mouth, "
    "missing limbs, extra arms, extra legs, extra fingers, mutated hands, "
    "bad anatomy, anatomical nonsense, out of frame, cropped badly, "
    # СПЕЦИАЛЬНО ДЛЯ 18+:
    "bad genitalia, missing genitalia, blurry genitalia, deformed genitalia, "
    "bad pussy, bad dick, bad vagina, bad penis, weird pussy, weird dick, "
    "bad nipples, deformed nipples, blurry nipples, bad breasts, deformed breasts, "
    "gross, disgusting, unclean, dirty, bad skin texture, bad fur texture, "
    "asymmetrical, lopsided, uneven, disproportionate"
)

# ТЕГИ ДЛЯ ЛИЦА (ВЫСОКОЕ КАЧЕСТВО)
FACE_TAGS = (
    "detailed face, perfect face, sharp focus on face, "
    "detailed eyes, beautiful eyes, sparkling eyes, "
    "detailed nose, detailed lips, perfect lips, "
    "symmetrical face, glowing skin, flawless skin, "
    "highly detailed facial features, beautiful expression"
)

# ТЕГИ ДЛЯ 18+ ДЕТАЛЕЙ (МАКСИМАЛЬНОЕ КАЧЕСТВО)
NSFW_TAGS = (
    "explicit, highly detailed genitalia, perfect genitalia, "
    "detailed pussy, detailed dick, detailed vagina, detailed penis, "
    "perfect anatomy, realistic anatomy, "
    "detailed nipples, perfect nipples, detailed breasts, perfect breasts, "
    "detailed skin texture, detailed fur texture, "
    "wet skin, shiny skin, glistening body, "
    "intimate details, close-up intimate, "
    "perfect body proportions, flawless body, "
    "detailed pubic hair, trimmed pubic hair, "
    "spread legs, spread pussy, exposed pussy, exposed dick, "
    "masturbation, fingering, penetration, cum, creampie, "
    "ahegao, orgasm face, ecstasy, pleasure, "
    "lewd, perverted, taboo, explicit content, "
    "18+, nsfw, adult, xxx, porn, hentai, ecchi, erotica"
)

# АВТО-ТЕГИ КАЧЕСТВА (ОБЩИЕ)
AUTO_TAGS = (
    "masterpiece, best quality, 8k, highly detailed, sharp focus, "
    "intricate, detailed, professional, award-winning, "
    "ultra highres, ultra detailed, amazing quality, "
    "photorealistic, hyperrealistic, cinematic lighting, "
    "professional photography, studio lighting"
)

# ============================================================
# 3. ГЕНЕРАТОР (С УЛУЧШЕННЫМИ ПРОМПТАМИ)
# ============================================================
class ImageGenerator:
    def __init__(self, config=CONFIG):
        self.config = config
        self.device = config["device"]
        self.dtype = config["dtype"]
        self.model_path = config.get("model_path")
        self.pipe = None
        self.is_loaded = False
        self.use_dummy = False
        self.load_model()

    def load_model(self):
        logger.info(f"🚀 Загрузка модели из: {self.model_path}")
        if not os.path.exists(self.model_path):
            logger.error(f"❌ ПАПКА НЕ НАЙДЕНА")
            self.use_dummy = True
            return
        
        model_files = []
        lora_files = []
        for f in os.listdir(self.model_path):
            if f.endswith(".safetensors"):
                if "lora" in f.lower():
                    lora_files.append(os.path.join(self.model_path, f))
                else:
                    model_files.append(os.path.join(self.model_path, f))
        
        if lora_files and not model_files:
            logger.error("❌ ЕСТЬ LORA, НО НЕТ БАЗОВОЙ МОДЕЛИ")
            self.use_dummy = True
            return
        
        if not model_files:
            logger.error("❌ НЕТ ФАЙЛА МОДЕЛИ")
            self.use_dummy = True
            return
        
        model_file = model_files[0]
        logger.info(f"📂 Модель: {os.path.basename(model_file)}")
        
        try:
            self.pipe = StableDiffusionPipeline.from_single_file(
                model_file,
                torch_dtype=self.dtype,
                safety_checker=None,
                requires_safety_checker=False,
                low_cpu_mem_usage=True,
            )
            
            self.pipe = self.pipe.to(self.device)
            
            if lora_files:
                lora_file = lora_files[0]
                logger.info(f"🔧 LoRA: {os.path.basename(lora_file)}")
                self.pipe.load_lora_weights(lora_file)
                self.pipe.fuse_lora(lora_scale=0.9)  # максимальный вес для деталей
                logger.info("✅ LoRA ЗАГРУЖЕНА")
            
            self._configure_pipe()
            self.is_loaded = True
            self.use_dummy = False
            
            logger.info(f"✅ МОДЕЛЬ ЗАГРУЖЕНА на {self.device}")
            
        except Exception as e:
            logger.error(f"❌ Ошибка: {e}")
            self.use_dummy = True

    def _configure_pipe(self):
        if self.pipe is None:
            return
        
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipe.scheduler.config,
            algorithm_type="sde-dpmsolver++",
        )
        
        if self.device == "cuda":
            try:
                self.pipe.enable_xformers_memory_efficient_attention()
                logger.info("✅ XFORMERS ВКЛЮЧЕН")
            except:
                pass
            self.pipe.enable_vae_slicing()
            self.pipe.enable_attention_slicing()
            logger.info("✅ GPU ОПТИМИЗАЦИЯ")
        else:
            try:
                self.pipe.enable_attention_slicing("max")
            except:
                pass
            logger.info("⚠️ CPU режим, оптимизации включены")

    def generate(self, prompt, negative_prompt=NEGATIVE,
                 steps=None, guidance=None, width=None, height=None, seed=None,
                 is_nsfw=False):
        
        if steps is None:
            steps = self.config["steps"]
        if guidance is None:
            guidance = self.config["guidance_scale"]
        if width is None:
            width = self.config["width"]
        if height is None:
            height = self.config["height"]
        
        # Ограничения
        if self.device == "cpu":
            steps = min(steps, 35)
            width = min(width, 576)
            height = min(height, 832)
        else:
            steps = min(steps, 40)
            width = min(width, 768)
            height = min(height, 1024)
        
        # Если промпт пустой
        if not prompt or len(prompt) < 2:
            prompt = "1girl, beautiful, detailed"
        
        # АВТО-ДОБАВЛЕНИЕ ТЕГОВ
        enhanced_prompt = f"{prompt}, {AUTO_TAGS}, {FACE_TAGS}"
        
        # Если промпт содержит NSFW-ключевые слова или пользователь хочет 18+
        nsfw_keywords = ["naked", "nude", "sex", "porn", "hentai", "ecchi", "erotic", 
                        "18+", "nsfw", "xxx", "explicit", "pussy", "dick", "vagina", 
                        "penis", "breasts", "nipples", "ahegao", "orgasm", "cum", 
                        "creampie", "lewd", "perverted", "taboo", "masturbation",
                        "fingering", "penetration", "spread", "exposed"]
        
        is_nsfw = is_nsfw or any(kw in prompt.lower() for kw in nsfw_keywords)
        
        if is_nsfw:
            enhanced_prompt = f"{enhanced_prompt}, {NSFW_TAGS}"
            logger.info("🔞 NSFW-режим активен (добавлены 18+ теги)")
        
        if self.pipe is None or not self.is_loaded:
            return self._generate_dummy(enhanced_prompt, steps, width, height)
        
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        else:
            generator = None
            
        try:
            logger.info(f"🚀 Генерация... (шагов: {steps}, {width}x{height}, CFG: {guidance}, NSFW: {is_nsfw})")
            logger.info(f"📝 Промпт: {enhanced_prompt[:150]}...")
            start = time.time()
            result = self.pipe(
                prompt=enhanced_prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=steps,
                guidance_scale=guidance,
                width=width,
                height=height,
                generator=generator,
            ).images[0]
            
            elapsed = time.time() - start
            logger.info(f"✅ Готово за {elapsed:.1f} сек")
            return result
            
        except Exception as e:
            logger.error(f"❌ Ошибка: {e}")
            return self._generate_dummy(enhanced_prompt, steps, width, height)

    def _generate_dummy(self, prompt, steps, width, height):
        img = Image.new('RGB', (width, height), color=(random.randint(50,255), random.randint(50,255), random.randint(50,255)))
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("arial.ttf", 20)
        except:
            font = ImageFont.load_default()
        draw.rectangle([0, 0, width-1, height-1], outline=(255,0,0), width=3)
        draw.text((10, 10), "⚠️ ЗАГЛУШКА", fill=(255,0,0), font=font)
        draw.text((10, 40), "Модель не загружена", fill=(255,255,255), font=font)
        draw.text((10, 70), f"Шагов: {steps}", fill=(255,255,0), font=font)
        return img

# ============================================================
# 4. АНИМАЦИЯ
# ============================================================
def create_animation(img1: Image.Image, img2: Image.Image, frames: int = 12, duration: int = 80) -> io.BytesIO:
    if img1.size != img2.size:
        img2 = img2.resize(img1.size, Image.Resampling.LANCZOS)
    
    frames_list = []
    for i in range(frames):
        alpha = i / (frames - 1) if frames > 1 else 1.0
        blended = Image.blend(img1, img2, alpha)
        frames_list.append(blended)
    
    output = io.BytesIO()
    frames_list[0].save(
        output,
        format='GIF',
        save_all=True,
        append_images=frames_list[1:],
        duration=duration,
        loop=0,
        optimize=True,
        disposal=2,
    )
    output.seek(0)
    return output

# ============================================================
# 5. БОТ
# ============================================================
user_data = {}

def get_user(user_id: int) -> dict:
    if user_id not in user_data:
        user_data[user_id] = {
            'settings': {
                'steps': CONFIG['steps'],
                'guidance': CONFIG['guidance_scale'],
                'width': CONFIG['width'],
                'height': CONFIG['height']
            },
            'history': [], 'total': 0, 'last_prompt': '', 'last_image': None,
            'last_seed': 0, 'last_task_id': None, 'last_nsfw': False,
        }
    return user_data[user_id]

class GeneratorQueue:
    def __init__(self):
        self.queue = asyncio.Queue(maxsize=10)
        self.is_processing = False
        self.generator = ImageGenerator()
        self.results = {}

    async def add_task(self, user_id: int, params: dict) -> str:
        task_id = hashlib.md5(f"{user_id}_{time.time()}_{random.random()}".encode()).hexdigest()[:10]
        await self.queue.put((user_id, task_id, params))
        if not self.is_processing:
            asyncio.create_task(self.process_queue())
        return task_id

    async def process_queue(self):
        if self.is_processing:
            return
        self.is_processing = True
        try:
            while not self.queue.empty():
                user_id, task_id, params = await self.queue.get()
                try:
                    img = await asyncio.to_thread(
                        self.generator.generate,
                        prompt=params.get('prompt'),
                        negative_prompt=params.get('negative_prompt', NEGATIVE),
                        steps=params.get('steps'),
                        guidance=params.get('guidance'),
                        width=params.get('width'),
                        height=params.get('height'),
                        seed=params.get('seed', random.randint(0, 2**32)),
                        is_nsfw=params.get('is_nsfw', False),
                    )
                    self.results[task_id] = {
                        'image': img,
                        'seed': params.get('seed', 0),
                        'prompt': params.get('prompt', ''),
                        'is_nsfw': params.get('is_nsfw', False),
                        'status': 'done'
                    }
                except Exception as e:
                    logger.error(f"Ошибка: {e}")
                    self.results[task_id] = {'image': None, 'status': 'error', 'error': str(e)}
                finally:
                    self.queue.task_done()
        finally:
            self.is_processing = False

    def get_result(self, task_id: str) -> Optional[dict]:
        return self.results.pop(task_id, None)

generator_queue = GeneratorQueue()

# ============================================================
# 6. КЛАВИАТУРА
# ============================================================
def main_keyboard():
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("🎲 Рандомный seed", callback_data="random_seed")],
        [InlineKeyboardButton("🔞 NSFW-режим (вкл)", callback_data="nsfw_on")],
        [InlineKeyboardButton("📊 Статистика", callback_data="stats")],
        [InlineKeyboardButton("📖 Помощь", callback_data="help")],
    ])

def result_keyboard(task_id: str):
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("✨ Перегенерировать", callback_data=f"revive_{task_id}"),
         InlineKeyboardButton("🎬 Анимировать", callback_data="animate")],
        [InlineKeyboardButton("🏠 Главное меню", callback_data="main_menu")],
    ])

# ============================================================
# 7. ОБРАБОТЧИКИ
# ============================================================
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    get_user(user.id)
    status = "✅ Готово" if generator_queue.generator.is_loaded else "⚠️ Заглушка"
    device_info = "GPU (ускорено)" if DEVICE == "cuda" else "CPU (медленно)"
    await update.message.reply_text(
        f"👋 Привет, {user.first_name}!\n\n"
        "🎨 **AI-генератор изображений**\n"
        f"Модель: {status}\n"
        f"Режим: {device_info}\n"
        f"Шагов: {CONFIG['steps']}\n"
        f"Размер: {CONFIG['width']}x{CONFIG['height']}\n"
        f"CFG: {CONFIG['guidance_scale']}\n\n"
        "🔹 **Напиши любой промпт** → сгенерирую изображение\n"
        "🔹 **🔞 NSFW-режим** → добавит 18+ теги\n"
        "🔹 **🎲 Рандомный seed** → новый случайный seed\n"
        "🔹 **/status** → состояние бота",
        parse_mode=ParseMode.MARKDOWN,
        reply_markup=main_keyboard()
    )

async def generate_and_send(update, context, prompt=None, is_callback=False, seed=None, is_nsfw=False):
    user_id = update.effective_user.id
    user = get_user(user_id)
    settings = user['settings']

    if seed is None:
        seed = random.randint(0, 2**32)
    
    if prompt is None:
        prompt = user.get('last_prompt', "1girl, beautiful, detailed")
    
    user['history'].append(prompt)
    if len(user['history']) > 50:
        user['history'] = user['history'][-50:]
    user['last_prompt'] = prompt
    user['last_seed'] = seed
    user['last_nsfw'] = is_nsfw

    params = {
        'prompt': prompt,
        'negative_prompt': NEGATIVE,
        'steps': settings['steps'],
        'guidance': settings['guidance'],
        'width': settings['width'],
        'height': settings['height'],
        'seed': seed,
        'is_nsfw': is_nsfw,
    }

    task_id = await generator_queue.add_task(user_id, params)
    user['last_task_id'] = task_id
    
    nsfw_text = "🔞 NSFW" if is_nsfw else "🟢 SFW"
    msg = f"🔄 Генерация...\nШагов: {settings['steps']}\nSeed: `{seed}`\nРежим: {nsfw_text}\nРазмер: {settings['width']}x{settings['height']}"
    if prompt and len(prompt) > 1:
        msg += f"\n📝 Промпт: `{prompt[:80]}`"
    
    if is_callback:
        await update.callback_query.message.reply_text(msg, parse_mode=ParseMode.MARKDOWN)
    else:
        await update.message.reply_text(msg, parse_mode=ParseMode.MARKDOWN)

    waited = 0
    while waited < 600:
        result = generator_queue.get_result(task_id)
        if result is not None and result.get('status') == 'done':
            img = result.get('image')
            seed_used = result.get('seed', seed)
            prompt_used = result.get('prompt', prompt)
            nsfw_used = result.get('is_nsfw', is_nsfw)
            
            if img is not None:
                temp_path = Path(IMAGE_CACHE_DIR) / f"{task_id}.png"
                img.save(temp_path, "PNG")
                user['last_image'] = img
                
                try:
                    with open(temp_path, 'rb') as f:
                        nsfw_text2 = "🔞 NSFW" if nsfw_used else "🟢 SFW"
                        caption = (
                            f"🎨 **AI-генерация**\n"
                            f"Seed: `{seed_used}`\n"
                            f"Шагов: {settings['steps']}\n"
                            f"Режим: {nsfw_text2}\n"
                            f"Размер: {settings['width']}x{settings['height']}"
                        )
                        if prompt_used and len(prompt_used) > 1:
                            caption += f"\n📝 Промпт: `{prompt_used[:80]}`"
                        
                        await update.effective_message.reply_photo(
                            photo=InputFile(f, filename=f"image_{task_id}.png"),
                            caption=caption,
                            parse_mode=ParseMode.MARKDOWN,
                            reply_markup=result_keyboard(task_id)
                        )
                    user['total'] += 1
                except Exception as e:
                    logger.error(f"Ошибка: {e}")
                finally:
                    temp_path.unlink(missing_ok=True)
                return
        elif result is not None and result.get('status') == 'error':
            await update.effective_message.reply_text(f"❌ Ошибка: {result.get('error', 'Неизвестная ошибка')}")
            return
        await asyncio.sleep(2)
        waited += 2

    await update.effective_message.reply_text("⏰ Время истекло")

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not update.message or not update.message.text:
        return
    text = update.message.text.strip()
    if text.startswith('/'):
        return
    # Автоопределение NSFW по ключевым словам
    nsfw_keywords = ["naked", "nude", "sex", "porn", "hentai", "ecchi", "erotic", 
                    "18+", "nsfw", "xxx", "explicit", "pussy", "dick", "vagina", 
                    "penis", "breasts", "nipples", "ahegao", "orgasm", "cum", 
                    "creampie", "lewd", "perverted", "taboo", "masturbation"]
    is_nsfw = any(kw in text.lower() for kw in nsfw_keywords)
    await generate_and_send(update, context, prompt=text, is_callback=False, is_nsfw=is_nsfw)

async def status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    gen = generator_queue.generator
    device = gen.device if gen else "None"
    loaded = gen.is_loaded if gen else False
    await update.message.reply_text(
        f"🔧 **Статус бота:**\n"
        f"Устройство: {device}\n"
        f"Модель загружена: {loaded}\n"
        f"CUDA доступна: {torch.cuda.is_available()}\n"
        f"Шагов: {CONFIG['steps']}\n"
        f"Размер: {CONFIG['width']}x{CONFIG['height']}\n"
        f"CFG: {CONFIG['guidance_scale']}\n"
        f"NSFW-теги: встроены (авто-определение)"
    )

async def button_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    data = query.data
    user_id = query.from_user.id
    user = get_user(user_id)

    try:
        if data == "main_menu":
            await query.edit_message_text("🏠 Главное меню", reply_markup=main_keyboard())
        
        elif data == "random_seed":
            new_seed = random.randint(0, 2**32)
            prompt = user.get('last_prompt', "1girl, beautiful, detailed")
            is_nsfw = user.get('last_nsfw', False)
            await query.edit_message_text(f"🎲 Новый seed: `{new_seed}`\nНачинаю...", parse_mode=ParseMode.MARKDOWN)
            await generate_and_send(update, context, prompt=prompt, is_callback=True, seed=new_seed, is_nsfw=is_nsfw)
        
        elif data == "nsfw_on":
            prompt = user.get('last_prompt', "1girl, beautiful, detailed")
            await query.edit_message_text("🔞 NSFW-режим ВКЛЮЧЁН\nНачинаю генерацию с 18+ тегами...")
            await generate_and_send(update, context, prompt=prompt, is_callback=True, is_nsfw=True)
        
        elif data == "stats":
            text = f"📊 Всего генераций: {user['total']}\n\nПоследние промпты:\n" + "\n".join([f"• {p[:50]}" for p in user['history'][-5:]])
            await query.edit_message_text(text, reply_markup=main_keyboard())
        
        elif data == "help":
            await query.edit_message_text(
                "🎨 **AI-генератор изображений**\n\n"
                "🔹 **Напиши любой промпт** → генерация\n"
                "🔹 **🔞 NSFW** → добавит 18+ теги\n"
                "🔹 **🎲 Рандомный seed** → новый случайный seed\n"
                "🔹 **✨ Перегенерировать** → тот же промпт, новый seed\n"
                "🔹 **🎬 Анимировать** → GIF из двух версий\n"
                "🔹 **/status** → состояние бота\n\n"
                f"⚙️ Текущие настройки:\n"
                f"Шагов: {CONFIG['steps']}\n"
                f"Размер: {CONFIG['width']}x{CONFIG['height']}\n"
                f"CFG: {CONFIG['guidance_scale']}",
                reply_markup=main_keyboard()
            )
        
        elif data.startswith("revive_"):
            task_id = data.replace("revive_", "")
            prompt = user.get('last_prompt', "1girl, beautiful, detailed")
            is_nsfw = user.get('last_nsfw', False)
            new_seed = random.randint(0, 2**32)
            await query.edit_message_text("✨ Перегенерирую...")
            await generate_and_send(update, context, prompt=prompt, is_callback=True, seed=new_seed, is_nsfw=is_nsfw)
        
        elif data == "animate":
            if user.get('last_image') is None:
                await query.edit_message_text("❌ Нет изображения для анимации. Сначала сгенерируйте что-нибудь.")
                return
            
            prompt = user.get('last_prompt', "1girl, beautiful, detailed")
            is_nsfw = user.get('last_nsfw', False)
            old_seed = user.get('last_seed', 0)
            new_seed = random.randint(0, 2**32)
            
            await query.edit_message_text("🎬 Генерирую второй кадр для анимации...")
            
            settings = user['settings']
            params = {
                'prompt': prompt,
                'negative_prompt': NEGATIVE,
                'steps': settings['steps'],
                'guidance': settings['guidance'],
                'width': settings['width'],
                'height': settings['height'],
                'seed': new_seed,
                'is_nsfw': is_nsfw,
            }
            
            anim_task_id = await generator_queue.add_task(user_id, params)
            
            waited = 0
            while waited < 600:
                result = generator_queue.get_result(anim_task_id)
                if result is not None and result.get('status') == 'done':
                    img2 = result.get('image')
                    if img2 is not None:
                        img1 = user['last_image']
                        await query.edit_message_text("🎬 Создаю анимацию...")
                        
                        gif_data = await asyncio.to_thread(create_animation, img1, img2, frames=12, duration=80)
                        
                        await update.effective_message.reply_animation(
                            animation=InputFile(gif_data, filename=f"animate_{anim_task_id}.gif"),
                            caption=f"🎬 **Анимация**\nSeed1: `{old_seed}` → Seed2: `{new_seed}`",
                            parse_mode=ParseMode.MARKDOWN,
                            reply_markup=main_keyboard()
                        )
                        return
                elif result is not None and result.get('status') == 'error':
                    await update.effective_message.reply_text(f"❌ Ошибка анимации: {result.get('error', 'Неизвестная ошибка')}")
                    return
                await asyncio.sleep(2)
                waited += 2
            
            await update.effective_message.reply_text("⏰ Ошибка анимации")

    except Exception as e:
        logger.warning(f"Ошибка: {e}")

# ============================================================
# 8. ЗАПУСК
# ============================================================
def main():
    logger.info("🚀 Запуск AI-генератора (МАКСИМАЛЬНОЕ КАЧЕСТВО ЛИЦА + 18+)...")
    app = Application.builder().token(TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("status", status))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    app.add_handler(CallbackQueryHandler(button_callback))
    logger.info("✅ Бот запущен")
    app.run_polling(allowed_updates=Update.ALL_TYPES)

if __name__ == "__main__":
    main()