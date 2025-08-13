import os
import re
import requests
import json
import time
from pathlib import Path
from urllib.parse import quote
import shutil  # إضافة مكتبة shutil لنقل الملفات

# إضافة المكتبات للترجمة الأوفلاين
try:
    from transformers import pipeline, MarianMTModel, MarianTokenizer
    OFFLINE_AVAILABLE = True
    print("✅ Offline translation libraries loaded successfully")
except ImportError:
    OFFLINE_AVAILABLE = False
    print("❌ Offline translation libraries not available")

class VTTTranslator:
    def __init__(self):
        self.base_url = "https://api.mymemory.translated.net/get"
        self.offline_translator = None
        self.language_names = {
            'ar': 'Arabic',
            'en': 'English', 
            'fr': 'French',
            'es': 'Spanish',
            'de': 'German',
            'it': 'Italian',
            'pt': 'Portuguese',
            'ru': 'Russian',
            'ja': 'Japanese',
            'ko': 'Korean',
            'zh': 'Chinese'
        }
        self.fallback_count = 0  # عداد للتراجع للـ API
        self.translation_errors = []  # قائمة الأخطاء
        
    def initialize_offline_translator(self, src_lang='en', dest_lang='ar'):
        """Initialize offline translation model with improved error handling"""
        if not OFFLINE_AVAILABLE:
            print("❌ Offline translation not available. Please install required libraries:")
            print("pip install transformers torch sentencepiece protobuf")
            return False
        
        print(f"🔄 Loading offline translation model for {src_lang} → {dest_lang}...")
        print(f"🎯 Target: {self.language_names.get(dest_lang, dest_lang)}")
        
        # نماذج محسنة للعربية مع ترتيب أفضل
        if dest_lang == 'ar':
            models_to_try = [
                {
                    "name": "Helsinki-NLP/opus-mt-tc-big-en-ar", 
                    "type": "translation",
                    "description": "OPUS Big English-Arabic (Best Quality)",
                    "priority": 1
                },
                {
                    "name": "Helsinki-NLP/opus-mt-en-ar",
                    "type": "translation",
                    "description": "OPUS English-Arabic (Standard)",
                    "priority": 2
                },
                {
                    "name": "facebook/nllb-200-distilled-600M",
                    "type": "translation",
                    "description": "NLLB-200 (High Quality Multilingual)",
                    "priority": 3
                }
            ]
        else:
            models_to_try = [
                {
                    "name": f"Helsinki-NLP/opus-mt-{src_lang}-{dest_lang}",
                    "type": "translation",
                    "description": f"OPUS {src_lang}-{dest_lang}",
                    "priority": 1
                },
                {
                    "name": "facebook/nllb-200-distilled-600M",
                    "type": "translation",
                    "description": "NLLB-200 (Multilingual)",
                    "priority": 2
                }
            ]
        
        # ترتيب النماذج حسب الأولوية
        models_to_try.sort(key=lambda x: x["priority"])
        
        for model_info in models_to_try:
            try:
                model_name = model_info["name"]
                description = model_info["description"]
                
                print(f"🔄 Trying: {description}")
                print(f"📥 Loading: {model_name}")
                
                # تحسين إعدادات التحميل
                if "nllb" in model_name.lower():
                    self.offline_translator = pipeline(
                        "translation",
                        model=model_name,
                        device=-1,
                        max_length=512,
                        src_lang=src_lang,
                        tgt_lang=dest_lang
                    )
                    self.translator_type = "nllb"
                else:
                    self.offline_translator = pipeline(
                        "translation",
                        model=model_name,
                        device=-1,
                        max_length=512,
                        clean_up_tokenization_spaces=True
                    )
                    self.translator_type = "opus"
                
                # اختبار النموذج مع تحسينات
                test_success = self.test_model_output_improved(src_lang, dest_lang)
                if test_success:
                    print(f"✅ {description} loaded and validated successfully!")
                    return True
                else:
                    print(f"❌ {description}: Failed validation test")
                    self.offline_translator = None
                    continue
                
            except Exception as e:
                error_msg = str(e).lower()
                if "sentencepiece" in error_msg:
                    print(f"❌ {description}: Missing sentencepiece library")
                    print("   Install with: pip install sentencepiece")
                elif "protobuf" in error_msg:
                    print(f"❌ {description}: Missing protobuf library")
                    print("   Install with: pip install protobuf")
                elif "does not exist" in error_msg or "not found" in error_msg:
                    print(f"❌ {description}: Model not available")
                else:
                    print(f"❌ {description}: {str(e)[:100]}...")
                continue
        
        print("❌ All offline models failed. Will use online API as fallback.")
        return False
    
    def test_model_output_improved(self, src_lang, dest_lang):
        """Improved model testing with multiple test cases"""
        try:
            test_cases = {
                'en': [
                    "Hello world",
                    "This is a test sentence.",
                    "How are you today?"
                ]
            }
            
            test_inputs = test_cases.get(src_lang, ["Hello world"])
            successful_tests = 0
            
            for test_input in test_inputs:
                try:
                    if hasattr(self, 'translator_type') and self.translator_type == "nllb":
                        result = self.offline_translator(test_input, src_lang=src_lang, tgt_lang=dest_lang)
                    else:
                        result = self.offline_translator(test_input, max_length=100)
                    
                    if isinstance(result, list) and len(result) > 0:
                        output_text = ""
                        if 'translation_text' in result[0]:
                            output_text = result[0]['translation_text']
                        elif 'generated_text' in result[0]:
                            output_text = result[0]['generated_text']
                        
                        print(f"🧪 Test: '{test_input}' → '{output_text}'")
                        
                        # فحص جودة الترجمة
                        if dest_lang == 'ar':
                            arabic_chars = re.findall(r'[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]', output_text)
                            if len(arabic_chars) > 2:  # على الأقل 3 أحرف عربية
                                successful_tests += 1
                        else:
                            if output_text.lower() != test_input.lower() and len(output_text) > 2:
                                successful_tests += 1
                
                except Exception as e:
                    print(f"❌ Test failed for '{test_input}': {str(e)[:50]}")
                    continue
            
            success_rate = successful_tests / len(test_inputs)
            print(f"📊 Test success rate: {successful_tests}/{len(test_inputs)} ({success_rate*100:.1f}%)")
            
            return success_rate >= 0.6  # نجاح 60% على الأقل
            
        except Exception as e:
            print(f"❌ Testing failed: {str(e)}")
            return False
    
    def translate_text_offline_improved(self, text, src_lang='en', dest_lang='ar'):
        """Improved offline translation with better error handling"""
        try:
            if not self.offline_translator:
                print("❌ Offline translator not initialized")
                self.fallback_count += 1
                return self.translate_text_mymemory(text, src_lang, dest_lang)
                
            clean_text, has_tags = self.extract_text_from_tags(text)
            
            if not clean_text or clean_text.isspace():
                return text
            
            # تقسيم النص الطويل لتحسين الجودة
            if len(clean_text) > 300:
                sentences = self.split_into_sentences_improved(clean_text)
                translated_sentences = []
                
                for sentence in sentences:
                    if sentence.strip():
                        try:
                            translated_part = self.translate_single_text(sentence.strip(), src_lang, dest_lang)
                            translated_sentences.append(translated_part)
                        except Exception as e:
                            print(f"⚠️ Error translating part, using fallback: {str(e)[:30]}")
                            fallback_result = self.translate_text_mymemory(sentence, src_lang, dest_lang)
                            translated_sentences.append(fallback_result)
                            self.fallback_count += 1
                
                translated_text = ' '.join(translated_sentences)
            else:
                translated_text = self.translate_single_text(clean_text, src_lang, dest_lang)
            
            # تنظيف وتحقق من النتيجة
            translated_text = self.clean_translation_output(translated_text)
            
            # تحقق نهائي من الجودة
            if dest_lang == 'ar':
                if not self.validate_arabic_output_improved(translated_text):
                    print(f"⚠️ Poor quality detected, using API fallback")
                    self.fallback_count += 1
                    return self.translate_text_mymemory(text, src_lang, dest_lang)
            
            if has_tags:
                return re.sub(r'(<v[^>]*>)(.*?)(</v>)', r'\1' + translated_text + r'\3', text, flags=re.DOTALL)
            return translated_text
            
        except Exception as e:
            print(f"❌ Offline translation error: {str(e)[:50]}")
            self.translation_errors.append(str(e))
            self.fallback_count += 1
            return self.translate_text_mymemory(text, src_lang, dest_lang)
    
    def translate_single_text(self, text, src_lang, dest_lang):
        """Translate single text with model-specific handling"""
        try:
            if hasattr(self, 'translator_type') and self.translator_type == "nllb":
                result = self.offline_translator(
                    text, 
                    src_lang=src_lang, 
                    tgt_lang=dest_lang,
                    max_length=512
                )
            else:
                result = self.offline_translator(
                    text, 
                    max_length=512,
                    do_sample=False,
                    num_beams=3
                )
            
            if isinstance(result, list) and len(result) > 0:
                if 'translation_text' in result[0]:
                    return result[0]['translation_text']
                elif 'generated_text' in result[0]:
                    return result[0]['generated_text']
            
            return text
            
        except Exception as e:
            raise Exception(f"Translation failed: {str(e)}")
    
    def split_into_sentences_improved(self, text):
        """Improved sentence splitting"""
        # تقسيم أفضل يحافظ على السياق
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        # دمج الجمل القصيرة جداً
        merged_sentences = []
        current_sentence = ""
        
        for sentence in sentences:
            if len(current_sentence + " " + sentence) < 200:
                current_sentence += (" " if current_sentence else "") + sentence
            else:
                if current_sentence:
                    merged_sentences.append(current_sentence)
                current_sentence = sentence
        
        if current_sentence:
            merged_sentences.append(current_sentence)
        
        return merged_sentences
    
    def clean_translation_output(self, text):
        """Clean and improve translation output"""
        # إزالة النصوص غير المرغوبة
        cleanup_patterns = [
            r'^translate.*?:',
            r'^Translate.*?:',  
            r'^translation.*?:',
            r'^Translation.*?:',
            r'^\s*[<>].*?[<>]\s*',  # إزالة العلامات الغريبة
        ]
        
        cleaned_text = text
        for pattern in cleanup_patterns:
            cleaned_text = re.sub(pattern, '', cleaned_text, flags=re.IGNORECASE).strip()
        
        # تنظيف المسافات الزائدة
        cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()
        
        return cleaned_text
    
    def validate_arabic_output_improved(self, text):
        """Improved Arabic validation"""
        arabic_chars = re.findall(r'[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]', text)
        total_chars = len(re.findall(r'[\w]', text))
        
        if total_chars == 0:
            return False
        
        arabic_ratio = len(arabic_chars) / total_chars
        
        # يجب أن تكون نسبة الأحرف العربية أكثر من 30%
        return arabic_ratio > 0.3
    
    def translate_text(self, text, src_lang='en', dest_lang='ar', method='mymemory'):
        """Main translation function with improved offline support"""
        if method == 'mymemory':
            return self.translate_text_mymemory(text, src_lang, dest_lang)
        elif method == 'libre':  # استخدام الترجمة الأوفلاين المحسنة
            return self.translate_text_offline_improved(text, src_lang, dest_lang)
        elif method == 'manual':
            return self.translate_text_manual(text, src_lang, dest_lang)
        else:
            print(f"Unknown translation method: {method}")
            return text
    
    def get_translation_stats(self):
        """Get translation statistics"""
        return {
            'fallback_count': self.fallback_count,
            'error_count': len(self.translation_errors),
            'errors': self.translation_errors[-5:] if self.translation_errors else []  # آخر 5 أخطاء
        }

    def parse_vtt_file(self, file_path):
        """Read and parse VTT file"""
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()
        
        # Split content into parts
        parts = content.split('\n\n')
        header = parts[0] if parts[0].startswith('WEBVTT') else 'WEBVTT'
        
        subtitles = []
        for part in parts[1:]:
            if part.strip():
                lines = part.strip().split('\n')
                if len(lines) >= 3:
                    number = lines[0]
                    timing = lines[1]
                    text_lines = lines[2:]
                    text = '\n'.join(text_lines)
                    
                    subtitles.append({
                        'number': number,
                        'timing': timing,
                        'text': text
                    })
        
        return header, subtitles
    
    def extract_text_from_tags(self, text):
        """Extract text from tags like <v Instructor>text</v>"""
        pattern = r'<v[^>]*>(.*?)</v>'
        match = re.search(pattern, text, re.DOTALL)
        if match:
            return match.group(1).strip(), True
        else:
            return text.strip(), False
    
    def validate_arabic_output(self, text, expected_arabic=True):
        """Validate if output contains Arabic characters"""
        arabic_chars = re.findall(r'[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]', text)
        has_arabic = len(arabic_chars) > 0
        
        if expected_arabic and not has_arabic:
            print(f"⚠️  Warning: Expected Arabic but got: '{text[:50]}...'")
            return False
        elif not expected_arabic and has_arabic:
            print(f"⚠️  Warning: Expected non-Arabic but got Arabic")
            return False
        
        return True
    
    def translate_text_offline(self, text, src_lang='en', dest_lang='ar'):
        """Translate text using offline model with language validation"""
        try:
            if not self.offline_translator:
                print("❌ Offline translator not initialized")
                return text
                
            clean_text, has_tags = self.extract_text_from_tags(text)
            
            if not clean_text or clean_text.isspace():
                return text
            
            # تحديد طريقة الترجمة حسب نوع النموذج
            if hasattr(self, 'translator_type') and self.translator_type == "text2text":
                # للنماذج T5/mT5 - استخدام أسماء كاملة للغات لتجنب الخلط
                lang_full_names = {
                    'ar': 'Arabic',
                    'en': 'English',
                    'de': 'German',
                    'fr': 'French',
                    'es': 'Spanish',
                    'it': 'Italian',
                    'pt': 'Portuguese'
                }
                
                src_full = lang_full_names.get(src_lang, src_lang)
                dest_full = lang_full_names.get(dest_lang, dest_lang)
                
                # استخدام prompt واضح جداً
                if dest_lang == 'ar':
                    prompt = f"Translate from {src_full} to Arabic language: {clean_text}"
                else:
                    prompt = f"translate {src_full} to {dest_full}: {clean_text}"
                
                result = self.offline_translator(
                    prompt, 
                    max_length=512, 
                    do_sample=False, 
                    num_beams=2,
                    temperature=0.1
                )
                
                if isinstance(result, list) and len(result) > 0:
                    translated_text = result[0]['generated_text']
                    # إزالة prompt إذا ظهر في النتيجة
                    if ":" in translated_text:
                        parts = translated_text.split(":", -1)
                        if len(parts) > 1:
                            translated_text = parts[-1].strip()
                else:
                    translated_text = clean_text
                    
            else:
                # للنماذج العادية المختصة
                if len(clean_text) > 400:
                    # تقسيم النص الطويل
                    sentences = self.split_into_sentences(clean_text)
                    translated_sentences = []
                    
                    for sentence in sentences:
                        if sentence.strip():
                            try:
                                result = self.offline_translator(sentence.strip(), max_length=512)
                                if isinstance(result, list) and len(result) > 0:
                                    if 'translation_text' in result[0]:
                                        trans_text = result[0]['translation_text']
                                    elif 'generated_text' in result[0]:
                                        trans_text = result[0]['generated_text']
                                    else:
                                        trans_text = str(result[0])
                                    
                                    # تحقق من اللغة إذا كانت عربية
                                    if dest_lang == 'ar':
                                        if not self.validate_arabic_output(trans_text, True):
                                            print(f"❌ Wrong language detected, skipping sentence")
                                            trans_text = sentence  # الاحتفاظ بالأصل
                                    
                                    translated_sentences.append(trans_text)
                                else:
                                    translated_sentences.append(sentence)
                            except Exception as e:
                                print(f"❌ Error translating sentence: {str(e)[:50]}")
                                translated_sentences.append(sentence)
                    
                    translated_text = ' '.join(translated_sentences)
                else:
                    result = self.offline_translator(clean_text, max_length=512)
                    if isinstance(result, list) and len(result) > 0:
                        if 'translation_text' in result[0]:
                            translated_text = result[0]['translation_text']
                        elif 'generated_text' in result[0]:
                            translated_text = result[0]['generated_text']
                        else:
                            translated_text = str(result[0])
                    else:
                        translated_text = clean_text
            
            # تنظيف النص المترجم
            translated_text = translated_text.strip()
            
            # تحقق نهائي من اللغة العربية
            if dest_lang == 'ar':
                if not self.validate_arabic_output(translated_text, True):
                    print(f"❌ Final validation failed, using MyMemory as fallback")
                    return self.translate_text_mymemory(text, src_lang, dest_lang)
            
            # إزالة أي نصوص غير مرغوب فيها
            cleanup_patterns = [
                r'^translate.*?:',
                r'^Translate.*?:',  
                r'^translation.*?:',
                r'^Translation.*?:'
            ]
            
            for pattern in cleanup_patterns:
                translated_text = re.sub(pattern, '', translated_text, flags=re.IGNORECASE).strip()
            
            if has_tags:
                return re.sub(r'(<v[^>]*>)(.*?)(</v>)', r'\1' + translated_text + r'\3', text, flags=re.DOTALL)
            return translated_text
            
        except Exception as e:
            print(f"❌ Error in offline translation: {str(e)}")
            # في حالة الخطأ، استخدم MyMemory كبديل
            print("🔄 Falling back to MyMemory API...")
            return self.translate_text_mymemory(text, src_lang, dest_lang)
    
    def split_into_sentences(self, text):
        """Split text into sentences for better translation"""
        # تقسيم بسيط بناءً على علامات الترقيم
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def translate_text_mymemory(self, text, src_lang='en', dest_lang='ar'):
        """Translate text using MyMemory API (free) with validation"""
        try:
            clean_text, has_tags = self.extract_text_from_tags(text)
            
            if not clean_text or clean_text.isspace():
                return text
            
            params = {
                'q': clean_text,
                'langpair': f'{src_lang}|{dest_lang}'
            }
            
            response = requests.get(self.base_url, params=params, timeout=10)
            data = response.json()
            
            if data.get('responseStatus') == 200:
                translated_text = data['responseData']['translatedText']
                
                # تحقق من اللغة العربية
                if dest_lang == 'ar':
                    if not self.validate_arabic_output(translated_text, True):
                        print(f"⚠️  MyMemory also produced wrong language: {translated_text[:30]}")
                        # لكن نقبل النتيجة لأن MyMemory عادة دقيق
                
                if has_tags:
                    return re.sub(r'(<v[^>]*>)(.*?)(</v>)', r'\1' + translated_text + r'\3', text, flags=re.DOTALL)
                return translated_text
            else:
                print(f"Translation error: {data.get('responseDetails', 'Unknown error')}")
                return text
                
        except Exception as e:
            print(f"Error translating text: {text[:50]}... - {str(e)}")
            return text
    
    def translate_text_libre(self, text, src_lang='en', dest_lang='ar'):
        """Translate text using offline model (formerly LibreTranslate)"""
        return self.translate_text_offline(text, src_lang, dest_lang)
    
    def translate_text_manual(self, text, src_lang='en', dest_lang='ar'):
        """Manual mode now translates full text using MyMemory"""
        return self.translate_text_mymemory(text, src_lang, dest_lang)
    
    def translate_text(self, text, src_lang='en', dest_lang='ar', method='mymemory'):
        """Main translation function with multiple options"""
        if method == 'mymemory':
            return self.translate_text_mymemory(text, src_lang, dest_lang)
        elif method == 'libre':  # الآن يستخدم النموذج الأوفلاين
            return self.translate_text_offline(text, src_lang, dest_lang)
        elif method == 'manual':
            return self.translate_text_manual(text, src_lang, dest_lang)
        else:
            print(f"Unknown translation method: {method}")
            return text
    
    def move_to_done_folder(self, original_file_path, translated_file_path):
        """حذف الملف الأصلي ونقل الملف المترجم إلى مجلد 'done'"""
        try:
            original_path = Path(original_file_path)
            translated_path = Path(translated_file_path)
            
            # إنشاء مجلد 'done' إذا لم يكن موجوداً
            done_folder = original_path.parent / 'done'
            done_folder.mkdir(exist_ok=True)
            
            # حذف الملف الأصلي
            if original_path.exists():
                original_path.unlink()  # حذف الملف الأصلي
                print(f"🗑️ Deleted original file: {original_path.name}")
            
            # نقل الملف المترجم إلى مجلد done
            translated_dest = done_folder / translated_path.name
            if translated_dest.exists():
                print(f"⚠️  File {translated_path.name} already exists in done folder, overwriting")
                translated_dest.unlink()  # حذف الملف الموجود
            
            shutil.move(str(translated_path), str(translated_dest))
            print(f"📁 Moved translated file: {translated_path.name} → done/")
            
            return str(translated_dest)
            
        except Exception as e:
            print(f"❌ Error processing files: {str(e)}")
            return str(translated_file_path)  # إرجاع المسار الأصلي في حالة الخطأ
    
    def translate_vtt_file(self, input_file, output_file=None, src_lang='en', dest_lang='ar', method='mymemory', move_to_done=True):
        """Translate complete VTT file"""
        if output_file is None:
            path = Path(input_file)
            lang_suffix = dest_lang if dest_lang != 'ar' else 'ar'
            output_file = path.parent / f"{path.stem}_{lang_suffix}{path.suffix}"
        
        print(f"Starting translation of file: {input_file}")
        print(f"🎯 Target language: {self.language_names.get(dest_lang, dest_lang)}")
        
        # تحضير النموذج الأوفلاين إذا لزم الأمر
        if method == 'libre' and not self.offline_translator:
            if not self.initialize_offline_translator(src_lang, dest_lang):
                print("⚠️  Falling back to online MyMemory API")
                method = 'mymemory'
        
        header, subtitles = self.parse_vtt_file(input_file)
        
        translated_subtitles = []
        total = len(subtitles)
        arabic_count = 0  # عداد للتحقق من النتائج العربية
        
        for i, subtitle in enumerate(subtitles, 1):
            print(f"Translating subtitle {i}/{total}")
            original_text = subtitle['text']
            translated_text = self.translate_text(original_text, src_lang, dest_lang, method)
            
            # إحصائيات للتحقق من جودة الترجمة
            if dest_lang == 'ar':
                arabic_chars = re.findall(r'[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]', translated_text)
                if len(arabic_chars) > 0:
                    arabic_count += 1
            
            translated_subtitles.append({
                'number': subtitle['number'],
                'timing': subtitle['timing'],
                'text': translated_text
            })
            
            # عرض عينة من النتائج للمراجعة
            if i <= 3:  # أول 3 نتائج
                print(f"   Original: {original_text[:50]}...")
                print(f"   Translated: {translated_text[:50]}...")
                print()
            
            # تقليل فترة الانتظار للنموذج الأوفلاين
            if method == 'libre':
                time.sleep(0.1)  # انتظار قصير جداً
            else:
                time.sleep(0.5)  # انتظار أطول للـ API
        
        # تقرير نهائي عن جودة الترجمة
        if dest_lang == 'ar':
            arabic_percentage = (arabic_count / total) * 100
            print(f"\n📊 Arabic Translation Quality Report:")
            print(f"   Subtitles with Arabic characters: {arabic_count}/{total} ({arabic_percentage:.1f}%)")
            if arabic_percentage < 50:
                print(f"   ⚠️  Warning: Low Arabic detection rate! Check output quality.")
            else:
                print(f"   ✅ Good Arabic detection rate.")
        
        self.write_vtt_file(output_file, header, translated_subtitles)
        print(f"Translated file saved: {output_file}")
        
        # نقل الملفات إلى مجلد 'done' إذا كان مطلوباً
        if move_to_done:
            final_output_path = self.move_to_done_folder(input_file, output_file)
            return final_output_path
        
        return str(output_file)
    
    def write_vtt_file(self, output_file, header, subtitles):
        """Write new VTT file"""
        with open(output_file, 'w', encoding='utf-8') as file:
            file.write(header + '\n\n')
            for subtitle in subtitles:
                file.write(f"{subtitle['number']}\n")
                file.write(f"{subtitle['timing']}\n")
                file.write(f"{subtitle['text']}\n\n")
    
    def translate_folder(self, folder_path, src_lang='en', dest_lang='ar', method='mymemory', move_to_done=True):
        """Translate all VTT files in folder"""
        folder_path = Path(folder_path)
        
        if not folder_path.exists():
            print(f"Folder does not exist: {folder_path}")
            return
        
        # استبعاد مجلد 'done' من البحث
        vtt_files = []
        for vtt_file in folder_path.glob('**/*.vtt'):
            if 'done' not in vtt_file.parts:
                vtt_files.append(vtt_file)
        
        if not vtt_files:
            print(f"No VTT files found in folder: {folder_path}")
            return
        
        print(f"\n=== Starting Translation Process ===")
        print(f"Files discovered: {len(vtt_files)}")
        print(f"Source language: {src_lang} ({self.language_names.get(src_lang, src_lang)})")
        print(f"Target language: {dest_lang} ({self.language_names.get(dest_lang, dest_lang)})")
        print(f"Translation method: {method}")
        print(f"Move to done folder: {'Yes' if move_to_done else 'No'}")
        
        # تحضير النموذج الأوفلاين مقدماً
        if method == 'libre':
            print("🔄 Preparing offline translation model...")
            if not self.initialize_offline_translator(src_lang, dest_lang):
                print("⚠️  Offline model failed, switching to MyMemory API")
                method = 'mymemory'
        
        print("-" * 40)
        
        successful_translations = []
        failed_translations = []
        
        for i, vtt_file in enumerate(vtt_files, 1):
            print(f"\n[{i}/{len(vtt_files)}] Processing file: {vtt_file.name}")
            try:
                output_path = vtt_file.parent / f"{vtt_file.stem}_ar{vtt_file.suffix}"
                if output_path.exists() and not move_to_done:
                    overwrite = input(f"File {output_path.name} already exists. Overwrite? (y/n): ").lower()
                    if overwrite not in ['y', 'yes']:
                        print(f"Skipping file: {vtt_file.name}")
                        continue
                
                output_file = self.translate_vtt_file(vtt_file, src_lang=src_lang, dest_lang=dest_lang, method=method, move_to_done=move_to_done)
                successful_translations.append((str(vtt_file), output_file))
                print(f"✓ Success: {vtt_file.name}")
                
            except Exception as e:
                print(f"✗ Error translating file {vtt_file.name}: {str(e)}")
                failed_translations.append(str(vtt_file))
        
        print(f"\n{'='*50}")
        print(f"=== Final Translation Report ===")
        print(f"{'='*50}")
        print(f"Total files: {len(vtt_files)}")
        print(f"Successfully translated: {len(successful_translations)} files ✓")
        print(f"Failed translations: {len(failed_translations)} files ✗")
        
        if successful_translations:
            print(f"\n--- Successfully Translated Files ---")
            for original, translated in successful_translations:
                if move_to_done:
                    print(f"  {Path(original).name} (deleted) → done/{Path(translated).name}")
                else:
                    print(f"  {Path(original).name} → {Path(translated).name}")
        
        if failed_translations:
            print(f"\n--- Failed Translations ---")
            for failed_file in failed_translations:
                print(f"  ✗ {Path(failed_file).name}")
        
        if move_to_done and successful_translations:
            done_folder = folder_path / 'done'
            print(f"\n📁 Translated files saved to: {done_folder}")
            print(f"🗑️ Original files deleted: {len(successful_translations)} files")
        
        print(f"\nAll operations completed!")

def main():
    translator = VTTTranslator()
    
    current_folder = os.getcwd()
    print(f"Searching in current folder: {current_folder}")
    
    vtt_files = list(Path('.').glob('*.vtt'))
    
    if not vtt_files:
        print("No VTT files found in current folder")
        print("Searching in subfolders...")
        vtt_files = list(Path('.').glob('**/*.vtt'))
        
        if not vtt_files:
            print("No VTT files found in current folder or subfolders")
            custom_path = input("\nDo you want to specify a custom path? (leave empty to exit): ").strip()
            if custom_path and os.path.exists(custom_path):
                translator.translate_folder(custom_path)
            else:
                print("No files to translate. Exiting...")
            return
    
    print(f"Found {len(vtt_files)} VTT files:")
    for i, file in enumerate(vtt_files, 1):
        print(f"  {i}. {file}")
    
    confirm = input(f"\nDo you want to translate all {len(vtt_files)} files? (y/n): ").lower()
    if confirm not in ['y', 'yes']:
        print("Operation cancelled")
        return
    
    print("\n--- Choose Translation Method ---")
    print("1. MyMemory API (free - requires internet)")
    print("2. Offline Translation (uses local AI model)")
    print("3. Manual translation (now full-sentence MyMemory)")
    
    method_choice = input("Choose method number (default: 1): ").strip()
    
    if method_choice == '2':
        method = 'libre'
        print("🤖 Selected: Offline AI Translation")
        if not OFFLINE_AVAILABLE:
            print("❌ Error: Offline libraries not found!")
            print("Please install: pip install transformers torch")
            return
    elif method_choice == '3':
        method = 'manual'
    else:
        method = 'mymemory'
        print("🌐 Selected: Online MyMemory API")
    
    print("\n--- Translation Settings ---")
    src_lang = input("Enter source language code (default: en): ").strip() or 'en'
    dest_lang = input("Enter target language code (default: ar): ").strip() or 'ar'
    
    translator.translate_folder(".", src_lang, dest_lang, method)

if __name__ == "__main__":
    print("🚀 VTT File Auto Translator - WITH OFFLINE AI SUPPORT")
    print("=" * 60)
    print("📁 Will automatically search for all VTT files")
    print("🤖 Now supports offline AI translation!")
    print("🌐 No internet required for offline mode!")
    print("=" * 60)
    
    try:
        main()
    except KeyboardInterrupt:
        print("\n⛔ Program stopped by user")
    except Exception as e:
        print(f"\n❌ Unexpected error: {str(e)}")
    
    input("\n✨ Press Enter to exit...")