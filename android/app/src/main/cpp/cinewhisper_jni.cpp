#include <jni.h>
#include <android/log.h>
#include "whisper.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#define LOG_TAG "CineWhisper"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

struct ProgressState {
    JNIEnv *env = nullptr;
    jobject bridge_obj = nullptr;
    jmethodID progress_method = nullptr;
    std::atomic<bool> *cancel_flag = nullptr;
    int last_progress = -1;
};

void on_whisper_progress(
        struct whisper_context * /*ctx*/,
        struct whisper_state * /*state*/,
        int progress,
        void *user_data) {
    auto *state = static_cast<ProgressState *>(user_data);
    if (!state || !state->env || !state->bridge_obj || !state->progress_method) {
        return;
    }
    int clamped = std::max(0, std::min(100, progress));
    if (clamped == state->last_progress) {
        return;
    }
    state->last_progress = clamped;
    state->env->CallVoidMethod(state->bridge_obj, state->progress_method, clamped);
}

bool on_whisper_abort(void *user_data) {
    auto *cancel_flag = static_cast<std::atomic<bool> *>(user_data);
    return cancel_flag != nullptr && cancel_flag->load();
}

std::string trim_copy(const char *raw) {
    if (!raw) return "";
    std::string s(raw);
    const char *ws = " \t\r\n";
    size_t start = s.find_first_not_of(ws);
    if (start == std::string::npos) return "";
    size_t end = s.find_last_not_of(ws);
    return s.substr(start, end - start + 1);
}

} // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_cinecaption_app_WhisperBridge_nativeInitContext(
        JNIEnv *env,
        jobject /*thiz*/,
        jstring model_path) {
    const char *path = env->GetStringUTFChars(model_path, nullptr);
    if (!path) return 0;

    whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu = false;
    whisper_context *ctx = whisper_init_from_file_with_params(path, cparams);
    env->ReleaseStringUTFChars(model_path, path);

    if (!ctx) {
        LOGE("Failed to initialize whisper context from model file");
        return 0;
    }
    return reinterpret_cast<jlong>(ctx);
}

JNIEXPORT void JNICALL
Java_com_cinecaption_app_WhisperBridge_nativeFreeContext(
        JNIEnv * /*env*/,
        jobject /*thiz*/,
        jlong ctx_ptr) {
    if (ctx_ptr != 0) {
        auto *ctx = reinterpret_cast<whisper_context *>(ctx_ptr);
        whisper_free(ctx);
    }
}

JNIEXPORT jlong JNICALL
Java_com_cinecaption_app_WhisperBridge_nativeCreateCancelFlag(
        JNIEnv * /*env*/,
        jobject /*thiz*/) {
    auto *flag = new std::atomic<bool>(false);
    return reinterpret_cast<jlong>(flag);
}

JNIEXPORT void JNICALL
Java_com_cinecaption_app_WhisperBridge_nativeSetCancelled(
        JNIEnv * /*env*/,
        jobject /*thiz*/,
        jlong flag_ptr,
        jboolean cancelled) {
    if (flag_ptr != 0) {
        auto *flag = reinterpret_cast<std::atomic<bool> *>(flag_ptr);
        flag->store(cancelled == JNI_TRUE);
    }
}

JNIEXPORT void JNICALL
Java_com_cinecaption_app_WhisperBridge_nativeFreeCancelFlag(
        JNIEnv * /*env*/,
        jobject /*thiz*/,
        jlong flag_ptr) {
    if (flag_ptr != 0) {
        delete reinterpret_cast<std::atomic<bool> *>(flag_ptr);
    }
}

JNIEXPORT jstring JNICALL
Java_com_cinecaption_app_WhisperBridge_nativeDetectLanguage(
        JNIEnv *env,
        jobject /*thiz*/,
        jlong ctx_ptr,
        jfloatArray audio_sample,
        jint n_threads,
        jobjectArray allowed_langs) {
    if (ctx_ptr == 0 || audio_sample == nullptr) {
        return env->NewStringUTF("en");
    }
    auto *ctx = reinterpret_cast<whisper_context *>(ctx_ptr);
    jsize len = env->GetArrayLength(audio_sample);
    if (len < 16000) {
        return env->NewStringUTF("en");
    }

    jfloat *samples = env->GetFloatArrayElements(audio_sample, nullptr);
    if (!samples) {
        return env->NewStringUTF("en");
    }

    int mel_res = whisper_pcm_to_mel(ctx, samples, static_cast<int>(len), n_threads);
    env->ReleaseFloatArrayElements(audio_sample, samples, JNI_ABORT);
    if (mel_res != 0) {
        LOGE("whisper_pcm_to_mel failed: %d", mel_res);
        return env->NewStringUTF("en");
    }

    const int max_id = whisper_lang_max_id();
    std::vector<float> probs(static_cast<size_t>(max_id + 1), 0.0f);
    int best_id = whisper_lang_auto_detect(ctx, 0, n_threads, probs.data());

    std::string chosen = "en";
    if (allowed_langs != nullptr && env->GetArrayLength(allowed_langs) > 0) {
        float best_prob = -1.0f;
        jsize n_allowed = env->GetArrayLength(allowed_langs);
        for (jsize i = 0; i < n_allowed; ++i) {
            auto jcode = static_cast<jstring>(env->GetObjectArrayElement(allowed_langs, i));
            if (!jcode) continue;
            const char *code = env->GetStringUTFChars(jcode, nullptr);
            if (code) {
                int lid = whisper_lang_id(code);
                if (lid >= 0 && lid <= max_id && probs[lid] > best_prob) {
                    best_prob = probs[lid];
                    chosen = code;
                }
                env->ReleaseStringUTFChars(jcode, code);
            }
            env->DeleteLocalRef(jcode);
        }
    } else if (best_id >= 0) {
        const char *str = whisper_lang_str(best_id);
        if (str) chosen = str;
    }

    LOGI("Detected audio language: %s", chosen.c_str());
    return env->NewStringUTF(chosen.c_str());
}

JNIEXPORT jobjectArray JNICALL
Java_com_cinecaption_app_WhisperBridge_nativeTranscribe(
        JNIEnv *env,
        jobject thiz,
        jlong ctx_ptr,
        jfloatArray audio_samples,
        jstring source_lang,
        jboolean translate_to_english,
        jint n_threads,
        jlong cancel_flag_ptr) {
    jclass cue_cls = env->FindClass("com/cinecaption/app/SubtitleCue");
    if (!cue_cls) return nullptr;

    if (ctx_ptr == 0 || audio_samples == nullptr) {
        return env->NewObjectArray(0, cue_cls, nullptr);
    }

    auto *ctx = reinterpret_cast<whisper_context *>(ctx_ptr);
    auto *cancel_flag = reinterpret_cast<std::atomic<bool> *>(cancel_flag_ptr);
    const char *lang_c = source_lang ? env->GetStringUTFChars(source_lang, nullptr) : nullptr;
    std::string lang_str = lang_c ? lang_c : "auto";
    if (lang_c) env->ReleaseStringUTFChars(source_lang, lang_c);

    jsize n_samples = env->GetArrayLength(audio_samples);
    jfloat *samples = env->GetFloatArrayElements(audio_samples, nullptr);
    if (!samples) {
        return env->NewObjectArray(0, cue_cls, nullptr);
    }

    whisper_full_params wparams = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    wparams.n_threads = std::max(1, static_cast<int>(n_threads));
    wparams.translate = (translate_to_english == JNI_TRUE);
    wparams.language = lang_str.c_str();
    wparams.no_context = true;
    wparams.single_segment = false;
    wparams.print_special = false;
    wparams.print_progress = false;
    wparams.print_realtime = false;
    wparams.print_timestamps = false;
    wparams.suppress_blank = true;
    wparams.suppress_nst = true;
    wparams.no_speech_thold = 0.6f;

    jclass bridge_cls = env->GetObjectClass(thiz);
    jmethodID progress_mid = env->GetMethodID(bridge_cls, "onNativeProgress", "(I)V");
    ProgressState pstate{env, thiz, progress_mid, cancel_flag, -1};
    wparams.progress_callback = on_whisper_progress;
    wparams.progress_callback_user_data = &pstate;
    if (cancel_flag != nullptr) {
        wparams.abort_callback = on_whisper_abort;
        wparams.abort_callback_user_data = cancel_flag;
    }

    int rc = whisper_full(ctx, wparams, samples, static_cast<int>(n_samples));
    env->ReleaseFloatArrayElements(audio_samples, samples, JNI_ABORT);

    if (rc != 0) {
        LOGE("whisper_full returned %d", rc);
        return env->NewObjectArray(0, cue_cls, nullptr);
    }

    const int n_segments = whisper_full_n_segments(ctx);
    jmethodID cue_ctor = env->GetMethodID(cue_cls, "<init>", "(JJLjava/lang/String;)V");
    std::vector<jobject> items;
    items.reserve(static_cast<size_t>(n_segments));

    for (int i = 0; i < n_segments; ++i) {
        std::string text = trim_copy(whisper_full_get_segment_text(ctx, i));
        if (text.empty()) continue;

        int64_t t0_ms = whisper_full_get_segment_t0(ctx, i) * 10LL;
        int64_t t1_ms = whisper_full_get_segment_t1(ctx, i) * 10LL;
        if (t1_ms <= t0_ms) {
            t1_ms = t0_ms + 500;
        }
        jstring jtext = env->NewStringUTF(text.c_str());
        jobject cue_obj = env->NewObject(cue_cls, cue_ctor, static_cast<jlong>(t0_ms), static_cast<jlong>(t1_ms), jtext);
        env->DeleteLocalRef(jtext);
        if (cue_obj) {
            items.push_back(cue_obj);
        }
    }

    jobjectArray result = env->NewObjectArray(static_cast<jsize>(items.size()), cue_cls, nullptr);
    for (jsize i = 0; i < static_cast<jsize>(items.size()); ++i) {
        env->SetObjectArrayElement(result, i, items[i]);
        env->DeleteLocalRef(items[i]);
    }
    return result;
}

} // extern "C"
