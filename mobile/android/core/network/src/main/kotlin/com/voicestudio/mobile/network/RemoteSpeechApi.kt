package com.voicestudio.mobile.network

import java.io.ByteArrayOutputStream
import java.util.Locale
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.add
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonObject
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody

/**
 * A speech provider the user configured on the phone itself: base URL, key,
 * model and voice. Nothing is downloaded and no local model is loaded, so this
 * is what a phone without the weights (or without the RAM) speaks through.
 */
data class RemoteSpeechConfig(
    val provider: String = "custom",
    val baseUrl: String = "",
    val model: String = "",
    val voice: String = "",
    val apiKey: String? = null,
) {
    val configured: Boolean get() = baseUrl.isNotBlank() && model.isNotBlank()
}

/**
 * Speech from a provider over HTTP — the phone twin of the desktop's
 * `services/tts_remote.py`.
 *
 * Three wire protocols, matching the desktop engine:
 *  - `openai`     POST {base}/audio/speech (OpenAI and compatible servers)
 *  - `elevenlabs` POST {base}/text-to-speech/{voice} (raw PCM out)
 *  - `gemini`     POST {base}/models/{model}:generateContent (AUDIO modality)
 *
 * [synthesize] returns a complete 16-bit mono WAV file, so the existing player,
 * share and save paths work unchanged.
 */
object RemoteSpeechApi {
    private val json = Json { ignoreUnknownKeys = true; explicitNulls = false }
    private val client = OkHttpClient.Builder()
        .connectTimeout(15, TimeUnit.SECONDS)
        .readTimeout(120, TimeUnit.SECONDS)
        .writeTimeout(60, TimeUnit.SECONDS)
        .followRedirects(false)
        .followSslRedirects(false)
        .build()

    /** Trim and validate a base URL; HTTPS unless it is this phone or a local address. */
    fun normalize(baseUrl: String): String {
        val base = baseUrl.trim().trimEnd('/')
        if (base.isEmpty()) return ""
        val parsed = runCatching { java.net.URI(base) }.getOrNull()
            ?: throw ClientFailure("mobile.api.error_url")
        if (parsed.scheme !in setOf("http", "https") || parsed.host.isNullOrBlank() ||
            parsed.userInfo != null || parsed.query != null || parsed.fragment != null
        ) throw ClientFailure("mobile.api.error_url")
        val host = parsed.host.lowercase(Locale.ROOT)
        val loopback = host == "localhost" || host == "127.0.0.1" || host == "::1" || host.startsWith("10.") ||
            host.startsWith("192.168.") || host.startsWith("172.16.")
        if (parsed.scheme == "http" && !loopback) throw ClientFailure("mobile.api.error_https")
        return base
    }

    suspend fun synthesize(config: RemoteSpeechConfig, text: String): ByteArray = withContext(Dispatchers.IO) {
        val base = normalize(config.baseUrl)
        if (base.isEmpty() || config.model.isBlank()) throw ClientFailure("mobile.api.not_configured")
        val provider = config.provider.ifBlank { "custom" }
        val protocol = when (provider) {
            "elevenlabs" -> "elevenlabs"
            "gemini" -> "gemini"
            else -> "openai"
        }
        val voice = config.voice.trim().ifBlank { if (protocol == "gemini") "Kore" else "alloy" }
        val key = config.apiKey?.trim().orEmpty()

        val url: String
        val body: String
        val headers = mutableMapOf("Content-Type" to "application/json")
        when (protocol) {
            "elevenlabs" -> {
                if (key.isNotEmpty()) headers["xi-api-key"] = key
                url = "$base/text-to-speech/$voice?output_format=pcm_24000"
                body = buildJsonObject {
                    put("text", text)
                    put("model_id", config.model)
                    putJsonObject("voice_settings") { put("stability", 0.5); put("similarity_boost", 0.75) }
                }.toString()
            }
            "gemini" -> {
                if (key.isNotEmpty()) headers["x-goog-api-key"] = key
                url = "$base/models/${config.model}:generateContent"
                body = buildJsonObject {
                    putJsonObject("contents") {
                        put("parts", buildJsonArray { add(buildJsonObject { put("text", text) }) })
                    }
                    putJsonObject("generationConfig") {
                        put("responseModalities", buildJsonArray { add("AUDIO") })
                        putJsonObject("speechConfig") {
                            putJsonObject("voiceConfig") {
                                putJsonObject("prebuiltVoiceConfig") { put("voiceName", voice) }
                            }
                        }
                    }
                }.toString()
            }
            else -> {
                if (key.isNotEmpty()) headers["Authorization"] = "Bearer $key"
                url = "$base/audio/speech"
                body = buildJsonObject {
                    put("model", config.model)
                    put("input", text)
                    put("voice", voice)
                    put("response_format", "wav")
                }.toString()
            }
        }

        val request = Request.Builder().url(url).post(body.toRequestBody("application/json".toMediaType()))
        headers.forEach { (name, value) -> request.header(name, value) }
        val response = runCatching { client.newCall(request.build()).execute() }.getOrElse {
            throw ClientFailure("mobile.connect.error_unreachable", mapOf("host" to (runCatching { java.net.URI(base).host }.getOrNull() ?: base)))
        }
        response.use {
            val bytes = it.body?.bytes() ?: ByteArray(0)
            if (!it.isSuccessful) {
                val detail = bytes.toString(Charsets.UTF_8).replace(key, "***").take(200)
                throw ClientFailure(
                    if (it.code == 401 || it.code == 403) "mobile.api.error_key" else "mobile.api.error_http",
                    mapOf("code" to it.code.toString(), "detail" to detail),
                )
            }
            if (bytes.isEmpty()) throw ClientFailure("mobile.api.error_empty")
            when (protocol) {
                "openai" -> bytes
                "gemini" -> {
                    val payload = runCatching { json.parseToJsonElement(bytes.toString(Charsets.UTF_8)) }.getOrNull()
                        ?: throw ClientFailure("mobile.api.error_audio")
                    val part = runCatching {
                        payload.jsonObject["candidates"]!!.jsonArray[0].jsonObject["content"]!!.jsonObject["parts"]!!
                            .jsonArray[0].jsonObject["inlineData"]!!.jsonObject
                    }.getOrNull() ?: throw ClientFailure("mobile.api.error_audio")
                    val pcm = android.util.Base64.decode(part["data"]!!.jsonPrimitive.content, android.util.Base64.DEFAULT)
                    val rate = part["mimeType"]?.jsonPrimitive?.content?.split(';')
                        ?.firstOrNull { it.trim().lowercase(Locale.ROOT).startsWith("rate=") }
                        ?.substringAfter('=')?.trim()?.toIntOrNull() ?: 24000
                    wav(pcm, rate)
                }
                else -> wav(bytes, 24000)
            }
        }
    }

    /** Wrap raw 16-bit little-endian mono PCM in a WAV header. */
    private fun wav(pcm: ByteArray, sampleRate: Int): ByteArray {
        val channels = 1
        val bits = 16
        val out = ByteArrayOutputStream(44 + pcm.size)
        fun le32(value: Int) = byteArrayOf(
            (value and 0xFF).toByte(), ((value shr 8) and 0xFF).toByte(),
            ((value shr 16) and 0xFF).toByte(), ((value shr 24) and 0xFF).toByte(),
        )
        fun le16(value: Int) = byteArrayOf((value and 0xFF).toByte(), ((value shr 8) and 0xFF).toByte())
        out.write("RIFF".toByteArray()); out.write(le32(36 + pcm.size)); out.write("WAVE".toByteArray())
        out.write("fmt ".toByteArray()); out.write(le32(16)); out.write(le16(1)); out.write(le16(channels))
        out.write(le32(sampleRate)); out.write(le32(sampleRate * channels * bits / 8))
        out.write(le16(channels * bits / 8)); out.write(le16(bits))
        out.write("data".toByteArray()); out.write(le32(pcm.size)); out.write(pcm)
        return out.toByteArray()
    }
}
