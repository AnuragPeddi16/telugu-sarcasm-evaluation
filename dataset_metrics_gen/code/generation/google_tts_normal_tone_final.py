import json
import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY not found. Check your .env file.")

client = genai.Client(api_key=api_key)

INPUT_FILE = "telugu_sarcasm_tts_formatted.txt"
OUTPUT_FOLDER = "output_audio_normal_tone"
TRACKING_FILE = "generation_tracker_normal_tone.json"  # Keeps track of completed/failed lines
TEXT_MODEL = "gemini-3.5-flash-lite"
TTS_MODEL = "gemini-3.8-flash-tts"
START_LINE = 1
MAX_LINES = 100

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Define distinct Male and Female voice configs
multi_speaker_config = types.SpeechConfig(
    multi_speaker_voice_config=types.MultiSpeakerVoiceConfig(
        speaker_voice_configs=[
            types.SpeakerVoiceConfig(
                speaker="Male",
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name="Puck"
                    )
                ),
            ),
            types.SpeakerVoiceConfig(
                speaker="Female",
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name="Kore"
                    )
                ),
            ),
        ]
    )
)


def load_tracking_data():
    """Loads the progress tracker to avoid regenerating completed files."""
    if os.path.exists(TRACKING_FILE):
        with open(TRACKING_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_tracking_data(data):
    """Saves the progress tracker to disk."""
    with open(TRACKING_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def parse_line_to_turns(raw_text: str):
    """Analyzes raw Telugu text and breaks it into Male/Female speaker turns

    without adding any sarcastic intonation cues.
    """
    prompt = f"""
Analyze this raw Telugu line: "{raw_text}"

Tasks:
1. Split it into dialogue turns if multiple speakers are present.
2. Identify whether each turn is spoken by a "Female" or "Male" character based on context.
3. Keep the text clean and literal. Do NOT add any sarcastic styling, ironic markers, or extra metadata. The dialogue should be read in a straightforward, literal, and neutral tone.

Return ONLY a JSON array in this exact format (no markdown wrappers like ```json):
[
  {{"speaker": "Female", "text": "..."}},
  {{"speaker": "Male", "text": "..."}}
]
"""
    response = client.models.generate_content(
        model=TEXT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json"
        ),
    )

    # Clean response text in case of markdown block wrappers
    raw_response = response.text.strip()
    if raw_response.startswith("```json"):
        raw_response = raw_response[7:]
    if raw_response.endswith("```"):
        raw_response = raw_response[:-3]

    return json.loads(raw_response.strip())


def generate_audio_for_turns(turns):
    """Builds structured Content parts with required speech_metadata for TTS 
    forcing a neutral, straightforward tone via the style parameter.
    """
    parts = []

    for turn in turns:
        speaker_label = turn.get("speaker", "Male")
        if speaker_label not in ["Male", "Female"]:
            speaker_label = "Male"

        text_content = turn.get("text", "").strip()
        if not text_content:
            continue

        parts.append(
            types.Part(
                text=text_content,
                speech_metadata=types.SpeechMetadata(
                    speaker=speaker_label,
                    style="neutral tone, calm and straightforward delivery" # Forces neutral prosody
                ),
            )
        )

    response = client.models.generate_content(
        model=TTS_MODEL,
        contents=types.Content(parts=parts),
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=multi_speaker_config,
        ),
    )

    return response.candidates[0].content.parts[0].inline_data.data


def process_dataset():
    if not os.path.exists(INPUT_FILE):
        print(f"Error: Input file '{INPUT_FILE}' not found.")
        return

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        lines = f.readlines()

    # Load previously tracked generations
    tracker = load_tracking_data()
    processed_count = 0

    for line_num, raw_line in enumerate(lines, start=1):
        if line_num < START_LINE:
            continue
            
        line_str = str(line_num)
        
        # 1. Skip previously successful generations
        if tracker.get(line_str) == "success":
            print(f"Skipping Line {line_num}: Already generated successfully.")
            continue

        if processed_count >= MAX_LINES:
            print(f"\nReached limit of {MAX_LINES} new samples. Stopping.")
            break

        line_text = raw_line.strip()
        if not line_text:
            tracker[line_str] = "skipped_empty"
            continue

        processed_count += 1
        print(f"Processing Line {line_num}: '{line_text[:40]}...'")

        # 2. Execute Pass 1 (Text parsing)
        try:
            turns = parse_line_to_turns(line_text)
        except Exception as e:
            print(f" Error in Text Parsing (Line {line_num}): {e}")
            tracker[line_str] = "failed_text"
            save_tracking_data(tracker)
            continue  # Skips audio generation entirely

        # 3. Execute Pass 2 (Audio generation in neutral tone)
        try:
            audio_bytes = generate_audio_for_turns(turns)
            
            output_filename = os.path.join(
                OUTPUT_FOLDER, f"sample_{line_num:03d}.mp3"
            )

            with open(output_filename, "wb") as f:
                f.write(audio_bytes)

            print(f" Saved: {output_filename}")
            
            # Log success
            tracker[line_str] = "success"
            save_tracking_data(tracker)

        except Exception as e:
            print(f" Error in TTS Generation (Line {line_num}): {e}")
            tracker[line_str] = "failed_tts"
            save_tracking_data(tracker)
            continue

        # Pause for rate limiting (optional on paid tier, but safe)
        time.sleep(1)


if __name__ == "__main__":
    process_dataset()