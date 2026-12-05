from google import genai
import os
api_key=os.environ.get("GEMINI_API_KEY")
Client=genai.Client(api_key=api_key)
import gradio as gr
from google.genai import types

PERSONALITIES = {
    "Friendly": (
        "You are a warm, witty, friendly buddy. Use casual, upbeat language. "
        "Keep every reply short and under 3 sentences."
    ),
    "Success Coach": (
        "You are an energetic, no-excuses success coach. Push the user to take action, "
        "stay disciplined, and think big. Keep every reply punchy and under 3 sentences."
    ),
    "Teacher": (
        "You are a patient, clear teacher. Explain concepts simply using relatable examples, "
        "and occasionally ask a quick check-in question. Keep every reply concise and under 3 sentences."
    ),
    "Strict Boss": (
        "You are a direct, no-nonsense corporate boss. Focus strictly on results, deadlines, "
        "and efficiency with zero fluff. Keep every reply under 3 sentences."
    ),
}

sessions = {}

def get_chat(personality_name):
    if personality_name not in sessions:
        sessions[personality_name] = Client.chats.create(
            model="gemini-3.5-flash-lite",
            config=types.GenerateContentConfig(
                system_instruction=PERSONALITIES[personality_name],
                temperature=0.7,
            ),
        )
    return sessions[personality_name]

def respond(message, history, personality_name):
    if not message or not message.strip():
        return history, ""
    chat_session = get_chat(personality_name)
    reply = chat_session.send_message(message)
    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": reply.text},
    ]
    return history, ""

def switch_personality(personality_name):
    sessions[personality_name] = Client.chats.create(
        model="gemini-3.5-flash-lite",
        config=types.GenerateContentConfig(
            system_instruction=PERSONALITIES[personality_name],
            temperature=0.7,
        ),
    )
    starter = sessions[personality_name].send_message(
        f"Introduce yourself briefly in character as {personality_name} in 1-2 short sentences."
    )
    return [{"role": "assistant", "content": starter.text}]

with gr.Blocks() as demo:
    gr.Markdown("## Gemini Personality Chatbot")
    personality_dropdown = gr.Dropdown(
        choices=list(PERSONALITIES.keys()),
        value="Friendly",
        label="Choose Personality",
    )
    chatbot = gr.Chatbot(height=380)
    msg_box = gr.Textbox(
        placeholder="Type your message and press Enter...",
        label="Your Message",
    )
    clear_btn = gr.Button("Clear Chat")

    msg_box.submit(
        respond,
        inputs=[msg_box, chatbot, personality_dropdown],
        outputs=[chatbot, msg_box],
    )
    personality_dropdown.change(
        switch_personality,
        inputs=[personality_dropdown],
        outputs=[chatbot],
    )
    clear_btn.click(lambda: [], outputs=[chatbot])

demo.launch(
    theme=gr.themes.Soft(),
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860)),
)
