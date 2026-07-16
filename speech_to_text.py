from transformers import pipeline
import gradio as gr
pipe=pipeline("automatic-speech-recognition",
              model="openai/whisper-base")
def speech_to_text(audio):
  if audio is None:
    return "please record or upload audio"
  result=pipe(audio,generate_kwargs={"task":"transcribe","language":"english"})
  return result["text"]
demo=gr.Interface(fn=speech_to_text,inputs=gr.Audio(sources=["microphone","upload"],
                                                    type="filepath",label="record/upload audio"),
                  outputs=gr.Textbox(label="ouptut here",lines=10))
demo.launch()