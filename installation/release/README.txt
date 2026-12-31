LlamaChat for Windows
=====================

Runs AI models on your own PC, with a chat page in your browser. Test version.

Start
  1. Unzip everything into a folder you can write to, for example C:\LlamaChat.
     Do not start it from inside the zip.
  2. Double-click LlamaChat.cmd. Windows may warn that the publisher is unknown,
     because the program is not signed.
  3. Your browser opens http://127.0.0.1:8080. Keep the black window open.
     Closing it stops LlamaChat.

Get a model
  No model is included. Click "Get a model" under the message box, search for
  one on Hugging Face and download it. A model file a little smaller than your graphics card's memory is
  fastest; larger ones also use normal memory and are slower.
  Or put a .gguf file into the "models" folder and start LlamaChat again.

What you need
  Windows 10 or 11, 64 bit. An NVIDIA RTX card (20 series or newer) with a
  driver from version 580 on. Without one it runs on the processor, slowly.

Agent mode
  First pick a folder with "Set working directory" under the message box, then
  choose Agent. The model reads files there on its own, and asks before it
  changes one or runs a command that could change something. Models make
  mistakes: pick a folder with a copy of your files and read what you approve.

Where things are
  data    settings, agent history, logs and models downloaded in the page
  models  model files you put there yourself
  Your chats are kept in your browser.
  To update, unzip a newer version over this folder. To remove LlamaChat,
  delete the folder.

Settings per model (optional)
  A file models.ini next to LlamaChat.cmd is used when it is there. Format:
  https://github.com/marcmy/LlamaChat/blob/main/tools/server/README.md

Not included in this version: computer use, dictation, web search, Tor.

LlamaChat is based on llama.cpp and is not an official llama.cpp release.
The licences are in the "licenses" folder.
