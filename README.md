# 🚀 MCP Chat Assistant

> ⚡ A powerful command-line AI chatbot built using **Model Context Protocol (MCP)** and **local LLM (Ollama)** — enabling intelligent, context-aware conversations without any API cost.

---

## ✨ Features

* 🤖 Interactive AI chatbot (CLI-based)
* 🧠 Context-aware conversation handling
* 📄 Document retrieval using `@filename`
* ⚙️ Command-based execution using `/commands`
* 🔌 Extensible tool integration via MCP architecture
* 💻 Runs completely **offline** using Ollama (no API required)

---

## 🧑‍💻 Tech Stack

* **Language:** Python
* **Architecture:** Model Context Protocol (MCP)
* **LLM:** Ollama (Llama3)
* **CLI:** prompt-toolkit
* **Environment:** python-dotenv

---

## 📸 Demo

```bash
> what's 1+1?
2
```

```bash
> /summarize deposition.md
```

---

## 📦 Prerequisites

* Python 3.9+
* Ollama installed → https://ollama.com

---

## ⚙️ Setup

### 1️⃣ Configure Environment Variables

Create a `.env` file:

```env
CLAUDE_MODEL=llama3
```

---

### 2️⃣ Install Dependencies

#### Option 1: Using uv (Recommended)

```bash
pip install uv
uv venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
uv pip install -e .
uv run main.py
```

---

#### Option 2: Without uv

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install python-dotenv prompt-toolkit "mcp[cli]==1.8.0" ollama
python main.py
```

---

## 🧠 Usage

### 💬 Chat

```bash
> Hello
```

---

### 📄 Document Retrieval

```bash
> Tell me about @deposition.md
```

---

### ⚙️ Commands

```bash
> /summarize deposition.md
```

---

## 🏗️ Project Structure

```
MCP-Chat-Assistant/
│
├── core/
│   ├── chat.py
│   ├── claude.py
│   ├── cli.py
│   ├── cli_chat.py
│   └── tools.py
│
├── mcp_client.py
├── mcp_server.py
├── main.py
├── .env
└── README.md
```

---

## 🚀 Future Improvements

* 🧠 Long-term memory (chat history persistence)
* 🌐 Web UI (React / Next.js frontend)
* 🔊 Voice input/output integration
* ☁️ Cloud deployment (optional hybrid mode)
* 🧩 Plugin system for custom tools

---

## 🎯 Learning Outcomes

* Understanding of **MCP (Model Context Protocol)**
* Integration of **local LLM (Ollama)**
* Building **AI-powered CLI applications**
* Managing conversational context in systems

---

## 👨‍💻 Author

**Kuldeep Kolage**
🔗 GitHub: https://github.com/Kuldeepkolage

---

## ⭐ Support

If you found this project helpful:

* ⭐ Star this repository
* 🍴 Fork it
* 🧠 Build something even better

---

> 💡 *This project demonstrates how modern AI systems can be built without relying on paid APIs, using local models and structured architecture.*
